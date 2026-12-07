import {
  FLAG_REFLECTIVE,
  GaussianBufferBuilder,
  quatFromBasis,
} from '../core/gaussian.ts';
import {
  addBoxBrushstrokes,
  addPlaneBrushstrokes,
  addVolumetricPlume,
  createRng,
} from './brushstrokeGenerator.ts';
import type { BuiltScene } from './gate1ValidationScene.ts';

export interface PlyImportOptions {
  maxPrimitives: number;
  flipY: boolean;
  stripBakedHighlights: boolean;
  addReflectivePlinth: boolean;
}

export const DEFAULT_PLY_OPTIONS: PlyImportOptions = {
  maxPrimitives: 160_000,
  flipY: true,
  stripBakedHighlights: true,
  addReflectivePlinth: true,
};

export interface PlyLoadResult {
  built: BuiltScene;
  fileName: string;
  rawCount: number;
  keptCount: number;
  format: 'binary_little_endian' | 'ascii';
  upAxisHint: 'y-up' | 'colmap-y-down';
}

interface PlyProp {
  name: string;
  type: string;
  offset: number;
  byteSize: number;
  read: (dv: DataView, base: number) => number;
}

const TYPE_INFO: Record<
  string,
  { size: number; read: (dv: DataView, off: number) => number }
> = {
  char: { size: 1, read: (dv, o) => dv.getInt8(o) },
  int8: { size: 1, read: (dv, o) => dv.getInt8(o) },
  uchar: { size: 1, read: (dv, o) => dv.getUint8(o) },
  uint8: { size: 1, read: (dv, o) => dv.getUint8(o) },
  short: { size: 2, read: (dv, o) => dv.getInt16(o, true) },
  int16: { size: 2, read: (dv, o) => dv.getInt16(o, true) },
  ushort: { size: 2, read: (dv, o) => dv.getUint16(o, true) },
  uint16: { size: 2, read: (dv, o) => dv.getUint16(o, true) },
  int: { size: 4, read: (dv, o) => dv.getInt32(o, true) },
  int32: { size: 4, read: (dv, o) => dv.getInt32(o, true) },
  uint: { size: 4, read: (dv, o) => dv.getUint32(o, true) },
  uint32: { size: 4, read: (dv, o) => dv.getUint32(o, true) },
  float: { size: 4, read: (dv, o) => dv.getFloat32(o, true) },
  float32: { size: 4, read: (dv, o) => dv.getFloat32(o, true) },
  double: { size: 8, read: (dv, o) => dv.getFloat64(o, true) },
  float64: { size: 8, read: (dv, o) => dv.getFloat64(o, true) },
};

const SH_C0 = 0.28209479177387814;

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function sigmoid(x: number): number {
  if (x >= 16) return 1;
  if (x <= -16) return 0;
  return 1 / (1 + Math.exp(-x));
}

function findHeaderEnd(bytes: Uint8Array): { headerText: string; dataOffset: number } {
  const limit = Math.min(bytes.length, 65_536);
  const decoder = new TextDecoder('ascii');
  const head = decoder.decode(bytes.subarray(0, limit));
  const match = /end_header\r?\n/.exec(head);
  if (!match) {
    throw new Error('Invalid PLY file: missing end_header');
  }
  const headerText = head.slice(0, match.index + match[0].length);
  return {
    headerText,
    dataOffset: headerText.length,
  };
}

/**
 * Parses standard Inria / gsplat / Nerfstudio / Polycam 3DGS .ply files
 * (binary_little_endian or ascii) into our 64-byte GaussianBufferData.
 */
export function parse3DGSPly(
  buffer: ArrayBuffer,
  fileName: string,
  options: Partial<PlyImportOptions> = {}
): PlyLoadResult {
  const tStart = performance.now();
  const opts: PlyImportOptions = { ...DEFAULT_PLY_OPTIONS, ...options };
  const bytes = new Uint8Array(buffer);
  const { headerText, dataOffset } = findHeaderEnd(bytes);
  const lines = headerText.split(/\r?\n/);

  let format: 'binary_little_endian' | 'ascii' = 'binary_little_endian';
  let upAxisHint: 'y-up' | 'colmap-y-down' = 'colmap-y-down';
  let vertexCount = 0;
  let currentElement = '';
  const props: PlyProp[] = [];
  let vertexStride = 0;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line === 'ply' || line === 'end_header') continue;
    if (line.startsWith('comment')) {
      if (line.includes('up_axis +Y') || line.includes('spiderverse_yup')) {
        upAxisHint = 'y-up';
      }
      continue;
    }
    const parts = line.split(/\s+/);
    if (parts[0] === 'format') {
      if (parts[1] === 'ascii') format = 'ascii';
      else if (parts[1] === 'binary_little_endian') format = 'binary_little_endian';
      else throw new Error(`Unsupported PLY format: ${parts[1]}`);
    } else if (parts[0] === 'element') {
      currentElement = parts[1];
      if (currentElement === 'vertex') {
        vertexCount = parseInt(parts[2], 10) || 0;
      }
    } else if (parts[0] === 'property' && currentElement === 'vertex') {
      if (parts[1] === 'list') continue;
      const typeName = parts[1];
      const propName = parts[2];
      const info = TYPE_INFO[typeName];
      if (!info) throw new Error(`Unsupported PLY property type: ${typeName}`);
      props.push({
        name: propName,
        type: typeName,
        offset: vertexStride,
        byteSize: info.size,
        read: info.read,
      });
      vertexStride += info.size;
    }
  }

  if (vertexCount <= 0) {
    throw new Error('PLY contains zero vertices');
  }

  const effectiveFlipY =
    options.flipY !== undefined
      ? options.flipY
      : upAxisHint === 'y-up'
        ? false
        : opts.flipY;

  const propIdx = new Map<string, number>();
  props.forEach((p, idx) => propIdx.set(p.name, idx));

  const getIdx = (...names: string[]): number => {
    for (const n of names) {
      const idx = propIdx.get(n);
      if (idx !== undefined) return idx;
    }
    return -1;
  };

  const ix = getIdx('x');
  const iy = getIdx('y');
  const iz = getIdx('z');
  if (ix < 0 || iy < 0 || iz < 0) {
    throw new Error('PLY missing vertex x/y/z coordinates');
  }

  const is0 = getIdx('scale_0', 'sx');
  const is1 = getIdx('scale_1', 'sy');
  const is2 = getIdx('scale_2', 'sz');
  const hasScales = is0 >= 0 && is1 >= 0 && is2 >= 0;

  const ir0 = getIdx('rot_0', 'qw');
  const ir1 = getIdx('rot_1', 'qx');
  const ir2 = getIdx('rot_2', 'qy');
  const ir3 = getIdx('rot_3', 'qz');
  const hasQuat = ir0 >= 0 && ir1 >= 0 && ir2 >= 0 && ir3 >= 0;
  const rotWFirst = propIdx.has('rot_0');

  const iOp = getIdx('opacity', 'alpha');
  const iDc0 = getIdx('f_dc_0');
  const iDc1 = getIdx('f_dc_1');
  const iDc2 = getIdx('f_dc_2');
  const hasSH = iDc0 >= 0 && iDc1 >= 0 && iDc2 >= 0;

  const iRed = getIdx('red', 'r');
  const iGrn = getIdx('green', 'g');
  const iBlu = getIdx('blue', 'b');
  const hasRGB = iRed >= 0 && iGrn >= 0 && iBlu >= 0;
  const rgbIsByte =
    hasRGB && (props[iRed].type === 'uchar' || props[iRed].type === 'uint8');

  // Parse raw attributes into compact typed columns first so importance culling is fast & zero-GC
  const pxArr = new Float32Array(vertexCount);
  const pyArr = new Float32Array(vertexCount);
  const pzArr = new Float32Array(vertexCount);
  const sxArr = new Float32Array(vertexCount);
  const syArr = new Float32Array(vertexCount);
  const szArr = new Float32Array(vertexCount);
  const qxArr = new Float32Array(vertexCount);
  const qyArr = new Float32Array(vertexCount);
  const qzArr = new Float32Array(vertexCount);
  const qwArr = new Float32Array(vertexCount);
  const opArr = new Float32Array(vertexCount);
  const crArr = new Float32Array(vertexCount);
  const cgArr = new Float32Array(vertexCount);
  const cbArr = new Float32Array(vertexCount);
  const impArr = new Float32Array(vertexCount);
  const validIndices = new Uint32Array(vertexCount);

  let validCount = 0;

  if (format === 'binary_little_endian') {
    const dv = new DataView(buffer, dataOffset);
    const maxRows = Math.min(vertexCount, Math.floor(dv.byteLength / vertexStride));

    const pxProp = props[ix];
    const pyProp = props[iy];
    const pzProp = props[iz];

    for (let i = 0; i < maxRows; i++) {
      const base = i * vertexStride;
      const x = pxProp.read(dv, base + pxProp.offset);
      const yRaw = pyProp.read(dv, base + pyProp.offset);
      const zRaw = pzProp.read(dv, base + pzProp.offset);
      if (!Number.isFinite(x) || !Number.isFinite(yRaw) || !Number.isFinite(zRaw)) continue;

      const alpha =
        iOp >= 0 ? sigmoid(props[iOp].read(dv, base + props[iOp].offset)) : 0.94;
      if (alpha < 0.08) continue;

      let sx = 0.02;
      let sy = 0.02;
      let sz = 0.008;
      if (hasScales) {
        sx = Math.min(2.5, Math.max(0.0005, Math.exp(props[is0].read(dv, base + props[is0].offset))));
        sy = Math.min(2.5, Math.max(0.0005, Math.exp(props[is1].read(dv, base + props[is1].offset))));
        sz = Math.min(2.5, Math.max(0.0005, Math.exp(props[is2].read(dv, base + props[is2].offset))));
      }
      if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) continue;

      let qw = 1;
      let qx = 0;
      let qy = 0;
      let qz = 0;
      if (hasQuat) {
        const a0 = props[ir0].read(dv, base + props[ir0].offset);
        const a1 = props[ir1].read(dv, base + props[ir1].offset);
        const a2 = props[ir2].read(dv, base + props[ir2].offset);
        const a3 = props[ir3].read(dv, base + props[ir3].offset);
        if (rotWFirst) {
          qw = a0;
          qx = a1;
          qy = a2;
          qz = a3;
        } else {
          qw = a0;
          qx = a1;
          qy = a2;
          qz = a3;
        }
        const qLen = Math.hypot(qx, qy, qz, qw);
        if (qLen > 1e-8) {
          const invQ = 1 / qLen;
          qx *= invQ;
          qy *= invQ;
          qz *= invQ;
          qw *= invQ;
        } else {
          qx = 0;
          qy = 0;
          qz = 0;
          qw = 1;
        }
      }

      let r = 0.72;
      let g = 0.74;
      let b = 0.78;
      if (hasSH) {
        r = clamp01(0.5 + SH_C0 * props[iDc0].read(dv, base + props[iDc0].offset));
        g = clamp01(0.5 + SH_C0 * props[iDc1].read(dv, base + props[iDc1].offset));
        b = clamp01(0.5 + SH_C0 * props[iDc2].read(dv, base + props[iDc2].offset));
      } else if (hasRGB) {
        const scaleC = rgbIsByte ? 1 / 255 : 1;
        r = clamp01(props[iRed].read(dv, base + props[iRed].offset) * scaleC);
        g = clamp01(props[iGrn].read(dv, base + props[iGrn].offset) * scaleC);
        b = clamp01(props[iBlu].read(dv, base + props[iBlu].offset) * scaleC);
      }

      const idx = validCount++;
      pxArr[idx] = x;
      pyArr[idx] = effectiveFlipY ? -yRaw : yRaw;
      pzArr[idx] = effectiveFlipY ? -zRaw : zRaw;
      sxArr[idx] = sx;
      syArr[idx] = sy;
      szArr[idx] = sz;
      qxArr[idx] = qx;
      qyArr[idx] = effectiveFlipY ? -qy : qy;
      qzArr[idx] = effectiveFlipY ? -qz : qz;
      qwArr[idx] = qw;
      opArr[idx] = alpha;
      crArr[idx] = r;
      cgArr[idx] = g;
      cbArr[idx] = b;
      impArr[idx] = alpha * (sx * sy + sy * sz + sx * sz);
      validIndices[idx] = idx;
    }
  } else {
    const bodyText = new TextDecoder('ascii').decode(bytes.subarray(dataOffset));
    const rows = bodyText.split(/\r?\n/);
    const maxRows = Math.min(vertexCount, rows.length);
    for (let i = 0; i < maxRows; i++) {
      const line = rows[i].trim();
      if (!line) continue;
      const tok = line.split(/\s+/);
      const x = parseFloat(tok[ix]);
      const yRaw = parseFloat(tok[iy]);
      const zRaw = parseFloat(tok[iz]);
      if (!Number.isFinite(x) || !Number.isFinite(yRaw) || !Number.isFinite(zRaw)) continue;

      const alpha = iOp >= 0 ? sigmoid(parseFloat(tok[iOp])) : 0.94;
      if (alpha < 0.08) continue;

      let sx = 0.02;
      let sy = 0.02;
      let sz = 0.008;
      if (hasScales) {
        sx = Math.min(2.5, Math.max(0.0005, Math.exp(parseFloat(tok[is0]))));
        sy = Math.min(2.5, Math.max(0.0005, Math.exp(parseFloat(tok[is1]))));
        sz = Math.min(2.5, Math.max(0.0005, Math.exp(parseFloat(tok[is2]))));
      }

      let qw = 1;
      let qx = 0;
      let qy = 0;
      let qz = 0;
      if (hasQuat) {
        qw = parseFloat(tok[ir0]);
        qx = parseFloat(tok[ir1]);
        qy = parseFloat(tok[ir2]);
        qz = parseFloat(tok[ir3]);
        const qLen = Math.hypot(qx, qy, qz, qw);
        if (qLen > 1e-8) {
          const invQ = 1 / qLen;
          qx *= invQ;
          qy *= invQ;
          qz *= invQ;
          qw *= invQ;
        } else {
          qx = 0;
          qy = 0;
          qz = 0;
          qw = 1;
        }
      }

      let r = 0.72;
      let g = 0.74;
      let b = 0.78;
      if (hasSH) {
        r = clamp01(0.5 + SH_C0 * parseFloat(tok[iDc0]));
        g = clamp01(0.5 + SH_C0 * parseFloat(tok[iDc1]));
        b = clamp01(0.5 + SH_C0 * parseFloat(tok[iDc2]));
      } else if (hasRGB) {
        const scaleC = rgbIsByte ? 1 / 255 : 1;
        r = clamp01(parseFloat(tok[iRed]) * scaleC);
        g = clamp01(parseFloat(tok[iGrn]) * scaleC);
        b = clamp01(parseFloat(tok[iBlu]) * scaleC);
      }

      const idx = validCount++;
      pxArr[idx] = x;
      pyArr[idx] = effectiveFlipY ? -yRaw : yRaw;
      pzArr[idx] = effectiveFlipY ? -zRaw : zRaw;
      sxArr[idx] = sx;
      syArr[idx] = sy;
      szArr[idx] = sz;
      qxArr[idx] = qx;
      qyArr[idx] = effectiveFlipY ? -qy : qy;
      qzArr[idx] = effectiveFlipY ? -qz : qz;
      qwArr[idx] = qw;
      opArr[idx] = alpha;
      crArr[idx] = r;
      cgArr[idx] = g;
      cbArr[idx] = b;
      impArr[idx] = alpha * (sx * sy + sy * sz + sx * sz);
      validIndices[idx] = idx;
    }
  }

  if (validCount === 0) {
    throw new Error('No opaque Gaussians remained after PLY filtering');
  }

  // Importance downsample if raw asset exceeds memory budget
  const targetKeep = Math.min(validCount, opts.maxPrimitives);
  let chosen = validIndices.subarray(0, validCount);
  if (validCount > targetKeep) {
    const arr = Array.from(chosen);
    arr.sort((a, b) => impArr[b] - impArr[a]);
    chosen = Uint32Array.from(arr.slice(0, targetKeep));
  }

  // Compute robust percentile bounding box so stray background splats do not shrink the object
  const sampleN = Math.min(chosen.length, 4096);
  const stride = Math.max(1, Math.floor(chosen.length / sampleN));
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  for (let i = 0; i < chosen.length; i += stride) {
    const k = chosen[i];
    xs.push(pxArr[k]);
    ys.push(pyArr[k]);
    zs.push(pzArr[k]);
  }
  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  zs.sort((a, b) => a - b);
  const qLo = Math.floor(xs.length * 0.02);
  const qHi = Math.max(qLo + 1, Math.floor(xs.length * 0.98) - 1);
  const minX = xs[qLo];
  const maxX = xs[qHi];
  const minY = ys[qLo];
  const maxY = ys[qHi];
  const minZ = zs[qLo];
  const maxZ = zs[qHi];

  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const span = Math.max(0.05, maxX - minX, maxY - minY, maxZ - minZ);
  const worldScale = 2.45 / span;

  // Estimate extra backdrop capacity for reflective plaza + subtle mist puffs
  const backdropReserve = opts.addReflectivePlinth ? 4500 : 0;
  const builder = new GaussianBufferBuilder(chosen.length + backdropReserve);

  // Append transformed 3DGS primitives
  for (let i = 0; i < chosen.length; i++) {
    const k = chosen[i];
    const wx = (pxArr[k] - cx) * worldScale;
    const wy = (pyArr[k] - minY) * worldScale + 0.06;
    const wz = (pzArr[k] - cz) * worldScale;

    let sx = Math.max(0.0025, sxArr[k] * worldScale);
    let sy = Math.max(0.0025, syArr[k] * worldScale);
    let sz = Math.max(0.0025, szArr[k] * worldScale);

    // Ensure a stable shortest-axis surface normal for Spider-Verse ink contours
    const maxS = Math.max(sx, sy, sz);
    const minS = Math.min(sx, sy, sz);
    if (minS > maxS * 0.80) {
      if (sz <= sx && sz <= sy) sz = maxS * 0.58;
      else if (sy <= sx && sy <= sz) sy = maxS * 0.58;
      else sx = maxS * 0.58;
    }

    let r = crArr[k];
    let g = cgArr[k];
    let b = cbArr[k];
    if (opts.stripBakedHighlights) {
      // De-light baked lighting contrast while preserving hue & chroma for dynamic relighting
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const targetLum = Math.pow(clamp01(lum), 0.65) * 0.56 + 0.26;
      const blendedLum = lum * 0.22 + targetLum * 0.78;
      const factor = blendedLum / Math.max(lum, 0.035);
      r = clamp01(r * factor);
      g = clamp01(g * factor);
      b = clamp01(b * factor);
    }

    builder.addFromQuat(
      wx,
      wy,
      wz,
      Math.min(0.99, Math.max(0.12, opArr[k])),
      sx,
      sy,
      sz,
      qxArr[k],
      qyArr[k],
      qzArr[k],
      qwArr[k],
      r,
      g,
      b,
      0.34,
      0.08,
      0,
      i & 255
    );
  }

  if (opts.addReflectivePlinth) {
    const rng = createRng(18403);
    // Glossy wet-indigo showcase plaza floor for mirror reflections + shadow hatching
    addPlaneBrushstrokes(builder, rng, {
      center: [0, 0, 0],
      uDir: [1, 0, 0],
      vDir: [0, 0, -1],
      width: 6.4,
      height: 6.4,
      step: 0.135,
      aspect: 1.85,
      thickness: 0.006,
      overlap: 0.70,
      opacity: 0.96,
      roughness: 0.05,
      metallic: 0.45,
      flags: FLAG_REFLECTIVE,
      swirlStrength: 0.06,
      colorFn: (_u, _v, px, _py, pz) => {
        const ring = Math.abs(Math.hypot(px, pz) - 1.45) < 0.05;
        if (ring) return [0.16, 0.26, 0.36];
        const tile = (((Math.floor(px * 1.4) + Math.floor(pz * 1.4)) & 1) === 0) ? 0.015 : 0;
        return [0.065 + tile, 0.085 + tile, 0.155 + tile];
      },
    });
    addBoxBrushstrokes(builder, rng, {
      center: [0, 0.03, 0],
      size: [1.35, 0.06, 1.35],
      step: 0.095,
      aspect: 1.75,
      thickness: 0.006,
      overlap: 0.7,
      roughness: 0.42,
      metallic: 0.12,
      colorFn: () => [0.18, 0.20, 0.27],
    });
    // Backlit volumetric mist puffs to catch comic god-rays around the scanned model
    addVolumetricPlume(builder, rng, {
      baseCenter: [-0.85, 0.25, -0.75],
      height: 2.35,
      baseRadius: 0.32,
      topRadius: 0.88,
      count: 42,
      densityScale: 0.85,
      color: [0.72, 0.84, 0.98],
    });
  }

  // Ensure helper import is referenced cleanly
  void quatFromBasis;

  const gaussians = builder.build();
  return {
    built: {
      gaussians,
      buildTimeMs: performance.now() - tStart,
      densityId: '60k',
    },
    fileName,
    rawCount: vertexCount,
    keptCount: chosen.length,
    format,
    upAxisHint,
  };
}
