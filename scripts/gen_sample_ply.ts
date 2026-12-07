/**
 * Generates a real binary_little_endian 3DGS .ply asset modeling UC Berkeley's
 * Campanile (Sather Tower) with intentionally baked directional lighting in f_dc
 * so Gate 3 can demonstrate real .ply parsing, De-Lighting, and dynamic relighting.
 *
 * Run:
 *   node --experimental-strip-types scripts/gen_sample_ply.ts
 */

import fs from 'node:fs';
import path from 'node:path';
import { quatFromBasis } from '../src/core/gaussian.ts';

const SH_C0 = 0.28209479177387814;

interface RawSplat {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  opRaw: number;
  lsx: number;
  lsy: number;
  lsz: number;
  qw: number;
  qx: number;
  qy: number;
  qz: number;
}

const splats: RawSplat[] = [];
const qScratch = new Float32Array(4);

let rngState = 18681914;
function rng(): number {
  rngState = (rngState * 1664525 + 1013904223) >>> 0;
  return rngState / 4294967296;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// Baked sunlight direction from upper right (+X, +Y, +Z) so "De-Light PLY" has visible contrast to strip
function bakeLighting(
  baseRgb: [number, number, number],
  nx: number,
  ny: number,
  nz: number
): [number, number, number] {
  const len = Math.hypot(0.68, 0.56, 0.47);
  const d = (nx * 0.68 + ny * 0.56 + nz * 0.47) / len;
  const sun = clamp(d, 0, 1);
  const warmMult = 0.36 + 0.88 * sun;
  const coolShadow = (1 - sun) * 0.14;
  return [
    clamp(baseRgb[0] * warmMult + coolShadow * 0.3, 0.03, 0.98),
    clamp(baseRgb[1] * warmMult + coolShadow * 0.4, 0.03, 0.98),
    clamp(baseRgb[2] * warmMult + coolShadow * 0.85, 0.03, 0.98),
  ];
}

function pushSplat(
  x: number,
  y: number,
  z: number,
  tx: number,
  ty: number,
  tz: number,
  nx: number,
  ny: number,
  nz: number,
  sx: number,
  sy: number,
  sz: number,
  baseRgb: [number, number, number],
  applyBake = true,
  opacity = 0.95
): void {
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  quatFromBasis(tx, ty, tz, bx, by, bz, nx, ny, nz, qScratch, 0);
  const [r, g, b] = applyBake ? bakeLighting(baseRgb, nx, ny, nz) : baseRgb;
  const opClamped = clamp(opacity, 0.02, 0.995);
  const opRaw = Math.log(opClamped / (1 - opClamped));

  splats.push({
    x,
    y,
    z,
    r,
    g,
    b,
    opRaw,
    lsx: Math.log(Math.max(1e-4, sx)),
    lsy: Math.log(Math.max(1e-4, sy)),
    lsz: Math.log(Math.max(1e-4, sz)),
    qx: qScratch[0],
    qy: qScratch[1],
    qz: qScratch[2],
    qw: qScratch[3],
  });
}

function addQuadPanel(
  cx: number,
  cy: number,
  cz: number,
  ux: number,
  uy: number,
  uz: number,
  vx: number,
  vy: number,
  vz: number,
  nx: number,
  ny: number,
  nz: number,
  w: number,
  h: number,
  step: number,
  colorFn: (u: number, v: number) => [number, number, number] | null,
  applyBake = true
): void {
  const nu = Math.max(2, Math.ceil(w / step));
  const nv = Math.max(2, Math.ceil(h / step));
  const sx = (w / nu) * 0.72;
  const sy = (h / nv) * 0.72;
  const sz = Math.min(sx, sy) * 0.25;

  for (let iv = 0; iv < nv; iv++) {
    for (let iu = 0; iu < nu; iu++) {
      const u = (iu + 0.5) / nu - 0.5;
      const v = (iv + 0.5) / nv - 0.5;
      const col = colorFn(u + 0.5, v + 0.5);
      if (!col) continue;
      const jx = (rng() - 0.5) * (w / nu) * 0.25;
      const jy = (rng() - 0.5) * (h / nv) * 0.25;
      const px = cx + ux * (u * w + jx) + vx * (v * h + jy);
      const py = cy + uy * (u * w + jx) + vy * (v * h + jy);
      const pz = cz + uz * (u * w + jx) + vz * (v * h + jy);
      pushSplat(px, py, pz, ux, uy, uz, nx, ny, nz, sx, sy, sz, col, applyBake);
    }
  }
}

function addBoxPrism(
  cx: number,
  y0: number,
  y1: number,
  cz: number,
  w0: number,
  w1: number,
  step: number,
  faceColor: (face: number, u: number, v: number) => [number, number, number] | null,
  includeTop = true,
  applyBake = true
): void {
  const h = y1 - y0;
  const nu = Math.max(3, Math.ceil(w0 / step));
  const nv = Math.max(2, Math.ceil(h / step));
  const slope = (w0 - w1) * 0.5 / h;
  const lenN = Math.hypot(1, slope);

  // 4 tapered faces: +Z, +X, -Z, -X
  const dirs = [
    { nx: 0, nz: 1, tx: 1, tz: 0 },
    { nx: 1, nz: 0, tx: 0, tz: -1 },
    { nx: 0, nz: -1, tx: -1, tz: 0 },
    { nx: -1, nz: 0, tx: 0, tz: 1 },
  ];

  for (let f = 0; f < 4; f++) {
    const d = dirs[f];
    const fnx = d.nx / lenN;
    const fnz = d.nz / lenN;
    const fny = slope / lenN;
    // Tangent up face = cross(normal, tx) approx tilted up
    const ux = -fnz * 0 - (d.tx === 0 ? 0 : 0);
    void ux;
    const vx = -d.nx * slope;
    const vz = -d.nz * slope;
    const vLen = Math.hypot(vx, 1, vz);

    for (let iv = 0; iv < nv; iv++) {
      const vFrac = (iv + 0.5) / nv;
      const curY = y0 + vFrac * h;
      const halfW = 0.5 * (w0 + (w1 - w0) * vFrac);
      for (let iu = 0; iu < nu; iu++) {
        const uFrac = (iu + 0.5) / nu;
        const col = faceColor(f, uFrac, vFrac);
        if (!col) continue;
        const uSpan = (uFrac - 0.5) * 2 * halfW;
        const px = cx + d.nx * halfW + d.tx * uSpan;
        const pz = cz + d.nz * halfW + d.tz * uSpan;
        const sx = (halfW * 2 / nu) * 0.78;
        const sy = (h / nv) * 0.78;
        const sz = Math.min(sx, sy) * 0.28;
        pushSplat(
          px,
          curY,
          pz,
          d.tx,
          0,
          d.tz,
          fnx,
          fny,
          fnz,
          sx,
          sy,
          sz,
          col,
          applyBake
        );
      }
      void vLen;
    }
  }

  if (includeTop) {
    addQuadPanel(
      cx,
      y1,
      cz,
      1,
      0,
      0,
      0,
      0,
      -1,
      0,
      1,
      0,
      w1,
      w1,
      step * 1.05,
      (u, v) => faceColor(4, u, v),
      applyBake
    );
  }
}

// 1. Stepped Granite Esplanade Base (y = 0 .. 0.34)
addBoxPrism(
  0,
  0.0,
  0.16,
  0,
  1.15,
  1.12,
  0.055,
  () => [0.76, 0.75, 0.72],
  true
);
addBoxPrism(
  0,
  0.16,
  0.42,
  0,
  0.90,
  0.86,
  0.050,
  (_f, u, v) => {
    const course = Math.floor(v * 3);
    const shade = course === 0 ? 0.92 : 1.0;
    const arch = Math.abs(u - 0.5) < 0.16 && v < 0.72;
    return arch ? [0.28, 0.25, 0.30] : [0.81 * shade, 0.79 * shade, 0.75 * shade];
  },
  true
);

// 2. Main Tapered White-Granite Campanile Shaft (y = 0.42 .. 2.72)
addBoxPrism(
  0,
  0.42,
  2.72,
  0,
  0.72,
  0.60,
  0.044,
  (_f, u, v) => {
    // Classic corner pilasters & three vertical window slit bays
    const dxCenter = Math.abs(u - 0.5);
    const pilaster = dxCenter > 0.38;
    const slit =
      v > 0.12 &&
      v < 0.80 &&
      (Math.abs(u - 0.34) < 0.032 || Math.abs(u - 0.50) < 0.032 || Math.abs(u - 0.66) < 0.032);
    if (slit) return [0.16, 0.18, 0.28];
    const block = ((Math.floor(v * 22) + Math.floor(u * 8)) & 1) === 0 ? 0.025 : 0;
    const baseTone = pilaster ? 0.88 : 0.83;
    return [baseTone + block, baseTone * 0.98 + block, baseTone * 0.94 + block];
  },
  false
);

// 3. Four Glowing Golden Campanile Clock Faces (y = 2.48)
const clockDirs = [
  { cx: 0, cz: 0.325, ux: 1, uz: 0, nx: 0, nz: 1 },
  { cx: 0.325, cz: 0, ux: 0, uz: -1, nx: 1, nz: 0 },
  { cx: 0, cz: -0.325, ux: -1, uz: 0, nx: 0, nz: -1 },
  { cx: -0.325, cz: 0, ux: 0, uz: 1, nx: -1, nz: 0 },
];
for (const c of clockDirs) {
  addQuadPanel(
    c.cx,
    2.48,
    c.cz,
    c.ux,
    0,
    c.uz,
    0,
    1,
    0,
    c.nx,
    0,
    c.nz,
    0.26,
    0.26,
    0.024,
    (u, v) => {
      const du = u - 0.5;
      const dv = v - 0.5;
      const r = Math.hypot(du, dv);
      if (r > 0.48) return null;
      if (r > 0.40) return [0.35, 0.28, 0.18]; // Bronze bezel
      // Simple clock hands near 10:10
      const hand1 = Math.abs(du * 0.7 - dv * 0.7) < 0.04 && du > -0.02 && dv > -0.02 && r < 0.30;
      const hand2 = Math.abs(du * 0.6 + dv * 0.8) < 0.04 && du < 0.02 && dv > -0.02 && r < 0.24;
      if (hand1 || hand2 || r < 0.06) return [0.10, 0.10, 0.14];
      return [1.0, 0.91, 0.64];
    },
    false
  );
}

// 4. Open Arched Belfry Loggia (y = 2.72 .. 3.24): 4 Corner Piers + Inner Bronze Bell + Balcony Cornice
addBoxPrism(0, 2.70, 2.79, 0, 0.70, 0.70, 0.040, () => [0.78, 0.75, 0.70], true);
const pierOff = 0.24;
for (const px of [-pierOff, pierOff]) {
  for (const pz of [-pierOff, pierOff]) {
    addBoxPrism(px, 2.79, 3.24, pz, 0.12, 0.11, 0.036, () => [0.85, 0.83, 0.79], true);
  }
}
// Arched top lintel frames & dark bell chamber core + bronze bell
addBoxPrism(
  0,
  3.12,
  3.26,
  0,
  0.64,
  0.64,
  0.042,
  (_f, u, v) => {
    const hole = Math.abs(u - 0.5) < 0.24 && v < 0.45;
    return hole ? null : [0.82, 0.80, 0.76];
  },
  true
);
addBoxPrism(
  0,
  2.85,
  3.10,
  0,
  0.22,
  0.14,
  0.036,
  () => [0.76, 0.55, 0.22], // Bronze Carillon Bell inside belfry!
  true,
  false
);

// 5. Stepped Lantern & Steep Pyramidal Granite Spire (y = 3.26 .. 4.34)
addBoxPrism(0, 3.26, 3.46, 0, 0.66, 0.54, 0.042, () => [0.84, 0.81, 0.76], true);
addBoxPrism(0, 3.46, 4.30, 0, 0.50, 0.07, 0.038, (_f, u, v) => {
  const rib = Math.abs(u - 0.5) > 0.40 || Math.abs(v - 0.5) < 0.06;
  return rib ? [0.72, 0.71, 0.68] : [0.64, 0.66, 0.70];
});

// 6. Golden Bronze Finial Spire Tip (y = 4.30 .. 4.62)
addBoxPrism(0, 4.30, 4.62, 0, 0.08, 0.015, 0.028, () => [0.96, 0.78, 0.26], true, false);

// Write binary_little_endian 1.0 PLY file
const header = [
  'ply',
  'format binary_little_endian 1.0',
  'comment Generated UC Berkeley Campanile (Sather Tower) 3DGS sample',
  'comment up_axis +Y',
  `element vertex ${splats.length}`,
  'property float x',
  'property float y',
  'property float z',
  'property float f_dc_0',
  'property float f_dc_1',
  'property float f_dc_2',
  'property float opacity',
  'property float scale_0',
  'property float scale_1',
  'property float scale_2',
  'property float rot_0',
  'property float rot_1',
  'property float rot_2',
  'property float rot_3',
  'end_header\n',
].join('\n');

const headerBytes = Buffer.from(header, 'ascii');
const strideFloats = 14;
const bodyBuf = Buffer.allocUnsafe(splats.length * strideFloats * 4);

for (let i = 0; i < splats.length; i++) {
  const sp = splats[i];
  const off = i * strideFloats * 4;
  bodyBuf.writeFloatLE(sp.x, off + 0);
  bodyBuf.writeFloatLE(sp.y, off + 4);
  bodyBuf.writeFloatLE(sp.z, off + 8);
  bodyBuf.writeFloatLE((sp.r - 0.5) / SH_C0, off + 12);
  bodyBuf.writeFloatLE((sp.g - 0.5) / SH_C0, off + 16);
  bodyBuf.writeFloatLE((sp.b - 0.5) / SH_C0, off + 20);
  bodyBuf.writeFloatLE(sp.opRaw, off + 24);
  bodyBuf.writeFloatLE(sp.lsx, off + 28);
  bodyBuf.writeFloatLE(sp.lsy, off + 32);
  bodyBuf.writeFloatLE(sp.lsz, off + 36);
  bodyBuf.writeFloatLE(sp.qw, off + 40);
  bodyBuf.writeFloatLE(sp.qx, off + 44);
  bodyBuf.writeFloatLE(sp.qy, off + 48);
  bodyBuf.writeFloatLE(sp.qz, off + 52);
}

const outPath = path.resolve(process.cwd(), 'public/samples/berkeley_campanile.ply');
fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, Buffer.concat([headerBytes, bodyBuf]));
console.log(
  `[gen-sample-ply] Wrote ${splats.length.toLocaleString()} Gaussians (${(
    (headerBytes.length + bodyBuf.length) /
    1024
  ).toFixed(1)} KB) -> ${outPath}`
);
