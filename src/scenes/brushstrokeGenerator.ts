import {
  FLAG_VOLUMETRIC,
  GaussianBufferBuilder,
} from '../core/gaussian.ts';

export type RngFn = () => number;

/**
 * Deterministic Mulberry32 PRNG for reproducible scene layouts and brushstroke variations.
 */
export function createRng(seed: number): RngFn {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export type ColorSampler = (
  u: number,
  v: number,
  px: number,
  py: number,
  pz: number,
  rng: RngFn
) => [number, number, number];

export interface PlaneStrokeOptions {
  center: [number, number, number];
  uDir: [number, number, number];
  vDir: [number, number, number];
  width: number;
  height: number;
  step: number;
  aspect?: number;
  thickness?: number;
  overlap?: number;
  opacity?: number;
  roughness: number;
  metallic: number;
  flags?: number;
  emissiveStrength?: number;
  angleJitter?: number;
  posJitter?: number;
  colorVariance?: number;
  swirlStrength?: number;
  colorFn: ColorSampler;
}

/**
 * Generates watertight tangent-aligned 3D Gaussian brushstrokes over a rectangular quad.
 * Outward normal e3 = normalize(uDir x vDir).
 */
export function addPlaneBrushstrokes(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: PlaneStrokeOptions
): void {
  const aspect = opts.aspect ?? 1.75;
  const overlap = opts.overlap ?? 0.84;
  const opacity = opts.opacity ?? 0.99;
  const flags = opts.flags ?? 0;
  const emissiveStrength = opts.emissiveStrength ?? 0;
  const angleJitter = opts.angleJitter ?? 0.12;
  const posJitter = opts.posJitter ?? 0.05;
  const colorVariance = opts.colorVariance ?? 0.045;
  const swirlStrength = opts.swirlStrength ?? 0.15;

  // Orthonormalize basis [u, v, n]
  const uLen = Math.hypot(opts.uDir[0], opts.uDir[1], opts.uDir[2]);
  const ux = opts.uDir[0] / uLen;
  const uy = opts.uDir[1] / uLen;
  const uz = opts.uDir[2] / uLen;

  const dotUV = ux * opts.vDir[0] + uy * opts.vDir[1] + uz * opts.vDir[2];
  let vx = opts.vDir[0] - dotUV * ux;
  let vy = opts.vDir[1] - dotUV * uy;
  let vz = opts.vDir[2] - dotUV * uz;
  const vLen = Math.hypot(vx, vy, vz);
  vx /= vLen;
  vy /= vLen;
  vz /= vLen;

  const nx = uy * vz - uz * vy;
  const ny = uz * vx - ux * vz;
  const nz = ux * vy - uy * vx;

  const spacingU = opts.step * Math.sqrt(aspect);
  const spacingV = opts.step / Math.sqrt(aspect);
  const cols = Math.max(1, Math.ceil(opts.width / spacingU));
  const rows = Math.max(1, Math.ceil(opts.height / spacingV));

  const du = opts.width / cols;
  const dv = opts.height / rows;
  const sx = overlap * du;
  const sy = overlap * dv;
  const sz = opts.thickness ?? Math.max(0.004, Math.min(du, dv) * 0.16);

  const [cx, cy, cz] = opts.center;

  for (let row = 0; row < rows; row++) {
    const stagger = (row & 1) * 0.5 * du;
    const vNorm = (row + 0.5) / rows;
    const vLocal = (vNorm - 0.5) * opts.height;

    for (let col = 0; col < cols; col++) {
      const uRaw = (col + 0.5) / cols;
      const uOffset = ((uRaw * opts.width + stagger) % opts.width) - 0.5 * opts.width;
      const uJit = (rng() - 0.5) * 2 * posJitter * du;
      const vJit = (rng() - 0.5) * 2 * posJitter * dv;
      const uPos = uOffset + uJit;
      const vPos = vLocal + vJit;

      const px = cx + ux * uPos + vx * vPos;
      const py = cy + uy * uPos + vy * vPos;
      const pz = cz + uz * uPos + vz * vPos;

      const uNorm = clamp01(uPos / opts.width + 0.5);
      const vNormJ = clamp01(vPos / opts.height + 0.5);

      const swirl = swirlStrength * Math.sin(uNorm * 6.283 + vNormJ * 4.712);
      const theta = swirl + (rng() - 0.5) * 2 * angleJitter;
      const cT = Math.cos(theta);
      const sT = Math.sin(theta);

      const e1x = ux * cT + vx * sT;
      const e1y = uy * cT + vy * sT;
      const e1z = uz * cT + vz * sT;

      const e2x = -ux * sT + vx * cT;
      const e2y = -uy * sT + vy * cT;
      const e2z = -uz * sT + vz * cT;

      const baseCol = opts.colorFn(uNorm, vNormJ, px, py, pz, rng);
      const valShift = 1 + (rng() - 0.5) * 2 * colorVariance;
      const r = clamp01(baseCol[0] * valShift);
      const g = clamp01(baseCol[1] * valShift);
      const b = clamp01(baseCol[2] * valShift);

      const sizeVar = 0.94 + rng() * 0.14;
      const seed = (rng() * 255) | 0;

      builder.addFromBasis(
        px,
        py,
        pz,
        opacity,
        sx * sizeVar,
        sy * sizeVar,
        sz,
        e1x,
        e1y,
        e1z,
        e2x,
        e2y,
        e2z,
        nx,
        ny,
        nz,
        r,
        g,
        b,
        opts.roughness,
        opts.metallic,
        flags,
        seed,
        emissiveStrength
      );
    }
  }
}

export interface BoxStrokeOptions {
  center: [number, number, number];
  size: [number, number, number];
  step: number;
  aspect?: number;
  thickness?: number;
  overlap?: number;
  opacity?: number;
  roughness: number;
  metallic: number;
  flags?: number;
  emissiveStrength?: number;
  colorVariance?: number;
  colorFn: ColorSampler;
}

/**
 * Generates 6 watertight brushstroke faces for an axis-aligned box.
 */
export function addBoxBrushstrokes(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: BoxStrokeOptions
): void {
  const [cx, cy, cz] = opts.center;
  const [wx, wy, wz] = opts.size;
  const hx = wx * 0.5;
  const hy = wy * 0.5;
  const hz = wz * 0.5;
  const pad = opts.step * 0.3;

  const faces: Array<{
    center: [number, number, number];
    uDir: [number, number, number];
    vDir: [number, number, number];
    width: number;
    height: number;
  }> = [
    // +Z front (u=+X, v=+Y -> n=+Z)
    { center: [cx, cy, cz + hz], uDir: [1, 0, 0], vDir: [0, 1, 0], width: wx + pad, height: wy + pad },
    // -Z back (u=-X, v=+Y -> n=-Z)
    { center: [cx, cy, cz - hz], uDir: [-1, 0, 0], vDir: [0, 1, 0], width: wx + pad, height: wy + pad },
    // +X right (u=-Z, v=+Y -> n=+X)
    { center: [cx + hx, cy, cz], uDir: [0, 0, -1], vDir: [0, 1, 0], width: wz + pad, height: wy + pad },
    // -X left (u=+Z, v=+Y -> n=-X)
    { center: [cx - hx, cy, cz], uDir: [0, 0, 1], vDir: [0, 1, 0], width: wz + pad, height: wy + pad },
    // +Y top (u=+X, v=-Z -> n=+Y)
    { center: [cx, cy + hy, cz], uDir: [1, 0, 0], vDir: [0, 0, -1], width: wx + pad, height: wz + pad },
    // -Y bottom (u=+X, v=+Z -> n=-Y)
    { center: [cx, cy - hy, cz], uDir: [1, 0, 0], vDir: [0, 0, 1], width: wx + pad, height: wz + pad },
  ];

  for (const face of faces) {
    addPlaneBrushstrokes(builder, rng, {
      center: face.center,
      uDir: face.uDir,
      vDir: face.vDir,
      width: face.width,
      height: face.height,
      step: opts.step,
      aspect: opts.aspect,
      thickness: opts.thickness,
      overlap: opts.overlap,
      opacity: opts.opacity,
      roughness: opts.roughness,
      metallic: opts.metallic,
      flags: opts.flags,
      emissiveStrength: opts.emissiveStrength,
      colorVariance: opts.colorVariance,
      colorFn: opts.colorFn,
    });
  }
}

export interface SphereStrokeOptions {
  center: [number, number, number];
  radius: number;
  step: number;
  aspect?: number;
  thickness?: number;
  overlap?: number;
  opacity?: number;
  roughness: number;
  metallic: number;
  flags?: number;
  emissiveStrength?: number;
  angleJitter?: number;
  colorVariance?: number;
  colorFn: ColorSampler;
}

/**
 * Generates uniform Fibonacci-spiral 3D brushstrokes across a sphere.
 */
export function addSphereBrushstrokes(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: SphereStrokeOptions
): void {
  const aspect = opts.aspect ?? 1.9;
  const overlap = opts.overlap ?? 0.88;
  const opacity = opts.opacity ?? 0.99;
  const flags = opts.flags ?? 0;
  const emissiveStrength = opts.emissiveStrength ?? 0;
  const angleJitter = opts.angleJitter ?? 0.14;
  const colorVariance = opts.colorVariance ?? 0.05;

  const surfaceArea = 4 * Math.PI * opts.radius * opts.radius;
  const areaPerStroke = opts.step * opts.step;
  const count = Math.max(64, Math.round(surfaceArea / areaPerStroke));

  const sx = overlap * opts.step * Math.sqrt(aspect);
  const sy = overlap * opts.step / Math.sqrt(aspect);
  const sz = opts.thickness ?? Math.max(0.004, opts.step * 0.16);

  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const [cx, cy, cz] = opts.center;

  for (let i = 0; i < count; i++) {
    const yUnit = 1 - ((i + 0.5) / count) * 2;
    const rHoriz = Math.sqrt(Math.max(0, 1 - yUnit * yUnit));
    const phi = goldenAngle * i;

    const nx = Math.cos(phi) * rHoriz;
    const ny = yUnit;
    const nz = Math.sin(phi) * rHoriz;

    const px = cx + nx * opts.radius;
    const py = cy + ny * opts.radius;
    const pz = cz + nz * opts.radius;

    // Tangent vector flowing gently around latitude + subtle spiral tilt
    let tx: number;
    let ty: number;
    let tz: number;
    if (Math.abs(ny) < 0.985) {
      // Cross([0,1,0], n) = (nz, 0, -nx)
      const invH = 1 / Math.hypot(nz, nx);
      tx = nz * invH;
      ty = 0;
      tz = -nx * invH;
    } else {
      tx = 1;
      ty = 0;
      tz = 0;
    }

    // Second tangent b = n x t
    const bx = ny * tz - nz * ty;
    const by = nz * tx - nx * tz;
    const bz = nx * ty - ny * tx;

    const theta = 0.22 * ny + (rng() - 0.5) * 2 * angleJitter;
    const cT = Math.cos(theta);
    const sT = Math.sin(theta);

    const e1x = tx * cT + bx * sT;
    const e1y = ty * cT + by * sT;
    const e1z = tz * cT + bz * sT;

    const e2x = -tx * sT + bx * cT;
    const e2y = -ty * sT + by * cT;
    const e2z = -tz * sT + bz * cT;

    const uNorm = (phi % (2 * Math.PI)) / (2 * Math.PI);
    const vNorm = 0.5 * (ny + 1);
    const baseCol = opts.colorFn(uNorm, vNorm, px, py, pz, rng);
    const valShift = 1 + (rng() - 0.5) * 2 * colorVariance;

    const sizeVar = 0.94 + rng() * 0.14;
    const seed = (rng() * 255) | 0;

    builder.addFromBasis(
      px,
      py,
      pz,
      opacity,
      sx * sizeVar,
      sy * sizeVar,
      sz,
      e1x,
      e1y,
      e1z,
      e2x,
      e2y,
      e2z,
      nx,
      ny,
      nz,
      clamp01(baseCol[0] * valShift),
      clamp01(baseCol[1] * valShift),
      clamp01(baseCol[2] * valShift),
      opts.roughness,
      opts.metallic,
      flags,
      seed,
      emissiveStrength
    );
  }
}

export interface CylinderStrokeOptions {
  center: [number, number, number];
  radius: number;
  height: number;
  step: number;
  aspect?: number;
  thickness?: number;
  overlap?: number;
  opacity?: number;
  roughness: number;
  metallic: number;
  flags?: number;
  emissiveStrength?: number;
  includeCaps?: boolean;
  colorVariance?: number;
  colorFn: ColorSampler;
}

/**
 * Generates vertical Y-aligned cylinder brushstrokes + optional top/bottom disk caps.
 */
export function addCylinderBrushstrokes(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: CylinderStrokeOptions
): void {
  const aspect = opts.aspect ?? 1.75;
  const overlap = opts.overlap ?? 0.85;
  const opacity = opts.opacity ?? 0.99;
  const flags = opts.flags ?? 0;
  const emissiveStrength = opts.emissiveStrength ?? 0;
  const colorVariance = opts.colorVariance ?? 0.04;
  const includeCaps = opts.includeCaps ?? true;

  const spacingU = opts.step * Math.sqrt(aspect);
  const spacingV = opts.step / Math.sqrt(aspect);
  const circumference = 2 * Math.PI * opts.radius;

  const cols = Math.max(12, Math.round(circumference / spacingU));
  const rows = Math.max(2, Math.ceil(opts.height / spacingV));

  const du = circumference / cols;
  const dv = opts.height / rows;
  const sx = overlap * du;
  const sy = overlap * dv;
  const sz = opts.thickness ?? Math.max(0.004, Math.min(du, dv) * 0.16);

  const [cx, cy, cz] = opts.center;

  for (let row = 0; row < rows; row++) {
    const yNorm = (row + 0.5) / rows;
    const py = cy + (yNorm - 0.5) * opts.height;
    const stagger = (row & 1) * 0.5;

    for (let col = 0; col < cols; col++) {
      const uNorm = (col + 0.5 + stagger) / cols;
      const phi = uNorm * Math.PI * 2;
      const nx = Math.cos(phi);
      const nz = Math.sin(phi);

      const px = cx + nx * opts.radius;
      const pz = cz + nz * opts.radius;

      // Tangent around cylinder (e1) and vertical (e2)
      const tx = -Math.sin(phi);
      const tz = Math.cos(phi);

      const theta = (rng() - 0.5) * 0.18;
      const cT = Math.cos(theta);
      const sT = Math.sin(theta);

      const e1x = tx * cT;
      const e1y = sT;
      const e1z = tz * cT;

      const e2x = -tx * sT;
      const e2y = cT;
      const e2z = -tz * sT;

      const baseCol = opts.colorFn(uNorm % 1, yNorm, px, py, pz, rng);
      const valShift = 1 + (rng() - 0.5) * 2 * colorVariance;
      const sizeVar = 0.94 + rng() * 0.14;
      const seed = (rng() * 255) | 0;

      builder.addFromBasis(
        px,
        py,
        pz,
        opacity,
        sx * sizeVar,
        sy * sizeVar,
        sz,
        e1x,
        e1y,
        e1z,
        e2x,
        e2y,
        e2z,
        nx,
        0,
        nz,
        clamp01(baseCol[0] * valShift),
        clamp01(baseCol[1] * valShift),
        clamp01(baseCol[2] * valShift),
        opts.roughness,
        opts.metallic,
        flags,
        seed,
        emissiveStrength
      );
    }
  }

  if (includeCaps) {
    const capStep = opts.step;
    const diskArea = Math.PI * opts.radius * opts.radius;
    const capCount = Math.max(20, Math.round(diskArea / (capStep * capStep)));
    const capSx = overlap * capStep * 1.25;
    const capSy = overlap * capStep * 0.85;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (const sign of [1, -1]) {
      const py = cy + sign * (opts.height * 0.5);
      for (let i = 0; i < capCount; i++) {
        const rFrac = Math.sqrt((i + 0.5) / capCount);
        const r = rFrac * (opts.radius - capStep * 0.15);
        const phi = i * goldenAngle;
        const px = cx + Math.cos(phi) * r;
        const pz = cz + Math.sin(phi) * r;

        const theta = phi + Math.PI * 0.5 + (rng() - 0.5) * 0.2;
        const e1x = Math.cos(theta);
        const e1z = Math.sin(theta);
        const e2x = sign > 0 ? Math.sin(theta) : -Math.sin(theta);
        const e2z = sign > 0 ? -Math.cos(theta) : Math.cos(theta);

        const baseCol = opts.colorFn(rFrac, sign > 0 ? 1 : 0, px, py, pz, rng);
        const valShift = 1 + (rng() - 0.5) * 2 * colorVariance;
        const seed = (rng() * 255) | 0;

        builder.addFromBasis(
          px,
          py,
          pz,
          opacity,
          capSx,
          capSy,
          sz,
          e1x,
          0,
          e1z,
          e2x,
          0,
          e2z,
          0,
          sign,
          0,
          clamp01(baseCol[0] * valShift),
          clamp01(baseCol[1] * valShift),
          clamp01(baseCol[2] * valShift),
          opts.roughness,
          opts.metallic,
          flags,
          seed,
          emissiveStrength
        );
      }
    }
  }
}

export interface TorusStrokeOptions {
  center: [number, number, number];
  majorRadius: number;
  minorRadius: number;
  tiltX?: number;
  tiltZ?: number;
  step: number;
  aspect?: number;
  thickness?: number;
  overlap?: number;
  opacity?: number;
  roughness: number;
  metallic: number;
  flags?: number;
  emissiveStrength?: number;
  colorVariance?: number;
  colorFn: ColorSampler;
}

/**
 * Generates uniform surface-area 3D brushstrokes over a tilted torus (majorRadius R, minorRadius r).
 * Adaptive major rings per minor angle prevent sparse outer rims or clumped inner holes.
 */
export function addTorusBrushstrokes(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: TorusStrokeOptions
): void {
  const aspect = opts.aspect ?? 1.8;
  const overlap = opts.overlap ?? 0.88;
  const opacity = opts.opacity ?? 0.99;
  const flags = opts.flags ?? 0;
  const emissiveStrength = opts.emissiveStrength ?? 0;
  const colorVariance = opts.colorVariance ?? 0.045;

  const spacingU = opts.step * Math.sqrt(aspect);
  const spacingV = opts.step / Math.sqrt(aspect);
  const minorCirc = 2 * Math.PI * opts.minorRadius;
  const vSteps = Math.max(14, Math.round(minorCirc / spacingV));
  const dv = minorCirc / vSteps;

  const tiltX = opts.tiltX ?? 0;
  const tiltZ = opts.tiltZ ?? 0;
  const cxRot = Math.cos(tiltX);
  const sxRot = Math.sin(tiltX);
  const czRot = Math.cos(tiltZ);
  const szRot = Math.sin(tiltZ);

  const rotateVec = (x: number, y: number, z: number): [number, number, number] => {
    // Rotate X then Z
    const y1 = y * cxRot - z * sxRot;
    const z1 = y * sxRot + z * cxRot;
    const x2 = x * czRot - y1 * szRot;
    const y2 = x * szRot + y1 * czRot;
    return [x2, y2, z1];
  };

  const sz = opts.thickness ?? Math.max(0.0035, opts.step * 0.16);
  const sy = overlap * dv;
  const [cx, cy, cz] = opts.center;

  for (let iv = 0; iv < vSteps; iv++) {
    const vNorm = (iv + 0.5) / vSteps;
    const v = vNorm * Math.PI * 2;
    const cosV = Math.cos(v);
    const sinV = Math.sin(v);

    const ringRadius = opts.majorRadius + opts.minorRadius * cosV;
    const ringCirc = 2 * Math.PI * ringRadius;
    const uSteps = Math.max(10, Math.round(ringCirc / spacingU));
    const du = ringCirc / uSteps;
    const sx = overlap * du;
    const stagger = (iv & 1) * 0.5;

    for (let iu = 0; iu < uSteps; iu++) {
      const uNorm = (iu + 0.5 + stagger) / uSteps;
      const u = uNorm * Math.PI * 2;
      const cosU = Math.cos(u);
      const sinU = Math.sin(u);

      // Local torus point & frame (torus lies in local XZ plane, symmetry axis Y)
      const lx = ringRadius * cosU;
      const ly = opts.minorRadius * sinV;
      const lz = ringRadius * sinU;

      const lnx = cosV * cosU;
      const lny = sinV;
      const lnz = cosV * sinU;

      // Tangent along major ring u
      const ltx = -sinU;
      const lty = 0;
      const ltz = cosU;

      // Tangent along minor ring v
      const lbx = -sinV * cosU;
      const lby = cosV;
      const lbz = -sinV * sinU;

      const [rx, ry, rz] = rotateVec(lx, ly, lz);
      const px = cx + rx;
      const py = cy + ry;
      const pz = cz + rz;

      const [nx, ny, nz] = rotateVec(lnx, lny, lnz);
      const [tx, ty, tz] = rotateVec(ltx, lty, ltz);
      const [bx, by, bz] = rotateVec(lbx, lby, lbz);

      const theta = 0.25 * Math.sin(u * 2 + v) + (rng() - 0.5) * 0.16;
      const cT = Math.cos(theta);
      const sT = Math.sin(theta);

      const e1x = tx * cT + bx * sT;
      const e1y = ty * cT + by * sT;
      const e1z = tz * cT + bz * sT;

      const e2x = -tx * sT + bx * cT;
      const e2y = -ty * sT + by * cT;
      const e2z = -tz * sT + bz * cT;

      const baseCol = opts.colorFn(uNorm % 1, vNorm, px, py, pz, rng);
      const valShift = 1 + (rng() - 0.5) * 2 * colorVariance;
      const sizeVar = 0.94 + rng() * 0.14;
      const seed = (rng() * 255) | 0;

      builder.addFromBasis(
        px,
        py,
        pz,
        opacity,
        sx * sizeVar,
        sy * sizeVar,
        sz,
        e1x,
        e1y,
        e1z,
        e2x,
        e2y,
        e2z,
        nx,
        ny,
        nz,
        clamp01(baseCol[0] * valShift),
        clamp01(baseCol[1] * valShift),
        clamp01(baseCol[2] * valShift),
        opts.roughness,
        opts.metallic,
        flags,
        seed,
        emissiveStrength
      );
    }
  }
}

export interface VolumetricPlumeOptions {
  baseCenter: [number, number, number];
  height: number;
  baseRadius: number;
  topRadius: number;
  count: number;
  densityScale: number;
  color: [number, number, number];
  extraFlags?: number;
}

/**
 * Generates an organic rising plume of large soft volumetric Gaussians (Condor et al. medium mode).
 */
export function addVolumetricPlume(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  opts: VolumetricPlumeOptions
): void {
  const [bx, by, bz] = opts.baseCenter;
  const count = Math.max(16, opts.count);
  const extraFlags = opts.extraFlags ?? 0;

  for (let i = 0; i < count; i++) {
    const t = Math.pow(rng(), 0.92);
    const y = by + t * opts.height;

    // Gentle S-curve curl as steam rises
    const driftX = 0.22 * Math.sin(t * Math.PI * 1.4) + 0.08 * t;
    const driftZ = -0.14 * Math.cos(t * Math.PI * 1.2) + 0.1;

    const radialSpread = opts.baseRadius + (opts.topRadius - opts.baseRadius) * Math.pow(t, 0.78);
    const angle = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng()) * radialSpread;

    const px = bx + driftX + Math.cos(angle) * rad;
    const pz = bz + driftZ + Math.sin(angle) * rad;

    // Larger, softer puffs near top; denser smaller puffs near grate
    const baseScale = (0.11 + 0.15 * t) * (0.82 + rng() * 0.42);
    const sx = baseScale * (0.9 + rng() * 0.35);
    const sy = baseScale * (1.05 + rng() * 0.4);
    const sz = baseScale * (0.9 + rng() * 0.35);

    // Taper extinction density at top and outer edges so edges blend smoothly
    const edgeFade = 1.0 - 0.55 * (rad / Math.max(0.05, radialSpread));
    const heightFade = Math.sin(Math.min(1, t * 1.1 + 0.1) * Math.PI * 0.85);
    const sigma0 = (0.35 + rng() * 0.32) * opts.densityScale * edgeFade * heightFade;

    // Random unit quaternion via uniform sampling
    const u1 = rng();
    const u2 = rng() * Math.PI * 2;
    const u3 = rng() * Math.PI * 2;
    const s1 = Math.sqrt(1 - u1);
    const s2 = Math.sqrt(u1);
    const qx = s1 * Math.sin(u2);
    const qy = s1 * Math.cos(u2);
    const qz = s2 * Math.sin(u3);
    const qw = s2 * Math.cos(u3);

    const tint = 0.92 + rng() * 0.14;
    const seed = (rng() * 255) | 0;

    builder.addFromQuat(
      px,
      y,
      pz,
      Math.max(0.06, sigma0),
      sx,
      sy,
      sz,
      qx,
      qy,
      qz,
      qw,
      clamp01(opts.color[0] * tint),
      clamp01(opts.color[1] * tint),
      clamp01(opts.color[2] * tint),
      0.9,
      0.0,
      FLAG_VOLUMETRIC | extraFlags,
      seed,
      0
    );
  }
}
