export const GAUSSIAN_FLOATS = 16;
export const GAUSSIAN_BYTES = 64;

export const FLAG_VOLUMETRIC = 1 << 0;
export const FLAG_EMISSIVE = 1 << 1;
export const FLAG_REFLECTIVE = 1 << 2;
export const FLAG_NO_SHADOW_CAST = 1 << 3;
export const FLAG_WORLD_B = 1 << 4;
export const FLAG_PORTAL_RIM = 1 << 5;

export interface GaussianBufferData {
  buffer: ArrayBuffer;
  f32: Float32Array;
  u32: Uint32Array;
  count: number;
}

/**
 * Packs scalar roughness [0,1], metallic [0,1], 8-bit flags, and 8-bit deterministic
 * strokeSeed into a single 32-bit unsigned integer matching WGSL unpacking.
 */
export function packMaterial(
  roughness: number,
  metallic: number,
  flags: number,
  strokeSeed: number
): number {
  const r = Math.max(0, Math.min(255, Math.round(roughness * 255))) & 0xff;
  const m = Math.max(0, Math.min(255, Math.round(metallic * 255))) & 0xff;
  const f = flags & 0xff;
  const s = strokeSeed & 0xff;
  return (r | (m << 8) | (f << 16) | (s << 24)) >>> 0;
}

/**
 * Converts an orthonormal right-handed basis R = [e1, e2, e3] (columns in world space)
 * into a unit quaternion (qx, qy, qz, qw) stored at out[offset..offset+3].
 */
export function quatFromBasis(
  e1x: number,
  e1y: number,
  e1z: number,
  e2x: number,
  e2y: number,
  e2z: number,
  e3x: number,
  e3y: number,
  e3z: number,
  out: Float32Array,
  offset: number
): void {
  // Ensure right-handed orthonormalization against minor numerical drift
  // e3 = normalize(e3), e1 = normalize(e1 - dot(e1, e3)*e3), e2 = cross(e3, e1)
  let nzLen = Math.hypot(e3x, e3y, e3z);
  if (nzLen < 1e-8) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    out[offset + 3] = 1;
    return;
  }
  const invZ = 1 / nzLen;
  const r02 = e3x * invZ;
  const r12 = e3y * invZ;
  const r22 = e3z * invZ;

  const proj = e1x * r02 + e1y * r12 + e1z * r22;
  let t1x = e1x - proj * r02;
  let t1y = e1y - proj * r12;
  let t1z = e1z - proj * r22;
  let t1Len = Math.hypot(t1x, t1y, t1z);
  if (t1Len < 1e-8) {
    // Fallback tangent orthogonal to e3
    if (Math.abs(r02) < 0.9) {
      t1x = 0;
      t1y = r22;
      t1z = -r12;
    } else {
      t1x = -r22;
      t1y = 0;
      t1z = r02;
    }
    t1Len = Math.hypot(t1x, t1y, t1z);
  }
  const inv1 = 1 / t1Len;
  let r00 = t1x * inv1;
  let r10 = t1y * inv1;
  let r20 = t1z * inv1;

  // Right-handed e2 = e3 x e1; if incoming e2 points opposite, flip e1 and e2 together
  // so outward normal e3 stays intact and det(R) = +1.
  let r01 = r12 * r20 - r22 * r10;
  let r11 = r22 * r00 - r02 * r20;
  let r21 = r02 * r10 - r12 * r00;
  if (r01 * e2x + r11 * e2y + r21 * e2z < 0) {
    r00 = -r00;
    r10 = -r10;
    r20 = -r20;
    r01 = -r01;
    r11 = -r11;
    r21 = -r21;
  }

  const trace = r00 + r11 + r22;
  let qx: number;
  let qy: number;
  let qz: number;
  let qw: number;

  if (trace > 0) {
    const s = Math.sqrt(trace + 1.0) * 2;
    qw = 0.25 * s;
    qx = (r21 - r12) / s;
    qy = (r02 - r20) / s;
    qz = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const s = Math.sqrt(1.0 + r00 - r11 - r22) * 2;
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = Math.sqrt(1.0 + r11 - r00 - r22) * 2;
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = Math.sqrt(1.0 + r22 - r00 - r11) * 2;
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }

  const invQ = 1 / Math.hypot(qx, qy, qz, qw);
  out[offset] = qx * invQ;
  out[offset + 1] = qy * invQ;
  out[offset + 2] = qz * invQ;
  out[offset + 3] = qw * invQ;
}

/**
 * Computes the exact tight world-space 3-sigma ellipsoid AABB for Gaussian `idx`.
 * Writes [minX, minY, minZ, maxX, maxY, maxZ] into `outMinMax` at `outOffset`.
 */
export function computeGaussianAABB(
  f32: Float32Array,
  idx: number,
  outMinMax: Float32Array,
  outOffset = 0
): void {
  const base = idx * GAUSSIAN_FLOATS;
  const mx = f32[base];
  const my = f32[base + 1];
  const mz = f32[base + 2];

  const sx = f32[base + 4];
  const sy = f32[base + 5];
  const sz = f32[base + 6];

  const qx = f32[base + 8];
  const qy = f32[base + 9];
  const qz = f32[base + 10];
  const qw = f32[base + 11];

  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  // Columns of rotation matrix R = [e1, e2, e3]
  const e1x = 1 - 2 * (yy + zz);
  const e1y = 2 * (xy + wz);
  const e1z = 2 * (xz - wy);

  const e2x = 2 * (xy - wz);
  const e2y = 1 - 2 * (xx + zz);
  const e2z = 2 * (yz + wx);

  const e3x = 2 * (xz + wy);
  const e3y = 2 * (yz - wx);
  const e3z = 1 - 2 * (xx + yy);

  const a1x = e1x * sx;
  const a2x = e2x * sy;
  const a3x = e3x * sz;
  const extX = 3.0 * Math.sqrt(a1x * a1x + a2x * a2x + a3x * a3x);

  const a1y = e1y * sx;
  const a2y = e2y * sy;
  const a3y = e3y * sz;
  const extY = 3.0 * Math.sqrt(a1y * a1y + a2y * a2y + a3y * a3y);

  const a1z = e1z * sx;
  const a2z = e2z * sy;
  const a3z = e3z * sz;
  const extZ = 3.0 * Math.sqrt(a1z * a1z + a2z * a2z + a3z * a3z);

  outMinMax[outOffset] = mx - extX;
  outMinMax[outOffset + 1] = my - extY;
  outMinMax[outOffset + 2] = mz - extZ;
  outMinMax[outOffset + 3] = mx + extX;
  outMinMax[outOffset + 4] = my + extY;
  outMinMax[outOffset + 5] = mz + extZ;
}

/**
 * Zero-object flat typed-array builder for 64-byte packed Gaussian primitives.
 */
export class GaussianBufferBuilder {
  private capacity: number;
  private buffer: ArrayBuffer;
  private f32: Float32Array;
  private u32: Uint32Array;
  private count = 0;

  constructor(initialCapacity = 16384) {
    this.capacity = Math.max(64, initialCapacity);
    this.buffer = new ArrayBuffer(this.capacity * GAUSSIAN_BYTES);
    this.f32 = new Float32Array(this.buffer);
    this.u32 = new Uint32Array(this.buffer);
  }

  get size(): number {
    return this.count;
  }

  private ensureCapacity(required: number): void {
    if (required <= this.capacity) return;
    let nextCap = this.capacity;
    while (nextCap < required) nextCap *= 2;
    const nextBuf = new ArrayBuffer(nextCap * GAUSSIAN_BYTES);
    new Uint8Array(nextBuf).set(new Uint8Array(this.buffer, 0, this.count * GAUSSIAN_BYTES));
    this.capacity = nextCap;
    this.buffer = nextBuf;
    this.f32 = new Float32Array(this.buffer);
    this.u32 = new Uint32Array(this.buffer);
  }

  /**
   * Appends a Gaussian primitive directly from an orthonormal basis [e1, e2, e3].
   * Scales are clamped to >= 1e-4 to prevent singular covariance matrices.
   */
  addFromBasis(
    px: number,
    py: number,
    pz: number,
    opacity: number,
    sx: number,
    sy: number,
    sz: number,
    e1x: number,
    e1y: number,
    e1z: number,
    e2x: number,
    e2y: number,
    e2z: number,
    e3x: number,
    e3y: number,
    e3z: number,
    r: number,
    g: number,
    b: number,
    roughness: number,
    metallic: number,
    flags: number,
    strokeSeed: number,
    emissiveStrength = 0
  ): number {
    const idx = this.count;
    this.ensureCapacity(idx + 1);
    const base = idx * GAUSSIAN_FLOATS;

    this.f32[base] = px;
    this.f32[base + 1] = py;
    this.f32[base + 2] = pz;
    this.f32[base + 3] = opacity;

    this.f32[base + 4] = Math.max(1e-4, sx);
    this.f32[base + 5] = Math.max(1e-4, sy);
    this.f32[base + 6] = Math.max(1e-4, sz);
    this.u32[base + 7] = packMaterial(roughness, metallic, flags, strokeSeed);

    quatFromBasis(e1x, e1y, e1z, e2x, e2y, e2z, e3x, e3y, e3z, this.f32, base + 8);

    this.f32[base + 12] = r;
    this.f32[base + 13] = g;
    this.f32[base + 14] = b;
    this.f32[base + 15] = emissiveStrength;

    this.count = idx + 1;
    return idx;
  }

  /**
   * Appends a Gaussian primitive directly from a unit quaternion (qx, qy, qz, qw).
   */
  addFromQuat(
    px: number,
    py: number,
    pz: number,
    opacity: number,
    sx: number,
    sy: number,
    sz: number,
    qx: number,
    qy: number,
    qz: number,
    qw: number,
    r: number,
    g: number,
    b: number,
    roughness: number,
    metallic: number,
    flags: number,
    strokeSeed: number,
    emissiveStrength = 0
  ): number {
    const idx = this.count;
    this.ensureCapacity(idx + 1);
    const base = idx * GAUSSIAN_FLOATS;

    this.f32[base] = px;
    this.f32[base + 1] = py;
    this.f32[base + 2] = pz;
    this.f32[base + 3] = opacity;

    this.f32[base + 4] = Math.max(1e-4, sx);
    this.f32[base + 5] = Math.max(1e-4, sy);
    this.f32[base + 6] = Math.max(1e-4, sz);
    this.u32[base + 7] = packMaterial(roughness, metallic, flags, strokeSeed);

    const invQ = 1 / Math.max(1e-8, Math.hypot(qx, qy, qz, qw));
    this.f32[base + 8] = qx * invQ;
    this.f32[base + 9] = qy * invQ;
    this.f32[base + 10] = qz * invQ;
    this.f32[base + 11] = qw * invQ;

    this.f32[base + 12] = r;
    this.f32[base + 13] = g;
    this.f32[base + 14] = b;
    this.f32[base + 15] = emissiveStrength;

    this.count = idx + 1;
    return idx;
  }

  /**
   * Returns a tightly sized GaussianBufferData ready for BVH construction and GPU upload.
   */
  build(): GaussianBufferData {
    const byteLength = this.count * GAUSSIAN_BYTES;
    const trimmed = this.buffer.slice(0, byteLength);
    return {
      buffer: trimmed,
      f32: new Float32Array(trimmed),
      u32: new Uint32Array(trimmed),
      count: this.count,
    };
  }
}
