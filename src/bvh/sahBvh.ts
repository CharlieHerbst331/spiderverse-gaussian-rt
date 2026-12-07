import {
  FLAG_VOLUMETRIC,
  GAUSSIAN_BYTES,
  GAUSSIAN_FLOATS,
  type GaussianBufferData,
} from '../core/gaussian.ts';

export const BVH_NODE_FLOATS = 8;
export const BVH_NODE_BYTES = 32;

const MAX_BINS = 16;
const SMALL_BINS = 8;
const MAX_LEAF_SIZE = 4;
const EARLY_LEAF_THRESHOLD = 8;
const BALANCED_FALLBACK_DEPTH = 18;
const HARD_LEAF_DEPTH = 20;

export interface BVHBuildResult {
  nodesBuffer: ArrayBuffer;
  nodesF32: Float32Array;
  nodesU32: Uint32Array;
  reorderedGaussians: GaussianBufferData;
  nodeCount: number;
  leafCount: number;
  maxDepth: number;
  surfaceRootIdx: number;
  volumetricRootIdx: number;
  buildTimeMs: number;
}

interface BinScratch {
  binCount: Int32Array;
  binMinX: Float32Array;
  binMinY: Float32Array;
  binMinZ: Float32Array;
  binMaxX: Float32Array;
  binMaxY: Float32Array;
  binMaxZ: Float32Array;
  leftArea: Float32Array;
  leftCount: Int32Array;
  rightArea: Float32Array;
  rightCount: Int32Array;
  outCost: number;
  outBin: number;
}

function createBinScratch(maxBins: number): BinScratch {
  return {
    binCount: new Int32Array(maxBins),
    binMinX: new Float32Array(maxBins),
    binMinY: new Float32Array(maxBins),
    binMinZ: new Float32Array(maxBins),
    binMaxX: new Float32Array(maxBins),
    binMaxY: new Float32Array(maxBins),
    binMaxZ: new Float32Array(maxBins),
    leftArea: new Float32Array(maxBins - 1),
    leftCount: new Int32Array(maxBins - 1),
    rightArea: new Float32Array(maxBins - 1),
    rightCount: new Int32Array(maxBins - 1),
    outCost: Infinity,
    outBin: -1,
  };
}

function evalAxisBins(
  bounds: Float32Array,
  indices: Uint32Array,
  first: number,
  end: number,
  axis: number,
  cMin: number,
  scale: number,
  numBins: number,
  parentHalfArea: number,
  scratch: BinScratch
): void {
  const {
    binCount,
    binMinX,
    binMinY,
    binMinZ,
    binMaxX,
    binMaxY,
    binMaxZ,
    leftArea,
    leftCount,
    rightArea,
    rightCount,
  } = scratch;

  for (let b = 0; b < numBins; b++) {
    binCount[b] = 0;
    binMinX[b] = Infinity;
    binMinY[b] = Infinity;
    binMinZ[b] = Infinity;
    binMaxX[b] = -Infinity;
    binMaxY[b] = -Infinity;
    binMaxZ[b] = -Infinity;
  }

  const minOff = axis;
  const maxOff = axis + 3;

  for (let i = first; i < end; i++) {
    const b = indices[i] * 6;
    let bin = ((bounds[b + minOff] + bounds[b + maxOff] - cMin) * scale) | 0;
    if (bin >= numBins) bin = numBins - 1;
    else if (bin < 0) bin = 0;

    binCount[bin]++;
    const lx = bounds[b];
    const ly = bounds[b + 1];
    const lz = bounds[b + 2];
    const ux = bounds[b + 3];
    const uy = bounds[b + 4];
    const uz = bounds[b + 5];
    if (lx < binMinX[bin]) binMinX[bin] = lx;
    if (ly < binMinY[bin]) binMinY[bin] = ly;
    if (lz < binMinZ[bin]) binMinZ[bin] = lz;
    if (ux > binMaxX[bin]) binMaxX[bin] = ux;
    if (uy > binMaxY[bin]) binMaxY[bin] = uy;
    if (uz > binMaxZ[bin]) binMaxZ[bin] = uz;
  }

  let acc = 0;
  let lx = Infinity;
  let ly = Infinity;
  let lz = Infinity;
  let ux = -Infinity;
  let uy = -Infinity;
  let uz = -Infinity;

  for (let b = 0; b < numBins - 1; b++) {
    const c = binCount[b];
    acc += c;
    if (c > 0) {
      if (binMinX[b] < lx) lx = binMinX[b];
      if (binMinY[b] < ly) ly = binMinY[b];
      if (binMinZ[b] < lz) lz = binMinZ[b];
      if (binMaxX[b] > ux) ux = binMaxX[b];
      if (binMaxY[b] > uy) uy = binMaxY[b];
      if (binMaxZ[b] > uz) uz = binMaxZ[b];
    }
    leftCount[b] = acc;
    leftArea[b] = acc > 0 ? (ux - lx) * (uy - ly) + (uy - ly) * (uz - lz) + (uz - lz) * (ux - lx) : 0;
  }

  acc = 0;
  lx = Infinity;
  ly = Infinity;
  lz = Infinity;
  ux = -Infinity;
  uy = -Infinity;
  uz = -Infinity;

  for (let b = numBins - 1; b >= 1; b--) {
    const c = binCount[b];
    acc += c;
    if (c > 0) {
      if (binMinX[b] < lx) lx = binMinX[b];
      if (binMinY[b] < ly) ly = binMinY[b];
      if (binMinZ[b] < lz) lz = binMinZ[b];
      if (binMaxX[b] > ux) ux = binMaxX[b];
      if (binMaxY[b] > uy) uy = binMaxY[b];
      if (binMaxZ[b] > uz) uz = binMaxZ[b];
    }
    const idx = b - 1;
    rightCount[idx] = acc;
    rightArea[idx] = acc > 0 ? (ux - lx) * (uy - ly) + (uy - ly) * (uz - lz) + (uz - lz) * (ux - lx) : 0;
  }

  let bestCost = Infinity;
  let bestBin = -1;
  for (let b = 0; b < numBins - 1; b++) {
    const lc = leftCount[b];
    const rc = rightCount[b];
    if (lc === 0 || rc === 0) continue;
    const cost = 0.25 * parentHalfArea + lc * leftArea[b] + rc * rightArea[b];
    if (cost < bestCost) {
      bestCost = cost;
      bestBin = b;
    }
  }

  scratch.outCost = bestCost;
  scratch.outBin = bestBin;
}

/**
 * Builds a flat 32-byte-per-node Binned SAH-BVH over exact 3-sigma world-space
 * Gaussian ellipsoid AABBs, splitting surface brushstrokes and volumetric media at
 * the root so mist clouds never bloat surface AABBs, and reordering Gaussians into leaf order.
 */
export function buildGaussianSAHBVH(gaussians: GaussianBufferData): BVHBuildResult {
  const tStart = performance.now();
  const n = gaussians.count;

  if (n === 0) {
    const emptyNodes = new ArrayBuffer(BVH_NODE_BYTES);
    return {
      nodesBuffer: emptyNodes,
      nodesF32: new Float32Array(emptyNodes),
      nodesU32: new Uint32Array(emptyNodes),
      reorderedGaussians: gaussians,
      nodeCount: 1,
      leafCount: 1,
      maxDepth: 0,
      surfaceRootIdx: 0,
      volumetricRootIdx: 0xffffffff,
      buildTimeMs: performance.now() - tStart,
    };
  }

  const srcF32 = gaussians.f32;
  const srcU32 = gaussians.u32;
  const bounds = new Float32Array(n * 6);
  const indices = new Uint32Array(n);

  let loSurf = 0;
  let hiVol = n - 1;

  let rootMinX = Infinity;
  let rootMinY = Infinity;
  let rootMinZ = Infinity;
  let rootMaxX = -Infinity;
  let rootMaxY = -Infinity;
  let rootMaxZ = -Infinity;

  for (let i = 0; i < n; i++) {
    const base = i * GAUSSIAN_FLOATS;
    const flags = (srcU32[base + 7] >>> 16) & 0xff;
    if ((flags & FLAG_VOLUMETRIC) !== 0) {
      indices[hiVol--] = i;
    } else {
      indices[loSurf++] = i;
    }

    const mx = srcF32[base];
    const my = srcF32[base + 1];
    const mz = srcF32[base + 2];

    const sx = srcF32[base + 4];
    const sy = srcF32[base + 5];
    const sz = srcF32[base + 6];

    const qx = srcF32[base + 8];
    const qy = srcF32[base + 9];
    const qz = srcF32[base + 10];
    const qw = srcF32[base + 11];

    const xx = qx * qx;
    const yy = qy * qy;
    const zz = qz * qz;
    const xy = qx * qy;
    const xz = qx * qz;
    const yz = qy * qz;
    const wx = qw * qx;
    const wy = qw * qy;
    const wz = qw * qz;

    const e1x = 1 - 2 * (yy + zz);
    const e1y = 2 * (xy + wz);
    const e1z = 2 * (xz - wy);

    const e2x = 2 * (xy - wz);
    const e2y = 1 - 2 * (xx + zz);
    const e2z = 2 * (yz + wx);

    const e3x = 2 * (xz + wy);
    const e3y = 2 * (yz - wx);
    const e3z = 1 - 2 * (xx + yy);

    const extX = 3.0 * Math.sqrt(e1x * e1x * sx * sx + e2x * e2x * sy * sy + e3x * e3x * sz * sz);
    const extY = 3.0 * Math.sqrt(e1y * e1y * sx * sx + e2y * e2y * sy * sy + e3y * e3y * sz * sz);
    const extZ = 3.0 * Math.sqrt(e1z * e1z * sx * sx + e2z * e2z * sy * sy + e3z * e3z * sz * sz);

    const lx = mx - extX;
    const ly = my - extY;
    const lz = mz - extZ;
    const ux = mx + extX;
    const uy = my + extY;
    const uz = mz + extZ;

    const b = i * 6;
    bounds[b] = lx;
    bounds[b + 1] = ly;
    bounds[b + 2] = lz;
    bounds[b + 3] = ux;
    bounds[b + 4] = uy;
    bounds[b + 5] = uz;

    if (lx < rootMinX) rootMinX = lx;
    if (ly < rootMinY) rootMinY = ly;
    if (lz < rootMinZ) rootMinZ = lz;
    if (ux > rootMaxX) rootMaxX = ux;
    if (uy > rootMaxY) rootMaxY = uy;
    if (uz > rootMaxZ) rootMaxZ = uz;
  }

  const surfCount = loSurf;
  const volCount = n - surfCount;

  const maxNodes = Math.max(4, 2 * n + 2);
  const rawNodes = new ArrayBuffer(maxNodes * BVH_NODE_BYTES);
  const nodesF32 = new Float32Array(rawNodes);
  const nodesU32 = new Uint32Array(rawNodes);

  const scratch = createBinScratch(MAX_BINS);
  const stackNode = new Int32Array(256);
  const stackFirst = new Int32Array(256);
  const stackCount = new Int32Array(256);
  const stackDepth = new Int32Array(256);

  let usedNodes = 1;
  let leafCount = 0;
  let maxDepth = 0;
  let surfaceRootIdx = 0;
  let volumetricRootIdx = 0xffffffff;
  let sp = 0;

  if (surfCount > 0 && volCount > 0) {
    // Unified root node 0 splits surface subtree (node 1) and volumetric subtree (node 2)
    nodesF32[0] = rootMinX;
    nodesF32[1] = rootMinY;
    nodesF32[2] = rootMinZ;
    nodesU32[3] = 1;
    nodesF32[4] = rootMaxX;
    nodesF32[5] = rootMaxY;
    nodesF32[6] = rootMaxZ;
    nodesU32[7] = 0;

    surfaceRootIdx = 1;
    volumetricRootIdx = 2;
    usedNodes = 3;

    stackNode[sp] = 2;
    stackFirst[sp] = surfCount;
    stackCount[sp] = volCount;
    stackDepth[sp] = 1;
    sp++;

    stackNode[sp] = 1;
    stackFirst[sp] = 0;
    stackCount[sp] = surfCount;
    stackDepth[sp] = 1;
    sp++;
  } else {
    surfaceRootIdx = surfCount > 0 ? 0 : 0xffffffff;
    volumetricRootIdx = volCount > 0 ? 0 : 0xffffffff;
    stackNode[0] = 0;
    stackFirst[0] = 0;
    stackCount[0] = n;
    stackDepth[0] = 0;
    sp = 1;
  }

  while (sp > 0) {
    sp--;
    const nodeIdx = stackNode[sp];
    const first = stackFirst[sp];
    const count = stackCount[sp];
    const depth = stackDepth[sp];
    const end = first + count;

    if (depth > maxDepth) maxDepth = depth;

    let bMinX = Infinity;
    let bMinY = Infinity;
    let bMinZ = Infinity;
    let bMaxX = -Infinity;
    let bMaxY = -Infinity;
    let bMaxZ = -Infinity;

    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMinZ = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;
    let cMaxZ = -Infinity;

    for (let i = first; i < end; i++) {
      const b = indices[i] * 6;
      const lx = bounds[b];
      const ly = bounds[b + 1];
      const lz = bounds[b + 2];
      const ux = bounds[b + 3];
      const uy = bounds[b + 4];
      const uz = bounds[b + 5];

      if (lx < bMinX) bMinX = lx;
      if (ly < bMinY) bMinY = ly;
      if (lz < bMinZ) bMinZ = lz;
      if (ux > bMaxX) bMaxX = ux;
      if (uy > bMaxY) bMaxY = uy;
      if (uz > bMaxZ) bMaxZ = uz;

      const cx = lx + ux;
      const cy = ly + uy;
      const cz = lz + uz;
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const nBase = nodeIdx * BVH_NODE_FLOATS;
    nodesF32[nBase] = bMinX;
    nodesF32[nBase + 1] = bMinY;
    nodesF32[nBase + 2] = bMinZ;
    nodesF32[nBase + 4] = bMaxX;
    nodesF32[nBase + 5] = bMaxY;
    nodesF32[nBase + 6] = bMaxZ;

    if (count <= MAX_LEAF_SIZE || depth >= HARD_LEAF_DEPTH) {
      nodesU32[nBase + 3] = first;
      nodesU32[nBase + 7] = count;
      leafCount++;
      continue;
    }

    const parentHalfArea = Math.max(
      1e-12,
      (bMaxX - bMinX) * (bMaxY - bMinY) +
        (bMaxY - bMinY) * (bMaxZ - bMinZ) +
        (bMaxZ - bMinZ) * (bMaxX - bMinX)
    );

    const extX = cMaxX - cMinX;
    const extY = cMaxY - cMinY;
    const extZ = cMaxZ - cMinZ;
    const longAxis = extX >= extY && extX >= extZ ? 0 : extY >= extZ ? 1 : 2;
    const longSpan = longAxis === 0 ? extX : longAxis === 1 ? extY : extZ;

    let splitMid = -1;

    if (depth < BALANCED_FALLBACK_DEPTH && count > 48 && longSpan > 2e-6) {
      let bestCost = Infinity;
      let bestAxis = -1;
      let bestBin = -1;
      let bestCMin = 0;
      let bestScale = 0;
      const numBins = count > 768 ? MAX_BINS : SMALL_BINS;

      if (count > 1024) {
        for (let axis = 0; axis < 3; axis++) {
          const span = axis === 0 ? extX : axis === 1 ? extY : extZ;
          if (span <= 2e-6) continue;
          const cMin = axis === 0 ? cMinX : axis === 1 ? cMinY : cMinZ;
          const scale = numBins / span;
          evalAxisBins(bounds, indices, first, end, axis, cMin, scale, numBins, parentHalfArea, scratch);
          if (scratch.outBin !== -1 && scratch.outCost < bestCost) {
            bestCost = scratch.outCost;
            bestAxis = axis;
            bestBin = scratch.outBin;
            bestCMin = cMin;
            bestScale = scale;
          }
        }
      } else {
        const cMin = longAxis === 0 ? cMinX : longAxis === 1 ? cMinY : cMinZ;
        const scale = numBins / longSpan;
        evalAxisBins(bounds, indices, first, end, longAxis, cMin, scale, numBins, parentHalfArea, scratch);
        if (scratch.outBin !== -1) {
          bestCost = scratch.outCost;
          bestAxis = longAxis;
          bestBin = scratch.outBin;
          bestCMin = cMin;
          bestScale = scale;
        }
      }

      const leafCost = count * parentHalfArea;
      if (bestAxis !== -1 && (bestCost < leafCost || count > EARLY_LEAF_THRESHOLD)) {
        const minOff = bestAxis;
        const maxOff = bestAxis + 3;
        let lo = first;
        let hi = end - 1;
        while (lo <= hi) {
          const p = indices[lo];
          const bIdx = p * 6;
          let bin = ((bounds[bIdx + minOff] + bounds[bIdx + maxOff] - bestCMin) * bestScale) | 0;
          if (bin >= numBins) bin = numBins - 1;
          else if (bin < 0) bin = 0;
          if (bin <= bestBin) {
            lo++;
          } else {
            indices[lo] = indices[hi];
            indices[hi] = p;
            hi--;
          }
        }
        if (lo > first && lo < end) {
          splitMid = lo;
        }
      } else if (bestAxis !== -1 && bestCost >= leafCost && count <= EARLY_LEAF_THRESHOLD) {
        nodesU32[nBase + 3] = first;
        nodesU32[nBase + 7] = count;
        leafCount++;
        continue;
      }
    }

    if (splitMid === -1) {
      if (longSpan > 2e-6) {
        const midVal =
          0.5 *
          ((longAxis === 0 ? cMinX : longAxis === 1 ? cMinY : cMinZ) +
            (longAxis === 0 ? cMaxX : longAxis === 1 ? cMaxY : cMaxZ));
        const minOff = longAxis;
        const maxOff = longAxis + 3;
        let lo = first;
        let hi = end - 1;
        while (lo <= hi) {
          const p = indices[lo];
          const bIdx = p * 6;
          if (bounds[bIdx + minOff] + bounds[bIdx + maxOff] < midVal) {
            lo++;
          } else {
            indices[lo] = indices[hi];
            indices[hi] = p;
            hi--;
          }
        }
        if (lo > first && lo < end) {
          splitMid = lo;
        }
      }
      if (splitMid === -1) {
        splitMid = first + (count >> 1);
      }
    }

    const leftChildIdx = usedNodes;
    const rightChildIdx = usedNodes + 1;
    usedNodes += 2;

    nodesU32[nBase + 3] = leftChildIdx;
    nodesU32[nBase + 7] = 0;

    const leftCnt = splitMid - first;
    const rightCnt = end - splitMid;
    const nextDepth = depth + 1;

    if (leftCnt >= rightCnt) {
      stackNode[sp] = leftChildIdx;
      stackFirst[sp] = first;
      stackCount[sp] = leftCnt;
      stackDepth[sp] = nextDepth;
      sp++;

      stackNode[sp] = rightChildIdx;
      stackFirst[sp] = splitMid;
      stackCount[sp] = rightCnt;
      stackDepth[sp] = nextDepth;
      sp++;
    } else {
      stackNode[sp] = rightChildIdx;
      stackFirst[sp] = splitMid;
      stackCount[sp] = rightCnt;
      stackDepth[sp] = nextDepth;
      sp++;

      stackNode[sp] = leftChildIdx;
      stackFirst[sp] = first;
      stackCount[sp] = leftCnt;
      stackDepth[sp] = nextDepth;
      sp++;
    }
  }

  // Reorder 64-byte Gaussian buffer into contiguous BVH leaf order
  const reorderedBuf = new ArrayBuffer(n * GAUSSIAN_BYTES);
  const srcF64 = new Float64Array(gaussians.buffer);
  const dstF64 = new Float64Array(reorderedBuf);

  for (let i = 0; i < n; i++) {
    const s = indices[i] * 8;
    const d = i * 8;
    dstF64[d] = srcF64[s];
    dstF64[d + 1] = srcF64[s + 1];
    dstF64[d + 2] = srcF64[s + 2];
    dstF64[d + 3] = srcF64[s + 3];
    dstF64[d + 4] = srcF64[s + 4];
    dstF64[d + 5] = srcF64[s + 5];
    dstF64[d + 6] = srcF64[s + 6];
    dstF64[d + 7] = srcF64[s + 7];
  }

  const trimmedNodes = rawNodes.slice(0, usedNodes * BVH_NODE_BYTES);

  return {
    nodesBuffer: trimmedNodes,
    nodesF32: new Float32Array(trimmedNodes),
    nodesU32: new Uint32Array(trimmedNodes),
    reorderedGaussians: {
      buffer: reorderedBuf,
      f32: new Float32Array(reorderedBuf),
      u32: new Uint32Array(reorderedBuf),
      count: n,
    },
    nodeCount: usedNodes,
    leafCount,
    maxDepth,
    surfaceRootIdx,
    volumetricRootIdx,
    buildTimeMs: performance.now() - tStart,
  };
}
