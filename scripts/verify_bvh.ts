const assert = {
  ok(cond: unknown, msg: string): void {
    if (!cond) throw new Error(msg);
  },
  equal<T>(actual: T, expected: T, msg: string): void {
    if (actual !== expected) {
      throw new Error(`${msg} (expected ${String(expected)}, got ${String(actual)})`);
    }
  },
};
import fs from 'node:fs';
import path from 'node:path';
import { BVH_NODE_BYTES, BVH_NODE_FLOATS, buildGaussianSAHBVH, type BVHBuildResult } from '../src/bvh/sahBvh.ts';
import {
  computeGaussianAABB,
  GAUSSIAN_BYTES,
  GAUSSIAN_FLOATS,
  type GaussianBufferData,
} from '../src/core/gaussian.ts';
import { buildGate1ValidationScene, type DensityPresetId } from '../src/scenes/gate1ValidationScene.ts';
import { buildMidnightAlleyScene } from '../src/scenes/midnightAlleyScene.ts';
import { buildNeonAlleyScene } from '../src/scenes/neonAlleyScene.ts';
import { parse3DGSPly } from '../src/scenes/plyLoader.ts';
import { buildPortalScene } from '../src/scenes/portalScene.ts';

function intersectAABB(
  ro: [number, number, number],
  invD: [number, number, number],
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  tMinRay: number,
  tMaxRay: number
): boolean {
  const tx0 = (minX - ro[0]) * invD[0];
  const tx1 = (maxX - ro[0]) * invD[0];
  const ty0 = (minY - ro[1]) * invD[1];
  const ty1 = (maxY - ro[1]) * invD[1];
  const tz0 = (minZ - ro[2]) * invD[2];
  const tz1 = (maxZ - ro[2]) * invD[2];

  const tEnter = Math.max(tMinRay, Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
  const tExit = Math.min(tMaxRay, Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));
  return tEnter <= tExit;
}

function testRayEllipsoid(
  ro: [number, number, number],
  rd: [number, number, number],
  f32: Float32Array,
  idx: number
): boolean {
  const base = idx * GAUSSIAN_FLOATS;
  const rx = ro[0] - f32[base];
  const ry = ro[1] - f32[base + 1];
  const rz = ro[2] - f32[base + 2];

  const invSx = 1 / Math.max(1e-4, f32[base + 4]);
  const invSy = 1 / Math.max(1e-4, f32[base + 5]);
  const invSz = 1 / Math.max(1e-4, f32[base + 6]);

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

  const e1x = 1 - 2 * (yy + zz);
  const e1y = 2 * (xy + wz);
  const e1z = 2 * (xz - wy);

  const e2x = 2 * (xy - wz);
  const e2y = 1 - 2 * (xx + zz);
  const e2z = 2 * (yz + wx);

  const e3x = 2 * (xz + wy);
  const e3y = 2 * (yz - wx);
  const e3z = 1 - 2 * (xx + yy);

  const ox = (e1x * rx + e1y * ry + e1z * rz) * invSx;
  const oy = (e2x * rx + e2y * ry + e2z * rz) * invSy;
  const oz = (e3x * rx + e3y * ry + e3z * rz) * invSz;

  const dx = (e1x * rd[0] + e1y * rd[1] + e1z * rd[2]) * invSx;
  const dy = (e2x * rd[0] + e2y * rd[1] + e2z * rd[2]) * invSy;
  const dz = (e3x * rd[0] + e3y * rd[1] + e3z * rd[2]) * invSz;

  const a = dx * dx + dy * dy + dz * dz;
  if (a <= 1e-12) return false;
  const b = ox * dx + oy * dy + oz * dz;
  const tStar = -b / a;
  const qxPerp = ox + tStar * dx;
  const qyPerp = oy + tStar * dy;
  const qzPerp = oz + tStar * dz;
  const dPerp2 = qxPerp * qxPerp + qyPerp * qyPerp + qzPerp * qzPerp;
  if (dPerp2 >= 9.0) return false;

  const halfSpan = Math.sqrt((9.0 - dPerp2) / a);
  const t0 = Math.max(tStar - halfSpan, 0.001);
  const t1 = Math.min(tStar + halfSpan, 1e20);
  return t1 > t0;
}

function verifySceneBVH(
  scene: 'courtyard' | 'alley' | 'midnight' | 'portal',
  density: DensityPresetId
): {
  gaussians: GaussianBufferData;
  bvh: BVHBuildResult;
} {
  const built =
    scene === 'alley'
      ? buildNeonAlleyScene(density)
      : scene === 'midnight'
        ? buildMidnightAlleyScene(density)
        : scene === 'portal'
          ? buildPortalScene(density)
          : buildGate1ValidationScene(density);
  // Warm build once then measure clean JIT timing as well
  const bvh = buildGaussianSAHBVH(built.gaussians);
  const g = bvh.reorderedGaussians;

  assert.equal(g.buffer.byteLength, g.count * GAUSSIAN_BYTES, '64-byte Gaussian stride mismatch');
  assert.equal(bvh.nodesBuffer.byteLength, bvh.nodeCount * BVH_NODE_BYTES, '32-byte BVH stride mismatch');
  assert.ok(bvh.maxDepth <= 20, `BVH maxDepth=${bvh.maxDepth} expected <= 20`);

  const visited = new Uint8Array(g.count);
  const aabbScratch = new Float32Array(6);
  const stack: Array<{ node: number; depth: number }> = [{ node: 0, depth: 0 }];
  let observedLeaves = 0;
  let observedMaxDepth = 0;

  while (stack.length > 0) {
    const { node, depth } = stack.pop()!;
    if (depth > observedMaxDepth) observedMaxDepth = depth;
    const base = node * BVH_NODE_FLOATS;
    const minX = bvh.nodesF32[base];
    const minY = bvh.nodesF32[base + 1];
    const minZ = bvh.nodesF32[base + 2];
    const leftOrFirst = bvh.nodesU32[base + 3];
    const maxX = bvh.nodesF32[base + 4];
    const maxY = bvh.nodesF32[base + 5];
    const maxZ = bvh.nodesF32[base + 6];
    const primCount = bvh.nodesU32[base + 7];

    if (primCount > 0) {
      observedLeaves++;
      for (let i = leftOrFirst; i < leftOrFirst + primCount; i++) {
        assert.ok(i < g.count, `Primitive index ${i} out of bounds`);
        assert.equal(visited[i], 0, `Duplicate primitive ${i} in BVH leaves`);
        visited[i] = 1;

        computeGaussianAABB(g.f32, i, aabbScratch, 0);
        assert.ok(aabbScratch[0] >= minX - 1e-5, `Leaf minX violation at prim ${i}`);
        assert.ok(aabbScratch[1] >= minY - 1e-5, `Leaf minY violation at prim ${i}`);
        assert.ok(aabbScratch[2] >= minZ - 1e-5, `Leaf minZ violation at prim ${i}`);
        assert.ok(aabbScratch[3] <= maxX + 1e-5, `Leaf maxX violation at prim ${i}`);
        assert.ok(aabbScratch[4] <= maxY + 1e-5, `Leaf maxY violation at prim ${i}`);
        assert.ok(aabbScratch[5] <= maxZ + 1e-5, `Leaf maxZ violation at prim ${i}`);
      }
    } else {
      const leftIdx = leftOrFirst;
      const rightIdx = leftOrFirst + 1;
      assert.ok(rightIdx < bvh.nodeCount, `Child index ${rightIdx} out of bounds`);

      for (const childIdx of [leftIdx, rightIdx]) {
        const cBase = childIdx * BVH_NODE_FLOATS;
        assert.ok(bvh.nodesF32[cBase] >= minX - 1e-5, `Child minX outside parent at ${childIdx}`);
        assert.ok(bvh.nodesF32[cBase + 1] >= minY - 1e-5, `Child minY outside parent at ${childIdx}`);
        assert.ok(bvh.nodesF32[cBase + 2] >= minZ - 1e-5, `Child minZ outside parent at ${childIdx}`);
        assert.ok(bvh.nodesF32[cBase + 4] <= maxX + 1e-5, `Child maxX outside parent at ${childIdx}`);
        assert.ok(bvh.nodesF32[cBase + 5] <= maxY + 1e-5, `Child maxY outside parent at ${childIdx}`);
        assert.ok(bvh.nodesF32[cBase + 6] <= maxZ + 1e-5, `Child maxZ outside parent at ${childIdx}`);
        stack.push({ node: childIdx, depth: depth + 1 });
      }
    }
  }

  for (let i = 0; i < g.count; i++) {
    assert.equal(visited[i], 1, `Missing primitive ${i} from BVH leaves`);
  }
  assert.equal(observedLeaves, bvh.leafCount, 'Leaf count mismatch');
  assert.equal(bvh.surfaceRootIdx, 1, 'Expected split surfaceRootIdx=1');
  assert.equal(bvh.volumetricRootIdx, 2, 'Expected split volumetricRootIdx=2');

  console.log(
    `[verify-bvh] ${scene}/${density}: prims=${g.count.toLocaleString()}, nodes=${bvh.nodeCount.toLocaleString()}, ` +
      `leaves=${bvh.leafCount.toLocaleString()}, maxDepth=${observedMaxDepth}, roots=(${bvh.surfaceRootIdx},${bvh.volumetricRootIdx}), ` +
      `scene=${built.buildTimeMs.toFixed(1)} ms, sahBvh=${bvh.buildTimeMs.toFixed(1)} ms`
  );

  return { gaussians: g, bvh };
}

function verifyRayTraversalEquivalence(gaussians: GaussianBufferData, bvh: BVHBuildResult): void {
  let seed = 424242;
  const rng = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  for (let r = 0; r < 100; r++) {
    const ro: [number, number, number] = [
      (rng() - 0.5) * 7.0,
      0.2 + rng() * 4.2,
      (rng() - 0.5) * 7.0,
    ];
    const target: [number, number, number] = [
      (rng() - 0.5) * 4.0,
      rng() * 2.5,
      (rng() - 0.5) * 4.0,
    ];
    let dx = target[0] - ro[0];
    let dy = target[1] - ro[1];
    let dz = target[2] - ro[2];
    const len = 1 / Math.hypot(dx, dy, dz);
    const rd: [number, number, number] = [dx * len, dy * len, dz * len];
    const invD: [number, number, number] = [
      (rd[0] >= 0 ? 1 : -1) / Math.max(Math.abs(rd[0]), 1e-8),
      (rd[1] >= 0 ? 1 : -1) / Math.max(Math.abs(rd[1]), 1e-8),
      (rd[2] >= 0 ? 1 : -1) / Math.max(Math.abs(rd[2]), 1e-8),
    ];

    // Brute-force hits
    const bruteHits = new Set<number>();
    for (let i = 0; i < gaussians.count; i++) {
      if (testRayEllipsoid(ro, rd, gaussians.f32, i)) {
        bruteHits.add(i);
      }
    }

    // BVH traversal hits
    const bvhHits = new Set<number>();
    const stack: number[] = [0];
    while (stack.length > 0) {
      const node = stack.pop()!;
      const base = node * BVH_NODE_FLOATS;
      if (
        !intersectAABB(
          ro,
          invD,
          bvh.nodesF32[base],
          bvh.nodesF32[base + 1],
          bvh.nodesF32[base + 2],
          bvh.nodesF32[base + 4],
          bvh.nodesF32[base + 5],
          bvh.nodesF32[base + 6],
          0.001,
          1e20
        )
      ) {
        continue;
      }
      const primCount = bvh.nodesU32[base + 7];
      const leftOrFirst = bvh.nodesU32[base + 3];
      if (primCount > 0) {
        for (let i = leftOrFirst; i < leftOrFirst + primCount; i++) {
          if (testRayEllipsoid(ro, rd, gaussians.f32, i)) {
            bvhHits.add(i);
          }
        }
      } else {
        stack.push(leftOrFirst + 1, leftOrFirst);
      }
    }

    assert.equal(bvhHits.size, bruteHits.size, `Ray ${r}: hit count mismatch (BVH=${bvhHits.size}, brute=${bruteHits.size})`);
    for (const h of bruteHits) {
      assert.ok(bvhHits.has(h), `Ray ${r}: BVH missed brute-force hit primitive ${h}`);
    }
  }
  console.log('[verify-bvh] 100/100 random rays matched brute-force 3-sigma ellipsoid hit sets exactly.');
}

// Warm up V8 JIT on small scene before benchmarking 60k & 120k across both scenes
verifySceneBVH('courtyard', '25k');
const court60 = verifySceneBVH('courtyard', '60k');
const court120 = verifySceneBVH('courtyard', '120k');
assert.ok(
  court120.bvh.buildTimeMs < 100,
  `Courtyard 120k SAH-BVH build took ${court120.bvh.buildTimeMs.toFixed(1)} ms (must be < 100 ms)`
);

const alley60 = verifySceneBVH('alley', '60k');
const alley120 = verifySceneBVH('alley', '120k');
assert.ok(
  alley120.bvh.buildTimeMs < 100,
  `Alley 120k SAH-BVH build took ${alley120.bvh.buildTimeMs.toFixed(1)} ms (must be < 100 ms)`
);

verifyRayTraversalEquivalence(court60.gaussians, court60.bvh);
verifyRayTraversalEquivalence(alley60.gaussians, alley60.bvh);

const midnight60 = verifySceneBVH('midnight', '60k');
const portal60 = verifySceneBVH('portal', '60k');
verifyRayTraversalEquivalence(midnight60.gaussians, midnight60.bvh);
verifyRayTraversalEquivalence(portal60.gaussians, portal60.bvh);

// Verify Gate 3 real-world .ply loader + Campanile 3DGS sample
const plyPath = path.resolve(process.cwd(), 'public/samples/berkeley_campanile.ply');
const plyBuf = fs.readFileSync(plyPath);
const plyAb = plyBuf.buffer.slice(plyBuf.byteOffset, plyBuf.byteOffset + plyBuf.byteLength);
const plyParsed = parse3DGSPly(plyAb, 'berkeley_campanile.ply', { stripBakedHighlights: true });
const plyBvh = buildGaussianSAHBVH(plyParsed.built.gaussians);
assert.ok(plyParsed.keptCount > 5000, 'Expected > 5000 valid Campanile splats in .ply');
assert.ok(plyBvh.maxDepth <= 20, `PLY BVH maxDepth=${plyBvh.maxDepth} expected <= 20`);
verifyRayTraversalEquivalence(plyBvh.reorderedGaussians, plyBvh);
console.log(
  `[verify-bvh] ply/${plyParsed.fileName}: raw=${plyParsed.rawCount.toLocaleString()}, total=${plyBvh.reorderedGaussians.count.toLocaleString()}, nodes=${plyBvh.nodeCount.toLocaleString()}, sahBvh=${plyBvh.buildTimeMs.toFixed(1)} ms`
);

console.log('[verify-bvh] ALL CHECKS PASSED (Courtyard + Neon Alley + Midnight + Portal + Berkeley .PLY)!');
