import fs from 'node:fs';
import path from 'node:path';
import { buildGaussianSAHBVH, type BVHBuildResult } from '../src/bvh/sahBvh.ts';
import { buildMidnightAlleyScene } from '../src/scenes/midnightAlleyScene.ts';
import { buildNeonAlleyScene } from '../src/scenes/neonAlleyScene.ts';
import { buildNoirPortalScene } from '../src/scenes/noirPortalScene.ts';
import { parse3DGSPly } from '../src/scenes/plyLoader.ts';
import { buildPortalScene } from '../src/scenes/portalScene.ts';

const OUT_DIR =
  '/Users/charlieherbst/.gemini/antigravity/brain/043e1fee-9350-4db2-b5a0-b8c986500c05/scratch/video_scenes';

function writeScenePayload(name: string, bvh: BVHBuildResult): void {
  const primCount = bvh.reorderedGaussians.count;
  const nodeCount = bvh.nodeCount;
  const gBytes = bvh.reorderedGaussians.buffer.byteLength;
  const bBytes = bvh.nodesBuffer.byteLength;

  if (gBytes !== primCount * 64) {
    throw new Error(`${name}: expected gBytes=${primCount * 64}, got ${gBytes}`);
  }
  if (bBytes !== nodeCount * 32) {
    throw new Error(`${name}: expected bBytes=${nodeCount * 32}, got ${bBytes}`);
  }

  const out = new Uint8Array(16 + gBytes + bBytes);
  const header = new Uint32Array(out.buffer, 0, 4);
  header[0] = primCount >>> 0;
  header[1] = nodeCount >>> 0;
  header[2] = bvh.surfaceRootIdx >>> 0;
  header[3] = bvh.volumetricRootIdx >>> 0;

  out.set(new Uint8Array(bvh.reorderedGaussians.buffer, 0, gBytes), 16);
  out.set(new Uint8Array(bvh.nodesBuffer, 0, bBytes), 16 + gBytes);

  const outPath = path.join(OUT_DIR, `${name}.bin`);
  fs.writeFileSync(outPath, out);
  console.log(
    `[export-video] ${name}: prims=${primCount.toLocaleString()}, nodes=${nodeCount.toLocaleString()}, roots=(${bvh.surfaceRootIdx}, ${bvh.volumetricRootIdx}), bytes=${out.byteLength.toLocaleString()} -> ${outPath}`
  );
}

function main(): void {
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const specs = [
    { name: 'alley', build: () => buildNeonAlleyScene('60k') },
    { name: 'noirportal', build: () => buildNoirPortalScene('60k') },
    { name: 'portal', build: () => buildPortalScene('60k') },
    { name: 'midnight', build: () => buildMidnightAlleyScene('60k') },
  ];

  for (const spec of specs) {
    const built = spec.build();
    const bvh = buildGaussianSAHBVH(built.gaussians);
    writeScenePayload(spec.name, bvh);
  }

  const plyPath = path.resolve(process.cwd(), 'public/samples/berkeley_campanile.ply');
  const plyBuf = fs.readFileSync(plyPath);
  const plyAb = plyBuf.buffer.slice(plyBuf.byteOffset, plyBuf.byteOffset + plyBuf.byteLength);
  const plyParsed = parse3DGSPly(plyAb, 'berkeley_campanile.ply', { stripBakedHighlights: true });
  const plyBvh = buildGaussianSAHBVH(plyParsed.built.gaussians);
  writeScenePayload('ply', plyBvh);

  console.log('[export-video] ALL 5 SCENES EXPORTED SUCCESSFULLY.');
}

main();
