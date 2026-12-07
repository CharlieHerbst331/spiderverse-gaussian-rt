import { buildGaussianSAHBVH, type BVHBuildResult } from '../bvh/sahBvh.ts';
import { GAUSSIAN_FLOATS, type GaussianBufferData } from '../core/gaussian.ts';

export interface WorldChunkEntry {
  key: string;
  cx: number;
  cz: number;
  file: string;
  count: number;
  byteLength: number;
  bmin: [number, number, number];
  bmax: [number, number, number];
}

export interface WorldWalkPreset {
  name: string;
  pos: [number, number, number];
  yaw: number;
  pitch: number;
  fovDeg: number;
}

export interface WalkElevationZone {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  yStart: number;
  yEnd: number;
  slopeAxis?: 'x' | 'z';
}

export interface WorldMapLabel {
  text: string;
  x: number;
  z: number;
  color?: string;
}

export interface WorldTrajectoryPoint {
  x: number;
  y: number;
  groundY: number;
  z: number;
  yaw: number;
}

export interface WorldManifest {
  worldName: string;
  sourceAttribution: string;
  chunkSize: number;
  totalPrimitives: number;
  totalBytes: number;
  chunkCount: number;
  yGround?: number;
  spawn: WorldWalkPreset;
  presets: WorldWalkPreset[];
  trajectory: WorldTrajectoryPoint[];
  elevationZones?: WalkElevationZone[];
  labels?: WorldMapLabel[];
  chunks: WorldChunkEntry[];
}

export interface ChunkStreamStatus {
  loadedKeys: string[];
  loadingKeys: string[];
  activePrims: number;
  totalWorldPrims: number;
  totalChunks: number;
  playerPos: [number, number, number];
  playerCell: [number, number];
  manifest: WorldManifest | null;
  buildTimeMs: number;
}

const MAX_CACHED_CHUNKS = 56;

export class WorldChunkManager {
  private manifest: WorldManifest | null = null;
  private baseUrl = '';
  private chunkCache = new Map<string, Float32Array>();
  private inFlight = new Map<string, Promise<Float32Array>>();

  private activeSignature = '';
  private pendingSignature = '';
  private generation = 0;
  private lastStatus: ChunkStreamStatus = {
    loadedKeys: [],
    loadingKeys: [],
    activePrims: 0,
    totalWorldPrims: 0,
    totalChunks: 0,
    playerPos: [0, 1.55, 0],
    playerCell: [0, 0],
    manifest: null,
    buildTimeMs: 0,
  };

  async loadManifest(url: string): Promise<WorldManifest> {
    this.generation++;
    this.activeSignature = '';
    this.pendingSignature = '';
    this.chunkCache.clear();
    this.inFlight.clear();

    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch chunk manifest (${resp.status}) at ${url}`);
    }
    const manifest = (await resp.json()) as WorldManifest;
    const slash = url.lastIndexOf('/');
    this.baseUrl = slash >= 0 ? url.slice(0, slash + 1) : '';
    this.manifest = manifest;
    this.lastStatus = {
      loadedKeys: [],
      loadingKeys: [],
      activePrims: 0,
      totalWorldPrims: manifest.totalPrimitives,
      totalChunks: manifest.chunkCount,
      playerPos: [...manifest.spawn.pos],
      playerCell: [
        Math.floor(manifest.spawn.pos[0] / manifest.chunkSize),
        Math.floor(manifest.spawn.pos[2] / manifest.chunkSize),
      ],
      manifest,
      buildTimeMs: 0,
    };
    return manifest;
  }

  getManifest(): WorldManifest | null {
    return this.manifest;
  }

  getStatus(): ChunkStreamStatus {
    return this.lastStatus;
  }

  invalidate(): void {
    this.activeSignature = '';
    this.pendingSignature = '';
  }

  getGroundHeightAt(x: number, z: number, currentEyeY?: number): number {
    const m = this.manifest;
    if (!m) return 0;

    if (m.elevationZones && m.elevationZones.length > 0) {
      let bestY = m.yGround ?? 0;
      const tol = 0.18;
      const curFloor = currentEyeY !== undefined ? currentEyeY - 1.55 : undefined;
      for (let i = 0; i < m.elevationZones.length; i++) {
        const zone = m.elevationZones[i];
        if (
          x >= zone.minX - tol &&
          x <= zone.maxX + tol &&
          z >= zone.minZ - tol &&
          z <= zone.maxZ + tol
        ) {
          let y = zone.yStart;
          if (zone.slopeAxis === 'x') {
            const t = Math.max(
              0,
              Math.min(1, (x - zone.minX) / Math.max(1e-4, zone.maxX - zone.minX))
            );
            y = zone.yStart + t * (zone.yEnd - zone.yStart);
          } else if (zone.slopeAxis === 'z') {
            const t = Math.max(
              0,
              Math.min(1, (z - zone.minZ) / Math.max(1e-4, zone.maxZ - zone.minZ))
            );
            y = zone.yStart + t * (zone.yEnd - zone.yStart);
          }
          if (curFloor !== undefined && Math.abs(y - curFloor) > 2.2) {
            continue;
          }
          if (y > bestY) {
            bestY = y;
          }
        }
      }
      return bestY;
    }

    if (m.trajectory.length === 0) return 0;
    let d1 = Infinity;
    let d2 = Infinity;
    let g1 = 0;
    let g2 = 0;
    for (let i = 0; i < m.trajectory.length; i++) {
      const wp = m.trajectory[i];
      const dSq = (x - wp.x) * (x - wp.x) + (z - wp.z) * (z - wp.z);
      if (dSq < d1) {
        d2 = d1;
        g2 = g1;
        d1 = dSq;
        g1 = wp.groundY;
      } else if (dSq < d2) {
        d2 = dSq;
        g2 = wp.groundY;
      }
    }
    const w1 = 1 / Math.max(0.25, Math.sqrt(d1));
    const w2 = d2 < Infinity ? 1 / Math.max(0.25, Math.sqrt(d2)) : 0;
    return (g1 * w1 + g2 * w2) / (w1 + w2);
  }

  private async fetchChunkData(entry: WorldChunkEntry): Promise<Float32Array> {
    const cached = this.chunkCache.get(entry.key);
    if (cached) {
      // Refresh LRU insertion order
      this.chunkCache.delete(entry.key);
      this.chunkCache.set(entry.key, cached);
      return cached;
    }

    const existing = this.inFlight.get(entry.key);
    if (existing) return existing;

    const p = (async () => {
      const resp = await fetch(`${this.baseUrl}${entry.file}`);
      if (!resp.ok) {
        throw new Error(`Failed loading chunk ${entry.file} (${resp.status})`);
      }
      const ab = await resp.arrayBuffer();
      const f32 = new Float32Array(ab);
      this.inFlight.delete(entry.key);

      if (this.chunkCache.size >= MAX_CACHED_CHUNKS) {
        const oldest = this.chunkCache.keys().next().value;
        if (oldest !== undefined) {
          this.chunkCache.delete(oldest);
        }
      }
      this.chunkCache.set(entry.key, f32);
      return f32;
    })();

    this.inFlight.set(entry.key, p);
    return p;
  }

  async updateForPosition(
    pos: [number, number, number],
    maxActivePrims: number,
    loadRadiusMeters: number,
    onRebuild: (bvh: BVHBuildResult, status: ChunkStreamStatus) => void,
    focusPos?: [number, number, number]
  ): Promise<void> {
    const m = this.manifest;
    if (!m || m.chunks.length === 0) return;

    const cs = m.chunkSize;
    const px = pos[0];
    const pz = pos[2];
    const fx = focusPos ? focusPos[0] : px;
    const fz = focusPos ? focusPos[2] : pz;
    const playerCell: [number, number] = [Math.floor(px / cs), Math.floor(pz / cs)];
    this.lastStatus.playerPos = [px, pos[1], pz];
    this.lastStatus.playerCell = playerCell;

    const candidates: Array<{ entry: WorldChunkEntry; sortDist: number }> = [];
    for (const entry of m.chunks) {
      const minX = entry.cx * cs;
      const maxX = minX + cs;
      const minZ = entry.cz * cs;
      const maxZ = minZ + cs;
      const dxP = px < minX ? minX - px : px > maxX ? px - maxX : 0;
      const dzP = pz < minZ ? minZ - pz : pz > maxZ ? pz - maxZ : 0;
      const playerDist = Math.hypot(dxP, dzP);
      const dxF = fx < minX ? minX - fx : fx > maxX ? fx - maxX : 0;
      const dzF = fz < minZ ? minZ - fz : fz > maxZ ? fz - maxZ : 0;
      const focusDist = Math.hypot(dxF, dzF);

      if (Math.min(playerDist, focusDist) <= loadRadiusMeters) {
        const sortDist = playerDist < 0.5 ? 0 : focusDist;
        candidates.push({ entry, sortDist });
      }
    }

    // Fallback to closest chunk if user walked outside map corridor
    if (candidates.length === 0) {
      let best = m.chunks[0];
      let bestDist = Infinity;
      for (const entry of m.chunks) {
        const cxMid = (entry.cx + 0.5) * cs;
        const czMid = (entry.cz + 0.5) * cs;
        const d = Math.hypot(px - cxMid, pz - czMid);
        if (d < bestDist) {
          bestDist = d;
          best = entry;
        }
      }
      candidates.push({ entry: best, sortDist: bestDist });
    }

    candidates.sort((a, b) => a.sortDist - b.sortDist);

    const selected: WorldChunkEntry[] = [];
    let primSum = 0;
    for (const c of candidates) {
      if (selected.length > 0 && primSum + c.entry.count > maxActivePrims) {
        continue;
      }
      selected.push(c.entry);
      primSum += c.entry.count;
    }

    const sig = selected
      .map((c) => c.key)
      .sort()
      .join(',');
    if (sig === this.activeSignature || sig === this.pendingSignature) {
      return;
    }

    const gen = ++this.generation;
    this.pendingSignature = sig;
    this.lastStatus.loadingKeys = selected
      .filter((c) => !this.chunkCache.has(c.key))
      .map((c) => c.key);

    try {
      const arrays = await Promise.all(selected.map((e) => this.fetchChunkData(e)));
      if (gen !== this.generation) return;

      const tStart = performance.now();
      let totalCount = 0;
      for (const a of arrays) {
        totalCount += Math.floor(a.length / GAUSSIAN_FLOATS);
      }

      const buf = new ArrayBuffer(totalCount * GAUSSIAN_FLOATS * 4);
      const mergedF32 = new Float32Array(buf);
      let cursor = 0;
      for (const a of arrays) {
        mergedF32.set(a, cursor);
        cursor += a.length;
      }

      const gaussianData: GaussianBufferData = {
        buffer: buf,
        f32: mergedF32,
        u32: new Uint32Array(buf),
        count: totalCount,
      };
      const bvh = buildGaussianSAHBVH(gaussianData);
      const buildTimeMs = performance.now() - tStart;

      this.activeSignature = sig;
      this.pendingSignature = '';
      this.lastStatus = {
        loadedKeys: selected.map((c) => c.key),
        loadingKeys: [],
        activePrims: bvh.reorderedGaussians.count,
        totalWorldPrims: m.totalPrimitives,
        totalChunks: m.chunkCount,
        playerPos: [px, pos[1], pz],
        playerCell,
        manifest: m,
        buildTimeMs,
      };

      onRebuild(bvh, this.lastStatus);
    } catch (err) {
      if (gen === this.generation) {
        this.pendingSignature = '';
        this.lastStatus.loadingKeys = [];
      }
      throw err;
    }
  }
}
