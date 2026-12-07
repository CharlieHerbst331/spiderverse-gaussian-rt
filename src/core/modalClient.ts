import type { BVHBuildResult } from '../bvh/sahBvh.ts';

export interface ModalFrameStats {
  gpuPassMs: number;
  primaryMs: number;
  shadeMs: number;
  volMs: number;
  primaryRays: number;
  shadowRays: number;
  avgBvhNodesPerRay: number;
  avgGaussTestsPerRay: number;
  roundTripMs: number;
}

export type ModalStatusTone = '' | 'ok' | 'busy' | 'err';

export interface ModalStatusSnapshot {
  text: string;
  tone: ModalStatusTone;
  estimatedUsd: number;
  gpuName: string;
}

export class ModalRenderClient {
  public baseUrl = '';
  public gpuName = 'NVIDIA L40S (48GB SM 8.9)';
  public hourlyUsd = 1.95;
  public connected = false;
  public sceneUploaded = false;
  public uploadingScene = false;
  public inFlightCount = 0;

  private ws: WebSocket | null = null;
  private statusText = 'Idle ($0.00/hr · Scaled to 0)';
  private statusTone: ModalStatusTone = '';
  private sendTimestamps: number[] = [];
  private decodeChain: Promise<void> = Promise.resolve();
  private onFrameCb: ((bitmap: ImageBitmap, stats: ModalFrameStats) => void) | null = null;
  private onStatusCb: ((status: ModalStatusSnapshot) => void) | null = null;
  private onErrorCb: ((message: string) => void) | null = null;

  // Conservative billing tracker: active session intervals up to 120s scaledown tail
  private activeIntervals: Array<{ startMs: number; endMs: number }> = [];
  private lastActivityMs = 0;

  setCallbacks(
    onFrame: (bitmap: ImageBitmap, stats: ModalFrameStats) => void,
    onStatus: (status: ModalStatusSnapshot) => void,
    onError: (message: string) => void
  ): void {
    this.onFrameCb = onFrame;
    this.onStatusCb = onStatus;
    this.onErrorCb = onError;
  }

  private touchActivity(nowMs = performance.now()): void {
    const tailEnd = nowMs + 60_000;
    const last = this.activeIntervals[this.activeIntervals.length - 1];
    if (!last || nowMs > last.endMs) {
      this.activeIntervals.push({ startMs: nowMs, endMs: tailEnd });
    } else {
      last.endMs = Math.max(last.endMs, tailEnd);
    }
    this.lastActivityMs = nowMs;
  }

  getEstimatedSessionUsd(): number {
    if (this.activeIntervals.length === 0) return 0;
    const now = performance.now();
    let totalMs = 0;
    for (const iv of this.activeIntervals) {
      const cappedEnd = Math.min(iv.endMs, now);
      if (cappedEnd > iv.startMs) {
        totalMs += cappedEnd - iv.startMs;
      }
    }
    return (totalMs / 3_600_000) * this.hourlyUsd;
  }

  getStatusSnapshot(): ModalStatusSnapshot {
    return {
      text: this.statusText,
      tone: this.statusTone,
      estimatedUsd: this.getEstimatedSessionUsd(),
      gpuName: this.gpuName,
    };
  }

  private setStatus(text: string, tone: ModalStatusTone): void {
    this.statusText = text;
    this.statusTone = tone;
    this.onStatusCb?.(this.getStatusSnapshot());
  }

  async resolveUrl(): Promise<string> {
    if (this.baseUrl) return this.baseUrl;
    try {
      const resp = await fetch('/__modal_url', { cache: 'no-store' });
      if (resp.ok) {
        const data = (await resp.json()) as { url?: string };
        if (data.url && data.url.trim()) {
          this.baseUrl = data.url.trim().replace(/\/+$/, '');
          return this.baseUrl;
        }
      }
    } catch {
      // Ignore if running standalone preview/build without dev middleware
    }
    const envUrl = import.meta.env.VITE_MODAL_URL?.trim();
    if (envUrl) {
      this.baseUrl = envUrl.replace(/\/+$/, '');
    }
    return this.baseUrl;
  }

  async checkHealth(): Promise<{ ok: boolean; hasScene: boolean; primCount: number }> {
    const url = await this.resolveUrl();
    if (!url) {
      this.setStatus('Missing Modal URL (.modal_url)', 'err');
      throw new Error('Modal L40S URL not configured (.modal_url missing)');
    }

    this.setStatus('Waking L40S container (up to ~45s cold start)...', 'busy');

    const maxAttempts = 18;
    let lastErr: unknown = null;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        const resp = await fetch(`${url}/health`, {
          method: 'GET',
          cache: 'no-store',
          redirect: 'manual',
        });
        if (resp.type === 'opaqueredirect' || resp.status === 303 || resp.status === 502 || resp.status === 503) {
          this.setStatus(`Waking L40S GPU container (${attempt}/${maxAttempts})...`, 'busy');
          await new Promise((r) => setTimeout(r, 2500));
          continue;
        }
        if (!resp.ok) {
          this.setStatus(`Health HTTP ${resp.status}`, 'err');
          throw new Error(`Modal /health returned HTTP ${resp.status}`);
        }
        const data = (await resp.json()) as {
          status?: string;
          gpu?: string;
          hasScene?: boolean;
          primCount?: number;
          hourlyUsd?: number;
        };
        if (data.gpu) this.gpuName = data.gpu;
        if (typeof data.hourlyUsd === 'number') this.hourlyUsd = data.hourlyUsd;
        this.touchActivity();
        this.setStatus('L40S Ready', 'ok');
        return {
          ok: data.status === 'ok',
          hasScene: Boolean(data.hasScene),
          primCount: data.primCount ?? 0,
        };
      } catch (err) {
        lastErr = err;
        this.setStatus(`Waking L40S container (${attempt}/${maxAttempts})...`, 'busy');
        await new Promise((r) => setTimeout(r, 2500));
      }
    }

    this.setStatus('Modal L40S unreachable / timeout', 'err');
    throw lastErr instanceof Error ? lastErr : new Error('Modal /health timed out during container wake');
  }

  async uploadScene(bvh: BVHBuildResult): Promise<void> {
    const url = await this.resolveUrl();
    if (!url) {
      throw new Error('Modal URL not resolved');
    }

    this.uploadingScene = true;
    this.sceneUploaded = false;
    this.setStatus(
      `Uploading ${(bvh.reorderedGaussians.count / 1000).toFixed(0)}k prims to L40S...`,
      'busy'
    );
    this.touchActivity();

    try {
      const gBytes = bvh.reorderedGaussians.buffer.byteLength;
      const bBytes = bvh.nodesBuffer.byteLength;
      const raw = new Uint8Array(16 + gBytes + bBytes);
      const header = new Uint32Array(raw.buffer, 0, 4);
      header[0] = bvh.reorderedGaussians.count;
      header[1] = bvh.nodeCount;
      header[2] = bvh.surfaceRootIdx >>> 0;
      header[3] = bvh.volumetricRootIdx >>> 0;

      raw.set(new Uint8Array(bvh.reorderedGaussians.buffer, 0, gBytes), 16);
      raw.set(new Uint8Array(bvh.nodesBuffer, 0, bBytes), 16 + gBytes);

      let payloadBody: BodyInit = raw;
      const headers: Record<string, string> = {};
      if ('CompressionStream' in globalThis) {
        const stream = new Blob([raw])
          .stream()
          .pipeThrough(new CompressionStream('gzip'));
        const compressed = await new Response(stream).arrayBuffer();
        payloadBody = compressed;
        headers['Content-Encoding'] = 'gzip';
        headers['Content-Type'] = 'application/octet-stream';
      } else {
        headers['Content-Type'] = 'application/octet-stream';
      }

      const resp = await fetch(`${url}/upload_scene`, {
        method: 'POST',
        headers,
        body: payloadBody,
      });
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(`Upload failed (${resp.status}): ${text}`);
      }
      const res = (await resp.json()) as { uploadMs?: number };
      this.sceneUploaded = true;
      this.touchActivity();
      this.setStatus(
        `L40S Scene Ready (${(res.uploadMs ?? 0).toFixed(0)}ms H2D)`,
        'ok'
      );
    } finally {
      this.uploadingScene = false;
    }
  }

  async connectWebSocket(): Promise<void> {
    const url = await this.resolveUrl();
    if (!url) throw new Error('Modal URL not configured');

    this.disconnect();
    const wsUrl = url.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:') + '/ws/render';
    this.setStatus('Connecting L40S stream...', 'busy');
    this.touchActivity();

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;
      let opened = false;

      ws.onopen = () => {
        opened = true;
        this.connected = true;
        this.inFlightCount = 0;
        this.sendTimestamps = [];
        this.touchActivity();
        this.setStatus('L40S Streaming Live', 'ok');
        resolve();
      };

      ws.onerror = () => {
        this.connected = false;
        this.inFlightCount = 0;
        this.sendTimestamps = [];
        const msg = 'Modal WebSocket connection error';
        this.setStatus(msg, 'err');
        if (!opened) {
          reject(new Error(msg));
        } else {
          this.onErrorCb?.(msg);
        }
      };

      ws.onclose = () => {
        this.connected = false;
        this.inFlightCount = 0;
        this.sendTimestamps = [];
        if (this.ws === ws) {
          this.ws = null;
          if (this.statusTone !== 'err') {
            this.setStatus('L40S Stream Closed', '');
          }
        }
      };

      ws.onmessage = (event) => {
        const recvMs = performance.now();
        if (typeof event.data === 'string') {
          this.inFlightCount = Math.max(0, this.inFlightCount - 1);
          this.sendTimestamps.shift();
          this.setStatus(event.data, 'err');
          this.onErrorCb?.(event.data);
          return;
        }

        const buf = event.data as ArrayBuffer;
        if (buf.byteLength < 32) {
          this.inFlightCount = Math.max(0, this.inFlightCount - 1);
          this.sendTimestamps.shift();
          return;
        }

        const f32 = new Float32Array(buf, 0, 4);
        const u32 = new Uint32Array(buf, 16, 4);
        const primaryRays = u32[0];
        const shadowRays = u32[1];
        const bvhVisits = u32[2];
        const gTests = u32[3];
        const totalRays = Math.max(1, primaryRays + shadowRays);
        const sentAt = this.sendTimestamps.shift() ?? recvMs;
        const rttMs = Math.max(0.5, recvMs - sentAt);
        const statsCopy: ModalFrameStats = {
          gpuPassMs: f32[0],
          primaryMs: f32[1],
          shadeMs: f32[2],
          volMs: f32[3],
          primaryRays,
          shadowRays,
          avgBvhNodesPerRay: bvhVisits / totalRays,
          avgGaussTestsPerRay: gTests / totalRays,
          roundTripMs: rttMs,
        };

        const jpegBlob = new Blob([new Uint8Array(buf, 32)], { type: 'image/jpeg' });
        this.decodeChain = this.decodeChain.then(async () => {
          try {
            const bitmap = await createImageBitmap(jpegBlob);
            this.inFlightCount = Math.max(0, this.inFlightCount - 1);
            this.touchActivity(performance.now());
            this.onFrameCb?.(bitmap, statsCopy);
          } catch {
            this.inFlightCount = Math.max(0, this.inFlightCount - 1);
          }
        });
      };
    });
  }

  canSend(isInteracting = false): boolean {
    const maxInFlight = isInteracting ? 2 : 3;
    return (
      Boolean(this.ws) &&
      this.ws!.readyState === WebSocket.OPEN &&
      this.sceneUploaded &&
      !this.uploadingScene &&
      this.inFlightCount < maxInFlight
    );
  }

  sendFrame(uniformBytes: Float32Array, isInteracting = false): boolean {
    if (!this.canSend(isInteracting)) {
      return false;
    }

    const copy = new Uint8Array(256);
    copy.set(
      new Uint8Array(uniformBytes.buffer, uniformBytes.byteOffset, 256)
    );
    const now = performance.now();
    this.inFlightCount += 1;
    this.sendTimestamps.push(now);
    this.touchActivity(now);
    this.ws!.send(copy.buffer);
    return true;
  }

  disconnect(): void {
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      try {
        old.close();
      } catch {
        // Ignore close errors
      }
    }
    this.connected = false;
    this.inFlightCount = 0;
    this.sendTimestamps = [];
    if (this.lastActivityMs > 0) {
      this.setStatus('Paused on Local WebGPU ($0 active)', '');
    }
  }
}
