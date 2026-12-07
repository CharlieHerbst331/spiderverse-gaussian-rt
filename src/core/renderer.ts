import primaryWgsl from '../shaders/primary.wgsl?raw';
import shadeWgsl from '../shaders/shade.wgsl?raw';
import volumetricWgsl from '../shaders/volumetric.wgsl?raw';
import blitWgsl from '../shaders/blit.wgsl?raw';
import type { BVHBuildResult } from '../bvh/sahBvh.ts';
import type { GaussianBufferData } from './gaussian.ts';
import type { CameraBasis, SceneId } from './camera.ts';

export type DebugViewMode = 0 | 1 | 2 | 3 | 4 | 5;
export type StyleMode = 0 | 1 | 2 | 3; // 0 = 3D Comic, 1 = 3-Way Split, 2 = Photo, 3 = Naive 2D
export type VibePresetId = 'spiderverse' | 'arcane' | 'noir' | 'watercolor';
// 0 = Full Style Spill, 1 = Chroma/Pigment Gate, 2 = Ink & Halftone Only, 3 = Shadow & God-Ray Valve, 4 = Off
export type PortalLightFilterId = 0 | 1 | 2 | 3 | 4;

export function vibeToIndex(vibe: VibePresetId): number {
  switch (vibe) {
    case 'arcane':
      return 1;
    case 'noir':
      return 2;
    case 'watercolor':
      return 3;
    default:
      return 0;
  }
}

export interface RenderParamsState {
  sceneId: SceneId;
  styleMode: StyleMode;
  vibePreset: VibePresetId;
  portalWorldBVibe: VibePresetId;
  portalLightFilter: PortalLightFilterId;
  enableGouache: boolean;
  enableHatching: boolean;
  enableBenDay: boolean;
  enableInkOutlines: boolean;
  enableCmykDof: boolean;
  enableNeonRims: boolean;
  enableReflections: boolean;
  enableGodRays: boolean;
  enableNeonGI: boolean;
  animateOnTwos: boolean;
  hatchFreq: number;
  halftoneFreq: number;
  inkThreshold: number;
  strokeSharpness: number;
  cmykStrength: number;
  focusDist: number;
  splitX1: number;
  splitX2: number;
  neonIntensity: number;
  reflectionStrength: number;
  puddleRipple: number;
  godRayStrength: number;
  neon1Pos: [number, number, number];
  neon1Intensity: number;
  neon2Pos: [number, number, number];
  neon2Intensity: number;
  fastDrag: boolean;
  isInteracting?: boolean;
  lightPos: [number, number, number];
  lightRadius: number;
  lightIntensity: number;
  lightColor: [number, number, number];
  shadowSamples: number;
  renderScale: number;
  exposure: number;
  shadowBiasScale: number;
  volDensityScale: number;
  debugMode: DebugViewMode;
  enableAreaShadows: boolean;
  enableVolumetric: boolean;
  enableAccumulate: boolean;
  showLightOrb: boolean;
}

export function computeStyleFeatureMask(params: RenderParamsState): number {
  const vibeBits = (vibeToIndex(params.vibePreset) & 7) << 16;
  const worldBVibeBits = (vibeToIndex(params.portalWorldBVibe) & 7) << 19;
  const portalFilterBits = (params.portalLightFilter & 7) << 22;
  return (
    (params.enableGouache ? 1 << 0 : 0) |
    (params.enableHatching ? 1 << 1 : 0) |
    (params.enableBenDay ? 1 << 2 : 0) |
    (params.enableInkOutlines ? 1 << 3 : 0) |
    (params.enableCmykDof ? 1 << 4 : 0) |
    (params.enableNeonRims ? 1 << 5 : 0) |
    (params.enableReflections ? 1 << 6 : 0) |
    (params.enableGodRays ? 1 << 7 : 0) |
    (params.enableNeonGI ? 1 << 8 : 0) |
    vibeBits |
    worldBVibeBits |
    portalFilterBits
  ) >>> 0;
}

export function computeRenderFlags(params: RenderParamsState): number {
  return (
    (params.enableAreaShadows ? 1 : 0) |
    (params.enableVolumetric ? 2 : 0) |
    (params.enableAccumulate ? 4 : 0) |
    (params.showLightOrb ? 8 : 0)
  ) >>> 0;
}

/**
 * Populates the 256-byte (64-float) Uniforms struct shared identically between
 * WebGPU (WGSL) and Modal Cloud CUDA kernels.
 */
export function packUniforms(
  f32: Float32Array,
  u32: Uint32Array,
  camera: CameraBasis,
  params: RenderParamsState,
  width: number,
  height: number,
  frameIndex: number,
  timeSec: number,
  primCount: number,
  nodeCount: number,
  surfaceRootIdx: number,
  volumetricRootIdx: number
): void {
  const aspect = width / Math.max(1, height);
  const flags = computeRenderFlags(params);
  const featureMask = computeStyleFeatureMask(params);

  f32[0] = camera.pos[0];
  f32[1] = camera.pos[1];
  f32[2] = camera.pos[2];
  f32[3] = camera.fovYRad;

  f32[4] = camera.forward[0];
  f32[5] = camera.forward[1];
  f32[6] = camera.forward[2];
  f32[7] = aspect;

  f32[8] = camera.right[0];
  f32[9] = camera.right[1];
  f32[10] = camera.right[2];
  f32[11] = camera.tanHalfFov;

  f32[12] = camera.up[0];
  f32[13] = camera.up[1];
  f32[14] = camera.up[2];
  f32[15] = params.reflectionStrength;

  f32[16] = params.lightPos[0];
  f32[17] = params.lightPos[1];
  f32[18] = params.lightPos[2];
  f32[19] = params.lightRadius;

  f32[20] = params.lightColor[0];
  f32[21] = params.lightColor[1];
  f32[22] = params.lightColor[2];
  f32[23] = params.lightIntensity;

  u32[24] = width >>> 0;
  u32[25] = height >>> 0;
  u32[26] = frameIndex >>> 0;
  u32[27] = flags;

  u32[28] = params.shadowSamples >>> 0;
  u32[29] = params.debugMode >>> 0;
  u32[30] = primCount >>> 0;
  u32[31] = nodeCount >>> 0;

  f32[32] = params.exposure;
  f32[33] = params.shadowBiasScale;
  f32[34] = params.volDensityScale;
  f32[35] = timeSec;

  u32[36] = surfaceRootIdx >>> 0;
  u32[37] = volumetricRootIdx >>> 0;
  // bvhRoots.zw store IEEE-754 float bits for puddleRipple & godRayStrength
  f32[38] = params.puddleRipple;
  f32[39] = params.godRayStrength;

  f32[40] = params.hatchFreq;
  f32[41] = params.halftoneFreq;
  f32[42] = params.inkThreshold;
  f32[43] = params.cmykStrength;

  f32[44] = params.focusDist;
  f32[45] = params.splitX1;
  f32[46] = params.splitX2;
  f32[47] = params.neonIntensity;

  u32[48] = params.styleMode >>> 0;
  u32[49] = featureMask;
  u32[50] =
    params.sceneId === 'alley'
      ? 0
      : params.sceneId === 'courtyard'
        ? 1
        : params.sceneId === 'ply'
          ? 2
          : params.sceneId === 'midnight'
            ? 3
            : params.sceneId === 'portal'
              ? 4
              : params.sceneId === 'sponza'
                ? 5
                : params.sceneId === 'noirportal'
                  ? 6
                  : 5;
  u32[51] = (params.isInteracting ? 1 : 0) >>> 0;

  f32[52] = params.neon1Pos[0];
  f32[53] = params.neon1Pos[1];
  f32[54] = params.neon1Pos[2];
  f32[55] = params.neon1Intensity;

  f32[56] = params.neon2Pos[0];
  f32[57] = params.neon2Pos[1];
  f32[58] = params.neon2Pos[2];
  f32[59] = params.neon2Intensity;

  f32[60] = 0.055;
  f32[61] = 0.050;
  f32[62] = 0.215;
  f32[63] = params.strokeSharpness;
}

export interface TelemetryStats {
  fps: number;
  frameTimeMs: number;
  gpuPassMs: number;
  primaryMs: number;
  shadeMs: number;
  volMs: number;
  gpuTimerMode: 'TS' | 'Q';
  renderWidth: number;
  renderHeight: number;
  canvasWidth: number;
  canvasHeight: number;
  primCount: number;
  nodeCount: number;
  bvhBuildTimeMs: number;
  sceneBuildTimeMs: number;
  primaryRays: number;
  shadowRays: number;
  totalRaysPerSec: number;
  avgBvhNodesPerRay: number;
  avgGaussTestsPerRay: number;
  frameIndex: number;
  gpuInfo: string;
}

export class WebGPUGaussianRenderer {
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private format!: GPUTextureFormat;

  private primaryPipeline!: GPUComputePipeline;
  private shadePipeline!: GPUComputePipeline;
  private volumetricPipeline!: GPUComputePipeline;
  private blitPipeline!: GPURenderPipeline;

  private uniformBuffer!: GPUBuffer;
  private blitUniformBuffer!: GPUBuffer;
  private gaussianBuffer: GPUBuffer | null = null;
  private bvhBuffer: GPUBuffer | null = null;
  private gbufferBuffer: GPUBuffer | null = null;
  private accumBuffer: GPUBuffer | null = null;
  private statsBuffer!: GPUBuffer;
  private statsStagingBuffer!: GPUBuffer;
  private hasTimestampQuery = false;
  private tsQuerySet: GPUQuerySet | null = null;
  private tsResolveBuffer: GPUBuffer | null = null;
  private tsStagingBuffer: GPUBuffer | null = null;

  private primaryBindGroup: GPUBindGroup | null = null;
  private shadeBindGroup: GPUBindGroup | null = null;
  private volumetricBindGroup: GPUBindGroup | null = null;
  private blitBindGroup: GPUBindGroup | null = null;

  private uniformF32 = new Float32Array(64); // 16 * 4 = 64 floats (256 bytes)
  private uniformU32 = new Uint32Array(this.uniformF32.buffer);
  private blitUniformU32 = new Uint32Array(12); // 48 bytes
  private blitUniformF32 = new Float32Array(this.blitUniformU32.buffer);
  private zeroStats = new Uint32Array(4);

  private renderWidth = 1;
  private renderHeight = 1;
  private canvasWidth = 1;
  private canvasHeight = 1;

  private primCount = 0;
  private nodeCount = 0;
  private surfaceRootIdx = 0;
  private volumetricRootIdx = 0xffffffff;
  private bvhBuildTimeMs = 0;
  private sceneBuildTimeMs = 0;
  private frameIndex = 0;

  private statsReadPending = false;
  private statsEpoch = 0;
  private lastStatsConfigKey = '';
  private framesSinceStatsRead = 10;
  private accumulatedWindowMs = 0;
  private accumulatedWindowFrames = 0;

  private latestStats: TelemetryStats = {
    fps: 0,
    frameTimeMs: 0,
    gpuPassMs: 0,
    primaryMs: 0,
    shadeMs: 0,
    volMs: 0,
    gpuTimerMode: 'Q',
    renderWidth: 0,
    renderHeight: 0,
    canvasWidth: 0,
    canvasHeight: 0,
    primCount: 0,
    nodeCount: 0,
    bvhBuildTimeMs: 0,
    sceneBuildTimeMs: 0,
    primaryRays: 0,
    shadowRays: 0,
    totalRaysPerSec: 0,
    avgBvhNodesPerRay: 0,
    avgGaussTestsPerRay: 0,
    frameIndex: 0,
    gpuInfo: 'Initializing...',
  };

  private canvas: HTMLCanvasElement;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  private async compileShaderChecked(label: string, code: string): Promise<GPUShaderModule> {
    const mod = this.device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    for (const msg of info.messages) {
      if (msg.type === 'error') {
        throw new Error(`WGSL ${label} error (line ${msg.lineNum}): ${msg.message}`);
      } else {
        console.warn(`WGSL ${label} ${msg.type} (line ${msg.lineNum}): ${msg.message}`);
      }
    }
    return mod;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error(
        'navigator.gpu is undefined. Please use a WebGPU-enabled browser (Chrome, Edge, or Safari 18+).'
      );
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU GPUAdapter.');
    }

    const info = adapter.info;
    const gpuName =
      [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'WebGPU';
    this.latestStats.gpuInfo = gpuName;
    console.info(
      `[WebGPU] Adapter: vendor=${info.vendor || 'unknown'}, arch=${info.architecture || 'unknown'}, device=${info.device || 'unknown'}, desc=${info.description || 'unknown'}`
    );

    this.hasTimestampQuery = adapter.features.has('timestamp-query');
    this.latestStats.gpuTimerMode = this.hasTimestampQuery ? 'TS' : 'Q';
    this.device = await adapter.requestDevice({
      requiredFeatures: this.hasTimestampQuery ? ['timestamp-query'] : [],
    });
    this.device.lost.then((lostInfo) => {
      console.error('WebGPU device lost:', lostInfo.message);
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque',
    });

    const [primaryModule, shadeModule, volumetricModule, blitModule] = await Promise.all([
      this.compileShaderChecked('primary-compute', primaryWgsl),
      this.compileShaderChecked('shade-compute', shadeWgsl),
      this.compileShaderChecked('volumetric-compute', volumetricWgsl),
      this.compileShaderChecked('blit-render', blitWgsl),
    ]);

    this.primaryPipeline = this.device.createComputePipeline({
      label: 'primary-pipeline',
      layout: 'auto',
      compute: {
        module: primaryModule,
        entryPoint: 'main',
      },
    });

    this.shadePipeline = this.device.createComputePipeline({
      label: 'shade-pipeline',
      layout: 'auto',
      compute: {
        module: shadeModule,
        entryPoint: 'main',
      },
    });

    this.volumetricPipeline = this.device.createComputePipeline({
      label: 'volumetric-pipeline',
      layout: 'auto',
      compute: {
        module: volumetricModule,
        entryPoint: 'main',
      },
    });

    this.blitPipeline = this.device.createRenderPipeline({
      label: 'blit-pipeline',
      layout: 'auto',
      vertex: {
        module: blitModule,
        entryPoint: 'vsMain',
      },
      fragment: {
        module: blitModule,
        entryPoint: 'fsMain',
        targets: [{ format: this.format }],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });

    this.uniformBuffer = this.device.createBuffer({
      label: 'raytrace-uniforms',
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.blitUniformBuffer = this.device.createBuffer({
      label: 'blit-uniforms',
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.statsBuffer = this.device.createBuffer({
      label: 'raytrace-stats',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.statsStagingBuffer = this.device.createBuffer({
      label: 'raytrace-stats-staging',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    if (this.hasTimestampQuery) {
      this.tsQuerySet = this.device.createQuerySet({
        label: 'raytrace-timestamps',
        type: 'timestamp',
        count: 6,
      });
      this.tsResolveBuffer = this.device.createBuffer({
        label: 'raytrace-ts-resolve',
        size: 48,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsStagingBuffer = this.device.createBuffer({
        label: 'raytrace-ts-staging',
        size: 48,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }
  }

  uploadScene(gaussians: GaussianBufferData, bvh: BVHBuildResult, sceneBuildTimeMs: number): void {
    this.gaussianBuffer?.destroy();
    this.bvhBuffer?.destroy();

    this.primCount = gaussians.count;
    this.nodeCount = bvh.nodeCount;
    this.surfaceRootIdx = bvh.surfaceRootIdx;
    this.volumetricRootIdx = bvh.volumetricRootIdx;
    this.bvhBuildTimeMs = bvh.buildTimeMs;
    this.sceneBuildTimeMs = sceneBuildTimeMs;

    const gSize = Math.max(64, gaussians.buffer.byteLength);
    this.gaussianBuffer = this.device.createBuffer({
      label: 'gaussians-storage',
      size: gSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.gaussianBuffer, 0, gaussians.buffer);

    const bSize = Math.max(32, bvh.nodesBuffer.byteLength);
    this.bvhBuffer = this.device.createBuffer({
      label: 'bvh-storage',
      size: bSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.bvhBuffer, 0, bvh.nodesBuffer);

    this.statsEpoch++;
    this.framesSinceStatsRead = 10;
    this.resetAccumulation();
    this.rebuildBindGroups();
  }

  resetAccumulation(): void {
    this.frameIndex = 0;
  }

  ensureResolution(renderScale: number): void {
    const cssW = Math.max(64, this.canvas.clientWidth || window.innerWidth || 1280);
    const cssH = Math.max(64, this.canvas.clientHeight || window.innerHeight || 800);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetCanvasW = Math.max(1, Math.round(cssW * dpr));
    const targetCanvasH = Math.max(1, Math.round(cssH * dpr));

    if (this.canvas.width !== targetCanvasW || this.canvas.height !== targetCanvasH) {
      this.canvas.width = targetCanvasW;
      this.canvas.height = targetCanvasH;
    }

    const targetRenderW = Math.max(64, Math.min(1920, Math.round(cssW * renderScale)));
    const targetRenderH = Math.max(64, Math.min(1200, Math.round(cssH * renderScale)));

    if (
      targetRenderW !== this.renderWidth ||
      targetRenderH !== this.renderHeight ||
      targetCanvasW !== this.canvasWidth ||
      targetCanvasH !== this.canvasHeight ||
      !this.accumBuffer ||
      !this.gbufferBuffer
    ) {
      const sizeChanged = targetRenderW !== this.renderWidth || targetRenderH !== this.renderHeight;
      this.canvasWidth = targetCanvasW;
      this.canvasHeight = targetCanvasH;

      if (sizeChanged || !this.accumBuffer || !this.gbufferBuffer) {
        this.renderWidth = targetRenderW;
        this.renderHeight = targetRenderH;

        this.gbufferBuffer?.destroy();
        this.gbufferBuffer = this.device.createBuffer({
          label: 'gbuffer-storage',
          size: this.renderWidth * this.renderHeight * 32,
          usage: GPUBufferUsage.STORAGE,
        });

        this.accumBuffer?.destroy();
        this.accumBuffer = this.device.createBuffer({
          label: 'accum-storage',
          size: this.renderWidth * this.renderHeight * 16,
          usage: GPUBufferUsage.STORAGE,
        });

        this.resetAccumulation();
        this.rebuildBindGroups();
      }
    }
  }

  private rebuildBindGroups(): void {
    if (!this.gaussianBuffer || !this.bvhBuffer || !this.gbufferBuffer || !this.accumBuffer) return;

    this.primaryBindGroup = this.device.createBindGroup({
      label: 'primary-bg',
      layout: this.primaryPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.gaussianBuffer } },
        { binding: 2, resource: { buffer: this.bvhBuffer } },
        { binding: 3, resource: { buffer: this.gbufferBuffer } },
        { binding: 4, resource: { buffer: this.statsBuffer } },
      ],
    });

    this.shadeBindGroup = this.device.createBindGroup({
      label: 'shade-bg',
      layout: this.shadePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.gaussianBuffer } },
        { binding: 2, resource: { buffer: this.bvhBuffer } },
        { binding: 3, resource: { buffer: this.gbufferBuffer } },
        { binding: 4, resource: { buffer: this.statsBuffer } },
      ],
    });

    this.volumetricBindGroup = this.device.createBindGroup({
      label: 'volumetric-bg',
      layout: this.volumetricPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.gaussianBuffer } },
        { binding: 2, resource: { buffer: this.bvhBuffer } },
        { binding: 3, resource: { buffer: this.gbufferBuffer } },
        { binding: 4, resource: { buffer: this.accumBuffer } },
        { binding: 5, resource: { buffer: this.statsBuffer } },
      ],
    });

    this.blitBindGroup = this.device.createBindGroup({
      label: 'blit-bg',
      layout: this.blitPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.blitUniformBuffer } },
        { binding: 1, resource: { buffer: this.accumBuffer } },
      ],
    });
  }

  renderFrame(
    camera: CameraBasis,
    params: RenderParamsState,
    dtMs: number,
    timeSec: number,
    isInteracting = false
  ): TelemetryStats {
    const effectiveScale =
      isInteracting && params.fastDrag ? Math.min(params.renderScale, 0.4) : params.renderScale;
    this.ensureResolution(effectiveScale);

    if (!this.primaryBindGroup || !this.shadeBindGroup || !this.volumetricBindGroup || !this.blitBindGroup) {
      return this.latestStats;
    }

    const flags = computeRenderFlags(params);
    const featureMask = computeStyleFeatureMask(params);
    params.isInteracting = isInteracting;

    packUniforms(
      this.uniformF32,
      this.uniformU32,
      camera,
      params,
      this.renderWidth,
      this.renderHeight,
      this.frameIndex,
      timeSec,
      this.primCount,
      this.nodeCount,
      this.surfaceRootIdx,
      this.volumetricRootIdx
    );

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformF32);

    this.blitUniformU32[0] = this.renderWidth;
    this.blitUniformU32[1] = this.renderHeight;
    this.blitUniformU32[2] = this.canvasWidth;
    this.blitUniformU32[3] = this.canvasHeight;
    this.blitUniformF32[4] = params.exposure;
    this.blitUniformU32[5] = params.debugMode;
    this.blitUniformU32[6] = params.styleMode;
    this.blitUniformU32[7] = featureMask;
    this.blitUniformF32[8] = params.cmykStrength;
    this.blitUniformF32[9] = params.focusDist;
    this.blitUniformF32[10] = params.splitX1;
    this.blitUniformF32[11] = params.splitX2;
    this.device.queue.writeBuffer(this.blitUniformBuffer, 0, this.blitUniformU32);

    this.framesSinceStatsRead++;
    const configKey = `${this.renderWidth}x${this.renderHeight}:${this.primCount}:${params.debugMode}:${params.shadowSamples}:${flags}:${params.styleMode}:${featureMask}:${params.sceneId}:${params.vibePreset}:${params.reflectionStrength.toFixed(2)}:${params.puddleRipple.toFixed(2)}:${params.godRayStrength.toFixed(2)}`;
    if (configKey !== this.lastStatsConfigKey) {
      this.lastStatsConfigKey = configKey;
      this.statsEpoch++;
      this.framesSinceStatsRead = 10;
    }

    this.accumulatedWindowMs += dtMs;
    this.accumulatedWindowFrames++;

    const shouldReadStats = !this.statsReadPending && this.framesSinceStatsRead >= 10;
    if (shouldReadStats) {
      this.device.queue.writeBuffer(this.statsBuffer, 0, this.zeroStats);
    }

    const encoder = this.device.createCommandEncoder();
    const wgX = Math.ceil(this.renderWidth / 8);
    const wgY = Math.ceil(this.renderHeight / 4);

    const useTs = Boolean(shouldReadStats && this.hasTimestampQuery && this.tsQuerySet);
    const primaryDesc: GPUComputePassDescriptor = { label: 'primary-pass' };
    const shadeDesc: GPUComputePassDescriptor = { label: 'shade-pass' };
    const volDesc: GPUComputePassDescriptor = { label: 'volumetric-pass' };
    if (useTs && this.tsQuerySet) {
      primaryDesc.timestampWrites = {
        querySet: this.tsQuerySet,
        beginningOfPassWriteIndex: 0,
        endOfPassWriteIndex: 1,
      };
      shadeDesc.timestampWrites = {
        querySet: this.tsQuerySet,
        beginningOfPassWriteIndex: 2,
        endOfPassWriteIndex: 3,
      };
      volDesc.timestampWrites = {
        querySet: this.tsQuerySet,
        beginningOfPassWriteIndex: 4,
        endOfPassWriteIndex: 5,
      };
    }

    const primaryPass = encoder.beginComputePass(primaryDesc);
    primaryPass.setPipeline(this.primaryPipeline);
    primaryPass.setBindGroup(0, this.primaryBindGroup);
    primaryPass.dispatchWorkgroups(wgX, wgY, 1);
    primaryPass.end();

    const shadePass = encoder.beginComputePass(shadeDesc);
    shadePass.setPipeline(this.shadePipeline);
    shadePass.setBindGroup(0, this.shadeBindGroup);
    shadePass.dispatchWorkgroups(wgX, wgY, 1);
    shadePass.end();

    const volPass = encoder.beginComputePass(volDesc);
    volPass.setPipeline(this.volumetricPipeline);
    volPass.setBindGroup(0, this.volumetricBindGroup);
    volPass.dispatchWorkgroups(wgX, wgY, 1);
    volPass.end();

    if (shouldReadStats) {
      encoder.copyBufferToBuffer(this.statsBuffer, 0, this.statsStagingBuffer, 0, 16);
      if (useTs && this.tsQuerySet && this.tsResolveBuffer && this.tsStagingBuffer) {
        encoder.resolveQuerySet(this.tsQuerySet, 0, 6, this.tsResolveBuffer, 0);
        encoder.copyBufferToBuffer(this.tsResolveBuffer, 0, this.tsStagingBuffer, 0, 48);
      }
    }

    const view = this.context.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      label: 'blit-pass',
      colorAttachments: [
        {
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.02, g: 0.02, b: 0.04, a: 1 },
        },
      ],
    });
    renderPass.setPipeline(this.blitPipeline);
    renderPass.setBindGroup(0, this.blitBindGroup);
    renderPass.draw(3);
    renderPass.end();

    const submitStartMs = performance.now();
    this.device.queue.submit([encoder.finish()]);

    if (shouldReadStats) {
      this.statsReadPending = true;
      const epoch = this.statsEpoch;
      const fallbackFrameMs = this.latestStats.frameTimeMs > 0 ? this.latestStats.frameTimeMs : dtMs;
      this.framesSinceStatsRead = 0;

      const useHwTs = Boolean(this.hasTimestampQuery && this.tsStagingBuffer);
      const readPromises: Array<Promise<void>> = [
        this.statsStagingBuffer.mapAsync(GPUMapMode.READ),
      ];
      let queuePassMs = 0;
      if (useHwTs && this.tsStagingBuffer) {
        readPromises.push(this.tsStagingBuffer.mapAsync(GPUMapMode.READ));
      } else {
        readPromises.push(
          this.device.queue.onSubmittedWorkDone().then(() => {
            queuePassMs = performance.now() - submitStartMs;
          })
        );
      }

      Promise.all(readPromises)
        .then(() => {
          const data = new Uint32Array(this.statsStagingBuffer.getMappedRange());
          const pRays = data[0];
          const sRays = data[1];
          const bvhVisits = data[2];
          const gTests = data[3];
          this.statsStagingBuffer.unmap();

          let dPrimary = 0;
          let dShade = 0;
          let dVol = 0;
          if (useHwTs && this.tsStagingBuffer) {
            const ts = new BigUint64Array(this.tsStagingBuffer.getMappedRange());
            dPrimary = ts[1] > ts[0] ? Number(ts[1] - ts[0]) * 1e-6 : 0;
            dShade = ts[3] > ts[2] ? Number(ts[3] - ts[2]) * 1e-6 : 0;
            dVol = ts[5] > ts[4] ? Number(ts[5] - ts[4]) * 1e-6 : 0;
            this.tsStagingBuffer.unmap();
          }

          this.statsReadPending = false;
          if (epoch !== this.statsEpoch) {
            return;
          }

          if (useHwTs) {
            const totalTs = dPrimary + dShade + dVol;
            if (totalTs > 0) {
              this.latestStats.primaryMs = dPrimary;
              this.latestStats.shadeMs = dShade;
              this.latestStats.volMs = dVol;
              this.latestStats.gpuPassMs = totalTs;
              this.latestStats.gpuTimerMode = 'TS';
            }
          } else {
            this.latestStats.primaryMs = 0;
            this.latestStats.shadeMs = 0;
            this.latestStats.volMs = 0;
            this.latestStats.gpuPassMs = queuePassMs;
            this.latestStats.gpuTimerMode = 'Q';
          }

          const totalRays = pRays + sRays;
          const denomMs = Math.max(
            0.1,
            this.latestStats.gpuPassMs > 0 ? this.latestStats.gpuPassMs : fallbackFrameMs
          );
          this.latestStats.primaryRays = pRays;
          this.latestStats.shadowRays = sRays;
          this.latestStats.totalRaysPerSec = totalRays / (denomMs * 0.001);
          this.latestStats.avgBvhNodesPerRay = totalRays > 0 ? bvhVisits / totalRays : 0;
          this.latestStats.avgGaussTestsPerRay = totalRays > 0 ? gTests / totalRays : 0;
        })
        .catch(() => {
          try {
            this.statsStagingBuffer.unmap();
          } catch {
            // ignore
          }
          try {
            this.tsStagingBuffer?.unmap();
          } catch {
            // ignore
          }
          this.statsReadPending = false;
        });
    }

    if (this.accumulatedWindowMs >= 250 && this.accumulatedWindowFrames > 0) {
      const avgMs = this.accumulatedWindowMs / this.accumulatedWindowFrames;
      this.latestStats.frameTimeMs = avgMs;
      this.latestStats.fps = 1000 / Math.max(0.01, avgMs);
      this.accumulatedWindowMs = 0;
      this.accumulatedWindowFrames = 0;
    }

    this.latestStats.renderWidth = this.renderWidth;
    this.latestStats.renderHeight = this.renderHeight;
    this.latestStats.canvasWidth = this.canvasWidth;
    this.latestStats.canvasHeight = this.canvasHeight;
    this.latestStats.primCount = this.primCount;
    this.latestStats.nodeCount = this.nodeCount;
    this.latestStats.bvhBuildTimeMs = this.bvhBuildTimeMs;
    this.latestStats.sceneBuildTimeMs = this.sceneBuildTimeMs;
    this.latestStats.frameIndex = this.frameIndex;

    this.frameIndex++;
    return this.latestStats;
  }

  getLatestStats(): TelemetryStats {
    return this.latestStats;
  }

  /**
   * Renders synchronously inside an active animation frame and immediately copies
   * the presented WebGPU swapchain buffer onto an offscreen 2D canvas before swap.
   */
  captureFrameTo2D(
    camera: CameraBasis,
    params: RenderParamsState,
    timeSec: number,
    targetW: number,
    targetH: number
  ): HTMLCanvasElement {
    this.renderFrame(camera, params, 16.6, timeSec, false);
    const out = document.createElement('canvas');
    out.width = targetW;
    out.height = targetH;
    const ctx = out.getContext('2d');
    if (ctx) {
      ctx.drawImage(this.canvas, 0, 0, targetW, targetH);
    }
    return out;
  }

  async waitForGpuIdle(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }
}
