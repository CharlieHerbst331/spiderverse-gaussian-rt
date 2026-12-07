import './styles.css';
import { buildGaussianSAHBVH, type BVHBuildResult } from './bvh/sahBvh.ts';
import { OrbitFlyCamera, type CameraControlMode, type SceneId } from './core/camera.ts';
import { ModalRenderClient, type ModalFrameStats } from './core/modalClient.ts';
import {
  WebGPUGaussianRenderer,
  packUniforms,
  type RenderParamsState,
} from './core/renderer.ts';
import {
  buildGate1ValidationScene,
  type DensityPresetId,
} from './scenes/gate1ValidationScene.ts';
import { buildMidnightAlleyScene } from './scenes/midnightAlleyScene.ts';
import { buildNeonAlleyScene } from './scenes/neonAlleyScene.ts';
import { buildNoirPortalScene } from './scenes/noirPortalScene.ts';
import { parse3DGSPly } from './scenes/plyLoader.ts';
import { buildPortalScene } from './scenes/portalScene.ts';
import { WorldChunkManager } from './scenes/worldChunkManager.ts';
import {
  SCALING_DENSITIES,
  generate6PanelAblation,
  type AblationStep,
  type BenchmarkRow,
} from './ui/exporter.ts';
import { SpiderVerseHud, type ComputeBackend } from './ui/hud.ts';

function showFatalError(msg: string): void {
  const overlay = document.getElementById('error-overlay');
  const text = document.getElementById('error-message');
  if (overlay && text) {
    text.textContent = msg;
    overlay.classList.remove('hidden');
  }
}

function applySceneLightingDefaults(params: RenderParamsState, sceneId: SceneId): void {
  params.sceneId = sceneId;
  params.inkThreshold = 0.36;
  params.cmykStrength = 0.55;
  params.strokeSharpness = 2.2;
  params.portalWorldBVibe = 'spiderverse';
  params.portalLightFilter = 0;
  if (sceneId === 'alley') {
    params.vibePreset = 'spiderverse';
    params.lightPos = [1.75, 4.65, 0.85];
    params.lightRadius = 0.3;
    params.lightIntensity = 4.4;
    params.lightColor = [1.0, 0.78, 0.48];
    params.focusDist = 4.8;
    params.exposure = 1.18;
    params.neonIntensity = 1.0;
    params.neon1Pos = [-2.3, 2.05, -2.85];
    params.neon1Intensity = 2.3;
    params.neon2Pos = [2.3, 2.55, -1.55];
    params.neon2Intensity = 2.2;
    params.reflectionStrength = 0.84;
    params.puddleRipple = 0.32;
    params.godRayStrength = 1.25;
    params.volDensityScale = 1.0;
  } else if (sceneId === 'midnight') {
    params.vibePreset = 'spiderverse';
    params.lightPos = [-1.45, 3.85, -0.55];
    params.lightRadius = 0.22;
    params.lightIntensity = 1.85;
    params.lightColor = [1.0, 0.68, 0.34];
    params.focusDist = 5.0;
    params.exposure = 0.82;
    params.neonIntensity = 0.95;
    params.neon1Pos = [-1.85, 2.35, -2.1];
    params.neon1Intensity = 1.25;
    params.neon2Pos = [1.85, 1.95, -0.4];
    params.neon2Intensity = 1.05;
    params.reflectionStrength = 0.88;
    params.puddleRipple = 0.28;
    params.godRayStrength = 0.85;
    params.volDensityScale = 0.58;
  } else if (sceneId === 'portal') {
    params.vibePreset = 'arcane';
    params.portalWorldBVibe = 'spiderverse';
    params.portalLightFilter = 0;
    params.lightPos = [2.15, 3.65, 1.85];
    params.lightRadius = 0.32;
    params.lightIntensity = 2.55;
    params.lightColor = [1.0, 0.78, 0.44];
    params.focusDist = 4.6;
    params.exposure = 0.96;
    params.neonIntensity = 1.0;
    params.neon1Pos = [-2.05, 1.35, 0.35];
    params.neon1Intensity = 1.85;
    params.neon2Pos = [0.0, 1.72, -0.72];
    params.neon2Intensity = 1.75;
    params.reflectionStrength = 0.88;
    params.puddleRipple = 0.24;
    params.godRayStrength = 0.95;
    params.volDensityScale = 0.68;
  } else if (sceneId === 'noirportal') {
    params.vibePreset = 'arcane';
    params.portalWorldBVibe = 'noir';
    params.portalLightFilter = 0;
    params.lightPos = [-2.25, 2.75, 2.35];
    params.lightRadius = 0.28;
    params.lightIntensity = 1.65;
    params.lightColor = [1.0, 0.76, 0.42];
    params.focusDist = 4.6;
    params.exposure = 0.94;
    params.strokeSharpness = 2.35;
    params.neonIntensity = 0.95;
    params.neon1Pos = [-2.05, 1.95, 0.85];
    params.neon1Intensity = 1.25;
    params.neon2Pos = [0.0, 1.72, -0.75];
    params.neon2Intensity = 1.15;
    params.reflectionStrength = 0.88;
    params.puddleRipple = 0.24;
    params.godRayStrength = 1.15;
    params.volDensityScale = 0.55;
  } else if (sceneId === 'ply') {
    params.vibePreset = 'spiderverse';
    params.lightPos = [2.45, 4.15, 2.15];
    params.lightRadius = 0.36;
    params.lightIntensity = 4.1;
    params.lightColor = [1.0, 0.88, 0.68];
    params.focusDist = 4.4;
    params.exposure = 1.18;
    params.neonIntensity = 0.95;
    params.neon1Pos = [-2.2, 1.85, -1.6];
    params.neon1Intensity = 2.0;
    params.neon2Pos = [2.2, 2.25, -1.5];
    params.neon2Intensity = 2.0;
    params.reflectionStrength = 0.84;
    params.puddleRipple = 0.18;
    params.godRayStrength = 1.05;
    params.volDensityScale = 1.0;
  } else if (sceneId === 'sponza') {
    params.vibePreset = 'spiderverse';
    params.lightPos = [12.0, 28.0, -14.0];
    params.lightRadius = 0.55;
    params.lightIntensity = 3.15;
    params.lightColor = [1.0, 0.88, 0.68];
    params.focusDist = 11.0;
    params.inkThreshold = 0.34;
    params.cmykStrength = 0.42;
    params.strokeSharpness = 2.45;
    params.exposure = 1.22;
    params.neonIntensity = 0.75;
    params.neon1Pos = [-5.2, 2.0, -2.15];
    params.neon1Intensity = 0.90;
    params.neon2Pos = [4.3, 2.0, 1.62];
    params.neon2Intensity = 0.90;
    params.reflectionStrength = 0.26;
    params.puddleRipple = 0.14;
    params.godRayStrength = 0.0;
    params.volDensityScale = 0.0;
  } else {
    params.vibePreset = 'spiderverse';
    params.lightPos = [2.25, 4.45, 1.95];
    params.lightRadius = 0.34;
    params.lightIntensity = 3.3;
    params.lightColor = [1.0, 0.94, 0.84];
    params.focusDist = 5.5;
    params.exposure = 1.15;
    params.reflectionStrength = 0.82;
    params.puddleRipple = 0.20;
    params.godRayStrength = 0.95;
    params.volDensityScale = 1.0;
  }
}

async function bootstrap(): Promise<void> {
  const gpuCanvas = document.getElementById('gpu-canvas') as HTMLCanvasElement | null;
  const modalCanvas = document.getElementById('modal-canvas') as HTMLCanvasElement | null;
  const hudRoot = document.getElementById('hud-root');
  if (!gpuCanvas || !modalCanvas || !hudRoot) {
    throw new Error('Missing canvas or HUD root element');
  }

  const modalCtx = modalCanvas.getContext('2d');
  if (!modalCtx) {
    throw new Error('Failed to obtain 2D context for Modal canvas');
  }

  const renderer = new WebGPUGaussianRenderer(gpuCanvas);
  await renderer.init();

  const camera = new OrbitFlyCamera(gpuCanvas);
  const params: RenderParamsState = {
    sceneId: 'alley',
    styleMode: 0,
    vibePreset: 'spiderverse',
    portalWorldBVibe: 'spiderverse',
    portalLightFilter: 0,
    enableGouache: true,
    enableHatching: true,
    enableBenDay: true,
    enableInkOutlines: true,
    enableCmykDof: true,
    enableNeonRims: true,
    enableReflections: true,
    enableGodRays: true,
    enableNeonGI: true,
    animateOnTwos: false,
    hatchFreq: 28,
    halftoneFreq: 32,
    inkThreshold: 0.36,
    cmykStrength: 0.55,
    strokeSharpness: 2.2,
    focusDist: 4.8,
    splitX1: 0.33,
    splitX2: 0.67,
    neonIntensity: 1.0,
    reflectionStrength: 0.84,
    puddleRipple: 0.32,
    godRayStrength: 1.25,
    neon1Pos: [-2.3, 2.05, -2.85],
    neon1Intensity: 2.3,
    neon2Pos: [2.3, 2.55, -1.55],
    neon2Intensity: 2.2,
    fastDrag: true,
    lightPos: [1.75, 4.65, 0.85],
    lightRadius: 0.3,
    lightIntensity: 4.4,
    lightColor: [1.0, 0.78, 0.48],
    shadowSamples: 1,
    renderScale: 0.75,
    exposure: 1.18,
    shadowBiasScale: 1.0,
    volDensityScale: 1.0,
    debugMode: 0,
    enableAreaShadows: true,
    enableVolumetric: true,
    enableAccumulate: true,
    showLightOrb: true,
  };

  applySceneLightingDefaults(params, 'alley');
  camera.setScenePresets('alley', true, true);

  let currentScene: SceneId = 'alley';
  let currentDensity: DensityPresetId = '60k';
  let currentBackend: ComputeBackend = 'local';
  let currentBvh!: BVHBuildResult;
  let currentSceneBuildMs = 0;

  let lightOrbitEnabled = false;
  let lightOrbitAngle = 0.6;

  // PLY cached state for instant De-Light relighting toggle & drag-and-drop
  let rawPlyBuffer: ArrayBuffer | null = null;
  let rawPlyName = 'berkeley_campanile.ply';
  let deLightPly = true;
  let plyLoadGeneration = 0;

  // Walkable chunk-loaded stylized Valorant-scale arena manager
  const chunkManager = new WorldChunkManager();
  let arenaLoadGeneration = 0;
  let lastChunkCheckPos: [number, number, number] = [0, 1.65, 13.8];
  let lastMinimapDrawMs = 0;

  // Modal streaming state
  const modalClient = new ModalRenderClient();
  const modalUniformF32 = new Float32Array(64);
  const modalUniformU32 = new Uint32Array(modalUniformF32.buffer);
  let modalFrameIndex = 0;
  let lastModalW = 0;
  let lastModalH = 0;
  let modalSessionGeneration = 0;
  let modalSceneKeyUploaded = '';
  let modalFpsEma = 0;
  let lastModalRecvMs = 0;

  // Gate 4: Export / Benchmark task coordinator + On-Twos (12 FPS) cadence state
  let isBusyTask = false;
  let lastTwosDispatchMs = 0;
  let camDirtyDuringTwos = false;
  let pendingModalWaiter: {
    minFrameIndex: number;
    resolve: (stats: ModalFrameStats) => void;
    reject: (err: Error) => void;
  } | null = null;
  let runAblationTask: () => Promise<void> = async () => {};
  let runBenchmarkTask: () => Promise<void> = async () => {};

  const currentSceneKey = () =>
    `${currentScene}:${currentDensity}:${currentScene === 'ply' ? `${rawPlyName}:${deLightPly}` : currentScene === 'sponza' ? chunkManager.getStatus().loadedKeys.join(',') : ''}:${currentBvh.reorderedGaussians.count}:${currentBvh.nodeCount}`;

  const resetModalAccum = () => {
    modalFrameIndex = 0;
  };

  const ensureModalActive = async () => {
    const gen = ++modalSessionGeneration;
    modalCanvas.classList.remove('hidden');
    try {
      const health = await modalClient.checkHealth();
      if (gen !== modalSessionGeneration || currentBackend !== 'modal') return;

      const wantedKey = currentSceneKey();
      const serverMatches =
        health.hasScene &&
        health.primCount === currentBvh.reorderedGaussians.count &&
        modalSceneKeyUploaded === wantedKey;

      if (!serverMatches) {
        await modalClient.uploadScene(currentBvh);
        if (gen !== modalSessionGeneration || currentBackend !== 'modal') return;
        modalSceneKeyUploaded = wantedKey;
      } else {
        modalClient.sceneUploaded = true;
      }

      if (!modalClient.connected) {
        await modalClient.connectWebSocket();
      }
      if (gen !== modalSessionGeneration || currentBackend !== 'modal') return;

      resetModalAccum();
    } catch (err) {
      if (gen !== modalSessionGeneration) return;
      const msg = err instanceof Error ? err.message : String(err);
      modalClient.disconnect();
      currentBackend = 'local';
      modalCanvas.classList.add('hidden');
      hud.setActiveBackend('local');
      hud.updateModalStatus({
        text: `Fallback Local: ${msg}`,
        tone: 'err',
        estimatedUsd: modalClient.getEstimatedSessionUsd(),
        gpuName: modalClient.gpuName,
      });
    }
  };

  const applyPlyBuffer = (
    buf: ArrayBuffer,
    fileName: string,
    resetCamera: boolean
  ) => {
    const prevScene = currentScene;
    arenaLoadGeneration++;
    chunkManager.invalidate();
    if (prevScene === 'sponza') {
      camera.setWalkConfig(null, null);
      camera.setControlMode('orbit');
      hud.setActiveCameraMode('orbit');
    }
    hud.updateChunkMinimap(false, null);

    rawPlyBuffer = buf;
    rawPlyName = fileName;
    currentScene = 'ply';
    hud.setActiveScene('ply');
    hud.setPlyStatus(`Parsing ${fileName}...`);

    const parsed = parse3DGSPly(buf, fileName, {
      stripBakedHighlights: deLightPly,
      addReflectivePlinth: true,
    });
    const bvh = buildGaussianSAHBVH(parsed.built.gaussians);
    currentBvh = bvh;
    currentSceneBuildMs = parsed.built.buildTimeMs;

    renderer.uploadScene(bvh.reorderedGaussians, bvh, parsed.built.buildTimeMs);
    resetModalAccum();
    hud.setPlyStatus(
      `${parsed.fileName} · ${parsed.keptCount.toLocaleString()} splats (${parsed.format === 'binary_little_endian' ? 'bin' : 'ascii'})`
    );

    if (resetCamera) {
      applySceneLightingDefaults(params, 'ply');
      camera.setScenePresets('ply', true, true);
      hud.setCameraPresets(camera.presets, 0);
      hud.syncSlidersFromParams();
    }

    if (currentBackend === 'modal') {
      void ensureModalActive();
    }
  };

  const loadSamplePly = async (resetCamera: boolean) => {
    const gen = ++plyLoadGeneration;
    if (rawPlyBuffer && rawPlyName === 'berkeley_campanile.ply') {
      applyPlyBuffer(rawPlyBuffer, rawPlyName, resetCamera);
      return;
    }
    hud.setPlyStatus('Fetching /samples/berkeley_campanile.ply...');
    const resp = await fetch('/samples/berkeley_campanile.ply');
    if (!resp.ok) {
      throw new Error(`Failed to fetch sample PLY (HTTP ${resp.status})`);
    }
    const buf = await resp.arrayBuffer();
    if (gen !== plyLoadGeneration) return;
    applyPlyBuffer(buf, 'berkeley_campanile.ply', resetCamera);
  };

  const loadPlyFromFile = async (file: File) => {
    const gen = ++plyLoadGeneration;
    hud.setPlyStatus(`Reading ${file.name}...`);
    const buf = await file.arrayBuffer();
    if (gen !== plyLoadGeneration) return;
    applyPlyBuffer(buf, file.name, true);
  };

  const buildProceduralScene = (sceneId: SceneId, densityId: DensityPresetId) => {
    if (sceneId === 'alley') return buildNeonAlleyScene(densityId);
    if (sceneId === 'midnight') return buildMidnightAlleyScene(densityId);
    if (sceneId === 'portal') return buildPortalScene(densityId);
    if (sceneId === 'noirportal') return buildNoirPortalScene(densityId);
    return buildGate1ValidationScene(densityId);
  };

  const getSponzaStreamBudget = (): { maxPrims: number; radiusM: number } =>
    currentBackend === 'modal'
      ? { maxPrims: 330_000, radiusM: 52 }
      : { maxPrims: 330_000, radiusM: 52 };

  const triggerSponzaChunkStream = async (force = false) => {
    if (currentScene !== 'sponza' || isBusyTask) return;
    const pos = camera.getPosition();
    if (!force) {
      const moved = Math.hypot(
        pos[0] - lastChunkCheckPos[0],
        pos[2] - lastChunkCheckPos[2]
      );
      if (moved < 1.35) return;
    }
    lastChunkCheckPos = [pos[0], pos[1], pos[2]];
    const gen = arenaLoadGeneration;
    const { maxPrims, radiusM } = getSponzaStreamBudget();
    const yaw = camera.getYaw();
    const focusPos: [number, number, number] = [
      pos[0] + Math.sin(yaw) * 6.5,
      pos[1],
      pos[2] - Math.cos(yaw) * 6.5,
    ];

    await chunkManager.updateForPosition(
      pos,
      maxPrims,
      radiusM,
      (bvh, status) => {
        if (gen !== arenaLoadGeneration || currentScene !== 'sponza') return;
        currentBvh = bvh;
        currentSceneBuildMs = status.buildTimeMs;
        renderer.uploadScene(bvh.reorderedGaussians, bvh, status.buildTimeMs);
        renderer.resetAccumulation();
        resetModalAccum();

        hud.setPlyStatus(
          `${status.manifest?.worldName ?? 'Crytek Sponza'} · ${status.loadedKeys.length}/${status.totalChunks} chunks (${status.activePrims.toLocaleString()} / ${status.totalWorldPrims.toLocaleString()} prims)`
        );
        hud.updateChunkMinimap(true, status, camera.getPosition(), camera.getYaw());

        if (currentBackend === 'modal') {
          void ensureModalActive();
        }
      },
      focusPos
    );
  };

  const loadSponzaWorld = async (resetCamera: boolean) => {
    const gen = ++arenaLoadGeneration;
    plyLoadGeneration++;
    currentScene = 'sponza';
    chunkManager.invalidate();
    hud.setActiveScene('sponza');
    hud.setPlyStatus('Loading Crytek Sponza chunk manifest...');

    const manifest = await chunkManager.loadManifest('/world_chunks/sponza/manifest.json');
    if (gen !== arenaLoadGeneration || currentScene !== 'sponza') return;

    camera.setWalkConfig(manifest.presets, (x, z, eyeY) =>
      chunkManager.getGroundHeightAt(x, z, eyeY)
    );
    camera.setScenePresets('sponza', true, resetCamera);
    camera.setControlMode('walk');
    hud.setActiveCameraMode('walk');
    hud.setCameraPresets(camera.presets, 0);

    if (resetCamera) {
      applySceneLightingDefaults(params, 'sponza');
      hud.syncSlidersFromParams();
    }

    lastChunkCheckPos = [1e9, 0, 1e9];
    await triggerSponzaChunkStream(true);
  };

  const loadScene = (sceneId: SceneId, densityId: DensityPresetId, resetCamera = false) => {
    if (sceneId === 'ply') {
      void loadSamplePly(resetCamera).catch((err) => {
        console.error('[PLY]', err);
        hud.setPlyStatus(err instanceof Error ? err.message : 'PLY load error');
      });
      return;
    }

    if (sceneId === 'sponza') {
      void loadSponzaWorld(resetCamera).catch((err) => {
        console.error('[Sponza]', err);
        hud.setPlyStatus(err instanceof Error ? err.message : 'Sponza load error');
      });
      return;
    }

    const prevScene = currentScene;
    arenaLoadGeneration++;
    chunkManager.invalidate();
    if (prevScene === 'sponza') {
      camera.setWalkConfig(null, null);
      camera.setControlMode('orbit');
      hud.setActiveCameraMode('orbit');
    }
    hud.updateChunkMinimap(false, null);
    hud.setPlyStatus('');

    plyLoadGeneration++;
    currentScene = sceneId;
    currentDensity = densityId;

    const built = buildProceduralScene(sceneId, densityId);
    const bvh = buildGaussianSAHBVH(built.gaussians);
    currentBvh = bvh;
    currentSceneBuildMs = built.buildTimeMs;

    renderer.uploadScene(bvh.reorderedGaussians, bvh, built.buildTimeMs);
    resetModalAccum();

    if (resetCamera) {
      applySceneLightingDefaults(params, sceneId);
      camera.setScenePresets(sceneId, true, true);
      hud.setCameraPresets(camera.presets, 0);
      hud.syncSlidersFromParams();
    }

    if (currentBackend === 'modal') {
      void ensureModalActive();
    }
  };

  const hud = new SpiderVerseHud(
    hudRoot,
    params,
    {
      onSelectBackend: (backend) => {
        if (backend === currentBackend) return;
        currentBackend = backend;
        if (backend === 'modal') {
          if (currentScene === 'sponza' && chunkManager.getManifest()) {
            chunkManager.invalidate();
            void triggerSponzaChunkStream(true).catch((err) => console.error('[Sponza]', err));
          } else {
            void ensureModalActive();
          }
        } else {
          modalSessionGeneration++;
          modalClient.disconnect();
          modalCanvas.classList.add('hidden');
          if (currentScene === 'sponza' && chunkManager.getManifest()) {
            chunkManager.invalidate();
            void triggerSponzaChunkStream(true).catch((err) => console.error('[Sponza]', err));
          }
          renderer.resetAccumulation();
        }
      },
      onSelectScene: (sceneId) => {
        loadScene(sceneId, currentDensity, true);
      },
      onSelectCameraMode: (mode: CameraControlMode) => {
        camera.setControlMode(mode);
        hud.setActiveCameraMode(mode);
        renderer.resetAccumulation();
        resetModalAccum();
      },
      onSelectCameraPreset: (idx) => {
        camera.applyPreset(idx, currentScene === 'sponza');
        renderer.resetAccumulation();
        resetModalAccum();
        if (currentScene === 'sponza') {
          void triggerSponzaChunkStream(true).catch((err) => console.error('[Sponza]', err));
        }
      },
      onSelectDensity: (id) => {
        if (currentScene === 'ply' || currentScene === 'sponza') return;
        loadScene(currentScene, id, false);
      },
      onParamsChanged: (resetAccum) => {
        if (resetAccum) {
          renderer.resetAccumulation();
          resetModalAccum();
        } else if (currentBackend === 'modal') {
          const maxStatic = params.enableAccumulate ? 32 : 1;
          modalFrameIndex = Math.max(0, Math.min(modalFrameIndex, maxStatic - 1));
        }
      },
      onToggleLightOrbit: (enabled) => {
        lightOrbitEnabled = enabled;
      },
      onLoadPlyFile: (file) => {
        void loadPlyFromFile(file).catch((err) => {
          console.error('[PLY]', err);
          hud.setPlyStatus(err instanceof Error ? err.message : 'PLY parse error');
        });
      },
      onToggleDeLightPly: (enabled) => {
        deLightPly = enabled;
        if (currentScene === 'ply' && rawPlyBuffer) {
          applyPlyBuffer(rawPlyBuffer, rawPlyName, false);
        }
      },
      onToggleAnimateOnTwos: (enabled) => {
        params.animateOnTwos = enabled;
        lastTwosDispatchMs = 0;
        camDirtyDuringTwos = true;
      },
      onRunAblation: () => {
        void runAblationTask();
      },
      onRunBenchmark: () => {
        void runBenchmarkTask();
      },
    },
    camera.presets
  );

  // Drag-and-drop .ply anywhere on the viewport
  const dropOverlay = document.getElementById('drop-overlay');
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    dropOverlay?.classList.remove('hidden');
  });
  window.addEventListener('dragover', (e) => {
    e.preventDefault();
  });
  window.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay?.classList.add('hidden');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay?.classList.add('hidden');
    const file = e.dataTransfer?.files?.[0];
    if (file && file.name.toLowerCase().endsWith('.ply')) {
      void loadPlyFromFile(file).catch((err) => {
        console.error('[PLY]', err);
        hud.setPlyStatus(err instanceof Error ? err.message : 'PLY drop error');
      });
    }
  });

  modalClient.setCallbacks(
    (bitmap, stats) => {
      if (currentBackend !== 'modal') {
        bitmap.close();
        return;
      }
      if (modalCanvas.width !== bitmap.width || modalCanvas.height !== bitmap.height) {
        modalCanvas.width = bitmap.width;
        modalCanvas.height = bitmap.height;
      }
      modalCtx.drawImage(bitmap, 0, 0);
      bitmap.close();

      const now = performance.now();
      const dtRecv = lastModalRecvMs > 0 ? Math.max(1, now - lastModalRecvMs) : stats.roundTripMs;
      lastModalRecvMs = now;
      const instFps = 1000 / dtRecv;
      modalFpsEma = modalFpsEma === 0 ? instFps : modalFpsEma * 0.8 + instFps * 0.2;

      const totalRays = stats.primaryRays + stats.shadowRays;
      const totalRaysPerSec = (totalRays * 1000) / Math.max(0.5, stats.gpuPassMs);

      hud.updateTelemetry({
        fps: modalFpsEma,
        frameTimeMs: stats.roundTripMs,
        gpuPassMs: stats.gpuPassMs,
        primaryMs: stats.primaryMs,
        shadeMs: stats.shadeMs,
        volMs: stats.volMs,
        gpuTimerMode: 'TS',
        renderWidth: modalCanvas.width,
        renderHeight: modalCanvas.height,
        canvasWidth: gpuCanvas.width,
        canvasHeight: gpuCanvas.height,
        primCount: currentBvh.reorderedGaussians.count,
        nodeCount: currentBvh.nodeCount,
        bvhBuildTimeMs: currentBvh.buildTimeMs,
        sceneBuildTimeMs: currentSceneBuildMs,
        primaryRays: stats.primaryRays,
        shadowRays: stats.shadowRays,
        totalRaysPerSec,
        avgBvhNodesPerRay: stats.avgBvhNodesPerRay,
        avgGaussTestsPerRay: stats.avgGaussTestsPerRay,
        frameIndex: modalFrameIndex,
        gpuInfo: 'NVIDIA L40S (Modal)',
      });
      hud.updateModalStatus(modalClient.getStatusSnapshot());
      if (pendingModalWaiter && modalFrameIndex >= pendingModalWaiter.minFrameIndex) {
        const w = pendingModalWaiter;
        pendingModalWaiter = null;
        w.resolve(stats);
      }
    },
    (status) => {
      hud.updateModalStatus(status);
    },
    (errMsg) => {
      console.error('[Modal]', errMsg);
      if (pendingModalWaiter) {
        const w = pendingModalWaiter;
        pendingModalWaiter = null;
        w.reject(new Error(errMsg));
      }
    }
  );

  const sleep = (ms: number) => new Promise<void>((r) => window.setTimeout(r, ms));
  const nextAnimationFrame = () =>
    new Promise<number>((r) => window.requestAnimationFrame(r));

  const snapshotParams = (): RenderParamsState => ({
    ...params,
    lightPos: [...params.lightPos] as [number, number, number],
    lightColor: [...params.lightColor] as [number, number, number],
    neon1Pos: [...params.neon1Pos] as [number, number, number],
    neon2Pos: [...params.neon2Pos] as [number, number, number],
  });

  const restoreParams = (saved: RenderParamsState): void => {
    Object.assign(params, saved, {
      lightPos: [...saved.lightPos] as [number, number, number],
      lightColor: [...saved.lightColor] as [number, number, number],
      neon1Pos: [...saved.neon1Pos] as [number, number, number],
      neon2Pos: [...saved.neon2Pos] as [number, number, number],
    });
    hud.syncSlidersFromParams();
  };

  const sendAndAwaitModalFrame = async (
    basis: ReturnType<OrbitFlyCamera['computeBasis']>,
    w: number,
    h: number,
    frameIdx: number,
    timeSecVal: number
  ): Promise<ModalFrameStats> => {
    while (!modalClient.canSend(false)) {
      await sleep(10);
    }
    params.isInteracting = false;
    packUniforms(
      modalUniformF32,
      modalUniformU32,
      basis,
      params,
      w,
      h,
      frameIdx,
      timeSecVal,
      currentBvh.reorderedGaussians.count,
      currentBvh.nodeCount,
      currentBvh.surfaceRootIdx,
      currentBvh.volumetricRootIdx
    );
    return await new Promise<ModalFrameStats>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        if (pendingModalWaiter?.minFrameIndex === frameIdx) {
          pendingModalWaiter = null;
          reject(new Error(`Timed out waiting for Modal L40S frame ${frameIdx}`));
        }
      }, 20000);
      pendingModalWaiter = {
        minFrameIndex: frameIdx,
        resolve: (st) => {
          window.clearTimeout(timer);
          resolve(st);
        },
        reject: (err) => {
          window.clearTimeout(timer);
          reject(err);
        },
      };
      modalFrameIndex = frameIdx - 1;
      if (!modalClient.sendFrame(modalUniformF32, false)) {
        pendingModalWaiter = null;
        window.clearTimeout(timer);
        reject(new Error('Modal WebSocket sendFrame failed'));
      } else {
        modalFrameIndex = frameIdx;
      }
    });
  };

  runAblationTask = async () => {
    if (isBusyTask) return;
    isBusyTask = true;
    const saved = snapshotParams();
    const savedOrbit = lightOrbitEnabled;
    lightOrbitEnabled = false;
    const freezeTime = performance.now() * 0.001;

    try {
      hud.setAblationStatus('Preparing 6-panel ablation capture...', true);
      if (currentBackend === 'modal') {
        if (!modalClient.connected || !modalClient.sceneUploaded) {
          await ensureModalActive();
        }
        await sleep(140);
      }

      const basis = camera.computeBasis();
      const backendLabel =
        currentBackend === 'modal' ? 'NVIDIA L40S (Modal CUDA)' : 'Apple M2 (Local WebGPU)';
      const sceneLabel =
        currentScene === 'alley'
          ? `Neon Alley (${currentDensity})`
          : currentScene === 'midnight'
            ? `Midnight (${currentDensity})`
            : currentScene === 'portal'
              ? `Multiverse Portal (${currentDensity})`
              : currentScene === 'noirportal'
                ? `Noir Rift (${currentDensity})`
                : currentScene === 'sponza'
                  ? 'Crytek Sponza (Chunk-Loaded)'
                  : currentScene === 'courtyard'
                    ? `Courtyard (${currentDensity})`
                    : rawPlyName;

      const result = await generate6PanelAblation(
        async (step: AblationStep) => {
          step.apply(params);
          params.debugMode = 0;

          if (currentBackend === 'modal') {
            modalFrameIndex = 0;
            await sendAndAwaitModalFrame(basis, 960, 608, 0, freezeTime);
            await sendAndAwaitModalFrame(basis, 960, 608, 1, freezeTime);
            const panel = document.createElement('canvas');
            panel.width = 600;
            panel.height = 380;
            const pctx = panel.getContext('2d');
            pctx?.drawImage(modalCanvas, 0, 0, 600, 380);
            return panel;
          }

          renderer.resetAccumulation();
          for (let f = 0; f < 3; f++) {
            await nextAnimationFrame();
            renderer.renderFrame(basis, params, 16.6, freezeTime, false);
          }
          return await new Promise<HTMLCanvasElement>((resolve) => {
            window.requestAnimationFrame(() => {
              resolve(renderer.captureFrameTo2D(basis, params, freezeTime, 600, 380));
            });
          });
        },
        backendLabel,
        sceneLabel,
        (msg) => hud.setAblationStatus(msg, true)
      );

      hud.setAblationResult(result.dataUrl, result.width, result.height);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[Ablation]', err);
      hud.setAblationStatus(`Ablation failed: ${msg}`, false);
    } finally {
      restoreParams(saved);
      lightOrbitEnabled = savedOrbit;
      renderer.resetAccumulation();
      resetModalAccum();
      isBusyTask = false;
    }
  };

  runBenchmarkTask = async () => {
    if (isBusyTask) return;
    isBusyTask = true;
    const saved = snapshotParams();
    const savedScene = currentScene;
    const savedDensity = currentDensity;
    const savedOrbit = lightOrbitEnabled;
    lightOrbitEnabled = false;
    const benchSceneId: SceneId =
      currentScene === 'ply' || currentScene === 'sponza' ? 'alley' : currentScene;
    const rows: BenchmarkRow[] = [];

    try {
      if (savedScene === 'ply' || savedScene === 'sponza') {
        applySceneLightingDefaults(params, 'alley');
        camera.setScenePresets('alley', true, false);
      }
      if (currentBackend === 'modal') {
        await sleep(140);
      }

      const basis = camera.computeBasis();
      const freezeTime = performance.now() * 0.001;

      for (const dId of SCALING_DENSITIES) {
        hud.setBenchmarkStatus(
          `[${dId}] Building procedural Gaussians & SAH-BVH...`,
          true
        );
        await sleep(30);

        const built = buildProceduralScene(benchSceneId, dId);
        const bvh = buildGaussianSAHBVH(built.gaussians);
        currentBvh = bvh;
        currentSceneBuildMs = built.buildTimeMs;
        currentDensity = dId;
        const vramMb =
          (bvh.reorderedGaussians.count * 64 + bvh.nodesBuffer.byteLength) /
          (1024 * 1024);

        await renderer.waitForGpuIdle();
        renderer.uploadScene(bvh.reorderedGaussians, bvh, built.buildTimeMs);

        if (currentBackend === 'modal') {
          hud.setBenchmarkStatus(
            `[${dId}] Uploading ${bvh.reorderedGaussians.count.toLocaleString()} prims to Modal L40S...`,
            true
          );
          await modalClient.uploadScene(bvh);
          modalSceneKeyUploaded = `${benchSceneId}:${dId}::${bvh.reorderedGaussians.count}:${bvh.nodeCount}`;
          if (!modalClient.connected) {
            await modalClient.connectWebSocket();
          }
          modalFrameIndex = 0;
          await sendAndAwaitModalFrame(basis, 960, 600, 0, freezeTime);
          const st = await sendAndAwaitModalFrame(basis, 960, 600, 1, freezeTime);
          const totalRays = st.primaryRays + st.shadowRays;
          const mrps = totalRays / (Math.max(0.1, st.gpuPassMs) * 1000);
          rows.push({
            densityId: dId,
            primCount: bvh.reorderedGaussians.count,
            nodeCount: bvh.nodeCount,
            maxDepth: bvh.maxDepth,
            sceneBuildMs: built.buildTimeMs,
            bvhBuildMs: bvh.buildTimeMs,
            vramMb,
            gpuPassMs: st.gpuPassMs,
            raysPerSecM: mrps,
            eqFps: 1000 / Math.max(0.05, st.gpuPassMs),
            backend: 'NVIDIA L40S (Modal)',
          });
        } else {
          hud.setBenchmarkStatus(
            `[${dId}] Measuring WebGPU compute pass (${bvh.reorderedGaussians.count.toLocaleString()} prims)...`,
            true
          );
          for (let f = 0; f < 3; f++) {
            await nextAnimationFrame();
            renderer.renderFrame(basis, params, 16.6, freezeTime, false);
          }
          await renderer.waitForGpuIdle();
          await sleep(40);
          let st = renderer.getLatestStats();
          if (st.gpuPassMs <= 0) {
            await nextAnimationFrame();
            renderer.renderFrame(basis, params, 16.6, freezeTime, false);
            await renderer.waitForGpuIdle();
            await sleep(40);
            st = renderer.getLatestStats();
          }
          const passMs = st.gpuPassMs > 0 ? st.gpuPassMs : st.frameTimeMs;
          const mrps = st.totalRaysPerSec / 1e6;
          rows.push({
            densityId: dId,
            primCount: bvh.reorderedGaussians.count,
            nodeCount: bvh.nodeCount,
            maxDepth: bvh.maxDepth,
            sceneBuildMs: built.buildTimeMs,
            bvhBuildMs: bvh.buildTimeMs,
            vramMb,
            gpuPassMs: passMs,
            raysPerSecM: mrps,
            eqFps: 1000 / Math.max(0.05, passMs),
            backend: st.gpuInfo || 'WebGPU',
          });
        }

        hud.setBenchmarkResult([...rows]);
      }

      hud.setBenchmarkStatus(
        `Benchmark complete (${rows.length}/5 scales up to ${rows[rows.length - 1].primCount.toLocaleString()} prims on ${rows[0].backend}).`,
        false
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[Benchmark]', err);
      hud.setBenchmarkStatus(`Benchmark stopped: ${msg}`, false);
    } finally {
      if (savedScene === 'ply' && rawPlyBuffer) {
        applyPlyBuffer(rawPlyBuffer, rawPlyName, true);
      } else if (savedScene === 'sponza') {
        void loadSponzaWorld(true);
      } else {
        loadScene(savedScene, savedDensity, false);
      }
      restoreParams(saved);
      hud.setActiveScene(savedScene);
      hud.setActiveDensity(savedDensity);
      lightOrbitEnabled = savedOrbit;
      isBusyTask = false;
    }
  };

  loadScene('alley', '60k', true);
  hud.updateModalStatus(modalClient.getStatusSnapshot());

  // Main render loop
  let lastNow = performance.now();
  let lastHudSync = 0;
  let lastModalStatusTick = 0;

  const tick = (now: number) => {
    const dtMs = Math.min(100, Math.max(0.5, now - lastNow));
    const dt = dtMs * 0.001;
    lastNow = now;
    const rawTimeSec = now * 0.001;
    const timeSec = params.animateOnTwos ? Math.floor(rawTimeSec * 12) / 12 : rawTimeSec;

    if (isBusyTask) {
      requestAnimationFrame(tick);
      return;
    }

    const camChanged = camera.update(dt);
    if (currentScene === 'sponza') {
      if (camChanged) {
        void triggerSponzaChunkStream(false).catch((err) => console.error('[Sponza]', err));
      }
      if (now - lastMinimapDrawMs > 85) {
        hud.updateChunkMinimap(true, chunkManager.getStatus(), camera.getPosition(), camera.getYaw());
        lastMinimapDrawMs = now;
      }
    }
    if (lightOrbitEnabled) {
      lightOrbitAngle += dt * 0.65;
      const r = currentScene === 'alley' ? 1.85 : 2.95;
      params.lightPos[0] = Math.cos(lightOrbitAngle) * r;
      params.lightPos[2] =
        (currentScene === 'alley' ? -0.9 : 0.6) + Math.sin(lightOrbitAngle) * r * 0.9;
      if (!params.animateOnTwos) {
        renderer.resetAccumulation();
        resetModalAccum();
      } else {
        camDirtyDuringTwos = true;
      }
      if (now - lastHudSync > 120) {
        hud.syncSlidersFromParams();
      }
    }

    if (camChanged) {
      if (!params.animateOnTwos) {
        renderer.resetAccumulation();
        resetModalAccum();
      } else {
        camDirtyDuringTwos = true;
      }
    }

    // "Animating on Twos" (12 FPS) cadence gate when moving/animating
    const twosReady = !params.animateOnTwos || now - lastTwosDispatchMs >= 83.33;

    if (currentBackend === 'local') {
      if (twosReady) {
        const dispatchDtMs = params.animateOnTwos
          ? lastTwosDispatchMs > 0
            ? Math.min(250, now - lastTwosDispatchMs)
            : 83.33
          : dtMs;
        if (params.animateOnTwos) {
          lastTwosDispatchMs = now;
          if (camDirtyDuringTwos) {
            renderer.resetAccumulation();
            camDirtyDuringTwos = false;
          }
        }
        const stats = renderer.renderFrame(
          camera.computeBasis(),
          params,
          dispatchDtMs,
          timeSec,
          camera.isInteracting
        );
        if (now - lastHudSync > 95) {
          hud.updateTelemetry(stats);
          lastHudSync = now;
        }
      }
    } else {
      const maxStaticFrames = params.enableAccumulate ? 32 : 1;
      if (
        twosReady &&
        modalClient.connected &&
        modalClient.sceneUploaded &&
        modalClient.canSend(camera.isInteracting) &&
        (camChanged ||
          camDirtyDuringTwos ||
          lightOrbitEnabled ||
          modalFrameIndex < maxStaticFrames)
      ) {
        if (params.animateOnTwos) {
          lastTwosDispatchMs = now;
          if (camDirtyDuringTwos) {
            resetModalAccum();
            camDirtyDuringTwos = false;
          }
        }
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const effScale =
          camera.isInteracting && params.fastDrag
            ? Math.min(params.renderScale, 0.55)
            : params.renderScale;
        const rawW = Math.round(window.innerWidth * dpr * effScale);
        const rawH = Math.round(window.innerHeight * dpr * effScale);
        const cap = Math.min(1, 1280 / Math.max(1, rawW), 800 / Math.max(1, rawH));
        const w = Math.max(320, Math.round(rawW * cap)) & ~1;
        const h = Math.max(200, Math.round(rawH * cap)) & ~1;

        if (w !== lastModalW || h !== lastModalH) {
          modalFrameIndex = 0;
          lastModalW = w;
          lastModalH = h;
        }

        params.isInteracting = camera.isInteracting;
        const frameToSend = modalFrameIndex;
        packUniforms(
          modalUniformF32,
          modalUniformU32,
          camera.computeBasis(),
          params,
          w,
          h,
          frameToSend,
          timeSec,
          currentBvh.reorderedGaussians.count,
          currentBvh.nodeCount,
          currentBvh.surfaceRootIdx,
          currentBvh.volumetricRootIdx
        );

        if (modalClient.sendFrame(modalUniformF32, camera.isInteracting)) {
          modalFrameIndex = frameToSend + 1;
        }
      }
    }

    if (now - lastModalStatusTick > 1000 && modalClient.getEstimatedSessionUsd() > 0) {
      hud.updateModalStatus(modalClient.getStatusSnapshot());
      lastModalStatusTick = now;
    }

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

bootstrap().catch((err) => {
  console.error(err);
  showFatalError(err instanceof Error ? err.message : String(err));
});
