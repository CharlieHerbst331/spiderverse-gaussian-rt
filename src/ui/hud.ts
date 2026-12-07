import type { CameraControlMode, CameraPreset, SceneId } from '../core/camera.ts';
import type { ModalStatusSnapshot } from '../core/modalClient.ts';
import type {
  DebugViewMode,
  PortalLightFilterId,
  RenderParamsState,
  StyleMode,
  TelemetryStats,
  VibePresetId,
} from '../core/renderer.ts';
import { DENSITY_PRESETS, type DensityPresetId } from '../scenes/gate1ValidationScene.ts';
import type { ChunkStreamStatus } from '../scenes/worldChunkManager.ts';
import { benchmarkRowsToCsv, renderBenchmarkSvgChart, type BenchmarkRow } from './exporter.ts';

export type ComputeBackend = 'local' | 'modal';

export interface HudCallbacks {
  onSelectBackend: (backend: ComputeBackend) => void;
  onSelectScene: (sceneId: SceneId) => void;
  onSelectCameraMode: (mode: CameraControlMode) => void;
  onSelectCameraPreset: (idx: number) => void;
  onSelectDensity: (id: DensityPresetId) => void;
  onParamsChanged: (resetAccum: boolean) => void;
  onToggleLightOrbit: (enabled: boolean) => void;
  onLoadPlyFile: (file: File) => void;
  onToggleDeLightPly: (enabled: boolean) => void;
  onToggleAnimateOnTwos: (enabled: boolean) => void;
  onRunAblation: () => void;
  onRunBenchmark: () => void;
}

const VIBE_PRESETS: Array<{ id: VibePresetId; label: string }> = [
  { id: 'spiderverse', label: 'Spider-Verse' },
  { id: 'arcane', label: 'Arcane Oil' },
  { id: 'noir', label: 'Noir Ink' },
  { id: 'watercolor', label: 'Watercolor' },
];

const PORTAL_FILTERS: Array<{ id: PortalLightFilterId; label: string }> = [
  { id: 0, label: 'Full Spill' },
  { id: 1, label: 'Chroma Gate' },
  { id: 2, label: 'Ink/Halftone' },
  { id: 3, label: 'God-Rays' },
  { id: 4, label: 'Isolated' },
];

const STYLE_MODES: Array<{ id: StyleMode; label: string }> = [
  { id: 0, label: '3D Comic' },
  { id: 1, label: '3-Way Wipe' },
  { id: 2, label: 'Photo 3DGS' },
  { id: 3, label: 'Naive 2D' },
];

const DEBUG_MODES: Array<{ id: DebugViewMode; label: string }> = [
  { id: 0, label: 'Lit' },
  { id: 1, label: 'Normals' },
  { id: 2, label: 'Tangents' },
  { id: 3, label: 'Shadows' },
  { id: 4, label: 'BVH Cost' },
  { id: 5, label: 'Alpha/Cost' },
];

interface SliderBinding {
  input: HTMLInputElement;
  valEl: HTMLSpanElement;
  read: () => number;
  format: (v: number) => string;
}

export class SpiderVerseHud {
  private root: HTMLElement;
  private params: RenderParamsState;
  private callbacks: HudCallbacks;

  private backendButtons = new Map<ComputeBackend, HTMLButtonElement>();
  private sceneButtons = new Map<SceneId, HTMLButtonElement>();
  private styleButtons = new Map<StyleMode, HTMLButtonElement>();
  private vibeButtons = new Map<VibePresetId, HTMLButtonElement>();
  private portalSec?: HTMLDivElement;
  private portalFilterButtons = new Map<PortalLightFilterId, HTMLButtonElement>();
  private portalWorldBButtons = new Map<VibePresetId, HTMLButtonElement>();
  private dockVibeButtons = new Map<VibePresetId, HTMLButtonElement>();
  private camModeButtons = new Map<CameraControlMode, HTMLButtonElement>();
  private activeCamMode: CameraControlMode = 'orbit';
  private presetButtons: HTMLButtonElement[] = [];

  private minimapEl: HTMLElement | null;
  private minimapCanvas: HTMLCanvasElement | null;
  private minimapMetaEl: HTMLElement | null;
  private minimapSubEl: HTMLElement | null;
  private densityButtons = new Map<DensityPresetId, HTMLButtonElement>();
  private debugButtons = new Map<DebugViewMode, HTMLButtonElement>();
  private presetRow!: HTMLDivElement;

  private badgeEl!: HTMLDivElement;
  private controlsPanel!: HTMLDivElement;
  private collapseBtn!: HTMLButtonElement;
  private collapsed = false;
  private presentationMode = false;
  private reportOpen = false;

  // Sliders & checkboxes tracked for external sync (e.g., scene switch / light orbit / restore)
  private sliderBindings: SliderBinding[] = [];
  private lightOrbCheck?: HTMLInputElement;
  private lightOrbitCheck?: HTMLInputElement;
  private giCheck?: HTMLInputElement;
  private twosCheck?: HTMLInputElement;

  // Gate 4: Presentation dock & CS 184 report overlay nodes
  private dockEl: HTMLElement | null;
  private dockWipeBtn: HTMLButtonElement | null;
  private dockTwosBtn: HTMLButtonElement | null;
  private dockBackendBtn: HTMLButtonElement | null;
  private reportOverlay: HTMLElement | null;
  private ablationStatusEl: HTMLElement | null;
  private ablationPreviewWrap: HTMLElement | null;
  private ablationDlLink: HTMLAnchorElement | null;
  private benchmarkStatusEl: HTMLElement | null;
  private benchmarkChartWrap: HTMLElement | null;
  private benchmarkTableWrap: HTMLElement | null;
  private benchmarkCsvBtn: HTMLButtonElement | null;
  private lastBenchmarkRows: BenchmarkRow[] = [];

  // Backend status & USD readout
  private statusTextEl!: HTMLSpanElement;
  private spendTextEl!: HTMLSpanElement;
  private plyStatusEl?: HTMLDivElement;
  private deLightPly = true;

  // Telemetry value nodes
  private valFps!: HTMLSpanElement;
  private valGpuPass!: HTMLSpanElement;
  private valRes!: HTMLSpanElement;
  private valPrims!: HTMLSpanElement;
  private valBvh!: HTMLSpanElement;
  private valRays!: HTMLSpanElement;
  private valTrav!: HTMLSpanElement;
  private valGpu!: HTMLSpanElement;
  private valModal!: HTMLSpanElement;

  // 3-Way split wipe DOM nodes
  private wipeOverlay: HTMLElement | null;
  private wipeLine1: HTMLElement | null;
  private wipeLine2: HTMLElement | null;
  private wipeLabelLeft: HTMLElement | null;
  private wipeLabelMid: HTMLElement | null;
  private wipeLabelRight: HTMLElement | null;

  private activeBackend: ComputeBackend = 'local';
  private activeScene: SceneId;

  constructor(
    root: HTMLElement,
    params: RenderParamsState,
    callbacks: HudCallbacks,
    initialPresets: CameraPreset[]
  ) {
    this.root = root;
    this.params = params;
    this.callbacks = callbacks;
    this.activeScene = params.sceneId;

    this.wipeOverlay = document.getElementById('wipe-overlay');
    this.wipeLine1 = document.getElementById('wipe-line-1');
    this.wipeLine2 = document.getElementById('wipe-line-2');
    this.wipeLabelLeft = document.getElementById('wipe-label-left');
    this.wipeLabelMid = document.getElementById('wipe-label-mid');
    this.wipeLabelRight = document.getElementById('wipe-label-right');

    this.dockEl = document.getElementById('presentation-dock');
    this.dockWipeBtn = document.getElementById('dock-wipe-btn') as HTMLButtonElement | null;
    this.dockTwosBtn = document.getElementById('dock-twos-btn') as HTMLButtonElement | null;
    this.dockBackendBtn = document.getElementById('dock-backend-btn') as HTMLButtonElement | null;
    this.reportOverlay = document.getElementById('report-overlay');
    this.ablationStatusEl = document.getElementById('ablation-status');
    this.ablationPreviewWrap = document.getElementById('ablation-preview-wrap');
    this.ablationDlLink = document.getElementById('btn-dl-ablation') as HTMLAnchorElement | null;
    this.benchmarkStatusEl = document.getElementById('benchmark-status');
    this.benchmarkChartWrap = document.getElementById('benchmark-chart-wrap');
    this.benchmarkTableWrap = document.getElementById('benchmark-table-wrap');
    this.benchmarkCsvBtn = document.getElementById('btn-dl-csv') as HTMLButtonElement | null;
    this.minimapEl = document.getElementById('chunk-minimap');
    this.minimapCanvas = document.getElementById('minimap-canvas') as HTMLCanvasElement | null;
    this.minimapMetaEl = document.getElementById('minimap-meta');
    this.minimapSubEl = document.getElementById('minimap-sub');

    this.buildTelemetryPanel();
    this.buildControlsPanel(initialPresets);
    this.initPresentationAndReport();
    this.bindHotkeys();
    this.bindWipeDrags();
    this.syncWipeOverlay();
    this.syncPresentationDock();
  }

  private buildTelemetryPanel(): void {
    const panel = document.createElement('div');
    panel.className = 'hud-panel telemetry-panel';

    const header = document.createElement('div');
    header.className = 'telemetry-header';

    const title = document.createElement('div');
    title.className = 'brand-title';
    title.textContent = 'SPIDER-VERSE GAUSSIAN RT';

    const badge = document.createElement('div');
    badge.className = 'gate-badge';
    badge.textContent = this.params.animateOnTwos
      ? 'GATE 4 · ON TWOS 12FPS'
      : 'GATE 4 · CS 184 SHOWCASE';
    this.badgeEl = badge;

    header.append(title, badge);
    panel.appendChild(header);

    const grid = document.createElement('div');
    grid.className = 'telemetry-grid';

    const addMetric = (labelText: string): HTMLSpanElement => {
      const label = document.createElement('span');
      label.className = 'metric-label';
      label.textContent = labelText;
      const val = document.createElement('span');
      val.className = 'metric-value';
      val.textContent = '--';
      grid.append(label, val);
      return val;
    };

    this.valFps = addMetric('FPS / FRAME');
    this.valGpuPass = addMetric('GPU KERNELS');
    this.valRes = addMetric('RESOLUTION');
    this.valPrims = addMetric('PRIMITIVES');
    this.valBvh = addMetric('BVH NODES');
    this.valRays = addMetric('RAYS / SEC');
    this.valTrav = addMetric('AVG TRAV');
    this.valGpu = addMetric('BACKEND');
    this.valModal = addMetric('MODAL CLOUD');
    this.valModal.textContent = 'Idle ($0.000)';

    panel.appendChild(grid);
    this.root.appendChild(panel);
  }

  updateTelemetry(stats: TelemetryStats): void {
    const fpsStr = stats.fps > 0 ? stats.fps.toFixed(1) : '--';
    const msStr = stats.frameTimeMs > 0 ? `${stats.frameTimeMs.toFixed(1)} ms` : '--';
    this.valFps.textContent = `${fpsStr} (${msStr})`;
    this.valFps.className =
      'metric-value ' + (stats.fps >= 45 ? 'fps-good' : stats.fps >= 20 ? 'fps-mid' : '');

    if (stats.gpuPassMs > 0) {
      const eqFps = 1000 / Math.max(0.05, stats.gpuPassMs);
      if (stats.gpuTimerMode === 'TS') {
        const breakdown = `${stats.primaryMs.toFixed(1)}+${stats.shadeMs.toFixed(1)}+${stats.volMs.toFixed(1)}`;
        this.valGpuPass.textContent = `${stats.gpuPassMs.toFixed(1)} ms TS (${breakdown})`;
      } else {
        this.valGpuPass.textContent = `${stats.gpuPassMs.toFixed(1)} ms Q (${eqFps.toFixed(0)} eq)`;
      }
      this.valGpuPass.className =
        'metric-value ' + (eqFps >= 45 ? 'fps-good' : eqFps >= 20 ? 'fps-mid' : '');
    } else {
      this.valGpuPass.textContent = '--';
      this.valGpuPass.className = 'metric-value';
    }

    this.valRes.textContent = `${stats.renderWidth} × ${stats.renderHeight}`;
    this.valPrims.textContent = stats.primCount.toLocaleString();
    this.valBvh.textContent = `${stats.nodeCount.toLocaleString()} (${stats.bvhBuildTimeMs.toFixed(1)} ms)`;
    const mrps = stats.totalRaysPerSec / 1e6;
    this.valRays.textContent = stats.totalRaysPerSec > 0 ? `${mrps.toFixed(1)} M/s` : '--';
    this.valTrav.textContent =
      stats.avgBvhNodesPerRay > 0
        ? `${stats.avgBvhNodesPerRay.toFixed(1)} BVH / ${stats.avgGaussTestsPerRay.toFixed(1)} G`
        : '--';
    this.valGpu.textContent = stats.gpuInfo;
  }

  updateModalStatus(status: ModalStatusSnapshot): void {
    const usdStr = `$${status.estimatedUsd.toFixed(3)}`;
    this.statusTextEl.textContent = status.text;
    this.statusTextEl.className =
      status.tone === 'ok'
        ? 'backend-pill-ok'
        : status.tone === 'busy'
          ? 'backend-pill-busy'
          : status.tone === 'err'
            ? 'backend-pill-err'
            : '';
    this.spendTextEl.textContent = `${usdStr} / $200`;
    this.valModal.textContent =
      this.activeBackend === 'modal'
        ? `${status.text.replace(/\s*\(.+\)/, '')} (${usdStr})`
        : `Idle (${usdStr})`;
    this.valModal.className =
      'metric-value ' +
      (status.tone === 'ok'
        ? 'fps-good'
        : status.tone === 'busy'
          ? 'fps-mid'
          : '');
  }

  private buildControlsPanel(initialPresets: CameraPreset[]): void {
    const wrapper = document.createElement('div');
    wrapper.className = 'controls-wrapper';

    const panel = document.createElement('div');
    panel.className = 'hud-panel controls-panel';
    this.controlsPanel = panel;

    const header = document.createElement('div');
    header.className = 'controls-header';

    const title = document.createElement('div');
    title.className = 'controls-title';
    title.textContent = 'Ray Tracer & Spider-Verse Controls';

    const btn = document.createElement('button');
    btn.className = 'collapse-btn';
    btn.textContent = 'Hide (H)';
    btn.onclick = () => this.toggleCollapse();
    this.collapseBtn = btn;

    header.append(title, btn);
    panel.appendChild(header);

    const body = document.createElement('div');
    body.className = 'controls-body';

    // 1. Compute Backend
    const backendSec = this.makeSection('Compute Backend');
    const backendRow = document.createElement('div');
    backendRow.className = 'pill-row two-col';
    (
      [
        { id: 'local', label: 'Local WebGPU' },
        { id: 'modal', label: 'Modal L40S (Cloud)' },
      ] as const
    ).forEach((item) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (item.id === this.activeBackend ? ' active' : '');
      b.textContent = item.label;
      b.onclick = () => {
        this.setActiveBackend(item.id);
        this.callbacks.onSelectBackend(item.id);
      };
      this.backendButtons.set(item.id, b);
      backendRow.appendChild(b);
    });
    backendSec.appendChild(backendRow);

    const statusRow = document.createElement('div');
    statusRow.className = 'backend-status-row';
    this.statusTextEl = document.createElement('span');
    this.statusTextEl.textContent = 'Local Apple M2 Active ($0/hr)';
    this.spendTextEl = document.createElement('span');
    this.spendTextEl.textContent = '$0.000 / $200';
    statusRow.append(this.statusTextEl, this.spendTextEl);
    backendSec.appendChild(statusRow);
    body.appendChild(backendSec);

    // 2. Scene & View Style
    const styleSec = this.makeSection('Scene & Style Mode');
    const sceneRow1 = document.createElement('div');
    sceneRow1.className = 'pill-row';
    (
      [
        { id: 'alley', label: 'Neon Alley' },
        { id: 'midnight', label: 'Midnight' },
        { id: 'portal', label: 'Portal' },
        { id: 'noirportal', label: 'Noir Rift' },
      ] as const
    ).forEach((s) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (s.id === this.activeScene ? ' active' : '');
      b.textContent = s.label;
      b.onclick = () => {
        if (this.activeScene === s.id) return;
        this.setActiveScene(s.id);
        this.callbacks.onSelectScene(s.id);
      };
      this.sceneButtons.set(s.id, b);
      sceneRow1.appendChild(b);
    });
    styleSec.appendChild(sceneRow1);

    const sceneRow2 = document.createElement('div');
    sceneRow2.className = 'pill-row three-col';
    (
      [
        { id: 'sponza', label: 'Sponza' },
        { id: 'courtyard', label: 'Courtyard' },
        { id: 'ply', label: '.PLY Scan' },
      ] as const
    ).forEach((s) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (s.id === this.activeScene ? ' active' : '');
      b.textContent = s.label;
      b.onclick = () => {
        if (this.activeScene === s.id) return;
        this.setActiveScene(s.id);
        this.callbacks.onSelectScene(s.id);
      };
      this.sceneButtons.set(s.id, b);
      sceneRow2.appendChild(b);
    });
    styleSec.appendChild(sceneRow2);

    const styleRow = document.createElement('div');
    styleRow.className = 'pill-row two-col';
    STYLE_MODES.forEach((m) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (m.id === this.params.styleMode ? ' active' : '');
      b.textContent = m.label;
      b.onclick = () => {
        this.setActiveStyle(m.id);
        this.callbacks.onParamsChanged(true);
      };
      this.styleButtons.set(m.id, b);
      styleRow.appendChild(b);
    });
    styleSec.appendChild(styleRow);
    body.appendChild(styleSec);

    // 2b. Gate 4: Style Vibe Presets, 1-Bounce GI & Animate on Twos
    const vibeSec = this.makeSection('Style Vibe & Cadence');
    const vibeRow = document.createElement('div');
    vibeRow.className = 'pill-row two-col';
    VIBE_PRESETS.forEach((vp) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (vp.id === this.params.vibePreset ? ' active' : '');
      b.textContent = vp.label;
      b.onclick = () => {
        this.setActiveVibe(vp.id);
        this.callbacks.onParamsChanged(true);
      };
      this.vibeButtons.set(vp.id, b);
      vibeRow.appendChild(b);
    });
    vibeSec.appendChild(vibeRow);

    const vibeToggles = document.createElement('div');
    vibeToggles.className = 'toggle-grid';
    const giLabel = this.makeCheck('1-Bounce GI', this.params.enableNeonGI, (c) => {
      this.params.enableNeonGI = c;
      this.callbacks.onParamsChanged(true);
    });
    this.giCheck = giLabel.querySelector('input') ?? undefined;
    const twosLabel = this.makeCheck('On Twos (12FPS)', this.params.animateOnTwos, (c) => {
      this.params.animateOnTwos = c;
      this.setAnimateOnTwosBadge(c);
      this.syncPresentationDock();
      this.callbacks.onToggleAnimateOnTwos(c);
    });
    this.twosCheck = twosLabel.querySelector('input') ?? undefined;
    vibeToggles.append(giLabel, twosLabel);
    vibeSec.appendChild(vibeToggles);
    body.appendChild(vibeSec);

    // 2c. Cross-Portal Selective Light & World B Style (Portal / Noir Rift)
    const portalSec = this.makeSection('Portal Selective Light (B → A)');
    this.portalSec = portalSec;

    const filterRow1 = document.createElement('div');
    filterRow1.className = 'pill-row three-col';
    PORTAL_FILTERS.slice(0, 3).forEach((pf) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (pf.id === this.params.portalLightFilter ? ' active' : '');
      b.textContent = pf.label;
      b.onclick = () => {
        this.params.portalLightFilter = pf.id;
        this.syncPortalControls();
        this.callbacks.onParamsChanged(true);
      };
      this.portalFilterButtons.set(pf.id, b);
      filterRow1.appendChild(b);
    });

    const filterRow2 = document.createElement('div');
    filterRow2.className = 'pill-row three-col';
    PORTAL_FILTERS.slice(3).forEach((pf) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (pf.id === this.params.portalLightFilter ? ' active' : '');
      b.textContent = pf.label;
      b.onclick = () => {
        this.params.portalLightFilter = pf.id;
        this.syncPortalControls();
        this.callbacks.onParamsChanged(true);
      };
      this.portalFilterButtons.set(pf.id, b);
      filterRow2.appendChild(b);
    });
    const swapBtn = document.createElement('button');
    swapBtn.className = 'pill-btn';
    swapBtn.textContent = 'Swap A↔B';
    swapBtn.title = 'Swap Dimension A & Dimension B Styles';
    swapBtn.onclick = () => {
      const prevA = this.params.vibePreset;
      this.params.vibePreset = this.params.portalWorldBVibe;
      this.params.portalWorldBVibe = prevA;
      this.setActiveVibe(this.params.vibePreset);
      this.syncPortalControls();
      this.callbacks.onParamsChanged(true);
    };
    filterRow2.appendChild(swapBtn);

    const worldBLbl = document.createElement('div');
    worldBLbl.className = 'section-label';
    worldBLbl.style.marginTop = '4px';
    worldBLbl.textContent = 'Dimension B Style (Through Portal)';

    const worldBRow = document.createElement('div');
    worldBRow.className = 'pill-row two-col';
    VIBE_PRESETS.forEach((vp) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (vp.id === this.params.portalWorldBVibe ? ' active' : '');
      b.textContent = vp.label;
      b.onclick = () => {
        this.params.portalWorldBVibe = vp.id;
        this.syncPortalControls();
        this.callbacks.onParamsChanged(true);
      };
      this.portalWorldBButtons.set(vp.id, b);
      worldBRow.appendChild(b);
    });

    portalSec.append(filterRow1, filterRow2, worldBLbl, worldBRow);
    this.syncPortalControls();
    body.appendChild(portalSec);

    // 3. Camera Mode & Presets (dynamic per scene)
    const camSec = this.makeSection('Camera Mode & Presets (1-4)');
    const modeRow = document.createElement('div');
    modeRow.className = 'pill-row two-col';
    (
      [
        { id: 'orbit', label: 'Orbit' },
        { id: 'walk', label: 'FPS Walk (F)' },
      ] as const
    ).forEach((cm) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (cm.id === this.activeCamMode ? ' active' : '');
      b.textContent = cm.label;
      b.onclick = () => {
        this.setActiveCameraMode(cm.id);
        this.callbacks.onSelectCameraMode(cm.id);
      };
      this.camModeButtons.set(cm.id, b);
      modeRow.appendChild(b);
    });
    camSec.appendChild(modeRow);

    this.presetRow = document.createElement('div');
    this.presetRow.className = 'pill-row two-col';
    camSec.appendChild(this.presetRow);
    this.setCameraPresets(initialPresets, 0);
    body.appendChild(camSec);

    // 4. Gaussian Density
    const densSec = this.makeSection('Gaussian Primitives');
    const densRow = document.createElement('div');
    densRow.className = 'pill-row five-col';
    (['25k', '60k', '120k', '250k', '500k'] as DensityPresetId[]).forEach((id) => {
      const info = DENSITY_PRESETS[id];
      const b = document.createElement('button');
      b.className = 'pill-btn' + (id === '60k' ? ' active' : '');
      b.textContent = info.label;
      b.onclick = () => {
        this.setActiveDensity(id);
        this.callbacks.onSelectDensity(id);
      };
      this.densityButtons.set(id, b);
      densRow.appendChild(b);
    });
    densSec.appendChild(densRow);
    body.appendChild(densSec);

    // 5. Spider-Verse Art Direction
    const svSec = this.makeSection('Spider-Verse Stylization');
    svSec.append(
      this.makeSlider(
        'Edge Crisp',
        0.8,
        4.0,
        0.1,
        () => this.params.strokeSharpness,
        (v) => {
          this.params.strokeSharpness = v;
        },
        (v) => `${v.toFixed(1)}x`,
        true
      ),
      this.makeSlider(
        'Hatch Freq',
        12,
        60,
        1,
        () => this.params.hatchFreq,
        (v) => {
          this.params.hatchFreq = v;
        },
        (v) => `${Math.round(v)}`,
        true
      ),
      this.makeSlider(
        'Ben-Day Freq',
        14,
        64,
        1,
        () => this.params.halftoneFreq,
        (v) => {
          this.params.halftoneFreq = v;
        },
        (v) => `${Math.round(v)}`,
        true
      ),
      this.makeSlider(
        'Ink Edge',
        0.05,
        0.75,
        0.02,
        () => this.params.inkThreshold,
        (v) => {
          this.params.inkThreshold = v;
        },
        (v) => v.toFixed(2),
        true
      ),
      this.makeSlider(
        'CMYK DoF',
        0.0,
        3.0,
        0.05,
        () => this.params.cmykStrength,
        (v) => {
          this.params.cmykStrength = v;
        },
        (v) => `${v.toFixed(2)}x`,
        true
      ),
      this.makeSlider(
        'Focus Dist',
        1.5,
        12.0,
        0.1,
        () => this.params.focusDist,
        (v) => {
          this.params.focusDist = v;
        },
        (v) => `${v.toFixed(1)}m`,
        true
      ),
      this.makeSlider(
        'Neon Glow',
        0.0,
        2.2,
        0.05,
        () => this.params.neonIntensity,
        (v) => {
          this.params.neonIntensity = v;
        },
        (v) => `${v.toFixed(2)}x`,
        true
      )
    );

    const svToggleGrid = document.createElement('div');
    svToggleGrid.className = 'toggle-grid';
    svToggleGrid.append(
      this.makeCheck('Gouache', this.params.enableGouache, (c) => {
        this.params.enableGouache = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('3D Hatch', this.params.enableHatching, (c) => {
        this.params.enableHatching = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Ben-Day', this.params.enableBenDay, (c) => {
        this.params.enableBenDay = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Ink Rim', this.params.enableInkOutlines, (c) => {
        this.params.enableInkOutlines = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Neon Rim', this.params.enableNeonRims, (c) => {
        this.params.enableNeonRims = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('CMYK DoF', this.params.enableCmykDof, (c) => {
        this.params.enableCmykDof = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Fast Drag', this.params.fastDrag, (c) => {
        this.params.fastDrag = c;
        this.callbacks.onParamsChanged(false);
      })
    );
    svSec.appendChild(svToggleGrid);
    body.appendChild(svSec);

    // 5b. Gate 3: Puddle Reflections, Volumetric God-Rays & Real .PLY Scan Importer
    const g3Sec = this.makeSection('Gate 3: Reflections, God-Rays & .PLY');
    g3Sec.append(
      this.makeSlider(
        'Refl Gloss',
        0.0,
        1.0,
        0.02,
        () => this.params.reflectionStrength,
        (v) => {
          this.params.reflectionStrength = v;
        },
        (v) => `${Math.round(v * 100)}%`,
        true
      ),
      this.makeSlider(
        'Rain Ripple',
        0.0,
        1.0,
        0.02,
        () => this.params.puddleRipple,
        (v) => {
          this.params.puddleRipple = v;
        },
        (v) => `${v.toFixed(2)}`,
        true
      ),
      this.makeSlider(
        'God-Rays',
        0.0,
        2.0,
        0.05,
        () => this.params.godRayStrength,
        (v) => {
          this.params.godRayStrength = v;
        },
        (v) => `${v.toFixed(2)}x`,
        true
      )
    );

    const g3ToggleGrid = document.createElement('div');
    g3ToggleGrid.className = 'toggle-grid';
    g3ToggleGrid.append(
      this.makeCheck('Puddle Refl', this.params.enableReflections, (c) => {
        this.params.enableReflections = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('God-Rays', this.params.enableGodRays, (c) => {
        this.params.enableGodRays = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('De-Light PLY', this.deLightPly, (c) => {
        this.deLightPly = c;
        this.callbacks.onToggleDeLightPly(c);
      })
    );
    g3Sec.appendChild(g3ToggleGrid);

    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.ply';
    fileInput.style.display = 'none';
    fileInput.onchange = () => {
      const f = fileInput.files?.[0];
      if (f) {
        this.callbacks.onLoadPlyFile(f);
        fileInput.value = '';
      }
    };
    const loadPlyBtn = document.createElement('button');
    loadPlyBtn.className = 'action-btn';
    loadPlyBtn.textContent = 'Load Custom .ply (or Drag & Drop)';
    loadPlyBtn.onclick = () => fileInput.click();

    const plyStatus = document.createElement('div');
    plyStatus.className = 'ply-status-line';
    plyStatus.textContent = 'Sample ready: Berkeley Campanile .ply';
    this.plyStatusEl = plyStatus;

    g3Sec.append(fileInput, loadPlyBtn, plyStatus);
    body.appendChild(g3Sec);

    // 6. Area Light & Ray Tracing Quality
    const lightSec = this.makeSection('Area Light & Quality');
    lightSec.append(
      this.makeSlider(
        'Render Scale',
        0.4,
        1.0,
        0.05,
        () => this.params.renderScale,
        (v) => {
          this.params.renderScale = v;
        },
        (v) => `${Math.round(v * 100)}%`,
        true
      ),
      this.makeSlider(
        'Shadow Rays',
        1,
        4,
        1,
        () => this.params.shadowSamples,
        (v) => {
          this.params.shadowSamples = Math.round(v);
        },
        (v) => `${Math.round(v)} spp`,
        true
      ),
      this.makeSlider(
        'Light X',
        -4.0,
        4.0,
        0.05,
        () => this.params.lightPos[0],
        (v) => {
          this.params.lightPos[0] = v;
        },
        (v) => v.toFixed(2),
        true
      ),
      this.makeSlider(
        'Light Y',
        1.5,
        7.0,
        0.05,
        () => this.params.lightPos[1],
        (v) => {
          this.params.lightPos[1] = v;
        },
        (v) => v.toFixed(2),
        true
      ),
      this.makeSlider(
        'Light Z',
        -6.0,
        4.0,
        0.05,
        () => this.params.lightPos[2],
        (v) => {
          this.params.lightPos[2] = v;
        },
        (v) => v.toFixed(2),
        true
      ),
      this.makeSlider(
        'Light Radius',
        0.05,
        1.2,
        0.02,
        () => this.params.lightRadius,
        (v) => {
          this.params.lightRadius = v;
        },
        (v) => v.toFixed(2),
        true
      ),
      this.makeSlider(
        'Light Power',
        0.5,
        8.0,
        0.1,
        () => this.params.lightIntensity,
        (v) => {
          this.params.lightIntensity = v;
        },
        (v) => v.toFixed(1),
        true
      ),
      this.makeSlider(
        'Steam Mist',
        0.0,
        2.5,
        0.05,
        () => this.params.volDensityScale,
        (v) => {
          this.params.volDensityScale = v;
        },
        (v) => `${v.toFixed(2)}x`,
        true
      )
    );

    const rtToggleGrid = document.createElement('div');
    rtToggleGrid.className = 'toggle-grid';
    const orbCheck = this.makeCheck('Show Orb', this.params.showLightOrb, (c) => {
      this.params.showLightOrb = c;
      this.callbacks.onParamsChanged(true);
    });
    this.lightOrbCheck = orbCheck.querySelector('input') ?? undefined;

    const orbitCheck = this.makeCheck('Orbit Light', false, (c) => {
      this.callbacks.onToggleLightOrbit(c);
    });
    this.lightOrbitCheck = orbitCheck.querySelector('input') ?? undefined;

    rtToggleGrid.append(
      this.makeCheck('Area Shadows', this.params.enableAreaShadows, (c) => {
        this.params.enableAreaShadows = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Steam Mist', this.params.enableVolumetric, (c) => {
        this.params.enableVolumetric = c;
        this.callbacks.onParamsChanged(true);
      }),
      this.makeCheck('Accumulate', this.params.enableAccumulate, (c) => {
        this.params.enableAccumulate = c;
        this.callbacks.onParamsChanged(true);
      }),
      orbitCheck,
      orbCheck
    );
    lightSec.appendChild(rtToggleGrid);
    body.appendChild(lightSec);

    // 7. Diagnostic Pass
    const dbgSec = this.makeSection('Diagnostic View');
    const dbgRow = document.createElement('div');
    dbgRow.className = 'pill-row three-col';
    DEBUG_MODES.forEach((m) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (m.id === this.params.debugMode ? ' active' : '');
      b.textContent = m.label;
      b.onclick = () => {
        this.setActiveDebug(m.id);
        this.callbacks.onParamsChanged(true);
      };
      this.debugButtons.set(m.id, b);
      dbgRow.appendChild(b);
    });
    dbgSec.appendChild(dbgRow);
    body.appendChild(dbgSec);

    // 8. Gate 4: CS 184 Showcase, Ablation Collage & Scaling Benchmark
    const showSec = this.makeSection('CS 184 Showcase & Export');
    const showRow = document.createElement('div');
    showRow.className = 'pill-row two-col';

    const ablationBtn = document.createElement('button');
    ablationBtn.className = 'action-btn';
    ablationBtn.textContent = '6-Panel Ablation';
    ablationBtn.onclick = () => {
      this.setReportOpen(true);
      this.callbacks.onRunAblation();
    };

    const benchBtn = document.createElement('button');
    benchBtn.className = 'action-btn';
    benchBtn.textContent = 'Benchmark 25k-500k';
    benchBtn.onclick = () => {
      this.setReportOpen(true);
      this.callbacks.onRunBenchmark();
    };

    const presentBtn = document.createElement('button');
    presentBtn.className = 'pill-btn';
    presentBtn.textContent = 'Present Mode (P)';
    presentBtn.onclick = () => this.setPresentationMode(!this.presentationMode);

    const reportBtn = document.createElement('button');
    reportBtn.className = 'pill-btn';
    reportBtn.textContent = 'CS 184 Report (R)';
    reportBtn.onclick = () => this.setReportOpen(!this.reportOpen);

    showRow.append(ablationBtn, benchBtn, presentBtn, reportBtn);
    showSec.appendChild(showRow);
    body.appendChild(showSec);

    const hints = document.createElement('div');
    hints.className = 'hint-bar';
    hints.innerHTML =
      '<span class="hint-key">Drag</span> Look/Orbit &nbsp;·&nbsp; ' +
      '<span class="hint-key">WASD</span> Walk &nbsp;·&nbsp; ' +
      '<span class="hint-key">F</span> Walk/Orbit &nbsp;·&nbsp; ' +
      '<span class="hint-key">1-4</span> Views &nbsp;·&nbsp; ' +
      '<span class="hint-key">H</span> HUD &nbsp;·&nbsp; ' +
      '<span class="hint-key">P</span> Present &nbsp;·&nbsp; ' +
      '<span class="hint-key">R</span> Report';
    body.appendChild(hints);

    panel.appendChild(body);
    wrapper.appendChild(panel);
    this.root.appendChild(wrapper);
  }

  setCameraPresets(presets: CameraPreset[], activeIndex = 0): void {
    this.presetRow.innerHTML = '';
    this.presetButtons = [];
    presets.forEach((p, idx) => {
      const b = document.createElement('button');
      b.className = 'pill-btn' + (idx === activeIndex ? ' active' : '');
      b.textContent = `${idx + 1} ${p.name}`;
      b.onclick = () => {
        this.setActivePreset(idx);
        this.callbacks.onSelectCameraPreset(idx);
      };
      this.presetButtons.push(b);
      this.presetRow.appendChild(b);
    });
  }

  setActiveBackend(backend: ComputeBackend): void {
    this.activeBackend = backend;
    this.backendButtons.forEach((b, k) => b.classList.toggle('active', k === backend));
    this.syncPresentationDock();
  }

  setActiveScene(sceneId: SceneId): void {
    this.activeScene = sceneId;
    this.params.sceneId = sceneId;
    this.sceneButtons.forEach((b, k) => b.classList.toggle('active', k === sceneId));
    this.syncPortalControls();
  }

  syncPortalControls(): void {
    if (this.portalSec) {
      const show = this.activeScene === 'portal' || this.activeScene === 'noirportal';
      this.portalSec.style.display = show ? 'flex' : 'none';
    }
    this.portalFilterButtons.forEach((b, k) =>
      b.classList.toggle('active', k === this.params.portalLightFilter)
    );
    this.portalWorldBButtons.forEach((b, k) =>
      b.classList.toggle('active', k === this.params.portalWorldBVibe)
    );
  }

  setActiveCameraMode(mode: CameraControlMode): void {
    this.activeCamMode = mode;
    this.camModeButtons.forEach((b, k) => b.classList.toggle('active', k === mode));
  }

  updateChunkMinimap(
    visible: boolean,
    status: ChunkStreamStatus | null,
    playerPos?: [number, number, number],
    playerYaw = 0
  ): void {
    if (!this.minimapEl) return;
    this.minimapEl.classList.toggle('hidden', !visible);
    if (!visible || !status || !status.manifest || !this.minimapCanvas) return;

    const m = status.manifest;
    const loadedSet = new Set(status.loadedKeys);
    const loadingSet = new Set(status.loadingKeys);
    if (this.minimapMetaEl) {
      this.minimapMetaEl.textContent = `${status.loadedKeys.length}/${status.totalChunks}`;
    }
    if (this.minimapSubEl) {
      const kAct = Math.round(status.activePrims / 1000);
      const kTot = Math.round(status.totalWorldPrims / 1000);
      const loadingTag = loadingSet.size > 0 ? ' · Loading…' : '';
      this.minimapSubEl.textContent = `${kAct}k/${kTot}k prims · WASD${loadingTag}`;
    }

    const ctx = this.minimapCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.minimapCanvas.width;
    const h = this.minimapCanvas.height;
    ctx.clearRect(0, 0, w, h);

    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    const cs = m.chunkSize;
    for (const c of m.chunks) {
      if (c.cx * cs < minX) minX = c.cx * cs;
      if ((c.cx + 1) * cs > maxX) maxX = (c.cx + 1) * cs;
      if (c.cz * cs < minZ) minZ = c.cz * cs;
      if ((c.cz + 1) * cs > maxZ) maxZ = (c.cz + 1) * cs;
    }
    const span = Math.max(20, maxX - minX, maxZ - minZ) + 10;
    const padX = (maxX + minX) * 0.5;
    const padZ = (maxZ + minZ) * 0.5;
    const scale = (w - 14) / span;
    const toPxX = (wx: number) => w * 0.5 + (wx - padX) * scale;
    const toPxY = (wz: number) => h * 0.5 + (wz - padZ) * scale;
    const cellPx = cs * scale;

    for (const c of m.chunks) {
      const x0 = toPxX(c.cx * cs);
      const y0 = toPxY(c.cz * cs);
      const isLoaded = loadedSet.has(c.key);
      const isLoading = loadingSet.has(c.key);
      if (isLoaded) {
        ctx.fillStyle = 'rgba(0, 229, 255, 0.36)';
        ctx.strokeStyle = 'rgba(0, 229, 255, 0.85)';
      } else if (isLoading) {
        ctx.fillStyle = 'rgba(250, 204, 21, 0.32)';
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
      } else {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.10)';
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
      }
      ctx.fillRect(x0 + 0.5, y0 + 0.5, Math.max(2, cellPx - 1), Math.max(2, cellPx - 1));
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 + 0.5, y0 + 0.5, Math.max(2, cellPx - 1), Math.max(2, cellPx - 1));
    }

    if (m.labels && m.labels.length > 0) {
      ctx.save();
      ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const lbl of m.labels) {
        const lx = toPxX(lbl.x);
        const ly = toPxY(lbl.z);
        ctx.fillStyle = 'rgba(10, 14, 24, 0.85)';
        ctx.fillText(lbl.text, lx + 1, ly + 1);
        ctx.fillStyle = lbl.color ?? '#f8fafc';
        ctx.fillText(lbl.text, lx, ly);
      }
      ctx.restore();
    }

    const pos = playerPos ?? status.playerPos;
    const px = toPxX(pos[0]);
    const py = toPxY(pos[2]);
    const fx = Math.sin(playerYaw);
    const fz = -Math.cos(playerYaw);

    ctx.strokeStyle = '#ff2a85';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + fx * 11, py + fz * 11);
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#ff2a85';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  setActiveStyle(mode: StyleMode): void {
    this.params.styleMode = mode;
    this.styleButtons.forEach((b, k) => b.classList.toggle('active', k === mode));
    this.syncWipeOverlay();
    this.syncPresentationDock();
  }

  setActiveVibe(vibe: VibePresetId): void {
    this.params.vibePreset = vibe;
    this.vibeButtons.forEach((b, k) => b.classList.toggle('active', k === vibe));
    this.dockVibeButtons.forEach((b, k) => b.classList.toggle('active', k === vibe));
  }

  setAnimateOnTwosBadge(enabled: boolean): void {
    if (this.badgeEl) {
      this.badgeEl.textContent = enabled
        ? 'GATE 4 · ON TWOS 12FPS'
        : 'GATE 4 · CS 184 SHOWCASE';
    }
    if (this.twosCheck) {
      this.twosCheck.checked = enabled;
    }
    this.syncPresentationDock();
  }

  setPresentationMode(enabled: boolean): void {
    this.presentationMode = enabled;
    document.body.classList.toggle('presentation-active', enabled);
    if (this.dockEl) {
      this.dockEl.classList.toggle('hidden', !enabled);
    }
    if (enabled && this.reportOpen) {
      this.setReportOpen(false);
    }
    this.syncPresentationDock();
  }

  setReportOpen(open: boolean): void {
    this.reportOpen = open;
    if (this.reportOverlay) {
      this.reportOverlay.classList.toggle('hidden', !open);
    }
  }

  setAblationStatus(msg: string, isBusy = false): void {
    if (this.ablationStatusEl) {
      this.ablationStatusEl.textContent = msg;
      this.ablationStatusEl.style.color = isBusy ? '#facc15' : '#94a3b8';
    }
  }

  setAblationResult(dataUrl: string, width: number, height: number): void {
    if (this.ablationPreviewWrap) {
      this.ablationPreviewWrap.innerHTML = '';
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = `Spider-Verse 6-Panel Ablation (${width}x${height})`;
      this.ablationPreviewWrap.appendChild(img);
    }
    if (this.ablationDlLink) {
      this.ablationDlLink.href = dataUrl;
      this.ablationDlLink.classList.remove('disabled');
    }
    this.setAblationStatus(`Ready · ${width} × ${height} PNG captured cleanly.`, false);
  }

  setBenchmarkStatus(msg: string, isBusy = false): void {
    if (this.benchmarkStatusEl) {
      this.benchmarkStatusEl.textContent = msg;
      this.benchmarkStatusEl.style.color = isBusy ? '#facc15' : '#94a3b8';
    }
  }

  setBenchmarkResult(rows: BenchmarkRow[]): void {
    this.lastBenchmarkRows = rows;
    if (this.benchmarkChartWrap) {
      this.benchmarkChartWrap.innerHTML = renderBenchmarkSvgChart(rows);
    }
    if (this.benchmarkTableWrap) {
      const trs = rows
        .map(
          (r) =>
            `<tr><td>${r.densityId}</td><td>${r.primCount.toLocaleString()}</td><td>${r.nodeCount.toLocaleString()}</td><td>${r.maxDepth}</td><td>${r.vramMb.toFixed(1)} MB</td><td>${r.bvhBuildMs.toFixed(1)} ms</td><td>${r.gpuPassMs.toFixed(2)} ms</td><td>${r.raysPerSecM.toFixed(1)} M/s</td><td>${r.eqFps.toFixed(0)} FPS</td></tr>`
        )
        .join('');
      this.benchmarkTableWrap.innerHTML = `<table class="report-table"><thead><tr><th>Scale</th><th>Primitives</th><th>BVH Nodes</th><th>Depth</th><th>GPU Mem</th><th>BVH Build</th><th>GPU Pass</th><th>Rays/Sec</th><th>Eq FPS</th></tr></thead><tbody>${trs}</tbody></table>`;
    }
    if (this.benchmarkCsvBtn) {
      this.benchmarkCsvBtn.disabled = rows.length === 0;
    }
  }

  private syncPresentationDock(): void {
    this.dockVibeButtons.forEach((b, k) =>
      b.classList.toggle('active', k === this.params.vibePreset)
    );
    if (this.dockWipeBtn) {
      this.dockWipeBtn.classList.toggle('active', this.params.styleMode === 1);
    }
    if (this.dockTwosBtn) {
      this.dockTwosBtn.classList.toggle('active', this.params.animateOnTwos);
    }
    if (this.dockBackendBtn) {
      this.dockBackendBtn.textContent =
        this.activeBackend === 'modal' ? 'Switch Local M2' : 'Use Modal L40S';
      this.dockBackendBtn.classList.toggle('active', this.activeBackend === 'modal');
    }
  }

  private initPresentationAndReport(): void {
    const dockVibeRow = document.getElementById('dock-vibe-row');
    if (dockVibeRow) {
      dockVibeRow.innerHTML = '';
      this.dockVibeButtons.clear();
      VIBE_PRESETS.forEach((vp) => {
        const b = document.createElement('button');
        b.className = 'dock-btn' + (vp.id === this.params.vibePreset ? ' active' : '');
        b.textContent = vp.label;
        b.onclick = () => {
          this.setActiveVibe(vp.id);
          this.callbacks.onParamsChanged(true);
        };
        this.dockVibeButtons.set(vp.id, b);
        dockVibeRow.appendChild(b);
      });
    }

    if (this.dockWipeBtn) {
      this.dockWipeBtn.onclick = () => {
        const next: StyleMode = this.params.styleMode === 1 ? 0 : 1;
        this.setActiveStyle(next);
        this.callbacks.onParamsChanged(true);
      };
    }

    if (this.dockTwosBtn) {
      this.dockTwosBtn.onclick = () => {
        const next = !this.params.animateOnTwos;
        this.params.animateOnTwos = next;
        this.setAnimateOnTwosBadge(next);
        this.callbacks.onToggleAnimateOnTwos(next);
      };
    }

    if (this.dockBackendBtn) {
      this.dockBackendBtn.onclick = () => {
        const next: ComputeBackend = this.activeBackend === 'local' ? 'modal' : 'local';
        this.setActiveBackend(next);
        this.callbacks.onSelectBackend(next);
      };
    }

    document.getElementById('dock-report-btn')?.addEventListener('click', () => {
      this.setReportOpen(!this.reportOpen);
    });
    document.getElementById('dock-exit-btn')?.addEventListener('click', () => {
      this.setPresentationMode(false);
    });
    document.getElementById('report-present-btn')?.addEventListener('click', () => {
      this.setReportOpen(false);
      this.setPresentationMode(true);
    });
    document.getElementById('report-close-btn')?.addEventListener('click', () => {
      this.setReportOpen(false);
    });
    document.getElementById('btn-gen-ablation')?.addEventListener('click', () => {
      this.callbacks.onRunAblation();
    });
    document.getElementById('btn-run-benchmark')?.addEventListener('click', () => {
      this.callbacks.onRunBenchmark();
    });

    if (this.benchmarkCsvBtn) {
      this.benchmarkCsvBtn.onclick = () => {
        if (this.lastBenchmarkRows.length === 0) return;
        const csv = benchmarkRowsToCsv(this.lastBenchmarkRows);
        const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'spiderverse_scaling_benchmark.csv';
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      };
    }

    this.reportOverlay?.addEventListener('click', (e) => {
      if (e.target === this.reportOverlay) {
        this.setReportOpen(false);
      }
    });
  }

  setActiveDebug(mode: DebugViewMode): void {
    this.params.debugMode = mode;
    this.debugButtons.forEach((b, k) => b.classList.toggle('active', k === mode));
    this.syncWipeOverlay();
  }

  setActivePreset(idx: number): void {
    this.presetButtons.forEach((b, i) => b.classList.toggle('active', i === idx));
  }

  setActiveDensity(id: DensityPresetId): void {
    this.densityButtons.forEach((b, k) => b.classList.toggle('active', k === id));
  }

  setPlyStatus(text: string): void {
    if (this.plyStatusEl) {
      this.plyStatusEl.textContent = text;
    }
  }

  syncSlidersFromParams(): void {
    for (const s of this.sliderBindings) {
      const v = s.read();
      s.input.value = String(v);
      s.valEl.textContent = s.format(v);
    }
    if (this.lightOrbCheck) {
      this.lightOrbCheck.checked = this.params.showLightOrb;
    }
    if (this.giCheck) {
      this.giCheck.checked = this.params.enableNeonGI;
    }
    this.setActiveStyle(this.params.styleMode);
    this.setActiveVibe(this.params.vibePreset);
    this.syncPortalControls();
    this.setAnimateOnTwosBadge(this.params.animateOnTwos);
    this.syncWipeOverlay();
  }

  disableLightOrbitUi(): void {
    if (this.lightOrbitCheck) {
      this.lightOrbitCheck.checked = false;
    }
  }

  syncWipeOverlay(): void {
    if (!this.wipeOverlay) return;
    const visible = this.params.styleMode === 1 && this.params.debugMode === 0;
    this.wipeOverlay.classList.toggle('hidden', !visible);
    if (!visible) return;

    const x1 = this.params.splitX1;
    const x2 = this.params.splitX2;
    if (this.wipeLine1) this.wipeLine1.style.left = `${(x1 * 100).toFixed(2)}%`;
    if (this.wipeLine2) this.wipeLine2.style.left = `${(x2 * 100).toFixed(2)}%`;
    if (this.wipeLabelLeft) {
      this.wipeLabelLeft.style.left = `${(x1 * 0.5 * 100).toFixed(2)}%`;
    }
    if (this.wipeLabelMid) {
      this.wipeLabelMid.style.left = `${((x1 + x2) * 0.5 * 100).toFixed(2)}%`;
    }
    if (this.wipeLabelRight) {
      this.wipeLabelRight.style.left = `${((x2 + 1) * 0.5 * 100).toFixed(2)}%`;
    }
  }

  private bindWipeDrags(): void {
    const attach = (line: HTMLElement | null, which: 1 | 2) => {
      if (!line) return;
      let dragging = false;
      line.addEventListener('pointerdown', (e) => {
        dragging = true;
        line.setPointerCapture(e.pointerId);
        e.stopPropagation();
        e.preventDefault();
      });
      line.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        const normX = Math.max(0.05, Math.min(0.95, e.clientX / Math.max(1, window.innerWidth)));
        if (which === 1) {
          this.params.splitX1 = Math.max(0.12, Math.min(this.params.splitX2 - 0.12, normX));
        } else {
          this.params.splitX2 = Math.min(0.88, Math.max(this.params.splitX1 + 0.12, normX));
        }
        this.syncWipeOverlay();
        this.callbacks.onParamsChanged(true);
      });
      const stop = (e: PointerEvent) => {
        if (!dragging) return;
        dragging = false;
        if (line.hasPointerCapture(e.pointerId)) {
          line.releasePointerCapture(e.pointerId);
        }
      };
      line.addEventListener('pointerup', stop);
      line.addEventListener('pointercancel', stop);
    };
    attach(this.wipeLine1, 1);
    attach(this.wipeLine2, 2);
  }

  private toggleCollapse(): void {
    this.collapsed = !this.collapsed;
    this.controlsPanel.classList.toggle('collapsed', this.collapsed);
    this.collapseBtn.textContent = this.collapsed ? 'Show (H)' : 'Hide (H)';
  }

  private bindHotkeys(): void {
    window.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'Escape') {
        if (this.reportOpen) {
          this.setReportOpen(false);
          return;
        }
        if (this.presentationMode) {
          this.setPresentationMode(false);
          return;
        }
      }
      if (e.key === 'h' || e.key === 'H') {
        if (this.presentationMode) {
          this.setPresentationMode(false);
        } else {
          this.toggleCollapse();
        }
        return;
      }
      if (e.key === 'p' || e.key === 'P') {
        this.setPresentationMode(!this.presentationMode);
        return;
      }
      if (e.key === 'f' || e.key === 'F') {
        const nextMode: CameraControlMode = this.activeCamMode === 'walk' ? 'orbit' : 'walk';
        this.setActiveCameraMode(nextMode);
        this.callbacks.onSelectCameraMode(nextMode);
        return;
      }
      if (e.key === 'r' || e.key === 'R') {
        this.setReportOpen(!this.reportOpen);
        return;
      }
      if (this.reportOpen) return;
      if (e.key >= '1' && e.key <= '4') {
        const idx = Number(e.key) - 1;
        if (idx < this.presetButtons.length) {
          this.setActivePreset(idx);
          this.callbacks.onSelectCameraPreset(idx);
        }
      }
    });
  }

  private makeSection(heading: string): HTMLDivElement {
    const sec = document.createElement('div');
    sec.className = 'control-section';
    const lbl = document.createElement('div');
    lbl.className = 'section-label';
    lbl.textContent = heading;
    sec.appendChild(lbl);
    return sec;
  }

  private makeSlider(
    label: string,
    min: number,
    max: number,
    step: number,
    read: () => number,
    write: (v: number) => void,
    format: (v: number) => string,
    resetAccum: boolean
  ): HTMLDivElement {
    const row = document.createElement('div');
    row.className = 'slider-row';

    const lbl = document.createElement('span');
    lbl.className = 'slider-label';
    lbl.textContent = label;

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    const initial = read();
    input.value = String(initial);

    const val = document.createElement('span');
    val.className = 'slider-val';
    val.textContent = format(initial);

    input.oninput = () => {
      const n = Number(input.value);
      write(n);
      val.textContent = format(n);
      this.callbacks.onParamsChanged(resetAccum);
    };

    this.sliderBindings.push({ input, valEl: val, read, format });
    row.append(lbl, input, val);
    return row;
  }

  private makeCheck(
    label: string,
    initial: boolean,
    onChange: (checked: boolean) => void
  ): HTMLLabelElement {
    const item = document.createElement('label');
    item.className = 'toggle-item';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = initial;
    input.onchange = () => onChange(input.checked);
    const span = document.createElement('span');
    span.textContent = label;
    item.append(input, span);
    return item;
  }
}

export const Gate1Hud = SpiderVerseHud;
