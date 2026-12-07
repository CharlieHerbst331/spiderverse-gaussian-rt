import type { RenderParamsState } from '../core/renderer.ts';
import type { DensityPresetId } from '../scenes/gate1ValidationScene.ts';

export interface AblationStep {
  id: number;
  title: string;
  subtitle: string;
  apply: (p: RenderParamsState) => void;
}

export const ABLATION_STEPS: AblationStep[] = [
  {
    id: 1,
    title: '1. Photorealistic 3DGS',
    subtitle: 'Analytic erf volume ray tracing + area shadows',
    apply: (p) => {
      p.styleMode = 2;
      p.vibePreset = 'spiderverse';
      p.enableGouache = false;
      p.enableHatching = false;
      p.enableBenDay = false;
      p.enableInkOutlines = false;
      p.enableNeonRims = false;
      p.enableCmykDof = false;
      p.enableReflections = false;
      p.enableGodRays = false;
      p.enableNeonGI = false;
    },
  },
  {
    id: 2,
    title: '2. + Gouache & Indigo Shift',
    subtitle: 'Stepped pigment bands + shadow temperature shift',
    apply: (p) => {
      p.styleMode = 0;
      p.vibePreset = 'spiderverse';
      p.enableGouache = true;
      p.enableHatching = false;
      p.enableBenDay = false;
      p.enableInkOutlines = false;
      p.enableNeonRims = false;
      p.enableCmykDof = false;
      p.enableReflections = false;
      p.enableGodRays = false;
      p.enableNeonGI = false;
    },
  },
  {
    id: 3,
    title: '3. + 3D Cross-Hatching',
    subtitle: 'Area-shadow V driving 3D surface-locked ink lines',
    apply: (p) => {
      p.styleMode = 0;
      p.vibePreset = 'spiderverse';
      p.enableGouache = true;
      p.enableHatching = true;
      p.enableBenDay = false;
      p.enableInkOutlines = false;
      p.enableNeonRims = false;
      p.enableCmykDof = false;
      p.enableReflections = false;
      p.enableGodRays = false;
      p.enableNeonGI = false;
    },
  },
  {
    id: 4,
    title: '4. + 3D Ben-Day & Ink Rims',
    subtitle: 'Hexagonal halftone specs + cyan/magenta ink edges',
    apply: (p) => {
      p.styleMode = 0;
      p.vibePreset = 'spiderverse';
      p.enableGouache = true;
      p.enableHatching = true;
      p.enableBenDay = true;
      p.enableInkOutlines = true;
      p.enableNeonRims = true;
      p.enableCmykDof = false;
      p.enableReflections = false;
      p.enableGodRays = false;
      p.enableNeonGI = false;
    },
  },
  {
    id: 5,
    title: '5. + Puddle Refl & God-Rays',
    subtitle: 'Secondary mirror reflections & stepped steam shafts',
    apply: (p) => {
      p.styleMode = 0;
      p.vibePreset = 'spiderverse';
      p.enableGouache = true;
      p.enableHatching = true;
      p.enableBenDay = true;
      p.enableInkOutlines = true;
      p.enableNeonRims = true;
      p.enableCmykDof = false;
      p.enableReflections = true;
      p.enableGodRays = true;
      p.enableNeonGI = false;
    },
  },
  {
    id: 6,
    title: '6. Full (+ 1-Bounce GI & CMYK)',
    subtitle: '1-bounce neon shadow tinting + chromatic DoF',
    apply: (p) => {
      p.styleMode = 0;
      p.vibePreset = 'spiderverse';
      p.enableGouache = true;
      p.enableHatching = true;
      p.enableBenDay = true;
      p.enableInkOutlines = true;
      p.enableNeonRims = true;
      p.enableCmykDof = true;
      p.enableReflections = true;
      p.enableGodRays = true;
      p.enableNeonGI = true;
    },
  },
];

export interface AblationResult {
  dataUrl: string;
  width: number;
  height: number;
}

export async function generate6PanelAblation(
  capturePanel: (step: AblationStep, index: number) => Promise<HTMLCanvasElement>,
  backendLabel: string,
  sceneLabel: string,
  onProgress?: (msg: string) => void
): Promise<AblationResult> {
  const tileW = 600;
  const tileH = 380;
  const pad = 18;
  const headerH = 62;
  const captionH = 52;
  const cols = 3;
  const rows = 2;

  const totalW = pad * (cols + 1) + tileW * cols;
  const totalH = headerH + pad * (rows + 1) + (tileH + captionH) * rows;

  const sheet = document.createElement('canvas');
  sheet.width = totalW;
  sheet.height = totalH;
  const ctx = sheet.getContext('2d');
  if (!ctx) {
    throw new Error('Could not allocate 2D canvas for ablation collage');
  }

  // Background
  ctx.fillStyle = '#090b16';
  ctx.fillRect(0, 0, totalW, totalH);

  // Header bar
  ctx.fillStyle = '#101428';
  ctx.fillRect(0, 0, totalW, headerH);
  ctx.fillStyle = '#00e5ff';
  ctx.font = 'bold 20px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    'CS 184/284A · DECOMPOSED VOLUMETRIC GAUSSIAN STYLIZATION ABLATION',
    pad,
    29
  );
  ctx.fillStyle = '#94a3b8';
  ctx.font = '13px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `Scene: ${sceneLabel}   |   Backend: ${backendLabel}   |   100% From-Scratch BVH + Analytic erf Ray Transport`,
    pad,
    50
  );

  for (let i = 0; i < ABLATION_STEPS.length; i++) {
    const step = ABLATION_STEPS[i];
    onProgress?.(`Rendering ablation panel ${i + 1}/6 (${step.title})...`);
    const panelCanvas = await capturePanel(step, i);

    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = pad + col * (tileW + pad);
    const y = headerH + pad + row * (tileH + captionH + pad);

    // Tile frame
    ctx.fillStyle = '#12172b';
    ctx.fillRect(x - 1, y - 1, tileW + 2, tileH + captionH + 2);
    ctx.drawImage(panelCanvas, x, y, tileW, tileH);

    // Accent top border line
    ctx.strokeStyle = i === 5 ? '#ff2a85' : '#00e5ff';
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, tileW, tileH + captionH);

    // Caption bar
    ctx.fillStyle = '#0e1222';
    ctx.fillRect(x, y + tileH, tileW, captionH);
    ctx.fillStyle = i === 5 ? '#ff5ca8' : '#38bdf8';
    ctx.font = 'bold 14px ui-sans-serif, -apple-system, sans-serif';
    ctx.fillText(step.title, x + 12, y + tileH + 21);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(step.subtitle, x + 12, y + tileH + 40);
  }

  return {
    dataUrl: sheet.toDataURL('image/png'),
    width: totalW,
    height: totalH,
  };
}

export interface BenchmarkRow {
  densityId: DensityPresetId;
  primCount: number;
  nodeCount: number;
  maxDepth: number;
  sceneBuildMs: number;
  bvhBuildMs: number;
  vramMb: number;
  gpuPassMs: number;
  raysPerSecM: number;
  eqFps: number;
  backend: string;
}

export const SCALING_DENSITIES: DensityPresetId[] = ['25k', '60k', '120k', '250k', '500k'];

export function renderBenchmarkSvgChart(rows: BenchmarkRow[]): string {
  if (rows.length === 0) return '';
  const w = 720;
  const h = 230;
  const padL = 56;
  const padR = 26;
  const padT = 24;
  const padB = 38;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxMrps = Math.max(10, ...rows.map((r) => r.raysPerSecM)) * 1.15;
  const maxBvh = Math.max(50, ...rows.map((r) => r.bvhBuildMs)) * 1.15;

  const n = rows.length;
  const bandW = plotW / n;

  const bars: string[] = [];
  const linePts: string[] = [];
  const dots: string[] = [];
  const xLabels: string[] = [];

  rows.forEach((r, i) => {
    const cx = padL + (i + 0.5) * bandW;
    const barW = Math.min(46, bandW * 0.48);
    const barH = (r.raysPerSecM / maxMrps) * plotH;
    const by = padT + plotH - barH;
    bars.push(
      `<rect x="${(cx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="4" fill="rgba(0,229,255,0.48)" stroke="#00e5ff" stroke-width="1.2"/>` +
        `<text x="${cx.toFixed(1)}" y="${Math.max(padT + 11, by - 5).toFixed(1)}" text-anchor="middle" fill="#67e8f9" font-size="10" font-family="monospace">${r.raysPerSecM.toFixed(1)} M/s</text>`
    );

    const ly = padT + plotH - (r.bvhBuildMs / maxBvh) * plotH;
    linePts.push(`${cx.toFixed(1)},${ly.toFixed(1)}`);
    const barLabelY = Math.max(padT + 11, by - 5);
    const preferBelow = Math.abs(ly - barLabelY) < 22 || ly < padT + plotH * 0.55;
    const bvhTextY = preferBelow
      ? Math.min(padT + plotH - 6, ly + 15)
      : Math.max(padT + 26, ly - 9);
    dots.push(
      `<circle cx="${cx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4" fill="#ff2a85" stroke="#ffffff" stroke-width="1"/>` +
        `<text x="${cx.toFixed(1)}" y="${bvhTextY.toFixed(1)}" text-anchor="middle" fill="#fda4af" font-size="9.5" font-family="monospace">${r.bvhBuildMs.toFixed(0)}ms BVH</text>`
    );

    xLabels.push(
      `<text x="${cx.toFixed(1)}" y="${h - 14}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-family="monospace">${(r.primCount / 1000).toFixed(0)}k</text>`
    );
  });

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">
    <rect width="${w}" height="${h}" rx="8" fill="#0b0f1e" stroke="rgba(148,163,184,0.2)"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)"/>
    <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)"/>
    <text x="${padL}" y="15" fill="#94a3b8" font-size="10.5" font-family="monospace">Ray Throughput (Cyan Bars, M rays/sec) vs SAH-BVH Build Latency (Magenta Line, ms)</text>
    ${bars.join('')}
    <polyline fill="none" stroke="#ff2a85" stroke-width="2" points="${linePts.join(' ')}"/>
    ${dots.join('')}
    ${xLabels.join('')}
  </svg>`;
}

export function benchmarkRowsToCsv(rows: BenchmarkRow[]): string {
  const cols = [
    'density',
    'primitives',
    'bvh_nodes',
    'max_depth',
    'scene_build_ms',
    'bvh_build_ms',
    'gpu_vram_mb',
    'gpu_pass_ms',
    'rays_per_sec_millions',
    'gpu_eq_fps',
    'backend',
  ];
  const lines = [cols.join(',')];
  for (const r of rows) {
    lines.push(
      [
        r.densityId,
        r.primCount,
        r.nodeCount,
        r.maxDepth,
        r.sceneBuildMs.toFixed(2),
        r.bvhBuildMs.toFixed(2),
        r.vramMb.toFixed(2),
        r.gpuPassMs.toFixed(2),
        r.raysPerSecM.toFixed(2),
        r.eqFps.toFixed(1),
        `"${r.backend}"`,
      ].join(',')
    );
  }
  return lines.join('\n');
}
