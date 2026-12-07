import {
  GaussianBufferBuilder,
  type GaussianBufferData,
} from '../core/gaussian.ts';
import {
  addBoxBrushstrokes,
  addCylinderBrushstrokes,
  addPlaneBrushstrokes,
  addSphereBrushstrokes,
  addTorusBrushstrokes,
  addVolumetricPlume,
  createRng,
} from './brushstrokeGenerator.ts';

export type DensityPresetId = '25k' | '60k' | '120k' | '250k' | '500k';

export const DENSITY_PRESETS: Record<
  DensityPresetId,
  { label: string; scale: number; targetLabel: string }
> = {
  '25k': { label: '25k', scale: 0.42, targetLabel: '~25k' },
  '60k': { label: '60k', scale: 1.0, targetLabel: '~60k' },
  '120k': { label: '120k', scale: 2.02, targetLabel: '~120k' },
  '250k': { label: '250k', scale: 4.2, targetLabel: '~250k' },
  '500k': { label: '500k', scale: 8.2, targetLabel: '~500k' },
};

export interface BuiltScene {
  gaussians: GaussianBufferData;
  buildTimeMs: number;
  densityId: DensityPresetId;
}

/**
 * Gate 1 Validation Courtyard Stage:
 * - Flagstone courtyard floor (checkered warm-slate & charcoal)
 * - L-shaped architectural terracotta plaster & indigo-concrete walls
 * - Slatted overhead pergola beams casting crisp-to-soft area-light shadow stripes
 * - Hero sculptures: glossy cobalt-teal tilted torus on stone plinth, matte vermilion
 *   macro-brushstroke sphere, brushed brass pillar, metallic accent orb
 * - Rising volumetric steam plume from a recessed floor grate (Condor et al. erf mode)
 */
export function buildGate1ValidationScene(densityId: DensityPresetId = '60k'): BuiltScene {
  const tStart = performance.now();
  const preset = DENSITY_PRESETS[densityId];
  const s = 1.125 / Math.sqrt(preset.scale); // Step scaling keeps surface area coverage watertight
  const rng = createRng(184284);

  const builder = new GaussianBufferBuilder(Math.round(70000 * preset.scale));

  // 1. Courtyard Flagstone Floor (y = 0, 10.4m x 8.8m)
  addPlaneBrushstrokes(builder, rng, {
    center: [-0.2, 0.0, 0.3],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 10.4,
    height: 8.8,
    step: 0.088 * s,
    aspect: 1.85,
    thickness: 0.008 * Math.max(0.65, s),
    overlap: 0.68,
    roughness: 0.46,
    metallic: 0.04,
    swirlStrength: 0.08,
    colorFn: (_u, _v, px, _py, pz) => {
      const tx = Math.floor(px * 1.15);
      const tz = Math.floor(pz * 1.15);
      const fx = px * 1.15 - tx;
      const fz = pz * 1.15 - tz;
      const isMortar = fx < 0.045 || fx > 0.955 || fz < 0.045 || fz > 0.955;
      const checker = (tx + tz) & 1;
      if (isMortar) return [0.09, 0.095, 0.11];
      return checker === 0 ? [0.28, 0.27, 0.255] : [0.18, 0.19, 0.22];
    },
  });

  // 2. Back Architectural Terracotta-Plaster Wall (z = -3.8)
  addPlaneBrushstrokes(builder, rng, {
    center: [-0.2, 2.3, -3.8],
    uDir: [1, 0, 0],
    vDir: [0, 1, 0],
    width: 10.4,
    height: 4.6,
    step: 0.094 * s,
    aspect: 1.9,
    thickness: 0.008 * Math.max(0.65, s),
    overlap: 0.68,
    roughness: 0.72,
    metallic: 0.0,
    swirlStrength: 0.14,
    colorFn: (_u, v, px, py) => {
      const band = Math.sin(py * 2.1 + px * 0.45) * 0.035;
      const warmth = 0.85 + 0.25 * (1 - v);
      return [
        Math.min(1, (0.48 + band) * warmth),
        Math.min(1, (0.28 + band * 0.6) * warmth),
        Math.min(1, (0.21 + band * 0.3) * warmth),
      ];
    },
  });

  // 3. Left Architectural Cool-Slate Wall (x = -4.6)
  addPlaneBrushstrokes(builder, rng, {
    center: [-4.6, 2.3, 0.3],
    uDir: [0, 0, 1],
    vDir: [0, 1, 0],
    width: 8.8,
    height: 4.6,
    step: 0.096 * s,
    aspect: 1.9,
    thickness: 0.008 * Math.max(0.65, s),
    overlap: 0.68,
    roughness: 0.76,
    metallic: 0.0,
    swirlStrength: 0.12,
    colorFn: (_u, v, _px, py, pz) => {
      const course = Math.floor(py * 2.6);
      const brick = Math.floor(pz * 1.4 + (course & 1) * 0.5);
      const tone = ((course * 7 + brick * 13) & 3) * 0.015;
      const grad = 0.82 + 0.22 * v;
      return [(0.19 + tone) * grad, (0.22 + tone) * grad, (0.31 + tone * 1.1) * grad];
    },
  });

  // 4. Overhead Slatted Pergola Shadow-Caster Frame (y = 3.22)
  const beamXs = [-2.4, -1.65, -0.9, -0.15, 0.6, 1.35, 2.1];
  for (const bx of beamXs) {
    addBoxBrushstrokes(builder, rng, {
      center: [bx, 3.22, -0.35],
      size: [0.16, 0.20, 6.2],
      step: 0.068 * s,
      aspect: 1.8,
      thickness: 0.006 * Math.max(0.65, s),
      overlap: 0.68,
      roughness: 0.55,
      metallic: 0.15,
      colorFn: () => [0.11, 0.095, 0.09],
    });
  }
  for (const gz of [-3.1, 2.45]) {
    addBoxBrushstrokes(builder, rng, {
      center: [-0.25, 3.04, gz],
      size: [5.4, 0.18, 0.2],
      step: 0.068 * s,
      aspect: 1.8,
      thickness: 0.006 * Math.max(0.65, s),
      overlap: 0.68,
      roughness: 0.52,
      metallic: 0.2,
      colorFn: () => [0.13, 0.115, 0.11],
    });
  }
  // Place support columns at far-left front and back-right corners so Hero 3/4 view is unobstructed
  for (const [px, pz] of [
    [-2.85, 2.45],
    [2.65, -3.1],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [px, 1.52, pz],
      size: [0.22, 3.04, 0.22],
      step: 0.056 * s,
      aspect: 1.75,
      thickness: 0.006 * Math.max(0.65, s),
      overlap: 0.68,
      roughness: 0.48,
      metallic: 0.22,
      colorFn: () => [0.15, 0.14, 0.145],
    });
  }

  // 5. Stone Display Plinth for Hero Torus
  addBoxBrushstrokes(builder, rng, {
    center: [-0.72, 0.26, 0.15],
    size: [1.18, 0.52, 1.18],
    step: 0.038 * s,
    aspect: 1.7,
    thickness: 0.005 * Math.max(0.65, s),
    overlap: 0.68,
    roughness: 0.62,
    metallic: 0.04,
    colorFn: (_u, v) => {
      const edge = 0.88 + 0.14 * v;
      return [0.34 * edge, 0.33 * edge, 0.32 * edge];
    },
  });

  // 6. Hero Sculpture #1: Glossy Cobalt-Teal Tilted Torus
  addTorusBrushstrokes(builder, rng, {
    center: [-0.72, 1.18, 0.15],
    majorRadius: 0.56,
    minorRadius: 0.21,
    tiltX: 0.52,
    tiltZ: -0.32,
    step: 0.0185 * s,
    aspect: 1.85,
    thickness: 0.004 * Math.max(0.65, s),
    overlap: 0.72,
    roughness: 0.15,
    metallic: 0.24,
    colorFn: (u, v) => {
      const shimmer = 0.05 * Math.sin(u * 12.56 + v * 6.28);
      return [0.06 + shimmer * 0.4, 0.46 + shimmer, 0.72 + shimmer * 0.6];
    },
  });

  // 7. Hero Sculpture #2: Matte Vermilion Painted Sphere (Macro Brushstroke Target)
  addSphereBrushstrokes(builder, rng, {
    center: [1.15, 0.76, 0.72],
    radius: 0.76,
    step: 0.0255 * s,
    aspect: 2.25,
    thickness: 0.005 * Math.max(0.65, s),
    overlap: 0.72,
    roughness: 0.66,
    metallic: 0.02,
    angleJitter: 0.16,
    colorVariance: 0.065,
    colorFn: (_u, v, px, py) => {
      const brushstrokeTone = 0.045 * Math.sin(px * 9.0 + py * 7.0);
      return [
        Math.min(1, 0.80 + brushstrokeTone),
        Math.max(0.05, 0.17 + brushstrokeTone * 0.6 + 0.03 * v),
        Math.max(0.04, 0.11 + 0.04 * (1 - v)),
      ];
    },
  });

  // 8. Hero Sculpture #3: Brushed Warm-Brass Cylindrical Pillar
  addCylinderBrushstrokes(builder, rng, {
    center: [-2.12, 0.84, -1.25],
    radius: 0.36,
    height: 1.68,
    step: 0.026 * s,
    aspect: 1.8,
    thickness: 0.0045 * Math.max(0.65, s),
    overlap: 0.72,
    roughness: 0.22,
    metallic: 0.84,
    includeCaps: true,
    colorFn: (_u, v) => {
      const grain = 0.04 * Math.sin(v * 32.0);
      return [0.78 + grain, 0.58 + grain * 0.8, 0.23 + grain * 0.4];
    },
  });

  // 9. Metallic Accent Orb on Courtyard Floor
  addSphereBrushstrokes(builder, rng, {
    center: [0.22, 0.34, 1.58],
    radius: 0.34,
    step: 0.019 * s,
    aspect: 1.7,
    thickness: 0.004 * Math.max(0.65, s),
    overlap: 0.72,
    roughness: 0.13,
    metallic: 0.72,
    colorVariance: 0.03,
    colorFn: () => [0.88, 0.76, 0.50],
  });

  // 10. Recessed Steam Floor Grate & Rim
  addBoxBrushstrokes(builder, rng, {
    center: [-1.72, 0.035, 1.05],
    size: [0.92, 0.07, 0.92],
    step: 0.04 * s,
    aspect: 1.7,
    thickness: 0.0045 * Math.max(0.65, s),
    overlap: 0.68,
    roughness: 0.38,
    metallic: 0.65,
    colorFn: (_u, _v, px, _py, pz) => {
      const slat = Math.abs(Math.sin((px + 1.72) * 28.0)) > 0.45 && Math.abs(pz - 1.05) < 0.36;
      return slat ? [0.05, 0.055, 0.065] : [0.17, 0.19, 0.22];
    },
  });

  // 11. Volumetric Steam Plume rising from the floor grate (Condor et al. erf integration)
  const plumeCount = Math.round(56 * Math.sqrt(preset.scale));
  const plumeDensityScale = 1.95 / Math.sqrt(preset.scale);
  addVolumetricPlume(builder, rng, {
    baseCenter: [-1.72, 0.18, 1.05],
    height: 1.95,
    baseRadius: 0.18,
    topRadius: 0.36,
    count: plumeCount,
    densityScale: plumeDensityScale,
    color: [0.84, 0.89, 0.96],
  });

  const gaussians = builder.build();
  return {
    gaussians,
    buildTimeMs: performance.now() - tStart,
    densityId,
  };
}
