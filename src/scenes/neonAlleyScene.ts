import {
  FLAG_EMISSIVE,
  FLAG_NO_SHADOW_CAST,
  FLAG_REFLECTIVE,
  GaussianBufferBuilder,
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
import {
  DENSITY_PRESETS,
  type BuiltScene,
  type DensityPresetId,
} from './gate1ValidationScene.ts';

/**
 * Gate 2 Hero Scene v1: "Rain-Slicked Neon Night Alley"
 * - Dark wet-indigo asphalt canyon with stone curbs and central reflective puddle zone
 * - Left weathered Brooklyn brick wall + storefront shutter + overhanging slatted fire-escape
 *   casting striped penumbra & cross-hatched umbra shadows
 * - Right slate-brick wall with glowing warm windows & gooseneck sodium-vapor streetlamp
 * - Dual electric cyan (#00E5FF) & hot magenta (#FF2A85) emissive neon signs
 * - Foreground Masked Hero Bust & Kinetic Ring on concrete stoop + vermilion fire hydrant
 * - Rising 56-puff volumetric steam plume backlit by neon signs
 */
export function buildNeonAlleyScene(densityId: DensityPresetId = '60k'): BuiltScene {
  const tStart = performance.now();
  const preset = DENSITY_PRESETS[densityId];
  const s = 1.12 / Math.sqrt(preset.scale);
  const thickScale = Math.max(0.65, s);
  const rng = createRng(2026184);

  const builder = new GaussianBufferBuilder(Math.round(70000 * preset.scale));

  // 1. Wet Asphalt Alley Floor (x in [-2.6, 2.6], z in [-6.5, 5.0])
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.0, -0.75],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 5.2,
    height: 11.5,
    step: 0.095 * s,
    aspect: 1.9,
    thickness: 0.008 * thickScale,
    overlap: 0.68,
    roughness: 0.24,
    metallic: 0.14,
    swirlStrength: 0.10,
    colorFn: (_u, _v, px, _py, pz) => {
      // Wet puddle zone in foreground/midground center
      const pdx = (px + 0.18) / 1.15;
      const pdz = (pz + 0.35) / 1.85;
      const puddleMask = pdx * pdx + pdz * pdz;
      if (puddleMask < 1.0) {
        const ripple = 0.015 * Math.sin(px * 9.0 + pz * 7.0);
        return [0.075 + ripple, 0.095 + ripple, 0.165 + ripple];
      }
      // Subtle painted double-yellow or cyan-tinted asphalt center seam
      if (Math.abs(px) < 0.06 && ((Math.floor(pz * 1.4) & 1) === 0)) {
        return [0.42, 0.31, 0.14];
      }
      const patch = Math.sin(px * 3.1 + pz * 2.2) * 0.02;
      return [0.11 + patch, 0.12 + patch, 0.18 + patch * 1.2];
    },
  });

  // Tag glossy rain-puddle channel explicitly (FLAG_REFLECTIVE = secondary mirror reflection rays)
  addPlaneBrushstrokes(builder, rng, {
    center: [-0.08, 0.014, 0.15],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 2.65,
    height: 5.4,
    step: 0.094 * s,
    aspect: 1.88,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    opacity: 0.96,
    roughness: 0.04,
    metallic: 0.48,
    flags: FLAG_REFLECTIVE,
    swirlStrength: 0.04,
    colorFn: (_u, _v, px, _py, pz) => {
      const shimmer = 0.015 * Math.sin(px * 9.0 - pz * 7.0);
      return [0.045 + shimmer, 0.075 + shimmer * 1.2, 0.145 + shimmer * 1.4];
    },
  });

  // 2. Concrete Sidewalk Curbs along Left & Right Walls
  for (const [cx, sign] of [
    [-2.28, -1],
    [2.28, 1],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [cx, 0.08, -0.75],
      size: [0.68, 0.16, 11.5],
      step: 0.085 * s,
      aspect: 1.85,
      thickness: 0.007 * thickScale,
      overlap: 0.68,
      roughness: 0.68,
      metallic: 0.04,
      colorFn: (_u, _v, px, _py, pz) => {
        const seam = Math.abs((pz * 0.85) - Math.round(pz * 0.85)) < 0.04;
        const tone = seam ? 0.65 : 1.0;
        const sideTint = sign < 0 ? 0.96 : 1.04;
        const n = 0.02 * Math.sin(px * 6.0 + pz * 3.0);
        return [(0.20 + n) * tone, (0.21 + n) * tone, (0.27 + n) * tone * sideTint];
      },
    });
  }

  // 3. Left Weathered Brooklyn Brick Tenement Wall (x = -2.62, y in [0, 5.4], z in [-6.5, 5.0])
  addPlaneBrushstrokes(builder, rng, {
    center: [-2.62, 2.7, -0.75],
    uDir: [0, 0, 1],
    vDir: [0, 1, 0],
    width: 11.5,
    height: 5.4,
    step: 0.095 * s,
    aspect: 1.95,
    thickness: 0.009 * thickScale,
    overlap: 0.68,
    roughness: 0.78,
    metallic: 0.02,
    swirlStrength: 0.08,
    colorFn: (_u, v, _px, py, pz) => {
      const course = Math.floor(py * 4.2);
      const brick = Math.floor(pz * 2.1 + (course & 1) * 0.5);
      const fy = py * 4.2 - course;
      const fz = pz * 2.1 + (course & 1) * 0.5 - brick;
      const isMortar = fy < 0.11 || fz < 0.08;
      if (isMortar) return [0.12, 0.11, 0.15];
      const varBrick = ((course * 17 + brick * 31) & 7) * 0.018;
      const damp = 0.72 + 0.34 * v;
      return [(0.44 + varBrick) * damp, (0.20 + varBrick * 0.45) * damp, (0.18 + varBrick * 0.35) * damp];
    },
  });

  // Left Wall Corrugated Metal Storefront Shutter + Vertical Drainpipe
  addBoxBrushstrokes(builder, rng, {
    center: [-2.56, 1.12, 0.55],
    size: [0.10, 2.05, 1.85],
    step: 0.068 * s,
    aspect: 1.8,
    thickness: 0.006 * thickScale,
    overlap: 0.68,
    roughness: 0.34,
    metallic: 0.68,
    colorFn: (_u, _v, _px, py) => {
      const flute = 0.045 * Math.sin(py * 26.0);
      return [0.17 + flute, 0.21 + flute, 0.29 + flute];
    },
  });
  addCylinderBrushstrokes(builder, rng, {
    center: [-2.50, 2.65, -0.58],
    radius: 0.065,
    height: 5.2,
    step: 0.055 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.28,
    metallic: 0.75,
    includeCaps: false,
    colorFn: () => [0.19, 0.22, 0.27],
  });

  // 4. Right Cool Indigo-Slate Wall + Glowing Warm Apartment Windows (x = +2.62)
  addPlaneBrushstrokes(builder, rng, {
    center: [2.62, 2.7, -0.75],
    uDir: [0, 0, -1],
    vDir: [0, 1, 0],
    width: 11.5,
    height: 5.4,
    step: 0.098 * s,
    aspect: 1.95,
    thickness: 0.009 * thickScale,
    overlap: 0.68,
    roughness: 0.76,
    metallic: 0.03,
    swirlStrength: 0.10,
    colorFn: (_u, v, _px, py, pz) => {
      const course = Math.floor(py * 3.8);
      const brick = Math.floor(pz * 1.9 + (course & 1) * 0.5);
      const tone = ((course * 11 + brick * 23) & 5) * 0.015;
      const grad = 0.76 + 0.28 * v;
      return [(0.17 + tone) * grad, (0.19 + tone) * grad, (0.28 + tone * 1.15) * grad];
    },
  });
  for (const [wy, wz, ww] of [
    [3.15, -3.55, 0.95],
    [3.15, 0.15, 0.95],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [2.56, wy, wz],
      size: [0.08, 1.15, ww],
      step: 0.068 * s,
      aspect: 1.6,
      thickness: 0.006 * thickScale,
      overlap: 0.68,
      roughness: 0.35,
      metallic: 0.1,
      flags: FLAG_EMISSIVE,
      emissiveStrength: 1.35,
      colorFn: (_u, v) => {
        const warm = 0.78 + 0.22 * (1 - v);
        return [0.96 * warm, 0.68 * warm, 0.32 * warm];
      },
    });
  }

  // 5. Distant Back Brick Alley Wall (z = -6.5) with moody recessed archway
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 2.7, -6.5],
    uDir: [1, 0, 0],
    vDir: [0, 1, 0],
    width: 5.25,
    height: 5.4,
    step: 0.098 * s,
    aspect: 1.9,
    thickness: 0.009 * thickScale,
    overlap: 0.68,
    roughness: 0.76,
    metallic: 0.02,
    swirlStrength: 0.12,
    colorFn: (_u, v, px, py) => {
      const inDoor = Math.abs(px + 0.1) < 0.75 && py < 2.45;
      if (inDoor) {
        const glow = Math.max(0, 1 - py / 2.45);
        return [0.07, 0.11 + 0.06 * glow, 0.22 + 0.12 * glow];
      }
      const course = Math.floor(py * 3.6);
      const tone = ((course * 13 + Math.floor(px * 2.2) * 7) & 3) * 0.015;
      return [(0.20 + tone) * (0.75 + 0.25 * v), 0.17 + tone, 0.25 + tone * 1.1];
    },
  });

  // 6. Overhanging Slatted Metal Fire-Escape (Left Wall, casts dramatic striped cross-hatch shadows!)
  // Lower landing at y = 2.42, z in [-2.65, 0.45], x in [-2.58, -0.78]
  const addFireEscapeDeck = (deckY: number, zMin: number, zMax: number) => {
    const zCenter = 0.5 * (zMin + zMax);
    const zSpan = zMax - zMin;

    // Outer & inner side C-channels
    for (const bx of [-0.82, -2.52]) {
      addBoxBrushstrokes(builder, rng, {
        center: [bx, deckY, zCenter],
        size: [0.10, 0.14, zSpan],
        step: 0.065 * s,
        aspect: 1.85,
        thickness: 0.006 * thickScale,
        overlap: 0.68,
        roughness: 0.44,
        metallic: 0.72,
        colorFn: () => [0.13, 0.14, 0.19],
      });
    }
    // End crossbars
    for (const bz of [zMin, zMax]) {
      addBoxBrushstrokes(builder, rng, {
        center: [-1.67, deckY, bz],
        size: [1.74, 0.14, 0.10],
        step: 0.065 * s,
        aspect: 1.85,
        thickness: 0.006 * thickScale,
        overlap: 0.68,
        roughness: 0.44,
        metallic: 0.72,
        colorFn: () => [0.14, 0.15, 0.20],
      });
    }
    // Slatted iron grate ribs spaced every 0.24 m along Z (cast bold striped shadows!)
    const numSlats = Math.floor(zSpan / 0.24);
    for (let k = 1; k < numSlats; k++) {
      const szPos = zMin + (k / numSlats) * zSpan;
      addBoxBrushstrokes(builder, rng, {
        center: [-1.67, deckY + 0.01, szPos],
        size: [1.66, 0.07, 0.075],
        step: 0.060 * s,
        aspect: 1.9,
        thickness: 0.005 * thickScale,
        overlap: 0.68,
        roughness: 0.42,
        metallic: 0.76,
        colorFn: () => [0.12, 0.13, 0.18],
      });
    }
    // Front handrail + vertical balusters
    addBoxBrushstrokes(builder, rng, {
      center: [-0.82, deckY + 0.78, zCenter],
      size: [0.06, 0.06, zSpan],
      step: 0.062 * s,
      aspect: 1.8,
      thickness: 0.005 * thickScale,
      overlap: 0.68,
      roughness: 0.40,
      metallic: 0.78,
      colorFn: () => [0.16, 0.17, 0.22],
    });
    for (let k = 0; k <= 5; k++) {
      const pz = zMin + (k / 5) * zSpan;
      addBoxBrushstrokes(builder, rng, {
        center: [-0.82, deckY + 0.40, pz],
        size: [0.055, 0.76, 0.055],
        step: 0.060 * s,
        aspect: 1.6,
        thickness: 0.005 * thickScale,
        overlap: 0.68,
        roughness: 0.42,
        metallic: 0.76,
        colorFn: () => [0.14, 0.15, 0.20],
      });
    }
  };

  addFireEscapeDeck(2.42, -2.55, 0.45);
  addFireEscapeDeck(3.98, -2.75, -0.35);

  // Diagonal staircase steps linking lower deck (z=0.35, y=2.45) up to upper deck (z=-0.55, y=3.95)
  for (let st = 0; st < 7; st++) {
    const frac = (st + 0.5) / 7;
    addBoxBrushstrokes(builder, rng, {
      center: [-1.18, 2.52 + frac * 1.42, 0.28 - frac * 1.55],
      size: [0.46, 0.06, 0.16],
      step: 0.058 * s,
      aspect: 1.8,
      thickness: 0.005 * thickScale,
      overlap: 0.68,
      roughness: 0.42,
      metallic: 0.75,
      colorFn: () => [0.15, 0.16, 0.21],
    });
  }

  // 7. Right Wall Warm Sodium-Vapor Gooseneck Streetlamp (matches default key light [1.75, 4.65, 0.85])
  addBoxBrushstrokes(builder, rng, {
    center: [2.18, 4.78, 0.85],
    size: [0.85, 0.09, 0.09],
    step: 0.058 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.35,
    metallic: 0.75,
    flags: FLAG_NO_SHADOW_CAST,
    colorFn: () => [0.14, 0.15, 0.18],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [1.75, 4.66, 0.85],
    radius: 0.16,
    step: 0.036 * s,
    aspect: 1.5,
    thickness: 0.005 * thickScale,
    overlap: 0.72,
    roughness: 0.2,
    metallic: 0.0,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 3.6,
    colorFn: () => [1.0, 0.82, 0.48],
  });

  // 8. Dual Glowing Emissive Neon Signs
  // 8a. Left Wall Electric Cyan Sign around [-2.48, 1.98, -2.85]
  addBoxBrushstrokes(builder, rng, {
    center: [-2.52, 1.98, -2.85],
    size: [0.08, 1.32, 1.48],
    step: 0.066 * s,
    aspect: 1.7,
    thickness: 0.006 * thickScale,
    overlap: 0.68,
    roughness: 0.42,
    metallic: 0.45,
    colorFn: () => [0.06, 0.07, 0.11],
  });
  const cyanBars: Array<{ pos: [number, number, number]; size: [number, number, number] }> = [
    { pos: [-2.43, 2.54, -2.85], size: [0.06, 0.08, 1.32] },
    { pos: [-2.43, 1.42, -2.85], size: [0.06, 0.08, 1.32] },
    { pos: [-2.43, 1.98, -3.47], size: [0.06, 1.12, 0.08] },
    { pos: [-2.43, 1.98, -2.23], size: [0.06, 1.12, 0.08] },
    { pos: [-2.42, 2.18, -2.85], size: [0.06, 0.10, 0.88] },
    { pos: [-2.42, 1.82, -2.85], size: [0.06, 0.10, 0.72] },
    { pos: [-2.42, 1.98, -2.85], size: [0.06, 0.80, 0.10] },
  ];
  for (const bar of cyanBars) {
    addBoxBrushstrokes(builder, rng, {
      center: bar.pos,
      size: bar.size,
      step: 0.042 * s,
      aspect: 1.7,
      thickness: 0.005 * thickScale,
      overlap: 0.70,
      roughness: 0.15,
      metallic: 0.0,
      flags: FLAG_EMISSIVE,
      emissiveStrength: 3.9,
      colorFn: () => [0.08, 0.92, 1.0],
    });
  }

  // 8b. Right Wall Hot Magenta Neon Sign around [2.48, 2.52, -1.55]
  addBoxBrushstrokes(builder, rng, {
    center: [2.52, 2.52, -1.55],
    size: [0.08, 1.72, 0.96],
    step: 0.066 * s,
    aspect: 1.7,
    thickness: 0.006 * thickScale,
    overlap: 0.68,
    roughness: 0.42,
    metallic: 0.45,
    colorFn: () => [0.07, 0.05, 0.11],
  });
  const magentaBars: Array<{ pos: [number, number, number]; size: [number, number, number]; cyanAccent?: boolean }> = [
    { pos: [2.43, 3.28, -1.55], size: [0.06, 0.08, 0.82], cyanAccent: true },
    { pos: [2.43, 1.76, -1.55], size: [0.06, 0.08, 0.82], cyanAccent: true },
    { pos: [2.42, 2.92, -1.55], size: [0.06, 0.14, 0.56] },
    { pos: [2.42, 2.52, -1.55], size: [0.06, 0.14, 0.56] },
    { pos: [2.42, 2.12, -1.55], size: [0.06, 0.14, 0.56] },
    { pos: [2.42, 2.52, -1.78], size: [0.06, 0.92, 0.10] },
    { pos: [2.42, 2.52, -1.32], size: [0.06, 0.92, 0.10] },
  ];
  for (const bar of magentaBars) {
    addBoxBrushstrokes(builder, rng, {
      center: bar.pos,
      size: bar.size,
      step: 0.042 * s,
      aspect: 1.7,
      thickness: 0.005 * thickScale,
      overlap: 0.70,
      roughness: 0.15,
      metallic: 0.0,
      flags: FLAG_EMISSIVE,
      emissiveStrength: 4.1,
      colorFn: () => (bar.cyanAccent ? [0.12, 0.90, 1.0] : [1.0, 0.18, 0.56]),
    });
  }

  // 9. Foreground Focal Sculptures:
  // 9a. Concrete Stoop Pedestal under Hero Bust ([0.52, 0..0.44, 0.35])
  addBoxBrushstrokes(builder, rng, {
    center: [0.52, 0.22, 0.35],
    size: [1.06, 0.44, 1.06],
    step: 0.040 * s,
    aspect: 1.75,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.64,
    metallic: 0.05,
    colorFn: (_u, v) => {
      const edge = 0.86 + 0.16 * v;
      return [0.29 * edge, 0.29 * edge, 0.34 * edge];
    },
  });

  // 9b. Masked Hero Bust (Crimson/Indigo Suit Torso + Mask Head + Glossy Kinetic Ring)
  addCylinderBrushstrokes(builder, rng, {
    center: [0.52, 0.78, 0.35],
    radius: 0.30,
    height: 0.68,
    step: 0.022 * s,
    aspect: 1.8,
    thickness: 0.0045 * thickScale,
    overlap: 0.72,
    roughness: 0.34,
    metallic: 0.14,
    includeCaps: true,
    colorFn: (_u, v, px) => {
      const vPattern = Math.abs(px - 0.52) < 0.13 && v > 0.35;
      return vPattern ? [0.84, 0.13, 0.22] : [0.11, 0.13, 0.27];
    },
  });
  addSphereBrushstrokes(builder, rng, {
    center: [0.52, 1.33, 0.35],
    radius: 0.25,
    step: 0.017 * s,
    aspect: 1.9,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.22,
    metallic: 0.08,
    angleJitter: 0.12,
    colorVariance: 0.045,
    colorFn: (_u, v, px, py, pz) => {
      const isEyeArea = pz > 0.48 && py > 1.31 && py < 1.43 && Math.abs(px - 0.52) > 0.04 && Math.abs(px - 0.52) < 0.15;
      if (isEyeArea) return [0.95, 0.97, 1.0];
      const highlightShift = 0.04 * v;
      return [0.85 + highlightShift, 0.12 + highlightShift * 0.4, 0.21 + highlightShift * 0.3];
    },
  });

  // 9c. Glossy Cobalt-Teal Kinetic Torus beside the Stoop (unmistakable 3D-locked Ben-Day & Hatching target!)
  addBoxBrushstrokes(builder, rng, {
    center: [-0.46, 0.18, 0.15],
    size: [0.76, 0.36, 0.76],
    step: 0.038 * s,
    aspect: 1.7,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.58,
    metallic: 0.06,
    colorFn: (_u, v) => {
      const sShade = 0.85 + 0.15 * v;
      return [0.24 * sShade, 0.25 * sShade, 0.31 * sShade];
    },
  });
  addTorusBrushstrokes(builder, rng, {
    center: [-0.46, 0.92, 0.15],
    majorRadius: 0.42,
    minorRadius: 0.16,
    tiltX: 0.56,
    tiltZ: -0.34,
    step: 0.0175 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.14,
    metallic: 0.28,
    colorFn: (u, v) => {
      const shimmer = 0.05 * Math.sin(u * 12.56 + v * 6.28);
      return [0.06 + shimmer * 0.4, 0.56 + shimmer, 0.86 + shimmer * 0.5];
    },
  });

  // 10. Classic Brooklyn Vermilion Fire Hydrant near Left Curb ([-1.78, 0..0.78, 1.35])
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.78, 0.42, 1.35],
    radius: 0.14,
    height: 0.56,
    step: 0.024 * s,
    aspect: 1.7,
    thickness: 0.0045 * thickScale,
    overlap: 0.72,
    roughness: 0.24,
    metallic: 0.16,
    includeCaps: true,
    colorFn: () => [0.88, 0.16, 0.12],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-1.78, 0.72, 1.35],
    radius: 0.15,
    step: 0.022 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.20,
    metallic: 0.22,
    colorFn: () => [0.92, 0.20, 0.14],
  });

  // 11. Recessed Street Steam Grate ([-0.95, 0.035, -0.45]) + 56-puff Volumetric Steam Plume
  addBoxBrushstrokes(builder, rng, {
    center: [-0.95, 0.035, -0.45],
    size: [0.84, 0.07, 0.84],
    step: 0.038 * s,
    aspect: 1.7,
    thickness: 0.0045 * thickScale,
    overlap: 0.68,
    roughness: 0.36,
    metallic: 0.68,
    colorFn: (_u, _v, px, _py, pz) => {
      const slat = Math.abs(Math.sin((px + 0.95) * 28.0)) > 0.45 && Math.abs(pz + 0.45) < 0.32;
      return slat ? [0.05, 0.055, 0.07] : [0.16, 0.18, 0.23];
    },
  });

  const plumeCount = Math.round(78 * Math.sqrt(preset.scale));
  const plumeDensityScale = 1.15 / Math.sqrt(preset.scale);
  addVolumetricPlume(builder, rng, {
    baseCenter: [-0.95, 0.18, -0.45],
    height: 3.35,
    baseRadius: 0.24,
    topRadius: 0.85,
    count: plumeCount,
    densityScale: plumeDensityScale,
    color: [0.76, 0.86, 0.98],
  });
  // Secondary volumetric shaft mist drifting directly under the slatted fire escape
  addVolumetricPlume(builder, rng, {
    baseCenter: [-1.28, 0.75, -0.95],
    height: 2.45,
    baseRadius: 0.36,
    topRadius: 0.92,
    count: Math.round(42 * Math.sqrt(preset.scale)),
    densityScale: 0.92 / Math.sqrt(preset.scale),
    color: [0.70, 0.80, 0.96],
  });

  const gaussians = builder.build();
  return {
    gaussians,
    buildTimeMs: performance.now() - tStart,
    densityId,
  };
}
