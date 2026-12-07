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
  addVolumetricPlume,
  createRng,
  type RngFn,
} from './brushstrokeGenerator.ts';
import {
  DENSITY_PRESETS,
  type BuiltScene,
  type DensityPresetId,
} from './gate1ValidationScene.ts';

/**
 * Adds a thin oriented 3D bar/cable between endpoints A and B using two orthogonal strips
 * so hanging utility wires, lamp goosenecks, and pipes catch highlights cleanly from all angles.
 */
function addOrientedBar(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  a: [number, number, number],
  b: [number, number, number],
  radius: number,
  step: number,
  thickScale: number,
  roughness: number,
  metallic: number,
  color: [number, number, number],
  flags = 0,
  emissiveStrength = 0
): void {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const dz = b[2] - a[2];
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-4) return;
  const ux = dx / len;
  const uy = dy / len;
  const uz = dz / len;

  // Orthonormal transverse vector
  const refX = Math.abs(uy) < 0.9 ? 0 : 1;
  const refY = Math.abs(uy) < 0.9 ? 1 : 0;
  const refZ = 0;
  let px = uy * refZ - uz * refY;
  let py = uz * refX - ux * refZ;
  let pz = ux * refY - uy * refX;
  const pLen = Math.hypot(px, py, pz);
  px /= pLen;
  py /= pLen;
  pz /= pLen;

  const qx = uy * pz - uz * py;
  const qy = uz * px - ux * pz;
  const qz = ux * py - uy * px;

  const mid: [number, number, number] = [
    0.5 * (a[0] + b[0]),
    0.5 * (a[1] + b[1]),
    0.5 * (a[2] + b[2]),
  ];

  for (const dir of [
    [px, py, pz],
    [qx, qy, qz],
  ] as const) {
    addPlaneBrushstrokes(builder, rng, {
      center: mid,
      uDir: [ux, uy, uz],
      vDir: [dir[0], dir[1], dir[2]],
      width: len,
      height: radius * 2,
      step,
      aspect: 2.1,
      thickness: Math.max(0.003, radius * 0.45 * thickScale),
      overlap: 0.72,
      roughness,
      metallic,
      flags,
      emissiveStrength,
      colorVariance: 0.03,
      swirlStrength: 0.04,
      colorFn: () => color,
    });
  }
}

/**
 * Scene 4: "2 AM Midnight Backstreet"
 * Low-key moody rainy Shinjuku/Chinatown noodle alley with deep chiaroscuro contrast,
 * overhanging corrugated awning, shoji glow, hanging chochin paper lanterns, retro vending
 * machine, sagging utility wires, oil drums, and dark mirror rain puddles.
 */
export function buildMidnightAlleyScene(densityId: DensityPresetId = '60k'): BuiltScene {
  const tStart = performance.now();
  const preset = DENSITY_PRESETS[densityId];
  const s = 1.06 / Math.sqrt(preset.scale);
  const thickScale = Math.max(0.60, s);
  const rng = createRng(2026303);

  const builder = new GaussianBufferBuilder(Math.round(72000 * preset.scale));

  // 1. Dark Wet Basalt Cobblestone Street (x in [-2.4, 2.4], z in [-7.5, 4.5])
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.0, -1.5],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 4.8,
    height: 12.0,
    step: 0.086 * s,
    aspect: 1.9,
    thickness: 0.007 * thickScale,
    overlap: 0.68,
    roughness: 0.28,
    metallic: 0.16,
    swirlStrength: 0.08,
    colorFn: (_u, _v, px, _py, pz) => {
      const rowZ = Math.floor(pz * 3.8);
      const colX = Math.floor(px * 4.4 + (rowZ & 1) * 0.5);
      const mortarZ = Math.abs(pz * 3.8 - Math.round(pz * 3.8)) < 0.08;
      const mortarX = Math.abs(px * 4.4 + (rowZ & 1) * 0.5 - Math.round(px * 4.4 + (rowZ & 1) * 0.5)) < 0.08;
      if (mortarZ || mortarX) {
        return [0.022, 0.026, 0.042];
      }
      const varStone = ((rowZ * 17 + colX * 31) & 7) * 0.005;
      return [0.038 + varStone, 0.042 + varStone, 0.068 + varStone * 1.25];
    },
  });

  // Two glossy dark rainwater puddle sheets capturing lanterns, shoji, and vending machine
  for (const pud of [
    { cx: -0.22, cz: -1.15, w: 2.05, h: 3.9, stepMul: 0.92 },
    { cx: 0.42, cz: -3.95, w: 1.75, h: 2.9, stepMul: 1.0 },
  ]) {
    addPlaneBrushstrokes(builder, rng, {
      center: [pud.cx, 0.012, pud.cz],
      uDir: [1, 0, 0],
      vDir: [0, 0, -1],
      width: pud.w,
      height: pud.h,
      step: 0.082 * pud.stepMul * s,
      aspect: 1.85,
      thickness: 0.004 * thickScale,
      overlap: 0.72,
      opacity: 0.96,
      roughness: 0.035,
      metallic: 0.52,
      flags: FLAG_REFLECTIVE,
      swirlStrength: 0.03,
      colorFn: (_u, _v, px, _py, pz) => {
        const rip = 0.008 * Math.sin(px * 10.0 + pz * 8.0);
        return [0.032 + rip, 0.044 + rip, 0.084 + rip * 1.2];
      },
    });
  }

  // Side Stone Curbs & Cast-Iron Manhole + Steam Grate
  for (const [cx, sign] of [
    [-2.06, -1],
    [2.06, 1],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [cx, 0.08, -1.5],
      size: [0.64, 0.16, 12.0],
      step: 0.088 * s,
      aspect: 1.85,
      thickness: 0.007 * thickScale,
      overlap: 0.68,
      roughness: 0.72,
      metallic: 0.06,
      colorFn: (_u, _v, px, _py, pz) => {
        const seam = Math.abs(pz * 0.9 - Math.round(pz * 0.9)) < 0.045;
        const tone = seam ? 0.55 : 1.0;
        const n = 0.012 * Math.sin(px * 6.0 + pz * 3.5);
        const shift = sign < 0 ? 0.94 : 1.05;
        return [(0.068 + n) * tone, (0.074 + n) * tone, (0.098 + n) * tone * shift];
      },
    });
  }
  addBoxBrushstrokes(builder, rng, {
    center: [-1.05, 0.025, -1.35],
    size: [0.76, 0.05, 0.76],
    step: 0.038 * s,
    aspect: 1.75,
    thickness: 0.004 * thickScale,
    overlap: 0.68,
    roughness: 0.42,
    metallic: 0.68,
    colorFn: (_u, _v, px, _py, pz) => {
      const slat = Math.abs(Math.sin((px + 1.05) * 26.0)) > 0.45 && Math.abs(pz + 1.35) < 0.28;
      return slat ? [0.025, 0.028, 0.038] : [0.085, 0.092, 0.125];
    },
  });

  // 2. Left Wall: Charred Timber & Dark Weathered Brick Facade (x = -2.38)
  addPlaneBrushstrokes(builder, rng, {
    center: [-2.38, 2.7, -1.5],
    uDir: [0, 0, 1],
    vDir: [0, 1, 0],
    width: 12.0,
    height: 5.4,
    step: 0.086 * s,
    aspect: 1.95,
    thickness: 0.009 * thickScale,
    overlap: 0.68,
    roughness: 0.80,
    metallic: 0.04,
    swirlStrength: 0.08,
    colorFn: (_u, v, _px, py, pz) => {
      // Lower charred wood plank paneling below y = 2.2 in front of noodle shop
      if (py < 2.25 && pz > -4.0 && pz < 0.2) {
        const plank = ((Math.floor(pz * 5.0) * 19 + Math.floor(py * 2.0)) & 5) * 0.008;
        return [0.075 + plank, 0.062 + plank * 0.8, 0.068 + plank];
      }
      const course = Math.floor(py * 4.0);
      const brick = Math.floor(pz * 2.1 + (course & 1) * 0.5);
      const tone = ((course * 13 + brick * 17) & 5) * 0.009;
      const grad = 0.72 + 0.30 * (1 - v);
      return [(0.088 + tone) * grad, (0.092 + tone) * grad, (0.128 + tone * 1.2) * grad];
    },
  });

  // Left Noodle Bar Recessed Warm Shoji Window ([-2.31, 1.52, -1.78])
  addBoxBrushstrokes(builder, rng, {
    center: [-2.31, 1.52, -1.78],
    size: [0.08, 1.02, 1.88],
    step: 0.044 * s,
    aspect: 1.6,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.35,
    metallic: 0.05,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.75,
    colorFn: (_u, v, _px, py, pz) => {
      const mullionsV = Math.abs(Math.sin((pz + 1.78) * 9.8)) > 0.90;
      const mullionsH = Math.abs(Math.sin((py - 1.52) * 9.8)) > 0.90;
      if (mullionsV || mullionsH) {
        return [0.08, 0.05, 0.03];
      }
      const warmGrad = 0.76 + 0.24 * (1 - v);
      return [0.96 * warmGrad, 0.56 * warmGrad, 0.18 * warmGrad];
    },
  });
  // Counter shelf + 3 wooden ramen counter stools outside window
  addBoxBrushstrokes(builder, rng, {
    center: [-2.12, 0.96, -1.78],
    size: [0.34, 0.07, 1.98],
    step: 0.044 * s,
    aspect: 1.9,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.58,
    metallic: 0.05,
    colorFn: () => [0.16, 0.10, 0.07],
  });
  for (const sz of [-2.38, -1.78, -1.18]) {
    addCylinderBrushstrokes(builder, rng, {
      center: [-1.84, 0.30, sz],
      radius: 0.042,
      height: 0.58,
      step: 0.036 * s,
      aspect: 1.7,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: 0.52,
      metallic: 0.45,
      includeCaps: false,
      colorFn: () => [0.10, 0.11, 0.14],
    });
    addCylinderBrushstrokes(builder, rng, {
      center: [-1.84, 0.61, sz],
      radius: 0.165,
      height: 0.06,
      step: 0.034 * s,
      aspect: 1.6,
      thickness: 0.004 * thickScale,
      overlap: 0.72,
      roughness: 0.48,
      metallic: 0.08,
      includeCaps: true,
      colorFn: () => [0.22, 0.13, 0.08],
    });
  }

  // Overhanging Sloped Corrugated Metal Awning over Noodle Shop (y = 2.48 -> 2.18)
  addPlaneBrushstrokes(builder, rng, {
    center: [-1.82, 2.34, -1.78],
    uDir: [0, 0, 1],
    vDir: [0.955, -0.296, 0],
    width: 2.38,
    height: 1.16,
    step: 0.048 * s,
    aspect: 1.95,
    thickness: 0.006 * thickScale,
    overlap: 0.70,
    roughness: 0.44,
    metallic: 0.62,
    swirlStrength: 0.04,
    colorFn: (_u, _v, px, _py, pz) => {
      const rib = 0.024 * Math.sin(pz * 36.0);
      const rust = Math.abs(Math.sin(px * 3.1 + pz * 2.4)) > 0.8 ? [0.06, 0.03, 0.015] : [0, 0, 0];
      return [0.10 + rib + rust[0], 0.11 + rib + rust[1], 0.14 + rib + rust[2]];
    },
  });
  // Dark underside awning fascia + 3 Hanging Indigo Noren Curtains
  for (const nz of [-2.35, -1.78, -1.21]) {
    addBoxBrushstrokes(builder, rng, {
      center: [-1.36, 1.96, nz],
      size: [0.035, 0.56, 0.48],
      step: 0.040 * s,
      aspect: 1.75,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: 0.85,
      metallic: 0.02,
      colorFn: (_u, v, _px, _py, pz) => {
        const ring = Math.hypot((pz - nz) * 4.2, (v - 0.52) * 3.8);
        if (ring > 0.34 && ring < 0.50) {
          return [0.68, 0.65, 0.58];
        }
        return [0.06, 0.09, 0.22];
      },
    });
  }

  // Left Wall Pipe, AC Condenser Box & Stacked Wooden Sake Crates
  addCylinderBrushstrokes(builder, rng, {
    center: [-2.28, 2.7, -0.08],
    radius: 0.055,
    height: 5.2,
    step: 0.050 * s,
    aspect: 1.8,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.34,
    metallic: 0.72,
    includeCaps: false,
    colorFn: () => [0.10, 0.11, 0.14],
  });
  addBoxBrushstrokes(builder, rng, {
    center: [-2.12, 2.95, -3.55],
    size: [0.46, 0.54, 0.72],
    step: 0.048 * s,
    aspect: 1.7,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.48,
    metallic: 0.52,
    colorFn: (_u, _v, _px, py, pz) => {
      const grille = Math.hypot(py - 2.95, pz + 3.55) < 0.20 ? 0.45 : 1.0;
      return [0.14 * grille, 0.15 * grille, 0.18 * grille];
    },
  });
  for (const [cx, cy, cz, rot] of [
    [-1.84, 0.34, -3.35, 0],
    [-1.80, 0.68, -3.32, 0.3],
    [-1.86, 0.34, -3.88, 0.2],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [cx, cy, cz],
      size: [0.38, 0.34, 0.42 + rot * 0.05],
      step: 0.042 * s,
      aspect: 1.8,
      thickness: 0.004 * thickScale,
      overlap: 0.68,
      roughness: 0.76,
      metallic: 0.04,
      colorFn: (_u, _v, _px, py) => {
        const slat = Math.abs(Math.sin(py * 24.0)) > 0.85 ? 0.55 : 1.0;
        return [0.18 * slat, 0.13 * slat, 0.09 * slat];
      },
    });
  }

  // 3. Right Wall: Dark Weathered Slate-Brick Facade (x = +2.38)
  addPlaneBrushstrokes(builder, rng, {
    center: [2.38, 2.7, -1.5],
    uDir: [0, 0, -1],
    vDir: [0, 1, 0],
    width: 12.0,
    height: 5.4,
    step: 0.086 * s,
    aspect: 1.95,
    thickness: 0.009 * thickScale,
    overlap: 0.68,
    roughness: 0.78,
    metallic: 0.04,
    swirlStrength: 0.08,
    colorFn: (_u, v, _px, py, pz) => {
      const course = Math.floor(py * 4.0);
      const brick = Math.floor(pz * 2.1 + (course & 1) * 0.5);
      const tone = ((course * 11 + brick * 23) & 5) * 0.009;
      const grad = 0.72 + 0.28 * (1 - v);
      return [(0.082 + tone) * grad, (0.092 + tone) * grad, (0.138 + tone * 1.15) * grad];
    },
  });
  // One dim upper warm window + dark shuttered upper window
  addBoxBrushstrokes(builder, rng, {
    center: [2.32, 3.65, -3.85],
    size: [0.08, 0.92, 0.88],
    step: 0.054 * s,
    aspect: 1.6,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.35,
    metallic: 0.08,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 0.72,
    colorFn: () => [0.85, 0.52, 0.22],
  });

  // Illuminated Retro Japanese Drink Vending Machine on Right Curb ([1.98, 0.96, -0.45])
  addBoxBrushstrokes(builder, rng, {
    center: [2.00, 0.96, -0.45],
    size: [0.56, 1.62, 0.86],
    step: 0.046 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.34,
    metallic: 0.56,
    colorFn: () => [0.11, 0.13, 0.17],
  });
  addBoxBrushstrokes(builder, rng, {
    center: [1.70, 1.14, -0.45],
    size: [0.06, 0.98, 0.72],
    step: 0.036 * s,
    aspect: 1.6,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.18,
    metallic: 0.10,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.55,
    colorFn: (_u, v, _px, _py, pz) => {
      if (Math.abs(Math.sin(v * Math.PI * 3.0)) > 0.92) {
        return [0.08, 0.10, 0.14];
      }
      const stripe = Math.floor((pz + 0.81) * 9.0) % 3;
      if (v > 0.72) return [0.72, 0.88, 0.96];
      if (stripe === 0) return [0.12, 0.82, 0.92];
      if (stripe === 1) return [0.92, 0.34, 0.22];
      return [0.78, 0.84, 0.92];
    },
  });

  // Steel Dumpster & 2 Ribbed Oil Drums along Right Alley Wall
  addBoxBrushstrokes(builder, rng, {
    center: [1.86, 0.56, -2.75],
    size: [0.72, 0.82, 1.18],
    step: 0.052 * s,
    aspect: 1.85,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.52,
    metallic: 0.58,
    colorFn: (_u, _v, _px, py) => {
      const rib = py > 0.92 ? 0.65 : 1.0;
      return [0.08 * rib, 0.13 * rib, 0.12 * rib];
    },
  });
  for (const dz of [-3.75, -4.38]) {
    addCylinderBrushstrokes(builder, rng, {
      center: [1.88, 0.52, dz],
      radius: 0.24,
      height: 0.76,
      step: 0.040 * s,
      aspect: 1.8,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: 0.42,
      metallic: 0.64,
      includeCaps: true,
      colorFn: (_u, v) => {
        const hoop = Math.abs(v - 0.33) < 0.05 || Math.abs(v - 0.66) < 0.05 ? 0.55 : 1.0;
        return [0.13 * hoop, 0.15 * hoop, 0.20 * hoop];
      },
    });
  }

  // Projecting Kanji/Arcade Blade Sign on Right Building ([1.94, 2.75, -1.95])
  addBoxBrushstrokes(builder, rng, {
    center: [1.94, 2.75, -1.95],
    size: [0.46, 1.18, 0.11],
    step: 0.042 * s,
    aspect: 1.65,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.26,
    metallic: 0.22,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.9,
    colorFn: (_u, v, px, _py, _pz) => {
      const border = Math.abs(px - 1.94) > 0.19 || v < 0.06 || v > 0.94;
      if (border) return [0.06, 0.07, 0.09];
      const glyph = ((Math.floor(v * 7.0) + Math.floor((px - 1.7) * 8.0)) & 1) === 0;
      return glyph ? [0.06, 0.88, 0.96] : [0.98, 0.24, 0.28];
    },
  });

  // Iron Vertical Wall Ladder on Right Wall (z = -4.95) & Overhead Pipe Bridge (y = 4.18, z = -3.45)
  for (const lz of [-5.18, -4.72]) {
    addCylinderBrushstrokes(builder, rng, {
      center: [2.25, 2.65, lz],
      radius: 0.028,
      height: 4.5,
      step: 0.045 * s,
      aspect: 1.8,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: 0.36,
      metallic: 0.80,
      includeCaps: false,
      colorFn: () => [0.10, 0.11, 0.14],
    });
  }
  for (let r = 0; r < 9; r++) {
    addOrientedBar(
      builder,
      rng,
      [2.25, 0.75 + r * 0.48, -5.18],
      [2.25, 0.75 + r * 0.48, -4.72],
      0.020,
      0.044 * s,
      thickScale,
      0.36,
      0.80,
      [0.11, 0.12, 0.15]
    );
  }
  addOrientedBar(
    builder,
    rng,
    [-2.38, 4.18, -3.45],
    [2.38, 4.18, -3.45],
    0.09,
    0.056 * s,
    thickScale,
    0.34,
    0.78,
    [0.10, 0.11, 0.14]
  );
  addOrientedBar(
    builder,
    rng,
    [-2.38, 3.88, -3.55],
    [2.38, 3.88, -3.55],
    0.055,
    0.056 * s,
    thickScale,
    0.36,
    0.76,
    [0.09, 0.10, 0.13]
  );

  // 4. Open Elevated Concrete Subway Overpass Arch + Steel Parapet + Housed Rail Signal (z = -6.95)
  for (const px of [-1.88, 1.88]) {
    addBoxBrushstrokes(builder, rng, {
      center: [px, 1.65, -7.15],
      size: [1.15, 3.3, 0.75],
      step: 0.088 * s,
      aspect: 1.9,
      thickness: 0.008 * thickScale,
      overlap: 0.68,
      roughness: 0.80,
      metallic: 0.05,
      colorFn: (_u, v, _px, py) => {
        const stripe = (Math.floor(py * 2.5) & 1) * 0.008;
        return [(0.052 + stripe) * (0.75 + 0.25 * v), 0.058 + stripe, 0.092 + stripe];
      },
    });
  }
  // Upper Overhead Concrete Bridge Girder + Darker Steel Parapet & Truss Ribs (open center arch to night sky!)
  addBoxBrushstrokes(builder, rng, {
    center: [0.0, 3.65, -6.95],
    size: [4.9, 0.92, 0.65],
    step: 0.082 * s,
    aspect: 1.9,
    thickness: 0.007 * thickScale,
    overlap: 0.68,
    roughness: 0.74,
    metallic: 0.14,
    colorFn: (_u, v, px) => {
      const panel = Math.abs(Math.sin(px * 3.1)) > 0.92 ? 0.65 : 1.0;
      return [0.068 * panel, (0.072 + 0.01 * v) * panel, 0.105 * panel];
    },
  });
  addBoxBrushstrokes(builder, rng, {
    center: [0.0, 4.28, -6.78],
    size: [4.9, 0.34, 0.18],
    step: 0.078 * s,
    aspect: 1.9,
    thickness: 0.006 * thickScale,
    overlap: 0.68,
    roughness: 0.45,
    metallic: 0.65,
    colorFn: () => [0.052, 0.058, 0.082],
  });
  for (const rx of [-1.2, 0.0, 1.2]) {
    addBoxBrushstrokes(builder, rng, {
      center: [rx, 3.65, -6.58],
      size: [0.16, 0.92, 0.14],
      step: 0.064 * s,
      aspect: 1.85,
      thickness: 0.005 * thickScale,
      overlap: 0.68,
      roughness: 0.42,
      metallic: 0.70,
      colorFn: () => [0.048, 0.052, 0.076],
    });
  }
  // Housed Dark-Steel Subway Signal Box + Twin Recessed Cyan/Crimson Aspect Lamps
  addBoxBrushstrokes(builder, rng, {
    center: [-1.22, 3.05, -6.62],
    size: [0.22, 0.36, 0.22],
    step: 0.040 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.38,
    metallic: 0.75,
    colorFn: () => [0.045, 0.050, 0.068],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-1.22, 3.13, -6.50],
    radius: 0.055,
    step: 0.022 * s,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.15,
    metallic: 0.1,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.5,
    colorFn: () => [0.08, 0.85, 0.95],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-1.22, 2.97, -6.50],
    radius: 0.055,
    step: 0.022 * s,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.15,
    metallic: 0.1,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.4,
    colorFn: () => [0.98, 0.20, 0.24],
  });

  // 5. Cast-Iron Gooseneck Streetlamp (Left, Bulb near Key Light [-1.45, 3.85, -0.55])
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.98, 2.05, -0.55],
    radius: 0.048,
    height: 3.9,
    step: 0.046 * s,
    aspect: 1.8,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.30,
    metallic: 0.82,
    includeCaps: true,
    colorFn: () => [0.08, 0.09, 0.12],
  });
  addOrientedBar(
    builder,
    rng,
    [-1.98, 3.92, -0.55],
    [-1.48, 4.02, -0.55],
    0.036,
    0.042 * s,
    thickScale,
    0.30,
    0.82,
    [0.08, 0.09, 0.12]
  );
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.46, 3.94, -0.55],
    radius: 0.14,
    height: 0.09,
    step: 0.030 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.25,
    metallic: 0.82,
    includeCaps: true,
    colorFn: () => [0.07, 0.08, 0.11],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-1.46, 3.85, -0.55],
    radius: 0.09,
    step: 0.028 * s,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.12,
    metallic: 0.05,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.4,
    colorFn: () => [1.0, 0.68, 0.30],
  });

  // 6. Five Glowing Vermilion-Amber Chochin Paper Lanterns + 3 Overhead Power Cables
  const lanternCoords: Array<[number, number, number]> = [
    [-1.12, 3.22, -1.05],
    [-0.48, 3.12, -1.68],
    [0.18, 3.16, -2.32],
    [0.82, 3.28, -2.96],
    [1.42, 3.44, -3.58],
  ];
  for (const lc of lanternCoords) {
    addCylinderBrushstrokes(builder, rng, {
      center: lc,
      radius: 0.145,
      height: 0.34,
      step: 0.030 * s,
      aspect: 1.65,
      thickness: 0.004 * thickScale,
      overlap: 0.72,
      roughness: 0.38,
      metallic: 0.02,
      flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
      emissiveStrength: 2.1,
      includeCaps: true,
      colorFn: (_u, v) => {
        if (v < 0.10 || v > 0.90) return [0.05, 0.04, 0.05];
        const rib = Math.abs(Math.sin(v * Math.PI * 5.0)) > 0.92 ? 0.55 : 1.0;
        return [0.98 * rib, 0.36 * rib, 0.12 * rib];
      },
    });
  }
  addOrientedBar(
    builder,
    rng,
    [-2.05, 3.48, -0.45],
    [2.05, 3.65, -4.15],
    0.014,
    0.052 * s,
    thickScale,
    0.6,
    0.2,
    [0.04, 0.045, 0.06]
  );
  addOrientedBar(
    builder,
    rng,
    [-2.35, 3.85, -1.35],
    [2.35, 3.55, -2.55],
    0.015,
    0.052 * s,
    thickScale,
    0.6,
    0.2,
    [0.04, 0.045, 0.06]
  );
  addOrientedBar(
    builder,
    rng,
    [-2.35, 4.05, -4.45],
    [2.35, 3.92, -5.25],
    0.015,
    0.052 * s,
    thickScale,
    0.6,
    0.2,
    [0.04, 0.045, 0.06]
  );

  // 7. Subtle Low-Key Volumetric Steam Plume rising gently from Street Grate
  addVolumetricPlume(builder, rng, {
    baseCenter: [-1.05, 0.14, -1.35],
    height: 2.65,
    baseRadius: 0.20,
    topRadius: 0.68,
    count: Math.round(42 * Math.sqrt(preset.scale)),
    densityScale: 0.68 / Math.sqrt(preset.scale),
    color: [0.42, 0.48, 0.66],
  });

  const gaussians = builder.build();
  return {
    gaussians,
    buildTimeMs: performance.now() - tStart,
    densityId,
  };
}
