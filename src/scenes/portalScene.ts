import {
  FLAG_EMISSIVE,
  FLAG_NO_SHADOW_CAST,
  FLAG_PORTAL_RIM,
  FLAG_REFLECTIVE,
  FLAG_WORLD_B,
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
  type RngFn,
} from './brushstrokeGenerator.ts';
import {
  DENSITY_PRESETS,
  type BuiltScene,
  type DensityPresetId,
} from './gate1ValidationScene.ts';

// Shared portal geometric constants matched identically in WGSL & CUDA shaders
export const PORTAL_CENTER: [number, number, number] = [0.0, 1.72, -0.85];
export const PORTAL_RADIUS = 1.44;
export const PORTAL_ROT_RAD = 0.17453292; // 10 deg CCW in XY

function addOrientedStripBar(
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
      colorVariance: 0.035,
      swirlStrength: 0.04,
      colorFn: () => color,
    });
  }
}

/**
 * Scene 5: "Multiverse Portal — Arcane Piltover/Zaun -> Into the Spider-Verse"
 * True ray-traced hexagonal dimensional rift floating at [0, 1.72, -0.85].
 * - Dimension A (Arcane Oil, outside portal): Dark slate stone terrace with brass inlay rings,
 *   wet floor puddle, gothic columns & vaulted rear hall, glowing emerald Hextech crystal & Piltover lantern.
 * - Dimension B (Spider-Verse Electric Comic, inside portal): Tilted Alchemax Super-Collider rings,
 *   Brooklyn rooftop with wooden water tower, cyan/magenta skyscrapers, billboard & steel crane.
 */
export function buildPortalScene(densityId: DensityPresetId = '60k'): BuiltScene {
  const tStart = performance.now();
  const preset = DENSITY_PRESETS[densityId];
  const s = 1.12 / Math.sqrt(preset.scale);
  const thickScale = Math.max(0.62, s);
  const rng = createRng(2026404);

  const builder = new GaussianBufferBuilder(Math.round(74000 * preset.scale));

  // =========================================================================
  // DIMENSION A: ARCANE PILTOVER / ZAUN STONE TERRACE (No FLAG_WORLD_B)
  // =========================================================================

  // 1. Dark Oil-Painted Slate Flagstone Terrace Floor + Inlaid Brass Conduit Rings
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.0, 0.3],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 8.8,
    height: 9.0,
    step: 0.105 * s,
    aspect: 1.85,
    thickness: 0.008 * thickScale,
    overlap: 0.68,
    roughness: 0.38,
    metallic: 0.14,
    swirlStrength: 0.10,
    colorFn: (_u, _v, px, _py, pz) => {
      const distPortalZ = Math.hypot(px, pz + 0.85);
      // Inlaid burnished brass ceremonial rings around the portal nexus
      if (Math.abs(distPortalZ - 1.92) < 0.06 || Math.abs(distPortalZ - 2.65) < 0.05) {
        return [0.58, 0.42, 0.16];
      }
      const tileX = Math.floor(px * 1.4);
      const tileZ = Math.floor(pz * 1.4);
      const seam =
        Math.abs(px * 1.4 - Math.round(px * 1.4)) < 0.04 ||
        Math.abs(pz * 1.4 - Math.round(pz * 1.4)) < 0.04;
      if (seam) {
        return [0.036, 0.048, 0.058];
      }
      const grain = ((tileX * 13 + tileZ * 29) & 7) * 0.008;
      return [0.072 + grain, 0.098 + grain * 1.1, 0.118 + grain * 1.15];
    },
  });

  // Prominent Reflective Rain-Slicked Stone Puddle Directly in Front of the Portal
  // Reflects BOTH the hexagonal rift rim AND the Spider-Verse Super-Collider/skyline through the portal!
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.013, 1.55],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 4.1,
    height: 3.7,
    step: 0.095 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    opacity: 0.96,
    roughness: 0.035,
    metallic: 0.56,
    flags: FLAG_REFLECTIVE,
    swirlStrength: 0.03,
    colorFn: (_u, _v, px, _py, pz) => {
      const shimmer = 0.008 * Math.sin(px * 8.0 - pz * 6.5);
      return [0.038 + shimmer, 0.068 + shimmer * 1.1, 0.088 + shimmer * 1.2];
    },
  });

  // 2. Arcane Gothic Vaulted Stone Back Wall (z = -3.75) & Brass Astrolabe Frame
  // Visible outside the hexagon perimeter; rays entering the hex switch to Dimension B!
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 2.55, -3.75],
    uDir: [1, 0, 0],
    vDir: [0, 1, 0],
    width: 8.8,
    height: 5.1,
    step: 0.115 * s,
    aspect: 1.9,
    thickness: 0.010 * thickScale,
    overlap: 0.68,
    roughness: 0.76,
    metallic: 0.08,
    swirlStrength: 0.08,
    colorFn: (_u, v, px, py) => {
      // Gothic arched dimly lit leaded workshop lancet panes on upper flanks
      const inLeftArch = Math.abs(px + 2.45) < 0.48 && py > 1.85 && py < 4.15;
      const inRightArch = Math.abs(px - 2.45) < 0.48 && py > 1.85 && py < 4.15;
      if (inLeftArch || inRightArch) {
        const mullion =
          Math.abs(Math.sin(py * 9.0)) > 0.88 || Math.abs(Math.sin(px * 12.0)) > 0.9;
        return mullion ? [0.05, 0.06, 0.07] : [0.07, 0.20, 0.24];
      }
      const course = Math.floor(py * 2.8);
      const tone = ((course * 11 + Math.floor(px * 1.9) * 19) & 5) * 0.009;
      return [(0.075 + tone) * (0.75 + 0.25 * v), 0.105 + tone, 0.125 + tone * 1.1];
    },
  });

  // Flanking Carved Stone Columns with Burnished Brass Collars + Vertical Copper Pipes
  for (const [cx, cz] of [
    [-2.95, -0.55],
    [2.95, -0.55],
    [-2.95, -2.85],
    [2.95, -2.85],
  ] as const) {
    addBoxBrushstrokes(builder, rng, {
      center: [cx, 2.35, cz],
      size: [0.64, 4.7, 0.64],
      step: 0.082 * s,
      aspect: 1.85,
      thickness: 0.007 * thickScale,
      overlap: 0.68,
      roughness: 0.68,
      metallic: 0.12,
      colorFn: (_u, _v, _px, py) => {
        // Warm brass decorative band collars at plinth, waist, and capital
        if (py < 0.45 || Math.abs(py - 2.15) < 0.09 || py > 4.25) {
          return [0.48, 0.35, 0.14];
        }
        return [0.085, 0.112, 0.132];
      },
    });
  }
  // Copper steam conduits running beside columns
  for (const px of [-2.48, 2.48]) {
    addCylinderBrushstrokes(builder, rng, {
      center: [px, 2.35, -0.75],
      radius: 0.058,
      height: 4.5,
      step: 0.058 * s,
      aspect: 1.8,
      thickness: 0.005 * thickScale,
      overlap: 0.70,
      roughness: 0.28,
      metallic: 0.82,
      includeCaps: false,
      colorFn: () => [0.54, 0.34, 0.16],
    });
  }
  // Overhead vaulted stone/brass arch beams framing the top of the Arcane chamber
  addOrientedStripBar(
    builder,
    rng,
    [-3.1, 4.45, -0.55],
    [3.1, 4.45, -0.55],
    0.16,
    0.082 * s,
    thickScale,
    0.45,
    0.42,
    [0.14, 0.16, 0.18]
  );
  addOrientedStripBar(
    builder,
    rng,
    [-3.1, 4.35, -2.85],
    [3.1, 4.35, -2.85],
    0.14,
    0.088 * s,
    thickScale,
    0.45,
    0.42,
    [0.12, 0.14, 0.16]
  );

  // 3. Foreground Arcane Props: Left Hextech Emerald Crystal Pedestal + Right Piltover Brass Lantern
  addBoxBrushstrokes(builder, rng, {
    center: [-2.05, 0.56, 0.42],
    size: [0.54, 1.12, 0.54],
    step: 0.052 * s,
    aspect: 1.75,
    thickness: 0.005 * thickScale,
    overlap: 0.68,
    roughness: 0.54,
    metallic: 0.24,
    colorFn: (_u, _v, _px, py) => (py > 0.96 || py < 0.16 ? [0.54, 0.38, 0.16] : [0.09, 0.12, 0.14]),
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-2.05, 1.38, 0.42],
    radius: 0.20,
    step: 0.032 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.12,
    metallic: 0.1,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.35,
    colorFn: (_u, v) => [0.08 + 0.12 * v, 0.94, 0.76 + 0.16 * (1 - v)],
  });

  // Right Piltover Brass Lantern Stand (casts warm amber-gold contrast across floor)
  addCylinderBrushstrokes(builder, rng, {
    center: [2.08, 0.88, 0.62],
    radius: 0.06,
    height: 1.76,
    step: 0.044 * s,
    aspect: 1.8,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.30,
    metallic: 0.78,
    includeCaps: true,
    colorFn: () => [0.42, 0.30, 0.13],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [2.08, 1.88, 0.62],
    radius: 0.14,
    step: 0.030 * s,
    aspect: 1.65,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.15,
    metallic: 0.05,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.25,
    colorFn: () => [1.0, 0.74, 0.34],
  });

  // Two Low Carved Stone Terrace Bollards (subtle foreground depth occlusion)
  for (const bx of [-1.92, 1.92]) {
    addCylinderBrushstrokes(builder, rng, {
      center: [bx, 0.32, 1.75],
      radius: 0.16,
      height: 0.64,
      step: 0.044 * s,
      aspect: 1.75,
      thickness: 0.005 * thickScale,
      overlap: 0.70,
      roughness: 0.64,
      metallic: 0.18,
      includeCaps: true,
      colorFn: (_u, v) => (v > 0.82 ? [0.46, 0.34, 0.15] : [0.09, 0.11, 0.13]),
    });
  }

  // Subtle Arcane Hextech Emerald Ground Mist
  addVolumetricPlume(builder, rng, {
    baseCenter: [-2.15, 0.18, 0.25],
    height: 1.85,
    baseRadius: 0.28,
    topRadius: 0.72,
    count: Math.round(34 * Math.sqrt(preset.scale)),
    densityScale: 0.65 / Math.sqrt(preset.scale),
    color: [0.16, 0.76, 0.64],
  });

  // =========================================================================
  // SHARED PORTAL PERIMETER FRAME & ORBITING SHARDS (FLAG_PORTAL_RIM)
  // Visible from BOTH dimensions so physical rift frame has crisp 3D parallax!
  // =========================================================================
  const cosR = Math.cos(PORTAL_ROT_RAD);
  const sinR = Math.sin(PORTAL_ROT_RAD);
  // 6 regular hexagon vertices rotated by PORTAL_ROT_RAD so flat top/bottom edges match hexPortalDist SDF
  const circumR = PORTAL_RADIUS / Math.cos(Math.PI / 6);
  const hexVerts: Array<[number, number, number]> = [];
  for (let i = 0; i < 6; i++) {
    const ang = (i * Math.PI) / 3;
    const lx = circumR * Math.cos(ang);
    const ly = circumR * Math.sin(ang);
    const rx = lx * cosR - ly * sinR;
    const ry = lx * sinR + ly * cosR;
    hexVerts.push([PORTAL_CENTER[0] + rx, PORTAL_CENTER[1] + ry, PORTAL_CENTER[2]]);
  }
  for (let i = 0; i < 6; i++) {
    const va = hexVerts[i];
    const vb = hexVerts[(i + 1) % 6];
    const col: [number, number, number] =
      i % 3 === 0 ? [0.10, 0.94, 1.0] : i % 3 === 1 ? [1.0, 0.22, 0.62] : [0.98, 0.78, 0.24];
    addOrientedStripBar(
      builder,
      rng,
      va,
      vb,
      0.028,
      0.036 * s,
      thickScale,
      0.16,
      0.20,
      col,
      FLAG_PORTAL_RIM | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
      1.45
    );
  }
  // Orbiting floating concrete rubble & glowing energy glitch shards around perimeter
  for (let i = 0; i < 16; i++) {
    const theta = (i / 16) * Math.PI * 2 + 0.19;
    const rad = PORTAL_RADIUS * (1.07 + 0.14 * ((i * 7) % 3) * 0.5);
    const px = PORTAL_CENTER[0] + Math.cos(theta) * rad;
    const py = Math.max(0.28, PORTAL_CENTER[1] + Math.sin(theta) * rad);
    const pz = PORTAL_CENTER[2] + (i % 2 === 0 ? 0.14 : -0.14);
    const isGlitch = i % 3 !== 0;
    const gCol: [number, number, number] =
      i % 3 === 1 ? [0.06, 0.94, 1.0] : i % 3 === 2 ? [1.0, 0.18, 0.62] : [0.12, 0.14, 0.18];
    addBoxBrushstrokes(builder, rng, {
      center: [px, py, pz],
      size: isGlitch ? [0.08, 0.15, 0.07] : [0.15, 0.12, 0.13],
      step: 0.034 * s,
      aspect: 1.75,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: isGlitch ? 0.18 : 0.75,
      metallic: isGlitch ? 0.15 : 0.22,
      flags: isGlitch ? FLAG_PORTAL_RIM | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST : FLAG_PORTAL_RIM | FLAG_NO_SHADOW_CAST,
      emissiveStrength: isGlitch ? 2.1 : 0,
      colorFn: () => gCol,
    });
  }

  // =========================================================================
  // DIMENSION B: INTO THE SPIDER-VERSE BROOKLYN SKYLINE & SUPER-COLLIDER
  // Strictly positioned at z <= -1.20 and EVERY primitive tagged FLAG_WORLD_B!
  // =========================================================================

  // 1. Wide Comic Brooklyn Rooftop Deck (z in [-5.3, -1.22], x in [-5.6, 5.6])
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.28, -3.26],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 11.2,
    height: 4.08,
    step: 0.11 * s,
    aspect: 1.9,
    thickness: 0.008 * thickScale,
    overlap: 0.68,
    roughness: 0.42,
    metallic: 0.12,
    flags: FLAG_WORLD_B,
    swirlStrength: 0.08,
    colorFn: (_u, _v, px, _py, pz) => {
      const distRing = Math.hypot(px - 0.18, pz + 2.75);
      if (Math.abs(distRing - 1.15) < 0.08) {
        return [0.06, 0.92, 1.0];
      }
      if (pz > -1.45) {
        return [0.98, 0.20, 0.60];
      }
      const slab = ((Math.floor(px * 1.5) + Math.floor(pz * 1.5)) & 3) * 0.015;
      return [0.16 + slab, 0.15 + slab, 0.34 + slab * 1.2];
    },
  });

  // 2. Iconic Alchemax Super-Collider Tilted Concentric Rings & Glowing Core ([0.34, 1.95, -2.75])
  addSphereBrushstrokes(builder, rng, {
    center: [0.34, 1.95, -2.75],
    radius: 0.30,
    step: 0.032 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.10,
    metallic: 0.1,
    flags: FLAG_WORLD_B | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.6,
    colorFn: (_u, v) => [0.98, 0.56 + 0.38 * v, 0.92],
  });
  addTorusBrushstrokes(builder, rng, {
    center: [0.34, 1.95, -2.75],
    majorRadius: 0.72,
    minorRadius: 0.095,
    tiltX: 0.78,
    tiltZ: -0.46,
    step: 0.026 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.16,
    metallic: 0.35,
    flags: FLAG_WORLD_B | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.0,
    colorFn: (u) => {
      const band = Math.sin(u * 12.56) > 0 ? 1.0 : 0.65;
      return [0.06 * band, 0.90 * band, 1.0 * band];
    },
  });
  addTorusBrushstrokes(builder, rng, {
    center: [0.34, 1.95, -2.75],
    majorRadius: 1.06,
    minorRadius: 0.085,
    tiltX: -0.62,
    tiltZ: 0.58,
    step: 0.028 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.18,
    metallic: 0.42,
    flags: FLAG_WORLD_B | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.85,
    colorFn: (u) => {
      const pulse = 0.75 + 0.25 * Math.cos(u * 18.85);
      return [1.0 * pulse, 0.18 * pulse, 0.64 * pulse];
    },
  });

  // 3. Classic Brooklyn Wooden Rooftop Water Tower ([-1.38, 0.3..2.65, -3.65])
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.38, 1.62, -3.65],
    radius: 0.42,
    height: 0.96,
    step: 0.044 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.64,
    metallic: 0.08,
    flags: FLAG_WORLD_B,
    includeCaps: true,
    colorFn: (_u, v) => {
      const band = Math.abs(v - 0.22) < 0.04 || Math.abs(v - 0.76) < 0.04;
      return band ? [0.08, 0.09, 0.16] : [0.56, 0.32, 0.18];
    },
  });
  for (const lx of [-1.62, -1.14]) {
    for (const lz of [-3.89, -3.41]) {
      addOrientedStripBar(
        builder,
        rng,
        [lx, 0.28, lz],
        [-1.38 + (lx + 1.38) * 0.75, 1.18, -3.65 + (lz + 3.65) * 0.75],
        0.04,
        0.046 * s,
        thickScale,
        0.4,
        0.7,
        [0.12, 0.14, 0.26],
        FLAG_WORLD_B
      );
    }
  }
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.38, 2.22, -3.65],
    radius: 0.32,
    height: 0.26,
    step: 0.046 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.56,
    metallic: 0.12,
    flags: FLAG_WORLD_B,
    includeCaps: true,
    colorFn: () => [0.22, 0.24, 0.46],
  });

  // 4. Spider-Verse Brooklyn / Times Square Skyline Towers + Glowing Comic Windows & Billboard
  const towers: Array<{
    cx: number;
    cy: number;
    cz: number;
    w: number;
    h: number;
    d: number;
    tint: [number, number, number];
    winCol: [number, number, number];
  }> = [
    { cx: -3.2, cy: 2.8, cz: -5.6, w: 1.9, h: 6.2, d: 1.5, tint: [0.16, 0.14, 0.42], winCol: [0.14, 0.92, 1.0] },
    { cx: -0.9, cy: 3.6, cz: -6.8, w: 2.1, h: 7.4, d: 1.6, tint: [0.20, 0.12, 0.46], winCol: [1.0, 0.88, 0.32] },
    { cx: 1.65, cy: 3.1, cz: -5.2, w: 1.85, h: 6.4, d: 1.5, tint: [0.14, 0.18, 0.48], winCol: [1.0, 0.24, 0.66] },
    { cx: 3.65, cy: 2.9, cz: -6.2, w: 1.95, h: 6.0, d: 1.5, tint: [0.18, 0.14, 0.38], winCol: [0.16, 0.95, 0.86] },
    { cx: 0.42, cy: 4.5, cz: -8.6, w: 2.6, h: 8.6, d: 1.8, tint: [0.22, 0.14, 0.50], winCol: [0.98, 0.78, 0.24] },
  ];
  for (const tw of towers) {
    addBoxBrushstrokes(builder, rng, {
      center: [tw.cx, tw.cy, tw.cz],
      size: [tw.w, tw.h, tw.d],
      step: 0.14 * s,
      aspect: 1.85,
      thickness: 0.008 * thickScale,
      overlap: 0.68,
      roughness: 0.32,
      metallic: 0.24,
      flags: FLAG_WORLD_B,
      colorFn: (_u, _v, px, py) => {
        const winX = Math.abs(Math.sin(px * 4.8)) > 0.55;
        const winY = Math.abs(Math.sin(py * 3.8)) > 0.52;
        if (winX && winY && py > 0.8) {
          const lit = ((Math.floor(px * 3.1) + Math.floor(py * 2.7)) % 5) < 3;
          if (lit) return tw.winCol;
        }
        return tw.tint;
      },
    });
  }
  // Glowing Hot-Magenta/Cyan Comic Billboard mounted facing portal on Tower 3
  addBoxBrushstrokes(builder, rng, {
    center: [1.28, 2.38, -4.35],
    size: [1.18, 0.74, 0.12],
    step: 0.048 * s,
    aspect: 1.65,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.2,
    metallic: 0.1,
    flags: FLAG_WORLD_B | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.85,
    colorFn: (_u, v, px) => {
      const diag = Math.sin((px - 1.28) * 6.0 + v * 5.0) > 0;
      return diag ? [1.0, 0.20, 0.62] : [0.06, 0.94, 1.0];
    },
  });
  // Angled Steel Crane Girder crossing high inside Dimension B for dynamic comic diagonal silhouette
  addOrientedStripBar(
    builder,
    rng,
    [-3.1, 3.85, -3.55],
    [0.85, 3.15, -3.55],
    0.08,
    0.068 * s,
    thickScale,
    0.35,
    0.72,
    [0.14, 0.18, 0.36],
    FLAG_WORLD_B
  );

  // Volumetric Backlit Spider-Verse Collider Mist strictly inside Dimension B
  addVolumetricPlume(builder, rng, {
    baseCenter: [-0.35, 0.85, -3.05],
    height: 2.35,
    baseRadius: 0.34,
    topRadius: 0.88,
    count: Math.round(44 * Math.sqrt(preset.scale)),
    densityScale: 0.78 / Math.sqrt(preset.scale),
    color: [0.88, 0.45, 0.98],
    extraFlags: FLAG_WORLD_B,
  });

  const gaussians = builder.build();
  return {
    gaussians,
    buildTimeMs: performance.now() - tStart,
    densityId,
  };
}
