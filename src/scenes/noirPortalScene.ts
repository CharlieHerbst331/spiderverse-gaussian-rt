import {
  FLAG_EMISSIVE,
  FLAG_NO_SHADOW_CAST,
  FLAG_PORTAL_RIM,
  FLAG_WORLD_B,
  GaussianBufferBuilder,
} from '../core/gaussian.ts';
import {
  addBoxBrushstrokes,
  addCylinderBrushstrokes,
  addOrganicPuddleBrushstrokes,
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
import { PORTAL_CENTER, PORTAL_RADIUS, PORTAL_ROT_RAD } from './portalScene.ts';

const COS_PORTAL = Math.cos(PORTAL_ROT_RAD);
const SIN_PORTAL = Math.sin(PORTAL_ROT_RAD);

export function hexPortalDist2D(qx: number, qy: number): number {
  const rx = qx * COS_PORTAL + qy * SIN_PORTAL;
  const ry = -qx * SIN_PORTAL + qy * COS_PORTAL;
  const ax = Math.abs(rx);
  const ay = Math.abs(ry);
  return Math.max(ax * 0.8660254 + ay * 0.5, ay);
}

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
 * Generates the World A Arcane archway stone wall with a strict hexagonal aperture cutout
 * around PORTAL_CENTER + PORTAL_RADIUS + margin so zero splats obstruct primary or
 * cross-portal light rays through the opening.
 */
function addArcanePortalArchWall(
  builder: GaussianBufferBuilder,
  rng: RngFn,
  step: number,
  thickScale: number
): void {
  const width = 8.4;
  const height = 4.4;
  const aspect = 1.8;
  const spacingU = step * Math.sqrt(aspect);
  const spacingV = step / Math.sqrt(aspect);
  const cols = Math.max(1, Math.ceil(width / spacingU));
  const rows = Math.max(1, Math.ceil(height / spacingV));
  const du = width / cols;
  const dv = height / rows;
  const sx = 0.72 * du;
  const sy = 0.72 * dv;
  const sz = Math.max(0.006, 0.009 * thickScale);
  const wallZ = PORTAL_CENTER[2] - 0.03;
  const apertureRadius = PORTAL_RADIUS + 0.14;

  for (let row = 0; row < rows; row++) {
    const stagger = (row & 1) * 0.5 * du;
    const py = ((row + 0.5) / rows) * height;
    for (let col = 0; col < cols; col++) {
      const px = (((col + 0.5) / cols) * width + stagger) % width - 0.5 * width;
      const hx = px - PORTAL_CENTER[0];
      const hy = py - PORTAL_CENTER[1];
      const hd = hexPortalDist2D(hx, hy);
      if (hd <= apertureRadius) continue;

      const jx = (rng() - 0.5) * 0.1 * du;
      const jy = (rng() - 0.5) * 0.1 * dv;
      const x = px + jx;
      const y = py + jy;

      const nearHexTrim = hd < apertureRadius + 0.14;
      const course = Math.floor(y * 3.0);
      const block = Math.floor(x * 1.8);
      const mortar = Math.abs(y * 3.0 - Math.round(y * 3.0)) < 0.05 || Math.abs(x * 1.8 - Math.round(x * 1.8)) < 0.04;
      const inBrassTrim = y < 0.24 || Math.abs(y - 3.62) < 0.07 || nearHexTrim;

      let r = 0.085;
      let g = 0.135;
      let b = 0.155;
      if (inBrassTrim) {
        r = 0.62;
        g = 0.44;
        b = 0.16;
      } else if (mortar) {
        r = 0.045;
        g = 0.065;
        b = 0.080;
      } else {
        const tone = ((course * 7 + block * 13) & 7) * 0.009;
        const emeraldVein = Math.abs(Math.sin(x * 1.3 + y * 0.9)) > 0.93 ? 0.12 : 0.0;
        r = 0.088 + tone * 0.8 + (y < 1.2 ? 0.025 : 0.0);
        g = 0.155 + tone * 1.1 + emeraldVein;
        b = 0.185 + tone * 1.2 + emeraldVein * 0.7;
      }

      const theta = 0.08 * Math.sin(x * 1.5 + y * 1.2) + (rng() - 0.5) * 0.16;
      const cT = Math.cos(theta);
      const sT = Math.sin(theta);
      const valShift = 0.96 + rng() * 0.08;
      builder.addFromBasis(
        x,
        y,
        wallZ,
        0.99,
        sx,
        sy,
        sz,
        cT,
        sT,
        0,
        -sT,
        cT,
        0,
        0,
        0,
        1,
        Math.min(1, r * valShift),
        Math.min(1, g * valShift),
        Math.min(1, b * valShift),
        inBrassTrim ? 0.28 : 0.68,
        inBrassTrim ? 0.62 : 0.08,
        0,
        (rng() * 255) | 0,
        0
      );
    }
  }
}

/**
 * Scene 7 (GPU sceneId 6u): "Noir Rift — Arcane Piltover <-> 1933 Spider-Noir Cross-Portal Light Transport"
 * Designed so World B's directional skylight/searchlight physically travels through the hexagonal portal aperture,
 * casting razor-sharp Venetian-blind slat shadows & selective Spider-Noir/Arcane stylization directly across World A!
 */
export function buildNoirPortalScene(densityId: DensityPresetId = '60k'): BuiltScene {
  const tStart = performance.now();
  const preset = DENSITY_PRESETS[densityId];
  const s = 1.10 / Math.sqrt(preset.scale);
  const thickScale = Math.max(0.62, s);
  const rng = createRng(2026606);

  const builder = new GaussianBufferBuilder(Math.round(78000 * preset.scale));

  // =========================================================================
  // DIMENSION A: RICH ARCANE PILTOVER GALLERY (z >= -0.85, NO FLAG_WORLD_B)
  // Warm gilded brass, deep emerald marble, terracotta accents & slate flagstones
  // =========================================================================

  // 1. Piltover Ornate Slate & Brass Flagstone Gallery Floor (z in [-0.85, +4.55])
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.0, 1.85],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 8.6,
    height: 5.4,
    step: 0.095 * s,
    aspect: 1.82,
    thickness: 0.008 * thickScale,
    overlap: 0.70,
    roughness: 0.42,
    metallic: 0.14,
    swirlStrength: 0.09,
    colorFn: (_u, _v, px, _py, pz) => {
      const distRelic = Math.hypot(px - 0.42, pz - 0.95);
      const distPortal = Math.hypot(px, pz + 0.85);
      if (
        Math.abs(distRelic - 0.78) < 0.055 ||
        Math.abs(distRelic - 1.32) < 0.050 ||
        Math.abs(distPortal - 1.75) < 0.055
      ) {
        return [0.78, 0.56, 0.18];
      }
      const tileX = Math.floor(px * 1.5);
      const tileZ = Math.floor(pz * 1.5);
      const seam =
        Math.abs(px * 1.5 - Math.round(px * 1.5)) < 0.045 ||
        Math.abs(pz * 1.5 - Math.round(pz * 1.5)) < 0.045;
      if (seam) {
        return [0.042, 0.055, 0.068];
      }
      const checker = (tileX + tileZ) & 1;
      const grain = ((tileX * 19 + tileZ * 23) & 7) * 0.010;
      if (checker === 0) {
        return [0.105 + grain, 0.215 + grain, 0.228 + grain];
      }
      return [0.245 + grain, 0.165 + grain * 0.8, 0.112 + grain * 0.6];
    },
  });

  // Organic Rain-Slicked Stone Mirror Puddle on the Left Courtyard (keeps Right/Center Beam Landing Zone 100% Matte!)
  // So World B's Noir Venetian slats, cross-hatching, Ben-Day dots & style-bleed show razor-sharp across the right floor & column,
  // while the left curved puddle mirrors the glowing hexagonal rift!
  addOrganicPuddleBrushstrokes(builder, rng, {
    lobes: [
      { x: -1.38, z: 1.02, rx: 0.66, rz: 0.92, rot: 0.24 },
      { x: -1.08, z: -0.04, rx: 0.54, rz: 0.78, rot: -0.26 },
      { x: -1.74, z: 0.28, rx: 0.46, rz: 0.58, rot: 0.16 },
    ],
    y: 0.012,
    dampY: 0.0085,
    step: 0.084 * s,
    thickness: 0.004 * thickScale,
    warpAmp: 0.17,
    warpFreq: 2.75,
    phase: 0.6,
    waterColor: [0.055, 0.105, 0.125],
    dampColor: [0.068, 0.088, 0.102],
    clampBounds: { minX: -2.6, maxX: -0.28, minZ: -0.8, maxZ: 2.3 },
  });

  // Angled Carved Stone Step / Basalt Relief Dais in the Right-Foreground Cross-Portal Beam Zone ([1.42, 0..0.38, 1.38])
  // Faces both the portal AND the camera at 45 deg so Venetian slats & selective style transform wrap visibly over 3D steps!
  addBoxBrushstrokes(builder, rng, {
    center: [1.45, 0.18, 1.42],
    size: [1.15, 0.36, 0.92],
    step: 0.052 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.72,
    roughness: 0.48,
    metallic: 0.16,
    colorFn: (_u, v) => (v > 0.84 ? [0.74, 0.52, 0.18] : [0.11, 0.25, 0.26]),
  });

  // 2. Arcane Carved Stone Portal Archway Wall with strict hexagonal cutout
  addArcanePortalArchWall(builder, rng, 0.105 * s, thickScale);

  // Enclosed Piltover Side Gallery Walls (x = +-3.95, z in [-0.85, +4.4])
  for (const side of [-1, 1] as const) {
    addPlaneBrushstrokes(builder, rng, {
      center: [side * 3.95, 2.2, 1.8],
      uDir: [0, 0, side < 0 ? 1 : -1],
      vDir: [0, 1, 0],
      width: 5.3,
      height: 4.4,
      step: 0.125 * s,
      aspect: 1.85,
      thickness: 0.009 * thickScale,
      overlap: 0.68,
      roughness: 0.72,
      metallic: 0.12,
      swirlStrength: 0.06,
      colorFn: (_u, _v, _px, py, pz) => {
        if (py < 0.25 || Math.abs(py - 1.35) < 0.06 || py > 4.0) {
          return [0.58, 0.42, 0.16];
        }
        const panel = Math.abs(Math.sin(pz * 1.8)) > 0.72 && py > 1.5 && py < 3.7;
        return panel ? [0.10, 0.22, 0.25] : [0.12, 0.16, 0.19];
      },
    });
  }

  // 3. Fluted Left & Right Arcane Columns + Piltover Lantern Sconce
  for (const [cx, cz] of [
    [-2.42, 0.55],
    [2.26, 0.58],
  ] as const) {
    addCylinderBrushstrokes(builder, rng, {
      center: [cx, 2.15, cz],
      radius: 0.28,
      height: 4.3,
      step: 0.068 * s,
      aspect: 1.85,
      thickness: 0.006 * thickScale,
      overlap: 0.70,
      roughness: 0.52,
      metallic: 0.22,
      includeCaps: true,
      colorFn: (u, _v, _px, py) => {
        if (py < 0.42 || Math.abs(py - 1.25) < 0.07 || py > 3.88) {
          return [0.68, 0.48, 0.18];
        }
        const flute = 0.028 * Math.sin(u * Math.PI * 16);
        return [0.13 + flute, 0.26 + flute * 1.2, 0.27 + flute * 1.2];
      },
    });
  }

  // Left Warm Amber Sconce Lantern on Left Column
  addBoxBrushstrokes(builder, rng, {
    center: [-2.06, 2.15, 0.85],
    size: [0.16, 0.18, 0.22],
    step: 0.036 * s,
    aspect: 1.65,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.28,
    metallic: 0.78,
    colorFn: () => [0.62, 0.44, 0.16],
  });
  addSphereBrushstrokes(builder, rng, {
    center: [-1.96, 2.18, 0.96],
    radius: 0.13,
    step: 0.028 * s,
    aspect: 1.65,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.14,
    metallic: 0.05,
    flags: FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 2.1,
    colorFn: () => [1.0, 0.74, 0.32],
  });

  // 4. Right Foreground Ornate Terracotta & Emerald Urn on Marble Stand
  addCylinderBrushstrokes(builder, rng, {
    center: [2.05, 0.36, 2.02],
    radius: 0.22,
    height: 0.72,
    step: 0.048 * s,
    aspect: 1.75,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.56,
    metallic: 0.18,
    includeCaps: true,
    colorFn: (_u, v) => (v > 0.85 || v < 0.15 ? [0.66, 0.46, 0.16] : [0.12, 0.16, 0.20]),
  });
  addSphereBrushstrokes(builder, rng, {
    center: [2.05, 0.92, 2.02],
    radius: 0.20,
    step: 0.038 * s,
    aspect: 1.70,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.36,
    metallic: 0.12,
    colorFn: (_u, v) => (Math.abs(v - 0.52) < 0.12 ? [0.76, 0.54, 0.18] : [0.74, 0.28, 0.14]),
  });

  // 5. HERO RELIC SCULPTURE DIRECTLY INSIDE THE DIAGONAL PORTAL BEAM:
  // Emerald-Slate Plinth + Burnished Brass Astrolabe Rings + Vivid Selective Ruby Gem ([0.42, 0..1.48, 0.95])
  // Half bathed in cross-portal Noir Venetian slat shadows, half in warm Arcane glow!
  addBoxBrushstrokes(builder, rng, {
    center: [0.42, 0.39, 0.95],
    size: [0.46, 0.78, 0.46],
    step: 0.042 * s,
    aspect: 1.75,
    thickness: 0.005 * thickScale,
    overlap: 0.72,
    roughness: 0.48,
    metallic: 0.22,
    colorFn: (_u, v) => {
      if (v > 0.86 || v < 0.12) return [0.74, 0.52, 0.18];
      return [0.10, 0.28, 0.30];
    },
  });
  addCylinderBrushstrokes(builder, rng, {
    center: [0.42, 0.86, 0.95],
    radius: 0.18,
    height: 0.16,
    step: 0.036 * s,
    aspect: 1.75,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.26,
    metallic: 0.82,
    includeCaps: true,
    colorFn: () => [0.78, 0.58, 0.20],
  });
  addTorusBrushstrokes(builder, rng, {
    center: [0.42, 1.18, 0.95],
    majorRadius: 0.28,
    minorRadius: 0.036,
    tiltX: 0.65,
    tiltZ: -0.45,
    step: 0.022 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.74,
    roughness: 0.22,
    metallic: 0.84,
    colorFn: () => [0.85, 0.64, 0.22],
  });
  addTorusBrushstrokes(builder, rng, {
    center: [0.42, 1.18, 0.95],
    majorRadius: 0.21,
    minorRadius: 0.028,
    tiltX: -0.52,
    tiltZ: 0.78,
    step: 0.022 * s,
    aspect: 1.85,
    thickness: 0.004 * thickScale,
    overlap: 0.74,
    roughness: 0.24,
    metallic: 0.82,
    colorFn: () => [0.14, 0.72, 0.60],
  });
  // Crimson Core Gem inside the Astrolabe — high chroma survives Noir B&W conversion!
  addSphereBrushstrokes(builder, rng, {
    center: [0.42, 1.18, 0.95],
    radius: 0.135,
    step: 0.024 * s,
    aspect: 1.65,
    thickness: 0.004 * thickScale,
    overlap: 0.74,
    roughness: 0.14,
    metallic: 0.16,
    colorFn: (_u, v) => [0.96, 0.08 + 0.08 * v, 0.14],
  });

  // 6. Sparse Foreground Dust Plumes right along the Cross-Portal Beam Trajectory in World A
  // Low density so surfaces remain crystal-crisp while catching diagonal Noir Venetian god-rays!
  for (const [vx, vy, vz, rad] of [
    [-0.12, 1.38, -0.15, 0.36],
    [0.25, 1.15, 0.42, 0.42],
    [0.62, 0.92, 1.12, 0.45],
  ] as const) {
    addVolumetricPlume(builder, rng, {
      baseCenter: [vx, Math.max(0.25, vy - 0.55), vz],
      height: 1.35,
      baseRadius: rad * 0.75,
      topRadius: rad * 1.15,
      count: Math.round(22 * Math.sqrt(preset.scale)),
      densityScale: 0.46 / Math.sqrt(preset.scale),
      color: [0.78, 0.82, 0.88],
    });
  }

  // =========================================================================
  // SHARED PORTAL PERIMETER FRAME & ORBITING RIFT SHARDS (FLAG_PORTAL_RIM)
  // =========================================================================
  const cosR = COS_PORTAL;
  const sinR = SIN_PORTAL;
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
      i % 3 === 0 ? [0.96, 0.96, 1.0] : i % 3 === 1 ? [1.0, 0.10, 0.18] : [0.98, 0.74, 0.24];
    addOrientedStripBar(
      builder,
      rng,
      va,
      vb,
      0.032,
      0.036 * s,
      thickScale,
      0.16,
      0.22,
      col,
      FLAG_PORTAL_RIM | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
      1.35
    );
  }
  for (let i = 0; i < 16; i++) {
    const theta = (i / 16) * Math.PI * 2 + 0.22;
    const rad = PORTAL_RADIUS * (1.07 + 0.12 * ((i * 5) % 3) * 0.5);
    const px = PORTAL_CENTER[0] + Math.cos(theta) * rad;
    const py = Math.max(0.28, PORTAL_CENTER[1] + Math.sin(theta) * rad);
    const pz = PORTAL_CENTER[2] + (i % 2 === 0 ? 0.14 : -0.14);
    const isGlitch = i % 3 !== 0;
    const gCol: [number, number, number] =
      i % 3 === 1 ? [0.96, 0.97, 1.0] : i % 3 === 2 ? [1.0, 0.08, 0.16] : [0.12, 0.14, 0.18];
    addBoxBrushstrokes(builder, rng, {
      center: [px, py, pz],
      size: isGlitch ? [0.08, 0.15, 0.07] : [0.15, 0.12, 0.13],
      step: 0.034 * s,
      aspect: 1.75,
      thickness: 0.004 * thickScale,
      overlap: 0.70,
      roughness: isGlitch ? 0.18 : 0.75,
      metallic: isGlitch ? 0.15 : 0.22,
      flags: isGlitch
        ? FLAG_PORTAL_RIM | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST
        : FLAG_PORTAL_RIM | FLAG_NO_SHADOW_CAST,
      emissiveStrength: isGlitch ? 1.95 : 0,
      colorFn: () => gCol,
    });
  }

  // =========================================================================
  // DIMENSION B: 1933 SPIDER-NOIR MANHATTAN ROOFTOP & SKYLIGHT LOUVERS
  // Strictly positioned at z <= -1.20 and EVERY primitive tagged FLAG_WORLD_B!
  // Overhead steel Venetian louvers sit at z ~ -2.25 along L_B=[-0.85,3.15,-3.55]
  // ray cone -> slice clean graphic shadow stripes across World A!
  // =========================================================================

  // 1. Wide 1933 Rain-Slick Noir Tar & Slate Rooftop Deck (z in [-5.6, -1.22])
  addPlaneBrushstrokes(builder, rng, {
    center: [0.0, 0.22, -3.41],
    uDir: [1, 0, 0],
    vDir: [0, 0, -1],
    width: 11.2,
    height: 4.38,
    step: 0.105 * s,
    aspect: 1.9,
    thickness: 0.008 * thickScale,
    overlap: 0.68,
    roughness: 0.34,
    metallic: 0.22,
    flags: FLAG_WORLD_B,
    swirlStrength: 0.06,
    colorFn: (_u, _v, px, _py, pz) => {
      if (pz > -1.48) return [0.96, 0.08, 0.16];
      const slatX = Math.floor(px * 1.4);
      const slatZ = Math.floor(pz * 1.4);
      const val = 0.22 + ((slatX * 7 + slatZ * 13) & 3) * 0.045;
      return [val, val * 1.01, val * 1.05];
    },
  });

  // 2. Overhead Steel Fire-Escape / Venetian Skylight Truss (z in [-2.60, -1.85], y in [2.25, 2.95])
  // Casts razor-sharp alternating light & ink bars directly through the portal onto World A!
  for (let i = 0; i < 5; i++) {
    const lz = -2.56 + i * 0.20;
    const ly = 2.74 - i * 0.12;
    addBoxBrushstrokes(builder, rng, {
      center: [-0.42, ly, lz],
      size: [1.95, 0.048, 0.068],
      step: 0.036 * s,
      aspect: 1.9,
      thickness: 0.006 * thickScale,
      overlap: 0.72,
      roughness: 0.45,
      metallic: 0.55,
      flags: FLAG_WORLD_B,
      colorFn: () => [0.16, 0.17, 0.20],
    });
  }
  // Supporting cast-iron pergola side rails & left anchor post
  for (const rx of [-1.36, 0.52]) {
    addOrientedStripBar(
      builder,
      rng,
      [rx, 2.72, -2.62],
      [rx, 2.08, -1.78],
      0.042,
      0.044 * s,
      thickScale,
      0.42,
      0.62,
      [0.24, 0.25, 0.28],
      FLAG_WORLD_B
    );
  }
  addBoxBrushstrokes(builder, rng, {
    center: [-1.42, 1.52, -2.58],
    size: [0.16, 2.6, 0.16],
    step: 0.052 * s,
    aspect: 1.8,
    thickness: 0.006 * thickScale,
    overlap: 0.70,
    roughness: 0.55,
    metallic: 0.48,
    flags: FLAG_WORLD_B,
    colorFn: () => [0.22, 0.23, 0.26],
  });

  // 3. 1933 Spider-Noir Wooden Rooftop Water Tower (left midground, catches crisp moonlight rims)
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.26, 1.58, -3.72],
    radius: 0.42,
    height: 0.94,
    step: 0.044 * s,
    aspect: 1.8,
    thickness: 0.005 * thickScale,
    overlap: 0.70,
    roughness: 0.66,
    metallic: 0.08,
    flags: FLAG_WORLD_B,
    includeCaps: true,
    colorFn: (_u, v) => {
      const hoop = Math.abs(v - 0.24) < 0.045 || Math.abs(v - 0.76) < 0.045;
      return hoop ? [0.10, 0.10, 0.12] : [0.54, 0.52, 0.48];
    },
  });
  for (const lx of [-1.50, -1.02]) {
    for (const lz of [-3.96, -3.48]) {
      addOrientedStripBar(
        builder,
        rng,
        [lx, 0.22, lz],
        [-1.26 + (lx + 1.26) * 0.75, 1.14, -3.72 + (lz + 3.72) * 0.75],
        0.04,
        0.046 * s,
        thickScale,
        0.4,
        0.65,
        [0.24, 0.25, 0.28],
        FLAG_WORLD_B
      );
    }
  }
  addCylinderBrushstrokes(builder, rng, {
    center: [-1.26, 2.18, -3.72],
    radius: 0.30,
    height: 0.26,
    step: 0.046 * s,
    aspect: 1.7,
    thickness: 0.004 * thickScale,
    overlap: 0.70,
    roughness: 0.58,
    metallic: 0.12,
    flags: FLAG_WORLD_B,
    includeCaps: true,
    colorFn: () => [0.36, 0.37, 0.40],
  });

  // 4. Vivid Selective Crimson Noir Vertical Neon Blade Sign & Searchlight Beacon Ring
  addBoxBrushstrokes(builder, rng, {
    center: [0.68, 1.78, -3.45],
    size: [0.22, 1.32, 0.14],
    step: 0.036 * s,
    aspect: 1.75,
    thickness: 0.004 * thickScale,
    overlap: 0.72,
    roughness: 0.18,
    metallic: 0.22,
    flags: FLAG_WORLD_B | FLAG_EMISSIVE | FLAG_NO_SHADOW_CAST,
    emissiveStrength: 1.15,
    colorFn: (_u, v) => {
      const band = Math.sin(v * 22.0) > -0.35;
      return band ? [0.98, 0.03, 0.07] : [0.16, 0.16, 0.18];
    },
  });
  addBoxBrushstrokes(builder, rng, {
    center: [1.22, 1.35, -3.98],
    size: [0.76, 2.4, 0.72],
    step: 0.068 * s,
    aspect: 1.8,
    thickness: 0.006 * thickScale,
    overlap: 0.70,
    roughness: 0.62,
    metallic: 0.12,
    flags: FLAG_WORLD_B,
    colorFn: (_u, v) => (v > 0.85 ? [0.46, 0.48, 0.52] : [0.20, 0.21, 0.24]),
  });

  // 5. 1933 Art Deco Noir Manhattan Skyline Towers (stark B&W + bright window grids)
  const noirTowers: Array<{
    cx: number;
    cy: number;
    cz: number;
    w: number;
    h: number;
    d: number;
    stone: number;
  }> = [
    { cx: -3.2, cy: 2.8, cz: -5.8, w: 1.9, h: 6.4, d: 1.5, stone: 0.17 },
    { cx: -0.9, cy: 3.7, cz: -6.9, w: 2.1, h: 7.6, d: 1.6, stone: 0.21 },
    { cx: 1.65, cy: 3.1, cz: -5.4, w: 1.85, h: 6.4, d: 1.5, stone: 0.18 },
    { cx: 3.65, cy: 2.9, cz: -6.2, w: 1.95, h: 6.0, d: 1.5, stone: 0.15 },
    { cx: 0.38, cy: 4.6, cz: -8.6, w: 2.6, h: 8.8, d: 1.8, stone: 0.23 },
  ];
  for (const tw of noirTowers) {
    addBoxBrushstrokes(builder, rng, {
      center: [tw.cx, tw.cy, tw.cz],
      size: [tw.w, tw.h, tw.d],
      step: 0.14 * s,
      aspect: 1.85,
      thickness: 0.008 * thickScale,
      overlap: 0.68,
      roughness: 0.42,
      metallic: 0.18,
      flags: FLAG_WORLD_B,
      colorFn: (_u, _v, px, py) => {
        const winX = Math.abs(Math.sin(px * 4.8)) > 0.56;
        const winY = Math.abs(Math.sin(py * 3.8)) > 0.54;
        if (winX && winY && py > 0.8) {
          const lit = ((Math.floor(px * 3.1) + Math.floor(py * 2.7)) % 5) < 2;
          if (lit) return [0.94, 0.95, 0.98];
        }
        return [tw.stone, tw.stone * 1.01, tw.stone * 1.05];
      },
    });
  }

  // Dramatic Backlit Noir Alley Rooftop Steam Plume inside Dimension B
  addVolumetricPlume(builder, rng, {
    baseCenter: [-0.25, 0.65, -3.10],
    height: 2.35,
    baseRadius: 0.34,
    topRadius: 0.86,
    count: Math.round(42 * Math.sqrt(preset.scale)),
    densityScale: 0.72 / Math.sqrt(preset.scale),
    color: [0.84, 0.86, 0.92],
    extraFlags: FLAG_WORLD_B,
  });

  const gaussians = builder.build();
  return {
    gaussians,
    buildTimeMs: performance.now() - tStart,
    densityId,
  };
}
