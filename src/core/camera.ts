export type SceneId = 'alley' | 'midnight' | 'portal' | 'noirportal' | 'sponza' | 'courtyard' | 'ply';
export type CameraControlMode = 'orbit' | 'walk';

export interface CameraPreset {
  name: string;
  target: [number, number, number];
  distance: number;
  azimuth: number;
  elevation: number;
  fovDeg: number;
}

export interface WalkCameraPreset {
  name: string;
  pos: [number, number, number];
  yaw: number;
  pitch: number;
  fovDeg: number;
}

export const SCENE_CAMERA_PRESETS: Record<SceneId, CameraPreset[]> = {
  alley: [
    {
      name: 'Alley Hero',
      target: [-0.15, 1.25, -0.65],
      distance: 4.95,
      azimuth: 0.22,
      elevation: 0.14,
      fovDeg: 48,
    },
    {
      name: '3D Lock Close-Up',
      target: [0.32, 1.12, 0.18],
      distance: 2.15,
      azimuth: 0.35,
      elevation: 0.12,
      fovDeg: 44,
    },
    {
      name: 'Fire Escape',
      target: [-0.45, 0.85, -0.55],
      distance: 5.8,
      azimuth: 0.42,
      elevation: 0.46,
      fovDeg: 48,
    },
    {
      name: 'Puddle & Rays',
      target: [-0.32, 1.30, -0.95],
      distance: 4.55,
      azimuth: 0.16,
      elevation: 0.09,
      fovDeg: 48,
    },
  ],
  midnight: [
    {
      name: 'Midnight Street',
      target: [-0.05, 1.35, -1.25],
      distance: 5.25,
      azimuth: 0.14,
      elevation: 0.12,
      fovDeg: 48,
    },
    {
      name: 'Ramen & Lanterns',
      target: [-1.15, 1.55, -1.65],
      distance: 3.15,
      azimuth: 0.42,
      elevation: 0.14,
      fovDeg: 46,
    },
    {
      name: 'Overhead Lines',
      target: [0.0, 2.05, -1.85],
      distance: 5.6,
      azimuth: -0.22,
      elevation: 0.28,
      fovDeg: 50,
    },
    {
      name: 'Low Puddle Mirror',
      target: [-0.15, 1.35, -1.8],
      distance: 4.35,
      azimuth: 0.08,
      elevation: 0.05,
      fovDeg: 48,
    },
  ],
  portal: [
    {
      name: 'Portal Hero',
      target: [0.0, 1.55, -0.85],
      distance: 4.55,
      azimuth: 0.08,
      elevation: 0.10,
      fovDeg: 50,
    },
    {
      name: 'Parallax Peek',
      target: [-0.15, 1.68, -1.25],
      distance: 4.35,
      azimuth: 0.48,
      elevation: 0.13,
      fovDeg: 48,
    },
    {
      name: 'Puddle Rift',
      target: [0.0, 1.15, -0.85],
      distance: 4.45,
      azimuth: -0.14,
      elevation: 0.05,
      fovDeg: 50,
    },
    {
      name: 'Step Inside',
      target: [0.1, 1.75, -4.4],
      distance: 3.15,
      azimuth: 0.12,
      elevation: 0.10,
      fovDeg: 52,
    },
  ],
  noirportal: [
    {
      name: 'Rift Hero',
      target: [0.15, 1.48, -0.55],
      distance: 4.65,
      azimuth: 0.22,
      elevation: 0.14,
      fovDeg: 50,
    },
    {
      name: 'Beam & Slats',
      target: [0.42, 0.92, 0.65],
      distance: 3.35,
      azimuth: 0.56,
      elevation: 0.28,
      fovDeg: 48,
    },
    {
      name: 'Puddle Rift',
      target: [0.05, 1.15, -0.75],
      distance: 4.35,
      azimuth: -0.18,
      elevation: 0.06,
      fovDeg: 50,
    },
    {
      name: 'Step Into Noir',
      target: [-0.15, 1.72, -4.15],
      distance: 3.15,
      azimuth: 0.10,
      elevation: 0.10,
      fovDeg: 52,
    },
  ],
  sponza: [
    {
      name: 'Atrium Nave',
      target: [-5.2, 1.75, 0.15],
      distance: 4.0,
      azimuth: -1.57,
      elevation: 0.0,
      fovDeg: 62,
    },
    {
      name: 'Lion Relief',
      target: [8.2, 1.85, -0.35],
      distance: 4.0,
      azimuth: -1.62,
      elevation: 0.0,
      fovDeg: 58,
    },
    {
      name: 'Upper Gallery',
      target: [-3.8, 4.85, -2.4],
      distance: 4.0,
      azimuth: -1.18,
      elevation: 0.20,
      fovDeg: 64,
    },
    {
      name: 'Colonnade Walk',
      target: [2.0, 1.75, 3.85],
      distance: 4.0,
      azimuth: -1.45,
      elevation: 0.0,
      fovDeg: 62,
    },
  ],
  courtyard: [
    {
      name: 'Hero 3/4',
      target: [-0.25, 1.02, -0.05],
      distance: 5.35,
      azimuth: 0.62,
      elevation: 0.34,
      fovDeg: 46,
    },
    {
      name: 'Macro Strokes',
      target: [0.62, 0.86, 0.55],
      distance: 2.05,
      azimuth: 0.42,
      elevation: 0.20,
      fovDeg: 42,
    },
    {
      name: 'Overhead Shadows',
      target: [-0.25, 0.55, -0.35],
      distance: 6.75,
      azimuth: 0.62,
      elevation: 0.62,
      fovDeg: 46,
    },
    {
      name: 'Volumetric Mist',
      target: [-1.42, 1.15, 0.72],
      distance: 2.95,
      azimuth: 0.78,
      elevation: 0.22,
      fovDeg: 45,
    },
  ],
  ply: [
    {
      name: 'Hero Scan',
      target: [0.0, 1.25, 0.0],
      distance: 4.4,
      azimuth: 0.48,
      elevation: 0.24,
      fovDeg: 46,
    },
    {
      name: 'Close-Up Relight',
      target: [0.0, 1.45, 0.0],
      distance: 2.35,
      azimuth: 0.26,
      elevation: 0.18,
      fovDeg: 42,
    },
    {
      name: 'Wet Reflection',
      target: [0.0, 0.85, 0.0],
      distance: 4.1,
      azimuth: 0.68,
      elevation: 0.08,
      fovDeg: 48,
    },
    {
      name: 'Rim Silhouette',
      target: [0.0, 1.25, 0.0],
      distance: 4.6,
      azimuth: -0.65,
      elevation: 0.20,
      fovDeg: 46,
    },
  ],
};

export const CAMERA_PRESETS: CameraPreset[] = SCENE_CAMERA_PRESETS.alley;

export interface CameraBasis {
  pos: [number, number, number];
  forward: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
  fovYRad: number;
  tanHalfFov: number;
}

/**
 * Smoothly damped Orbit + Pan + Wheel Zoom + WASD/QE Fly Camera.
 */
export class OrbitFlyCamera {
  private targetAzimuth: number;
  private targetElevation: number;
  private targetDistance: number;
  private targetCenter: [number, number, number];
  private targetFovDeg: number;

  private azimuth: number;
  private elevation: number;
  private distance: number;
  private center: [number, number, number];
  private fovDeg: number;

  private keysDown = new Set<string>();
  private draggingMode: 'none' | 'orbit' | 'pan' = 'none';
  private lastPointerX = 0;
  private lastPointerY = 0;
  private dirty = true;

  private activePresetIdx = 0;
  private activeSceneId: SceneId = 'alley';
  private moving = false;

  private controlMode: CameraControlMode = 'orbit';
  private walkPos: [number, number, number] = [0.51, 1.57, -4.18];
  private targetWalkPos: [number, number, number] = [0.51, 1.57, -4.18];
  private walkYaw = -0.09;
  private targetWalkYaw = -0.09;
  private walkPitch = 0.04;
  private targetWalkPitch = 0.04;
  private walkPresets: WalkCameraPreset[] | null = null;
  private groundHeightFn: ((x: number, z: number, currentEyeY?: number) => number) | null = null;
  private manualVerticalOffset = 0;

  constructor(canvas: HTMLCanvasElement, initialScene: SceneId = 'alley') {
    this.activeSceneId = initialScene;
    const p = SCENE_CAMERA_PRESETS[initialScene][0];
    this.targetAzimuth = this.azimuth = p.azimuth;
    this.targetElevation = this.elevation = p.elevation;
    this.targetDistance = this.distance = p.distance;
    this.targetCenter = [...p.target];
    this.center = [...p.target];
    this.targetFovDeg = this.fovDeg = p.fovDeg;

    this.attachEvents(canvas);
  }

  get currentPresetIndex(): number {
    return this.activePresetIdx;
  }

  get presets(): CameraPreset[] {
    return SCENE_CAMERA_PRESETS[this.activeSceneId];
  }

  get isInteracting(): boolean {
    return this.draggingMode !== 'none' || this.keysDown.size > 0 || this.moving;
  }

  get mode(): CameraControlMode {
    return this.controlMode;
  }

  getPosition(): [number, number, number] {
    if (this.controlMode === 'walk') {
      return [...this.walkPos];
    }
    return this.computeBasis().pos;
  }

  getYaw(): number {
    if (this.controlMode === 'walk') {
      return this.walkYaw;
    }
    const f = this.computeBasis().forward;
    return Math.atan2(f[0], -f[2]);
  }

  setWalkConfig(
    presets: WalkCameraPreset[] | null,
    groundFn: ((x: number, z: number, currentEyeY?: number) => number) | null
  ): void {
    this.walkPresets = presets;
    this.groundHeightFn = groundFn;
    if (presets && presets.length > 0) {
      SCENE_CAMERA_PRESETS.sponza = presets.map((wp) => {
        const cp = Math.cos(wp.pitch);
        const fx = Math.sin(wp.yaw) * cp;
        const fy = Math.sin(wp.pitch);
        const fz = -Math.cos(wp.yaw) * cp;
        return {
          name: wp.name,
          target: [wp.pos[0] + fx * 4.0, wp.pos[1] + fy * 4.0, wp.pos[2] + fz * 4.0],
          distance: 4.0,
          azimuth: Math.atan2(-fx, -fz),
          elevation: -wp.pitch,
          fovDeg: wp.fovDeg,
        };
      });
    }
  }

  setControlMode(mode: CameraControlMode): void {
    if (this.controlMode === mode) return;
    const basis = this.computeBasis();
    if (mode === 'walk') {
      const yaw = Math.atan2(basis.forward[0], -basis.forward[2]);
      const pitch = Math.asin(Math.max(-0.98, Math.min(0.98, basis.forward[1])));
      this.walkPos = [...basis.pos];
      this.targetWalkPos = [...basis.pos];
      this.walkYaw = this.targetWalkYaw = yaw;
      this.walkPitch = this.targetWalkPitch = pitch;
      this.manualVerticalOffset = 0;
    } else {
      const cx = basis.pos[0] + basis.forward[0] * 4.0;
      const cy = basis.pos[1] + basis.forward[1] * 4.0;
      const cz = basis.pos[2] + basis.forward[2] * 4.0;
      const pitch = Math.asin(Math.max(-0.98, Math.min(0.98, basis.forward[1])));
      this.center = [cx, cy, cz];
      this.targetCenter = [cx, cy, cz];
      this.distance = this.targetDistance = 4.0;
      this.elevation = this.targetElevation = -pitch;
      this.azimuth = this.targetAzimuth = Math.atan2(-basis.forward[0], -basis.forward[2]);
    }
    this.controlMode = mode;
    this.dirty = true;
  }

  applyWalkPose(
    pos: [number, number, number],
    yaw: number,
    pitch: number,
    fovDeg = 58,
    instant = false
  ): void {
    this.targetWalkPos = [...pos];
    this.targetWalkYaw = yaw;
    this.targetWalkPitch = Math.max(-1.42, Math.min(1.42, pitch));
    this.targetFovDeg = fovDeg;
    this.manualVerticalOffset = 0;
    if (instant) {
      this.walkPos = [...pos];
      this.walkYaw = this.targetWalkYaw;
      this.walkPitch = this.targetWalkPitch;
      this.fovDeg = fovDeg;
    }
    this.dirty = true;
  }

  setScenePresets(sceneId: SceneId, resetToFirst = true, instant = false): void {
    this.activeSceneId = sceneId;
    if (resetToFirst) {
      this.applyPreset(0, instant);
    }
  }

  applyPreset(index: number, instant = false): void {
    const list = SCENE_CAMERA_PRESETS[this.activeSceneId];
    const idx = Math.max(0, Math.min(list.length - 1, index));
    this.activePresetIdx = idx;

    if (this.activeSceneId === 'sponza' && this.controlMode === 'walk' && this.walkPresets && this.walkPresets[idx]) {
      const wp = this.walkPresets[idx];
      this.applyWalkPose(wp.pos, wp.yaw, wp.pitch, wp.fovDeg, instant);
      return;
    }

    const p = list[idx];
    this.targetAzimuth = p.azimuth;
    this.targetElevation = p.elevation;
    this.targetDistance = p.distance;
    this.targetCenter = [...p.target];
    this.targetFovDeg = p.fovDeg;
    if (instant) {
      this.azimuth = p.azimuth;
      this.elevation = p.elevation;
      this.distance = p.distance;
      this.center = [...p.target];
      this.fovDeg = p.fovDeg;
    }
    this.dirty = true;
  }

  markDirty(): void {
    this.dirty = true;
  }

  private attachEvents(canvas: HTMLCanvasElement): void {
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      if (e.button === 2 || (e.button === 0 && e.shiftKey)) {
        this.draggingMode = 'pan';
      } else if (e.button === 0) {
        this.draggingMode = 'orbit';
      }
    });

    canvas.addEventListener('pointermove', (e) => {
      if (this.draggingMode === 'none') return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;

      if (this.draggingMode === 'orbit') {
        if (this.controlMode === 'walk') {
          this.targetWalkYaw += dx * 0.0042;
          this.targetWalkPitch = Math.max(-1.42, Math.min(1.42, this.targetWalkPitch - dy * 0.0042));
        } else {
          this.targetAzimuth -= dx * 0.0055;
          this.targetElevation = Math.max(-1.42, Math.min(1.48, this.targetElevation + dy * 0.0055));
        }
        this.activePresetIdx = -1;
        this.dirty = true;
      } else if (this.draggingMode === 'pan') {
        const basis = this.computeBasis();
        if (this.controlMode === 'walk') {
          const strafeScale = 0.006;
          this.targetWalkPos[0] -= basis.right[0] * dx * strafeScale;
          this.targetWalkPos[2] -= basis.right[2] * dx * strafeScale;
          this.manualVerticalOffset += dy * strafeScale;
        } else {
          const panScale = this.distance * 0.0014;
          this.targetCenter[0] -= (basis.right[0] * dx - basis.up[0] * dy) * panScale;
          this.targetCenter[1] -= (basis.right[1] * dx - basis.up[1] * dy) * panScale;
          this.targetCenter[2] -= (basis.right[2] * dx - basis.up[2] * dy) * panScale;
        }
        this.activePresetIdx = -1;
        this.dirty = true;
      }
    });

    const endDrag = (e: PointerEvent) => {
      if (this.draggingMode !== 'none') {
        this.draggingMode = 'none';
        if (canvas.hasPointerCapture(e.pointerId)) {
          canvas.releasePointerCapture(e.pointerId);
        }
      }
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        if (this.controlMode === 'walk') {
          const step = -e.deltaY * 0.0045;
          this.targetWalkPos[0] += Math.sin(this.targetWalkYaw) * step;
          this.targetWalkPos[2] -= Math.cos(this.targetWalkYaw) * step;
        } else {
          this.targetDistance = Math.max(
            0.35,
            Math.min(28.0, this.targetDistance * Math.exp(e.deltaY * 0.0011))
          );
        }
        this.activePresetIdx = -1;
        this.dirty = true;
      },
      { passive: false }
    );

    window.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      this.keysDown.add(e.code);
    });

    window.addEventListener('keyup', (e) => {
      this.keysDown.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keysDown.clear();
      this.draggingMode = 'none';
    });
  }

  /**
   * Advances camera smoothing and WASD/QE fly motion. Returns true if camera moved this frame.
   */
  update(dt: number): boolean {
    const clampedDt = Math.min(0.05, Math.max(0.001, dt));
    let moved = this.dirty;
    this.dirty = false;

    // WASD / QE fly or FPS walk translation
    const moveFwd =
      (this.keysDown.has('KeyW') || this.keysDown.has('ArrowUp') ? 1 : 0) -
      (this.keysDown.has('KeyS') || this.keysDown.has('ArrowDown') ? 1 : 0);
    const moveRight =
      (this.keysDown.has('KeyD') || this.keysDown.has('ArrowRight') ? 1 : 0) -
      (this.keysDown.has('KeyA') || this.keysDown.has('ArrowLeft') ? 1 : 0);
    const moveUp =
      (this.keysDown.has('KeyE') || this.keysDown.has('Space') ? 1 : 0) -
      (this.keysDown.has('KeyQ') || this.keysDown.has('KeyC') ? 1 : 0);

    const alpha = 1 - Math.exp(-14.0 * clampedDt);
    const eps = 1e-4;

    if (this.controlMode === 'walk') {
      if (moveFwd !== 0 || moveRight !== 0 || moveUp !== 0) {
        const boost = this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight') ? 1.85 : 1.0;
        const walkSpeed = 4.8 * boost * clampedDt;
        const fwdX = Math.sin(this.targetWalkYaw);
        const fwdZ = -Math.cos(this.targetWalkYaw);
        const rgtX = Math.cos(this.targetWalkYaw);
        const rgtZ = Math.sin(this.targetWalkYaw);

        this.targetWalkPos[0] += (fwdX * moveFwd + rgtX * moveRight) * walkSpeed;
        this.targetWalkPos[2] += (fwdZ * moveFwd + rgtZ * moveRight) * walkSpeed;
        this.manualVerticalOffset = Math.max(
          -1.1,
          Math.min(12.0, this.manualVerticalOffset + moveUp * walkSpeed * 0.75)
        );
        if (this.groundHeightFn) {
          const groundY = this.groundHeightFn(
            this.targetWalkPos[0],
            this.targetWalkPos[2],
            this.targetWalkPos[1]
          );
          this.targetWalkPos[1] = Math.max(groundY + 0.45, groundY + 1.55 + this.manualVerticalOffset);
        } else {
          this.targetWalkPos[1] += moveUp * walkSpeed * 0.75;
        }
        this.activePresetIdx = -1;
        moved = true;
      }

      const dx = this.targetWalkPos[0] - this.walkPos[0];
      const dy = this.targetWalkPos[1] - this.walkPos[1];
      const dz = this.targetWalkPos[2] - this.walkPos[2];
      // Shortest angular difference in [-PI, PI]
      let dYaw = (this.targetWalkYaw - this.walkYaw) % (Math.PI * 2);
      if (dYaw > Math.PI) dYaw -= Math.PI * 2;
      if (dYaw < -Math.PI) dYaw += Math.PI * 2;
      const dPitch = this.targetWalkPitch - this.walkPitch;
      const dFov = this.targetFovDeg - this.fovDeg;

      if (
        Math.abs(dx) > eps ||
        Math.abs(dy) > eps ||
        Math.abs(dz) > eps ||
        Math.abs(dYaw) > eps ||
        Math.abs(dPitch) > eps ||
        Math.abs(dFov) > eps
      ) {
        this.walkPos[0] += dx * alpha;
        this.walkPos[1] += dy * alpha;
        this.walkPos[2] += dz * alpha;
        this.walkYaw += dYaw * alpha;
        this.walkPitch += dPitch * alpha;
        this.fovDeg += dFov * alpha;
        moved = true;
        this.moving =
          Math.abs(dx) > 0.002 ||
          Math.abs(dy) > 0.002 ||
          Math.abs(dz) > 0.002 ||
          Math.abs(dYaw) > 0.002 ||
          Math.abs(dPitch) > 0.002;
      } else {
        this.walkPos = [...this.targetWalkPos];
        this.walkYaw = this.targetWalkYaw;
        this.walkPitch = this.targetWalkPitch;
        this.fovDeg = this.targetFovDeg;
        this.moving = false;
      }
      return moved;
    }

    if (moveFwd !== 0 || moveRight !== 0 || moveUp !== 0) {
      const basis = this.computeBasis();
      const boost = this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight') ? 2.6 : 1.0;
      const speed = 3.2 * boost * clampedDt;

      for (let i = 0; i < 3; i++) {
        const delta =
          (basis.forward[i] * moveFwd + basis.right[i] * moveRight + (i === 1 ? moveUp : 0)) *
          speed;
        this.targetCenter[i] += delta;
      }
      this.activePresetIdx = -1;
      moved = true;
    }

    const dAz = this.targetAzimuth - this.azimuth;
    const dEl = this.targetElevation - this.elevation;
    const dDist = this.targetDistance - this.distance;
    const dFov = this.targetFovDeg - this.fovDeg;
    const dCx = this.targetCenter[0] - this.center[0];
    const dCy = this.targetCenter[1] - this.center[1];
    const dCz = this.targetCenter[2] - this.center[2];

    if (
      Math.abs(dAz) > eps ||
      Math.abs(dEl) > eps ||
      Math.abs(dDist) > eps ||
      Math.abs(dFov) > eps ||
      Math.abs(dCx) > eps ||
      Math.abs(dCy) > eps ||
      Math.abs(dCz) > eps
    ) {
      this.azimuth += dAz * alpha;
      this.elevation += dEl * alpha;
      this.distance += dDist * alpha;
      this.fovDeg += dFov * alpha;
      this.center[0] += dCx * alpha;
      this.center[1] += dCy * alpha;
      this.center[2] += dCz * alpha;
      moved = true;
      this.moving =
        Math.abs(dAz) > 0.002 ||
        Math.abs(dEl) > 0.002 ||
        Math.abs(dDist) > 0.002 ||
        Math.abs(dCx) > 0.002 ||
        Math.abs(dCy) > 0.002 ||
        Math.abs(dCz) > 0.002;
    } else {
      this.azimuth = this.targetAzimuth;
      this.elevation = this.targetElevation;
      this.distance = this.targetDistance;
      this.fovDeg = this.targetFovDeg;
      this.center[0] = this.targetCenter[0];
      this.center[1] = this.targetCenter[1];
      this.center[2] = this.targetCenter[2];
      this.moving = false;
    }

    return moved;
  }

  computeBasis(): CameraBasis {
    if (this.controlMode === 'walk') {
      const cosP = Math.cos(this.walkPitch);
      const sinP = Math.sin(this.walkPitch);
      const sinY = Math.sin(this.walkYaw);
      const cosY = Math.cos(this.walkYaw);
      const fx = sinY * cosP;
      const fy = sinP;
      const fz = -cosY * cosP;
      const rx = cosY;
      const ry = 0;
      const rz = sinY;
      const ux = ry * fz - rz * fy;
      const uy = rz * fx - rx * fz;
      const uz = rx * fy - ry * fx;
      const fovYRad = (this.fovDeg * Math.PI) / 180;
      return {
        pos: [...this.walkPos],
        forward: [fx, fy, fz],
        right: [rx, ry, rz],
        up: [ux, uy, uz],
        fovYRad,
        tanHalfFov: Math.tan(fovYRad * 0.5),
      };
    }

    const cosEl = Math.cos(this.elevation);
    const sinEl = Math.sin(this.elevation);
    const sinAz = Math.sin(this.azimuth);
    const cosAz = Math.cos(this.azimuth);

    const px = this.center[0] + this.distance * cosEl * sinAz;
    const py = this.center[1] + this.distance * sinEl;
    const pz = this.center[2] + this.distance * cosEl * cosAz;

    let fx = this.center[0] - px;
    let fy = this.center[1] - py;
    let fz = this.center[2] - pz;
    const fLen = 1 / Math.max(1e-8, Math.hypot(fx, fy, fz));
    fx *= fLen;
    fy *= fLen;
    fz *= fLen;

    // Right = normalize(forward x worldUp(0,1,0)) = (-fz, 0, fx)
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rLen = Math.hypot(rx, rz);
    if (rLen < 1e-6) {
      rx = 1;
      ry = 0;
      rz = 0;
    } else {
      rx /= rLen;
      rz /= rLen;
    }

    // Up = right x forward
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const fovYRad = (this.fovDeg * Math.PI) / 180;
    return {
      pos: [px, py, pz],
      forward: [fx, fy, fz],
      right: [rx, ry, rz],
      up: [ux, uy, uz],
      fovYRad,
      tanHalfFov: Math.tan(fovYRad * 0.5),
    };
  }
}
