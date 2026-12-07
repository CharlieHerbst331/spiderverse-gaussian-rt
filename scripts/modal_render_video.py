"""Render the complete 1:49 (109s, 2,616 frames @ 24fps) narrated CS 184 showcase video on Modal L40S.

Run (after exporting scene buffers with `node --experimental-strip-types scripts/export_video_scenes.ts`):
  .venv/bin/modal run scripts/modal_render_video.py
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import struct
import subprocess
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import modal

SCRATCH_SCENES_DIR = (
    "/Users/charlieherbst/.gemini/antigravity/brain/043e1fee-9350-4db2-b5a0-b8c986500c05/scratch/video_scenes"
)
PREVIEW_DIR = (
    "/Users/charlieherbst/.gemini/antigravity/brain/043e1fee-9350-4db2-b5a0-b8c986500c05/video_preview"
)
UPLOADED_AUDIO_DIR = (
    "/Users/charlieherbst/.gemini/antigravity/brain/043e1fee-9350-4db2-b5a0-b8c986500c05/.user_uploaded"
)
REPO_ROOT = "/Users/charlieherbst/Desktop/spiderverse-gaussian-rt"
OUTPUT_MP4 = os.path.join(REPO_ROOT, "docs/videos/walkthrough.mp4")

WIDTH = 1280
HEIGHT = 720
FPS = 24
TOTAL_FRAMES = 2616  # 109.000 s (1:49) synced to mastered 4-clip voiceover track

app = modal.App("spiderverse-video-render")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("ffmpeg", "fonts-dejavu-core", "fonts-liberation")
    .pip_install("pillow", "numpy")
    .add_local_file("scripts/cuda_rt.cu", "/app/cuda_rt.cu", copy=True)
    .run_commands(
        "nvcc -O3 -arch=sm_89 --use_fast_math -shared -Xcompiler -fPIC /app/cuda_rt.cu -o /app/libspiderverse_rt.so"
    )
)


class FrameStatsOut(ctypes.Structure):
    """Matches FrameStatsOut in cuda_rt.cu (32 bytes)."""

    _fields_ = [
        ("gpuPassMs", ctypes.c_float),
        ("primaryMs", ctypes.c_float),
        ("shadeMs", ctypes.c_float),
        ("volMs", ctypes.c_float),
        ("primaryRays", ctypes.c_uint32),
        ("shadowRays", ctypes.c_uint32),
        ("bvhVisits", ctypes.c_uint32),
        ("gTests", ctypes.c_uint32),
    ]


VIBE_INDEX = {
    "spiderverse": 0,
    "arcane": 1,
    "noir": 2,
    "watercolor": 3,
}

SCENE_INT = {
    "alley": 0,
    "courtyard": 1,
    "ply": 2,
    "midnight": 3,
    "portal": 4,
    "noirportal": 6,
}


@dataclass
class RenderParams:
    scene_id: str = "alley"
    style_mode: int = 0  # 0=3D Comic, 1=3-Way Split, 2=Photo, 3=Naive 2D
    vibe_preset: str = "spiderverse"
    portal_world_b_vibe: str = "spiderverse"
    portal_light_filter: int = 0
    enable_gouache: bool = True
    enable_hatching: bool = True
    enable_benday: bool = True
    enable_ink_outlines: bool = True
    enable_cmyk_dof: bool = True
    enable_neon_rims: bool = True
    enable_reflections: bool = True
    enable_god_rays: bool = True
    enable_neon_gi: bool = True
    hatch_freq: float = 28.0
    halftone_freq: float = 32.0
    ink_threshold: float = 0.36
    stroke_sharpness: float = 2.2
    cmyk_strength: float = 0.55
    focus_dist: float = 4.65
    split_x1: float = 0.33
    split_x2: float = 0.67
    neon_intensity: float = 1.0
    reflection_strength: float = 0.94
    puddle_ripple: float = 0.22
    god_ray_strength: float = 1.65
    neon1_pos: tuple[float, float, float] = (-2.3, 2.05, -2.85)
    neon1_intensity: float = 1.55
    neon2_pos: tuple[float, float, float] = (2.3, 2.55, -1.55)
    neon2_intensity: float = 1.55
    light_pos: tuple[float, float, float] = (1.55, 4.85, 0.55)
    light_radius: float = 0.22
    light_intensity: float = 2.35
    light_color: tuple[float, float, float] = (1.0, 0.76, 0.44)
    shadow_samples: int = 2
    exposure: float = 0.88
    shadow_bias_scale: float = 1.0
    vol_density_scale: float = 0.68
    debug_mode: int = 0
    enable_area_shadows: bool = True
    enable_volumetric: bool = True
    enable_accumulate: bool = True
    show_light_orb: bool = True


def make_scene_params(scene_id: str) -> RenderParams:
    p = RenderParams(scene_id=scene_id)
    if scene_id == "alley":
        p.vibe_preset = "spiderverse"
        p.light_pos = (1.55, 4.85, 0.55)
        p.light_radius = 0.22
        p.light_intensity = 2.35
        p.light_color = (1.0, 0.76, 0.44)
        p.focus_dist = 4.65
        p.exposure = 0.88
        p.stroke_sharpness = 2.15
        p.neon_intensity = 1.0
        p.neon1_pos = (-2.3, 2.05, -2.85)
        p.neon1_intensity = 1.55
        p.neon2_pos = (2.3, 2.55, -1.55)
        p.neon2_intensity = 1.55
        p.reflection_strength = 0.94
        p.puddle_ripple = 0.22
        p.god_ray_strength = 1.65
        p.vol_density_scale = 0.68
    elif scene_id == "midnight":
        p.vibe_preset = "spiderverse"
        p.light_pos = (-1.45, 3.85, -0.55)
        p.light_radius = 0.22
        p.light_intensity = 1.85
        p.light_color = (1.0, 0.68, 0.34)
        p.focus_dist = 5.0
        p.exposure = 0.82
        p.neon_intensity = 0.95
        p.neon1_pos = (-1.85, 2.35, -2.1)
        p.neon1_intensity = 1.25
        p.neon2_pos = (1.85, 1.95, -0.4)
        p.neon2_intensity = 1.05
        p.reflection_strength = 0.88
        p.puddle_ripple = 0.28
        p.god_ray_strength = 0.85
        p.vol_density_scale = 0.58
    elif scene_id == "portal":
        p.vibe_preset = "arcane"
        p.portal_world_b_vibe = "spiderverse"
        p.portal_light_filter = 0
        p.light_pos = (2.15, 3.65, 1.85)
        p.light_radius = 0.32
        p.light_intensity = 2.55
        p.light_color = (1.0, 0.78, 0.44)
        p.focus_dist = 4.6
        p.exposure = 0.96
        p.neon_intensity = 1.0
        p.neon1_pos = (-2.05, 1.35, 0.35)
        p.neon1_intensity = 1.85
        p.neon2_pos = (0.0, 1.72, -0.72)
        p.neon2_intensity = 1.75
        p.reflection_strength = 0.88
        p.puddle_ripple = 0.24
        p.god_ray_strength = 0.95
        p.vol_density_scale = 0.68
    elif scene_id == "noirportal":
        p.vibe_preset = "arcane"
        p.portal_world_b_vibe = "noir"
        p.portal_light_filter = 0
        p.light_pos = (-2.25, 2.75, 2.35)
        p.light_radius = 0.28
        p.light_intensity = 1.65
        p.light_color = (1.0, 0.76, 0.42)
        p.focus_dist = 4.6
        p.exposure = 0.94
        p.stroke_sharpness = 2.35
        p.neon_intensity = 0.95
        p.neon1_pos = (-2.05, 1.95, 0.85)
        p.neon1_intensity = 1.25
        p.neon2_pos = (0.0, 1.72, -0.75)
        p.neon2_intensity = 1.15
        p.reflection_strength = 0.88
        p.puddle_ripple = 0.24
        p.god_ray_strength = 1.15
        p.vol_density_scale = 0.55
    elif scene_id == "ply":
        p.vibe_preset = "spiderverse"
        p.light_pos = (2.45, 4.15, 2.15)
        p.light_radius = 0.36
        p.light_intensity = 4.1
        p.light_color = (1.0, 0.88, 0.68)
        p.focus_dist = 4.4
        p.exposure = 1.18
        p.neon_intensity = 0.95
        p.neon1_pos = (-2.2, 1.85, -1.6)
        p.neon1_intensity = 2.0
        p.neon2_pos = (2.2, 2.25, -1.5)
        p.neon2_intensity = 2.0
        p.reflection_strength = 0.84
        p.puddle_ripple = 0.18
        p.god_ray_strength = 1.05
        p.vol_density_scale = 1.0
    return p


@dataclass
class OrbitCam:
    target: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    fov_deg: float = 50.0


def compute_camera_basis(cam: OrbitCam) -> dict[str, Any]:
    cos_el = math.cos(cam.elevation)
    sin_el = math.sin(cam.elevation)
    sin_az = math.sin(cam.azimuth)
    cos_az = math.cos(cam.azimuth)

    px = cam.target[0] + cam.distance * cos_el * sin_az
    py = cam.target[1] + cam.distance * sin_el
    pz = cam.target[2] + cam.distance * cos_el * cos_az

    fx = cam.target[0] - px
    fy = cam.target[1] - py
    fz = cam.target[2] - pz
    f_len = 1.0 / max(1e-8, math.sqrt(fx * fx + fy * fy + fz * fz))
    fx *= f_len
    fy *= f_len
    fz *= f_len

    rx = -fz
    ry = 0.0
    rz = fx
    r_len = math.hypot(rx, rz)
    if r_len < 1e-6:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx /= r_len
        rz /= r_len

    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx

    fov_y_rad = (cam.fov_deg * math.pi) / 180.0
    return {
        "pos": (px, py, pz),
        "forward": (fx, fy, fz),
        "right": (rx, ry, rz),
        "up": (ux, uy, uz),
        "fov_y_rad": fov_y_rad,
        "tan_half_fov": math.tan(fov_y_rad * 0.5),
    }


def pack_uniforms_bytes(
    cam: OrbitCam,
    params: RenderParams,
    width: int,
    height: int,
    frame_index: int,
    time_sec: float,
    prim_count: int,
    node_count: int,
    surface_root: int,
    volumetric_root: int,
) -> bytes:
    b = compute_camera_basis(cam)
    aspect = float(width) / max(1.0, float(height))
    flags = (
        (1 if params.enable_area_shadows else 0)
        | (2 if params.enable_volumetric else 0)
        | (4 if params.enable_accumulate else 0)
        | (8 if params.show_light_orb else 0)
    )
    feature_mask = (
        (1 if params.enable_gouache else 0)
        | ((1 << 1) if params.enable_hatching else 0)
        | ((1 << 2) if params.enable_benday else 0)
        | ((1 << 3) if params.enable_ink_outlines else 0)
        | ((1 << 4) if params.enable_cmyk_dof else 0)
        | ((1 << 5) if params.enable_neon_rims else 0)
        | ((1 << 6) if params.enable_reflections else 0)
        | ((1 << 7) if params.enable_god_rays else 0)
        | ((1 << 8) if params.enable_neon_gi else 0)
        | ((VIBE_INDEX[params.vibe_preset] & 7) << 16)
        | ((VIBE_INDEX[params.portal_world_b_vibe] & 7) << 19)
        | ((params.portal_light_filter & 7) << 22)
    )

    buf = bytearray(256)
    struct.pack_into("<16f", buf, 0,
        b["pos"][0], b["pos"][1], b["pos"][2], b["fov_y_rad"],
        b["forward"][0], b["forward"][1], b["forward"][2], aspect,
        b["right"][0], b["right"][1], b["right"][2], b["tan_half_fov"],
        b["up"][0], b["up"][1], b["up"][2], params.reflection_strength,
    )
    struct.pack_into("<8f", buf, 64,
        params.light_pos[0], params.light_pos[1], params.light_pos[2], params.light_radius,
        params.light_color[0], params.light_color[1], params.light_color[2], params.light_intensity,
    )
    struct.pack_into("<8I", buf, 96,
        width, height, frame_index, flags,
        params.shadow_samples, params.debug_mode, prim_count, node_count,
    )
    struct.pack_into("<4f", buf, 128,
        params.exposure, params.shadow_bias_scale, params.vol_density_scale, time_sec,
    )
    struct.pack_into("<2I2f", buf, 144,
        surface_root, volumetric_root, params.puddle_ripple, params.god_ray_strength,
    )
    struct.pack_into("<8f", buf, 160,
        params.hatch_freq, params.halftone_freq, params.ink_threshold, params.cmyk_strength,
        params.focus_dist, params.split_x1, params.split_x2, params.neon_intensity,
    )
    struct.pack_into("<4I", buf, 192,
        params.style_mode, feature_mask, SCENE_INT[params.scene_id], 0,
    )
    struct.pack_into("<12f", buf, 208,
        params.neon1_pos[0], params.neon1_pos[1], params.neon1_pos[2], params.neon1_intensity,
        params.neon2_pos[0], params.neon2_pos[1], params.neon2_pos[2], params.neon2_intensity,
        0.055, 0.050, 0.215, params.stroke_sharpness,
    )
    return bytes(buf)


def smooth(u: float) -> float:
    t = min(1.0, max(0.0, u))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def lerp3(a: tuple[float, float, float], b: tuple[float, float, float], u: float) -> tuple[float, float, float]:
    return (lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u))


@app.function(image=image, gpu="L40S", timeout=900)
def render_video(assets: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    t_job_start = time.time()

    # 1. Initialize CUDA engine
    lib = ctypes.CDLL("/app/libspiderverse_rt.so")
    lib.rt_init.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.rt_init.restype = ctypes.c_int
    lib.rt_upload_scene.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.rt_upload_scene.restype = ctypes.c_int
    lib.rt_render_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(FrameStatsOut),
    ]
    lib.rt_render_frame.restype = ctypes.c_int
    lib.rt_free.argtypes = []
    lib.rt_free.restype = None

    rc = lib.rt_init(1920, 1200)
    if rc != 0:
        raise RuntimeError(f"rt_init failed: {rc}")

    rgb_scratch = np.empty(1920 * 1200 * 3, dtype=np.uint8)

    # Unpack compressed scene binaries cleanly
    scenes: dict[str, dict[str, Any]] = {}
    for name in ("alley", "noirportal", "portal", "midnight", "ply"):
        raw = zlib.decompress(assets["scenes"][name])
        prim_count, node_count, surf_root, vol_root = struct.unpack("<4I", raw[:16])
        g_bytes = prim_count * 64
        b_bytes = node_count * 32
        assert len(raw) == 16 + g_bytes + b_bytes
        g_c = (ctypes.c_uint8 * g_bytes).from_buffer_copy(raw[16 : 16 + g_bytes])
        b_c = (ctypes.c_uint8 * b_bytes).from_buffer_copy(raw[16 + g_bytes :])
        scenes[name] = {
            "prim_count": prim_count,
            "node_count": node_count,
            "surf_root": surf_root,
            "vol_root": vol_root,
            "g_c": g_c,
            "b_c": b_c,
        }

    pkg_json_text = zlib.decompress(assets["package_json"]).decode("utf-8")
    bench_img = Image.open(io.BytesIO(zlib.decompress(assets["benchmark_scaling"]))).convert("RGB")

    active_scene_name = ""

    def ensure_scene(name: str) -> dict[str, Any]:
        nonlocal active_scene_name
        sc = scenes[name]
        if active_scene_name != name:
            rc_u = lib.rt_upload_scene(
                ctypes.cast(sc["g_c"], ctypes.c_void_p),
                ctypes.c_uint32(sc["prim_count"]),
                ctypes.cast(sc["b_c"], ctypes.c_void_p),
                ctypes.c_uint32(sc["node_count"]),
            )
            if rc_u != 0:
                raise RuntimeError(f"rt_upload_scene({name}) failed: {rc_u}")
            active_scene_name = name
        return sc

    def render_rt(
        w: int,
        h: int,
        cam: OrbitCam,
        params: RenderParams,
        time_sec: float = 0.0,
        spp: int = 3,
    ) -> tuple[np.ndarray, FrameStatsOut]:
        sc = ensure_scene(params.scene_id)
        stats = FrameStatsOut()
        for f_idx in range(spp):
            ub = pack_uniforms_bytes(
                cam,
                params,
                w,
                h,
                f_idx,
                time_sec,
                sc["prim_count"],
                sc["node_count"],
                sc["surf_root"],
                sc["vol_root"],
            )
            u_arr = (ctypes.c_uint8 * 256).from_buffer_copy(ub)
            rc_r = lib.rt_render_frame(
                ctypes.cast(u_arr, ctypes.c_void_p),
                rgb_scratch.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(stats),
            )
            if rc_r != 0:
                raise RuntimeError(f"rt_render_frame failed: {rc_r}")
        arr = rgb_scratch[: w * h * 3].reshape((h, w, 3)).copy()
        return arr, stats

    # Fonts (DejaVu Sans / Mono on Ubuntu 22.04)
    def load_font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
        for p in paths:
            if os.path.exists(p):
                return ImageFont.truetype(p, size=size)
        raise FileNotFoundError(f"Missing font among {paths}")

    SANS_BOLD = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    SANS_REG = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    MONO_BOLD = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    MONO_REG = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]

    F_TITLE_LG = load_font(SANS_BOLD, 44)
    F_TITLE_MD = load_font(SANS_BOLD, 28)
    F_SUB = load_font(SANS_REG, 20)
    F_H2 = load_font(SANS_BOLD, 21)
    F_BODY_B = load_font(SANS_BOLD, 16)
    F_BODY = load_font(SANS_REG, 15)
    F_SM_B = load_font(SANS_BOLD, 13)
    F_SM = load_font(SANS_REG, 13)
    F_XS_B = load_font(SANS_BOLD, 11)
    F_MONO = load_font(MONO_REG, 14)
    F_MONO_B = load_font(MONO_BOLD, 14)
    F_MONO_SM = load_font(MONO_REG, 12)
    F_MONO_XS = load_font(MONO_REG, 11)

    CYAN = (34, 211, 238)
    MAGENTA = (244, 63, 142)
    INDIGO = (129, 140, 248)
    AMBER = (251, 191, 36)
    WHITE = (248, 250, 252)
    MUTED = (180, 194, 214)
    BG_GLASS = (11, 16, 28)

    def draw_pill(
        img: Image.Image,
        text: str,
        x: int,
        y: int,
        dot_color: tuple[int, int, int] = CYAN,
        alpha: float = 1.0,
        anchor: str = "tl",
        font: Any = F_SM_B,
        subtext: str | None = None,
    ) -> None:
        if alpha <= 0.02:
            return
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        tb = d.textbbox((0, 0), text, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        sb_w, sb_h = 0, 0
        if subtext:
            sb = d.textbbox((0, 0), subtext, font=F_MONO_SM)
            sb_w = sb[2] - sb[0]
            sb_h = sb[3] - sb[1] + 5
        pw = max(tw, sb_w) + 34
        ph = th + sb_h + 18
        if anchor == "bl":
            y0 = y - ph
            x0 = x
        elif anchor == "bc":
            y0 = y - ph
            x0 = x - pw // 2
        elif anchor == "tc":
            y0 = y
            x0 = x - pw // 2
        elif anchor == "tr":
            y0 = y
            x0 = x - pw
        else:
            x0, y0 = x, y
        bg_a = int(214 * alpha)
        bd_a = int(190 * alpha)
        d.rounded_rectangle(
            [x0, y0, x0 + pw, y0 + ph],
            radius=11,
            fill=(BG_GLASS[0], BG_GLASS[1], BG_GLASS[2], bg_a),
            outline=(dot_color[0], dot_color[1], dot_color[2], bd_a),
            width=2,
        )
        d.ellipse([x0 + 12, y0 + 11, x0 + 20, y0 + 19], fill=(*dot_color, int(255 * alpha)))
        d.text((x0 + 26, y0 + 8), text, font=font, fill=(*WHITE, int(255 * alpha)))
        if subtext:
            d.text((x0 + 26, y0 + 11 + th + 3), subtext, font=F_MONO_SM, fill=(*MUTED, int(240 * alpha)))
        img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))

    def composite_rgba(base: Image.Image, overlay: Image.Image) -> Image.Image:
        return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    # Pre-render darkened alley backdrop once for Beat 3 + Closing background motion
    def make_dim_alley_bg(az: float, el: float, time_sec: float) -> Image.Image:
        p = make_scene_params("alley")
        cam = OrbitCam(target=(-0.06, 1.08, -0.85), distance=4.9, azimuth=az, elevation=el, fov_deg=52.0)
        arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=time_sec, spp=2)
        im = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=4.0))
        dark = Image.new("RGB", (WIDTH, HEIGHT), (8, 12, 24))
        return Image.blend(im, dark, 0.72)

    # Pre-render 6-panel ablation grid at 1280x720 using exact 404x248 L40S native frames
    def render_ablation_overview() -> Image.Image:
        board = Image.new("RGB", (WIDTH, HEIGHT), (7, 11, 20))
        d = ImageDraw.Draw(board)
        d.text((34, 20), "DECOMPOSED VOLUMETRIC GAUSSIAN STYLIZATION ABLATION", font=F_H2, fill=CYAN)
        d.text(
            (34, 48),
            "Every lighting channel stays separated in 3D tangent space rather than post-filtering final RGB",
            font=F_SM,
            fill=MUTED,
        )
        cam_ab = OrbitCam(target=(-0.06, 1.08, -0.85), distance=4.95, azimuth=0.16, elevation=0.13, fov_deg=52.0)
        specs = [
            ("1. Photorealistic 3DGS", "Analytic erf() volume integration + area shadows", dict(style_mode=2, enable_gouache=False, enable_hatching=False, enable_benday=False, enable_ink_outlines=False, enable_cmyk_dof=False, enable_neon_rims=False, enable_reflections=False, enable_god_rays=False, enable_neon_gi=False), False),
            ("2. + Gouache & Indigo Shift", "Stepped diffuse bands shift shadow cores cool indigo", dict(style_mode=0, enable_gouache=True, enable_hatching=False, enable_benday=False, enable_ink_outlines=False, enable_cmyk_dof=False, enable_neon_rims=False, enable_reflections=False, enable_god_rays=False, enable_neon_gi=False), False),
            ("3. + 3D Cross-Hatching", "Area shadow V weaves stroke-locked ink hatching", dict(style_mode=0, enable_gouache=True, enable_hatching=True, enable_benday=False, enable_ink_outlines=False, enable_cmyk_dof=False, enable_neon_rims=False, enable_reflections=False, enable_god_rays=False, enable_neon_gi=False), False),
            ("4. + 3D Ben-Day & Ink Rims", "Hexagonal specular halftone dots + cyan/magenta rims", dict(style_mode=0, enable_gouache=True, enable_hatching=True, enable_benday=True, enable_ink_outlines=True, enable_cmyk_dof=False, enable_neon_rims=True, enable_reflections=False, enable_god_rays=False, enable_neon_gi=False), False),
            ("5. + Puddles & God-Rays", "Organic S-curve mirror rays + shadow-sliced steam", dict(style_mode=0, enable_gouache=True, enable_hatching=True, enable_benday=True, enable_ink_outlines=True, enable_cmyk_dof=False, enable_neon_rims=True, enable_reflections=True, enable_god_rays=True, enable_neon_gi=False), False),
            ("6. Full (+ 1-Bounce GI & CMYK)", "Complete Spider-Verse light transport + focal print shift", dict(style_mode=0, enable_gouache=True, enable_hatching=True, enable_benday=True, enable_ink_outlines=True, enable_cmyk_dof=True, enable_neon_rims=True, enable_reflections=True, enable_god_rays=True, enable_neon_gi=True), True),
        ]
        pw, ph = 392, 236
        gap_x, gap_y = 20, 18
        x0, y0 = 32, 82
        for idx, (title, sub, ov, hi) in enumerate(specs):
            col_i = idx % 3
            row_i = idx // 3
            px = x0 + col_i * (pw + gap_x)
            py = y0 + row_i * (ph + 62 + gap_y)
            p = make_scene_params("alley")
            for k, v in ov.items():
                setattr(p, k, v)
            arr, _ = render_rt(pw, ph, cam_ab, p, time_sec=1.5, spp=2)
            panel = Image.fromarray(arr, mode="RGB")
            board.paste(panel, (px, py))
            border_c = MAGENTA if hi else (56, 74, 108)
            d.rectangle([px - 1, py + ph, px + pw + 1, py + ph + 56], fill=(15, 23, 42))
            d.rectangle([px - 1, py - 1, px + pw + 1, py + ph + 56], outline=border_c, width=2)
            d.text((px + 10, py + ph + 8), title, font=F_BODY_B, fill=(MAGENTA if hi else CYAN))
            d.text((px + 10, py + ph + 31), sub, font=F_XS_B, fill=MUTED)
        return board

    print("[Modal Video] Pre-rendering 6-panel ablation overview board...", flush=True)
    ablation_board_img = render_ablation_overview()

    # Precompute left-side Beat 4 math diagram base (536 x 720) with 3 stage highlights
    def make_math_board(active_stage: int, u_pulse: float) -> Image.Image:
        bw, bh = 536, HEIGHT
        im = Image.new("RGB", (bw, bh), (10, 15, 28))
        d = ImageDraw.Draw(im)

        d.text((22, 18), "FROM-SCRATCH BVH & ANALYTIC RAY-GAUSSIAN MATH", font=F_BODY_B, fill=CYAN)
        d.line([(22, 46), (bw - 22, 46)], fill=(38, 52, 82), width=2)

        def box(y: int, h: int, title: str, st_idx: int, accent: tuple[int, int, int]) -> None:
            on = active_stage == st_idx
            fill = (20, 30, 52) if on else (14, 21, 37)
            outline = accent if on else (42, 56, 84)
            w_b = 2 if on else 1
            d.rounded_rectangle([20, y, bw - 20, y + h], radius=10, fill=fill, outline=outline, width=w_b)
            d.text((34, y + 10), title, font=F_BODY_B, fill=accent if on else WHITE)

        # Stage 0: 64-byte Gaussian & Dual-Root 32B SAH-BVH (0:39 - 0:44)
        box(60, 178, "1. Memory Layout & Dual-Root 16-Bin SAH-BVH", 0, CYAN)
        d.text((34, 90), "Each 3D brushstroke packs tightly into 64 bytes (16 floats):", font=F_SM, fill=MUTED)
        # Draw 4 horizontal memory blocks
        mem_fields = [
            ("0..15B", "pos.xyz", "alpha0", (34, 211, 238)),
            ("16..31B", "scale.xyz", "packedMat", (129, 140, 248)),
            ("32..47B", "quat SO(3)", "rotation", (56, 189, 248)),
            ("48..63B", "albedo.rgb", "emissive", (244, 63, 142)),
        ]
        mx = 34
        for offset_lbl, l1, l2, col in mem_fields:
            d.rounded_rectangle([mx, 114, mx + 114, 166], radius=6, fill=(11, 17, 30), outline=col, width=1)
            d.text((mx + 8, 119), offset_lbl, font=F_XS_B, fill=col)
            d.text((mx + 8, 134), l1, font=F_XS_B, fill=WHITE)
            d.text((mx + 8, 148), l2, font=F_XS_B, fill=MUTED)
            mx += 118
        d.text((34, 176), "Separate Surface Root & Volumetric Root (32B BVH nodes)", font=F_MONO_SM, fill=(165, 243, 252))
        d.text((34, 196), "No recursion in shaders: explicit 64-entry GPU traversal stack", font=F_SM, fill=MUTED)
        d.text((34, 214), "Sorted K = 16 closest intersections in shared SRAM", font=F_SM, fill=MUTED)

        # Stage 1: 3-Sigma Ellipsoid Transform (0:44 - 0:49)
        box(252, 224, "2. Ray -> Scaled Local 3-Sigma Ellipsoid Frame", 1, MAGENTA)
        # Draw canonical rotated ellipse + ray piercing line cleanly
        cx, cy = 118, 372
        # Draw soft 3sigma outer & 1sigma inner ellipses
        d.ellipse([cx - 72, cy - 42, cx + 72, cy + 42], outline=(90, 120, 170), width=2)
        d.ellipse([cx - 38, cy - 22, cx + 38, cy + 22], outline=INDIGO, width=2)
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=WHITE)
        d.text((cx + 7, cy + 4), "mu", font=F_MONO_XS, fill=WHITE)
        # Animated ray passing through ellipse
        ray_p0 = (34, 422)
        ray_p1 = (202, 318)
        d.line([ray_p0, ray_p1], fill=CYAN, width=3)
        # Closest point t* and perpendicular d_perp vector to center
        t_x, t_y = 108, 376
        d.line([(cx, cy), (t_x, t_y)], fill=AMBER, width=2)
        d.ellipse([t_x - 4, t_y - 4, t_x + 4, t_y + 4], fill=AMBER)
        d.text((t_x - 20, t_y - 16), "t*", font=F_MONO_XS, fill=AMBER)
        d.text((138, 304), "d_perp", font=F_MONO_XS, fill=AMBER)
        d.line([(114, 366), (138, 316)], fill=(251, 191, 36), width=1)
        d.text((34, 304), "3-sigma bound", font=F_XS_B, fill=MUTED)

        # Equations right column of Stage 1 (x in [212, 502])
        d.text((212, 288), "Local M^-1 = diag(1/s) * R^T", font=F_MONO_XS, fill=WHITE)
        d.text((212, 312), "o~ = M^-1 (o - mu)", font=F_MONO_SM, fill=CYAN)
        d.text((212, 334), "d~ = M^-1 d", font=F_MONO_SM, fill=CYAN)
        d.text((212, 360), "3-sigma test: ||o~ + t d~||^2 <= 9", font=F_MONO_XS, fill=WHITE)
        d.text((212, 384), "Peak t* = -dot(o~, d~) / ||d~||^2", font=F_MONO_XS, fill=AMBER)
        d.text((212, 408), "d_perp^2 = ||o~ + t* d~||^2", font=F_MONO_XS, fill=AMBER)
        d.text((212, 434), "Min scale axis -> surface normal n", font=F_SM, fill=MUTED)

        # Stage 2: Closed-Form erf Integration & K=16 Compositing (0:49 - 0:53)
        box(490, 206, "3. Analytic 1D erf() Slab & K=16 Compositing", 2, AMBER)
        d.text((34, 522), "Closed-form Gaussian slab weight (Condor et al., 2025):", font=F_SM, fill=MUTED)
        d.rounded_rectangle([34, 544, bw - 34, 586], radius=7, fill=(10, 15, 28), outline=AMBER, width=1)
        d.text(
            (44, 558),
            "F = 0.5 * [erf(sqrt(a/2)*(t1 - t*)) - erf(sqrt(a/2)*(t0 - t*))]",
            font=F_MONO_XS,
            fill=AMBER,
        )
        d.text((34, 600), "Surface: alpha = min(0.99, alpha0*exp(-0.5*d_perp^2)*F)", font=F_MONO_XS, fill=WHITE)
        d.text((34, 624), "Volume:  tau   = sigma0*exp(-0.5*d_perp^2)*sqrt(2*pi/a)*F", font=F_MONO_XS, fill=CYAN)
        d.text((34, 650), "Front-to-back composite over K=16 sorted hits (T < 0.01 exit)", font=F_SM, fill=MUTED)
        # Progress bar across active stage
        px_bar = int(34 + (bw - 68) * u_pulse)
        d.line([(34, 682), (bw - 34, 682)], fill=(34, 48, 72), width=4)
        d.line([(34, 682), (px_bar, 682)], fill=(CYAN if active_stage == 0 else (MAGENTA if active_stage == 1 else AMBER)), width=4)
        return im

    # Pre-build benchmark right column (640 x 720) for Beat 7b
    def make_bench_right_panel() -> Image.Image:
        panel = Image.new("RGB", (640, HEIGHT), (10, 15, 28))
        d = ImageDraw.Draw(panel)
        d.text((28, 22), "MODAL NVIDIA L40S SCALING (25k -> 500k)", font=F_H2, fill=CYAN)
        d.text((28, 50), "Same 64B Gaussian + 16-bin SAH-BVH pipeline compiled to CUDA sm_89", font=F_SM, fill=MUTED)

        # Resize benchmark_scaling.png cleanly to fit 584 x 330 inside card
        bw, bh = 584, 316
        chart_resized = bench_img.resize((bw, bh), Image.Resampling.LANCZOS)
        d.rounded_rectangle([26, 86, 26 + bw + 4, 86 + bh + 4], radius=10, fill=(14, 21, 38), outline=(56, 76, 112), width=2)
        panel.paste(chart_resized, (28, 88))

        cards = [
            ("NOIR RIFT @ 1280x800", "6.9 ms TS  |  867.7 M rays/s", "45,539 prims · Cross-portal GI + mirror puddles", CYAN),
            ("PEAK L40S THROUGHPUT", "393.9 M rays/s @ 4.99 ms", "Neon Alley 250k (236,434 prims / 19.0 MB GPU)", INDIGO),
            ("500K SCALE TEST", "364.3 M rays/s @ 5.33 ms", "454,508 prims in 35.9 MB GPU · flat ~5 ms scaling", MAGENTA),
        ]
        cy = 426
        for title, metric, desc, acc in cards:
            d.rounded_rectangle([26, cy, 614, cy + 82], radius=10, fill=(16, 24, 42), outline=acc, width=2)
            d.text((42, cy + 12), title, font=F_XS_B, fill=acc)
            d.text((42, cy + 30), metric, font=F_H2, fill=WHITE)
            d.text((42, cy + 58), desc, font=F_SM, fill=MUTED)
            cy += 94
        return panel

    print("[Modal Video] Pre-building Beat 7 benchmark panel...", flush=True)
    bench_right_img = make_bench_right_panel()

    # Format short readable package.json snippet lines
    pkg_lines = [line.rstrip() for line in pkg_json_text.splitlines()]

    # Master all 4 voiceover clips cleanly into /tmp/master_voiceover.wav (109.000 s, 48 kHz stereo)
    vo_specs = [
        # (pre_silence_s, trim_start, trim_end)
        (0.400, 1.000, 36.500),  # Clip 1 ("channing way", 35.50s -> 0.40..35.90s)
        (0.350, 0.900, 42.250),  # Clip 2 ("channing way 2", 41.35s -> 36.25..77.60s)
        (0.350, 0.450, 16.000),  # Clip 3 ("university 24", 15.55s -> 77.95..93.50s)
        (0.350, 0.400, 12.950),  # Clip 4 ("university 29", 12.55s -> 93.85..106.40s + 2.60s hold = 109.00s)
    ]
    master_wav_path = "/tmp/master_voiceover.wav"
    ff_audio_inputs: list[str] = []
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for idx, ((pre_sil, t_s, t_e), raw_z) in enumerate(zip(vo_specs, assets["voiceovers"])):
        in_path = f"/tmp/vo_clip_{idx}.m4a"
        with open(in_path, "wb") as fv:
            fv.write(zlib.decompress(raw_z))
        ff_audio_inputs.extend(["-i", in_path])
        dur = t_e - t_s
        filter_parts.append(f"anullsrc=r=48000:cl=stereo:d={pre_sil:.3f}[s{idx}]")
        filter_parts.append(
            f"[{idx}:a]atrim=start={t_s:.3f}:end={t_e:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"highpass=f=85,lowpass=f=13500,afftdn=nf=-26,"
            f"acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=1.5,"
            f"loudnorm=I=-16:TP=-1.5:LRA=9,"
            f"aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=0.02,afade=t=out:st={max(0.05, dur - 0.04):.3f}:d=0.04,"
            f"atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[v{idx}]"
        )
        concat_labels.extend([f"[s{idx}]", f"[v{idx}]"])

    tail_dur = 2.600
    filter_parts.append(f"anullsrc=r=48000:cl=stereo:d={tail_dur:.3f}[stail]")
    concat_labels.append("[stail]")
    filter_parts.append(
        "".join(concat_labels)
        + f"concat=n={len(concat_labels)}:v=0:a=1,aresample=48000,alimiter=limit=0.95,"
        f"atrim=duration={TOTAL_FRAMES / FPS:.3f},asetpts=PTS-STARTPTS[aout]"
    )
    print("[Modal Video] Mastering 4 voiceover tracks to -16 LUFS WAV...", flush=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            *ff_audio_inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            master_wav_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    vol_res = subprocess.run(
        ["ffmpeg", "-i", master_wav_path, "-af", "volumedetect", "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    vol_summary = " | ".join(
        ln.strip() for ln in vol_res.splitlines() if "mean_volume" in ln or "max_volume" in ln
    )
    print(f"[Modal Video] Mastered WAV check: {vol_summary}", flush=True)

    # Start ffmpeg encoder process piping raw RGB24 1280x720@24fps + mastered stereo WAV
    out_mp4_path = "/tmp/walkthrough.mp4"
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-i", master_wav_path,
        "-shortest",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "21",
        "-maxrate", "2800k",
        "-bufsize", "5600k",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "160k",
        "-ar", "48000",
        "-ac", "2",
        "-movflags", "+faststart",
        out_mp4_path,
    ]
    ff_log = open("/tmp/ffmpeg.log", "wb")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=ff_log, stderr=subprocess.STDOUT)
    assert proc.stdin is not None

    # Contact sheet samples aligned across exact audio-synced beats (2,616 frames = 109.000 s)
    sample_indices = {
        72: ("0:03 Hook + Title", "b1_title"),
        220: ("0:09 Alley Clean Orbit", None),
        380: ("0:15 Puddle & God-Rays", "b2_puddle"),
        495: ("0:20 Noir Rift Beam & Slats", None),
        568: ("0:23 Noir Rift Swap A<->B", None),
        720: ("0:30 Built From Scratch & Pipeline", "b3_pipeline"),
        990: ("0:41 BVH/Math + BVH Cost", "b4_math_bvh"),
        1160: ("0:48 Normals / Area Shadow View", None),
        1245: ("0:51 6-Panel Ablation Grid", "b5_ablation"),
        1425: ("0:59 Cross-Hatching + Ben-Day", None),
        1650: ("1:08 3-Way Split Comparison", "b6_three_way"),
        1798: ("1:14 Watercolor Style Vibe", None),
        1935: ("1:20 Campanile .ply Relighting", "b7_ply"),
        2140: ("1:29 L40S Rift + Scaling Chart", "b7_bench"),
        2435: ("1:41 Alley On Twos (12 FPS)", None),
        2555: ("1:46 Closing Card & Hold", "b8_finale"),
    }
    captured_contact: list[tuple[str, Image.Image]] = []
    spot_pngs: dict[str, bytes] = {}

    prev_frame: Image.Image | None = None
    on_twos_cached_arr: np.ndarray | None = None
    dim_bg_cache: dict[int, Image.Image] = {}

    def get_dim_bg_slow(frame_i: int) -> Image.Image:
        # Smooth slow orbit quantized every 4 frames then linearly blended cleanly & fast
        key = frame_i // 4
        if key not in dim_bg_cache:
            dim_bg_cache.clear()
            az = 0.08 + 0.28 * ((frame_i % 400) / 400.0)
            dim_bg_cache[key] = make_dim_alley_bg(az=az, el=0.14, time_sec=frame_i / FPS)
        return dim_bg_cache[key]

    print(f"[Modal Video] Rendering {TOTAL_FRAMES} frames ({TOTAL_FRAMES / FPS:.1f}s @ {FPS}fps)...", flush=True)

    for f in range(TOTAL_FRAMES):
        t_sec = f / FPS
        frame_img: Image.Image

        # ================================================================
        # BEAT 1 (0:00.0 - 0:12.2, f = 0..292): Opening Hook
        # ================================================================
        if f < 293:
            u = smooth(f / 292.0)
            cam = OrbitCam(
                target=(-0.06, 1.12, -0.85),
                distance=lerp(5.25, 4.65, u),
                azimuth=lerp(-0.04, 0.34, u),
                elevation=lerp(0.16, 0.10, u),
                fov_deg=52.0,
            )
            p = make_scene_params("alley")
            arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
            frame_img = Image.fromarray(arr, mode="RGB")

            # Clean title overlay fade-in 0.5-1.3s, hold, fade-out 5.4-6.6s
            title_alpha = 0.0
            if 0.5 <= t_sec < 1.3:
                title_alpha = smooth((t_sec - 0.5) / 0.8)
            elif 1.3 <= t_sec < 5.4:
                title_alpha = 1.0
            elif 5.4 <= t_sec < 6.6:
                title_alpha = 1.0 - smooth((t_sec - 5.4) / 1.2)

            if title_alpha > 0.02:
                ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                a_bg = int(205 * title_alpha)
                a_fg = int(255 * title_alpha)
                a_mut = int(225 * title_alpha)
                bx0, by0, bx1, by1 = 76, 488, 1020, 672
                od.rounded_rectangle(
                    [bx0, by0, bx1, by1],
                    radius=16,
                    fill=(9, 13, 25, a_bg),
                    outline=(CYAN[0], CYAN[1], CYAN[2], int(210 * title_alpha)),
                    width=2,
                )
                od.text((bx0 + 28, by0 + 20), "UC BERKELEY  ·  CS 184 / 284A FINAL PROJECT", font=F_XS_B, fill=(*CYAN, a_fg))
                od.text((bx0 + 28, by0 + 42), "Ray-Tracing Into the Spider-Verse", font=F_TITLE_LG, fill=(*WHITE, a_fg))
                od.text(
                    (bx0 + 28, by0 + 100),
                    "Volumetric 3D Gaussian Brushstrokes & Stylized Light Transport",
                    font=F_SUB,
                    fill=(*INDIGO, a_fg),
                )
                od.text(
                    (bx0 + 28, by0 + 136),
                    "Carter Capetz  ·  Charlie Herbst  ·  Serdar Akin  ·  Steven Millan-Villegas",
                    font=F_BODY,
                    fill=(*MUTED, a_mut),
                )
                frame_img = composite_rgba(frame_img, ov)

        # ================================================================
        # BEAT 2 (0:12.2 - 0:24.4, f = 293..585): Puddles, Steam & Noir Rift
        # ================================================================
        elif f < 586:
            lf = f - 293
            if lf < 178:
                u = smooth(lf / 177.0)
                cam = OrbitCam(
                    target=(-0.04, 0.80, -1.25),
                    distance=lerp(4.70, 4.15, u),
                    azimuth=lerp(-0.22, 0.02, u),
                    elevation=lerp(0.14, 0.055, u),
                    fov_deg=52.0,
                )
                p = make_scene_params("alley")
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                draw_pill(
                    frame_img,
                    "NEON ALLEY · ORGANIC SDF PUDDLE MIRRORS & STEAM GOD-RAYS",
                    28,
                    HEIGHT - 24,
                    CYAN,
                    anchor="bl",
                    subtext="64B Gaussian Brushstrokes · Secondary mirror + volumetric shadow rays",
                )
            elif lf < 255:
                u = smooth((lf - 178) / 76.0)
                cam = OrbitCam(
                    target=(0.32, 0.96, 0.55),
                    distance=lerp(3.65, 3.25, u),
                    azimuth=lerp(0.34, 0.64, u),
                    elevation=lerp(0.22, 0.28, u),
                    fov_deg=48.0,
                )
                p = make_scene_params("noirportal")
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf - 178 < 8 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf - 178 + 1) / 8.0)
                draw_pill(
                    frame_img,
                    "NOIR RIFT · DIMENSION B SHUTTER LIGHT SPILLING INTO ARCANE GALLERY",
                    28,
                    HEIGHT - 24,
                    MAGENTA,
                    anchor="bl",
                    subtext="Dual-world BVH portal · Arcane Oil outside <-> 1933 Spider-Noir inside",
                )
            else:
                u = smooth((lf - 255) / 37.0)
                cam = OrbitCam(
                    target=(0.15, 1.48, -0.55),
                    distance=lerp(4.55, 4.35, u),
                    azimuth=lerp(0.14, 0.30, u),
                    elevation=lerp(0.13, 0.16, u),
                    fov_deg=50.0,
                )
                p = make_scene_params("noirportal")
                p.vibe_preset = "noir"
                p.portal_world_b_vibe = "arcane"
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf - 255 < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf - 255 + 1) / 6.0)
                draw_pill(
                    frame_img,
                    "SWAP A <-> B · NOIR GALLERY RECEIVING WARM ARCANE LIGHT SPILL",
                    28,
                    HEIGHT - 24,
                    AMBER,
                    anchor="bl",
                    subtext="Zero portal stencil passes · Runtime shader + world-clipping inversion",
                )

        # ================================================================
        # BEAT 3 (0:24.4 - 0:36.25, f = 586..869): Why RT & Zero Starter
        # ================================================================
        elif f < 870:
            lf = f - 586
            frame_img = get_dim_bg_slow(f).copy()
            d = ImageDraw.Draw(frame_img)

            # Header
            d.text((52, 28), "WHY RAY TRACING?  &  100% BUILT FROM SCRATCH", font=F_TITLE_MD, fill=WHITE)
            d.text(
                (52, 64),
                "Zero starter ray-tracing code · Zero external 3D/rendering libraries · Dual WebGPU + CUDA implementation",
                font=F_SUB,
                fill=CYAN,
            )

            # Top-Left: Authentic package.json card
            d.rounded_rectangle([52, 106, 612, 412], radius=14, fill=(11, 17, 30), outline=CYAN, width=2)
            d.text((74, 120), "package.json  (Total External Dependencies)", font=F_BODY_B, fill=CYAN)
            d.line([(74, 148), (590, 148)], fill=(36, 52, 82), width=1)
            py = 154
            for idx, ln in enumerate(pkg_lines):
                hi_dep = '"@webgpu/types"' in ln or '"typescript"' in ln or '"vite"' in ln
                c_ln = AMBER if hi_dep else (165, 243, 252) if idx in (11, 12, 13, 14, 15) else MUTED
                d.text((76, py), ln, font=F_MONO_XS, fill=c_ln)
                py += 12
            # Badge at bottom of card
            d.rounded_rectangle([74, 366, 590, 398], radius=8, fill=(22, 34, 58), outline=AMBER, width=1)
            d.text((88, 375), "Only external asset: public/samples/berkeley_campanile.ply", font=F_SM_B, fill=AMBER)

            # Top-Right: Rasterization vs Ray Tracing Comparison
            d.rounded_rectangle([636, 106, 1228, 412], radius=14, fill=(14, 19, 34), outline=MAGENTA, width=2)
            d.text((660, 120), "SCREEN-SPACE 3DGS  VS.  OUR VOLUMETRIC RAY TRACER", font=F_BODY_B, fill=MAGENTA)
            d.line([(660, 148), (1204, 148)], fill=(48, 42, 74), width=1)
            bullets = [
                ("Rasterized 3DGS (Kerbl et al.):", "View-only splat sorting -> no secondary shadow, mirror, or portal rays", (148, 163, 184)),
                ("Post-Process 2D Comic Filters:", "Screen-aligned dots & hatching swim visibly during camera motion", (248, 113, 113)),
                ("Our Analytic BVH Ray Tracer:", "Secondary mirror reflections, jittered area shadows & 1-bounce neon GI", CYAN),
                ("World-Locked Brushstrokes:", "Shortest-axis normals + tangent frames lock ink in 3D space (zero UV)", WHITE),
                ("Bit-Matched Dual Backends:", "TypeScript + WebGPU (WGSL) on Apple M2  <->  CUDA sm_89 on Modal L40S", INDIGO),
            ]
            by = 162
            for b_head, b_desc, b_col in bullets:
                d.ellipse([660, by + 5, 668, by + 13], fill=b_col)
                d.text((680, by), b_head, font=F_BODY_B, fill=b_col)
                d.text((680, by + 20), b_desc, font=F_SM, fill=MUTED)
                by += 47

            # Bottom Animated 5-Stage Compute Pipeline
            d.rounded_rectangle([52, 434, 1228, 682], radius=14, fill=(10, 15, 28), outline=(54, 74, 112), width=2)
            d.text((74, 450), "5-STAGE FROM-SCRATCH COMPUTE PIPELINE  (SHARED 32-BYTE OCTAHEDRAL G-BUFFER)", font=F_BODY_B, fill=WHITE)
            active_pipe = int((lf / 284.0) * 5.0) % 5
            stages = [
                ("1. SCENE & SAH-BVH", "64B Strokes + Dual Roots", "16-bin in-place build", CYAN),
                ("2. PRIMARY KERNEL", "3-Sigma Ellipsoid + erf()", "K=16 Buffer, 64-Stack", (56, 189, 248)),
                ("3. DECOMPOSED SHADE", "Area Shadows V + Hatch", "Puddle Mirror + GI + Portal", MAGENTA),
                ("4. VOLUMETRIC PASS", "Beer-Lambert Steam Fog", "Shadow-Sliced God-Rays", INDIGO),
                ("5. BLIT / ACES / TAA", "CMYK Focal Print DoF", "Comic / 3-Way / On Twos", AMBER),
            ]
            sx = 74
            sw = 204
            for i, (st_t, st_1, st_2, st_c) in enumerate(stages):
                on = i == active_pipe
                bg = (22, 34, 60) if on else (15, 22, 39)
                bd = st_c if on else (50, 68, 102)
                d.rounded_rectangle([sx, 490, sx + sw, 618], radius=10, fill=bg, outline=bd, width=(3 if on else 1))
                d.text((sx + 12, 506), st_t, font=F_SM_B, fill=st_c)
                d.text((sx + 12, 536), st_1, font=F_SM_B, fill=WHITE)
                d.text((sx + 12, 562), st_2, font=F_SM, fill=MUTED)
                if i < 4:
                    ax0, ax1, ay = sx + sw + 3, sx + sw + 22, 554
                    ac = CYAN if on else (75, 96, 130)
                    d.line([(ax0, ay), (ax1, ay)], fill=ac, width=3)
                    d.polygon([(ax1, ay), (ax1 - 7, ay - 5), (ax1 - 7, ay + 5)], fill=ac)
                sx += sw + 25
            d.text(
                (74, 638),
                "Bit-for-bit shared struct & shader logic across WebGPU compute kernels and NVIDIA CUDA (sm_89).",
                font=F_BODY,
                fill=MUTED,
            )
            if lf < 8 and prev_frame is not None:
                frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 8.0)

        # ================================================================
        # BEAT 4 (0:36.25 - 0:50.65, f = 870..1215): BVH & Analytic Math
        # ================================================================
        elif f < 1216:
            lf = f - 870
            # Left 536x720 animated math board synced to Clip 2 opening
            if lf < 166:
                stage_idx, u_p = 0, lf / 165.0
            elif lf < 262:
                stage_idx, u_p = 1, (lf - 166) / 95.0
            else:
                stage_idx, u_p = 2, (lf - 262) / 83.0

            left_board = make_math_board(stage_idx, u_p)

            # Right 744x720 live orbiting Neon Alley cycling debug modes aligned to math stages
            u_cam = smooth(lf / 345.0)
            cam = OrbitCam(
                target=(-0.06, 1.08, -0.85),
                distance=lerp(5.0, 4.6, u_cam),
                azimuth=lerp(0.06, 0.30, u_cam),
                elevation=0.14,
                fov_deg=50.0,
            )
            if lf < 83:
                dbg_slot = 0
            elif lf < 166:
                dbg_slot = 1
            elif lf < 262:
                dbg_slot = 2
            else:
                dbg_slot = 3
            dbg_modes = [
                (0, "VIEW: 3D COMIC LIT RENDER", "Final analytic K=16 integration + lighting", CYAN),
                (4, "DEBUG VIEW: SAH-BVH TRAVERSAL COST", "Blue <=25 nodes -> Green ~70 -> Red >=140 BVH steps/ray", INDIGO),
                (1, "DEBUG VIEW: ANALYTIC STROKE NORMALS", "Shortest-scale axis e_min oriented outward (no meshes!)", MAGENTA),
                (3, "DEBUG VIEW: JITTERED AREA SHADOWS (V)", "Shadow visibility V in [0,1] from stochastic BVH rays", AMBER),
            ]
            dbg_id, dbg_title, dbg_sub, dbg_col = dbg_modes[dbg_slot]
            p = make_scene_params("alley")
            p.debug_mode = dbg_id
            arr_r, _ = render_rt(744, HEIGHT, cam, p, time_sec=t_sec, spp=2)
            right_view = Image.fromarray(arr_r, mode="RGB")

            frame_img = Image.new("RGB", (WIDTH, HEIGHT), (10, 15, 28))
            frame_img.paste(left_board, (0, 0))
            frame_img.paste(right_view, (536, 0))
            ImageDraw.Draw(frame_img).line([(536, 0), (536, HEIGHT)], fill=CYAN, width=2)
            draw_pill(frame_img, dbg_title, 558, HEIGHT - 22, dbg_col, anchor="bl", subtext=dbg_sub)
            if lf < 8 and prev_frame is not None:
                frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 8.0)

        # ================================================================
        # BEAT 5 (0:50.65 - 1:04.85, f = 1216..1556): Decomposed Lighting
        # ================================================================
        elif f < 1557:
            lf = f - 1216
            if lf < 58:
                frame_img = ablation_board_img.copy()
                if lf < 8 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 8.0)
            else:
                lf2 = lf - 58  # 283 frames
                u = smooth(lf2 / 282.0)
                cam = OrbitCam(
                    target=(-0.06, 1.08, -0.85),
                    distance=lerp(4.90, 4.35, u),
                    azimuth=lerp(0.04, 0.28, u),
                    elevation=lerp(0.14, 0.10, u),
                    fov_deg=52.0,
                )
                p = make_scene_params("alley")
                if lf2 < 48:
                    step_idx = 0
                    p.style_mode = 2
                    p.enable_gouache = p.enable_hatching = p.enable_benday = False
                    p.enable_ink_outlines = p.enable_cmyk_dof = p.enable_neon_rims = False
                    p.enable_reflections = p.enable_god_rays = p.enable_neon_gi = False
                    lbl = "STAGE 1: PHOTOREALISTIC ANALYTIC 3DGS (erf() + AREA SHADOWS)"
                elif lf2 < 98:
                    step_idx = 1
                    p.style_mode = 0
                    p.enable_gouache = True
                    p.enable_hatching = p.enable_benday = p.enable_ink_outlines = False
                    p.enable_cmyk_dof = p.enable_neon_rims = False
                    p.enable_reflections = p.enable_god_rays = p.enable_neon_gi = False
                    lbl = "STAGE 2: + DIFFUSE -> STEPPED GOUACHE & INDIGO SHADOW SHIFT"
                elif lf2 < 175:
                    step_idx = 2
                    p.style_mode = 0
                    p.enable_gouache = p.enable_hatching = True
                    p.enable_benday = p.enable_ink_outlines = p.enable_cmyk_dof = False
                    p.enable_neon_rims = p.enable_reflections = p.enable_god_rays = p.enable_neon_gi = False
                    lbl = "STAGE 3: + AREA SHADOW V -> 3D TANGENT-SPACE CROSS-HATCHING"
                elif lf2 < 230:
                    step_idx = 3
                    p.style_mode = 0
                    p.enable_gouache = p.enable_hatching = p.enable_benday = True
                    p.enable_ink_outlines = p.enable_neon_rims = True
                    p.enable_cmyk_dof = p.enable_reflections = p.enable_god_rays = p.enable_neon_gi = False
                    lbl = "STAGE 4: + SPECULAR -> 3D BEN-DAY HALFTONES & INK OUTLINES"
                else:
                    step_idx = 4
                    lbl = "STAGE 5 & 6: + PUDDLE MIRRORS, GOD-RAYS, 1-BOUNCE NEON GI & CMYK DoF"

                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf2 < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf2 + 1) / 6.0)

                # Clean 5-chip progress strip along bottom
                ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                od.rounded_rectangle([24, HEIGHT - 90, WIDTH - 24, HEIGHT - 16], radius=12, fill=(10, 14, 26, 214), outline=(56, 74, 108, 220), width=2)
                od.text((42, HEIGHT - 80), lbl, font=F_BODY_B, fill=CYAN)
                chip_names = ["1. Photo 3DGS", "2. Gouache + Indigo", "3. 3D Cross-Hatch", "4. Ben-Day & Ink", "5. Mirrors + GI + CMYK"]
                cx = 42
                cw = 232
                for ci, cname in enumerate(chip_names):
                    active = ci == step_idx
                    done = ci < step_idx
                    cfill = (34, 211, 238, 220) if active else ((30, 58, 92, 190) if done else (20, 28, 46, 180))
                    ctext = (9, 14, 26, 255) if active else ((220, 240, 255, 240) if done else (140, 155, 180, 220))
                    od.rounded_rectangle([cx, HEIGHT - 50, cx + cw, HEIGHT - 24], radius=7, fill=cfill)
                    od.text((cx + 12, HEIGHT - 44), cname, font=F_SM_B, fill=ctext)
                    cx += cw + 10
                frame_img = composite_rgba(frame_img, ov)

        # ================================================================
        # BEAT 6 (1:04.85 - 1:17.95, f = 1557..1870): 3-Way, Vibes, Portal
        # ================================================================
        elif f < 1871:
            lf = f - 1557
            if lf < 195:
                # 6a: 3-way split comparison while orbiting
                u = smooth(lf / 194.0)
                cam = OrbitCam(
                    target=(-0.06, 1.08, -0.85),
                    distance=lerp(4.90, 4.35, u),
                    azimuth=lerp(-0.04, 0.40, u),
                    elevation=lerp(0.13, 0.11, u),
                    fov_deg=52.0,
                )
                p = make_scene_params("alley")
                p.style_mode = 1  # 3-way split
                sweep = 0.08 * math.sin(u * math.pi * 2.0)
                p.split_x1 = 0.31 + sweep
                p.split_x2 = 0.65 + sweep
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 6.0)

                x1_px = int(p.split_x1 * WIDTH)
                x2_px = int(p.split_x2 * WIDTH)
                draw_pill(frame_img, "PHOTO 3DGS", max(14, x1_px // 2), 20, MUTED, anchor="tc")
                draw_pill(frame_img, "NAIVE 2D FILTER (SWIMS)", (x1_px + x2_px) // 2, 20, (248, 113, 113), anchor="tc")
                draw_pill(frame_img, "3D RAY-TRACED COMIC (LOCKED)", min(WIDTH - 140, (x2_px + WIDTH) // 2), 20, CYAN, anchor="tc")

            elif lf < 252:
                # 6b: Rapid Style Vibes (Arcane Oil -> Noir Ink -> Watercolor)
                lf_v = lf - 195
                u = smooth(lf_v / 56.0)
                cam = OrbitCam(
                    target=(-0.06, 1.08, -0.85),
                    distance=lerp(4.75, 4.45, u),
                    azimuth=lerp(0.10, 0.30, u),
                    elevation=0.13,
                    fov_deg=52.0,
                )
                p = make_scene_params("alley")
                if lf_v < 19:
                    p.vibe_preset = "arcane"
                    v_title, v_sub, v_col = "STYLE PRESET: ARCANE OIL", "Soft 5-band painterly smoothsteps + petrol-teal shadows", INDIGO
                elif lf_v < 38:
                    p.vibe_preset = "noir"
                    v_title, v_sub, v_col = "STYLE PRESET: SPIDER-NOIR INK", "High-contrast monochrome ink preserving neon accents", MAGENTA
                else:
                    p.vibe_preset = "watercolor"
                    v_title, v_sub, v_col = "STYLE PRESET: WATERCOLOR WASH", "Soft wet pigment edges + Prussian/plum ink blooms", CYAN
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                draw_pill(frame_img, v_title, 28, HEIGHT - 24, v_col, anchor="bl", subtext=v_sub)

            else:
                # 6c: Selective Cross-Portal Light Filters on Noir Rift (1, 2, 3)
                lf_p = lf - 252
                u = smooth(lf_p / 61.0)
                cam = OrbitCam(
                    target=(0.34, 0.96, 0.50),
                    distance=lerp(3.55, 3.25, u),
                    azimuth=lerp(0.42, 0.62, u),
                    elevation=0.26,
                    fov_deg=48.0,
                )
                p = make_scene_params("noirportal")
                if lf_p < 21:
                    p.portal_light_filter = 1
                    f_title, f_sub, f_col = "PORTAL FILTER 1: CHROMA GATE", "Transfers Noir monochrome palette while keeping Arcane luminance", CYAN
                elif lf_p < 42:
                    p.portal_light_filter = 2
                    f_title, f_sub, f_col = "PORTAL FILTER 2: INK & HALFTONE ONLY", "Passes crisp Ben-Day dots + hatching lines through portal beam", MAGENTA
                else:
                    p.portal_light_filter = 3
                    f_title, f_sub, f_col = "PORTAL FILTER 3: SHADOW & GOD-RAY VALVE", "Blocks brightening; transmits crisp Venetian cast shadows & rays", AMBER
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                draw_pill(frame_img, f_title, 28, HEIGHT - 24, f_col, anchor="bl", subtext=f_sub)

        # ================================================================
        # BEAT 7 (1:17.95 - 1:33.85, f = 1871..2252): .PLY & L40S Benchmarks
        # ================================================================
        elif f < 2253:
            lf = f - 1871
            if lf < 138:
                u = smooth(lf / 137.0)
                cam = OrbitCam(
                    target=(0.0, 1.25, 0.0),
                    distance=lerp(4.45, 3.95, u),
                    azimuth=lerp(0.22, 0.78, u),
                    elevation=lerp(0.24, 0.14, u),
                    fov_deg=46.0,
                )
                p = make_scene_params("ply")
                l_ang = lerp(0.35, 2.75, u)
                p.light_pos = (3.1 * math.cos(l_ang), 4.15, 3.1 * math.sin(l_ang))
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 6.0)
                draw_pill(
                    frame_img,
                    "REAL 3DGS SCAN: BERKELEY CAMPANILE (.PLY) DYNAMIC RELIGHTING",
                    28,
                    HEIGHT - 24,
                    AMBER,
                    anchor="bl",
                    subtext="12,060 Gaussians · Baked Spherical Harmonics stripped · Live orbiting area light + plinth mirror",
                )
            else:
                lf2 = lf - 138  # 244 frames
                u = smooth(lf2 / 243.0)
                cam = OrbitCam(
                    target=(0.15, 1.48, -0.55),
                    distance=lerp(4.75, 4.30, u),
                    azimuth=lerp(0.14, 0.34, u),
                    elevation=lerp(0.12, 0.16, u),
                    fov_deg=50.0,
                )
                p = make_scene_params("noirportal")
                arr_l, st = render_rt(640, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.new("RGB", (WIDTH, HEIGHT), (10, 15, 28))
                frame_img.paste(Image.fromarray(arr_l, mode="RGB"), (0, 0))
                frame_img.paste(bench_right_img, (640, 0))
                ImageDraw.Draw(frame_img).line([(640, 0), (640, HEIGHT)], fill=CYAN, width=2)
                draw_pill(
                    frame_img,
                    "LIVE NOIR RIFT · MODAL NVIDIA L40S",
                    22,
                    HEIGHT - 22,
                    CYAN,
                    anchor="bl",
                    subtext="1280x800 Full Pass: 6.9 ms TS  |  867.7 M rays/s  |  45,539 prims",
                )
                if lf2 < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf2 + 1) / 6.0)

        # ================================================================
        # BEAT 8 (1:33.85 - 1:49.00, f = 2253..2615): Finale & Closing Card
        # ================================================================
        else:
            lf = f - 2253  # 363 frames
            if lf < 41:
                u = smooth(lf / 40.0)
                cam = OrbitCam(
                    target=(-0.05, 1.35, -1.25),
                    distance=lerp(5.25, 4.75, u),
                    azimuth=lerp(0.04, 0.24, u),
                    elevation=lerp(0.13, 0.08, u),
                    fov_deg=48.0,
                )
                p = make_scene_params("midnight")
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                if lf < 6 and prev_frame is not None:
                    frame_img = Image.blend(prev_frame, frame_img, (lf + 1) / 6.0)
                draw_pill(frame_img, "MIDNIGHT BACK-ALLEY · LOW-KEY S-PUDDLE REFLECTIONS", 28, HEIGHT - 24, INDIGO, anchor="bl")
            elif lf < 82:
                u = smooth((lf - 41) / 40.0)
                cam = OrbitCam(
                    target=(0.0, 1.55, -0.85),
                    distance=lerp(4.65, 4.20, u),
                    azimuth=lerp(-0.04, 0.34, u),
                    elevation=0.11,
                    fov_deg=50.0,
                )
                p = make_scene_params("portal")
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                draw_pill(frame_img, "MULTIVERSE PORTAL · ARCANE <-> SPIDER-VERSE PARALLAX", 28, HEIGHT - 24, CYAN, anchor="bl")
            elif lf < 123:
                u = smooth((lf - 82) / 40.0)
                cam = OrbitCam(
                    target=(0.15, 1.48, -0.55),
                    distance=lerp(4.65, 4.35, u),
                    azimuth=lerp(0.12, 0.38, u),
                    elevation=0.14,
                    fov_deg=50.0,
                )
                p = make_scene_params("noirportal")
                arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=t_sec, spp=3)
                frame_img = Image.fromarray(arr, mode="RGB")
                draw_pill(frame_img, "NOIR RIFT · ARCANE PILTOVER <-> 1933 SPIDER-NOIR", 28, HEIGHT - 24, MAGENTA, anchor="bl")
            elif lf < 215:
                # Authentic Spider-Verse On Twos (12 FPS stepped motion through "awesome CS 184 capstone")
                sub_f = lf - 123
                stepped_f = (sub_f // 2) * 2
                if sub_f % 2 == 0 or on_twos_cached_arr is None:
                    u = smooth(stepped_f / 91.0)
                    cam = OrbitCam(
                        target=(-0.06, 1.08, -0.85),
                        distance=lerp(4.90, 4.40, u),
                        azimuth=lerp(0.06, 0.34, u),
                        elevation=lerp(0.14, 0.11, u),
                        fov_deg=52.0,
                    )
                    p = make_scene_params("alley")
                    on_twos_cached_arr, _ = render_rt(WIDTH, HEIGHT, cam, p, time_sec=(2253 + 123 + stepped_f) / FPS, spp=3)
                frame_img = Image.fromarray(on_twos_cached_arr, mode="RGB")
                draw_pill(
                    frame_img,
                    "ON TWOS CADENCE (12 FPS STEPPED MOTION)",
                    28,
                    HEIGHT - 24,
                    AMBER,
                    anchor="bl",
                    subtext="Authentic Sony Imageworks 2-frame motion hold over live 3D ray tracing",
                )
            else:
                # Closing slide (1:42.8 - 1:49.0, 148 frames + clean 12-frame tail fade to dark)
                lf_c = lf - 215
                alpha_card = smooth(min(1.0, lf_c / 16.0))
                bg = get_dim_bg_slow(f).copy()
                ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                cx0, cy0, cx1, cy1 = 150, 120, WIDTH - 150, HEIGHT - 120
                od.rounded_rectangle(
                    [cx0, cy0, cx1, cy1],
                    radius=22,
                    fill=(10, 15, 29, int(226 * alpha_card)),
                    outline=(CYAN[0], CYAN[1], CYAN[2], int(215 * alpha_card)),
                    width=2,
                )
                fg = int(255 * alpha_card)
                mu = int(220 * alpha_card)
                od.text((WIDTH // 2, cy0 + 46), "UC BERKELEY  ·  CS 184 / 284A FINAL PROJECT (FALL 2026)", font=F_BODY_B, fill=(*CYAN, fg), anchor="mm")
                od.text((WIDTH // 2, cy0 + 106), "Ray-Tracing Into the Spider-Verse", font=F_TITLE_LG, fill=(*WHITE, fg), anchor="mm")
                od.text((WIDTH // 2, cy0 + 154), "Volumetric 3D Gaussian Brushstrokes & Stylized Light Transport", font=F_SUB, fill=(*INDIGO, fg), anchor="mm")
                od.line([(cx0 + 110, cy0 + 196), (cx1 - 110, cy0 + 196)], fill=(56, 76, 112, int(200 * alpha_card)), width=2)
                od.text((WIDTH // 2, cy0 + 236), "Carter Capetz  ·  Charlie Herbst  ·  Serdar Akin  ·  Steven Millan-Villegas", font=F_H2, fill=(*WHITE, fg), anchor="mm")
                od.rounded_rectangle([cx0 + 120, cy0 + 278, cx1 - 120, cy0 + 342], radius=12, fill=(17, 27, 48, int(230 * alpha_card)), outline=(MAGENTA[0], MAGENTA[1], MAGENTA[2], int(200 * alpha_card)), width=2)
                od.text((WIDTH // 2, cy0 + 298), "Live Report & Gallery:  https://charlieherbst331.github.io/spiderverse-gaussian-rt/", font=F_MONO_B, fill=(*CYAN, fg), anchor="mm")
                od.text((WIDTH // 2, cy0 + 324), "Source Code (100% From Scratch):  github.com/CharlieHerbst331/spiderverse-gaussian-rt", font=F_MONO_SM, fill=(*MUTED, mu), anchor="mm")
                od.text((WIDTH // 2, cy0 + 392), "Built with TypeScript + WebGPU (WGSL)  &  CUDA (sm_89) on Modal NVIDIA L40S  ·  Thank You!", font=F_BODY, fill=(*AMBER, fg), anchor="mm")
                frame_img = composite_rgba(bg, ov)
                if lf >= 350:
                    fade_tail = max(0.0, 1.0 - (lf - 350) / 12.0)
                    frame_img = Image.blend(Image.new("RGB", (WIDTH, HEIGHT), (5, 7, 14)), frame_img, fade_tail)

        prev_frame = frame_img
        if f in sample_indices:
            lbl_c, spot_name = sample_indices[f]
            captured_contact.append((lbl_c, frame_img.copy()))
            if spot_name:
                b_io = io.BytesIO()
                frame_img.save(b_io, format="PNG")
                spot_pngs[spot_name] = b_io.getvalue()

        proc.stdin.write(frame_img.tobytes())
        if (f + 1) % 300 == 0 or f == TOTAL_FRAMES - 1:
            print(f"[Modal Video] Encoded {f + 1}/{TOTAL_FRAMES} frames ({time.time() - t_job_start:.1f}s)", flush=True)

    proc.stdin.flush()
    proc.stdin.close()
    rc_ff = proc.wait()
    ff_log.close()
    if rc_ff != 0:
        with open("/tmp/ffmpeg.log", "r", encoding="utf-8", errors="replace") as lf:
            raise RuntimeError(f"ffmpeg failed ({rc_ff}): {lf.read()[-2000:]}")

    lib.rt_free()

    # Run ffprobe to confirm exact specs
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt",
            "-of",
            "json",
            out_mp4_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    # Build 4x4 contact sheet (2560 x 1440)
    cw, ch = 640, 360
    sheet = Image.new("RGB", (cw * 4, ch * 4), (10, 14, 24))
    sd = ImageDraw.Draw(sheet)
    for idx, (lbl_c, thumb) in enumerate(captured_contact):
        col_i = idx % 4
        row_i = idx // 4
        px, py = col_i * cw, row_i * ch
        sheet.paste(thumb.resize((cw, ch), Image.Resampling.LANCZOS), (px, py))
        sd.rectangle([px + 8, py + 8, px + 340, py + 34], fill=(10, 14, 26))
        sd.text((px + 14, py + 13), lbl_c, font=F_BODY_B, fill=CYAN)

    sheet_io = io.BytesIO()
    sheet.save(sheet_io, format="PNG", optimize=True)

    with open(out_mp4_path, "rb") as f_mp4:
        mp4_bytes = f_mp4.read()

    print(f"[Modal Video] Done in {time.time() - t_job_start:.1f}s! MP4 size={len(mp4_bytes):,} bytes", flush=True)
    return {
        "mp4_bytes": mp4_bytes,
        "contact_sheet_png": sheet_io.getvalue(),
        "spot_pngs": spot_pngs,
        "ffprobe": probe,
        "audio_vol": vol_summary,
        "elapsed_sec": round(time.time() - t_job_start, 2),
    }


@app.local_entrypoint()
def main() -> None:
    scenes_compressed: dict[str, bytes] = {}
    for name in ("alley", "noirportal", "portal", "midnight", "ply"):
        p = os.path.join(SCRATCH_SCENES_DIR, f"{name}.bin")
        with open(p, "rb") as f:
            raw = f.read()
        scenes_compressed[name] = zlib.compress(raw, level=6)
        print(f"[local] Packed {name}.bin: raw={len(raw):,} B -> zlib={len(scenes_compressed[name]):,} B")

    vo_files = [
        "uploaded_media_3_1796624830314.m4a",  # Clip 1: channing way
        "uploaded_media_2_1796624830314.m4a",  # Clip 2: channing way 2
        "uploaded_media_0_1796624830314.m4a",  # Clip 3: university 24
        "uploaded_media_1_1796624830314.m4a",  # Clip 4: university 29
    ]
    vo_compressed: list[bytes] = []
    for vf in vo_files:
        vp = os.path.join(UPLOADED_AUDIO_DIR, vf)
        with open(vp, "rb") as f:
            vraw = f.read()
        vo_compressed.append(zlib.compress(vraw, level=6))
        print(f"[local] Packed VO {vf}: raw={len(vraw):,} B -> zlib={len(vo_compressed[-1]):,} B")

    with open(os.path.join(REPO_ROOT, "docs/images/benchmark_scaling.png"), "rb") as f:
        bench_z = zlib.compress(f.read(), level=6)
    with open(os.path.join(REPO_ROOT, "package.json"), "rb") as f:
        pkg_z = zlib.compress(f.read(), level=6)

    res = render_video.remote(
        {
            "scenes": scenes_compressed,
            "voiceovers": vo_compressed,
            "benchmark_scaling": bench_z,
            "package_json": pkg_z,
        }
    )

    os.makedirs(os.path.dirname(OUTPUT_MP4), exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    with open(OUTPUT_MP4, "wb") as f:
        f.write(res["mp4_bytes"])
    os.chmod(OUTPUT_MP4, 0o644)

    sheet_path = os.path.join(PREVIEW_DIR, "contact_sheet_16.png")
    with open(sheet_path, "wb") as f:
        f.write(res["contact_sheet_png"])

    for k, data in res["spot_pngs"].items():
        sp_path = os.path.join(PREVIEW_DIR, f"{k}.png")
        with open(sp_path, "wb") as f:
            f.write(data)

    print(f"[local] Saved MP4 ({len(res['mp4_bytes']):,} B) -> {OUTPUT_MP4}")
    print(f"[local] Saved contact sheet -> {sheet_path}")
    print(f"[local] Mastered Audio Check: {res['audio_vol']}")
    print(f"[local] Elapsed on Modal L40S: {res['elapsed_sec']} s")
    print(f"[local] ffprobe:\n{res['ffprobe']}")
