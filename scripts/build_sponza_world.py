#!/usr/bin/env python3
"""
Converts Khronos Crytek Sponza glTF mesh + PBR textures into crisp, watertight
tangent-aligned 3D Gaussian brushstrokes (64-byte packed struct) partitioned into
spatial chunks for WorldChunkManager streaming in WebGPU & Modal CUDA.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CACHE_GLTF_DIR = Path(".cache/sponza_gltf/Models/Sponza/glTF")
OUT_DIR = Path("public/world_chunks/sponza")

CHUNK_SIZE = 6.0
TARGET_SURFACE_SPLATS = 325_000

FLAG_VOLUMETRIC = 1 << 0
FLAG_EMISSIVE = 1 << 1
FLAG_REFLECTIVE = 1 << 2
FLAG_NO_SHADOW_CAST = 1 << 3


def basis_to_quat(
    e1: np.ndarray, e2: np.ndarray, e3: np.ndarray
) -> np.ndarray:
    """Vectorized 3x3 rotation matrix [e1, e2, e3] -> unit quaternion (qx, qy, qz, qw)."""
    m00, m10, m20 = e1[:, 0], e1[:, 1], e1[:, 2]
    m01, m11, m21 = e2[:, 0], e2[:, 1], e2[:, 2]
    m02, m12, m22 = e3[:, 0], e3[:, 1], e3[:, 2]

    n = len(m00)
    qx = np.empty(n, dtype=np.float32)
    qy = np.empty(n, dtype=np.float32)
    qz = np.empty(n, dtype=np.float32)
    qw = np.empty(n, dtype=np.float32)

    trace = m00 + m11 + m22
    c0 = trace > 0.0
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    c2 = (~c0) & (~c1) & (m11 > m22)
    c3 = (~c0) & (~c1) & (~c2)

    if np.any(c0):
        s = np.sqrt(np.maximum(1e-8, trace[c0] + 1.0)) * 2.0
        qw[c0] = 0.25 * s
        qx[c0] = (m21[c0] - m12[c0]) / s
        qy[c0] = (m02[c0] - m20[c0]) / s
        qz[c0] = (m10[c0] - m01[c0]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1e-8, 1.0 + m00[c1] - m11[c1] - m22[c1])) * 2.0
        qw[c1] = (m21[c1] - m12[c1]) / s
        qx[c1] = 0.25 * s
        qy[c1] = (m01[c1] + m10[c1]) / s
        qz[c1] = (m02[c1] + m20[c1]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1e-8, 1.0 + m11[c2] - m00[c2] - m22[c2])) * 2.0
        qw[c2] = (m02[c2] - m20[c2]) / s
        qx[c2] = (m01[c2] + m10[c2]) / s
        qy[c2] = 0.25 * s
        qz[c2] = (m12[c2] + m21[c2]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1e-8, 1.0 + m22[c3] - m00[c3] - m11[c3])) * 2.0
        qw[c3] = (m10[c3] - m01[c3]) / s
        qx[c3] = (m02[c3] + m20[c3]) / s
        qy[c3] = (m12[c3] + m21[c3]) / s
        qz[c3] = 0.25 * s

    q = np.stack([qx, qy, qz, qw], axis=1)
    q /= np.maximum(1e-8, np.linalg.norm(q, axis=1, keepdims=True))
    return q


def build() -> None:
    gltf_path = CACHE_GLTF_DIR / "Sponza.gltf"
    bin_path = CACHE_GLTF_DIR / "Sponza.bin"
    if not gltf_path.exists() or not bin_path.exists():
        raise FileNotFoundError(f"Sponza glTF not cached under {CACHE_GLTF_DIR}")

    g = json.loads(gltf_path.read_text())
    bin_data = bin_path.read_bytes()
    node_scale = np.array(g["nodes"][0].get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
    y_shift = np.array([0.0, 0.02, 0.0], dtype=np.float32)

    def read_acc(idx: int) -> np.ndarray:
        acc = g["accessors"][idx]
        bv = g["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ctype = acc["componentType"]
        dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[ctype]
        comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        count = acc["count"]
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * comps, offset=off)
        return arr.reshape(count, comps) if comps > 1 else arr

    # Pre-decode textures into linear RGB (+ alpha for MASK materials)
    tex_cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    for mat_idx, mat in enumerate(g["materials"]):
        pbr = mat.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture")
        if not bct:
            continue
        img_idx = g["textures"][bct["index"]]["source"]
        img_path = CACHE_GLTF_DIR / g["images"][img_idx]["uri"]
        is_mask = mat.get("alphaMode") == "MASK"
        with Image.open(img_path) as im:
            im = im.convert("RGBA" if is_mask else "RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            rgb_lin = np.power(np.clip(arr[:, :, :3], 0.0, 1.0), 2.2).astype(np.float32)
            alpha = arr[:, :, 3].astype(np.float32) if is_mask else None
            tex_cache[mat_idx] = (rgb_lin, alpha)

    # Pass 1: Collect all triangles & compute per-triangle area weights
    prim_tris = []
    all_weights = []
    min_counts = []
    tri_areas_list = []

    for prim in g["meshes"][0]["primitives"]:
        attrs = prim["attributes"]
        pos = read_acc(attrs["POSITION"]).astype(np.float32) * node_scale + y_shift
        norm = (
            read_acc(attrs["NORMAL"]).astype(np.float32)
            if "NORMAL" in attrs
            else None
        )
        uv = (
            read_acc(attrs["TEXCOORD_0"]).astype(np.float32)
            if "TEXCOORD_0" in attrs
            else None
        )
        idx = read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3)

        p0 = pos[idx[:, 0]]
        p1 = pos[idx[:, 1]]
        p2 = pos[idx[:, 2]]
        e10 = p1 - p0
        e20 = p2 - p0
        cross = np.cross(e10, e20)
        area = 0.5 * np.linalg.norm(cross, axis=1)
        valid = area > 1e-8

        idx = idx[valid]
        area = area[valid]
        p0, p1, p2 = p0[valid], p1[valid], p2[valid]
        cross = cross[valid]
        centroids = (p0 + p1 + p2) * (1.0 / 3.0)

        # Prioritize interior atrium/courtyard detail over hidden outer walls/roof
        in_interior = (
            (np.abs(centroids[:, 0]) < 11.6)
            & (np.abs(centroids[:, 2]) < 5.5)
            & (centroids[:, 1] < 8.2)
        )
        boost = np.where(in_interior, 1.85, 0.35)
        w = np.power(area, 0.72) * boost
        # Guarantee zero holes on medium/large floor/wall quads without bloating tiny micro-tris
        max_tri_spacing = np.where(in_interior, 0.095, 0.20)
        req_min = np.where(
            area > (max_tri_spacing**2) * 0.85,
            np.ceil(area / (max_tri_spacing**2)).astype(np.int32),
            0,
        )
        req_min = np.minimum(req_min, 1600)

        mat_idx = int(prim.get("material", 0))
        prim_tris.append((mat_idx, pos, norm, uv, idx, cross, area))
        all_weights.append(w)
        min_counts.append(req_min)
        tri_areas_list.append(area)

    cat_weights = np.concatenate(all_weights)
    cat_min = np.concatenate(min_counts)
    min_sum = int(cat_min.sum())
    rem_budget = max(25_000, TARGET_SURFACE_SPLATS - min_sum)
    extra_exact = (cat_weights / cat_weights.sum()) * rem_budget
    rng = np.random.default_rng(42184)
    extra_floor = np.floor(extra_exact).astype(np.int32)
    frac = extra_exact - extra_floor
    extra = extra_floor + (rng.random(len(frac)) < frac).astype(np.int32)
    tri_counts_all = cat_min + extra

    print(
        f"Sponza tris: {len(tri_counts_all):,}, min_floor: {min_sum:,}, planned samples: {int(tri_counts_all.sum()):,}"
    )

    # Pass 2: Generate Gaussians vectorized per glTF primitive
    chunk_records: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    cursor = 0
    total_written = 0

    for mat_idx, pos, norm, uv, idx, cross, area in prim_tris:
        ntri = len(idx)
        counts = tri_counts_all[cursor : cursor + ntri]
        cursor += ntri

        total_n = int(counts.sum())
        if total_n == 0:
            continue

        mat = g["materials"][mat_idx]
        pbr = mat.get("pbrMetallicRoughness", {})
        factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        rough = float(pbr.get("roughnessFactor", 0.72))
        metal = float(pbr.get("metallicFactor", 0.05))
        is_mask = mat.get("alphaMode") == "MASK"
        tex_entry = tex_cache.get(mat_idx)

        tri_ids = np.repeat(np.arange(ntri, dtype=np.int32), counts)
        n_per = counts[tri_ids]
        a_per = area[tri_ids]

        # Uniform triangle barycentric sampling
        r1 = rng.random(total_n, dtype=np.float32)
        r2 = rng.random(total_n, dtype=np.float32)
        sr1 = np.sqrt(r1)
        b0 = 1.0 - sr1
        b1 = sr1 * (1.0 - r2)
        b2 = sr1 * r2

        vi = idx[tri_ids]
        v0, v1, v2 = pos[vi[:, 0]], pos[vi[:, 1]], pos[vi[:, 2]]
        pts = b0[:, None] * v0 + b1[:, None] * v1 + b2[:, None] * v2

        # Interpolate smooth normal (fallback to geometric face normal)
        if norm is not None:
            nvec = (
                b0[:, None] * norm[vi[:, 0]]
                + b1[:, None] * norm[vi[:, 1]]
                + b2[:, None] * norm[vi[:, 2]]
            )
            nlen = np.linalg.norm(nvec, axis=1, keepdims=True)
            face_n = cross[tri_ids] / np.maximum(
                1e-8, np.linalg.norm(cross[tri_ids], axis=1, keepdims=True)
            )
            nvec = np.where(nlen > 1e-5, nvec / np.maximum(1e-8, nlen), face_n)
        else:
            nvec = cross[tri_ids] / np.maximum(
                1e-8, np.linalg.norm(cross[tri_ids], axis=1, keepdims=True)
            )

        # Sample linear RGB texture (+ alpha clip for foliage/chains)
        if tex_entry is not None and uv is not None:
            tex_rgb, tex_alpha = tex_entry
            H, W = tex_rgb.shape[0], tex_rgb.shape[1]
            uv_s = (
                b0[:, None] * uv[vi[:, 0]]
                + b1[:, None] * uv[vi[:, 1]]
                + b2[:, None] * uv[vi[:, 2]]
            )
            u_mod = np.mod(uv_s[:, 0], 1.0)
            v_mod = np.mod(uv_s[:, 1], 1.0)
            px_u = np.minimum(W - 1, (u_mod * W).astype(np.int32))
            px_v = np.minimum(H - 1, (v_mod * H).astype(np.int32))

            if tex_alpha is not None:
                a_samp = tex_alpha[px_v, px_u]
                keep = a_samp >= 0.45
                if not np.any(keep):
                    continue
                pts = pts[keep]
                nvec = nvec[keep]
                px_u = px_u[keep]
                px_v = px_v[keep]
                a_per = a_per[keep]
                n_per = n_per[keep]
                v0, v1 = v0[keep], v1[keep]

            col = tex_rgb[px_v, px_u] * np.array(factor[:3], dtype=np.float32)
        else:
            col = np.tile(np.array(factor[:3], dtype=np.float32), (len(pts), 1))

        # Rich sunlit limestone & banner contrast lift for Spider-Verse / Arcane stylization
        col = np.power(np.clip(col, 0.0, 1.0), 0.86) * 1.16
        lum = col @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        col = np.clip(lum[:, None] + (col - lum[:, None]) * 1.24, 0.02, 0.96)

        # Tangent frame (t1 aligned to horizontal grain / edge + small stroke swirl jitter)
        n_samp = len(pts)
        up_ref = np.zeros_like(nvec)
        up_ref[:, 1] = 1.0
        alt_ref = np.zeros_like(nvec)
        alt_ref[:, 0] = 1.0
        ref = np.where((np.abs(nvec[:, 1]) < 0.88)[:, None], up_ref, alt_ref)
        t1 = np.cross(ref, nvec)
        t1 /= np.maximum(1e-8, np.linalg.norm(t1, axis=1, keepdims=True))
        t2 = np.cross(nvec, t1)
        t2 /= np.maximum(1e-8, np.linalg.norm(t2, axis=1, keepdims=True))

        ang = (rng.random(n_samp, dtype=np.float32) - 0.5) * 0.36
        ca = np.cos(ang)[:, None]
        sa = np.sin(ang)[:, None]
        e1 = t1 * ca + t2 * sa
        e2 = -t1 * sa + t2 * ca
        quat = basis_to_quat(e1, e2, nvec)

        # Stroke scales from local triangle sample spacing (bridging small sub-cm triangles smoothly)
        spacing = np.sqrt(a_per / np.maximum(1, n_per))
        rad = np.clip(spacing * (0.94 if not is_mask else 1.02), 0.017, 0.135)
        sx = (rad * (1.24 if not is_mask else 1.08)).astype(np.float32)
        sy = (rad * (0.84 if not is_mask else 0.92)).astype(np.float32)
        sz = np.maximum(0.005, rad * 0.15).astype(np.float32)
        op = np.full(n_samp, 0.97 if not is_mask else 0.94, dtype=np.float32)

        # Subtle polished marble flagstones down the central aisle (matte stone dominates so it doesn't look flooded)
        is_floor_aisle = (
            (np.abs(nvec[:, 1]) > 0.94)
            & (pts[:, 1] > -0.04)
            & (pts[:, 1] < 0.05)
            & (np.abs(pts[:, 0] + 0.4) < 8.5)
            & (np.abs(pts[:, 2] + 0.28) < 1.55)
        )
        sheen_patch = (
            np.sin(pts[:, 0] * 1.45) * np.cos(pts[:, 2] * 1.95)
        ) > 0.72
        refl_mask = is_floor_aisle & sheen_patch

        rough_arr = np.where(refl_mask, 0.16, rough)
        metal_arr = np.where(refl_mask, 0.18, metal)
        r_u8 = np.clip(np.round(rough_arr * 255.0), 0, 255).astype(np.uint32)
        m_u8 = np.clip(np.round(metal_arr * 255.0), 0, 255).astype(np.uint32)
        flags_u32 = np.where(refl_mask, FLAG_REFLECTIVE, 0).astype(np.uint32)
        seed_u8 = rng.integers(0, 256, size=n_samp, dtype=np.uint32)
        packed_mat = r_u8 | (m_u8 << 8) | (flags_u32 << 16) | (seed_u8 << 24)

        # Pack 64-byte Gaussian records (16 float32s per primitive)
        rec = np.empty((n_samp, 16), dtype=np.float32)
        rec[:, 0:3] = pts
        rec[:, 3] = op
        rec[:, 4] = sx
        rec[:, 5] = sy
        rec[:, 6] = sz
        rec.view(np.uint32)[:, 7] = packed_mat
        rec[:, 8:12] = quat
        rec[:, 12:15] = col
        rec[:, 15] = 0.0

        cx = np.floor(pts[:, 0] / CHUNK_SIZE).astype(np.int32)
        cz = np.floor(pts[:, 2] / CHUNK_SIZE).astype(np.int32)
        pairs = np.stack([cx, cz], axis=1)
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        for ui, (ux, uz) in enumerate(uniq):
            chunk_records[(int(ux), int(uz))].append(rec[inv == ui])
        total_written += n_samp

    # Pass 3: Emit binary spatial chunks + manifest.json (pure architectural mesh, zero hazy volumetric blobs)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    chunk_entries = []
    total_bytes = 0
    for (cx, cz), parts in sorted(chunk_records.items()):
        arr = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        # Deterministic intra-chunk spatial shuffle reduces BVH correlation artifacts
        perm = rng.permutation(len(arr))
        arr = np.ascontiguousarray(arr[perm])
        if len(arr) < 12:
            continue
        fname = f"chunk_{cx}_{cz}.bin"
        (OUT_DIR / fname).write_bytes(arr.tobytes())

        r_max = np.max(arr[:, 4:7], axis=1) * 3.0
        bmin = np.min(arr[:, 0:3] - r_max[:, None], axis=0)
        bmax = np.max(arr[:, 0:3] + r_max[:, None], axis=0)
        chunk_entries.append(
            {
                "key": f"{cx}_{cz}",
                "cx": cx,
                "cz": cz,
                "file": fname,
                "count": int(len(arr)),
                "byteLength": int(arr.nbytes),
                "bmin": [round(float(x), 3) for x in bmin],
                "bmax": [round(float(x), 3) for x in bmax],
            }
        )
        total_bytes += int(arr.nbytes)

    actual_total = sum(c["count"] for c in chunk_entries)
    presets = [
        {
            "name": "Atrium Nave",
            "pos": [-8.4, 1.72, -0.29],
            "yaw": 1.5708,
            "pitch": 0.04,
            "fovDeg": 62,
        },
        {
            "name": "Lion Relief",
            "pos": [4.95, 1.72, -0.30],
            "yaw": 1.5708,
            "pitch": 0.03,
            "fovDeg": 58,
        },
        {
            "name": "Upper Gallery",
            "pos": [-7.4, 4.92, -3.35],
            "yaw": 2.22,
            "pitch": -0.22,
            "fovDeg": 64,
        },
        {
            "name": "Colonnade Walk",
            "pos": [-6.8, 1.72, 3.20],
            "yaw": 1.46,
            "pitch": 0.02,
            "fovDeg": 62,
        },
    ]

    manifest = {
        "worldName": "Crytek Sponza Atrium",
        "sourceAttribution": "KhronosGroup glTF-Sample-Assets — Crytek Sponza",
        "chunkSize": CHUNK_SIZE,
        "totalPrimitives": actual_total,
        "totalBytes": total_bytes,
        "chunkCount": len(chunk_entries),
        "yGround": 0.0,
        "spawn": presets[0],
        "presets": presets,
        "trajectory": [],
        "elevationZones": [
            {"minX": -12.0, "maxX": 11.0, "minZ": -5.5, "maxZ": 5.0, "yStart": 0.0, "yEnd": 0.0},
            {"minX": -11.6, "maxX": 10.6, "minZ": -5.2, "maxZ": -2.55, "yStart": 3.35, "yEnd": 3.35},
            {"minX": -11.6, "maxX": 10.6, "minZ": 1.95, "maxZ": 4.65, "yStart": 3.35, "yEnd": 3.35},
            {"minX": -11.6, "maxX": -8.3, "minZ": -5.2, "maxZ": 4.65, "yStart": 3.35, "yEnd": 3.35},
            {"minX": 7.2, "maxX": 10.6, "minZ": -5.2, "maxZ": 4.65, "yStart": 3.35, "yEnd": 3.35},
        ],
        "labels": [
            {"text": "WEST", "x": -11.5, "z": -0.3, "color": "#38bdf8"},
            {"text": "NAVE", "x": -0.5, "z": -0.3, "color": "#facc15"},
            {"text": "LION", "x": 10.6, "z": -0.3, "color": "#f43f5e"},
            {"text": "N ARCH", "x": -0.5, "z": -6.2, "color": "#a78bfa"},
            {"text": "S ARCH", "x": -0.5, "z": 5.6, "color": "#2dd4bf"},
        ],
        "chunks": chunk_entries,
    }

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Built Sponza Atrium: {len(chunk_entries)} chunks, {actual_total:,} primitives, "
        f"{total_bytes / (1024 * 1024):.2f} MB in {OUT_DIR}"
    )


if __name__ == "__main__":
    build()
