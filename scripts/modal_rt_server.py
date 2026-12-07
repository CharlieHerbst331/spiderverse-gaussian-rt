"""Peak-speed serverless Modal L40S CUDA ray-tracing backend for Spider-Verse RT.

Strict cost guardrails ($1.95/hr active L40S, $0.00/hr idle):
- min_containers=0, max_containers=1, scaledown_window=120
- Single pre-compiled CUDA shared library built directly into the cached image
- Streams JPEG-compressed rendered frames + 32-byte GPU timing/ray telemetry header over WebSocket

Deploy:
  .venv/bin/modal deploy scripts/modal_rt_server.py
"""

import asyncio
import ctypes
import io
import struct
import threading
import time
import zlib
from typing import Any

import modal

app = modal.App("spiderverse-l40s-rt")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("fastapi[standard]", "uvicorn", "pillow", "numpy")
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


@app.cls(
    image=image,
    gpu="L40S",
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
class SpiderVerseCudaServer:
    """Hosts the L40S CUDA ray tracer and FastAPI/WebSocket transport."""

    @modal.enter()
    def startup(self) -> None:
        import numpy as np

        self._lock = threading.Lock()
        self._lib = ctypes.CDLL("/app/libspiderverse_rt.so")
        self._lib.rt_init.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self._lib.rt_init.restype = ctypes.c_int

        self._lib.rt_upload_scene.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self._lib.rt_upload_scene.restype = ctypes.c_int

        self._lib.rt_render_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(FrameStatsOut),
        ]
        self._lib.rt_render_frame.restype = ctypes.c_int

        self._lib.rt_free.argtypes = []
        self._lib.rt_free.restype = None

        rc = self._lib.rt_init(1920, 1200)
        if rc != 0:
            raise RuntimeError(f"rt_init failed with code {rc}")

        self._rgb_buf = np.empty(1920 * 1200 * 3, dtype=np.uint8)
        self._has_scene = False
        self._prim_count = 0
        self._node_count = 0
        self._boot_time = time.time()

    @modal.exit()
    def shutdown(self) -> None:
        if hasattr(self, "_lib"):
            self._lib.rt_free()

    def _upload_scene_sync(self, body: bytes) -> dict[str, Any]:
        if len(body) < 16:
            raise ValueError("Missing 16-byte scene header")
        prim_count, node_count, _surf_root, _vol_root = struct.unpack("<4I", body[:16])
        g_bytes = prim_count * 64
        b_bytes = node_count * 32
        expected = 16 + g_bytes + b_bytes
        if len(body) != expected:
            raise ValueError(f"Scene payload mismatch: got {len(body)} bytes, expected {expected}")

        g_buf = (ctypes.c_uint8 * max(1, g_bytes)).from_buffer_copy(body[16 : 16 + g_bytes])
        b_buf = (ctypes.c_uint8 * max(1, b_bytes)).from_buffer_copy(body[16 + g_bytes :])

        with self._lock:
            t0 = time.perf_counter()
            rc = self._lib.rt_upload_scene(
                ctypes.cast(g_buf, ctypes.c_void_p),
                ctypes.c_uint32(prim_count),
                ctypes.cast(b_buf, ctypes.c_void_p),
                ctypes.c_uint32(node_count),
            )
            if rc != 0:
                raise RuntimeError(f"rt_upload_scene failed with code {rc}")
            self._has_scene = True
            self._prim_count = prim_count
            self._node_count = node_count
            upload_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "ok": True,
            "primCount": prim_count,
            "nodeCount": node_count,
            "uploadMs": round(upload_ms, 2),
        }

    def _render_frame_sync(self, uniform_bytes: bytes) -> bytes:
        from PIL import Image

        if len(uniform_bytes) != 256:
            raise ValueError(f"Expected 256-byte uniforms, got {len(uniform_bytes)}")

        w, h = struct.unpack("<2I", uniform_bytes[24 * 4 : 26 * 4])
        aux_flags = struct.unpack("<I", uniform_bytes[51 * 4 : 52 * 4])[0]
        is_interacting = (aux_flags & 1) != 0
        w = min(max(w, 64), 1920)
        h = min(max(h, 64), 1200)
        stats = FrameStatsOut()
        u_arr = (ctypes.c_uint8 * 256).from_buffer_copy(uniform_bytes)

        with self._lock:
            if not self._has_scene:
                raise RuntimeError("No scene uploaded to L40S container yet")
            rc = self._lib.rt_render_frame(
                ctypes.cast(u_arr, ctypes.c_void_p),
                self._rgb_buf.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(stats),
            )
            if rc != 0:
                raise RuntimeError(f"rt_render_frame failed with code {rc}")

            frame_rgb = self._rgb_buf[: w * h * 3].reshape((h, w, 3)).copy()

        # Encode JPEG outside CUDA mutex so next pipelined frame can start on L40S immediately
        img = Image.fromarray(frame_rgb, mode="RGB")
        out = io.BytesIO()
        img.save(
            out,
            format="JPEG",
            quality=72 if is_interacting else 88,
            subsampling=2 if is_interacting else 1,
        )
        jpeg_bytes = out.getvalue()

        header = struct.pack(
            "<4f4I",
            stats.gpuPassMs,
            stats.primaryMs,
            stats.shadeMs,
            stats.volMs,
            stats.primaryRays,
            stats.shadowRays,
            stats.bvhVisits,
            stats.gTests,
        )
        return header + jpeg_bytes

    @modal.asgi_app()
    def web_app(self) -> Any:
        from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.middleware.cors import CORSMiddleware

        api = FastAPI(title="Spider-Verse L40S Cloud RT")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @api.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "gpu": "NVIDIA L40S (48GB SM 8.9)",
                "hasScene": self._has_scene,
                "primCount": self._prim_count,
                "nodeCount": self._node_count,
                "uptimeSec": round(time.time() - self._boot_time, 1),
                "hourlyUsd": 1.95,
            }

        @api.post("/upload_scene")
        async def upload_scene(request: Request) -> dict[str, Any]:
            body = await request.body()
            if request.headers.get("content-encoding", "").lower() == "gzip":
                body = zlib.decompress(body, 16 + zlib.MAX_WBITS)
            try:
                return await asyncio.to_thread(self._upload_scene_sync, body)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @api.websocket("/ws/render")
        async def ws_render(ws: WebSocket) -> None:
            await ws.accept()
            send_q: asyncio.Queue[asyncio.Task[bytes] | None] = asyncio.Queue(maxsize=4)

            async def sender_loop() -> None:
                while True:
                    task = await send_q.get()
                    if task is None:
                        break
                    payload = await task
                    await ws.send_bytes(payload)

            sender_task = asyncio.create_task(sender_loop())
            try:
                while True:
                    uniform_bytes = await ws.receive_bytes()
                    render_task = asyncio.create_task(
                        asyncio.to_thread(self._render_frame_sync, uniform_bytes)
                    )
                    await send_q.put(render_task)
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                try:
                    await ws.send_text(f"ERROR:{exc}")
                    await ws.close(code=1011)
                except Exception:
                    pass
            finally:
                await send_q.put(None)
                try:
                    await sender_task
                except Exception:
                    pass

        return api
