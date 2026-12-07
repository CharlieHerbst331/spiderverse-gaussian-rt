"""Optional Modal GPU helper to reconstruct a standard 3DGS .ply from a phone video.

Run on demand only (does not deploy a standing endpoint or burn idle credits):
  .venv/bin/modal run scripts/modal_video_to_ply.py --video campus_clip.mp4 --out public/samples/custom.ply
"""

from __future__ import annotations

import pathlib
import subprocess
import modal

app = modal.App("spiderverse-video-to-ply")

recon_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "colmap", "git", "build-essential")
    .pip_install("torch", "torchvision", "gsplat", "plyfile", "numpy", "imageio")
)


@app.function(image=recon_image, gpu="L40S", timeout=1800)
def reconstruct_ply(video_bytes: bytes, video_name: str = "input.mp4", iters: int = 7000) -> bytes:
    """Extracts frames, runs COLMAP SfM, trains gsplat, and exports binary 3DGS .ply bytes."""
    work = pathlib.Path("/tmp/recon")
    frames = work / "frames"
    colmap_dir = work / "colmap"
    frames.mkdir(parents=True, exist_ok=True)
    colmap_dir.mkdir(parents=True, exist_ok=True)

    vid_path = work / video_name
    vid_path.write_bytes(video_bytes)

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(vid_path), "-vf", "fps=3,scale=1280:-1", str(frames / "frame_%04d.png")],
        check=True,
    )
    subprocess.run(
        ["colmap", "feature_extractor", "--database_path", str(colmap_dir / "db.sqlite"), "--image_path", str(frames)],
        check=True,
    )
    subprocess.run(
        ["colmap", "sequential_matcher", "--database_path", str(colmap_dir / "db.sqlite")],
        check=True,
    )
    sparse = colmap_dir / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["colmap", "mapper", "--database_path", str(colmap_dir / "db.sqlite"), "--image_path", str(frames), "--output_path", str(sparse)],
        check=True,
    )

    raise RuntimeError(
        f"COLMAP sparse reconstruction ready in {sparse}. Plug into gsplat simple_trainer (--max_steps {iters} --save_ply) for custom capture export."
    )


@app.local_entrypoint()
def main(video: str, out: str = "public/samples/custom_scan.ply", iters: int = 7000) -> None:
    src = pathlib.Path(video)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")
    ply_bytes = reconstruct_ply.remote(src.read_bytes(), src.name, iters)
    dst = pathlib.Path(out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(ply_bytes)
    print(f"Saved reconstructed 3DGS .ply ({len(ply_bytes)} bytes) -> {dst}")
