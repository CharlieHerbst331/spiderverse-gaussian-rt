"""Budget-safe Modal CUDA smoke test for the Spider-Verse 3D Gaussian Ray Tracer.

Run once after `modal setup` to verify remote NVIDIA GPU allocation, `nvcc` CUDA
compilation, and zero-idle-cost container settings (`min_containers=0`,
`max_containers=1`, `scaledown_window=60`).

Usage:
  .venv/bin/modal run scripts/modal_check.py
  .venv/bin/modal run scripts/modal_check.py --gpu L40S
"""

from __future__ import annotations

import subprocess
import time
from typing import Any

import modal

ALLOWED_GPUS: dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
}

CUDA_PROBE_SOURCE = r"""
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

__global__ void vecAddKernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] * 0.5f + b[i];
  }
}

int main() {
  const int N = 1024;
  const size_t bytes = N * sizeof(float);

  cudaDeviceProp prop{};
  cudaError_t err = cudaGetDeviceProperties(&prop, 0);
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(err));
    return 1;
  }

  float *hA = new float[N], *hB = new float[N], *hC = new float[N];
  for (int i = 0; i < N; ++i) {
    hA[i] = static_cast<float>(i);
    hB[i] = 2.5f;
  }

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  if (cudaMalloc(&dA, bytes) != cudaSuccess ||
      cudaMalloc(&dB, bytes) != cudaSuccess ||
      cudaMalloc(&dC, bytes) != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed\n");
    return 2;
  }

  cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
  vecAddKernel<<<(N + 127) / 128, 128>>>(dA, dB, dC, N);

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
    return 3;
  }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaDeviceSynchronize failed: %s\n", cudaGetErrorString(err));
    return 4;
  }

  cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
  for (int i = 0; i < N; ++i) {
    float expected = hA[i] * 0.5f + hB[i];
    if (fabsf(hC[i] - expected) > 1e-5f) {
      fprintf(stderr, "Mismatch at %d: got %f expected %f\n", i, hC[i], expected);
      return 5;
    }
  }

  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  delete[] hA;
  delete[] hB;
  delete[] hC;

  printf("CUDA_PROBE_OK:%s:SM%d%d:%dMB\n",
         prop.name,
         prop.major,
         prop.minor,
         static_cast<int>(prop.totalGlobalMem / (1024ULL * 1024ULL)));
  return 0;
}
"""

image = modal.Image.from_registry(
    "nvidia/cuda:12.4.1-devel-ubuntu22.04",
    add_python="3.12",
)
app = modal.App("spiderverse-rt-check")


@app.function(
    image=image,
    gpu="L4",
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=120,
)
def probe_gpu() -> dict[str, Any]:
    """Inspect remote NVIDIA GPU, verify `nvcc`, and run an inline CUDA kernel."""
    t_start = time.perf_counter()

    smi_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    nvcc_line = nvcc_out.splitlines()[-1].strip() if nvcc_out else "unknown"

    src_path = "/tmp/cuda_probe.cu"
    bin_path = "/tmp/cuda_probe"
    with open(src_path, "w", encoding="utf-8") as fh:
        fh.write(CUDA_PROBE_SOURCE)

    subprocess.check_call(["nvcc", "-O2", src_path, "-o", bin_path])
    probe_out = subprocess.check_output([bin_path], text=True).strip()

    parts = [p.strip() for p in smi_out.splitlines()[0].split(",")]
    return {
        "gpu_name": parts[0] if len(parts) > 0 else "unknown",
        "vram": parts[1] if len(parts) > 1 else "unknown",
        "driver_version": parts[2] if len(parts) > 2 else "unknown",
        "compute_cap": parts[3] if len(parts) > 3 else "unknown",
        "nvcc_version": nvcc_line,
        "cuda_probe_passed": probe_out.startswith("CUDA_PROBE_OK:"),
        "cuda_probe_output": probe_out,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    """Validate GPU tier and run the remote CUDA smoke test."""
    tier = gpu.upper()
    if tier not in ALLOWED_GPUS:
        valid = ", ".join(ALLOWED_GPUS)
        raise ValueError(f"Unsupported GPU '{gpu}'. Choose one of: {valid}")

    t_wall = time.perf_counter()
    info = probe_gpu.with_options(gpu=tier).remote()
    wall_sec = time.perf_counter() - t_wall

    hourly_usd = ALLOWED_GPUS[tier]
    est_cost_usd = (wall_sec + 60.0) * (hourly_usd / 3600.0)

    print("\n=== Modal CUDA Smoke Test Passed ===")
    print(f"Requested Tier : {tier} (~${hourly_usd:.2f}/hr, 0 idle containers)")
    print(f"GPU Device     : {info['gpu_name']} ({info['vram']}, SM {info['compute_cap']})")
    print(f"Driver / nvcc  : {info['driver_version']} | {info['nvcc_version']}")
    print(f"CUDA Probe     : {'PASS' if info['cuda_probe_passed'] else 'FAIL'} ({info['cuda_probe_output']})")
    print(f"Remote Exec    : {info['elapsed_sec']:.2f} s | Total Wall: {wall_sec:.2f} s")
    print(f"Est. Run Cost  : < ${max(0.01, est_cost_usd):.3f} (scaledown_window=60s)\n")
