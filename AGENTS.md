# AGENTS.md — Spider-Verse Volumetric 3D Gaussian Ray Tracer

## 1. Mission & CS 184 Showcase Standard
You are building a solo UC Berkeley **CS 184/284A (Fall 2026, Prof. James O'Brien)** Final Project aiming for **Final Project Showcase Winner** quality:
**"Ray-Tracing *Into the Spider-Verse*: Volumetric 3D Gaussian Brushstrokes & Stylized Light Transport."**

### Non-Negotiable CS 184 Rules & Grading Priorities
1. **100% From-Scratch Core Graphics Math:** You MUST write the SAH Bounding Volume Hierarchy (BVH), ray-ellipsoid transformation, closed-form 1D Gaussian volumetric integration, area-light shadow rays, puddle mirror reflection rays, and decomposed *Spider-Verse* shaders yourself in **TypeScript + WebGPU (WGSL)**. Do **NOT** use Three.js/Babylon post-processing shaders, built-in raycasters, or black-box splat libraries.
2. **Art Direction Matters as Much as Math:** A 10/10 algorithm in a gray test box loses to a dramatic, art-directed hero scene. Every visual decision should push toward Sony Imageworks' *Spider-Man: Into the Spider-Verse* aesthetic (electric cyan/magenta vs. warm sodium-vapor contrast, crisp indigo shadows, bold 3D-locked halftones and cross-hatching, wet street reflections, volumetric steam shafts).
3. **Clean Ablations & Quantitative Proof:** Every feature must be runtime-toggleable via UI uniforms so the live demo can show:
   - A **3-way vertical split-screen wipe**: *(Left)* Photorealistic Gaussian ray tracing | *(Middle)* Naive 2D screen-space comic filter (exposing the "shower-door" swimming artifact) | *(Right)* Our 3D Ray-Traced Stylized Gaussian Engine.
   - Stepwise feature toggles + live FPS, ray count, and BVH traversal metrics (scaling 50k -> 500k+ primitives).

---

## 2. Host Hardware & Compute Discipline
- **Local Machine:** Apple M2 MacBook with **8 GB Unified RAM** (Metal via Chrome WebGPU).
- **Strict Memory Budget:**
  - Pack GPU Gaussian structs tightly into flat `Float32Array` storage buffers (**64 bytes / 16 floats per primitive**, 16-byte aligned for WGSL). Even 500,000 Gaussians = **32 MB VRAM**.
  - Pack BVH nodes into a flat `Float32Array` / `Uint32Array` (**32 bytes per node**). Never allocate millions of JS objects on the heap during BVH construction—use typed arrays with index-based in-place partitioning so builds take <100 ms and never swap on 8 GB RAM.
  - Use an explicit fixed-size per-thread stack (`var stack: array<u32, 64>`) inside WGSL compute shaders (no recursion in WGSL) and cap sorted per-ray hit integration to a k-buffer (`K = 16` closest semi-transparent intersections per pass, matching *3DGRT*, Moenne-Loccoz et al., SIGGRAPH Asia 2024) for locked 60 FPS.
- **When to Use Modal Cloud GPUs (Optional Only):**
  - All rendering, BVH construction, and shader development run **locally in WebGPU**.
  - Only write standalone Python Modal scripts (`scripts/modal_*.py`) if needed for heavy offline asset prep that would strain 8 GB RAM—specifically: (a) reconstructing a real-world `.ply` 3DGS scan from a phone video via `gsplat`/`nerfstudio`, or (b) offline PyTorch VLM/CLIP perceptual style optimization.

---

## 3. Verified Core Mathematical Reference

### A. 3D Gaussian / Brushstroke Primitive & 3-Sigma Ellipsoid Test
Each primitive $i$ has center $\mu \in \mathbb{R}^3$, principal scales $s = (s_x, s_y, s_z)$, unit quaternion $q$ defining rotation $R = [e_1, e_2, e_3] \in SO(3)$, opacity/density $\alpha_0$, albedo $c_{\text{base}}$, and material flags (roughness / metallic / emissive / volumetric).
- **Surface Normal & UV-Free 3D Brush Tangent Frame:** Let $k = \arg\min(s_x, s_y, s_z)$. Then $n = \pm e_k$ (oriented toward the ray or outward mesh normal) is the stroke normal, and the two longer principal axes $(t_1, t_2)$ form an orthonormal **3D brushstroke tangent plane**—giving world-locked 3D coordinates $uv_{3D} = ((p - \mu)\cdot t_1,\; (p - \mu)\cdot t_2)$ or world-triplanar coordinates aligned to $(t_1, t_2, n)$ with **zero UV unwrapping**.
- **Local Unit-Sphere Ray Transform:** With $M^{-1} = \text{diag}(1/s_x, 1/s_y, 1/s_z)\,R^T$:
  - $\tilde{o} = M^{-1}(o - \mu)$, $\quad \tilde{d} = M^{-1} d$.
  - Quadratic coefficients for $\|\tilde{o} + t\tilde{d}\|^2 \le 9$ ($3\sigma$ ellipsoid):
    $$a = \tilde{d}\cdot\tilde{d}, \quad b = \tilde{o}\cdot\tilde{d}, \quad c = \tilde{o}\cdot\tilde{o}, \quad \Delta = b^2 - a(c - 9).$$
  - If $\Delta \le 0$, ray misses. Otherwise $t_{\text{enter}} = (-b - \sqrt{\Delta})/a$, $t_{\text{exit}} = (-b + \sqrt{\Delta})/a$.

### B. Closed-Form 1D Ray-Gaussian Integration (*Condor et al., SIGGRAPH 2025*)
Clamp $[t_{\text{enter}}, t_{\text{exit}}]$ to valid ray interval $[t_{\min}, t_{\max}] \to [t_0, t_1]$. If $t_1 > t_0$:
- Point of maximum Gaussian density along the ray: $t^* = -b / a$, with perpendicular squared Mahalanobis distance $d_\perp^2 = \max(0,\; c - b^2/a)$.
- Using the 5-term Abramowitz-Stegun polynomial `erf(x)` in WGSL, define slab fraction $F = \frac{1}{2}\big[\text{erf}(\sqrt{a/2}(t_1 - t^*)) - \text{erf}(\sqrt{a/2}(t_0 - t^*))\big] \in [0, 1]$.
  - **Surface Brushstroke Mode:** $\alpha = \min(0.99,\; \alpha_0 \exp(-\frac{1}{2} d_\perp^2) \cdot F)$.
  - **Volumetric Medium Mode (Steam / Fog):** $\tau = \sigma_0 \exp(-\frac{1}{2} d_\perp^2) \sqrt{\frac{2\pi}{a}} \cdot F$, $\;\alpha = 1 - \exp(-\tau)$.
- Front-to-back transmittance accumulation: $C \mathrel{+}= T \cdot \alpha \cdot C_{\text{shaded}}(t^*)$, $\;T \mathrel{*}= (1 - \alpha)$, early-exiting when $T < 0.01$.

### C. Decomposed *Spider-Verse* Light Transport Rules
Do **NOT** sum lighting into flat photorealistic RGB and quantize afterward. Keep transport channels separate at $p = o + t^* d$:
1. **Direct Diffuse ($\max(0, n \cdot l)$) -> Stepped Gouache Bands:** Smoothstep-anti-aliased $N$-band quantization; shift unlit shadow bands toward cool indigo/violet (`mix(albedo * 0.22, deepIndigo, 0.55)`) rather than black.
2. **Jittered Area-Light Shadow Visibility $V \in [0, 1]$ -> Progressive 3D Cross-Hatching:** Shoot shadow rays through the BVH accumulating shadow transmittance.
   - Penumbra ($0.25 < V < 0.75$): single-direction procedural ink lines along stroke tangent $t_1$ (frequency locked in 3D space, anti-aliased via ray footprint / distance scale so distant strokes don't alias).
   - Deep Umbra ($V \le 0.25$): weave in a perpendicular second layer of ink lines along $t_2$ (true cross-hatching!).
3. **Specular Highlight ($\max(0, r \cdot v)^p$) -> 3D Ben-Day Halftone Dots:** Evaluate a 3D tangent-locked hexagonal/grid lattice; dot radius $r_{\text{dot}} \propto \text{specular intensity}$.
4. **Grazing Ink Contours & CMYK Depth-of-Field:** Dark ink rim/outline when $|n \cdot v| < \tau_{\text{ink}}$ (modulated by light direction so lit rims can pop electric cyan/magenta); optional camera focal split offsetting R/C and B/Y primary rays proportionally to $|t_{\text{hit}} - z_{\text{focus}}|$ to create comic print misregistration instead of Gaussian blur.

---

## 4. Mandatory Workflow: Iterative Phases & "STOP AND DEMO" Gates
Follow `SPEC.md` strictly one phase at a time.
- **Self-Verify Visually First:** Before showing anything to the user, start the Vite dev server and invoke the **`browser` subagent** to open `http://localhost:5173`, inspect console/WebGPU logs, take screenshots across multiple camera angles and light positions, and fix any shader bugs, aliasing, or flat lighting yourself.
- **Hard Gate Stop:** At the end of **each Phase (Gates 1, 2, 3, and 4)**, STOP coding. Show the user:
  1. How to view/interact with the live `localhost` demo right now + verified screenshots.
  2. Current FPS, primitive count, and what was validated.
  3. 2–3 concrete aesthetic/design direction choices for the next phase—and **wait for user feedback before proceeding**.
