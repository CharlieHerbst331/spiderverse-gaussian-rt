# Project Spec & 4-Gate Execution Plan

**Project:** Ray-Tracing *Into the Spider-Verse*: Volumetric 3D Gaussian Brushstrokes & Stylized Light Transport  
**Context:** UC Berkeley CS 184/284A Final Project (Fall 2026)  
**Primary References:**
1. *Condor et al. (SIGGRAPH 2025 Top-10 Fast Forward)* — "Don't Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media"
2. *Moenne-Loccoz et al. (SIGGRAPH Asia 2024, NVIDIA)* — "3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes"
3. *Pandey et al. (SIGGRAPH 2025)* — "Painting with 3D Gaussian Splat Brushes" & *Zeng, Ma, & Sander (SIGGRAPH 2026)* — "Hybrid Gaussian Wang Tiles"
4. *Dimian, St. Clair, & Grochola (ACM SIGGRAPH Talks, Sony Imageworks)* — "ävän-gärd: Designing the Look of Spider-Man: Into the Spider-Verse"

---

## Gate 1 — GPU 3-Sigma Ellipsoid SAH-BVH & Analytic Volumetric Gaussian Ray Tracer
**Goal:** Stand up the zero-bloat Vite + TypeScript + WebGPU compute ray-tracing engine, typed-array SAH-BVH builder, closed-form 1D Gaussian ray integration, and interactive camera/light harness.
- **Deliverables:**
  - Minimal Vite + TypeScript WebGPU app (`src/bvh/`, `src/shaders/`, `src/scenes/`, `src/ui/`).
  - Fast typed-array Surface Area Heuristic (SAH) BVH builder over oriented $3\sigma$ Gaussian AABBs (`<100 ms` build for 100k+ primitives).
  - WGSL compute ray tracer with stackless/fixed-stack BVH traversal, k-buffer front-to-back sorting (`K = 16`), exact `erf` 1D Gaussian transmittance, and multi-sample jittered area-light shadow rays.
  - Procedural mesh/surface-to-3D-brushstroke generator (converting primitives/meshes into tangent-aligned 3D Gaussian strokes) in a clean validation test scene with draggable area light, orbit/fly camera, and live FPS + rays/sec HUD.
- **GATE 1 STOP:** Visually verify via browser subagent at 60 FPS -> present live demo & screenshots -> pause for user check-in before stylization.

---

## Gate 2 — Decomposed *Spider-Verse* Light Transport & Hero Neon Alley Stage
**Goal:** Implement the full 3D-locked comic shading pipeline, the 3-way split-screen comparison wipe, and the signature showcase environment.
- **Deliverables:**
  - **Decomposed 3D *Spider-Verse* Shader:**
    1. Quantized gouache color bands + cool indigo shadow temperature shift.
    2. Area-shadow visibility $V \in [0,1]$ driving **3D stroke-aligned ink hatching** (single-line hatching in soft penumbra -> perpendicular double cross-hatching in deep umbra, anti-aliased across depth).
    3. Specular lobes driving **3D surface-locked Ben-Day halftone dots** (dot radius scaled by highlight strength).
    4. Grazing-angle ink outlines ($|n \cdot v| < \tau$) + electric rim-light accents + **CMYK chromatic depth-of-field** ray offset (`|t - z_focus|`).
  - **3-Way Split-Screen Wipe UI:** Interactive draggable divider comparing (a) Photorealistic Gaussian Ray Tracing, (b) Naive 2D Screen-Space Halftone/Hatch Filter (proving the swimming "shower-door" artifact), and (c) Our 3D Ray-Traced *Spider-Verse* Engine.
  - **Hero Scene v1 (*Rain-Slicked Neon Night Alley*):** Brick alley walls, overhanging slatted fire-escape stairs (casting dramatic striped cross-hatched shadows), warm swinging streetlamp, and glowing cyan/magenta emissive neon sign.
- **GATE 2 STOP:** Verify zero temporal swimming during camera orbit -> present hero scene + split-screen wipe -> iterate with user on palette, line weights, halftone scale, and scene composition.

---

## Gate 3 — Puddle Mirror Reflections, Volumetric Steam God-Rays & `.ply` 3DGS Loader
**Goal:** Push light transport to things 2D filters and standard 3DGS fundamentally cannot do: stylized ray-traced reflections, unified volumetric scattering shafts, and real-world `.ply` scan relighting.
- **Deliverables:**
  - **Glossy Wet Asphalt Puddles:** Secondary mirror/rippled reflection rays traced back into the Gaussian BVH so buildings, neon signs, Ben-Day dots, and cross-hatching reflect upside-down in street puddles.
  - **Unified Volumetric Steam Plume:** Large, low-density scattering Gaussians rising from a street grate under the fire escape, marching shadow rays to slice **stepped comic god-rays** right through the 3D steam.
  - **Real-World `.ply` 3DGS Loader & Relighter:** Parser for standard `.ply` 3D Gaussian Splat files (extracting shortest-axis normals + stripping baked highlights into clean base albedo so a real-world object/campus scan can be dropped in and dynamically relit in *Spider-Verse* style).
  - *(Optional)* Single clean `scripts/modal_video_to_ply.py` helper in case the user wants to convert a phone video of a UC Berkeley landmark into a `.ply` scan using Modal GPU credits.
- **GATE 3 STOP:** Present puddle reflections, volumetric god-rays, and `.ply` scan relighting -> pause for user art-direction tweaks before final polish.

---

## Gate 4 — One-Bounce Neon GI, Multi-Vibe Presets, Benchmarks & CS 184 Showcase Site
**Goal:** Final visual polish, quantitative performance charts, and packaging into a submission-ready CS 184 interactive showcase webpage.
- **Deliverables:**
  - **One-Bounce Neon Shadow Tinting:** Secondary bounce rays toward emissive strokes dynamically tinting nearby cross-hatched shadow ink and wet rim highlights magenta/cyan.
  - **Art-Directable Vibe Presets + "Animating on Twos":** Instant UI toggles switching the exact same 3D scene between *Spider-Verse Electric Comic*, *Arcane Painterly Oil*, *Noir High-Contrast Ink*, and *Soft Watercolor*, plus optional 12-FPS cadence toggle.
  - **Automated Benchmark & Ablation Runner:** Built-in script/button exporting clean performance data (BVH build ms, rays/sec, FPS from 50k to 1M primitives) + capturing the 6-panel stepwise feature ablation grid.
  - **CS 184 Showcase Webpage Mode:** Clean toggle between fullscreen presentation mode (for the live classroom demo) and the embedded CS 184 Final Report layout.
- **GATE 4 STOP:** Final review & presentation dry-run checklist.
