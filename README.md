# Ray-Tracing *Into the Spider-Verse*: Volumetric 3D Gaussian Brushstrokes & Stylized Light Transport

**UC Berkeley CS 184 / 284A Final Project (Fall 2026)**  
**Team:** Carter Capetz · Charlie Herbst · Serdar Akin · Steven Millan-Villegas

- **Final Report Webpage (GitHub Pages):** https://charlieherbst331.github.io/spiderverse-gaussian-rt/ *(served from `/docs` on `main`)*
- **Presentation Slides:** https://charlieherbst331.github.io/spiderverse-gaussian-rt/slides.html ([docs/slides.html](docs/slides.html))
- **Source Code:** https://github.com/CharlieHerbst331/spiderverse-gaussian-rt
- **Video Walkthrough Script:** [docs/video_script.md](docs/video_script.md)

## Highlights
- **100% From-Scratch Core Graphics Engine:** Zero external raycasters, splat libraries, or post-processing frameworks (`package.json` uses only `vite`, `typescript`, and `@webgpu/types`).
- **64-Byte Gaussians & 32-Byte Dual-Root 16-Bin SAH-BVH:** Typed-array builder separating surface strokes and volumetric media, verified against brute-force 3σ ellipsoid intersection (`npm run verify-bvh`).
- **Closed-Form 1D `erf` Transmittance + Decomposed *Spider-Verse* Light Transport:** Direct diffuse gouache + indigo shadow shift, area-shadow visibility driving ray-footprint-antialiased 3D cross-hatching, specular 3D Ben-Day halftones, grazing ink outlines, CMYK focal DoF, wet puddle mirror rays, volumetric steam god-rays, 1-bounce emissive neon GI, and 4 runtime vibe presets (*Spider-Verse*, *Arcane Oil*, *Noir Ink*, *Watercolor*) plus *On Twos* (12 FPS).
- **Cross-Portal Selective Lighting (`Noir Rift` & `Portal`):** Physically traced light and Venetian shutter shadows cross between Dimension A (*Arcane Oil*) and Dimension B (*1933 Spider-Noir*) through five selective optical filters (`Full Spill`, `Chroma Gate`, `Ink/Halftone`, `God-Rays`, `Isolated`) plus instant `Swap A↔B`.
- **Real-World `.ply` 3DGS Relighter:** Imports binary/ASCII 3DGS point clouds (`src/scenes/plyLoader.ts`), extracts shortest-axis stroke normals, strips baked highlights, and renders dynamic shadows, puddle mirror reflections, and halftones (`public/samples/berkeley_campanile.ply`).
- **Dual WebGPU (WGSL) & Serverless Modal NVIDIA L40S (`CUDA sm_89`) Backends:** Interactive local laptop WebGPU compute shaders mirrored bit-for-bit on L40S (`4.99–5.33 ms` up to `454,508` prims at `364–394 M rays/sec`, `6.8 ms` on `Noir Rift` at `1280×800`).

## Local Development
```bash
npm install
npm run dev          # Opens http://localhost:5173 (Chrome WebGPU)
npm run verify-bvh   # Validates SAH-BVH ray sets vs brute force across scenes
npm run build        # Typecheck + production bundle
```

### Optional Modal L40S Cloud Backend
```bash
modal deploy scripts/modal_rt_server.py
```
Write the deployed web app URL into `.modal_url` (served automatically by Vite dev middleware) or set `VITE_MODAL_URL`.
