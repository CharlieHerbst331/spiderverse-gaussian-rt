struct BlitUniforms {
  renderWidth: u32,
  renderHeight: u32,
  canvasWidth: u32,
  canvasHeight: u32,
  exposure: f32,
  debugMode: u32,
  styleMode: u32,
  styleFeatureMask: u32,
  cmykStrength: f32,
  focusDist: f32,
  splitX1: f32,
  splitX2: f32,
};

@group(0) @binding(0) var<uniform> bu: BlitUniforms;
@group(0) @binding(1) var<storage, read> accumBuf: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

const STYLE_CMYK: u32 = 1u << 4u;

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sampleAccumVec4(ix: u32, iy: u32) -> vec4<f32> {
  let cx = min(ix, bu.renderWidth - 1u);
  let cy = min(iy, bu.renderHeight - 1u);
  return accumBuf[cy * bu.renderWidth + cx];
}

fn sampleBilinearRGB(uv: vec2<f32>) -> vec4<f32> {
  let fx = clamp(uv.x, 0.0, 0.999999) * f32(bu.renderWidth) - 0.5;
  let fy = clamp(uv.y, 0.0, 0.999999) * f32(bu.renderHeight) - 0.5;

  let x0 = u32(max(0.0, floor(fx)));
  let y0 = u32(max(0.0, floor(fy)));
  let x1 = min(x0 + 1u, bu.renderWidth - 1u);
  let y1 = min(y0 + 1u, bu.renderHeight - 1u);
  let tx = clamp(fx - floor(fx), 0.0, 1.0);
  let ty = clamp(fy - floor(fy), 0.0, 1.0);

  let c00 = sampleAccumVec4(x0, y0);
  let c10 = sampleAccumVec4(x1, y0);
  let c01 = sampleAccumVec4(x0, y1);
  let c11 = sampleAccumVec4(x1, y1);

  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let uxPx = u32(clamp(in.uv.x * f32(bu.renderWidth), 0.0, f32(max(1u, bu.renderWidth) - 1u)));
  let uyPx = u32(clamp(in.uv.y * f32(bu.renderHeight), 0.0, f32(max(1u, bu.renderHeight) - 1u)));
  let rawCenter = sampleAccumVec4(uxPx, uyPx);
  let isPortalWorldB = rawCenter.a < 0.0;

  let center = sampleBilinearRGB(in.uv);
  var linearCol = center.rgb;

  let isSpiderVersePixel =
    bu.debugMode == 0u &&
    (bu.styleMode == 0u || (bu.styleMode == 1u && in.uv.x >= bu.splitX2));

  let baseVibe = (bu.styleFeatureMask >> 16u) & 7u;
  let worldBVibe = (bu.styleFeatureMask >> 19u) & 7u;
  let effVibe = select(baseVibe, worldBVibe, isPortalWorldB);

  // CMYK Chromatic Depth-of-Field print misregistration proportional to |depth - zFocus|
  if (isSpiderVersePixel && (bu.styleFeatureMask & STYLE_CMYK) != 0u && bu.cmykStrength > 0.01) {
    let depth = min(abs(center.a), 14.0);
    let defocus = abs(depth - bu.focusDist);
    var cocScale = clamp(max(0.0, defocus - 1.10) * 0.20, 0.0, 1.0) * bu.cmykStrength;
    if (effVibe == 1u) {
      cocScale *= 0.18;
    }
    if (cocScale > 0.02) {
      let pxStep = vec2<f32>(1.0 / f32(max(1u, bu.renderWidth)), 1.0 / f32(max(1u, bu.renderHeight)));
      let shift = vec2<f32>(1.0, 0.38) * (cocScale * 5.2) * pxStep;
      let uvR = clamp(in.uv + shift, vec2<f32>(0.0), vec2<f32>(0.9999));
      let uvB = clamp(in.uv - shift, vec2<f32>(0.0), vec2<f32>(0.9999));
      let rS = sampleBilinearRGB(uvR).r;
      let bS = sampleBilinearRGB(uvB).b;
      linearCol = vec3<f32>(
        mix(linearCol.r, rS, 0.85),
        linearCol.g,
        mix(linearCol.b, bS, 0.85)
      );
    }
  }

  if (bu.debugMode == 0u) {
    let expScale = select(bu.exposure, bu.exposure * 0.85, isSpiderVersePixel && effVibe == 3u);
    var postCol = acesFilmic(linearCol * expScale);
    if (isSpiderVersePixel) {
      if (effVibe == 1u) {
        // Arcane: subtle painterly canvas weave + warm golden oil richness
        let weave = sin(in.uv.x * f32(bu.canvasWidth) * 1.1) * sin(in.uv.y * f32(bu.canvasHeight) * 1.1);
        postCol = clamp(postCol * vec3<f32>(1.03, 0.99, 0.93) + vec3<f32>(weave * 0.012), vec3<f32>(0.0), vec3<f32>(1.0));
      } else if (effVibe == 2u) {
        // Noir: high-contrast graphic ink S-curve
        postCol = smoothstep(vec3<f32>(0.04), vec3<f32>(0.94), postCol);
      } else if (effVibe == 3u) {
        // Watercolor: rich darks preserved via luminance-weighted cold-press cotton tooth
        let grain = sin(in.uv.x * f32(bu.canvasWidth) * 0.85 + sin(in.uv.y * 42.0)) *
                    cos(in.uv.y * f32(bu.canvasHeight) * 0.85);
        let lumP = dot(postCol, vec3<f32>(0.299, 0.587, 0.114));
        let paperMask = smoothstep(0.08, 0.65, lumP);
        let paperMod = vec3<f32>(1.0) + paperMask * (vec3<f32>(0.02, -0.01, -0.06) + vec3<f32>(grain * 0.028));
        postCol = clamp(postCol * paperMod, vec3<f32>(0.0), vec3<f32>(1.0));
      }
    }
    linearCol = pow(clamp(postCol, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  } else {
    linearCol = clamp(linearCol, vec3<f32>(0.0), vec3<f32>(1.0));
    if (bu.debugMode == 3u) {
      linearCol = pow(linearCol, vec3<f32>(1.0 / 2.2));
    }
  }

  // Crisp glowing split-screen wipe dividers in 3-Way Wipe mode
  if (bu.styleMode == 1u && bu.debugMode == 0u) {
    let pxHalfWidth = 1.6 / f32(max(1u, bu.canvasWidth));
    if (abs(in.uv.x - bu.splitX1) < pxHalfWidth) {
      linearCol = mix(linearCol, vec3<f32>(0.05, 0.90, 1.0), 0.95);
    } else if (abs(in.uv.x - bu.splitX2) < pxHalfWidth) {
      linearCol = mix(linearCol, vec3<f32>(1.0, 0.22, 0.60), 0.95);
    }
  }

  return vec4<f32>(linearCol, 1.0);
}
