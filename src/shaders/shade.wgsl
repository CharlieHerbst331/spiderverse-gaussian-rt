struct Uniforms {
  camPos: vec4<f32>,       // xyz = origin, w = fovYRad
  camForward: vec4<f32>,   // xyz = forward, w = aspect
  camRight: vec4<f32>,     // xyz = right, w = tanHalfFov
  camUp: vec4<f32>,        // xyz = up, w = unused
  lightPos: vec4<f32>,     // xyz = light center, w = lightRadius
  lightColor: vec4<f32>,   // rgb = light RGB, w = intensity
  renderParams: vec4<u32>, // x = width, y = height, z = frameIndex, w = flags
  renderParams2: vec4<u32>,// x = shadowSamples, y = debugMode, z = primCount, w = nodeCount
  tuning: vec4<f32>,       // x = exposure, y = shadowBiasScale, z = volDensityScale, w = timeSec
  bvhRoots: vec4<u32>,     // x = surfaceRootIdx, y = volRootIdx (0xffffffffu if none), z = 0, w = 0
  styleParams: vec4<f32>,  // x = hatchFreq, y = halftoneFreq, z = inkThreshold, w = cmykStrength
  styleParams2: vec4<f32>, // x = focusDist, y = splitX1, z = splitX2, w = neonIntensity
  styleFlags: vec4<u32>,   // x = styleMode, y = featureMask, z = sceneId, w = reserved
  neon1PosInt: vec4<f32>,  // xyz = cyan neon center, w = intensity
  neon2PosInt: vec4<f32>,  // xyz = magenta neon center, w = intensity
  indigoShadow: vec4<f32>, // rgb = deep indigo shadow tint, w = gouache bands
};

struct Gaussian {
  posOpacity: vec4<f32>,     // xyz = mu, w = opacity or sigma0
  scaleX: f32,
  scaleY: f32,
  scaleZ: f32,
  packedMat: u32,            // bits: 0..7 rough, 8..15 metal, 16..23 flags, 24..31 seed
  quat: vec4<f32>,           // (qx, qy, qz, qw)
  albedoEmissive: vec4<f32>, // rgb = albedo, w = emissiveStrength
};

struct BVHNode {
  bmin: vec3<f32>,
  leftOrFirst: u32,
  bmax: vec3<f32>,
  primCount: u32,
};

struct GBufferPixel {
  hitT: f32,           // Pass 1: blended tHit (1e20 on sky); Pass 2: min(hitT, tLight)
  albedoRG: u32,       // Pass 1: pack2x16float(albedo.rg); Pass 2: bitcast<u32>(surfColor.r)
  albedoBSurfT: u32,   // Pass 1: pack2x16float(vec2(albedo.b, surfT)); Pass 2: bitcast<u32>(surfColor.g)
  normalOct: u32,      // Pass 1: pack2x16snorm(octEncode(n)); Pass 2: bitcast<u32>(surfColor.b)
  tangentOct: u32,     // Pass 1: pack2x16snorm(octEncode(t1)); Pass 2: bitcast<u32>(surfT)
  domPrim: u32,
  packedMat: u32,
  biasAndCost: u32,    // bits 0..7 = biasU8, bits 8..19 = bvhVisits, bits 20..31 = gTests
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BVHNode>;
@group(0) @binding(3) var<storage, read_write> gbuf: array<GBufferPixel>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>, 4>;

// 2.4 KB workgroup SRAM -> 13 workgroups / 416 threads active per M2 core
var<workgroup> wgStack: array<u32, 608>;
var<workgroup> wgStats: array<atomic<u32>, 4>;

const STACK_CAP: u32 = 19u;
const INVALID_NODE: u32 = 0xffffffffu;

const OPT_AREA_SHADOWS: u32 = 1u << 0u;
const OPT_VOLUMETRIC: u32 = 1u << 1u;
const OPT_ACCUMULATE: u32 = 1u << 2u;
const OPT_SHOW_LIGHT_ORB: u32 = 1u << 3u;

const MAT_VOLUMETRIC: u32 = 1u << 0u;
const MAT_EMISSIVE: u32 = 1u << 1u;
const MAT_REFLECTIVE: u32 = 1u << 2u;
const MAT_NO_SHADOW_CAST: u32 = 1u << 3u;
const MAT_WORLD_B: u32 = 1u << 4u;
const MAT_PORTAL_RIM: u32 = 1u << 5u;

const STYLE_GOUACHE: u32 = 1u << 0u;
const STYLE_HATCHING: u32 = 1u << 1u;
const STYLE_BENDAY: u32 = 1u << 2u;
const STYLE_INK_OUTLINE: u32 = 1u << 3u;
const STYLE_NEON_RIMS: u32 = 1u << 5u;
const STYLE_REFLECTIONS: u32 = 1u << 6u;
const STYLE_GOD_RAYS: u32 = 1u << 7u;
const STYLE_NEON_GI: u32 = 1u << 8u;
const K_REFL: u32 = 6u;

const PORTAL_CENTER: vec3<f32> = vec3<f32>(0.0, 1.72, -0.85);
const PORTAL_RADIUS: f32 = 1.44;

fn hexPortalDist(q: vec2<f32>) -> f32 {
  let r = vec2<f32>(
    q.x * 0.98480775 + q.y * 0.17364818,
    -q.x * 0.17364818 + q.y * 0.98480775
  );
  let a = abs(r);
  return max(dot(a, vec2<f32>(0.8660254, 0.5)), a.y);
}

fn portalStartWorld(ro: vec3<f32>) -> u32 {
  return select(0u, 1u, ro.z < PORTAL_CENTER.z && abs(ro.x - PORTAL_CENTER.x) < 3.0 && ro.y < 5.0);
}

fn evalPortalCrossing(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  if (abs(rd.z) <= 1e-5) {
    return vec2<f32>(-1.0, 1e9);
  }
  let tp = (PORTAL_CENTER.z - ro.z) / rd.z;
  if (tp <= 0.002) {
    return vec2<f32>(-1.0, 1e9);
  }
  let hp = ro.xy + rd.xy * tp - PORTAL_CENTER.xy;
  return vec2<f32>(tp, hexPortalDist(hp));
}

fn primVisibleInWorld(packedMat: u32, targetWorld: u32) -> bool {
  if ((packedMat & (MAT_PORTAL_RIM << 16u)) != 0u) {
    return true;
  }
  let isWorldB = (packedMat & (MAT_WORLD_B << 16u)) != 0u;
  return isWorldB == (targetWorld == 1u);
}

fn evalPortalRimGlow(ro: vec3<f32>, rd: vec3<f32>, maxT: f32, tAnim: f32) -> vec4<f32> {
  if (abs(rd.z) <= 1e-5) {
    return vec4<f32>(0.0);
  }
  let tp = (PORTAL_CENTER.z - ro.z) / rd.z;
  if (tp <= 0.02 || tp >= maxT) {
    return vec4<f32>(0.0);
  }
  let hp = ro.xy + rd.xy * tp - PORTAL_CENTER.xy;
  let hd = hexPortalDist(hp);
  let bandDist = abs(hd - PORTAL_RADIUS);
  if (bandDist > 0.24) {
    return vec4<f32>(0.0);
  }
  let ang = atan2(hp.y, hp.x);
  let crackle = 0.72 + 0.28 * sin(ang * 12.0 + tAnim * 4.5) * cos(ang * 7.0 - tAnim * 3.1);
  let d0 = bandDist / 0.036;
  let d1 = (hd - (PORTAL_RADIUS - 0.08)) / 0.052;
  let d2 = (hd - (PORTAL_RADIUS + 0.065)) / 0.068;
  let core = exp(-(d0 * d0)) * crackle;
  let innerArc = exp(-(d1 * d1)) * select(0.0, 1.0, hd <= PORTAL_RADIUS);
  let outerSpark = exp(-(d2 * d2)) * clamp(sin(ang * 20.0 - tAnim * 6.0) * 0.5 + 0.5, 0.0, 1.0);
  let isNoirRift = u.styleFlags.z == 6u;
  let coreTint = select(vec3<f32>(0.98, 0.90, 1.0), vec3<f32>(0.98, 0.98, 1.0), isNoirRift);
  let innerTint = select(vec3<f32>(0.06, 0.95, 1.0), vec3<f32>(0.95, 0.03, 0.09), isNoirRift);
  let outerTint = select(vec3<f32>(1.0, 0.14, 0.62), vec3<f32>(0.95, 0.60, 0.14), isNoirRift);
  let rimScale = select(1.0, 0.62, isNoirRift);
  let glowRgb = (coreTint * (core * 1.45) +
                innerTint * (innerArc * 1.70 + core * 0.85) +
                outerTint * (outerSpark * 1.85 + core * 0.75)) * rimScale;
  let glowAlpha = clamp((core * 0.90 + innerArc * 0.52 + outerSpark * 0.48) * select(1.0, 0.78, isNoirRift), 0.0, 0.95);
  return vec4<f32>(glowRgb, glowAlpha);
}

fn safeInvDir(d: vec3<f32>) -> vec3<f32> {
  let s = vec3<f32>(
    select(-1.0, 1.0, d.x >= 0.0),
    select(-1.0, 1.0, d.y >= 0.0),
    select(-1.0, 1.0, d.z >= 0.0)
  );
  return s / max(abs(d), vec3<f32>(1e-8));
}

fn intersectAABBFma(
  negRoInvD: vec3<f32>,
  invD: vec3<f32>,
  bmin: vec3<f32>,
  bmax: vec3<f32>,
  tMinRay: f32,
  tMaxRay: f32
) -> vec3<f32> {
  let t0s = fma(bmin, invD, negRoInvD);
  let t1s = fma(bmax, invD, negRoInvD);
  let tsmaller = min(t0s, t1s);
  let tbigger = max(t0s, t1s);
  let tNearRaw = max(tsmaller.x, max(tsmaller.y, tsmaller.z));
  let tEnter = max(tMinRay, tNearRaw);
  let tExit = min(tMaxRay, min(tbigger.x, min(tbigger.y, tbigger.z)));
  return vec3<f32>(tEnter, tExit, tNearRaw);
}

fn erfApprox(x: f32) -> f32 {
  let ax = abs(x);
  if (ax >= 6.0) {
    return select(-1.0, 1.0, x >= 0.0);
  }
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}

fn basisFromQuat(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x;
  let y = q.y;
  let z = q.z;
  let w = q.w;
  let xx = x * x;
  let yy = y * y;
  let zz = z * z;
  let xy = x * y;
  let xz = x * z;
  let yz = y * z;
  let wx = w * x;
  let wy = w * y;
  let wz = w * z;

  let e1 = vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy));
  let e2 = vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx));
  let e3 = vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy));
  return mat3x3<f32>(e1, e2, e3);
}

fn octDecode(e: vec2<f32>) -> vec3<f32> {
  var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
  }
  return normalize(n);
}

// Smooth branchless Duff et al. (2017) ONB with Y polar axis — zero discontinuity across upper hemisphere
fn makeUpperHemisphereONB(n: vec3<f32>) -> mat2x3<f32> {
  let s = select(-1.0, 1.0, n.y >= 0.0);
  let a = -1.0 / (s + n.y);
  let b = n.x * n.z * a;
  let b1 = vec3<f32>(1.0 + s * n.x * n.x * a, -s * n.x, s * b);
  let b2 = vec3<f32>(b, -n.z, s + n.z * n.z * a);
  return mat2x3<f32>(b1, b2);
}

fn ign(pixel: vec2<f32>, frame: u32) -> f32 {
  let jitter = f32(frame % 64u) * 5.588238;
  return fract(52.9829189 * fract(dot(pixel + jitter, vec2<f32>(0.06711056, 0.00583715))));
}

fn evalSurfaceShadowAlpha(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  tMinShadow: f32,
  maxT: f32,
  isPortalScene: bool,
  surfWorld: u32
) -> f32 {
  let packedMat = gaussians[primIdx].packedMat;
  let flags = (packedMat >> 16u) & 0xffu;
  if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) {
    return 0.0;
  }
  if (isPortalScene && !primVisibleInWorld(packedMat, surfWorld)) {
    return 0.0;
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let maxS = max(scale.x, max(scale.y, scale.z));
  let rBound = 2.80 * maxS;
  if (proj + 3.01 * maxS < tMinShadow || proj - 3.01 * maxS > maxT) {
    return 0.0;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return 0.0;
  }

  let invS = 1.0 / scale;
  let R = basisFromQuat(gaussians[primIdx].quat);
  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;

  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return 0.0;
  }
  let b = dot(oTilde, dTilde);
  let tStar = -b / a;
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 7.8) {
    return 0.0;
  }

  let baseGauss = exp(-0.5 * dPerp2);
  let sharpP = max(0.75, u.indigoShadow.w);
  let superGauss = select(baseGauss, exp(-pow(max(1e-7, 0.5 * dPerp2), sharpP)), abs(sharpP - 1.0) > 0.01);
  let maxHalfSpan = 3.01 * maxS;
  if (tStar - maxHalfSpan >= tMinShadow && tStar + maxHalfSpan <= maxT) {
    return min(0.99, posOp.w * superGauss);
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, tMinShadow);
  let t1 = min(tExit, maxT);
  if (t1 <= t0) {
    return 0.0;
  }

  if (tEnter >= tMinShadow && tExit <= maxT) {
    return min(0.99, posOp.w * superGauss);
  }

  let k = sqrt(0.5 * a);
  let F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  return min(0.99, posOp.w * superGauss * F);
}

fn evalVolShadowAlpha(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  tMinShadow: f32,
  maxT: f32,
  isPortalScene: bool,
  surfWorld: u32
) -> f32 {
  let packedMat = gaussians[primIdx].packedMat;
  let flags = (packedMat >> 16u) & 0xffu;
  if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) {
    return 0.0;
  }
  if (isPortalScene && !primVisibleInWorld(packedMat, surfWorld)) {
    return 0.0;
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let rBound = 3.0 * max(scale.x, max(scale.y, scale.z));
  if (proj + rBound < tMinShadow || proj - rBound > maxT) {
    return 0.0;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return 0.0;
  }

  let invS = 1.0 / max(scale, vec3<f32>(1e-4));
  let R = basisFromQuat(gaussians[primIdx].quat);
  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;

  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return 0.0;
  }
  let b = dot(oTilde, dTilde);
  let tStar = -b / a;
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 9.0) {
    return 0.0;
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, tMinShadow);
  let t1 = min(tExit, maxT);
  if (t1 <= t0) {
    return 0.0;
  }

  var F: f32;
  if (tEnter >= tMinShadow && tExit <= maxT) {
    F = erfApprox(sqrt(0.5 * (9.0 - dPerp2)));
  } else {
    let k = sqrt(0.5 * a);
    F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  }
  let tau = posOp.w * u.tuning.z * exp(-0.5 * dPerp2) * sqrt(6.283185307 / a) * F;
  return 1.0 - exp(-tau);
}

fn traceSurfaceShadowSubtree(
  rootIdx: u32,
  ro: vec3<f32>,
  rd: vec3<f32>,
  invD: vec3<f32>,
  negRoInvD: vec3<f32>,
  tMinShadow: f32,
  maxT: f32,
  selfIdx: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  T: ptr<function, f32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> bool {
  if (rootIdx == INVALID_NODE) {
    return false;
  }

  let rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rootIdx].bmin, bvhNodes[rootIdx].bmax, tMinShadow, maxT);
  *bvhVisits += 1u;
  if (rootBox.x > rootBox.y) {
    return false;
  }

  var sp: u32 = 0u;
  var curNode: u32 = rootIdx;

  loop {
    let node = bvhNodes[curNode];
    if (node.primCount > 0u) {
      let first = node.leftOrFirst;
      let end = first + node.primCount;
      for (var i = first; i < end; i += 1u) {
        if (i == selfIdx) {
          continue;
        }
        *gTests += 1u;
        let a = evalSurfaceShadowAlpha(ro, rd, i, tMinShadow, maxT, isPortalScene, surfWorld);
        if (a > 0.005) {
          *T *= (1.0 - a);
          if (*T < 0.02) {
            *T = 0.0;
            return true;
          }
        }
      }
    } else {
      let leftIdx = node.leftOrFirst;
      let rightIdx = leftIdx + 1u;
      let leftBox = intersectAABBFma(
        negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinShadow, maxT
      );
      let rightBox = intersectAABBFma(
        negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinShadow, maxT
      );
      *bvhVisits += 2u;
      let hitL = leftBox.x <= leftBox.y;
      let hitR = rightBox.x <= rightBox.y;

      if (hitL && hitR) {
        let leftCloser = leftBox.x < rightBox.x || (leftBox.x == rightBox.x && leftBox.z <= rightBox.z);
        if (sp < STACK_CAP) {
          wgStack[sp * 32u + localIdx] = select(leftIdx, rightIdx, leftCloser);
          sp += 1u;
        }
        curNode = select(rightIdx, leftIdx, leftCloser);
        continue;
      } else if (hitL) {
        curNode = leftIdx;
        continue;
      } else if (hitR) {
        curNode = rightIdx;
        continue;
      }
    }

    if (sp == 0u) {
      break;
    }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
  }

  return false;
}

fn traceVolShadowSubtree(
  rootIdx: u32,
  ro: vec3<f32>,
  rd: vec3<f32>,
  invD: vec3<f32>,
  negRoInvD: vec3<f32>,
  tMinShadow: f32,
  maxT: f32,
  selfIdx: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  T: ptr<function, f32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> bool {
  if (rootIdx == INVALID_NODE) {
    return false;
  }

  let rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rootIdx].bmin, bvhNodes[rootIdx].bmax, tMinShadow, maxT);
  *bvhVisits += 1u;
  if (rootBox.x > rootBox.y) {
    return false;
  }

  var sp: u32 = 0u;
  var curNode: u32 = rootIdx;

  loop {
    let node = bvhNodes[curNode];
    if (node.primCount > 0u) {
      let first = node.leftOrFirst;
      let end = first + node.primCount;
      for (var i = first; i < end; i += 1u) {
        if (i == selfIdx) {
          continue;
        }
        *gTests += 1u;
        let a = evalVolShadowAlpha(ro, rd, i, tMinShadow, maxT, isPortalScene, surfWorld);
        if (a > 0.005) {
          *T *= (1.0 - a);
          if (*T < 0.02) {
            *T = 0.0;
            return true;
          }
        }
      }
    } else {
      let leftIdx = node.leftOrFirst;
      let rightIdx = leftIdx + 1u;
      let leftBox = intersectAABBFma(
        negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinShadow, maxT
      );
      let rightBox = intersectAABBFma(
        negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinShadow, maxT
      );
      *bvhVisits += 2u;
      let hitL = leftBox.x <= leftBox.y;
      let hitR = rightBox.x <= rightBox.y;

      if (hitL && hitR) {
        let leftCloser = leftBox.x < rightBox.x || (leftBox.x == rightBox.x && leftBox.z <= rightBox.z);
        if (sp < STACK_CAP) {
          wgStack[sp * 32u + localIdx] = select(leftIdx, rightIdx, leftCloser);
          sp += 1u;
        }
        curNode = select(rightIdx, leftIdx, leftCloser);
        continue;
      } else if (hitL) {
        curNode = leftIdx;
        continue;
      } else if (hitR) {
        curNode = rightIdx;
        continue;
      }
    }

    if (sp == 0u) {
      break;
    }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
  }

  return false;
}

fn traceShadowRay(
  ro: vec3<f32>,
  rd: vec3<f32>,
  maxT: f32,
  selfIdx: u32,
  nodeCount: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> f32 {
  if (nodeCount == 0u || maxT <= 0.025) {
    return 1.0;
  }

  let tMinShadow = 0.02;
  let invD = safeInvDir(rd);
  let negRoInvD = -ro * invD;
  var T = 1.0;

  if (traceSurfaceShadowSubtree(u.bvhRoots.x, ro, rd, invD, negRoInvD, tMinShadow, maxT, selfIdx, localIdx, isPortalScene, surfWorld, &T, bvhVisits, gTests)) {
    return 0.0;
  }

  if (T >= 0.02 && (u.renderParams.w & OPT_VOLUMETRIC) != 0u && u.bvhRoots.y != INVALID_NODE) {
    if (traceVolShadowSubtree(u.bvhRoots.y, ro, rd, invD, negRoInvD, tMinShadow, maxT, selfIdx, localIdx, isPortalScene, surfWorld, &T, bvhVisits, gTests)) {
      return 0.0;
    }
  }

  return T;
}

fn evalSurfaceAreaShadow(
  p: vec3<f32>,
  n: vec3<f32>,
  shadowBias: f32,
  selfIdx: u32,
  pixelCoord: vec2<f32>,
  shadowSamples: u32,
  nodeCount: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  sRays: ptr<function, u32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> f32 {
  if ((u.renderParams.w & OPT_AREA_SHADOWS) == 0u) {
    return 1.0;
  }

  var lightCenter = u.lightPos.xyz;
  var lightRadius = max(0.005, u.lightPos.w);
  let vibeB = (u.styleFlags.y >> 19u) & 7u;
  if (isPortalScene && surfWorld == 1u) {
    let dirB = select(normalize(vec3<f32>(0.45, 0.78, 0.42)), normalize(vec3<f32>(-0.32, 0.80, 0.50)), u.styleFlags.z == 6u || vibeB == 2u);
    lightCenter = p + dirB * 12.0;
    lightRadius = 0.55;
  } else if (u.styleFlags.z == 5u) {
    lightCenter = p + normalize(vec3<f32>(0.32, 0.84, -0.44)) * 16.0;
    lightRadius = 0.75;
  }
  let toLightCenter = lightCenter - p;
  let centerDist = length(toLightCenter);
  let centerDir = toLightCenter / max(centerDist, 1e-6);

  if (dot(n, centerDir) <= -0.05) {
    return 0.0;
  }

  let diskBasis = makeUpperHemisphereONB(centerDir);
  let diskU = diskBasis[0];
  let diskV = diskBasis[1];

  let shadowOrigin = p + n * shadowBias;
  let sampleCount = clamp(shadowSamples, 1u, 8u);
  let baseAngle = ign(pixelCoord, u.renderParams.z) * 6.2831853;
  var visSum = 0.0;

  for (var s = 0u; s < sampleCount; s += 1u) {
    var offset = vec2<f32>(0.0);
    if (sampleCount > 1u || lightRadius > 0.01) {
      let angle = baseAngle + f32(s) * 2.39996323;
      let rFrac = sqrt((f32(s) + 0.5) / f32(sampleCount));
      offset = vec2<f32>(cos(angle), sin(angle)) * (rFrac * lightRadius);
    }
    let targetPos = lightCenter + diskU * offset.x + diskV * offset.y;
    let delta = targetPos - shadowOrigin;
    let dist = length(delta);
    let rd = delta / max(dist, 1e-6);

    if (dot(n, rd) <= 0.0) {
      continue;
    }

    *sRays += 1u;
    let maxTrace = max(0.03, dist - lightRadius * 0.25);
    visSum += traceShadowRay(shadowOrigin, rd, maxTrace, selfIdx, nodeCount, localIdx, isPortalScene, surfWorld, bvhVisits, gTests);
  }

  return visSum / f32(sampleCount);
}

fn hatchAxisMask(uCoord: f32, freq: f32, halfWidth: f32, aaWorld: f32) -> f32 {
  let ph = fract(uCoord * freq);
  let distToLine = min(ph, 1.0 - ph);
  let fw = max(0.025, aaWorld * freq * 1.15);
  let fade = 1.0 - smoothstep(0.24, 0.55, fw);
  return (1.0 - smoothstep(halfWidth - fw, halfWidth + fw, distToLine)) * fade;
}

fn evalTriplanarHatch(p: vec3<f32>, triW: vec3<f32>, freq: f32, halfWidth: f32, aaWorld: f32, perp: bool) -> f32 {
  // 35 deg rotated coordinates across 3 orthogonal world planes
  let c = 0.819152;
  let s = 0.573576;
  let uX = select(p.y * c - p.z * s, p.y * s + p.z * c, perp);
  let uY = select(p.x * c - p.z * s, p.x * s + p.z * c, perp);
  let uZ = select(p.x * c - p.y * s, p.x * s + p.y * c, perp);
  return triW.x * hatchAxisMask(uX, freq, halfWidth, aaWorld) +
         triW.y * hatchAxisMask(uY, freq, halfWidth, aaWorld) +
         triW.z * hatchAxisMask(uZ, freq, halfWidth, aaWorld);
}

fn hexDotMaskPlane(uv: vec2<f32>, freq: f32, radiusNorm: f32, aaWorld: f32) -> f32 {
  if (radiusNorm <= 0.01) {
    return 0.0;
  }
  let s = vec2<f32>(uv.x * freq, uv.y * freq * 1.1547005);
  let row = floor(s.y);
  let sx = s.x + (row - 2.0 * floor(row * 0.5)) * 0.5;
  let cell = vec2<f32>(fract(sx) - 0.5, (fract(s.y) - 0.5) * 0.8660254);
  let d = length(cell);
  let fw = max(0.03, aaWorld * freq * 1.1);
  let fade = 1.0 - smoothstep(0.25, 0.55, fw);
  return (1.0 - smoothstep(radiusNorm - fw, radiusNorm + fw, d)) * fade;
}

fn evalTriplanarBenDay(p: vec3<f32>, triW: vec3<f32>, freq: f32, radiusNorm: f32, aaWorld: f32) -> f32 {
  return triW.x * hexDotMaskPlane(p.yz, freq, radiusNorm, aaWorld) +
         triW.y * hexDotMaskPlane(p.xz, freq, radiusNorm, aaWorld) +
         triW.z * hexDotMaskPlane(p.xy, freq, radiusNorm, aaWorld);
}

struct PortalBeam {
  vis: f32,
  aperture: f32,
  edgeGlow: f32,
  ndotl: f32,
  spec: f32,
  beamDist: f32,
};

fn evalCrossPortalShadowAlpha(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  tMinShadow: f32,
  maxT: f32,
  tpCross: f32
) -> f32 {
  let packedMat = gaussians[primIdx].packedMat;
  let flags = (packedMat >> 16u) & 0xffu;
  if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) {
    return 0.0;
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let maxS = max(scale.x, max(scale.y, scale.z));
  let rBound = 2.80 * maxS;
  if (proj + 3.01 * maxS < tMinShadow || proj - 3.01 * maxS > maxT) {
    return 0.0;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return 0.0;
  }

  let invS = 1.0 / scale;
  let R = basisFromQuat(gaussians[primIdx].quat);
  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;

  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return 0.0;
  }
  let b = dot(oTilde, dTilde);
  let tStar = -b / a;
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 7.8) {
    return 0.0;
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, tMinShadow);
  let t1 = min(tExit, maxT);
  if (t1 <= t0) {
    return 0.0;
  }

  let tRep = clamp(tStar, t0, t1);
  let reqWorld = select(0u, 1u, tRep >= tpCross);
  if (!primVisibleInWorld(packedMat, reqWorld)) {
    return 0.0;
  }

  let baseGauss = exp(-0.5 * dPerp2);
  let sharpP = max(0.75, u.indigoShadow.w);
  let superGauss = select(baseGauss, exp(-pow(max(1e-7, 0.5 * dPerp2), sharpP)), abs(sharpP - 1.0) > 0.01);
  if (tEnter >= tMinShadow && tExit <= maxT) {
    return min(0.99, posOp.w * superGauss);
  }
  let k = sqrt(0.5 * a);
  let F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  return min(0.99, posOp.w * superGauss * F);
}

fn traceCrossPortalShadowRay(
  ro: vec3<f32>,
  rd: vec3<f32>,
  maxT: f32,
  tpCross: f32,
  selfIdx: u32,
  nodeCount: u32,
  localIdx: u32,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> f32 {
  let surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE || maxT <= 0.025) {
    return 1.0;
  }
  let tMinShadow = 0.02;
  let invD = safeInvDir(rd);
  let negRoInvD = -ro * invD;
  let rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot].bmin, bvhNodes[surfRoot].bmax, tMinShadow, maxT);
  *bvhVisits += 1u;
  if (rootBox.x > rootBox.y) {
    return 1.0;
  }

  var T = 1.0;
  var sp: u32 = 0u;
  var curNode: u32 = surfRoot;
  loop {
    let node = bvhNodes[curNode];
    if (node.primCount > 0u) {
      let first = node.leftOrFirst;
      let end = first + node.primCount;
      for (var i = first; i < end; i += 1u) {
        if (i == selfIdx) {
          continue;
        }
        *gTests += 1u;
        let a = evalCrossPortalShadowAlpha(ro, rd, i, tMinShadow, maxT, tpCross);
        if (a > 0.005) {
          T *= (1.0 - a);
          if (T < 0.02) {
            return 0.0;
          }
        }
      }
    } else {
      let leftIdx = node.leftOrFirst;
      let rightIdx = leftIdx + 1u;
      let leftBox = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinShadow, maxT);
      let rightBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinShadow, maxT);
      *bvhVisits += 2u;
      let hitL = leftBox.x <= leftBox.y;
      let hitR = rightBox.x <= rightBox.y;
      if (hitL && hitR) {
        let leftCloser = leftBox.x < rightBox.x || (leftBox.x == rightBox.x && leftBox.z <= rightBox.z);
        if (sp < STACK_CAP) {
          wgStack[sp * 32u + localIdx] = select(leftIdx, rightIdx, leftCloser);
          sp += 1u;
        }
        curNode = select(rightIdx, leftIdx, leftCloser);
        continue;
      } else if (hitL) {
        curNode = leftIdx;
        continue;
      } else if (hitR) {
        curNode = rightIdx;
        continue;
      }
    }
    if (sp == 0u) {
      break;
    }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
  }
  return T;
}

fn evalCrossPortalBeam(
  p: vec3<f32>,
  n: vec3<f32>,
  rdCam: vec3<f32>,
  shadowBias: f32,
  selfIdx: u32,
  packedMat: u32,
  pixelCoord: vec2<f32>,
  nodeCount: u32,
  localIdx: u32,
  hitWorld: u32,
  sRays: ptr<function, u32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> PortalBeam {
  var b: PortalBeam;
  b.vis = 0.0;
  b.aperture = 0.0;
  b.edgeGlow = 0.0;
  b.ndotl = 0.0;
  b.spec = 0.0;
  b.beamDist = 10.0;

  let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
  let portalFilter = (u.styleFlags.y >> 22u) & 7u;
  if (!isPortal || hitWorld != 0u || portalFilter >= 4u || p.z <= PORTAL_CENTER.z + 0.02) {
    return b;
  }

  let portalLightPos = select(vec3<f32>(-0.25, 2.85, -3.45), vec3<f32>(-0.85, 3.30, -3.45), u.styleFlags.z == 6u);
  let toLB = portalLightPos - p;
  let distB = length(toLB);
  let dirB = toLB / max(distB, 1e-6);
  if (dirB.z >= -0.02 || dot(n, dirB) <= -0.04) {
    return b;
  }

  let tp = (PORTAL_CENTER.z - p.z) / dirB.z;
  if (tp <= 0.02 || tp >= distB) {
    return b;
  }

  let hd = hexPortalDist(p.xy + dirB.xy * tp - PORTAL_CENTER.xy);
  if (hd >= PORTAL_RADIUS + 0.08) {
    return b;
  }

  let nDot = max(dot(n, dirB), 0.0);
  b.aperture = 1.0 - smoothstep(PORTAL_RADIUS - 0.055, PORTAL_RADIUS + 0.015, hd);
  let ed = clamp((hd - PORTAL_RADIUS) / 0.040, -6.0, 6.0);
  b.edgeGlow = exp(-(ed * ed)) * smoothstep(-0.02, 0.16, dot(n, dirB));
  b.ndotl = nDot;
  b.beamDist = distB;

  let roughness = clamp(f32(packedMat & 0xffu) / 255.0, 0.04, 1.0);
  let hB = normalize(dirB - rdCam);
  b.spec = pow(max(dot(n, hB), 0.0), mix(110.0, 12.0, roughness)) * 2.1 * nDot;

  if (b.aperture > 0.002 && nDot > 0.001) {
    var pVis = 1.0;
    if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
      let diskBasis = makeUpperHemisphereONB(dirB);
      let angle = ign(pixelCoord + vec2<f32>(29.0, 53.0), u.renderParams.z) * 6.2831853;
      let jRadius = 0.032;
      let targetLB = portalLightPos + (diskBasis[0] * cos(angle) + diskBasis[1] * sin(angle)) * jRadius;
      let sOrig = p + n * shadowBias;
      let delta = targetLB - sOrig;
      let sDist = length(delta);
      let sDir = delta / max(sDist, 1e-6);
      if (dot(n, sDir) > 0.0 && sDir.z < -0.01) {
        let tpShadow = (PORTAL_CENTER.z - sOrig.z) / sDir.z;
        *sRays += 1u;
        pVis = traceCrossPortalShadowRay(sOrig, sDir, max(0.03, sDist - 0.12), tpShadow, selfIdx, nodeCount, localIdx, bvhVisits, gTests);
      } else {
        pVis = 0.0;
      }
    }
    b.vis = pVis;
  }
  return b;
}

struct SurfaceLit {
  photoCol: vec3<f32>,
  ndotlKey: f32,
  specKey: f32,
  neon1Col: vec3<f32>,
  neon2Col: vec3<f32>,
  specNeon1: f32,
  specNeon2: f32,
  emissive: vec3<f32>,
  isEmissive: bool,
};

fn computeSurfaceLighting(
  p: vec3<f32>,
  rd: vec3<f32>,
  n: vec3<f32>,
  albedo: vec3<f32>,
  packedMat: u32,
  domPrim: u32,
  vis: f32
) -> SurfaceLit {
  var out: SurfaceLit;
  let roughness = clamp(f32(packedMat & 0xffu) / 255.0, 0.04, 1.0);
  let metallic = f32((packedMat >> 8u) & 0xffu) / 255.0;
  let flags = (packedMat >> 16u) & 0xffu;
  out.isEmissive = (flags & MAT_EMISSIVE) != 0u;
  let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
  let isWorldB = isPortal && (flags & MAT_WORLD_B) != 0u;
  let vibeA = (u.styleFlags.y >> 16u) & 7u;
  let vibeB = (u.styleFlags.y >> 19u) & 7u;

  var lDir: vec3<f32>;
  var lightIrrad: vec3<f32>;
  if (isWorldB) {
    if (u.styleFlags.z == 6u || vibeB == 2u) {
      lDir = normalize(vec3<f32>(-0.32, 0.80, 0.50));
      lightIrrad = vec3<f32>(0.96, 0.98, 1.05) * 3.0;
    } else {
      lDir = normalize(vec3<f32>(0.45, 0.78, 0.42));
      lightIrrad = vec3<f32>(1.0, 0.86, 0.62) * 3.1;
    }
  } else if (u.styleFlags.z == 5u) {
    lDir = normalize(vec3<f32>(0.32, 0.84, -0.44));
    lightIrrad = u.lightColor.rgb * (u.lightColor.w * 0.85);
  } else {
    let toLight = u.lightPos.xyz - p;
    let dist2 = max(1.0, dot(toLight, toLight));
    lDir = normalize(toLight);
    let atten = u.lightColor.w / (1.0 + 0.032 * dist2);
    lightIrrad = u.lightColor.rgb * atten;
  }

  let v = -rd;
  let ndotl = max(dot(n, lDir), 0.0);
  let ndotv = max(dot(n, v), 0.001);
  out.ndotlKey = ndotl;

  let h = normalize(lDir + v);
  let ndoth = max(dot(n, h), 0.0);
  let vdoth = max(dot(v, h), 0.0);

  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
  let shininess = mix(220.0, 6.0, roughness * roughness);
  let specNorm = (shininess + 8.0) / 25.13274;
  let specScalar = specNorm * pow(ndoth, shininess) * ndotl;
  out.specKey = specScalar;
  let spec = fresnel * specScalar;

  let diff = (1.0 - metallic) * albedo * ndotl;
  let direct = (diff + spec) * lightIrrad * vis;

  out.neon1Col = vec3<f32>(0.0);
  out.neon2Col = vec3<f32>(0.0);
  out.specNeon1 = 0.0;
  out.specNeon2 = 0.0;

  if (isWorldB) {
    if (u.styleFlags.z == 6u) {
      let n1Pos = vec3<f32>(0.96, 1.88, -3.38);
      let toN1 = n1Pos - p;
      let d1Sq = max(0.35, dot(toN1, toN1));
      let n1Dir = normalize(toN1);
      let n1Atten = 2.4 / (1.0 + 0.24 * d1Sq);
      let n1Ndotl = max(dot(n, n1Dir), 0.0);
      let h1 = normalize(n1Dir + v);
      out.specNeon1 = pow(max(dot(n, h1), 0.0), mix(64.0, 8.0, roughness)) * n1Atten;
      out.neon1Col = vec3<f32>(1.0, 0.08, 0.14) * (n1Atten * n1Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);

      let n2Pos = vec3<f32>(-1.15, 2.35, -3.45);
      let toN2 = n2Pos - p;
      let d2Sq = max(0.35, dot(toN2, toN2));
      let n2Dir = normalize(toN2);
      let n2Atten = 1.45 / (1.0 + 0.22 * d2Sq);
      let n2Ndotl = max(dot(n, n2Dir), 0.0);
      let h2 = normalize(n2Dir + v);
      out.specNeon2 = pow(max(dot(n, h2), 0.0), mix(64.0, 8.0, roughness)) * n2Atten;
      out.neon2Col = vec3<f32>(0.76, 0.84, 1.0) * (n2Atten * n2Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);
    } else {
      let n1Pos = vec3<f32>(-2.2, 2.6, -3.5);
      let toN1 = n1Pos - p;
      let d1Sq = max(0.35, dot(toN1, toN1));
      let n1Dir = normalize(toN1);
      let n1Atten = 2.2 / (1.0 + 0.22 * d1Sq);
      let n1Ndotl = max(dot(n, n1Dir), 0.0);
      let h1 = normalize(n1Dir + v);
      out.specNeon1 = pow(max(dot(n, h1), 0.0), mix(64.0, 8.0, roughness)) * n1Atten;
      out.neon1Col = vec3<f32>(0.05, 0.94, 1.0) * (n1Atten * n1Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);

      let n2Pos = vec3<f32>(2.4, 3.0, -4.2);
      let toN2 = n2Pos - p;
      let d2Sq = max(0.35, dot(toN2, toN2));
      let n2Dir = normalize(toN2);
      let n2Atten = 2.1 / (1.0 + 0.22 * d2Sq);
      let n2Ndotl = max(dot(n, n2Dir), 0.0);
      let h2 = normalize(n2Dir + v);
      out.specNeon2 = pow(max(dot(n, h2), 0.0), mix(64.0, 8.0, roughness)) * n2Atten;
      out.neon2Col = vec3<f32>(1.0, 0.14, 0.62) * (n2Atten * n2Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);
    }
  } else if (u.styleFlags.z == 3u && u.styleParams2.w > 0.01) {
    let neonScale = u.styleParams2.w * 0.85;
    let toN1 = u.neon1PosInt.xyz - p;
    let d1Sq = max(0.35, dot(toN1, toN1));
    let n1Dir = normalize(toN1);
    let n1Atten = (u.neon1PosInt.w * neonScale) / (1.0 + 0.42 * d1Sq);
    let n1Ndotl = max(dot(n, n1Dir), 0.0);
    let h1 = normalize(n1Dir + v);
    out.specNeon1 = pow(max(dot(n, h1), 0.0), mix(64.0, 8.0, roughness)) * n1Atten;
    out.neon1Col = vec3<f32>(1.0, 0.36, 0.14) * (n1Atten * n1Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);

    let toN2 = u.neon2PosInt.xyz - p;
    let d2Sq = max(0.35, dot(toN2, toN2));
    let n2Dir = normalize(toN2);
    let n2Atten = (u.neon2PosInt.w * neonScale) / (1.0 + 0.42 * d2Sq);
    let n2Ndotl = max(dot(n, n2Dir), 0.0);
    let h2 = normalize(n2Dir + v);
    out.specNeon2 = pow(max(dot(n, h2), 0.0), mix(64.0, 8.0, roughness)) * n2Atten;
    out.neon2Col = vec3<f32>(0.08, 0.85, 0.95) * (n2Atten * n2Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);
  } else if ((u.styleFlags.z == 0u || u.styleFlags.z == 2u || isPortal) && u.styleParams2.w > 0.01) {
    let neonScale = u.styleParams2.w * select(1.0, 0.42, u.styleFlags.z == 2u);
    let falloffK = select(0.20, 0.30, isPortal);

    let toN1 = u.neon1PosInt.xyz - p;
    let d1Sq = max(0.35, dot(toN1, toN1));
    let n1Dir = normalize(toN1);
    let n1Atten = (u.neon1PosInt.w * neonScale) / (1.0 + falloffK * d1Sq);
    let n1Ndotl = max(dot(n, n1Dir), 0.0);
    let h1 = normalize(n1Dir + v);
    out.specNeon1 = pow(max(dot(n, h1), 0.0), mix(64.0, 8.0, roughness)) * n1Atten;
    let n1Rgb = select(vec3<f32>(0.06, 0.90, 1.0), vec3<f32>(0.08, 0.92, 0.72), isPortal);
    out.neon1Col = n1Rgb * (n1Atten * n1Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);

    let toN2 = u.neon2PosInt.xyz - p;
    let d2Sq = max(0.35, dot(toN2, toN2));
    let n2Dir = normalize(toN2);
    let n2Atten = (u.neon2PosInt.w * neonScale) / (1.0 + falloffK * d2Sq);
    let n2Ndotl = max(dot(n, n2Dir), 0.0);
    let h2 = normalize(n2Dir + v);
    out.specNeon2 = pow(max(dot(n, h2), 0.0), mix(64.0, 8.0, roughness)) * n2Atten;
    let n2Rgb = select(vec3<f32>(1.0, 0.16, 0.56), select(vec3<f32>(0.95, 0.24, 0.68), vec3<f32>(1.0, 0.12, 0.20), u.styleFlags.z == 6u), isPortal);
    out.neon2Col = n2Rgb * (n2Atten * n2Ndotl) * (vec3<f32>(0.35) + 0.65 * albedo);
  }

  let skyMix = 0.5 + 0.5 * n.y;
  var ambientLight = select(
    mix(vec3<f32>(0.05, 0.055, 0.085), vec3<f32>(0.16, 0.21, 0.34), skyMix),
    mix(vec3<f32>(0.045, 0.042, 0.115), vec3<f32>(0.12, 0.14, 0.30), skyMix),
    u.styleFlags.z == 0u
  );
  if (u.styleFlags.z == 3u) {
    ambientLight = mix(vec3<f32>(0.016, 0.018, 0.044), vec3<f32>(0.045, 0.052, 0.105), skyMix);
  } else if (isPortal) {
    let ambA = select(
      mix(vec3<f32>(0.020, 0.046, 0.060), vec3<f32>(0.052, 0.110, 0.140), skyMix),
      mix(vec3<f32>(0.032, 0.034, 0.042), vec3<f32>(0.092, 0.096, 0.115), skyMix),
      vibeA == 2u
    );
    let ambB = select(
      select(
        mix(vec3<f32>(0.045, 0.042, 0.115), vec3<f32>(0.12, 0.14, 0.30), skyMix),
        mix(vec3<f32>(0.024, 0.052, 0.068), vec3<f32>(0.060, 0.125, 0.155), skyMix),
        vibeB == 1u
      ),
      mix(vec3<f32>(0.032, 0.034, 0.044), vec3<f32>(0.095, 0.100, 0.125), skyMix),
      vibeB == 2u || u.styleFlags.z == 6u
    );
    ambientLight = select(ambA, ambB, isWorldB);
  }
  let rimDir = normalize(vec3<f32>(-0.75, 0.35, -0.55));
  let rimTerm = pow(1.0 - ndotv, 2.5) * max(dot(n, rimDir), 0.0);
  let rimFill = vec3<f32>(0.18, 0.28, 0.48) * rimTerm;

  let ambient = albedo * (1.0 - 0.5 * metallic) * ambientLight + mix(vec3<f32>(0.02), albedo, metallic) * rimFill;
  out.emissive = select(vec3<f32>(0.0), albedo * gaussians[domPrim].albedoEmissive.w, out.isEmissive);
  out.photoCol = direct + out.neon1Col + out.neon2Col + ambient + out.emissive;
  return out;
}

fn shadeNaive2DFilter(
  lit: SurfaceLit,
  n: vec3<f32>,
  rd: vec3<f32>,
  pixelCoord: vec2<f32>
) -> vec3<f32> {
  if (lit.isEmissive) {
    return lit.emissive;
  }
  // Flatten photo RGB into 4 screen-space posterized bands (preserve readable dark tint so 2D stripes stay visible)
  let lum = dot(lit.photoCol, vec3<f32>(0.299, 0.587, 0.114));
  let qLum = max(0.11, floor(clamp(lum, 0.0, 1.4) * 4.4 + 0.42) / 4.4);
  var col = lit.photoCol * (qLum / max(lum, 0.025));

  // Naive 2D screen-space Ben-Day dots (glued to screen -> visibly swims on orbit)
  let hexUV = vec2<f32>(pixelCoord.x / 7.5, pixelCoord.y / (7.5 * 0.866));
  let row = floor(hexUV.y);
  let cell = vec2<f32>(fract(hexUV.x + (row - 2.0 * floor(row * 0.5)) * 0.5) - 0.5, fract(hexUV.y) - 0.5);
  let dotD = length(cell);
  let specAmt = clamp(lit.specKey * 0.45, 0.0, 1.0);
  if (specAmt > 0.12 && dotD < 0.34 * specAmt) {
    col = mix(col, vec3<f32>(1.0, 0.94, 0.82), 0.78);
  }

  // Naive 2D screen-space shadow hatching (glued to viewport pixels)
  if (lum < 0.18) {
    let diag1 = abs(fract((pixelCoord.x + pixelCoord.y) / 9.0) - 0.5);
    let diag2 = abs(fract((pixelCoord.x - pixelCoord.y) / 9.0) - 0.5);
    if (diag1 < 0.13 || (lum < 0.09 && diag2 < 0.13)) {
      col *= 0.25;
    }
  }

  if (abs(dot(n, -rd)) < 0.22) {
    col *= 0.15;
  }
  return col;
}

fn shadeSpiderVerse(
  p: vec3<f32>,
  rd: vec3<f32>,
  n: vec3<f32>,
  albedo: vec3<f32>,
  packedMat: u32,
  vis: f32,
  hitDist: f32,
  height: u32,
  lit: SurfaceLit,
  giBounce: vec3<f32>,
  beam: PortalBeam
) -> vec3<f32> {
  let mask = u.styleFlags.y;
  let vibeA = (mask >> 16u) & 7u;
  let vibeB = (mask >> 19u) & 7u;
  let portalFilter = (mask >> 22u) & 7u;
  let isPortalScene = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
  let isPortalWorldB = isPortalScene && (packedMat & (MAT_WORLD_B << 16u)) != 0u;
  let vibeId = select(vibeA, vibeB, isPortalWorldB);

  if (lit.isEmissive) {
    if (vibeId == 2u) {
      let lumE = dot(lit.emissive, vec3<f32>(0.299, 0.587, 0.114));
      let cMax = max(albedo.r, max(albedo.g, albedo.b));
      let cMin = min(albedo.r, min(albedo.g, albedo.b));
      let accent = clamp((cMax - cMin - 0.35) * 3.0, 0.0, 1.0);
      return mix(vec3<f32>(lumE), lit.emissive + albedo * 0.45, accent);
    }
    return lit.emissive + albedo * 0.45;
  }

  let strokeSeed = f32((packedMat >> 24u) & 0xffu) / 255.0;
  let pixelFootprint = max(0.0005, hitDist * (2.0 * u.camRight.w / f32(max(1u, height))));
  let aw = pow(abs(n), vec3<f32>(6.0));
  let triW = aw / max(1e-5, aw.x + aw.y + aw.z);

  let isSponza = u.styleFlags.z == 5u;
  let isMidnight = u.styleFlags.z == 3u && !isPortalWorldB;
  let dL = length(u.lightPos.xyz - p);
  let keyFalloff = select(1.0, 1.0 / (1.0 + 0.14 * dL * dL), isMidnight);
  let neonLum = clamp(max(dot(lit.neon1Col, vec3<f32>(0.35)), dot(lit.neon2Col, vec3<f32>(0.35))), 0.0, 0.65);
  let sponzaHemi = select(0.0, 0.14 + 0.12 * (0.5 + 0.5 * n.y), isSponza && vibeId != 2u);
  let rawLit = clamp(lit.ndotlKey * keyFalloff * (0.28 + 0.72 * vis) + select(0.45, 0.58, isMidnight) * neonLum + sponzaHemi, 0.0, 1.0);
  let giMag = clamp(max(giBounce.r, max(giBounce.g, giBounce.b)), 0.0, 1.5);
  var col: vec3<f32>;

  // Base pigment transformed per Vibe Preset
  var baseAlb = albedo;
  if (vibeId == 1u) {
    // Arcane Painterly Oil: subtle warm brush pigment richness per strokeSeed
    let brushTint = mix(vec3<f32>(0.92, 0.90, 0.86), vec3<f32>(1.08, 1.04, 0.95), strokeSeed);
    baseAlb = clamp(albedo * brushTint, vec3<f32>(0.02), vec3<f32>(1.0));
  } else if (vibeId == 2u) {
    // Noir Ink: stark monochrome except vivid crimson/cyan accents
    let lumA = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let cMax = max(albedo.r, max(albedo.g, albedo.b));
    let cMin = min(albedo.r, min(albedo.g, albedo.b));
    let chroma = clamp((cMax - cMin - 0.36) * 2.8, 0.0, 1.0);
    baseAlb = mix(vec3<f32>(lumA * 0.92), albedo * 1.15, chroma);
  } else if (vibeId == 3u) {
    // Rich Inked Watercolor: saturated pigment wash without milky haze
    let lumW = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    baseAlb = clamp(mix(vec3<f32>(lumW), albedo, 1.18) * mix(0.90, 1.08, strokeSeed), vec3<f32>(0.02), vec3<f32>(1.0));
  }

  // 1. Direct Diffuse -> Vibe-Specific Gouache / Wash / Noir Bands
  if ((mask & STYLE_GOUACHE) != 0u) {
    if (vibeId == 1u) {
      // Arcane: soft 5-band painterly smoothsteps + deep petrol-teal shadows
      let b1 = smoothstep(0.06, 0.22, rawLit);
      let b2 = smoothstep(0.26, 0.46, rawLit);
      let b3 = smoothstep(0.52, 0.70, rawLit);
      let b4 = smoothstep(0.75, 0.92, rawLit);
      let stepped = 0.08 + 0.18 * b1 + 0.24 * b2 + 0.26 * b3 + 0.24 * b4;
      let arcaneShadow = mix(baseAlb * 0.24, vec3<f32>(0.032, 0.095, 0.125), 0.65);
      let warmPaint = baseAlb * mix(vec3<f32>(0.95, 0.93, 0.90), vec3<f32>(1.18, 1.03, 0.82), b3);
      col = mix(arcaneShadow, warmPaint, stepped);
      col += lit.neon1Col * 0.65 + lit.neon2Col * 0.65;
    } else if (vibeId == 2u) {
      // Noir: ultra-crisp 3-value graphic ink/chalk contrast
      let k1 = smoothstep(0.18, 0.23, rawLit);
      let k2 = smoothstep(0.56, 0.62, rawLit);
      let kStep = 0.035 + 0.34 * k1 + 0.625 * k2;
      let noirShadow = baseAlb * 0.08;
      let noirLit = baseAlb * 1.14;
      col = mix(noirShadow, noirLit, kStep);
      col += (lit.neon1Col + lit.neon2Col) * 0.50;
    } else if (vibeId == 3u) {
      // Saturated Deep Watercolor + Prussian/Plum Shadow + Wet Drying-Edge Bloom
      let w1 = smoothstep(0.06, 0.34, rawLit);
      let w2 = smoothstep(0.38, 0.76, rawLit);
      let w3 = smoothstep(0.76, 0.94, rawLit);
      let wStep = 0.07 + 0.28 * w1 + 0.40 * w2 + 0.25 * w3;
      let wcShadow = mix(baseAlb * 0.22, vec3<f32>(0.055, 0.045, 0.165), 0.58);
      let wcLit = baseAlb * mix(vec3<f32>(0.94, 0.92, 1.04), vec3<f32>(1.12, 1.03, 0.92), w2);
      col = mix(wcShadow, wcLit, wStep);
      let edgeBloom = sin(w1 * 3.14159) * 0.18;
      col *= (1.0 - edgeBloom * (0.65 + 0.35 * strokeSeed));
      col += (lit.neon1Col + lit.neon2Col) * 0.38;
    } else {
      // Spider-Verse Electric Comic (default) + Midnight low-key shadow floor
      let b1 = smoothstep(0.11, 0.17, rawLit);
      let b2 = smoothstep(0.38, 0.45, rawLit);
      let b3 = smoothstep(0.70, 0.78, rawLit);
      let floorBand = select(0.06, 0.03, isMidnight);
      let stepped = floorBand + 0.20 * b1 + 0.34 * b2 + (1.0 - floorBand - 0.54) * b3;
      let shadowTarget = select(u.indigoShadow.rgb, vec3<f32>(0.022, 0.020, 0.075), isMidnight);
      let indigoShadow = mix(baseAlb * select(0.22, 0.16, isMidnight), shadowTarget, select(select(0.62, 0.28, isSponza), 0.72, isMidnight));
      let warmLit = baseAlb * mix(vec3<f32>(0.92, 0.94, 1.04), u.lightColor.rgb * 1.15, b2);
      col = mix(indigoShadow, warmLit, stepped);
      let nGain = select(0.85, 0.55, isMidnight);
      col += (lit.neon1Col + lit.neon2Col) * nGain;
    }
  } else {
    col = lit.photoCol;
  }

  // One-Bounce Ray-Traced Neon GI Color Bleed & Shadow Ink Tinting
  var giInkTint = vec3<f32>(0.0);
  var giInkMix = 0.0;
  if ((mask & STYLE_NEON_GI) != 0u && giMag > 0.005) {
    let shadowBleed = 0.24 + 0.36 * (1.0 - vis * clamp(lit.ndotlKey * 1.4, 0.0, 1.0));
    col += baseAlb * giBounce * shadowBleed;
    giInkTint = clamp(giBounce, vec3<f32>(0.0), vec3<f32>(1.0)) * 0.85;
    giInkMix = clamp(giMag * 0.52, 0.0, 0.62);
  }

  // 2. Area-Shadow Visibility V -> Progressive 3D Triplanar Cross-Hatching
  if ((mask & STYLE_HATCHING) != 0u) {
    let shadowMetric = clamp(vis * smoothstep(0.0, 0.32, lit.ndotlKey), 0.0, 1.0);
    let hFreq = select(u.styleParams.x, u.styleParams.x * 1.18, vibeId == 2u);
    let h1 = evalTriplanarHatch(p, triW, hFreq, 0.16, pixelFootprint, false);
    let h2 = evalTriplanarHatch(p, triW, hFreq, 0.15, pixelFootprint, true);
    let penMax = select(0.76, 0.86, vibeId == 2u);
    let penumbraMask = smoothstep(penMax, 0.34, shadowMetric) * (1.0 - smoothstep(0.0, 0.45, neonLum));
    let umbraMask = smoothstep(0.26, 0.06, shadowMetric) * (1.0 - smoothstep(0.08, 0.50, neonLum));
    let strengthScale = select(
      1.0,
      select(select(0.42, 0.28, vibeId == 3u), 1.22, vibeId == 2u),
      vibeId > 0u
    ) * select(1.0, 0.55, isSponza);
    let hatchInk = clamp((penumbraMask * h1 * 0.78 + umbraMask * h2 * 0.72) * strengthScale, 0.0, 0.90);
    var baseInk = vec3<f32>(0.032, 0.025, 0.105);
    if (vibeId == 1u) {
      baseInk = vec3<f32>(0.045, 0.068, 0.088);
    } else if (vibeId == 2u) {
      baseInk = vec3<f32>(0.012, 0.012, 0.016);
    } else if (vibeId == 3u) {
      baseInk = vec3<f32>(0.06, 0.05, 0.16);
    }
    let inkCol = mix(baseInk, giInkTint, giInkMix);
    col = mix(col, inkCol, hatchInk);
  }

  // 3. Specular & Mid-Tone Print -> Ben-Day Halftones (or Painterly Glaze in Arcane/Watercolor)
  if ((mask & STYLE_BENDAY) != 0u) {
    let keySpec = clamp(lit.specKey * vis * 0.45, 0.0, 1.0);
    let neonSpec = clamp((lit.specNeon1 + lit.specNeon2) * 0.55, 0.0, 1.0);
    let maxSpec = max(keySpec, neonSpec) * select(1.0, 0.52, isMidnight);
    if (vibeId == 1u) {
      if (maxSpec > 0.10) {
        col = mix(col, vec3<f32>(1.0, 0.86, 0.62) * 1.10, smoothstep(0.10, 0.55, maxSpec) * 0.52);
      }
    } else if (vibeId == 3u) {
      if (maxSpec > 0.22) {
        col = mix(col, vec3<f32>(0.98, 0.96, 0.92), smoothstep(0.22, 0.72, maxSpec) * 0.45);
      }
    } else {
      if (maxSpec > 0.09) {
        let rDot = clamp(0.16 + 0.30 * maxSpec, 0.14, 0.45);
        let bd = evalTriplanarBenDay(p, triW, u.styleParams.y, rDot, pixelFootprint);
        var dotCol = vec3<f32>(0.96, 0.97, 0.99);
        if (vibeId == 0u) {
          let cyanBias = clamp(lit.specNeon1 / max(1e-4, lit.specNeon1 + lit.specNeon2 + lit.specKey), 0.0, 1.0);
          let magBias = clamp(lit.specNeon2 / max(1e-4, lit.specNeon1 + lit.specNeon2 + lit.specKey), 0.0, 1.0);
          let cN1 = select(vec3<f32>(0.18, 0.95, 1.0), vec3<f32>(1.0, 0.58, 0.24), isMidnight);
          let cN2 = select(vec3<f32>(1.0, 0.32, 0.72), vec3<f32>(0.12, 0.88, 1.0), isMidnight);
          dotCol = mix(vec3<f32>(1.0, 0.94, 0.78), cN1, cyanBias) * (1.0 - 0.5 * magBias)
                 + cN2 * (0.65 * magBias);
        }
        col = mix(col, dotCol * 1.15, bd * smoothstep(0.09, 0.38, maxSpec) * select(0.86, 0.58, isMidnight));
      } else if (rawLit > 0.18 && rawLit < 0.48) {
        let midBD = evalTriplanarBenDay(p, triW, u.styleParams.y * 0.85, 0.21, pixelFootprint);
        let midCol = select(vec3<f32>(0.18), u.indigoShadow.rgb * 0.85, vibeId == 0u);
        col = mix(col, midCol, midBD * 0.30);
      }
    }
  }

  // 4. Grazing Ink Contours + Vibe Rim Accents (+ Neon GI rim boost)
  let ndotv = abs(dot(n, -rd));
  let inkThresh = select(u.styleParams.z, u.styleParams.z * 1.28, vibeId == 2u);
  let horizSuppress = select(1.0, 1.0 - smoothstep(0.68, 0.90, abs(n.y)), u.styleFlags.z == 5u);
  if ((mask & STYLE_INK_OUTLINE) != 0u && ndotv < inkThresh * 1.35) {
    let outerContour = (1.0 - smoothstep(inkThresh * 0.52, inkThresh * 0.92, ndotv)) * horizSuppress;
    var contourCol = vec3<f32>(0.022, 0.018, 0.078);
    var contourWeight = outerContour * 0.94;

    if (vibeId == 1u) {
      contourCol = vec3<f32>(0.05, 0.04, 0.07);
      contourWeight = outerContour * 0.62;
    } else if (vibeId == 2u) {
      contourCol = vec3<f32>(0.008, 0.008, 0.012);
      contourWeight = outerContour * 0.98;
    } else if (vibeId == 3u) {
      // Crisp dark pigment pooling contour edge
      contourCol = mix(baseAlb * 0.28, vec3<f32>(0.06, 0.04, 0.14), 0.55);
      contourWeight = outerContour * 0.72;
    }

    if ((mask & STYLE_NEON_RIMS) != 0u && vibeId != 3u) {
      let neonDiffCyan = dot(lit.neon1Col, vec3<f32>(0.333));
      let neonDiffMag = dot(lit.neon2Col, vec3<f32>(0.333));
      let rimBand = smoothstep(inkThresh * 0.55, inkThresh * 0.95, ndotv) * (1.0 - smoothstep(inkThresh * 0.95, inkThresh * 1.35, ndotv)) * horizSuppress;
      let keyRim = smoothstep(0.18, 0.65, lit.ndotlKey * vis);
      if (vibeId == 1u) {
        let arcaneRim = mix(vec3<f32>(0.15, 0.85, 0.82), vec3<f32>(1.0, 0.72, 0.35), keyRim);
        contourCol = mix(contourCol, arcaneRim * 1.30, rimBand * 0.85);
        contourWeight = max(contourWeight, rimBand * 0.72);
      } else if (vibeId == 2u) {
        if (keyRim > 0.25) {
          contourCol = mix(contourCol, vec3<f32>(0.96, 0.97, 1.0), rimBand * keyRim * 0.85);
          contourWeight = max(contourWeight, rimBand * keyRim * 0.75);
        }
      } else {
        let rN1 = select(vec3<f32>(0.08, 0.95, 1.0) * 1.65, vec3<f32>(1.0, 0.48, 0.18) * 1.45, isMidnight);
        let rN2 = select(vec3<f32>(1.0, 0.20, 0.62) * 1.65, vec3<f32>(0.10, 0.90, 1.0) * 1.45, isMidnight);
        if (neonDiffCyan > neonDiffMag && neonDiffCyan > 0.06) {
          contourCol = mix(contourCol, rN1, rimBand * 0.95);
          contourWeight = max(contourWeight, rimBand * 0.88);
        } else if (neonDiffMag > 0.06) {
          contourCol = mix(contourCol, rN2, rimBand * 0.95);
          contourWeight = max(contourWeight, rimBand * 0.88);
        } else if (giMag > 0.14) {
          contourCol = mix(contourCol, giInkTint * 1.55, rimBand * 0.78);
          contourWeight = max(contourWeight, rimBand * 0.68);
        } else if (keyRim > 0.2) {
          contourCol = mix(contourCol, vec3<f32>(1.0, 0.84, 0.55) * 1.35, rimBand * keyRim);
          contourWeight = max(contourWeight, rimBand * keyRim * 0.78);
        }
      }
    }
    col = mix(col, contourCol, contourWeight);
  }

  // 5. Cross-Portal Selective Style & Light Transport (Dimension B -> Dimension A beam)
  if (isPortalScene && !isPortalWorldB && beam.aperture > 0.002 && portalFilter < 4u) {
    let beamAtten = 1.0 / (1.0 + 0.025 * beam.beamDist * beam.beamDist);
    let beamFace = smoothstep(0.0, 0.22, beam.ndotl);
    let litMask = clamp(beam.aperture * beam.vis * beamFace, 0.0, 1.0);
    let slatMask = clamp(beam.aperture * (1.0 - beam.vis) * beamFace, 0.0, 1.0);

    let hatchP = evalTriplanarHatch(p, triW, u.styleParams.x * 1.15, 0.18, pixelFootprint, false);
    let hatchQ = evalTriplanarHatch(p, triW, u.styleParams.x * 1.15, 0.16, pixelFootprint, true);
    let rawLitB = clamp(0.14 + 0.86 * beam.ndotl * (0.08 + 0.92 * beam.vis) * beamAtten * 1.25, 0.0, 1.0);

    let lumAlb = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let redDom = clamp((albedo.r - max(albedo.g, albedo.b) - 0.18) * 3.2, 0.0, 1.0);

    var colBTarget = col;
    var shadowInkB = vec3<f32>(0.015, 0.015, 0.024);
    var riftEdgeRgb = vec3<f32>(1.0, 0.14, 0.22);

    if (vibeB == 2u) {
      // Noir Ink spill: razor-sharp B&W ink contrast + selective Sin-City crimson accents + silver Ben-Day
      let noirAlb = mix(vec3<f32>(lumAlb * 0.94), albedo * 1.22, redDom);
      let k1 = smoothstep(0.16, 0.22, rawLitB);
      let k2 = smoothstep(0.52, 0.59, rawLitB);
      colBTarget = mix(noirAlb * 0.09, noirAlb * 1.26, 0.05 + 0.36 * k1 + 0.59 * k2);
      let hNoir = max(hatchP * smoothstep(0.74, 0.28, rawLitB), hatchQ * smoothstep(0.32, 0.08, rawLitB));
      colBTarget = mix(colBTarget, vec3<f32>(0.014, 0.014, 0.018), hNoir * 0.72);
      let bdSpecN = clamp(beam.spec * beam.vis * 0.55 + rawLitB * 0.22, 0.0, 1.0);
      if (bdSpecN > 0.14) {
        let bdN = evalTriplanarBenDay(p, triW, u.styleParams.y * 0.95, clamp(0.16 + 0.28 * bdSpecN, 0.15, 0.44), pixelFootprint);
        colBTarget = mix(colBTarget, vec3<f32>(0.98, 0.99, 1.0), bdN * smoothstep(0.14, 0.48, bdSpecN) * 0.75);
      }
      shadowInkB = mix(vec3<f32>(0.012, 0.012, 0.018), vec3<f32>(0.52, 0.04, 0.08), redDom * 0.65);
      riftEdgeRgb = vec3<f32>(1.0, 0.14, 0.22);
    } else if (vibeB == 1u) {
      // Arcane Oil spill: warm painted bronze/amber sunlight & rich saturated oil pigment glaze
      let arcAlb = clamp(albedo * mix(vec3<f32>(0.94, 0.92, 0.86), vec3<f32>(1.16, 1.06, 0.92), strokeSeed), vec3<f32>(0.02), vec3<f32>(1.0));
      let ab1 = smoothstep(0.06, 0.22, rawLitB);
      let ab2 = smoothstep(0.26, 0.46, rawLitB);
      let ab3 = smoothstep(0.52, 0.70, rawLitB);
      let ab4 = smoothstep(0.75, 0.92, rawLitB);
      let aStep = 0.10 + 0.18 * ab1 + 0.24 * ab2 + 0.26 * ab3 + 0.22 * ab4;
      let aSh = mix(arcAlb * 0.26, vec3<f32>(0.032, 0.095, 0.125), 0.58);
      let aWarm = arcAlb * mix(vec3<f32>(1.02, 0.96, 0.88), vec3<f32>(1.30, 1.06, 0.72), ab2);
      colBTarget = mix(aSh, aWarm, aStep) + vec3<f32>(1.0, 0.74, 0.34) * (beam.spec * beam.vis * 0.22);
      shadowInkB = vec3<f32>(0.035, 0.065, 0.085);
      riftEdgeRgb = vec3<f32>(1.0, 0.76, 0.28);
    } else if (vibeB == 0u) {
      // Electric Spider-Verse Comic spill: indigo shadows + cyan/magenta Ben-Day dots
      let sv1 = smoothstep(0.10, 0.17, rawLitB);
      let sv2 = smoothstep(0.38, 0.46, rawLitB);
      let sv3 = smoothstep(0.70, 0.78, rawLitB);
      let svStep = 0.08 + 0.22 * sv1 + 0.36 * sv2 + 0.34 * sv3;
      let svIndigo = mix(albedo * 0.22, u.indigoShadow.rgb, 0.65);
      let svLit = albedo * mix(vec3<f32>(0.92, 0.96, 1.08), vec3<f32>(1.15, 0.86, 1.20), sv2);
      colBTarget = mix(svIndigo, svLit, svStep);
      let bdS = clamp(beam.spec * beam.vis * 0.55 + rawLitB * 0.24, 0.0, 1.0);
      if (bdS > 0.14) {
        let bd = evalTriplanarBenDay(p, triW, u.styleParams.y, clamp(0.16 + 0.28 * bdS, 0.15, 0.44), pixelFootprint);
        let cMag = mix(vec3<f32>(0.08, 0.94, 1.0), vec3<f32>(1.0, 0.22, 0.64), clamp(0.5 + 0.5 * sin(p.x * 2.2), 0.0, 1.0));
        colBTarget = mix(colBTarget, cMag * 1.18, bd * 0.75);
      }
      shadowInkB = u.indigoShadow.rgb * 0.55;
      riftEdgeRgb = mix(vec3<f32>(0.06, 0.94, 1.0), vec3<f32>(1.0, 0.20, 0.62), clamp(0.5 + 0.5 * cos(p.y * 3.0), 0.0, 1.0));
    } else {
      // Watercolor spill
      let wcSh = mix(albedo * 0.25, vec3<f32>(0.055, 0.045, 0.165), 0.52);
      let wcL = albedo * mix(vec3<f32>(0.96, 0.94, 1.04), vec3<f32>(1.16, 1.06, 0.92), rawLitB);
      colBTarget = mix(wcSh, wcL, smoothstep(0.08, 0.88, rawLitB));
      shadowInkB = vec3<f32>(0.05, 0.04, 0.15);
      riftEdgeRgb = vec3<f32>(0.42, 0.74, 1.0);
    }

    // Grazing ink outlines persist strongly across style boundaries
    if ((mask & STYLE_INK_OUTLINE) != 0u && ndotv < inkThresh * 1.15) {
      let bEdge = 1.0 - smoothstep(inkThresh * 0.52, inkThresh * 0.95, ndotv);
      colBTarget = mix(colBTarget, vec3<f32>(0.012, 0.012, 0.020), bEdge * 0.85);
    }

    if (portalFilter == 0u) {
      // Filter 0: Full Style + Shadow Spill (transforms World A into World B's shader inside the hexagonal cone!)
      col = mix(col, colBTarget, litMask * 0.94);
      col = mix(col, shadowInkB, slatMask * clamp(0.56 + 0.38 * max(hatchP, hatchQ), 0.0, 0.94));
      col += riftEdgeRgb * (beam.edgeGlow * beam.vis * 0.92);
    } else if (portalFilter == 1u) {
      // Filter 1: Chroma / Pigment Gate (preserves World A luminance, swaps ONLY World B's color palette!)
      let curLum = max(0.04, dot(col, vec3<f32>(0.299, 0.587, 0.114)));
      let tgtLum = max(0.04, dot(colBTarget, vec3<f32>(0.299, 0.587, 0.114)));
      let chromaTransfer = colBTarget * clamp(curLum / tgtLum, 0.35, 2.25);
      col = mix(col, chromaTransfer, litMask * 0.92);
      col += riftEdgeRgb * (beam.edgeGlow * 0.58);
    } else if (portalFilter == 2u) {
      // Filter 2: Ink & Halftone Only (transmits Ben-Day dots, hatch lines & rift rims without touching base diffuse!)
      let bdSpec = clamp(beam.spec * beam.vis * 0.65 + litMask * 0.28, 0.0, 1.0);
      let bdMask = evalTriplanarBenDay(p, triW, u.styleParams.y * 0.92, clamp(0.16 + 0.28 * bdSpec, 0.14, 0.44), pixelFootprint);
      let bdTint = select(
        select(vec3<f32>(0.12, 0.94, 1.0), vec3<f32>(1.0, 0.80, 0.38), vibeB == 1u),
        vec3<f32>(0.98, 0.99, 1.0),
        vibeB == 2u
      );
      col = mix(col, bdTint * 1.15, bdMask * litMask * 0.82);
      col = mix(col, shadowInkB, slatMask * clamp(0.42 + 0.48 * max(hatchP, hatchQ), 0.0, 0.92));
      let beamRim = beam.aperture * smoothstep(0.15, 0.68, 1.0 - ndotv);
      col = mix(col, riftEdgeRgb * 1.25, beamRim * 0.36 + beam.edgeGlow * 0.65);
    } else if (portalFilter == 3u) {
      // Filter 3: Shadow & God-Ray Valve (blocks direct brightening; lets only Venetian cast shadows & rays pass!)
      col = mix(col, col * 0.18 + shadowInkB * 0.85, slatMask * clamp(0.62 + 0.34 * max(hatchP, hatchQ), 0.0, 0.95));
      col += riftEdgeRgb * (beam.edgeGlow * 0.62);
    }
  }

  return col;
}

fn evalGaussianGIRay(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  tMinRay: f32,
  maxT: f32,
  isPortalScene: bool,
  surfWorld: u32
) -> f32 {
  let g = gaussians[primIdx];
  let flags = (g.packedMat >> 16u) & 0xffu;
  if ((flags & MAT_VOLUMETRIC) != 0u) {
    return -1.0;
  }
  if (isPortalScene && !primVisibleInWorld(g.packedMat, surfWorld)) {
    return -1.0;
  }
  let posOp = g.posOpacity;
  if (posOp.w < 0.20) {
    return -1.0;
  }
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(g.scaleX, g.scaleY, g.scaleZ);
  let maxS = max(scale.x, max(scale.y, scale.z));
  let rBound = 2.65 * maxS;
  if (proj + rBound < tMinRay || proj - rBound > maxT) {
    return -1.0;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return -1.0;
  }

  let invS = 1.0 / scale;
  let R = basisFromQuat(g.quat);
  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;
  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return -1.0;
  }
  let tStar = -dot(oTilde, dTilde) / a;
  if (tStar < tMinRay || tStar > maxT) {
    return -1.0;
  }
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 6.8) {
    return -1.0;
  }
  return tStar;
}

fn traceBounceGI(
  ro: vec3<f32>,
  rd: vec3<f32>,
  nodeCount: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> vec3<f32> {
  let surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE) {
    return vec3<f32>(0.02, 0.03, 0.06);
  }
  let invD = safeInvDir(rd);
  let negRoInvD = -ro * invD;
  let tMinRay = 0.04;
  var bestT = 7.5;
  var bestPrim = 0xffffffffu;
  var bestTChanged = false;

  let rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot].bmin, bvhNodes[surfRoot].bmax, tMinRay, bestT);
  *bvhVisits += 1u;
  if (rootBox.x > rootBox.y) {
    return vec3<f32>(0.02, 0.03, 0.06);
  }

  var sp: u32 = 0u;
  var curNode: u32 = surfRoot;
  var needBoxTest = false;

  loop {
    let node = bvhNodes[curNode];
    var nodeAlive = true;
    if (needBoxTest) {
      let sb = intersectAABBFma(negRoInvD, invD, node.bmin, node.bmax, tMinRay, bestT);
      if (sb.x > sb.y) {
        nodeAlive = false;
      }
    }
    if (nodeAlive) {
      if (node.primCount > 0u) {
        let first = node.leftOrFirst;
        let end = first + node.primCount;
        for (var i = first; i < end; i += 1u) {
          *gTests += 1u;
          let ht = evalGaussianGIRay(ro, rd, i, tMinRay, bestT, isPortalScene, surfWorld);
          if (ht > 0.0 && ht < bestT) {
            bestT = ht;
            bestPrim = i;
            bestTChanged = true;
          }
        }
      } else {
        let leftIdx = node.leftOrFirst;
        let rightIdx = leftIdx + 1u;
        let leftBox = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinRay, bestT);
        let rightBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinRay, bestT);
        *bvhVisits += 2u;
        let hitL = leftBox.x <= leftBox.y;
        let hitR = rightBox.x <= rightBox.y;
        if (hitL && hitR) {
          let leftCloser = leftBox.x < rightBox.x || (leftBox.x == rightBox.x && leftBox.z <= rightBox.z);
          if (sp < STACK_CAP) {
            wgStack[sp * 32u + localIdx] = select(leftIdx, rightIdx, leftCloser);
            sp += 1u;
          }
          curNode = select(rightIdx, leftIdx, leftCloser);
          needBoxTest = false;
          continue;
        } else if (hitL) {
          curNode = leftIdx;
          needBoxTest = false;
          continue;
        } else if (hitR) {
          curNode = rightIdx;
          needBoxTest = false;
          continue;
        }
      }
    }
    if (sp == 0u) {
      break;
    }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
    needBoxTest = bestTChanged;
  }

  if (bestPrim == 0xffffffffu) {
    return vec3<f32>(0.025, 0.035, 0.075);
  }
  let g = gaussians[bestPrim];
  let gFlags = (g.packedMat >> 16u) & 0xffu;
  let gAlb = g.albedoEmissive.rgb;
  if ((gFlags & MAT_EMISSIVE) != 0u) {
    return gAlb * g.albedoEmissive.w * (1.25 / (1.0 + 0.14 * bestT * bestT));
  }
  let bp = ro + rd * bestT;
  let lDir = select(normalize(u.lightPos.xyz - bp), normalize(vec3<f32>(0.32, 0.84, -0.44)), u.styleFlags.z == 5u);
  let R = basisFromQuat(g.quat);
  var gN = R[2];
  if (dot(gN, rd) > 0.0) {
    gN = -gN;
  }
  let ndl = max(dot(gN, lDir), 0.0);
  return gAlb * (0.20 + 0.65 * ndl) * u.lightColor.rgb * (0.85 / (1.0 + 0.22 * bestT * bestT));
}

fn evalReflectionSky(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
  let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
  if (isPortal) {
    let vibeA = (u.styleFlags.y >> 16u) & 7u;
    let vibeB = (u.styleFlags.y >> 19u) & 7u;
    let rStartW = portalStartWorld(ro);
    let pCross = evalPortalCrossing(ro, rd);
    let hasCross = pCross.x > 0.0 && pCross.y < PORTAL_RADIUS;
    let skyW = select(rStartW, 1u - rStartW, hasCross);
    if (skyW == 1u) {
      if (vibeB == 2u) {
        let noirH = vec3<f32>(0.15, 0.16, 0.20);
        let noirZ = vec3<f32>(0.014, 0.016, 0.024);
        var col = mix(noirH, noirZ, pow(clamp(rd.y, 0.0, 1.0), 0.68));
        let moonDir = normalize(vec3<f32>(-0.24, 0.38, -0.89));
        col += vec3<f32>(0.65, 0.68, 0.76) * (0.18 * pow(max(dot(rd, moonDir), 0.0), 14.0));
        return col;
      }
      if (vibeB == 1u) {
        let aBH = vec3<f32>(0.065, 0.165, 0.185);
        let aBZ = vec3<f32>(0.012, 0.032, 0.045);
        return mix(aBH, aBZ, pow(clamp(rd.y, 0.0, 1.0), 0.68));
      }
      let svH = vec3<f32>(0.55, 0.10, 0.42);
      let svZ = vec3<f32>(0.04, 0.06, 0.22);
      var col = mix(svH, svZ, pow(clamp(rd.y, 0.0, 1.0), 0.65));
      col += vec3<f32>(0.08, 0.92, 1.0) * (0.28 * pow(max(dot(rd, normalize(vec3<f32>(-0.3, 0.18, -0.92))), 0.0), 6.0));
      return col;
    }
    if (vibeA == 2u) {
      let nH0 = vec3<f32>(0.08, 0.085, 0.095);
      let nZ0 = vec3<f32>(0.014, 0.015, 0.022);
      return mix(nH0, nZ0, pow(clamp(rd.y, 0.0, 1.0), 0.72));
    }
    let aH = vec3<f32>(0.024, 0.065, 0.085);
    let aZ = vec3<f32>(0.006, 0.016, 0.028);
    return mix(aH, aZ, pow(clamp(rd.y, 0.0, 1.0), 0.75));
  }
  if (u.styleFlags.z == 3u) {
    let mH = vec3<f32>(0.015, 0.018, 0.042);
    let mZ = vec3<f32>(0.004, 0.006, 0.015);
    return mix(mH, mZ, pow(clamp(rd.y, 0.0, 1.0), 0.75));
  }
  if (u.styleFlags.z == 5u) {
    let nH = vec3<f32>(0.34, 0.22, 0.20);
    let nZ = vec3<f32>(0.055, 0.095, 0.22);
    var col = mix(nH, nZ, pow(clamp(rd.y, 0.0, 1.0), 0.70));
    let sunD = normalize(vec3<f32>(0.32, 0.84, -0.44));
    col += u.lightColor.rgb * (0.28 * pow(max(dot(rd, sunD), 0.0), 14.0));
    return col;
  }
  let isAlley = u.styleFlags.z == 0u;
  let horizon = select(vec3<f32>(0.075, 0.105, 0.185), vec3<f32>(0.055, 0.052, 0.145), isAlley);
  let zenith = select(vec3<f32>(0.018, 0.028, 0.068), vec3<f32>(0.012, 0.014, 0.052), isAlley);
  var col = mix(horizon, zenith, pow(clamp(rd.y, 0.0, 1.0), 0.72));
  if (rd.y < 0.0) {
    let gnd = select(vec3<f32>(0.025, 0.028, 0.042), vec3<f32>(0.020, 0.018, 0.045), isAlley);
    col = mix(horizon, gnd, clamp(-rd.y * 2.5, 0.0, 1.0));
  }
  let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
  col += u.lightColor.rgb * (0.16 * pow(max(dot(rd, toLight), 0.0), 16.0));
  return col;
}

struct ReflHit {
  didHit: bool,
  hitT: f32,
  surfT: f32,
  albedo: vec3<f32>,
  normal: vec3<f32>,
  domPrim: u32,
  packedMat: u32,
};

fn evalGaussianReflHit(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  tMinRay: f32,
  maxT: f32,
  isPortalScene: bool,
  startW: u32,
  portalT: f32
) -> vec2<f32> {
  let packedMat = gaussians[primIdx].packedMat;
  let flags = (packedMat >> 16u) & 0xffu;
  if ((flags & MAT_VOLUMETRIC) != 0u) {
    return vec2<f32>(-1.0, 0.0);
  }
  if ((flags & MAT_REFLECTIVE) != 0u && ro.y < 0.12) {
    return vec2<f32>(-1.0, 0.0);
  }
  if (isPortalScene && portalT < 0.0 && !primVisibleInWorld(packedMat, startW)) {
    return vec2<f32>(-1.0, 0.0);
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let maxS = max(scale.x, max(scale.y, scale.z));
  let rBound = 2.85 * maxS;
  if (proj + 3.01 * maxS < tMinRay || proj - 3.01 * maxS > maxT) {
    return vec2<f32>(-1.0, 0.0);
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return vec2<f32>(-1.0, 0.0);
  }

  let invS = 1.0 / scale;
  let R = basisFromQuat(gaussians[primIdx].quat);
  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;
  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return vec2<f32>(-1.0, 0.0);
  }
  let b = dot(oTilde, dTilde);
  let tStar = -b / a;
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 8.0) {
    return vec2<f32>(-1.0, 0.0);
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, tMinRay);
  let t1 = min(tExit, maxT);
  if (t1 <= t0) {
    return vec2<f32>(-1.0, 0.0);
  }

  let tRep = clamp(tStar, t0, t1);
  if (isPortalScene && portalT > 0.0) {
    let rayW = select(startW, 1u - startW, tRep >= portalT);
    if (!primVisibleInWorld(packedMat, rayW)) {
      return vec2<f32>(-1.0, 0.0);
    }
  }

  var F = 1.0;
  if (tEnter < tMinRay || tExit > maxT) {
    let k = sqrt(0.5 * a);
    F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  }
  let baseGauss = exp(-0.5 * dPerp2);
  let sharpP = max(0.75, u.indigoShadow.w);
  let superGauss = select(baseGauss, exp(-pow(max(1e-7, 0.5 * dPerp2), sharpP)), abs(sharpP - 1.0) > 0.01);
  let alpha = min(0.99, posOp.w * superGauss * F);
  if (alpha < 0.015) {
    return vec2<f32>(-1.0, 0.0);
  }
  return vec2<f32>(tRep, alpha);
}

fn traceReflectionRay(
  ro: vec3<f32>,
  rd: vec3<f32>,
  nodeCount: u32,
  localIdx: u32,
  isPortalScene: bool,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> ReflHit {
  var res: ReflHit;
  res.didHit = false;
  res.hitT = 1e20;
  res.surfT = 1.0;
  res.albedo = vec3<f32>(0.0);
  res.normal = vec3<f32>(0.0, 1.0, 0.0);
  res.domPrim = 0u;
  res.packedMat = 0u;

  let surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE) {
    return res;
  }

  let rStartW = select(0u, portalStartWorld(ro), isPortalScene);
  let pCross = evalPortalCrossing(ro, rd);
  let rPortalT = select(-1.0, pCross.x, isPortalScene && pCross.x > 0.0 && pCross.y < PORTAL_RADIUS);

  let invD = safeInvDir(rd);
  let negRoInvD = -ro * invD;
  let tMinRay = 0.035;
  var tMaxRay = 40.0;
  var tMaxChanged = false;

  let rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot].bmin, bvhNodes[surfRoot].bmax, tMinRay, tMaxRay);
  *bvhVisits += 1u;
  if (rootBox.x > rootBox.y) {
    return res;
  }

  var kT = array<f32, 6>(1e20, 1e20, 1e20, 1e20, 1e20, 1e20);
  var kPrim = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
  var kAlpha = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var kCount: u32 = 0u;

  var sp: u32 = 0u;
  var curNode: u32 = surfRoot;
  var needBoxTest = false;

  loop {
    let node = bvhNodes[curNode];
    var nodeAlive = true;
    if (needBoxTest) {
      let sb = intersectAABBFma(negRoInvD, invD, node.bmin, node.bmax, tMinRay, tMaxRay);
      if (sb.x > sb.y) {
        nodeAlive = false;
      }
    }

    if (nodeAlive) {
      if (node.primCount > 0u) {
        let first = node.leftOrFirst;
        let end = first + node.primCount;
        for (var i = first; i < end; i += 1u) {
          *gTests += 1u;
          let hit = evalGaussianReflHit(ro, rd, i, tMinRay, tMaxRay, isPortalScene, rStartW, rPortalT);
          if (hit.x < 0.0) {
            continue;
          }
          let newT = hit.x;
          let newA = hit.y;
          if (kCount < K_REFL) {
            var ins = kCount;
            while (ins > 0u && newT < kT[ins - 1u]) {
              kT[ins] = kT[ins - 1u];
              kPrim[ins] = kPrim[ins - 1u];
              kAlpha[ins] = kAlpha[ins - 1u];
              ins -= 1u;
            }
            kT[ins] = newT;
            kPrim[ins] = i;
            kAlpha[ins] = newA;
            kCount += 1u;
            if (kCount == K_REFL) {
              tMaxRay = kT[K_REFL - 1u];
              tMaxChanged = true;
            }
          } else if (newT < kT[K_REFL - 1u]) {
            var ins = K_REFL - 1u;
            while (ins > 0u && newT < kT[ins - 1u]) {
              kT[ins] = kT[ins - 1u];
              kPrim[ins] = kPrim[ins - 1u];
              kAlpha[ins] = kAlpha[ins - 1u];
              ins -= 1u;
            }
            kT[ins] = newT;
            kPrim[ins] = i;
            kAlpha[ins] = newA;
            tMaxRay = kT[K_REFL - 1u];
            tMaxChanged = true;
          }
        }
      } else {
        let leftIdx = node.leftOrFirst;
        let rightIdx = leftIdx + 1u;
        let leftBox = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinRay, tMaxRay);
        let rightBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinRay, tMaxRay);
        *bvhVisits += 2u;
        let hitL = leftBox.x <= leftBox.y;
        let hitR = rightBox.x <= rightBox.y;
        if (hitL && hitR) {
          let leftCloser = leftBox.x < rightBox.x || (leftBox.x == rightBox.x && leftBox.z <= rightBox.z);
          if (sp < STACK_CAP) {
            wgStack[sp * 32u + localIdx] = select(leftIdx, rightIdx, leftCloser);
            sp += 1u;
          }
          curNode = select(rightIdx, leftIdx, leftCloser);
          needBoxTest = false;
          continue;
        } else if (hitL) {
          curNode = leftIdx;
          needBoxTest = false;
          continue;
        } else if (hitR) {
          curNode = rightIdx;
          needBoxTest = false;
          continue;
        }
      }
    }

    if (sp == 0u) {
      break;
    }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
    needBoxTest = tMaxChanged;
  }

  if (kCount == 0u) {
    return res;
  }

  var T = 1.0;
  var blendT = 0.0;
  var blendAlb = vec3<f32>(0.0);
  var blendN = vec3<f32>(0.0);
  var maxW = -1.0;
  var domP = kPrim[0];

  for (var k = 0u; k < kCount; k += 1u) {
    let pIdx = kPrim[k];
    let alpha = kAlpha[k];
    let w = T * alpha;
    let g = gaussians[pIdx];
    let R = basisFromQuat(g.quat);
    var gN = R[2];
    if (dot(gN, rd) > 0.0) {
      gN = -gN;
    }
    blendAlb += w * g.albedoEmissive.rgb;
    blendN += w * gN;
    blendT += w * kT[k];
    if (w > maxW) {
      maxW = w;
      domP = pIdx;
    }
    T *= (1.0 - alpha);
    if (T < 0.025) {
      break;
    }
  }

  let cov = max(1e-4, 1.0 - T);
  res.didHit = true;
  res.hitT = blendT / cov;
  res.surfT = T;
  res.albedo = blendAlb / cov;
  res.normal = normalize(blendN);
  res.domPrim = domP;
  res.packedMat = gaussians[domP].packedMat;
  return res;
}

fn evalReflectionSkyAndOrb(ro: vec3<f32>, rd: vec3<f32>, rHitT: f32) -> vec3<f32> {
  if (u.styleFlags.z != 4u && u.styleFlags.z != 6u && (u.renderParams.w & OPT_SHOW_LIGHT_ORB) != 0u) {
    let lRad = max(0.03, u.lightPos.w);
    let oc = ro - u.lightPos.xyz;
    let lb = dot(oc, rd);
    let lc = dot(oc, oc) - lRad * lRad;
    let lDisc = lb * lb - lc;
    if (lDisc > 0.0) {
      let tOrb = -lb - sqrt(lDisc);
      if (tOrb > 0.01 && tOrb < rHitT) {
        return u.lightColor.rgb * max(1.8, u.lightColor.w * 0.9);
      }
    }
  }
  return evalReflectionSky(ro, rd);
}

fn shadeSurfaceResolved(
  hitPos: vec3<f32>,
  rd: vec3<f32>,
  n: vec3<f32>,
  albedo: vec3<f32>,
  packedMat: u32,
  domPrim: u32,
  vis: f32,
  footprintDist: f32,
  pixelCoord: vec2<f32>,
  heightPx: u32,
  effMode: u32,
  giBounce: vec3<f32>,
  beam: PortalBeam
) -> vec3<f32> {
  let lit = computeSurfaceLighting(hitPos, rd, n, albedo, packedMat, domPrim, vis);
  if (effMode == 2u) {
    let portalFilter = (u.styleFlags.y >> 22u) & 7u;
    let vibeB = (u.styleFlags.y >> 19u) & 7u;
    var pPhoto = vec3<f32>(0.0);
    if ((u.styleFlags.z == 4u || u.styleFlags.z == 6u) && (packedMat & (MAT_WORLD_B << 16u)) == 0u && portalFilter < 3u && beam.aperture > 0.002) {
      let bRgb = select(
        select(vec3<f32>(0.24, 0.86, 1.0), vec3<f32>(1.0, 0.76, 0.38), vibeB == 1u),
        vec3<f32>(0.96, 0.98, 1.04),
        vibeB == 2u
      );
      pPhoto = bRgb * (1.85 * beam.vis * beam.aperture * beam.ndotl);
    }
    return lit.photoCol + albedo * (giBounce * 0.45 + pPhoto);
  } else if (effMode == 3u) {
    return shadeNaive2DFilter(lit, n, rd, pixelCoord);
  }
  return shadeSpiderVerse(hitPos, rd, n, albedo, packedMat, vis, footprintDist, heightPx, lit, giBounce, beam);
}

@compute @workgroup_size(8, 4, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) localIdx: u32
) {
  if (localIdx < 4u) {
    atomicStore(&wgStats[localIdx], 0u);
  }
  workgroupBarrier();

  let width = u.renderParams.x;
  let height = u.renderParams.y;
  let inBounds = gid.x < width && gid.y < height;

  var sRays: u32 = 0u;
  var bvhVisits: u32 = 0u;
  var gTests: u32 = 0u;

  if (inBounds) {
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    let pixelCoord = vec2<f32>(f32(gid.x), f32(gid.y));

    var subJitter = vec2<f32>(0.0);
    let accumEnabled = (u.renderParams.w & OPT_ACCUMULATE) != 0u;
    let frameIdx = u.renderParams.z;
    if (accumEnabled && frameIdx > 0u) {
      let j1 = ign(pixelCoord, frameIdx);
      let j2 = ign(pixelCoord + vec2<f32>(17.0, 31.0), frameIdx);
      subJitter = vec2<f32>(j1 - 0.5, j2 - 0.5);
    }

    let ndcX = ((px + subJitter.x) / f32(width)) * 2.0 - 1.0;
    let ndcY = 1.0 - ((py + subJitter.y) / f32(height)) * 2.0;

    let ro = u.camPos.xyz;
    let rd = normalize(
      u.camForward.xyz +
      u.camRight.xyz * (ndcX * u.camForward.w * u.camRight.w) +
      u.camUp.xyz * (ndcY * u.camRight.w)
    );

    let pixelIdx = gid.y * width + gid.x;
    let gb = gbuf[pixelIdx];
    let nodeCount = u.renderParams2.w;
    let debugMode = u.renderParams2.y;
    let shadowSamples = u.renderParams2.x;

    let hitDist = gb.hitT;
    let rg = unpack2x16float(gb.albedoRG);
    let bs = unpack2x16float(gb.albedoBSurfT);
    let albedo = vec3<f32>(rg.x, rg.y, bs.x);
    var surfT = bs.y;
    let biasU8 = gb.biasAndCost & 0xffu;
    let shadowBias = f32(biasU8) * 0.001;
    let prevBvh = (gb.biasAndCost >> 8u) & 0xfffu;
    let prevG = (gb.biasAndCost >> 20u) & 0xfffu;

    // Analytical Area Light Orb intersection (Lit mode)
    var tLight = 1e20;
    var hitLightOrb = false;
    if (debugMode == 0u && u.styleFlags.z != 3u && u.styleFlags.z != 4u && u.styleFlags.z != 5u && u.styleFlags.z != 6u && (u.renderParams.w & OPT_SHOW_LIGHT_ORB) != 0u) {
      let lRad = max(0.03, u.lightPos.w);
      let oc = ro - u.lightPos.xyz;
      let lb = dot(oc, rd);
      let lc = dot(oc, oc) - lRad * lRad;
      let lDisc = lb * lb - lc;
      if (lDisc > 0.0) {
        let tHit = -lb - sqrt(lDisc);
        if (tHit > 0.01) {
          tLight = tHit;
          hitLightOrb = true;
        }
      }
    }

    var surfColor = vec3<f32>(0.0);
    var tSurface = hitDist;

    if (hitLightOrb && tLight < hitDist) {
      surfColor = u.lightColor.rgb * max(1.8, u.lightColor.w * 0.9);
      surfT = 0.0;
      tSurface = tLight;
    } else if (hitDist < 1e19) {
      let n = octDecode(unpack2x16snorm(gb.normalOct));
      let t1 = octDecode(unpack2x16snorm(gb.tangentOct));

      if (debugMode == 1u) {
        let shaded = n * 0.5 + vec3<f32>(0.5);
        surfColor = (1.0 - surfT) * shaded;
      } else if (debugMode == 2u) {
        let t2 = normalize(cross(n, t1));
        let shaded = vec3<f32>(
          abs(dot(t1, vec3<f32>(1.0, 0.3, 0.2))),
          abs(dot(t2, vec3<f32>(0.2, 1.0, 0.4))),
          abs(dot(n, vec3<f32>(0.2, 0.3, 1.0)))
        );
        surfColor = (1.0 - surfT) * shaded;
      } else if (debugMode == 4u || debugMode == 5u) {
        surfColor = vec3<f32>(0.0);
      } else {
        let hitPos = ro + rd * hitDist;
        let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
        let hitWorld = select(0u, 1u, isPortal && (gb.packedMat & (MAT_WORLD_B << 16u)) != 0u);
        let vis = evalSurfaceAreaShadow(
          hitPos, n, shadowBias, gb.domPrim, pixelCoord,
          shadowSamples, nodeCount, localIdx, isPortal, hitWorld, &sRays, &bvhVisits, &gTests
        );
        let beam = evalCrossPortalBeam(
          hitPos, n, rd, shadowBias, gb.domPrim, gb.packedMat, pixelCoord,
          nodeCount, localIdx, hitWorld, &sRays, &bvhVisits, &gTests
        );
        if (debugMode == 3u) {
          surfColor = vec3<f32>(mix(vis, beam.vis, beam.aperture * 0.65));
          surfT = 0.0;
        } else {
          let lit = computeSurfaceLighting(hitPos, rd, n, albedo, gb.packedMat, gb.domPrim, vis);
          let uNorm = px / f32(max(1u, width));
          var effMode = u.styleFlags.x;
          if (effMode == 1u) {
            if (uNorm < u.styleParams2.y) {
              effMode = 2u; // Left pane: Photorealistic
            } else if (uNorm < u.styleParams2.z) {
              effMode = 3u; // Middle pane: Naive 2D Screen-Space Filter
            } else {
              effMode = 0u; // Right pane: 3D Ray-Traced Spider-Verse
            }
          }

          let surfFlags = (gb.packedMat >> 16u) & 0xffu;
          var giBounce = vec3<f32>(0.0);
          if (
            effMode != 3u &&
            (surfFlags & MAT_EMISSIVE) == 0u &&
            (u.styleFlags.y & STYLE_NEON_GI) != 0u &&
            (u.styleFlags.w & 1u) == 0u &&
            surfT < 0.85
          ) {
            let giBasis = makeUpperHemisphereONB(n);
            let uA = ign(pixelCoord + vec2<f32>(41.0, 73.0), frameIdx);
            let uB = ign(pixelCoord + vec2<f32>(97.0, 29.0), frameIdx);
            let phi = uA * 6.2831853;
            let rC = sqrt(clamp(uB, 0.0, 0.999));
            let giDir = normalize(
              giBasis[0] * (cos(phi) * rC) +
              giBasis[1] * (sin(phi) * rC) +
              n * sqrt(max(0.01, 1.0 - uB))
            );
            let giOrig = hitPos + n * max(shadowBias * 1.6, 0.028);
            sRays += 1u;
            giBounce = traceBounceGI(giOrig, giDir, nodeCount, localIdx, isPortal, hitWorld, &bvhVisits, &gTests);
          }

          var shaded = shadeSurfaceResolved(
            hitPos, rd, n, albedo, gb.packedMat, gb.domPrim, vis, hitDist, pixelCoord, height, effMode, giBounce, beam
          );

          // Secondary Mirror / Rippled Reflection Rays (Wet Asphalt Puddles & Reflective Trims)
          if (
            effMode != 3u &&
            (surfFlags & MAT_REFLECTIVE) != 0u &&
            (u.styleFlags.y & STYLE_REFLECTIONS) != 0u &&
            u.camUp.w > 0.01 &&
            surfT < 0.85
          ) {
            let rippleAmp = bitcast<f32>(u.bvhRoots.z) * 0.036;
            let tAnim = u.tuning.w;
            let dR1 = length(hitPos.xz - vec2<f32>(-0.32, 0.25));
            let dR2 = length(hitPos.xz - vec2<f32>(0.24, -0.55));
            let wGrad = vec2<f32>(
              cos(dR1 * 18.0 - tAnim * 0.45) * 0.55 + sin(hitPos.z * 9.5 + hitPos.x * 4.2 + tAnim * 0.30) * 0.45,
              sin(dR2 * 20.0 - tAnim * 0.50) * 0.55 + cos(hitPos.x * 11.0 - hitPos.z * 3.8 - tAnim * 0.25) * 0.45
            );
            let nr = normalize(n + vec3<f32>(wGrad.x, 0.0, wGrad.y) * rippleAmp);
            var rDir = normalize(reflect(rd, nr));
            if (n.y > 0.65 && rDir.y < 0.022) {
              rDir = normalize(vec3<f32>(rDir.x, 0.022, rDir.z));
            }
            let rOrig = hitPos + n * max(shadowBias * 1.5, 0.024);
            sRays += 1u;

            let rHit = traceReflectionRay(rOrig, rDir, nodeCount, localIdx, isPortal, &bvhVisits, &gTests);
            var reflCol = evalReflectionSkyAndOrb(rOrig, rDir, rHit.hitT);
            if (rHit.didHit && rHit.hitT < 1e19) {
              let rFlags = (rHit.packedMat >> 16u) & 0xffu;
              let rIsEmissive = (rFlags & MAT_EMISSIVE) != 0u;
              let rPos = rOrig + rDir * rHit.hitT;
              let rWorld = select(0u, 1u, isPortal && (rFlags & MAT_WORLD_B) != 0u);
              var rVis = 1.0;
              if (!rIsEmissive && (u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
                rVis = evalSurfaceAreaShadow(
                  rPos, rHit.normal, 0.022, rHit.domPrim, pixelCoord + vec2<f32>(5.0, 9.0),
                  1u, nodeCount, localIdx, isPortal, rWorld, &sRays, &bvhVisits, &gTests
                );
              }
              let rBeam = evalCrossPortalBeam(
                rPos, rHit.normal, rDir, 0.022, rHit.domPrim, rHit.packedMat, pixelCoord + vec2<f32>(5.0, 9.0),
                nodeCount, localIdx, rWorld, &sRays, &bvhVisits, &gTests
              );
              let rShaded = shadeSurfaceResolved(
                rPos, rDir, rHit.normal, rHit.albedo, rHit.packedMat, rHit.domPrim, rVis,
                hitDist + rHit.hitT, pixelCoord, height, effMode, giBounce * 0.5, rBeam
              );
              reflCol = mix(rShaded, reflCol, rHit.surfT);
            }
            if (isPortal) {
              let rGlow = evalPortalRimGlow(rOrig, rDir, select(1e20, rHit.hitT + 0.08, rHit.didHit), u.tuning.w);
              reflCol += rGlow.rgb * rGlow.a;
            }

            let surfMetal = f32((gb.packedMat >> 8u) & 0xffu) / 255.0;
            let f0 = mix(0.16, 0.86, surfMetal);
            let ndotvRefl = max(dot(nr, -rd), 0.0);
            let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotvRefl, 3.2);
            let reflWeight = clamp(fresnel * u.camUp.w * 1.25, 0.0, 0.92);
            shaded = mix(shaded, reflCol * vec3<f32>(0.90, 0.96, 1.06), reflWeight);
          }

          surfColor = (1.0 - surfT) * shaded;
        }
      }
    }

    let totalBvh = min(prevBvh + bvhVisits, 4095u);
    let totalG = min(prevG + gTests, 4095u);
    let nextBiasAndCost = biasU8 | (totalBvh << 8u) | (totalG << 20u);

    gbuf[pixelIdx] = GBufferPixel(
      tSurface,
      bitcast<u32>(surfColor.r),
      bitcast<u32>(surfColor.g),
      bitcast<u32>(surfColor.b),
      bitcast<u32>(surfT),
      gb.domPrim,
      gb.packedMat,
      nextBiasAndCost
    );
  }

  atomicAdd(&wgStats[1], sRays);
  atomicAdd(&wgStats[2], bvhVisits);
  atomicAdd(&wgStats[3], gTests);
  workgroupBarrier();

  if (localIdx == 0u) {
    atomicAdd(&stats[1], atomicLoad(&wgStats[1]));
    atomicAdd(&stats[2], atomicLoad(&wgStats[2]));
    atomicAdd(&stats[3], atomicLoad(&wgStats[3]));
  }
}
