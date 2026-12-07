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
  hitT: f32,           // Pass 2: min(hitT, tLight)
  albedoRG: u32,       // Pass 2: bitcast<u32>(surfColor.r)
  albedoBSurfT: u32,   // Pass 2: bitcast<u32>(surfColor.g)
  normalOct: u32,      // Pass 2: bitcast<u32>(surfColor.b)
  tangentOct: u32,     // Pass 2: bitcast<u32>(surfT)
  domPrim: u32,
  packedMat: u32,
  biasAndCost: u32,    // bits 0..7 = biasU8, bits 8..19 = bvhVisits, bits 20..31 = gTests
};

struct VolEval {
  hit: bool,
  tRep: f32,
  alpha: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BVHNode>;
@group(0) @binding(3) var<storage, read> gbuf: array<GBufferPixel>;
@group(0) @binding(4) var<storage, read_write> accumBuf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> stats: array<atomic<u32>, 4>;

// 6.4 KB workgroup SRAM -> 5+ workgroups active per Apple M2 core
var<workgroup> wgStack: array<u32, 608>;
var<workgroup> wgVolT: array<f32, 512>;
var<workgroup> wgVolP: array<u32, 512>;
var<workgroup> wgStats: array<atomic<u32>, 4>;

const K_BUFFER: u32 = 16u;
const STACK_CAP: u32 = 19u;
const PI: f32 = 3.14159265;
const INVALID_NODE: u32 = 0xffffffffu;

const OPT_AREA_SHADOWS: u32 = 1u << 0u;
const OPT_VOLUMETRIC: u32 = 1u << 1u;
const OPT_ACCUMULATE: u32 = 1u << 2u;
const MAT_NO_SHADOW_CAST: u32 = 1u << 3u;
const MAT_WORLD_B: u32 = 1u << 4u;
const MAT_PORTAL_RIM: u32 = 1u << 5u;
const STYLE_GOD_RAYS: u32 = 1u << 7u;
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

  let gaussPerp = exp(-0.5 * dPerp2);
  let maxHalfSpan = 3.01 * maxS;
  if (tStar - maxHalfSpan >= tMinShadow && tStar + maxHalfSpan <= maxT) {
    return min(0.99, posOp.w * gaussPerp);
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
    return min(0.99, posOp.w * gaussPerp);
  }

  let k = sqrt(0.5 * a);
  let F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  return min(0.99, posOp.w * gaussPerp * F);
}

fn evalVolSurfaceShadow(
  p: vec3<f32>,
  rdCam: vec3<f32>,
  pixelCoord: vec2<f32>,
  nodeCount: u32,
  localIdx: u32,
  isPortalScene: bool,
  surfWorld: u32,
  sRays: ptr<function, u32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> f32 {
  if ((u.renderParams.w & OPT_AREA_SHADOWS) == 0u || nodeCount == 0u || u.bvhRoots.x == INVALID_NODE) {
    return 1.0;
  }

  var lightCenter = u.lightPos.xyz;
  var lightRadius = max(0.005, u.lightPos.w);
  let vibeBVol = (u.styleFlags.y >> 19u) & 7u;
  if (isPortalScene && surfWorld == 1u) {
    let dirB = select(normalize(vec3<f32>(0.45, 0.78, 0.42)), normalize(vec3<f32>(-0.32, 0.80, 0.50)), u.styleFlags.z == 6u || vibeBVol == 2u);
    lightCenter = p + dirB * 12.0;
    lightRadius = 0.55;
  } else if (u.styleFlags.z == 5u) {
    lightCenter = p + normalize(vec3<f32>(0.32, 0.84, -0.44)) * 16.0;
    lightRadius = 0.75;
  }
  let toLightCenter = lightCenter - p;
  let centerDist = length(toLightCenter);
  let centerDir = toLightCenter / max(centerDist, 1e-6);

  var targetPos = lightCenter;
  if (lightRadius > 0.01) {
    let diskBasis = makeUpperHemisphereONB(centerDir);
    let angle = ign(pixelCoord, u.renderParams.z) * 6.2831853;
    let rFrac = sqrt(0.5);
    let offset = vec2<f32>(cos(angle), sin(angle)) * (rFrac * lightRadius);
    targetPos = lightCenter + diskBasis[0] * offset.x + diskBasis[1] * offset.y;
  }

  let shadowOrigin = p - rdCam * 0.02;
  let delta = targetPos - shadowOrigin;
  let dist = length(delta);
  let maxT = max(0.03, dist - lightRadius * 0.25);
  if (maxT <= 0.025) {
    return 1.0;
  }

  *sRays += 1u;
  let rd = delta / max(dist, 1e-6);
  let invD = safeInvDir(rd);
  let negOriginInvD = -shadowOrigin * invD;
  let tMinShadow = 0.02;
  let surfRoot = u.bvhRoots.x;

  let rootBox = intersectAABBFma(
    negOriginInvD, invD, bvhNodes[surfRoot].bmin, bvhNodes[surfRoot].bmax, tMinShadow, maxT
  );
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
        *gTests += 1u;
        let a = evalSurfaceShadowAlpha(shadowOrigin, rd, i, tMinShadow, maxT, isPortalScene, surfWorld);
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
      let leftBox = intersectAABBFma(
        negOriginInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinShadow, maxT
      );
      let rightBox = intersectAABBFma(
        negOriginInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinShadow, maxT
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

  return T;
}

fn evalVolumetricGaussian(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  maxT: f32,
  isPortalScene: bool,
  startW: u32,
  portalT: f32
) -> VolEval {
  var res: VolEval;
  res.hit = false;

  let pMat = gaussians[primIdx].packedMat;
  if (isPortalScene && portalT < 0.0 && !primVisibleInWorld(pMat, startW)) {
    return res;
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let rBound = 3.0 * max(scale.x, max(scale.y, scale.z));
  if (proj + rBound < 0.001 || proj - rBound > maxT) {
    return res;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return res;
  }

  let invS = 1.0 / max(scale, vec3<f32>(1e-4));
  let R = basisFromQuat(gaussians[primIdx].quat);

  let rel = -toCenter;
  let oTilde = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
  let dTilde = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;

  let a = dot(dTilde, dTilde);
  if (a <= 1e-12) {
    return res;
  }
  let b = dot(oTilde, dTilde);
  let tStar = -b / a;
  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 9.0) {
    return res;
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, 0.001);
  let t1 = min(tExit, maxT);
  if (t1 <= t0) {
    return res;
  }

  let tRep = clamp(tStar, t0, t1);
  if (isPortalScene && portalT > 0.0) {
    let rayW = select(startW, 1u - startW, tRep >= portalT);
    if (!primVisibleInWorld(pMat, rayW)) {
      return res;
    }
  }
  var F: f32;
  if (tEnter >= 0.001 && tExit <= maxT) {
    F = erfApprox(sqrt(0.5 * (9.0 - dPerp2)));
  } else {
    let k = sqrt(0.5 * a);
    F = clamp(0.5 * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  }

  let tau = posOp.w * u.tuning.z * exp(-0.5 * dPerp2) * sqrt(6.283185307 / a) * F;
  let alpha = 1.0 - exp(-tau);
  if (alpha < 0.005) {
    return res;
  }

  res.hit = true;
  res.tRep = tRep;
  res.alpha = alpha;
  return res;
}

fn skyColor(rd: vec3<f32>) -> vec3<f32> {
  let vibeId = (u.styleFlags.y >> 16u) & 7u;
  if (vibeId == 3u) {
    // Rich deep twilight indigo watercolor wash
    let wH = vec3<f32>(0.11, 0.13, 0.24);
    let wZ = vec3<f32>(0.035, 0.045, 0.115);
    var col = mix(wH, wZ, pow(clamp(rd.y, 0.0, 1.0), 0.72));
    let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
    col += u.lightColor.rgb * (0.08 * pow(max(dot(rd, toLight), 0.0), 12.0));
    return col;
  }
  if (vibeId == 2u) {
    // Noir Ink deep charcoal night sky
    let nH = vec3<f32>(0.09, 0.095, 0.11);
    let nZ = vec3<f32>(0.015, 0.016, 0.022);
    return mix(nH, nZ, pow(clamp(rd.y, 0.0, 1.0), 0.72));
  }
  if (u.styleFlags.z == 3u) {
    // Scene 4: 2 AM Midnight Backstreet — deep obsidian/indigo night sky
    let mH = vec3<f32>(0.015, 0.018, 0.042);
    let mZ = vec3<f32>(0.004, 0.006, 0.015);
    var col = mix(mH, mZ, pow(clamp(rd.y, 0.0, 1.0), 0.75));
    let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
    col += u.lightColor.rgb * (0.07 * pow(max(dot(rd, toLight), 0.0), 18.0));
    return col;
  }
  if (u.styleFlags.z == 5u) {
    // Scene 6: Crytek Sponza Atrium — warm golden-amber Renaissance twilight skylight
    let nH = vec3<f32>(0.34, 0.22, 0.20);
    let nZ = vec3<f32>(0.055, 0.095, 0.22);
    var col = mix(nH, nZ, pow(clamp(rd.y, 0.0, 1.0), 0.70));
    if (rd.y < 0.0) {
      col = mix(nH, vec3<f32>(0.035, 0.032, 0.055), clamp(-rd.y * 2.5, 0.0, 1.0));
    }
    let sunD = normalize(vec3<f32>(0.32, 0.84, -0.44));
    col += u.lightColor.rgb * (0.28 * pow(max(dot(rd, sunD), 0.0), 14.0));
    return col;
  }
  if (u.styleFlags.z == 0u || u.styleFlags.z == 2u) {
    var horizon = select(vec3<f32>(0.055, 0.068, 0.145), vec3<f32>(0.055, 0.052, 0.145), u.styleFlags.z == 0u);
    var zenith = select(vec3<f32>(0.014, 0.018, 0.052), vec3<f32>(0.012, 0.014, 0.052), u.styleFlags.z == 0u);
    if (vibeId == 1u) {
      horizon = vec3<f32>(0.045, 0.092, 0.125);
      zenith = vec3<f32>(0.010, 0.024, 0.042);
    }
    var col = mix(horizon, zenith, pow(clamp(rd.y, 0.0, 1.0), 0.72));
    if (rd.y < 0.0) {
      col = mix(horizon, vec3<f32>(0.020, 0.018, 0.045), clamp(-rd.y * 2.5, 0.0, 1.0));
    }
    let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
    let sunGlow = pow(max(dot(rd, toLight), 0.0), 16.0);
    col += u.lightColor.rgb * (0.16 * sunGlow);
    return col;
  }
  let horizon = vec3<f32>(0.075, 0.105, 0.185);
  let zenith = vec3<f32>(0.018, 0.028, 0.068);
  var col = mix(horizon, zenith, pow(clamp(rd.y, 0.0, 1.0), 0.72));
  if (rd.y < 0.0) {
    col = mix(horizon, vec3<f32>(0.025, 0.028, 0.042), clamp(-rd.y * 2.5, 0.0, 1.0));
  }
  let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
  let sunGlow = pow(max(dot(rd, toLight), 0.0), 18.0);
  col += u.lightColor.rgb * (0.14 * sunGlow);
  return col;
}

fn skyColorPortal(rd: vec3<f32>, worldId: u32) -> vec3<f32> {
  let vibeA = (u.styleFlags.y >> 16u) & 7u;
  let vibeB = (u.styleFlags.y >> 19u) & 7u;
  if (worldId == 1u) {
    if (vibeB == 2u) {
      // 1933 Spider-Noir Stormy Twilight Sky + Silver Full Moon + Comic Horizon Dots
      let noirH = vec3<f32>(0.15, 0.16, 0.20);
      let noirZ = vec3<f32>(0.014, 0.016, 0.024);
      var col = mix(noirH, noirZ, pow(clamp(rd.y, 0.0, 1.0), 0.68));
      let moonDir = normalize(vec3<f32>(-0.24, 0.38, -0.89));
      let moonCos = dot(rd, moonDir);
      let moonDisc = smoothstep(0.990, 0.995, moonCos);
      col += vec3<f32>(1.55, 1.58, 1.66) * moonDisc;
      col += vec3<f32>(0.65, 0.68, 0.76) * (0.18 * pow(max(moonCos, 0.0), 14.0));
      col += vec3<f32>(0.85, 0.07, 0.14) * (0.14 * pow(max(dot(rd, normalize(vec3<f32>(0.26, 0.08, -0.96))), 0.0), 8.0));
      if (rd.y > -0.05 && rd.y < 0.34) {
        let cell = vec2<f32>(fract(rd.x * 36.0) - 0.5, fract(rd.y * 36.0) - 0.5);
        let band = smoothstep(0.34, 0.04, abs(rd.y - 0.10));
        if (length(cell) < 0.24 * band) {
          col *= (1.0 - 0.35 * band);
        }
      }
      return col;
    }
    if (vibeB == 1u) {
      // Arcane Oil Piltover Sky through Portal
      let aBH = vec3<f32>(0.065, 0.165, 0.185);
      let aBZ = vec3<f32>(0.012, 0.032, 0.045);
      var col = mix(aBH, aBZ, pow(clamp(rd.y, 0.0, 1.0), 0.68));
      col += vec3<f32>(1.0, 0.72, 0.34) * (0.28 * pow(max(dot(rd, normalize(vec3<f32>(-0.24, 0.38, -0.89))), 0.0), 10.0));
      return col;
    }
    // Electric Spider-Verse Brooklyn Twilight Sky + Horizon Ben-Day Dots
    let svH = vec3<f32>(0.55, 0.10, 0.42);
    let svZ = vec3<f32>(0.04, 0.06, 0.22);
    var col = mix(svH, svZ, pow(clamp(rd.y, 0.0, 1.0), 0.65));
    let sunDir = normalize(vec3<f32>(0.45, 0.78, 0.42));
    col += vec3<f32>(0.08, 0.92, 1.0) * (0.28 * pow(max(dot(rd, normalize(vec3<f32>(-0.3, 0.18, -0.92))), 0.0), 6.0));
    col += vec3<f32>(1.0, 0.76, 0.34) * (0.22 * pow(max(dot(rd, sunDir), 0.0), 14.0));
    if (rd.y > -0.05 && rd.y < 0.38) {
      let cell = vec2<f32>(fract(rd.x * 36.0) - 0.5, fract(rd.y * 36.0) - 0.5);
      let band = smoothstep(0.38, 0.04, abs(rd.y - 0.10));
      let d = length(cell);
      if (d < 0.24 * band) {
        col += vec3<f32>(0.18, 0.04, 0.22) * band;
      }
    }
    return col;
  }
  if (vibeA == 2u) {
    let nH0 = vec3<f32>(0.08, 0.085, 0.095);
    let nZ0 = vec3<f32>(0.014, 0.015, 0.022);
    return mix(nH0, nZ0, pow(clamp(rd.y, 0.0, 1.0), 0.72));
  }
  // Dimension A: Moody Arcane Piltover/Zaun Deep Petrol-Teal Night Sky
  let aH = vec3<f32>(0.024, 0.065, 0.085);
  let aZ = vec3<f32>(0.006, 0.016, 0.028);
  var col = mix(aH, aZ, pow(clamp(rd.y, 0.0, 1.0), 0.75));
  let toLight = normalize(u.lightPos.xyz - u.camPos.xyz);
  col += u.lightColor.rgb * (0.09 * pow(max(dot(rd, toLight), 0.0), 16.0));
  return col;
}

fn evalCrossPortalVolShadow(
  ro: vec3<f32>,
  rd: vec3<f32>,
  maxT: f32,
  tpCross: f32,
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
  let negOriginInvD = -ro * invD;
  let rootBox = intersectAABBFma(negOriginInvD, invD, bvhNodes[surfRoot].bmin, bvhNodes[surfRoot].bmax, tMinShadow, maxT);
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
        let pMat = gaussians[i].packedMat;
        let flags = (pMat >> 16u) & 0xffu;
        if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) {
          continue;
        }
        *gTests += 1u;
        let posOp = gaussians[i].posOpacity;
        let toCenter = posOp.xyz - ro;
        let proj = dot(toCenter, rd);
        let scale = vec3<f32>(gaussians[i].scaleX, gaussians[i].scaleY, gaussians[i].scaleZ);
        let maxS = max(scale.x, max(scale.y, scale.z));
        let rBound = 2.80 * maxS;
        if (proj + 3.01 * maxS < tMinShadow || proj - 3.01 * maxS > maxT) { continue; }
        if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) { continue; }
        let invS = 1.0 / scale;
        let R = basisFromQuat(gaussians[i].quat);
        let rel = -toCenter;
        let oT = vec3<f32>(dot(R[0], rel), dot(R[1], rel), dot(R[2], rel)) * invS;
        let dT = vec3<f32>(dot(R[0], rd), dot(R[1], rd), dot(R[2], rd)) * invS;
        let a = dot(dT, dT);
        if (a <= 1e-12) { continue; }
        let tStar = -dot(oT, dT) / a;
        let dPerp2 = dot(oT + tStar * dT, oT + tStar * dT);
        if (dPerp2 >= 7.8) { continue; }
        let reqW = select(0u, 1u, tStar >= tpCross);
        if (!primVisibleInWorld(pMat, reqW)) { continue; }
        let baseGauss = exp(-0.5 * dPerp2);
        let sharpP = max(0.75, u.indigoShadow.w);
        let sg = select(baseGauss, exp(-pow(max(1e-7, 0.5 * dPerp2), sharpP)), abs(sharpP - 1.0) > 0.01);
        let alpha = min(0.99, posOp.w * sg);
        if (alpha > 0.005) {
          T *= (1.0 - alpha);
          if (T < 0.02) { return 0.0; }
        }
      }
    } else {
      let leftIdx = node.leftOrFirst;
      let rightIdx = leftIdx + 1u;
      let leftBox = intersectAABBFma(negOriginInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, tMinShadow, maxT);
      let rightBox = intersectAABBFma(negOriginInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, tMinShadow, maxT);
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
        curNode = leftIdx; continue;
      } else if (hitR) {
        curNode = rightIdx; continue;
      }
    }
    if (sp == 0u) { break; }
    sp -= 1u;
    curNode = wgStack[sp * 32u + localIdx];
  }
  return T;
}

fn shadeVolumetric(
  p: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  vis: f32,
  effMode: u32,
  nodeCount: u32,
  localIdx: u32,
  sRays: ptr<function, u32>,
  bvhVisits: ptr<function, u32>,
  gTests: ptr<function, u32>
) -> vec3<f32> {
  let gMat = gaussians[primIdx].packedMat;
  let albedo = gaussians[primIdx].albedoEmissive.rgb;
  let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
  let isWorldB = isPortal && (gMat & (MAT_WORLD_B << 16u)) != 0u;
  let baseVibeV = (u.styleFlags.y >> 16u) & 7u;
  let vibeBV = (u.styleFlags.y >> 19u) & 7u;
  let portalFilterV = (u.styleFlags.y >> 22u) & 7u;
  let vibeIdV = select(baseVibeV, vibeBV, isWorldB);

  var lDir: vec3<f32>;
  var lightIrrad: vec3<f32>;
  if (isWorldB) {
    if (u.styleFlags.z == 6u || vibeBV == 2u) {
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

  let godRayStr = bitcast<f32>(u.bvhRoots.w);
  let godRaysOn = (u.styleFlags.y & STYLE_GOD_RAYS) != 0u && godRayStr > 0.01;
  let cosTheta = dot(rd, lDir);
  let gg = select(0.35, 0.54, godRaysOn);
  let denom = max(0.05, 1.0 + gg * gg - 2.0 * gg * cosTheta);
  let phase = (1.0 - gg * gg) / (4.0 * PI * pow(denom, 1.5));

  var visFactor = vis;
  var scatterGain = 1.65;
  if (godRaysOn) {
    scatterGain = 1.45 + 1.15 * godRayStr;
    if (effMode == 0u || effMode == 3u) {
      // Stepped comic shaft bands sliced cleanly by fire-escape slats
      visFactor = smoothstep(0.16, 0.28, vis) * 0.42 + smoothstep(0.56, 0.70, vis) * 0.58;
    }
  }
  var directScatter = lightIrrad * (phase * scatterGain * visFactor);

  // Cross-portal stepped volumetric shafts projecting out of Dimension B into World A dust plumes
  if (isPortal && !isWorldB && (portalFilterV == 0u || portalFilterV == 3u) && p.z > PORTAL_CENTER.z + 0.05) {
    let portalLightPos = select(vec3<f32>(-0.25, 2.85, -3.45), vec3<f32>(-0.85, 3.30, -3.45), u.styleFlags.z == 6u);
    let toLB = portalLightPos - p;
    let distB = length(toLB);
    let dirB = toLB / max(distB, 1e-6);
    if (dirB.z < -0.02) {
      let tp = (PORTAL_CENTER.z - p.z) / dirB.z;
      if (tp > 0.02 && tp < distB) {
        let hd = hexPortalDist(p.xy + dirB.xy * tp - PORTAL_CENTER.xy);
        if (hd < PORTAL_RADIUS) {
          let ap = 1.0 - smoothstep(PORTAL_RADIUS - 0.10, PORTAL_RADIUS, hd);
          var pVis = 1.0;
          if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
            *sRays += 1u;
            pVis = evalCrossPortalVolShadow(p - rd * 0.02, dirB, distB - 0.15, tp, nodeCount, localIdx, bvhVisits, gTests);
          }
          let pVisStep = select(pVis, smoothstep(0.16, 0.30, pVis) * 0.38 + smoothstep(0.56, 0.72, pVis) * 0.62, effMode == 0u);
          let cT = dot(rd, dirB);
          let pPhase = (1.0 - 0.52 * 0.52) / (4.0 * PI * pow(max(0.05, 1.0 + 0.52 * 0.52 - 1.04 * cT), 1.5));
          let shaftRgb = select(
            select(vec3<f32>(0.24, 0.92, 1.0), vec3<f32>(1.0, 0.78, 0.36), vibeBV == 1u),
            vec3<f32>(0.98, 0.96, 1.02),
            vibeBV == 2u
          );
          let valveGain = select(2.6, 4.4, portalFilterV == 3u) * (1.0 + 0.65 * godRayStr);
          directScatter += shaftRgb * (ap * pVisStep * pPhase * valveGain);
        }
      }
    }
  }

  if (u.styleFlags.z == 3u) {
    // Scene 4 Midnight Alley localized vermilion-amber lantern & teal blade scatter
    let n1Vec = u.neon1PosInt.xyz - p;
    let n2Vec = u.neon2PosInt.xyz - p;
    let p1 = 0.35 + 0.65 * max(dot(rd, normalize(n1Vec)), 0.0);
    let p2 = 0.35 + 0.65 * max(dot(rd, normalize(n2Vec)), 0.0);
    directScatter += vec3<f32>(1.0, 0.36, 0.14) * (u.neon1PosInt.w * 0.28 * p1 / (1.0 + 0.45 * dot(n1Vec, n1Vec)));
    directScatter += vec3<f32>(0.08, 0.85, 0.95) * (u.neon2PosInt.w * 0.28 * p2 / (1.0 + 0.45 * dot(n2Vec, n2Vec)));
  } else if (isWorldB) {
    if (u.styleFlags.z == 6u) {
      let n1Vec = vec3<f32>(0.96, 1.88, -3.38) - p;
      directScatter += vec3<f32>(1.0, 0.08, 0.14) * (1.35 / (1.0 + 0.35 * dot(n1Vec, n1Vec)));
    } else {
      let n1Vec = vec3<f32>(-2.2, 2.6, -3.5) - p;
      let n2Vec = vec3<f32>(2.4, 3.0, -4.2) - p;
      directScatter += vec3<f32>(0.05, 0.94, 1.0) * (1.2 / (1.0 + 0.35 * dot(n1Vec, n1Vec)));
      directScatter += vec3<f32>(1.0, 0.14, 0.62) * (1.2 / (1.0 + 0.35 * dot(n2Vec, n2Vec)));
    }
  } else if ((u.styleFlags.z == 0u || u.styleFlags.z == 2u || isPortal) && u.styleParams2.w > 0.01) {
    let neonGain = select(0.36, 0.20, u.styleFlags.z == 2u) * u.styleParams2.w;
    let n1Dir = normalize(u.neon1PosInt.xyz - p);
    let d1Sq = max(0.5, dot(u.neon1PosInt.xyz - p, u.neon1PosInt.xyz - p));
    let n2Dir = normalize(u.neon2PosInt.xyz - p);
    let d2Sq = max(0.5, dot(u.neon2PosInt.xyz - p, u.neon2PosInt.xyz - p));
    let p1 = 0.35 + 0.65 * max(dot(rd, n1Dir), 0.0);
    let p2 = 0.35 + 0.65 * max(dot(rd, n2Dir), 0.0);
    let c1 = select(vec3<f32>(0.06, 0.90, 1.0), vec3<f32>(0.08, 0.92, 0.72), isPortal);
    let c2 = select(vec3<f32>(1.0, 0.16, 0.56), select(vec3<f32>(0.95, 0.24, 0.68), vec3<f32>(1.0, 0.12, 0.20), u.styleFlags.z == 6u), isPortal);
    directScatter += c1 * (u.neon1PosInt.w * neonGain * p1 / (1.0 + 0.35 * d1Sq));
    directScatter += c2 * (u.neon2PosInt.w * neonGain * p2 / (1.0 + 0.35 * d2Sq));
  }

  var ambientMist = select(vec3<f32>(0.09, 0.12, 0.19), u.indigoShadow.rgb * 0.95, u.styleFlags.z == 0u || u.styleFlags.z == 2u);
  if (u.styleFlags.z == 3u) {
    ambientMist = vec3<f32>(0.016, 0.018, 0.038);
  } else if (isPortal) {
    ambientMist = select(vec3<f32>(0.025, 0.075, 0.088), u.indigoShadow.rgb * 0.95, isWorldB);
  }
  if (vibeIdV == 1u) {
    ambientMist = vec3<f32>(0.028, 0.078, 0.094);
  } else if (vibeIdV == 2u) {
    let lSc = dot(directScatter, vec3<f32>(0.299, 0.587, 0.114));
    directScatter = mix(vec3<f32>(lSc), directScatter, 0.25);
    ambientMist = vec3<f32>(0.05, 0.05, 0.06);
  } else if (vibeIdV == 3u) {
    directScatter *= 0.78;
    ambientMist = vec3<f32>(0.045, 0.055, 0.11);
  }
  if (godRaysOn && (effMode == 0u || effMode == 3u)) {
    ambientMist = mix(ambientMist, u.indigoShadow.rgb * 1.15, 0.55 * (1.0 - visFactor));
  }
  return albedo * (directScatter + ambientMist);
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
    let invD = safeInvDir(rd);
    let negRoInvD = -ro * invD;

    let pixelIdx = gid.y * width + gid.x;
    let gb = gbuf[pixelIdx];
    let tSurface = gb.hitT;
    let surfColor = vec3<f32>(
      bitcast<f32>(gb.albedoRG),
      bitcast<f32>(gb.albedoBSurfT),
      bitcast<f32>(gb.normalOct)
    );
    let surfT = bitcast<f32>(gb.tangentOct);
    let prevBvh = (gb.biasAndCost >> 8u) & 0xfffu;
    let prevG = (gb.biasAndCost >> 20u) & 0xfffu;

    let nodeCount = u.renderParams2.w;
    let debugMode = u.renderParams2.y;
    let volRoot = u.bvhRoots.y;

    let isPortal = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
    let startW = select(0u, portalStartWorld(ro), isPortal);
    let pCross = evalPortalCrossing(ro, rd);
    let hasCross = isPortal && pCross.x > 0.0 && pCross.y < PORTAL_RADIUS;
    let portalT = select(-1.0, pCross.x, hasCross);
    let skyWorld = select(startW, 1u - startW, hasCross);

    var volColor = vec3<f32>(0.0);
    var volT = 1.0;

    if (
      nodeCount > 0u &&
      (u.renderParams.w & OPT_VOLUMETRIC) != 0u &&
      volRoot != INVALID_NODE
    ) {
      let rootNode = bvhNodes[volRoot];
      let rootBox = intersectAABBFma(negRoInvD, invD, rootNode.bmin, rootNode.bmax, 0.001, tSurface);
      bvhVisits += 1u;

      if (rootBox.x <= rootBox.y) {
        var volHitCount: u32 = 0u;
        var volTMax = tSurface;
        var volTMaxChanged = false;
        var sp: u32 = 0u;
        var curNode: u32 = volRoot;
        var needBoxTest: bool = false;

        loop {
          let node = bvhNodes[curNode];
          var nodeActive = true;
          if (needBoxTest) {
            let selfBox = intersectAABBFma(negRoInvD, invD, node.bmin, node.bmax, 0.001, volTMax);
            if (selfBox.x > selfBox.y) {
              nodeActive = false;
            }
          }

          if (nodeActive) {
            if (node.primCount > 0u) {
              let first = node.leftOrFirst;
              let end = first + node.primCount;
              for (var i = first; i < end; i += 1u) {
                gTests += 1u;
                let eval = evalVolumetricGaussian(ro, rd, i, volTMax, isPortal, startW, portalT);
                if (!eval.hit) {
                  continue;
                }
                let newT = eval.tRep;
                let packed = (i & 0x00ffffffu) | (u32(clamp(eval.alpha * 255.0 + 0.5, 0.0, 255.0)) << 24u);

                if (volHitCount < K_BUFFER) {
                  var ins = volHitCount;
                  while (ins > 0u) {
                    let prevT = wgVolT[(ins - 1u) * 32u + localIdx];
                    let prevP = wgVolP[(ins - 1u) * 32u + localIdx];
                    if (newT < prevT || (newT == prevT && i < (prevP & 0x00ffffffu))) {
                      wgVolT[ins * 32u + localIdx] = prevT;
                      wgVolP[ins * 32u + localIdx] = prevP;
                      ins -= 1u;
                    } else {
                      break;
                    }
                  }
                  wgVolT[ins * 32u + localIdx] = newT;
                  wgVolP[ins * 32u + localIdx] = packed;
                  volHitCount += 1u;
                  if (volHitCount == K_BUFFER) {
                    volTMax = wgVolT[(K_BUFFER - 1u) * 32u + localIdx];
                    volTMaxChanged = true;
                  }
                } else {
                  let lastT = wgVolT[(K_BUFFER - 1u) * 32u + localIdx];
                  let lastP = wgVolP[(K_BUFFER - 1u) * 32u + localIdx];
                  if (newT < lastT || (newT == lastT && i < (lastP & 0x00ffffffu))) {
                    var ins = K_BUFFER - 1u;
                    while (ins > 0u) {
                      let prevT = wgVolT[(ins - 1u) * 32u + localIdx];
                      let prevP = wgVolP[(ins - 1u) * 32u + localIdx];
                      if (newT < prevT || (newT == prevT && i < (prevP & 0x00ffffffu))) {
                        wgVolT[ins * 32u + localIdx] = prevT;
                        wgVolP[ins * 32u + localIdx] = prevP;
                        ins -= 1u;
                      } else {
                        break;
                      }
                    }
                    wgVolT[ins * 32u + localIdx] = newT;
                    wgVolP[ins * 32u + localIdx] = packed;
                    volTMax = wgVolT[(K_BUFFER - 1u) * 32u + localIdx];
                    volTMaxChanged = true;
                  }
                }
              }
            } else {
              let leftIdx = node.leftOrFirst;
              let rightIdx = leftIdx + 1u;
              let leftBox = intersectAABBFma(
                negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, 0.001, volTMax
              );
              let rightBox = intersectAABBFma(
                negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, 0.001, volTMax
              );
              bvhVisits += 2u;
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
          needBoxTest = volTMaxChanged;
        }

        let godRaysOn = (u.styleFlags.y & STYLE_GOD_RAYS) != 0u && bitcast<f32>(u.bvhRoots.w) > 0.01;
        let uNorm = px / f32(max(1u, width));
        var effMode = u.styleFlags.x;
        if (effMode == 1u) {
          if (uNorm < u.styleParams2.y) {
            effMode = 2u;
          } else if (uNorm < u.styleParams2.z) {
            effMode = 3u;
          } else {
            effMode = 0u;
          }
        }

        let cacheJitter = ign(pixelCoord + vec2<f32>(7.0, 13.0), frameIdx);
        let shadowCacheStep = select(1.55 + 0.45 * cacheJitter, 0.24 + 0.08 * cacheJitter, godRaysOn);
        var lastVolShadowT = -1.0;
        var lastVolShadowVis = 1.0;
        var hasCachedVolShadow = false;

        for (var k = 0u; k < volHitCount; k += 1u) {
          let hT = wgVolT[k * 32u + localIdx];
          let hP = wgVolP[k * 32u + localIdx];
          let primIdx = hP & 0x00ffffffu;
          let alpha = f32(hP >> 24u) * (1.0 / 255.0);
          let hitPos = ro + rd * hT;

          var hitColor: vec3<f32>;
          if (debugMode == 1u) {
            hitColor = -rd * 0.5 + vec3<f32>(0.5);
          } else if (debugMode == 2u) {
            hitColor = vec3<f32>(0.5, 0.7, 1.0);
          } else if (debugMode == 4u || debugMode == 5u) {
            hitColor = vec3<f32>(0.0);
          } else {
            var vis = 1.0;
            if (alpha < 0.015) {
              vis = select(1.0, lastVolShadowVis, hasCachedVolShadow);
            } else if (hasCachedVolShadow && abs(hT - lastVolShadowT) < shadowCacheStep) {
              vis = lastVolShadowVis;
            } else {
              let vPacked = gaussians[primIdx].packedMat;
              let vWorld = select(0u, 1u, isPortal && (vPacked & (MAT_WORLD_B << 16u)) != 0u);
              vis = evalVolSurfaceShadow(
                hitPos, rd, pixelCoord, nodeCount, localIdx, isPortal, vWorld, &sRays, &bvhVisits, &gTests
              );
              lastVolShadowT = hT;
              lastVolShadowVis = vis;
              hasCachedVolShadow = true;
            }
            if (debugMode == 3u) {
              hitColor = vec3<f32>(vis);
            } else {
              hitColor = shadeVolumetric(hitPos, rd, primIdx, vis, effMode, nodeCount, localIdx, &sRays, &bvhVisits, &gTests);
            }
          }

          volColor += volT * alpha * hitColor;
          volT *= (1.0 - alpha);
          if (volT < 0.03) {
            break;
          }
        }
      }
    }

    let totalT = volT * surfT;
    var bgCol = surfColor;
    if (surfT >= 0.001) {
      if (isPortal) {
        bgCol += surfT * skyColorPortal(rd, skyWorld);
      } else {
        bgCol += surfT * skyColor(rd);
      }
    }
    var finalCol = volColor + volT * bgCol;
    if (isPortal && debugMode == 0u) {
      let rimGlow = evalPortalRimGlow(ro, rd, tSurface + 0.08, u.tuning.w);
      finalCol += rimGlow.rgb * rimGlow.a * volT;
    }

    if (debugMode == 4u) {
      let totalBvh = prevBvh + bvhVisits;
      let cost = clamp(f32(totalBvh) / 140.0, 0.0, 1.0);
      let cLow = vec3<f32>(0.04, 0.14, 0.45);
      let cMid = vec3<f32>(0.12, 0.82, 0.45);
      let cHigh = vec3<f32>(0.98, 0.25, 0.08);
      finalCol = select(mix(cMid, cHigh, (cost - 0.5) * 2.0), mix(cLow, cMid, cost * 2.0), cost < 0.5);
    } else if (debugMode == 5u) {
      let totalG = prevG + gTests;
      finalCol = vec3<f32>(1.0 - totalT, totalT * 0.45, clamp(f32(totalG) / 120.0, 0.0, 1.0));
    }

    let accumDepth = min(tSurface, 100.0);
    let isWorldBPix = isPortal && (((gb.packedMat & (MAT_WORLD_B << 16u)) != 0u) || (tSurface >= 1e19 && skyWorld == 1u));
    let accumDepthSigned = select(accumDepth, -max(0.02, accumDepth), isWorldBPix);
    if (accumEnabled && frameIdx > 0u) {
      let w = 1.0 / f32(min(frameIdx + 1u, 64u));
      let prev = accumBuf[pixelIdx].rgb;
      accumBuf[pixelIdx] = vec4<f32>(mix(prev, finalCol, w), accumDepthSigned);
    } else {
      accumBuf[pixelIdx] = vec4<f32>(finalCol, accumDepthSigned);
    }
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
