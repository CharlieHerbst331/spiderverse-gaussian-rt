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

// Compact 32-byte G-Buffer passed from Primary -> Shade -> Volumetric
struct GBufferPixel {
  hitT: f32,           // Pass 1: blended tHit (1e20 on sky); Pass 2: min(hitT, tLight)
  albedoRG: u32,       // Pass 1: pack2x16float(albedo.rg); Pass 2: bitcast<u32>(surfColor.r)
  albedoBSurfT: u32,   // Pass 1: pack2x16float(vec2(albedo.b, surfT)); Pass 2: bitcast<u32>(surfColor.g)
  normalOct: u32,      // Pass 1: pack2x16snorm(octEncode(n)); Pass 2: bitcast<u32>(surfColor.b)
  tangentOct: u32,     // Pass 1: pack2x16snorm(octEncode(t1)); Pass 2: bitcast<u32>(surfT)
  domPrim: u32,        // dominant primIdx (self-shadow exclusion & emissive lookup)
  packedMat: u32,      // roughness / metallic / flags / seed
  biasAndCost: u32,    // bits 0..7 = biasU8, bits 8..19 = bvhVisits, bits 20..31 = gTests
};

struct GaussianEval {
  hit: bool,
  tRep: f32,
  alpha: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BVHNode>;
@group(0) @binding(3) var<storage, read_write> gbuf: array<GBufferPixel>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>, 4>;

// 6.4 KB workgroup SRAM -> 5+ workgroups active per Apple M2 core
var<workgroup> wgStack: array<u32, 608>;
var<workgroup> wgHitsT: array<f32, 512>;
var<workgroup> wgHitsP: array<u32, 512>;
var<workgroup> wgStats: array<atomic<u32>, 4>;

const K_BUFFER: u32 = 16u;
const STACK_CAP: u32 = 19u;
const INVALID_NODE: u32 = 0xffffffffu;
const OPT_ACCUMULATE: u32 = 1u << 2u;
const MAT_WORLD_B: u32 = 1u << 4u;
const MAT_PORTAL_RIM: u32 = 1u << 5u;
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

// 5-term Abramowitz & Stegun (7.1.26) approximation of erf(x)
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

fn extractStrokeFrame(R: mat3x3<f32>, s: vec3<f32>) -> mat3x3<f32> {
  if (s.x <= s.y && s.x <= s.z) {
    return mat3x3<f32>(R[1], R[2], R[0]);
  } else if (s.y <= s.z) {
    return mat3x3<f32>(R[0], R[2], R[1]);
  }
  return R;
}

fn octEncode(n: vec3<f32>) -> vec2<f32> {
  let invL1 = 1.0 / max(1e-8, abs(n.x) + abs(n.y) + abs(n.z));
  var p = n.xy * invL1;
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
  }
  return clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn ign(pixel: vec2<f32>, frame: u32) -> f32 {
  let jitter = f32(frame % 64u) * 5.588238;
  return fract(52.9829189 * fract(dot(pixel + jitter, vec2<f32>(0.06711056, 0.00583715))));
}

fn evalSurfaceGaussian(
  ro: vec3<f32>,
  rd: vec3<f32>,
  primIdx: u32,
  maxValidT: f32,
  isPortalScene: bool,
  startW: u32,
  portalT: f32
) -> GaussianEval {
  var res: GaussianEval;
  res.hit = false;

  let pMat = gaussians[primIdx].packedMat;
  if (isPortalScene && portalT < 0.0 && !primVisibleInWorld(pMat, startW)) {
    return res;
  }

  let posOp = gaussians[primIdx].posOpacity;
  let toCenter = posOp.xyz - ro;
  let proj = dot(toCenter, rd);
  let scale = vec3<f32>(gaussians[primIdx].scaleX, gaussians[primIdx].scaleY, gaussians[primIdx].scaleZ);
  let maxS = max(scale.x, max(scale.y, scale.z));
  let rBound = 2.80 * maxS;
  if (proj + 3.01 * maxS < 0.001 || proj - rBound > maxValidT) {
    return res;
  }
  if (dot(toCenter, toCenter) - proj * proj >= rBound * rBound) {
    return res;
  }

  let invS = 1.0 / scale;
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
  if (tStar > maxValidT) {
    return res;
  }

  let qPerp = oTilde + tStar * dTilde;
  let dPerp2 = dot(qPerp, qPerp);
  if (dPerp2 >= 7.8) {
    return res;
  }

  let baseGauss = exp(-0.5 * dPerp2);
  let sharpP = max(0.75, u.indigoShadow.w);
  let superGauss = select(baseGauss, exp(-pow(max(1e-7, 0.5 * dPerp2), sharpP)), abs(sharpP - 1.0) > 0.01);
  if (posOp.w * superGauss < 0.018) {
    return res;
  }

  // No-sqrt fast path when tStar - 3.01*maxS >= 0.001 guarantees tEnter >= 0.001 and tRep == tStar
  let maxHalfSpan = 3.01 * maxS;
  if (tStar - maxHalfSpan >= 0.001) {
    if (isPortalScene && portalT > 0.0) {
      let rayW = select(startW, 1u - startW, tStar >= portalT);
      if (!primVisibleInWorld(pMat, rayW)) {
        return res;
      }
    }
    let ax = sqrt(0.5 * (9.0 - dPerp2));
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let expNegAx2 = 0.0111089965 / max(baseGauss, 1e-6);
    let F = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * expNegAx2;
    let alpha = min(0.99, posOp.w * superGauss * F);
    if (alpha >= 0.018) {
      res.hit = true;
      res.tRep = tStar;
      res.alpha = alpha;
    }
    return res;
  }

  let halfSpan = sqrt((9.0 - dPerp2) / a);
  let tEnter = tStar - halfSpan;
  let tExit = tStar + halfSpan;
  let t0 = max(tEnter, 0.001);
  if (tExit <= t0) {
    return res;
  }

  let tRep = clamp(tStar, t0, tExit);
  if (tRep > maxValidT) {
    return res;
  }
  if (isPortalScene && portalT > 0.0) {
    let rayW = select(startW, 1u - startW, tRep >= portalT);
    if (!primVisibleInWorld(pMat, rayW)) {
      return res;
    }
  }

  var F: f32;
  if (tEnter >= 0.001) {
    let ax = sqrt(0.5 * (9.0 - dPerp2));
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let expNegAx2 = 0.0111089965 / max(baseGauss, 1e-6);
    F = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * expNegAx2;
  } else {
    let k = sqrt(0.5 * a);
    F = clamp(0.5 * (erfApprox(k * (tExit - tStar)) - erfApprox(k * (t0 - tStar))), 0.0, 1.0);
  }

  let alpha = min(0.99, posOp.w * superGauss * F);
  if (alpha < 0.018) {
    return res;
  }

  res.hit = true;
  res.tRep = tRep;
  res.alpha = alpha;
  return res;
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

  var pRays: u32 = 0u;
  var bvhVisits: u32 = 0u;
  var gTests: u32 = 0u;

  if (inBounds) {
    pRays = 1u;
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

    let isPortalScene = u.styleFlags.z == 4u || u.styleFlags.z == 6u;
    let startW = select(0u, portalStartWorld(ro), isPortalScene);
    let pCross = evalPortalCrossing(ro, rd);
    let portalT = select(-1.0, pCross.x, isPortalScene && pCross.x > 0.0 && pCross.y < PORTAL_RADIUS);

    let nodeCount = u.renderParams2.w;
    let surfRoot = u.bvhRoots.x;
    var hitCount: u32 = 0u;
    var currentTMax: f32 = 1e20;

    if (nodeCount > 0u && surfRoot != INVALID_NODE) {
      let rootNode = bvhNodes[surfRoot];
      let rootBox = intersectAABBFma(negRoInvD, invD, rootNode.bmin, rootNode.bmax, 0.001, currentTMax);
      bvhVisits += 1u;

      if (rootBox.x <= rootBox.y) {
        var sp: u32 = 0u;
        var curNode: u32 = surfRoot;
        var needBoxTest: bool = false;

        // Aila & Laine direct near-child descent BVH traversal
        loop {
          let node = bvhNodes[curNode];
          var nodeActive = true;
          if (needBoxTest) {
            let selfBox = intersectAABBFma(negRoInvD, invD, node.bmin, node.bmax, 0.001, currentTMax);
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
                let eval = evalSurfaceGaussian(ro, rd, i, currentTMax, isPortalScene, startW, portalT);
                if (!eval.hit) {
                  continue;
                }

                let newT = eval.tRep;
                let uAlpha = u32(clamp(eval.alpha * 255.0 + 0.5, 0.0, 255.0));
                let packed = (i & 0x00ffffffu) | (uAlpha << 24u);
                var insertedIdx = 0u;
                var accepted = false;

                if (hitCount < K_BUFFER) {
                  var ins = hitCount;
                  while (ins > 0u) {
                    let prevT = wgHitsT[(ins - 1u) * 32u + localIdx];
                    let prevP = wgHitsP[(ins - 1u) * 32u + localIdx];
                    if (newT < prevT || (newT == prevT && i < (prevP & 0x00ffffffu))) {
                      wgHitsT[ins * 32u + localIdx] = prevT;
                      wgHitsP[ins * 32u + localIdx] = prevP;
                      ins -= 1u;
                    } else {
                      break;
                    }
                  }
                  wgHitsT[ins * 32u + localIdx] = newT;
                  wgHitsP[ins * 32u + localIdx] = packed;
                  hitCount += 1u;
                  insertedIdx = ins;
                  accepted = true;
                } else {
                  let lastT = wgHitsT[(K_BUFFER - 1u) * 32u + localIdx];
                  let lastP = wgHitsP[(K_BUFFER - 1u) * 32u + localIdx];
                  if (newT < lastT || (newT == lastT && i < (lastP & 0x00ffffffu))) {
                    var ins = K_BUFFER - 1u;
                    while (ins > 0u) {
                      let prevT = wgHitsT[(ins - 1u) * 32u + localIdx];
                      let prevP = wgHitsP[(ins - 1u) * 32u + localIdx];
                      if (newT < prevT || (newT == prevT && i < (prevP & 0x00ffffffu))) {
                        wgHitsT[ins * 32u + localIdx] = prevT;
                        wgHitsP[ins * 32u + localIdx] = prevP;
                        ins -= 1u;
                      } else {
                        break;
                      }
                    }
                    wgHitsT[ins * 32u + localIdx] = newT;
                    wgHitsP[ins * 32u + localIdx] = packed;
                    insertedIdx = ins;
                    accepted = true;
                  }
                }

                if (accepted) {
                  if (eval.alpha >= 0.96) {
                    currentTMax = min(currentTMax, newT);
                    hitCount = min(hitCount, insertedIdx + 1u);
                  } else if (eval.alpha >= 0.25 || hitCount == K_BUFFER) {
                    var tEst = 1.0;
                    var opaqueCut = false;
                    for (var m = 0u; m < hitCount; m += 1u) {
                      let mAlpha = f32(wgHitsP[m * 32u + localIdx] >> 24u) * (1.0 / 255.0);
                      tEst *= (1.0 - mAlpha);
                      if (tEst < 0.04) {
                        hitCount = m + 1u;
                        currentTMax = wgHitsT[m * 32u + localIdx];
                        opaqueCut = true;
                        break;
                      }
                    }
                    if (!opaqueCut && hitCount == K_BUFFER) {
                      currentTMax = wgHitsT[(K_BUFFER - 1u) * 32u + localIdx];
                    }
                  }
                }
              }
            } else {
              let leftIdx = node.leftOrFirst;
              let rightIdx = leftIdx + 1u;
              let leftBox = intersectAABBFma(
                negRoInvD, invD, bvhNodes[leftIdx].bmin, bvhNodes[leftIdx].bmax, 0.001, currentTMax
              );
              let rightBox = intersectAABBFma(
                negRoInvD, invD, bvhNodes[rightIdx].bmin, bvhNodes[rightIdx].bmax, 0.001, currentTMax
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
          needBoxTest = currentTMax < 1e19;
        }
      }
    }

    var accumAlbedo = vec3<f32>(0.0);
    var accumNormal = vec3<f32>(0.0);
    var accumTangent = vec3<f32>(0.0);
    var accumHitT = 0.0;
    var accumBias = 0.0;
    var surfT = 1.0;

    var domWeight = -1.0;
    var domPrim = 0u;
    var domPackedMat = 0u;

    for (var k = 0u; k < hitCount; k += 1u) {
      let hT = wgHitsT[k * 32u + localIdx];
      let hP = wgHitsP[k * 32u + localIdx];
      let primIdx = hP & 0x00ffffffu;
      let alpha = f32(hP >> 24u) * (1.0 / 255.0);

      let g = gaussians[primIdx];
      let scale = vec3<f32>(g.scaleX, g.scaleY, g.scaleZ);
      let frame = extractStrokeFrame(basisFromQuat(g.quat), scale);
      let t1 = frame[0];
      let nRaw = frame[2];
      let orientedN = select(nRaw, -nRaw, dot(nRaw, rd) > 0.0);

      let minS = min(scale.x, min(scale.y, scale.z));
      let maxS = max(scale.x, max(scale.y, scale.z));
      let bias = max(0.026, (4.0 * minS + 0.14 * maxS) * u.tuning.y);

      let w = surfT * alpha;
      accumAlbedo += w * g.albedoEmissive.rgb;
      accumNormal += w * orientedN;
      accumTangent += w * t1;
      accumHitT += w * hT;
      accumBias += w * bias;

      if (w > domWeight) {
        domWeight = w;
        domPrim = primIdx;
        domPackedMat = g.packedMat;
      }

      surfT *= (1.0 - alpha);
      if (surfT < 0.03) {
        break;
      }
    }

    let pixelIdx = gid.y * width + gid.x;
    let opaqueW = 1.0 - surfT;
    let costPacked = ((min(bvhVisits, 4095u) & 0xfffu) << 8u) | ((min(gTests, 4095u) & 0xfffu) << 20u);

    if (hitCount > 0u && opaqueW > 1e-4) {
      let invW = 1.0 / opaqueW;
      let finalAlbedo = accumAlbedo * invW;
      let finalHitT = accumHitT * invW;
      let finalBias = accumBias * invW;
      let nLen = length(accumNormal);
      let tLen = length(accumTangent);
      let normN = select(vec3<f32>(0.0, 1.0, 0.0), accumNormal / max(nLen, 1e-6), nLen > 1e-6);
      let normT1 = select(vec3<f32>(1.0, 0.0, 0.0), accumTangent / max(tLen, 1e-6), tLen > 1e-6);
      let biasU8 = u32(clamp(finalBias * 1000.0 + 0.5, 0.0, 255.0));

      gbuf[pixelIdx] = GBufferPixel(
        finalHitT,
        pack2x16float(finalAlbedo.rg),
        pack2x16float(vec2<f32>(finalAlbedo.b, surfT)),
        pack2x16snorm(octEncode(normN)),
        pack2x16snorm(octEncode(normT1)),
        domPrim,
        domPackedMat,
        biasU8 | costPacked
      );
    } else {
      gbuf[pixelIdx] = GBufferPixel(
        1e20,
        0u,
        pack2x16float(vec2<f32>(0.0, 1.0)),
        0u,
        0u,
        0u,
        0u,
        costPacked
      );
    }
  }

  atomicAdd(&wgStats[0], pRays);
  atomicAdd(&wgStats[2], bvhVisits);
  atomicAdd(&wgStats[3], gTests);
  workgroupBarrier();

  if (localIdx == 0u) {
    atomicAdd(&stats[0], atomicLoad(&wgStats[0]));
    atomicAdd(&stats[2], atomicLoad(&wgStats[2]));
    atomicAdd(&stats[3], atomicLoad(&wgStats[3]));
  }
}
