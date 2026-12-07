/**
 * From-Scratch CUDA 3D Gaussian Volumetric Ray Tracer & Spider-Verse Shader Engine
 * Bit-identical memory layout to WebGPU WGSL shaders:
 * - 64-byte Gaussian (mu, opacity/sigma0, scales, packedMat, quat, albedo/emissive)
 * - 32-byte SAH-BVH Node
 * - 256-byte Uniforms
 * - Aila & Laine direct near-child FMA traversal + K=16 sorted k-buffer (3DGRT)
 * - Closed-form Abramowitz-Stegun erf 1D integration (Condor et al., SIGGRAPH 2025)
 * - Decomposed Spider-Verse light transport + 3-way split wipe + CMYK DoF
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#define K_BUFFER 16
#define STACK_CAP 24
#define INVALID_NODE 0xffffffffu
#define PI_F 3.14159265f

#define OPT_AREA_SHADOWS (1u << 0u)
#define OPT_VOLUMETRIC   (1u << 1u)
#define OPT_ACCUMULATE   (1u << 2u)
#define OPT_SHOW_LIGHT   (1u << 3u)

#define MAT_VOLUMETRIC     (1u << 0u)
#define MAT_EMISSIVE       (1u << 1u)
#define MAT_REFLECTIVE     (1u << 2u)
#define MAT_NO_SHADOW_CAST (1u << 3u)
#define MAT_WORLD_B        (1u << 4u)
#define MAT_PORTAL_RIM     (1u << 5u)

#define PORTAL_CENTER_X 0.0f
#define PORTAL_CENTER_Y 1.72f
#define PORTAL_CENTER_Z -0.85f
#define PORTAL_RADIUS   1.44f

#define STYLE_GOUACHE     (1u << 0u)
#define STYLE_HATCHING    (1u << 1u)
#define STYLE_BENDAY      (1u << 2u)
#define STYLE_INK_OUTLINE (1u << 3u)
#define STYLE_CMYK        (1u << 4u)
#define STYLE_NEON_RIMS   (1u << 5u)
#define STYLE_REFLECTIONS (1u << 6u)
#define STYLE_GOD_RAYS    (1u << 7u)
#define STYLE_NEON_GI     (1u << 8u)
#define K_REFL 6u

struct alignas(16) Uniforms {
  float4 camPos;
  float4 camForward;
  float4 camRight;
  float4 camUp;
  float4 lightPos;
  float4 lightColor;
  uint4 renderParams;   // x=width, y=height, z=frameIndex, w=flags
  uint4 renderParams2;  // x=shadowSamples, y=debugMode, z=primCount, w=nodeCount
  float4 tuning;        // x=exposure, y=shadowBiasScale, z=volDensityScale, w=timeSec
  uint4 bvhRoots;       // x=surfaceRootIdx, y=volRootIdx
  float4 styleParams;   // x=hatchFreq, y=halftoneFreq, z=inkThreshold, w=cmykStrength
  float4 styleParams2;  // x=focusDist, y=splitX1, z=splitX2, w=neonIntensity
  uint4 styleFlags;     // x=styleMode, y=featureMask, z=sceneId, w=0
  float4 neon1PosInt;   // xyz=pos, w=intensity
  float4 neon2PosInt;   // xyz=pos, w=intensity
  float4 indigoShadow;  // rgb=shadowTint, w=bands
};

struct alignas(16) Gaussian {
  float4 posOpacity;
  float scaleX;
  float scaleY;
  float scaleZ;
  uint32_t packedMat;
  float4 quat;
  float4 albedoEmissive;
};

struct alignas(16) BVHNode {
  float bminX, bminY, bminZ;
  uint32_t leftOrFirst;
  float bmaxX, bmaxY, bmaxZ;
  uint32_t primCount;
};

struct alignas(16) GBufferPixel {
  float hitT;
  uint32_t albedoRG;
  uint32_t albedoBSurfT;
  uint32_t normalOct;
  uint32_t tangentOct;
  uint32_t domPrim;
  uint32_t packedMat;
  uint32_t biasAndCost;
};

struct FrameStatsOut {
  float gpuPassMs;
  float primaryMs;
  float shadeMs;
  float volMs;
  uint32_t primaryRays;
  uint32_t shadowRays;
  uint32_t bvhVisits;
  uint32_t gTests;
};

static_assert(sizeof(Uniforms) == 256, "Uniforms must be 256 bytes");
static_assert(sizeof(Gaussian) == 64, "Gaussian must be 64 bytes");
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");
static_assert(sizeof(GBufferPixel) == 32, "GBufferPixel must be 32 bytes");

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float mixf(float a, float b, float t) {
  return a + (b - a) * t;
}

__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
  float denom = e1 - e0;
  if (fabsf(denom) < 1e-6f) return x >= e1 ? 1.0f : 0.0f;
  float t = clampf((x - e0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float fractf(float x) {
  return x - floorf(x);
}

__device__ __forceinline__ float3 make3(float x, float y, float z) {
  return make_float3(x, y, z);
}

__device__ __forceinline__ float3 add3(float3 a, float3 b) {
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul3(float3 a, float3 b) {
  return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ __forceinline__ float3 mul3s(float3 a, float s) {
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
  return make_float3(
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x
  );
}

__device__ __forceinline__ float3 norm3(float3 a) {
  float inv = rsqrtf(fmaxf(1e-20f, dot3(a, a)));
  return mul3s(a, inv);
}

__device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
  return make_float3(mixf(a.x, b.x, t), mixf(a.y, b.y, t), mixf(a.z, b.z, t));
}

__device__ __forceinline__ float3 mix3v(float3 a, float3 b, float3 t) {
  return make_float3(mixf(a.x, b.x, t.x), mixf(a.y, b.y, t.y), mixf(a.z, b.z, t.z));
}

__device__ __forceinline__ float3 clamp3(float3 a, float lo, float hi) {
  return make_float3(clampf(a.x, lo, hi), clampf(a.y, lo, hi), clampf(a.z, lo, hi));
}

__device__ __forceinline__ float3 safeInvDir(float3 d) {
  float sx = d.x >= 0.0f ? 1.0f : -1.0f;
  float sy = d.y >= 0.0f ? 1.0f : -1.0f;
  float sz = d.z >= 0.0f ? 1.0f : -1.0f;
  return make_float3(
    sx / fmaxf(fabsf(d.x), 1e-8f),
    sy / fmaxf(fabsf(d.y), 1e-8f),
    sz / fmaxf(fabsf(d.z), 1e-8f)
  );
}

__device__ __forceinline__ float3 intersectAABBFma(
  float3 negRoInvD, float3 invD, const BVHNode& node, float tMinRay, float tMaxRay
) {
  float t0x = fmaf(node.bminX, invD.x, negRoInvD.x);
  float t0y = fmaf(node.bminY, invD.y, negRoInvD.y);
  float t0z = fmaf(node.bminZ, invD.z, negRoInvD.z);
  float t1x = fmaf(node.bmaxX, invD.x, negRoInvD.x);
  float t1y = fmaf(node.bmaxY, invD.y, negRoInvD.y);
  float t1z = fmaf(node.bmaxZ, invD.z, negRoInvD.z);

  float smX = fminf(t0x, t1x), smY = fminf(t0y, t1y), smZ = fminf(t0z, t1z);
  float bgX = fmaxf(t0x, t1x), bgY = fmaxf(t0y, t1y), bgZ = fmaxf(t0z, t1z);
  float tNearRaw = fmaxf(smX, fmaxf(smY, smZ));
  float tEnter = fmaxf(tMinRay, tNearRaw);
  float tExit = fminf(tMaxRay, fminf(bgX, fminf(bgY, bgZ)));
  return make_float3(tEnter, tExit, tNearRaw);
}

__device__ __forceinline__ float erfApprox(float x) {
  float ax = fabsf(x);
  if (ax >= 6.0f) return x >= 0.0f ? 1.0f : -1.0f;
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * expf(-ax * ax);
  return x >= 0.0f ? y : -y;
}

__device__ __forceinline__ void basisFromQuat(float4 q, float3& e1, float3& e2, float3& e3) {
  float x = q.x, y = q.y, z = q.z, w = q.w;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;
  e1 = make_float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy));
  e2 = make_float3(2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx));
  e3 = make_float3(2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy));
}

__device__ __forceinline__ void extractStrokeFrame(
  float3 r0, float3 r1, float3 r2, float sx, float sy, float sz, float3& t1, float3& nRaw
) {
  if (sx <= sy && sx <= sz) {
    t1 = r1; nRaw = r0;
  } else if (sy <= sz) {
    t1 = r0; nRaw = r1;
  } else {
    t1 = r0; nRaw = r2;
  }
}

__device__ __forceinline__ uint32_t packHalf2f(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpackHalf2f(uint32_t p) {
  __half2 h = *reinterpret_cast<const __half2*>(&p);
  return __half22float2(h);
}

__device__ __forceinline__ uint32_t packOct(float3 n) {
  float invL1 = 1.0f / fmaxf(1e-8f, fabsf(n.x) + fabsf(n.y) + fabsf(n.z));
  float px = n.x * invL1, py = n.y * invL1;
  if (n.z < 0.0f) {
    float sx = px >= 0.0f ? 1.0f : -1.0f;
    float sy = py >= 0.0f ? 1.0f : -1.0f;
    float nx = (1.0f - fabsf(py)) * sx;
    float ny = (1.0f - fabsf(px)) * sy;
    px = nx; py = ny;
  }
  int32_t ix = static_cast<int32_t>(clampf(px, -1.0f, 1.0f) * 32767.0f);
  int32_t iy = static_cast<int32_t>(clampf(py, -1.0f, 1.0f) * 32767.0f);
  return (static_cast<uint32_t>(ix & 0xffff)) | (static_cast<uint32_t>(iy & 0xffff) << 16u);
}

__device__ __forceinline__ float3 unpackOct(uint32_t packed) {
  int16_t ix = static_cast<int16_t>(packed & 0xffffu);
  int16_t iy = static_cast<int16_t>((packed >> 16u) & 0xffffu);
  float ex = static_cast<float>(ix) * (1.0f / 32767.0f);
  float ey = static_cast<float>(iy) * (1.0f / 32767.0f);
  float ez = 1.0f - fabsf(ex) - fabsf(ey);
  if (ez < 0.0f) {
    float sx = ex >= 0.0f ? 1.0f : -1.0f;
    float sy = ey >= 0.0f ? 1.0f : -1.0f;
    float nx = (1.0f - fabsf(ey)) * sx;
    float ny = (1.0f - fabsf(ex)) * sy;
    ex = nx; ey = ny;
  }
  return norm3(make_float3(ex, ey, ez));
}

__device__ __forceinline__ float ign(float px, float py, uint32_t frame) {
  float jitter = static_cast<float>(frame % 64u) * 5.588238f;
  float d = (px + jitter) * 0.06711056f + (py + jitter) * 0.00583715f;
  return fractf(52.9829189f * fractf(d));
}

__device__ __forceinline__ void makeUpperHemisphereONB(float3 n, float3& b1, float3& b2) {
  float s = n.y >= 0.0f ? 1.0f : -1.0f;
  float a = -1.0f / (s + n.y);
  float b = n.x * n.z * a;
  b1 = make_float3(1.0f + s * n.x * n.x * a, -s * n.x, s * b);
  b2 = make_float3(b, -n.z, s + n.z * n.z * a);
}

__device__ __forceinline__ float hexPortalDist(float qx, float qy) {
  float rx = qx * 0.98480775f + qy * 0.17364818f;
  float ry = -qx * 0.17364818f + qy * 0.98480775f;
  float ax = fabsf(rx);
  float ay = fabsf(ry);
  return fmaxf(ax * 0.8660254f + ay * 0.5f, ay);
}

__device__ __forceinline__ uint32_t portalStartWorld(float3 ro) {
  return (ro.z < PORTAL_CENTER_Z && fabsf(ro.x - PORTAL_CENTER_X) < 3.0f && ro.y < 5.0f) ? 1u : 0u;
}

__device__ __forceinline__ void evalPortalCrossing(float3 ro, float3 rd, float& outT, float& outHd) {
  if (fabsf(rd.z) <= 1e-5f) { outT = -1.0f; outHd = 1e9f; return; }
  float tp = (PORTAL_CENTER_Z - ro.z) / rd.z;
  if (tp <= 0.002f) { outT = -1.0f; outHd = 1e9f; return; }
  outT = tp;
  outHd = hexPortalDist(ro.x + rd.x * tp - PORTAL_CENTER_X, ro.y + rd.y * tp - PORTAL_CENTER_Y);
}

__device__ __forceinline__ bool primVisibleInWorld(uint32_t packedMat, uint32_t targetWorld) {
  if ((packedMat & (MAT_PORTAL_RIM << 16u)) != 0u) return true;
  bool isWorldB = (packedMat & (MAT_WORLD_B << 16u)) != 0u;
  return isWorldB == (targetWorld == 1u);
}

__device__ __forceinline__ float4 evalPortalRimGlowCuda(float3 ro, float3 rd, float maxT, float tAnim, bool isNoirRift) {
  if (fabsf(rd.z) <= 1e-5f) return make_float4(0, 0, 0, 0);
  float tp = (PORTAL_CENTER_Z - ro.z) / rd.z;
  if (tp <= 0.02f || tp >= maxT) return make_float4(0, 0, 0, 0);
  float hx = ro.x + rd.x * tp - PORTAL_CENTER_X;
  float hy = ro.y + rd.y * tp - PORTAL_CENTER_Y;
  float hd = hexPortalDist(hx, hy);
  float bandDist = fabsf(hd - PORTAL_RADIUS);
  if (bandDist > 0.24f) return make_float4(0, 0, 0, 0);

  float ang = atan2f(hy, hx);
  float crackle = 0.72f + 0.28f * sinf(ang * 12.0f + tAnim * 4.5f) * cosf(ang * 7.0f - tAnim * 3.1f);
  float d0 = bandDist / 0.036f;
  float d1 = (hd - (PORTAL_RADIUS - 0.08f)) / 0.052f;
  float d2 = (hd - (PORTAL_RADIUS + 0.065f)) / 0.068f;
  float core = expf(-(d0 * d0)) * crackle;
  float innerArc = expf(-(d1 * d1)) * (hd <= PORTAL_RADIUS ? 1.0f : 0.0f);
  float outerSpark = expf(-(d2 * d2)) * clampf(sinf(ang * 20.0f - tAnim * 6.0f) * 0.5f + 0.5f, 0.0f, 1.0f);
  float3 coreTint = isNoirRift ? make3(0.98f, 0.98f, 1.0f) : make3(0.98f, 0.90f, 1.0f);
  float3 innerTint = isNoirRift ? make3(0.95f, 0.03f, 0.09f) : make3(0.06f, 0.95f, 1.0f);
  float3 outerTint = isNoirRift ? make3(0.95f, 0.60f, 0.14f) : make3(1.0f, 0.14f, 0.62f);
  float rimScale = isNoirRift ? 0.62f : 1.0f;
  float3 gRgb = mul3s(add3(
    add3(mul3s(coreTint, core * 1.45f), mul3s(innerTint, innerArc * 1.70f + core * 0.85f)),
    mul3s(outerTint, outerSpark * 1.85f + core * 0.75f)
  ), rimScale);
  float gA = clampf((core * 0.90f + innerArc * 0.52f + outerSpark * 0.48f) * (isNoirRift ? 0.78f : 1.0f), 0.0f, 0.95f);
  return make_float4(gRgb.x, gRgb.y, gRgb.z, gA);
}

__device__ __forceinline__ bool evalSurfaceGaussian(
  const Gaussian* __restrict__ gaussians,
  float3 ro, float3 rd, uint32_t primIdx, float maxValidT,
  bool isPortalScene, uint32_t startW, float portalT, float sharpP,
  float& outTRep, float& outAlpha
) {
  Gaussian g = gaussians[primIdx];
  if (isPortalScene && portalT < 0.0f && !primVisibleInWorld(g.packedMat, startW)) return false;

  float3 center = make_float3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 2.80f * maxS;
  if (proj + 3.01f * maxS < 0.001f || proj - rBound > maxValidT) return false;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return false;

  float3 invS = make_float3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make_float3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make_float3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);

  float a = dot3(dT, dT);
  if (a <= 1e-12f) return false;
  float b = dot3(oT, dT);
  float tStar = -b / a;
  if (tStar > maxValidT) return false;

  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 7.8f) return false;

  float baseGauss = expf(-0.5f * dPerp2);
  float superGauss = (fabsf(sharpP - 1.0f) > 0.01f) ? expf(-powf(fmaxf(1e-7f, 0.5f * dPerp2), sharpP)) : baseGauss;
  if (g.posOpacity.w * superGauss < 0.018f) return false;

  float maxHalfSpan = 3.01f * maxS;
  if (tStar - maxHalfSpan >= 0.001f) {
    if (isPortalScene && portalT > 0.0f) {
      uint32_t rayW = (tStar >= portalT) ? (1u - startW) : startW;
      if (!primVisibleInWorld(g.packedMat, rayW)) return false;
    }
    float ax = sqrtf(0.5f * (9.0f - dPerp2));
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float expNegAx2 = 0.0111089965f / fmaxf(baseGauss, 1e-6f);
    float F = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * expNegAx2;
    float alpha = fminf(0.99f, g.posOpacity.w * superGauss * F);
    if (alpha >= 0.018f) {
      outTRep = tStar;
      outAlpha = alpha;
      return true;
    }
    return false;
  }

  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan;
  float tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, 0.001f);
  if (tExit <= t0) return false;
  float tRep = clampf(tStar, t0, tExit);
  if (tRep > maxValidT) return false;
  if (isPortalScene && portalT > 0.0f) {
    uint32_t rayW = (tRep >= portalT) ? (1u - startW) : startW;
    if (!primVisibleInWorld(g.packedMat, rayW)) return false;
  }

  float F;
  if (tEnter >= 0.001f) {
    float ax = sqrtf(0.5f * (9.0f - dPerp2));
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float expNegAx2 = 0.0111089965f / fmaxf(baseGauss, 1e-6f);
    F = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * expNegAx2;
  } else {
    float k = sqrtf(0.5f * a);
    F = clampf(0.5f * (erfApprox(k * (tExit - tStar)) - erfApprox(k * (t0 - tStar))), 0.0f, 1.0f);
  }
  float alpha = fminf(0.99f, g.posOpacity.w * superGauss * F);
  if (alpha < 0.018f) return false;
  outTRep = tRep;
  outAlpha = alpha;
  return true;
}

__global__ void primaryKernel(
  const Uniforms u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  GBufferPixel* __restrict__ gbuf,
  uint32_t* __restrict__ stats
) {
  uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
  uint32_t width = u.renderParams.x;
  uint32_t height = u.renderParams.y;
  if (gx >= width || gy >= height) return;

  float px = static_cast<float>(gx) + 0.5f;
  float py = static_cast<float>(gy) + 0.5f;
  float jx = 0.0f, jy = 0.0f;
  if ((u.renderParams.w & OPT_ACCUMULATE) != 0u && u.renderParams.z > 0u) {
    jx = ign(static_cast<float>(gx), static_cast<float>(gy), u.renderParams.z) - 0.5f;
    jy = ign(static_cast<float>(gx) + 17.0f, static_cast<float>(gy) + 31.0f, u.renderParams.z) - 0.5f;
  }

  float ndcX = ((px + jx) / static_cast<float>(width)) * 2.0f - 1.0f;
  float ndcY = 1.0f - ((py + jy) / static_cast<float>(height)) * 2.0f;

  float3 ro = make3(u.camPos.x, u.camPos.y, u.camPos.z);
  float3 fwd = make3(u.camForward.x, u.camForward.y, u.camForward.z);
  float3 rgt = make3(u.camRight.x, u.camRight.y, u.camRight.z);
  float3 upv = make3(u.camUp.x, u.camUp.y, u.camUp.z);
  float3 rd = norm3(add3(fwd, add3(mul3s(rgt, ndcX * u.camForward.w * u.camRight.w), mul3s(upv, ndcY * u.camRight.w))));
  float3 invD = safeInvDir(rd);
  float3 negRoInvD = mul3(mul3s(ro, -1.0f), invD);

  bool isPortalScene = (u.styleFlags.z == 4u || u.styleFlags.z == 6u);
  uint32_t startW = isPortalScene ? portalStartWorld(ro) : 0u;
  float cT = -1.0f, cHd = 1e9f;
  if (isPortalScene) evalPortalCrossing(ro, rd, cT, cHd);
  float portalT = (isPortalScene && cT > 0.0f && cHd < PORTAL_RADIUS) ? cT : -1.0f;

  uint32_t nodeCount = u.renderParams2.w;
  uint32_t surfRoot = u.bvhRoots.x;
  uint32_t hitCount = 0u;
  float currentTMax = 1e20f;
  uint32_t bvhVisits = 0u, gTests = 0u;

  float hitsT[K_BUFFER];
  uint32_t hitsP[K_BUFFER];
  uint32_t stack[STACK_CAP];

  if (nodeCount > 0u && surfRoot != INVALID_NODE) {
    float3 rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot], 0.001f, currentTMax);
    bvhVisits += 1u;
    if (rootBox.x <= rootBox.y) {
      uint32_t sp = 0u;
      uint32_t curNode = surfRoot;
      bool needBoxTest = false;

      while (true) {
        BVHNode node = bvhNodes[curNode];
        bool nodeActive = true;
        if (needBoxTest) {
          float3 sb = intersectAABBFma(negRoInvD, invD, node, 0.001f, currentTMax);
          if (sb.x > sb.y) nodeActive = false;
        }
        if (nodeActive) {
          if (node.primCount > 0u) {
            uint32_t first = node.leftOrFirst;
            uint32_t end = first + node.primCount;
            for (uint32_t i = first; i < end; ++i) {
              gTests += 1u;
              float newT = 0.0f, evalAlpha = 0.0f;
              if (!evalSurfaceGaussian(gaussians, ro, rd, i, currentTMax, isPortalScene, startW, portalT, fmaxf(0.75f, u.indigoShadow.w), newT, evalAlpha)) continue;

              uint32_t uAlpha = static_cast<uint32_t>(clampf(evalAlpha * 255.0f + 0.5f, 0.0f, 255.0f));
              uint32_t packed = (i & 0x00ffffffu) | (uAlpha << 24u);
              uint32_t insertedIdx = 0u;
              bool accepted = false;

              if (hitCount < K_BUFFER) {
                uint32_t ins = hitCount;
                while (ins > 0u && (newT < hitsT[ins - 1u] || (newT == hitsT[ins - 1u] && i < (hitsP[ins - 1u] & 0x00ffffffu)))) {
                  hitsT[ins] = hitsT[ins - 1u];
                  hitsP[ins] = hitsP[ins - 1u];
                  ins--;
                }
                hitsT[ins] = newT;
                hitsP[ins] = packed;
                hitCount++;
                insertedIdx = ins;
                accepted = true;
              } else if (newT < hitsT[K_BUFFER - 1u] || (newT == hitsT[K_BUFFER - 1u] && i < (hitsP[K_BUFFER - 1u] & 0x00ffffffu))) {
                uint32_t ins = K_BUFFER - 1u;
                while (ins > 0u && (newT < hitsT[ins - 1u] || (newT == hitsT[ins - 1u] && i < (hitsP[ins - 1u] & 0x00ffffffu)))) {
                  hitsT[ins] = hitsT[ins - 1u];
                  hitsP[ins] = hitsP[ins - 1u];
                  ins--;
                }
                hitsT[ins] = newT;
                hitsP[ins] = packed;
                insertedIdx = ins;
                accepted = true;
              }

              if (accepted) {
                if (evalAlpha >= 0.96f) {
                  currentTMax = fminf(currentTMax, newT);
                  hitCount = min(hitCount, insertedIdx + 1u);
                } else if (evalAlpha >= 0.25f || hitCount == K_BUFFER) {
                  float tEst = 1.0f;
                  bool opaqueCut = false;
                  for (uint32_t m = 0u; m < hitCount; ++m) {
                    tEst *= (1.0f - static_cast<float>(hitsP[m] >> 24u) * (1.0f / 255.0f));
                    if (tEst < 0.04f) {
                      hitCount = m + 1u;
                      currentTMax = hitsT[m];
                      opaqueCut = true;
                      break;
                    }
                  }
                  if (!opaqueCut && hitCount == K_BUFFER) {
                    currentTMax = hitsT[K_BUFFER - 1u];
                  }
                }
              }
            }
          } else {
            uint32_t leftIdx = node.leftOrFirst;
            uint32_t rightIdx = leftIdx + 1u;
            float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], 0.001f, currentTMax);
            float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], 0.001f, currentTMax);
            bvhVisits += 2u;
            bool hitL = lb.x <= lb.y;
            bool hitR = rb.x <= rb.y;
            if (hitL && hitR) {
              bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
              if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
              curNode = leftCloser ? leftIdx : rightIdx;
              needBoxTest = false;
              continue;
            } else if (hitL) {
              curNode = leftIdx; needBoxTest = false; continue;
            } else if (hitR) {
              curNode = rightIdx; needBoxTest = false; continue;
            }
          }
        }
        if (sp == 0u) break;
        curNode = stack[--sp];
        needBoxTest = currentTMax < 1e19f;
      }
    }
  }

  float3 accumAlbedo = make3(0, 0, 0), accumNormal = make3(0, 0, 0), accumTangent = make3(0, 0, 0);
  float accumHitT = 0.0f, accumBias = 0.0f, surfT = 1.0f, domWeight = -1.0f;
  uint32_t domPrim = 0u, domPackedMat = 0u;

  for (uint32_t k = 0u; k < hitCount; ++k) {
    float hT = hitsT[k];
    uint32_t hP = hitsP[k];
    uint32_t primIdx = hP & 0x00ffffffu;
    float alpha = static_cast<float>(hP >> 24u) * (1.0f / 255.0f);

    Gaussian g = gaussians[primIdx];
    float3 r0, r1, r2, t1, nRaw;
    basisFromQuat(g.quat, r0, r1, r2);
    extractStrokeFrame(r0, r1, r2, g.scaleX, g.scaleY, g.scaleZ, t1, nRaw);
    float3 orientedN = dot3(nRaw, rd) > 0.0f ? mul3s(nRaw, -1.0f) : nRaw;
    float minS = fminf(g.scaleX, fminf(g.scaleY, g.scaleZ));
    float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
    float bias = fmaxf(0.026f, (4.0f * minS + 0.14f * maxS) * u.tuning.y);

    float w = surfT * alpha;
    accumAlbedo = add3(accumAlbedo, mul3s(make3(g.albedoEmissive.x, g.albedoEmissive.y, g.albedoEmissive.z), w));
    accumNormal = add3(accumNormal, mul3s(orientedN, w));
    accumTangent = add3(accumTangent, mul3s(t1, w));
    accumHitT += w * hT;
    accumBias += w * bias;

    if (w > domWeight) {
      domWeight = w; domPrim = primIdx; domPackedMat = g.packedMat;
    }
    surfT *= (1.0f - alpha);
    if (surfT < 0.03f) break;
  }

  uint32_t pixelIdx = gy * width + gx;
  float opaqueW = 1.0f - surfT;
  uint32_t costPacked = ((min(bvhVisits, 4095u) & 0xfffu) << 8u) | ((min(gTests, 4095u) & 0xfffu) << 20u);

  if (hitCount > 0u && opaqueW > 1e-4f) {
    float invW = 1.0f / opaqueW;
    float3 finalAlbedo = mul3s(accumAlbedo, invW);
    float3 normN = dot3(accumNormal, accumNormal) > 1e-12f ? norm3(accumNormal) : make3(0, 1, 0);
    float3 normT1 = dot3(accumTangent, accumTangent) > 1e-12f ? norm3(accumTangent) : make3(1, 0, 0);
    uint32_t biasU8 = static_cast<uint32_t>(clampf(accumBias * invW * 1000.0f + 0.5f, 0.0f, 255.0f));
    gbuf[pixelIdx] = {
      accumHitT * invW,
      packHalf2f(finalAlbedo.x, finalAlbedo.y),
      packHalf2f(finalAlbedo.z, surfT),
      packOct(normN),
      packOct(normT1),
      domPrim,
      domPackedMat,
      biasU8 | costPacked
    };
  } else {
    gbuf[pixelIdx] = { 1e20f, 0u, packHalf2f(0.0f, 1.0f), 0u, 0u, 0u, 0u, costPacked };
  }

  atomicAdd(&stats[0], 1u);
  atomicAdd(&stats[2], bvhVisits);
  atomicAdd(&stats[3], gTests);
}

__device__ __forceinline__ float evalSurfaceShadowAlpha(
  const Gaussian* __restrict__ gaussians,
  float3 ro, float3 rd, uint32_t primIdx, float tMinShadow, float maxT,
  bool isPortalScene, uint32_t surfWorld, float sharpP
) {
  Gaussian g = gaussians[primIdx];
  uint32_t flags = (g.packedMat >> 16u) & 0xffu;
  if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) return 0.0f;
  if (isPortalScene && !primVisibleInWorld(g.packedMat, surfWorld)) return 0.0f;

  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 2.80f * maxS;
  if (proj + 3.01f * maxS < tMinShadow || proj - 3.01f * maxS > maxT) return 0.0f;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return 0.0f;

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);

  float a = dot3(dT, dT);
  if (a <= 1e-12f) return 0.0f;
  float b = dot3(oT, dT);
  float tStar = -b / a;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 7.8f) return 0.0f;

  float baseGauss = expf(-0.5f * dPerp2);
  float superGauss = (fabsf(sharpP - 1.0f) > 0.01f) ? expf(-powf(fmaxf(1e-7f, 0.5f * dPerp2), sharpP)) : baseGauss;
  float maxHalfSpan = 3.01f * maxS;
  if (tStar - maxHalfSpan >= tMinShadow && tStar + maxHalfSpan <= maxT) {
    return fminf(0.99f, g.posOpacity.w * superGauss);
  }
  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan, tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, tMinShadow), t1 = fminf(tExit, maxT);
  if (t1 <= t0) return 0.0f;
  if (tEnter >= tMinShadow && tExit <= maxT) return fminf(0.99f, g.posOpacity.w * superGauss);
  float k = sqrtf(0.5f * a);
  float F = clampf(0.5f * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0f, 1.0f);
  return fminf(0.99f, g.posOpacity.w * superGauss * F);
}

__device__ __forceinline__ float evalVolShadowAlpha(
  const Gaussian* __restrict__ gaussians,
  float volDensityScale,
  float3 ro, float3 rd, uint32_t primIdx, float tMinShadow, float maxT,
  bool isPortalScene, uint32_t surfWorld
) {
  Gaussian g = gaussians[primIdx];
  if (((g.packedMat >> 16u) & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) return 0.0f;
  if (isPortalScene && !primVisibleInWorld(g.packedMat, surfWorld)) return 0.0f;
  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 3.0f * maxS;
  if (proj + rBound < tMinShadow || proj - rBound > maxT) return 0.0f;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return 0.0f;

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);
  float a = dot3(dT, dT);
  if (a <= 1e-12f) return 0.0f;
  float tStar = -dot3(oT, dT) / a;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 9.0f) return 0.0f;

  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan, tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, tMinShadow), t1 = fminf(tExit, maxT);
  if (t1 <= t0) return 0.0f;
  float F = (tEnter >= tMinShadow && tExit <= maxT)
    ? erfApprox(sqrtf(0.5f * (9.0f - dPerp2)))
    : clampf(0.5f * (erfApprox(sqrtf(0.5f * a) * (t1 - tStar)) - erfApprox(sqrtf(0.5f * a) * (t0 - tStar))), 0.0f, 1.0f);
  float tau = g.posOpacity.w * volDensityScale * expf(-0.5f * dPerp2) * sqrtf(6.283185307f / a) * F;
  return 1.0f - expf(-tau);
}

__device__ __forceinline__ bool traceShadowSubtree(
  uint32_t rootIdx, bool isVol, float volDensityScale,
  const Gaussian* __restrict__ gaussians, const BVHNode* __restrict__ bvhNodes,
  float3 ro, float3 rd, float3 invD, float3 negRoInvD,
  float tMinShadow, float maxT, uint32_t selfIdx,
  bool isPortalScene, uint32_t surfWorld, float sharpP,
  float& T, uint32_t& bvhVisits, uint32_t& gTests
) {
  if (rootIdx == INVALID_NODE) return false;
  float3 rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[rootIdx], tMinShadow, maxT);
  bvhVisits += 1u;
  if (rootBox.x > rootBox.y) return false;

  uint32_t sp = 0u, curNode = rootIdx;
  uint32_t stack[STACK_CAP];
  while (true) {
    BVHNode node = bvhNodes[curNode];
    if (node.primCount > 0u) {
      uint32_t first = node.leftOrFirst, end = first + node.primCount;
      for (uint32_t i = first; i < end; ++i) {
        if (i == selfIdx) continue;
        gTests += 1u;
        float a = isVol
          ? evalVolShadowAlpha(gaussians, volDensityScale, ro, rd, i, tMinShadow, maxT, isPortalScene, surfWorld)
          : evalSurfaceShadowAlpha(gaussians, ro, rd, i, tMinShadow, maxT, isPortalScene, surfWorld, sharpP);
        if (a > 0.005f) {
          T *= (1.0f - a);
          if (T < 0.02f) { T = 0.0f; return true; }
        }
      }
    } else {
      uint32_t leftIdx = node.leftOrFirst, rightIdx = leftIdx + 1u;
      float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], tMinShadow, maxT);
      float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], tMinShadow, maxT);
      bvhVisits += 2u;
      bool hitL = lb.x <= lb.y, hitR = rb.x <= rb.y;
      if (hitL && hitR) {
        bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
        if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
        curNode = leftCloser ? leftIdx : rightIdx;
        continue;
      } else if (hitL) { curNode = leftIdx; continue; }
      else if (hitR) { curNode = rightIdx; continue; }
    }
    if (sp == 0u) break;
    curNode = stack[--sp];
  }
  return false;
}

__device__ __forceinline__ float hatchAxisMask(float uCoord, float freq, float halfWidth, float aaWorld) {
  float ph = fractf(uCoord * freq);
  float d = fminf(ph, 1.0f - ph);
  float fw = fmaxf(0.025f, aaWorld * freq * 1.15f);
  float fade = 1.0f - smoothstepf(0.24f, 0.55f, fw);
  return (1.0f - smoothstepf(halfWidth - fw, halfWidth + fw, d)) * fade;
}

__device__ __forceinline__ float evalTriplanarHatch(float3 p, float3 triW, float freq, float halfWidth, float aaWorld, bool perp) {
  const float c = 0.819152f, s = 0.573576f;
  float uX = perp ? (p.y * s + p.z * c) : (p.y * c - p.z * s);
  float uY = perp ? (p.x * s + p.z * c) : (p.x * c - p.z * s);
  float uZ = perp ? (p.x * s + p.y * c) : (p.x * c - p.y * s);
  return triW.x * hatchAxisMask(uX, freq, halfWidth, aaWorld) +
         triW.y * hatchAxisMask(uY, freq, halfWidth, aaWorld) +
         triW.z * hatchAxisMask(uZ, freq, halfWidth, aaWorld);
}

__device__ __forceinline__ float hexDotMaskPlane(float u, float v, float freq, float radiusNorm, float aaWorld) {
  if (radiusNorm <= 0.01f) return 0.0f;
  float su = u * freq, sv = v * freq * 1.1547005f;
  float row = floorf(sv);
  float sx = su + (row - 2.0f * floorf(row * 0.5f)) * 0.5f;
  float dx = fractf(sx) - 0.5f;
  float dy = (fractf(sv) - 0.5f) * 0.8660254f;
  float d = sqrtf(dx * dx + dy * dy);
  float fw = fmaxf(0.03f, aaWorld * freq * 1.1f);
  float fade = 1.0f - smoothstepf(0.25f, 0.55f, fw);
  return (1.0f - smoothstepf(radiusNorm - fw, radiusNorm + fw, d)) * fade;
}

__device__ __forceinline__ float evalTriplanarBenDay(float3 p, float3 triW, float freq, float radiusNorm, float aaWorld) {
  return triW.x * hexDotMaskPlane(p.y, p.z, freq, radiusNorm, aaWorld) +
         triW.y * hexDotMaskPlane(p.x, p.z, freq, radiusNorm, aaWorld) +
         triW.z * hexDotMaskPlane(p.x, p.y, freq, radiusNorm, aaWorld);
}

struct ReflHitCuda {
  bool didHit;
  float hitT;
  float surfT;
  float3 albedo;
  float3 normal;
  uint32_t domPrim;
  uint32_t packedMat;
};

__device__ __forceinline__ float2 evalGaussianReflHitCuda(
  const Gaussian* __restrict__ gaussians,
  float3 ro, float3 rd, uint32_t primIdx, float tMinRay, float maxT,
  bool isPortalScene, uint32_t startW, float portalT, float sharpP
) {
  Gaussian g = gaussians[primIdx];
  uint32_t flags = (g.packedMat >> 16u) & 0xffu;
  if ((flags & MAT_VOLUMETRIC) != 0u) return make_float2(-1.0f, 0.0f);
  if ((flags & MAT_REFLECTIVE) != 0u && ro.y < 0.12f) return make_float2(-1.0f, 0.0f);
  if (isPortalScene && portalT < 0.0f && !primVisibleInWorld(g.packedMat, startW)) return make_float2(-1.0f, 0.0f);

  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 2.85f * maxS;
  if (proj + 3.01f * maxS < tMinRay || proj - 3.01f * maxS > maxT) return make_float2(-1.0f, 0.0f);
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return make_float2(-1.0f, 0.0f);

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);
  float a = dot3(dT, dT);
  if (a <= 1e-12f) return make_float2(-1.0f, 0.0f);
  float tStar = -dot3(oT, dT) / a;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 8.0f) return make_float2(-1.0f, 0.0f);

  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan, tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, tMinRay), t1 = fminf(tExit, maxT);
  if (t1 <= t0) return make_float2(-1.0f, 0.0f);
  float tRep = clampf(tStar, t0, t1);
  if (isPortalScene && portalT > 0.0f) {
    uint32_t rayW = (tRep >= portalT) ? (1u - startW) : startW;
    if (!primVisibleInWorld(g.packedMat, rayW)) return make_float2(-1.0f, 0.0f);
  }

  float F = 1.0f;
  if (tEnter < tMinRay || tExit > maxT) {
    float k = sqrtf(0.5f * a);
    F = clampf(0.5f * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0f, 1.0f);
  }
  float baseGauss = expf(-0.5f * dPerp2);
  float superGauss = (fabsf(sharpP - 1.0f) > 0.01f) ? expf(-powf(fmaxf(1e-7f, 0.5f * dPerp2), sharpP)) : baseGauss;
  float alpha = fminf(0.99f, g.posOpacity.w * superGauss * F);
  if (alpha < 0.015f) return make_float2(-1.0f, 0.0f);
  return make_float2(tRep, alpha);
}

__device__ __forceinline__ ReflHitCuda traceReflectionRayCuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  float3 ro, float3 rd, uint32_t nodeCount, bool isPortalScene,
  uint32_t& bvhVisits, uint32_t& gTests
) {
  ReflHitCuda res = {};
  res.didHit = false;
  res.hitT = 1e20f;
  res.surfT = 1.0f;
  res.normal = make3(0, 1, 0);

  uint32_t surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE) return res;

  uint32_t rStartW = isPortalScene ? portalStartWorld(ro) : 0u;
  float rCT = -1.0f, rCHd = 1e9f;
  if (isPortalScene) evalPortalCrossing(ro, rd, rCT, rCHd);
  float rPortalT = (isPortalScene && rCT > 0.0f && rCHd < PORTAL_RADIUS) ? rCT : -1.0f;

  float3 invD = safeInvDir(rd);
  float3 negRoInvD = mul3(mul3s(ro, -1.0f), invD);
  float tMinRay = 0.035f, tMaxRay = 40.0f;
  bool tMaxChanged = false;

  float3 rootBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot], tMinRay, tMaxRay);
  bvhVisits += 1u;
  if (rootBox.x > rootBox.y) return res;

  float kT[K_REFL];
  uint32_t kPrim[K_REFL];
  float kAlpha[K_REFL];
  for (uint32_t i = 0u; i < K_REFL; ++i) { kT[i] = 1e20f; kPrim[i] = 0u; kAlpha[i] = 0.0f; }
  uint32_t kCount = 0u, sp = 0u, curNode = surfRoot;
  uint32_t stack[STACK_CAP];
  bool needBoxTest = false;

  while (true) {
    BVHNode node = bvhNodes[curNode];
    bool nodeAlive = true;
    if (needBoxTest) {
      float3 sb = intersectAABBFma(negRoInvD, invD, node, tMinRay, tMaxRay);
      if (sb.x > sb.y) nodeAlive = false;
    }
    if (nodeAlive) {
      if (node.primCount > 0u) {
        uint32_t first = node.leftOrFirst, end = first + node.primCount;
        for (uint32_t i = first; i < end; ++i) {
          gTests += 1u;
          float2 h = evalGaussianReflHitCuda(gaussians, ro, rd, i, tMinRay, tMaxRay, isPortalScene, rStartW, rPortalT, fmaxf(0.75f, u.indigoShadow.w));
          if (h.x < 0.0f) continue;
          if (kCount < K_REFL) {
            uint32_t ins = kCount;
            while (ins > 0u && h.x < kT[ins - 1u]) {
              kT[ins] = kT[ins - 1u]; kPrim[ins] = kPrim[ins - 1u]; kAlpha[ins] = kAlpha[ins - 1u]; ins--;
            }
            kT[ins] = h.x; kPrim[ins] = i; kAlpha[ins] = h.y; kCount++;
            if (kCount == K_REFL) { tMaxRay = kT[K_REFL - 1u]; tMaxChanged = true; }
          } else if (h.x < kT[K_REFL - 1u]) {
            uint32_t ins = K_REFL - 1u;
            while (ins > 0u && h.x < kT[ins - 1u]) {
              kT[ins] = kT[ins - 1u]; kPrim[ins] = kPrim[ins - 1u]; kAlpha[ins] = kAlpha[ins - 1u]; ins--;
            }
            kT[ins] = h.x; kPrim[ins] = i; kAlpha[ins] = h.y;
            tMaxRay = kT[K_REFL - 1u]; tMaxChanged = true;
          }
        }
      } else {
        uint32_t leftIdx = node.leftOrFirst, rightIdx = leftIdx + 1u;
        float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], tMinRay, tMaxRay);
        float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], tMinRay, tMaxRay);
        bvhVisits += 2u;
        bool hitL = lb.x <= lb.y, hitR = rb.x <= rb.y;
        if (hitL && hitR) {
          bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
          if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
          curNode = leftCloser ? leftIdx : rightIdx; needBoxTest = false; continue;
        } else if (hitL) { curNode = leftIdx; needBoxTest = false; continue; }
        else if (hitR) { curNode = rightIdx; needBoxTest = false; continue; }
      }
    }
    if (sp == 0u) break;
    curNode = stack[--sp]; needBoxTest = tMaxChanged;
  }

  if (kCount == 0u) return res;
  float T = 1.0f, blendT = 0.0f, maxW = -1.0f;
  float3 blendAlb = make3(0, 0, 0), blendN = make3(0, 0, 0);
  uint32_t domP = kPrim[0];

  for (uint32_t k = 0u; k < kCount; ++k) {
    uint32_t pIdx = kPrim[k];
    float alpha = kAlpha[k], w = T * alpha;
    Gaussian g = gaussians[pIdx];
    float3 r0, r1, r2;
    basisFromQuat(g.quat, r0, r1, r2);
    float3 gN = r2;
    if (dot3(gN, rd) > 0.0f) gN = mul3s(gN, -1.0f);
    blendAlb = add3(blendAlb, mul3s(make3(g.albedoEmissive.x, g.albedoEmissive.y, g.albedoEmissive.z), w));
    blendN = add3(blendN, mul3s(gN, w));
    blendT += w * kT[k];
    if (w > maxW) { maxW = w; domP = pIdx; }
    T *= (1.0f - alpha);
    if (T < 0.025f) break;
  }

  float cov = fmaxf(1e-4f, 1.0f - T);
  res.didHit = true;
  res.hitT = blendT / cov;
  res.surfT = T;
  res.albedo = mul3s(blendAlb, 1.0f / cov);
  res.normal = norm3(blendN);
  res.domPrim = domP;
  res.packedMat = gaussians[domP].packedMat;
  return res;
}

struct PortalBeamCuda {
  float vis;
  float aperture;
  float edgeGlow;
  float ndotl;
  float spec;
  float beamDist;
};

__device__ __forceinline__ float evalCrossPortalShadowAlphaCuda(
  const Gaussian* __restrict__ gaussians,
  float3 ro, float3 rd, uint32_t primIdx, float tMinShadow, float maxT, float tpCross, float sharpP
) {
  Gaussian g = gaussians[primIdx];
  uint32_t flags = (g.packedMat >> 16u) & 0xffu;
  if ((flags & (MAT_NO_SHADOW_CAST | MAT_PORTAL_RIM)) != 0u) return 0.0f;

  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 2.80f * maxS;
  if (proj + 3.01f * maxS < tMinShadow || proj - 3.01f * maxS > maxT) return 0.0f;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return 0.0f;

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);
  float a = dot3(dT, dT);
  if (a <= 1e-12f) return 0.0f;
  float tStar = -dot3(oT, dT) / a;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 7.8f) return 0.0f;

  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan, tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, tMinShadow), t1 = fminf(tExit, maxT);
  if (t1 <= t0) return 0.0f;
  float tRep = clampf(tStar, t0, t1);
  uint32_t reqW = (tRep >= tpCross) ? 1u : 0u;
  if (!primVisibleInWorld(g.packedMat, reqW)) return 0.0f;

  float baseGauss = expf(-0.5f * dPerp2);
  float superGauss = (fabsf(sharpP - 1.0f) > 0.01f) ? expf(-powf(fmaxf(1e-7f, 0.5f * dPerp2), sharpP)) : baseGauss;
  if (tEnter >= tMinShadow && tExit <= maxT) return fminf(0.99f, g.posOpacity.w * superGauss);
  float k = sqrtf(0.5f * a);
  float F = clampf(0.5f * (erfApprox(k * (t1 - tStar)) - erfApprox(k * (t0 - tStar))), 0.0f, 1.0f);
  return fminf(0.99f, g.posOpacity.w * superGauss * F);
}

__device__ __forceinline__ float traceCrossPortalShadowCuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  float3 ro, float3 rd, float maxT, float tpCross, uint32_t selfIdx, uint32_t nodeCount,
  uint32_t& bvhVisits, uint32_t& gTests
) {
  uint32_t surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE || maxT <= 0.025f) return 1.0f;
  float tMinShadow = 0.02f;
  float3 invD = safeInvDir(rd);
  float3 negRoInvD = mul3(mul3s(ro, -1.0f), invD);
  float3 rBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot], tMinShadow, maxT);
  bvhVisits += 1u;
  if (rBox.x > rBox.y) return 1.0f;

  float T = 1.0f;
  float sharpP = fmaxf(0.75f, u.indigoShadow.w);
  uint32_t sp = 0u, curNode = surfRoot;
  uint32_t stack[STACK_CAP];
  while (true) {
    BVHNode node = bvhNodes[curNode];
    if (node.primCount > 0u) {
      uint32_t first = node.leftOrFirst, end = first + node.primCount;
      for (uint32_t i = first; i < end; ++i) {
        if (i == selfIdx) continue;
        gTests += 1u;
        float a = evalCrossPortalShadowAlphaCuda(gaussians, ro, rd, i, tMinShadow, maxT, tpCross, sharpP);
        if (a > 0.005f) {
          T *= (1.0f - a);
          if (T < 0.02f) return 0.0f;
        }
      }
    } else {
      uint32_t leftIdx = node.leftOrFirst, rightIdx = leftIdx + 1u;
      float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], tMinShadow, maxT);
      float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], tMinShadow, maxT);
      bvhVisits += 2u;
      bool hitL = lb.x <= lb.y, hitR = rb.x <= rb.y;
      if (hitL && hitR) {
        bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
        if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
        curNode = leftCloser ? leftIdx : rightIdx; continue;
      } else if (hitL) { curNode = leftIdx; continue; }
      else if (hitR) { curNode = rightIdx; continue; }
    }
    if (sp == 0u) break;
    curNode = stack[--sp];
  }
  return T;
}

__device__ __forceinline__ PortalBeamCuda evalCrossPortalBeamCuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  float3 p, float3 n, float3 rdCam, float shadowBias, uint32_t selfIdx, uint32_t packedMat,
  float pxX, float pxY, uint32_t nodeCount, uint32_t hitWorld,
  uint32_t& sRays, uint32_t& bvhVisits, uint32_t& gTests
) {
  PortalBeamCuda b = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f};
  bool isPortal = (u.styleFlags.z == 4u || u.styleFlags.z == 6u);
  uint32_t portalFilter = (u.styleFlags.y >> 22u) & 7u;
  if (!isPortal || hitWorld != 0u || portalFilter >= 4u || p.z <= PORTAL_CENTER_Z + 0.02f) return b;

  float3 portalLightPos = (u.styleFlags.z == 6u) ? make3(-0.85f, 3.30f, -3.45f) : make3(-0.25f, 2.85f, -3.45f);
  float3 toLB = sub3(portalLightPos, p);
  float distB = sqrtf(dot3(toLB, toLB));
  float3 dirB = mul3s(toLB, 1.0f / fmaxf(distB, 1e-6f));
  if (dirB.z >= -0.02f || dot3(n, dirB) <= -0.04f) return b;

  float tp = (PORTAL_CENTER_Z - p.z) / dirB.z;
  if (tp <= 0.02f || tp >= distB) return b;

  float hd = hexPortalDist(p.x + dirB.x * tp - PORTAL_CENTER_X, p.y + dirB.y * tp - PORTAL_CENTER_Y);
  if (hd >= PORTAL_RADIUS + 0.08f) return b;

  float nDot = fmaxf(dot3(n, dirB), 0.0f);
  b.aperture = 1.0f - smoothstepf(PORTAL_RADIUS - 0.055f, PORTAL_RADIUS + 0.015f, hd);
  float ed = clampf((hd - PORTAL_RADIUS) / 0.040f, -6.0f, 6.0f);
  b.edgeGlow = expf(-(ed * ed)) * smoothstepf(-0.02f, 0.16f, dot3(n, dirB));
  b.ndotl = nDot;
  b.beamDist = distB;

  float roughness = clampf(static_cast<float>(packedMat & 0xffu) / 255.0f, 0.04f, 1.0f);
  float3 hB = norm3(sub3(dirB, rdCam));
  b.spec = powf(fmaxf(dot3(n, hB), 0.0f), mixf(110.0f, 12.0f, roughness)) * 2.1f * nDot;

  if (b.aperture > 0.002f && nDot > 0.001f) {
    float pVis = 1.0f;
    if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
      float3 bU, bV;
      makeUpperHemisphereONB(dirB, bU, bV);
      float ang = ign(pxX + 29.0f, pxY + 53.0f, u.renderParams.z) * 6.2831853f;
      float3 targetLB = add3(portalLightPos, mul3s(add3(mul3s(bU, cosf(ang)), mul3s(bV, sinf(ang))), 0.032f));
      float3 sOrig = add3(p, mul3s(n, shadowBias));
      float3 delta = sub3(targetLB, sOrig);
      float sDist = sqrtf(dot3(delta, delta));
      float3 sDir = mul3s(delta, 1.0f / fmaxf(sDist, 1e-6f));
      if (dot3(n, sDir) > 0.0f && sDir.z < -0.01f) {
        float tpShadow = (PORTAL_CENTER_Z - sOrig.z) / sDir.z;
        sRays += 1u;
        pVis = traceCrossPortalShadowCuda(u, gaussians, bvhNodes, sOrig, sDir, fmaxf(0.03f, sDist - 0.12f), tpShadow, selfIdx, nodeCount, bvhVisits, gTests);
      } else {
        pVis = 0.0f;
      }
    }
    b.vis = pVis;
  }
  return b;
}

__device__ __forceinline__ float evalAreaShadowSetCuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  float3 hitPos, float3 n, float shadowBias, uint32_t selfPrim,
  float pxX, float pxY, uint32_t shadowSamples, uint32_t nodeCount,
  bool isPortalScene, uint32_t surfWorld,
  uint32_t& sRays, uint32_t& bvhVisits, uint32_t& gTests
) {
  float3 lCenter = make3(u.lightPos.x, u.lightPos.y, u.lightPos.z);
  float lRadius = fmaxf(0.005f, u.lightPos.w);
  uint32_t vibeB = (u.styleFlags.y >> 19u) & 7u;
  if (isPortalScene && surfWorld == 1u) {
    float3 dB = (u.styleFlags.z == 6u || vibeB == 2u) ? norm3(make3(-0.32f, 0.80f, 0.50f)) : norm3(make3(0.45f, 0.78f, 0.42f));
    lCenter = add3(hitPos, mul3s(dB, 12.0f));
    lRadius = 0.55f;
  } else if (u.styleFlags.z == 5u) {
    lCenter = add3(hitPos, mul3s(norm3(make3(0.32f, 0.84f, -0.44f)), 16.0f));
    lRadius = 0.75f;
  }
  float3 toL = sub3(lCenter, hitPos);
  float3 cDir = mul3s(toL, rsqrtf(fmaxf(1e-12f, dot3(toL, toL))));
  if (dot3(n, cDir) <= -0.05f) return 0.0f;

  float3 dU, dV;
  makeUpperHemisphereONB(cDir, dU, dV);
  float3 sOrigin = add3(hitPos, mul3s(n, shadowBias));
  uint32_t sc = min(max(shadowSamples, 1u), 8u);
  float baseAngle = ign(pxX, pxY, u.renderParams.z) * 6.2831853f;
  float visSum = 0.0f;

  for (uint32_t s = 0u; s < sc; ++s) {
    float offX = 0.0f, offY = 0.0f;
    if (sc > 1u || lRadius > 0.01f) {
      float ang = baseAngle + static_cast<float>(s) * 2.39996323f;
      float rf = sqrtf((static_cast<float>(s) + 0.5f) / static_cast<float>(sc));
      offX = cosf(ang) * rf * lRadius;
      offY = sinf(ang) * rf * lRadius;
    }
    float3 targetPos = add3(lCenter, add3(mul3s(dU, offX), mul3s(dV, offY)));
    float3 delta = sub3(targetPos, sOrigin);
    float dist = sqrtf(dot3(delta, delta));
    float3 srd = mul3s(delta, 1.0f / fmaxf(dist, 1e-6f));
    if (dot3(n, srd) <= 0.0f) continue;
    sRays += 1u;
    float maxTrace = fmaxf(0.03f, dist - lRadius * 0.25f);
    if (nodeCount > 0u && maxTrace > 0.025f) {
      float3 sinv = safeInvDir(srd);
      float3 sneg = mul3(mul3s(sOrigin, -1.0f), sinv);
      float T = 1.0f;
      float sharpP = fmaxf(0.75f, u.indigoShadow.w);
      bool occ = traceShadowSubtree(u.bvhRoots.x, false, u.tuning.z, gaussians, bvhNodes, sOrigin, srd, sinv, sneg, 0.02f, maxTrace, selfPrim, isPortalScene, surfWorld, sharpP, T, bvhVisits, gTests);
      if (!occ && T >= 0.02f && (u.renderParams.w & OPT_VOLUMETRIC) != 0u && u.bvhRoots.y != INVALID_NODE) {
        traceShadowSubtree(u.bvhRoots.y, true, u.tuning.z, gaussians, bvhNodes, sOrigin, srd, sinv, sneg, 0.02f, maxTrace, selfPrim, isPortalScene, surfWorld, sharpP, T, bvhVisits, gTests);
      }
      visSum += T;
    } else {
      visSum += 1.0f;
    }
  }
  return visSum / static_cast<float>(sc);
}

__device__ __forceinline__ float evalGaussianGIRayCuda(
  const Gaussian* __restrict__ gaussians,
  float3 ro, float3 rd, uint32_t primIdx, float tMinRay, float maxT,
  bool isPortalScene, uint32_t surfWorld
) {
  Gaussian g = gaussians[primIdx];
  uint32_t flags = (g.packedMat >> 16u) & 0xffu;
  if ((flags & MAT_VOLUMETRIC) != 0u || g.posOpacity.w < 0.20f) return -1.0f;
  if (isPortalScene && !primVisibleInWorld(g.packedMat, surfWorld)) return -1.0f;
  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 2.65f * maxS;
  if (proj + rBound < tMinRay || proj - rBound > maxT) return -1.0f;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return -1.0f;

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);
  float a = dot3(dT, dT);
  if (a <= 1e-12f) return -1.0f;
  float tStar = -dot3(oT, dT) / a;
  if (tStar < tMinRay || tStar > maxT) return -1.0f;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  if (dot3(qPerp, qPerp) >= 6.8f) return -1.0f;
  return tStar;
}

__device__ __forceinline__ float3 traceBounceGICuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  float3 ro, float3 rd, uint32_t nodeCount, bool isPortalScene, uint32_t surfWorld,
  uint32_t& bvhVisits, uint32_t& gTests
) {
  uint32_t surfRoot = u.bvhRoots.x;
  if (nodeCount == 0u || surfRoot == INVALID_NODE) return make3(0.02f, 0.03f, 0.06f);
  float3 invD = safeInvDir(rd);
  float3 negRoInvD = mul3(mul3s(ro, -1.0f), invD);
  float tMinRay = 0.04f, bestT = 7.5f;
  uint32_t bestPrim = 0xffffffffu;
  bool bestTChanged = false;

  float3 rBox = intersectAABBFma(negRoInvD, invD, bvhNodes[surfRoot], tMinRay, bestT);
  bvhVisits += 1u;
  if (rBox.x > rBox.y) return make3(0.02f, 0.03f, 0.06f);

  uint32_t sp = 0u, curNode = surfRoot;
  uint32_t stack[STACK_CAP];
  bool needBoxTest = false;
  while (true) {
    BVHNode node = bvhNodes[curNode];
    bool nodeAlive = true;
    if (needBoxTest) {
      float3 sb = intersectAABBFma(negRoInvD, invD, node, tMinRay, bestT);
      if (sb.x > sb.y) nodeAlive = false;
    }
    if (nodeAlive) {
      if (node.primCount > 0u) {
        uint32_t first = node.leftOrFirst, end = first + node.primCount;
        for (uint32_t i = first; i < end; ++i) {
          gTests += 1u;
          float ht = evalGaussianGIRayCuda(gaussians, ro, rd, i, tMinRay, bestT, isPortalScene, surfWorld);
          if (ht > 0.0f && ht < bestT) {
            bestT = ht; bestPrim = i; bestTChanged = true;
          }
        }
      } else {
        uint32_t leftIdx = node.leftOrFirst, rightIdx = leftIdx + 1u;
        float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], tMinRay, bestT);
        float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], tMinRay, bestT);
        bvhVisits += 2u;
        bool hitL = lb.x <= lb.y, hitR = rb.x <= rb.y;
        if (hitL && hitR) {
          bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
          if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
          curNode = leftCloser ? leftIdx : rightIdx; needBoxTest = false; continue;
        } else if (hitL) { curNode = leftIdx; needBoxTest = false; continue; }
        else if (hitR) { curNode = rightIdx; needBoxTest = false; continue; }
      }
    }
    if (sp == 0u) break;
    curNode = stack[--sp]; needBoxTest = bestTChanged;
  }

  if (bestPrim == 0xffffffffu) return make3(0.025f, 0.035f, 0.075f);
  Gaussian g = gaussians[bestPrim];
  uint32_t gFlags = (g.packedMat >> 16u) & 0xffu;
  float3 gAlb = make3(g.albedoEmissive.x, g.albedoEmissive.y, g.albedoEmissive.z);
  if ((gFlags & MAT_EMISSIVE) != 0u) {
    return mul3s(gAlb, g.albedoEmissive.w * (1.25f / (1.0f + 0.14f * bestT * bestT)));
  }
  float3 bp = add3(ro, mul3s(rd, bestT));
  float3 lDir = (u.styleFlags.z == 5u) ? norm3(make3(0.32f, 0.84f, -0.44f)) : norm3(sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), bp));
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 gN = r2;
  if (dot3(gN, rd) > 0.0f) gN = mul3s(gN, -1.0f);
  float ndl = fmaxf(dot3(gN, lDir), 0.0f);
  return mul3(gAlb, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), (0.20f + 0.65f * ndl) * (0.85f / (1.0f + 0.22f * bestT * bestT))));
}

__device__ __forceinline__ float3 evalSkyAndOrbCuda(const Uniforms& u, float3 ro, float3 rd, float rHitT) {
  if (u.styleFlags.z == 4u || u.styleFlags.z == 6u) {
    uint32_t vibeA = (u.styleFlags.y >> 16u) & 7u;
    uint32_t vibeB = (u.styleFlags.y >> 19u) & 7u;
    uint32_t sW = portalStartWorld(ro);
    float ct = -1.0f, chd = 1e9f;
    evalPortalCrossing(ro, rd, ct, chd);
    uint32_t skyW = (ct > 0.0f && chd < PORTAL_RADIUS) ? (1u - sW) : sW;
    if (skyW == 1u) {
      if (vibeB == 2u) {
        float3 sky = mix3(make3(0.15f, 0.16f, 0.20f), make3(0.014f, 0.016f, 0.024f), powf(clampf(rd.y, 0.0f, 1.0f), 0.68f));
        float3 moonD = norm3(make3(-0.24f, 0.38f, -0.89f));
        float mc = dot3(rd, moonD);
        float mDisc = smoothstepf(0.990f, 0.995f, mc);
        sky = add3(sky, mul3s(make3(1.55f, 1.58f, 1.66f), mDisc));
        sky = add3(sky, mul3s(make3(0.65f, 0.68f, 0.76f), 0.18f * powf(fmaxf(mc, 0.0f), 14.0f)));
        sky = add3(sky, mul3s(make3(0.85f, 0.07f, 0.14f), 0.14f * powf(fmaxf(dot3(rd, norm3(make3(0.26f, 0.08f, -0.96f))), 0.0f), 8.0f)));
        if (rHitT >= 1e19f && rd.y > -0.05f && rd.y < 0.34f) {
          float cx = fractf(rd.x * 36.0f) - 0.5f, cy = fractf(rd.y * 36.0f) - 0.5f;
          float band = smoothstepf(0.34f, 0.04f, fabsf(rd.y - 0.10f));
          if (sqrtf(cx * cx + cy * cy) < 0.24f * band) sky = mul3s(sky, 1.0f - 0.35f * band);
        }
        return sky;
      }
      if (vibeB == 1u) {
        float3 sky = mix3(make3(0.065f, 0.165f, 0.185f), make3(0.012f, 0.032f, 0.045f), powf(clampf(rd.y, 0.0f, 1.0f), 0.68f));
        return add3(sky, mul3s(make3(1.0f, 0.72f, 0.34f), 0.28f * powf(fmaxf(dot3(rd, norm3(make3(-0.24f, 0.38f, -0.89f))), 0.0f), 10.0f)));
      }
      float3 sky = mix3(make3(0.55f, 0.10f, 0.42f), make3(0.04f, 0.06f, 0.22f), powf(clampf(rd.y, 0.0f, 1.0f), 0.65f));
      sky = add3(sky, mul3s(make3(0.08f, 0.92f, 1.0f), 0.28f * powf(fmaxf(dot3(rd, norm3(make3(-0.3f, 0.18f, -0.92f))), 0.0f), 6.0f)));
      sky = add3(sky, mul3s(make3(1.0f, 0.76f, 0.34f), 0.22f * powf(fmaxf(dot3(rd, norm3(make3(0.45f, 0.78f, 0.42f))), 0.0f), 14.0f)));
      if (rHitT >= 1e19f && rd.y > -0.05f && rd.y < 0.38f) {
        float cx = fractf(rd.x * 36.0f) - 0.5f, cy = fractf(rd.y * 36.0f) - 0.5f;
        float band = smoothstepf(0.38f, 0.04f, fabsf(rd.y - 0.10f));
        if (sqrtf(cx * cx + cy * cy) < 0.24f * band) {
          sky = add3(sky, mul3s(make3(0.18f, 0.04f, 0.22f), band));
        }
      }
      return sky;
    }
    if (vibeA == 2u) {
      return mix3(make3(0.08f, 0.085f, 0.095f), make3(0.014f, 0.015f, 0.022f), powf(clampf(rd.y, 0.0f, 1.0f), 0.72f));
    }
    float3 sky = mix3(make3(0.024f, 0.065f, 0.085f), make3(0.006f, 0.016f, 0.028f), powf(clampf(rd.y, 0.0f, 1.0f), 0.75f));
    float3 toSun = norm3(sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), make3(u.camPos.x, u.camPos.y, u.camPos.z)));
    return add3(sky, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 0.09f * powf(fmaxf(dot3(rd, toSun), 0.0f), 16.0f)));
  }

  if (u.styleFlags.z != 3u && u.styleFlags.z != 5u && (u.renderParams.w & OPT_SHOW_LIGHT) != 0u) {
    float lRad = fmaxf(0.03f, u.lightPos.w);
    float3 oc = sub3(ro, make3(u.lightPos.x, u.lightPos.y, u.lightPos.z));
    float lb = dot3(oc, rd), lc = dot3(oc, oc) - lRad * lRad;
    float lDisc = lb * lb - lc;
    if (lDisc > 0.0f) {
      float tOrb = -lb - sqrtf(lDisc);
      if (tOrb > 0.01f && tOrb < rHitT) {
        return mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), fmaxf(1.8f, u.lightColor.w * 0.9f));
      }
    }
  }
  uint32_t vibeId = (u.styleFlags.y >> 16u) & 7u;
  if (vibeId == 3u) {
    float3 sky = mix3(make3(0.11f, 0.13f, 0.24f), make3(0.035f, 0.045f, 0.115f), powf(clampf(rd.y, 0.0f, 1.0f), 0.72f));
    float3 toSun = norm3(sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), make3(u.camPos.x, u.camPos.y, u.camPos.z)));
    return add3(sky, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 0.08f * powf(fmaxf(dot3(rd, toSun), 0.0f), 12.0f)));
  }
  if (vibeId == 2u) {
    return mix3(make3(0.09f, 0.095f, 0.11f), make3(0.015f, 0.016f, 0.022f), powf(clampf(rd.y, 0.0f, 1.0f), 0.72f));
  }
  if (u.styleFlags.z == 3u) {
    float3 sky = mix3(make3(0.015f, 0.018f, 0.042f), make3(0.004f, 0.006f, 0.015f), powf(clampf(rd.y, 0.0f, 1.0f), 0.75f));
    float3 toSun = norm3(sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), make3(u.camPos.x, u.camPos.y, u.camPos.z)));
    return add3(sky, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 0.07f * powf(fmaxf(dot3(rd, toSun), 0.0f), 18.0f)));
  }
  if (u.styleFlags.z == 5u) {
    float3 sky = mix3(make3(0.34f, 0.22f, 0.20f), make3(0.055f, 0.095f, 0.22f), powf(clampf(rd.y, 0.0f, 1.0f), 0.70f));
    if (rd.y < 0.0f) {
      sky = mix3(make3(0.34f, 0.22f, 0.20f), make3(0.035f, 0.032f, 0.055f), clampf(-rd.y * 2.5f, 0.0f, 1.0f));
    }
    float3 sunD = norm3(make3(0.32f, 0.84f, -0.44f));
    return add3(sky, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 0.28f * powf(fmaxf(dot3(rd, sunD), 0.0f), 14.0f)));
  }
  bool isAlley = u.styleFlags.z == 0u;
  float3 horizon = vibeId == 1u ? make3(0.045f, 0.092f, 0.125f) : (isAlley ? make3(0.055f, 0.052f, 0.145f) : (u.styleFlags.z == 2u ? make3(0.055f, 0.068f, 0.145f) : make3(0.075f, 0.105f, 0.185f)));
  float3 zenith = vibeId == 1u ? make3(0.010f, 0.024f, 0.042f) : (isAlley ? make3(0.012f, 0.014f, 0.052f) : (u.styleFlags.z == 2u ? make3(0.014f, 0.018f, 0.052f) : make3(0.018f, 0.028f, 0.068f)));
  float3 sky = mix3(horizon, zenith, powf(clampf(rd.y, 0.0f, 1.0f), 0.72f));
  if (rd.y < 0.0f) {
    float3 gnd = (u.styleFlags.z == 0u || u.styleFlags.z == 2u) ? make3(0.020f, 0.018f, 0.045f) : make3(0.025f, 0.028f, 0.042f);
    sky = mix3(horizon, gnd, clampf(-rd.y * 2.5f, 0.0f, 1.0f));
  }
  float3 toSun = norm3(sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), make3(u.camPos.x, u.camPos.y, u.camPos.z)));
  return add3(sky, mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 0.16f * powf(fmaxf(dot3(rd, toSun), 0.0f), 16.0f)));
}

__device__ __forceinline__ float3 shadeSurfaceResolvedCuda(
  const Uniforms& u,
  const Gaussian* __restrict__ gaussians,
  float3 hitPos, float3 rd, float3 n, float3 albedo,
  uint32_t packedMat, uint32_t domPrim, float vis, float footprintDist,
  uint32_t gx, uint32_t gy, uint32_t height, uint32_t effMode, float3 giBounce,
  PortalBeamCuda beam
) {
  float roughness = clampf(static_cast<float>(packedMat & 0xffu) / 255.0f, 0.04f, 1.0f);
  float metallic = static_cast<float>((packedMat >> 8u) & 0xffu) / 255.0f;
  uint32_t mFlags = (packedMat >> 16u) & 0xffu;
  float strokeSeed = static_cast<float>((packedMat >> 24u) & 0xffu) / 255.0f;
  bool isEmissive = (mFlags & MAT_EMISSIVE) != 0u;
  bool isPortal = (u.styleFlags.z == 4u || u.styleFlags.z == 6u);
  bool isWorldB = isPortal && (mFlags & MAT_WORLD_B) != 0u;
  uint32_t vibeA = (u.styleFlags.y >> 16u) & 7u;
  uint32_t vibeB = (u.styleFlags.y >> 19u) & 7u;
  uint32_t portalFilter = (u.styleFlags.y >> 22u) & 7u;

  float3 lDir, lIrrad;
  if (isWorldB) {
    if (u.styleFlags.z == 6u || vibeB == 2u) {
      lDir = norm3(make3(-0.32f, 0.80f, 0.50f));
      lIrrad = make3(0.96f * 3.0f, 0.98f * 3.0f, 1.05f * 3.0f);
    } else {
      lDir = norm3(make3(0.45f, 0.78f, 0.42f));
      lIrrad = make3(3.1f, 3.1f * 0.86f, 3.1f * 0.62f);
    }
  } else if (u.styleFlags.z == 5u) {
    lDir = norm3(make3(0.32f, 0.84f, -0.44f));
    lIrrad = mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), u.lightColor.w * 0.85f);
  } else {
    float3 lVec = sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), hitPos);
    float d2 = fmaxf(1.0f, dot3(lVec, lVec));
    lDir = norm3(lVec);
    float atten = u.lightColor.w / (1.0f + 0.032f * d2);
    lIrrad = mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), atten);
  }

  float3 v = mul3s(rd, -1.0f);
  float ndotl = fmaxf(dot3(n, lDir), 0.0f);
  float ndotv = fmaxf(dot3(n, v), 0.001f);
  float3 h = norm3(add3(lDir, v));
  float ndoth = fmaxf(dot3(n, h), 0.0f), vdoth = fmaxf(dot3(v, h), 0.0f);
  float3 f0 = mix3(make3(0.04f, 0.04f, 0.04f), albedo, metallic);
  float pow5 = powf(fmaxf(0.0f, 1.0f - vdoth), 5.0f);
  float3 fresnel = make3(f0.x + (1.0f - f0.x) * pow5, f0.y + (1.0f - f0.y) * pow5, f0.z + (1.0f - f0.z) * pow5);
  float shininess = mixf(220.0f, 6.0f, roughness * roughness);
  float specScalar = ((shininess + 8.0f) / 25.13274f) * powf(ndoth, shininess) * ndotl;
  float3 spec = mul3s(fresnel, specScalar);
  float3 direct = mul3(add3(mul3s(albedo, (1.0f - metallic) * ndotl), spec), mul3s(lIrrad, vis));

  float3 neon1Col = make3(0, 0, 0), neon2Col = make3(0, 0, 0);
  float specN1 = 0.0f, specN2 = 0.0f;
  if (isWorldB) {
    if (u.styleFlags.z == 6u) {
      float3 toN1 = sub3(make3(0.96f, 1.88f, -3.38f), hitPos);
      float d1Sq = fmaxf(0.35f, dot3(toN1, toN1));
      float3 n1Dir = norm3(toN1);
      float n1Att = 2.4f / (1.0f + 0.24f * d1Sq);
      float n1Ndot = fmaxf(dot3(n, n1Dir), 0.0f);
      float3 h1 = norm3(add3(n1Dir, v));
      specN1 = powf(fmaxf(dot3(n, h1), 0.0f), mixf(64.0f, 8.0f, roughness)) * n1Att;
      neon1Col = mul3(mul3s(make3(1.0f, 0.08f, 0.14f), n1Att * n1Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));

      float3 toN2 = sub3(make3(-1.15f, 2.35f, -3.45f), hitPos);
      float d2Sq = fmaxf(0.35f, dot3(toN2, toN2));
      float3 n2Dir = norm3(toN2);
      float n2Att = 1.45f / (1.0f + 0.22f * d2Sq);
      float n2Ndot = fmaxf(dot3(n, n2Dir), 0.0f);
      float3 h2 = norm3(add3(n2Dir, v));
      specN2 = powf(fmaxf(dot3(n, h2), 0.0f), mixf(64.0f, 8.0f, roughness)) * n2Att;
      neon2Col = mul3(mul3s(make3(0.76f, 0.84f, 1.0f), n2Att * n2Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));
    } else {
      float3 toN1 = sub3(make3(-2.2f, 2.6f, -3.5f), hitPos);
      float d1Sq = fmaxf(0.35f, dot3(toN1, toN1));
      float3 n1Dir = norm3(toN1);
      float n1Att = 2.2f / (1.0f + 0.22f * d1Sq);
      float n1Ndot = fmaxf(dot3(n, n1Dir), 0.0f);
      float3 h1 = norm3(add3(n1Dir, v));
      specN1 = powf(fmaxf(dot3(n, h1), 0.0f), mixf(64.0f, 8.0f, roughness)) * n1Att;
      neon1Col = mul3(mul3s(make3(0.05f, 0.94f, 1.0f), n1Att * n1Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));

      float3 toN2 = sub3(make3(2.4f, 3.0f, -4.2f), hitPos);
      float d2Sq = fmaxf(0.35f, dot3(toN2, toN2));
      float3 n2Dir = norm3(toN2);
      float n2Att = 2.1f / (1.0f + 0.22f * d2Sq);
      float n2Ndot = fmaxf(dot3(n, n2Dir), 0.0f);
      float3 h2 = norm3(add3(n2Dir, v));
      specN2 = powf(fmaxf(dot3(n, h2), 0.0f), mixf(64.0f, 8.0f, roughness)) * n2Att;
      neon2Col = mul3(mul3s(make3(1.0f, 0.14f, 0.62f), n2Att * n2Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));
    }
  } else if (u.styleFlags.z == 3u && u.styleParams2.w > 0.01f) {
    float ns = u.styleParams2.w * 0.85f;
    float3 toN1 = sub3(make3(u.neon1PosInt.x, u.neon1PosInt.y, u.neon1PosInt.z), hitPos);
    float d1Sq = fmaxf(0.35f, dot3(toN1, toN1));
    float3 n1Dir = norm3(toN1);
    float n1Att = (u.neon1PosInt.w * ns) / (1.0f + 0.42f * d1Sq);
    float n1Ndot = fmaxf(dot3(n, n1Dir), 0.0f);
    float3 h1 = norm3(add3(n1Dir, v));
    specN1 = powf(fmaxf(dot3(n, h1), 0.0f), mixf(64.0f, 8.0f, roughness)) * n1Att;
    neon1Col = mul3(mul3s(make3(1.0f, 0.36f, 0.14f), n1Att * n1Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));

    float3 toN2 = sub3(make3(u.neon2PosInt.x, u.neon2PosInt.y, u.neon2PosInt.z), hitPos);
    float d2Sq = fmaxf(0.35f, dot3(toN2, toN2));
    float3 n2Dir = norm3(toN2);
    float n2Att = (u.neon2PosInt.w * ns) / (1.0f + 0.42f * d2Sq);
    float n2Ndot = fmaxf(dot3(n, n2Dir), 0.0f);
    float3 h2 = norm3(add3(n2Dir, v));
    specN2 = powf(fmaxf(dot3(n, h2), 0.0f), mixf(64.0f, 8.0f, roughness)) * n2Att;
    neon2Col = mul3(mul3s(make3(0.08f, 0.85f, 0.95f), n2Att * n2Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));
  } else if ((u.styleFlags.z == 0u || u.styleFlags.z == 2u || isPortal) && u.styleParams2.w > 0.01f) {
    float ns = u.styleParams2.w * (u.styleFlags.z == 2u ? 0.42f : 1.0f);
    float fk = isPortal ? 0.30f : 0.20f;
    float3 toN1 = sub3(make3(u.neon1PosInt.x, u.neon1PosInt.y, u.neon1PosInt.z), hitPos);
    float d1Sq = fmaxf(0.35f, dot3(toN1, toN1));
    float3 n1Dir = norm3(toN1);
    float n1Att = (u.neon1PosInt.w * ns) / (1.0f + fk * d1Sq);
    float n1Ndot = fmaxf(dot3(n, n1Dir), 0.0f);
    float3 h1 = norm3(add3(n1Dir, v));
    specN1 = powf(fmaxf(dot3(n, h1), 0.0f), mixf(64.0f, 8.0f, roughness)) * n1Att;
    float3 n1C = isPortal ? make3(0.08f, 0.92f, 0.72f) : make3(0.06f, 0.90f, 1.0f);
    neon1Col = mul3(mul3s(n1C, n1Att * n1Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));

    float3 toN2 = sub3(make3(u.neon2PosInt.x, u.neon2PosInt.y, u.neon2PosInt.z), hitPos);
    float d2Sq = fmaxf(0.35f, dot3(toN2, toN2));
    float3 n2Dir = norm3(toN2);
    float n2Att = (u.neon2PosInt.w * ns) / (1.0f + fk * d2Sq);
    float n2Ndot = fmaxf(dot3(n, n2Dir), 0.0f);
    float3 h2 = norm3(add3(n2Dir, v));
    specN2 = powf(fmaxf(dot3(n, h2), 0.0f), mixf(64.0f, 8.0f, roughness)) * n2Att;
    float3 n2C = isPortal ? (u.styleFlags.z == 6u ? make3(1.0f, 0.12f, 0.20f) : make3(0.95f, 0.24f, 0.68f)) : make3(1.0f, 0.16f, 0.56f);
    neon2Col = mul3(mul3s(n2C, n2Att * n2Ndot), add3(make3(0.35f, 0.35f, 0.35f), mul3s(albedo, 0.65f)));
  }

  float skyMix = 0.5f + 0.5f * n.y;
  float3 ambientLight = u.styleFlags.z == 0u
    ? mix3(make3(0.045f, 0.042f, 0.115f), make3(0.12f, 0.14f, 0.30f), skyMix)
    : mix3(make3(0.05f, 0.055f, 0.085f), make3(0.16f, 0.21f, 0.34f), skyMix);
  if (u.styleFlags.z == 3u) {
    ambientLight = mix3(make3(0.016f, 0.018f, 0.044f), make3(0.045f, 0.052f, 0.105f), skyMix);
  } else if (isPortal) {
    float3 ambA = (vibeA == 2u)
      ? mix3(make3(0.032f, 0.034f, 0.042f), make3(0.092f, 0.096f, 0.115f), skyMix)
      : mix3(make3(0.020f, 0.046f, 0.060f), make3(0.052f, 0.110f, 0.140f), skyMix);
    float3 ambB = (vibeB == 2u || u.styleFlags.z == 6u)
      ? mix3(make3(0.032f, 0.034f, 0.044f), make3(0.095f, 0.100f, 0.125f), skyMix)
      : (vibeB == 1u
        ? mix3(make3(0.024f, 0.052f, 0.068f), make3(0.060f, 0.125f, 0.155f), skyMix)
        : mix3(make3(0.045f, 0.042f, 0.115f), make3(0.12f, 0.14f, 0.30f), skyMix));
    ambientLight = isWorldB ? ambB : ambA;
  }
  float3 rimDir = norm3(make3(-0.75f, 0.35f, -0.55f));
  float rimTerm = powf(fmaxf(0.0f, 1.0f - ndotv), 2.5f) * fmaxf(dot3(n, rimDir), 0.0f);
  float3 rimFill = mul3s(make3(0.18f, 0.28f, 0.48f), rimTerm);
  float3 ambient = add3(mul3(mul3s(albedo, 1.0f - 0.5f * metallic), ambientLight), mul3(mix3(make3(0.02f, 0.02f, 0.02f), albedo, metallic), rimFill));
  float3 emissive = isEmissive ? mul3s(albedo, gaussians[domPrim].albedoEmissive.w) : make3(0, 0, 0);
  float3 photoCol = add3(add3(direct, add3(neon1Col, neon2Col)), add3(ambient, emissive));

  if (effMode == 2u) {
    float3 pPhoto = make3(0, 0, 0);
    if (isPortal && !isWorldB && portalFilter < 3u && beam.aperture > 0.002f) {
      float3 bRgb = (vibeB == 2u) ? make3(0.96f, 0.98f, 1.04f) : (vibeB == 1u ? make3(1.0f, 0.76f, 0.38f) : make3(0.24f, 0.86f, 1.0f));
      pPhoto = mul3s(bRgb, 1.85f * beam.vis * beam.aperture * beam.ndotl);
    }
    return add3(photoCol, mul3(albedo, add3(mul3s(giBounce, 0.45f), pPhoto)));
  }
  if (effMode == 3u) {
    if (isEmissive) return emissive;
    float lum = dot3(photoCol, make3(0.299f, 0.587f, 0.114f));
    float qLum = fmaxf(0.11f, floorf(clampf(lum, 0.0f, 1.4f) * 4.4f + 0.42f) / 4.4f);
    float3 c2 = mul3s(photoCol, qLum / fmaxf(lum, 0.025f));
    float hx = static_cast<float>(gx) / 7.5f, hy = static_cast<float>(gy) / (7.5f * 0.866f);
    float hrow = floorf(hy);
    float cx2 = fractf(hx + (hrow - 2.0f * floorf(hrow * 0.5f)) * 0.5f) - 0.5f;
    float cy2 = fractf(hy) - 0.5f;
    float specAmt = clampf(specScalar * 0.45f, 0.0f, 1.0f);
    if (specAmt > 0.12f && sqrtf(cx2 * cx2 + cy2 * cy2) < 0.34f * specAmt) {
      c2 = mix3(c2, make3(1.0f, 0.94f, 0.82f), 0.78f);
    }
    if (lum < 0.18f) {
      float d1 = fabsf(fractf(static_cast<float>(gx + gy) / 9.0f) - 0.5f);
      float d2p = fabsf(fractf((static_cast<float>(gx) - static_cast<float>(gy)) / 9.0f) - 0.5f);
      if (d1 < 0.13f || (lum < 0.09f && d2p < 0.13f)) c2 = mul3s(c2, 0.25f);
    }
    if (fabsf(dot3(n, mul3s(rd, -1.0f))) < 0.22f) c2 = mul3s(c2, 0.15f);
    return c2;
  }

  uint32_t mask = u.styleFlags.y;
  uint32_t vibeId = isWorldB ? vibeB : vibeA;
  if (isEmissive) {
    if (vibeId == 2u) {
      float lumE = dot3(emissive, make3(0.299f, 0.587f, 0.114f));
      float cMax = fmaxf(albedo.x, fmaxf(albedo.y, albedo.z));
      float cMin = fminf(albedo.x, fminf(albedo.y, albedo.z));
      float acc = clampf((cMax - cMin - 0.35f) * 3.0f, 0.0f, 1.0f);
      return mix3(make3(lumE, lumE, lumE), add3(emissive, mul3s(albedo, 0.45f)), acc);
    }
    return add3(emissive, mul3s(albedo, 0.45f));
  }

  float pixelFootprint = fmaxf(0.0005f, footprintDist * (2.0f * u.camRight.w / static_cast<float>(max(1u, height))));
  float ax = powf(fabsf(n.x), 6.0f), ay = powf(fabsf(n.y), 6.0f), az = powf(fabsf(n.z), 6.0f);
  float invSum = 1.0f / fmaxf(1e-5f, ax + ay + az);
  float3 triW = make3(ax * invSum, ay * invSum, az * invSum);

  bool isSponza = u.styleFlags.z == 5u;
  bool isMid = u.styleFlags.z == 3u && !isWorldB;
  float3 toLP = sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), hitPos);
  float keyFalloff = isMid ? (1.0f / (1.0f + 0.14f * dot3(toLP, toLP))) : 1.0f;
  float neonLum = clampf(fmaxf(dot3(neon1Col, make3(0.35f, 0.35f, 0.35f)), dot3(neon2Col, make3(0.35f, 0.35f, 0.35f))), 0.0f, 0.65f);
  float sponzaHemi = (isSponza && vibeId != 2u) ? (0.14f + 0.12f * (0.5f + 0.5f * n.y)) : 0.0f;
  float rawLit = clampf(ndotl * keyFalloff * (0.28f + 0.72f * vis) + (isMid ? 0.58f : 0.45f) * neonLum + sponzaHemi, 0.0f, 1.0f);
  float giMag = clampf(fmaxf(giBounce.x, fmaxf(giBounce.y, giBounce.z)), 0.0f, 1.5f);

  float3 baseAlb = albedo;
  if (vibeId == 1u) {
    float3 bT = mix3(make3(0.92f, 0.90f, 0.86f), make3(1.08f, 1.04f, 0.95f), strokeSeed);
    baseAlb = clamp3(mul3(albedo, bT), 0.02f, 1.0f);
  } else if (vibeId == 2u) {
    float lumA = dot3(albedo, make3(0.299f, 0.587f, 0.114f));
    float cMax = fmaxf(albedo.x, fmaxf(albedo.y, albedo.z));
    float cMin = fminf(albedo.x, fminf(albedo.y, albedo.z));
    float chr = clampf((cMax - cMin - 0.36f) * 2.8f, 0.0f, 1.0f);
    baseAlb = mix3(make3(lumA * 0.92f, lumA * 0.92f, lumA * 0.92f), mul3s(albedo, 1.15f), chr);
  } else if (vibeId == 3u) {
    float lumW = dot3(albedo, make3(0.299f, 0.587f, 0.114f));
    baseAlb = clamp3(mul3s(mix3(make3(lumW, lumW, lumW), albedo, 1.18f), mixf(0.90f, 1.08f, strokeSeed)), 0.02f, 1.0f);
  }

  float3 col;
  if ((mask & STYLE_GOUACHE) != 0u) {
    if (vibeId == 1u) {
      float b1 = smoothstepf(0.06f, 0.22f, rawLit);
      float b2 = smoothstepf(0.26f, 0.46f, rawLit);
      float b3 = smoothstepf(0.52f, 0.70f, rawLit);
      float b4 = smoothstepf(0.75f, 0.92f, rawLit);
      float st = 0.08f + 0.18f * b1 + 0.24f * b2 + 0.26f * b3 + 0.24f * b4;
      float3 arcSh = mix3(mul3s(baseAlb, 0.24f), make3(0.032f, 0.095f, 0.125f), 0.65f);
      float3 warmP = mul3(baseAlb, mix3(make3(0.95f, 0.93f, 0.90f), make3(1.18f, 1.03f, 0.82f), b3));
      col = add3(mix3(arcSh, warmP, st), add3(mul3s(neon1Col, 0.65f), mul3s(neon2Col, 0.65f)));
    } else if (vibeId == 2u) {
      float k1 = smoothstepf(0.18f, 0.23f, rawLit);
      float k2 = smoothstepf(0.56f, 0.62f, rawLit);
      float ks = 0.035f + 0.34f * k1 + 0.625f * k2;
      col = add3(mix3(mul3s(baseAlb, 0.08f), mul3s(baseAlb, 1.14f), ks), mul3s(add3(neon1Col, neon2Col), 0.50f));
    } else if (vibeId == 3u) {
      float w1 = smoothstepf(0.06f, 0.34f, rawLit);
      float w2 = smoothstepf(0.38f, 0.76f, rawLit);
      float w3 = smoothstepf(0.76f, 0.94f, rawLit);
      float ws = 0.07f + 0.28f * w1 + 0.40f * w2 + 0.25f * w3;
      float3 wcSh = mix3(mul3s(baseAlb, 0.22f), make3(0.055f, 0.045f, 0.165f), 0.58f);
      float3 wcLit = mul3(baseAlb, mix3(make3(0.94f, 0.92f, 1.04f), make3(1.12f, 1.03f, 0.92f), w2));
      col = mix3(wcSh, wcLit, ws);
      float edgeBloom = sinf(w1 * 3.14159f) * 0.18f;
      col = mul3s(col, 1.0f - edgeBloom * (0.65f + 0.35f * strokeSeed));
      col = add3(col, mul3s(add3(neon1Col, neon2Col), 0.38f));
    } else {
      float b1 = smoothstepf(0.11f, 0.17f, rawLit);
      float b2 = smoothstepf(0.38f, 0.45f, rawLit);
      float b3 = smoothstepf(0.70f, 0.78f, rawLit);
      float floorB = isMid ? 0.03f : 0.06f;
      float stepped = floorB + 0.20f * b1 + 0.34f * b2 + (1.0f - floorB - 0.54f) * b3;
      float3 indT = isMid ? make3(0.022f, 0.020f, 0.075f) : make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z);
      float3 indigoShadow = mix3(mul3s(baseAlb, isMid ? 0.16f : 0.22f), indT, isMid ? 0.72f : (isSponza ? 0.28f : 0.62f));
      float3 warmLit = mul3(baseAlb, mix3(make3(0.92f, 0.94f, 1.04f), mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), 1.15f), b2));
      col = add3(mix3(indigoShadow, warmLit, stepped), mul3s(add3(neon1Col, neon2Col), isMid ? 0.55f : 0.85f));
    }
  } else {
    col = photoCol;
  }

  float3 giInkTint = make3(0, 0, 0);
  float giInkMix = 0.0f;
  if ((mask & STYLE_NEON_GI) != 0u && giMag > 0.005f) {
    float sBleed = 0.24f + 0.36f * (1.0f - vis * clampf(ndotl * 1.4f, 0.0f, 1.0f));
    col = add3(col, mul3s(mul3(baseAlb, giBounce), sBleed));
    giInkTint = mul3s(clamp3(giBounce, 0.0f, 1.0f), 0.85f);
    giInkMix = clampf(giMag * 0.52f, 0.0f, 0.62f);
  }

  if ((mask & STYLE_HATCHING) != 0u) {
    float shadowMetric = clampf(vis * smoothstepf(0.0f, 0.32f, ndotl), 0.0f, 1.0f);
    float hFreq = (vibeId == 2u) ? (u.styleParams.x * 1.18f) : u.styleParams.x;
    float h1 = evalTriplanarHatch(hitPos, triW, hFreq, 0.16f, pixelFootprint, false);
    float h2 = evalTriplanarHatch(hitPos, triW, hFreq, 0.15f, pixelFootprint, true);
    float penMax = (vibeId == 2u) ? 0.86f : 0.76f;
    float penMask = smoothstepf(penMax, 0.34f, shadowMetric) * (1.0f - smoothstepf(0.0f, 0.45f, neonLum));
    float umbMask = smoothstepf(0.26f, 0.06f, shadowMetric) * (1.0f - smoothstepf(0.08f, 0.50f, neonLum));
    float strScale = ((vibeId == 1u) ? 0.42f : ((vibeId == 2u) ? 1.22f : ((vibeId == 3u) ? 0.28f : 1.0f))) * (isSponza ? 0.55f : 1.0f);
    float hatchInk = clampf((penMask * h1 * 0.78f + umbMask * h2 * 0.72f) * strScale, 0.0f, 0.90f);
    float3 baseInk = vibeId == 1u ? make3(0.045f, 0.068f, 0.088f)
      : (vibeId == 2u ? make3(0.012f, 0.012f, 0.016f)
      : (vibeId == 3u ? make3(0.06f, 0.05f, 0.16f) : make3(0.032f, 0.025f, 0.105f)));
    float3 inkCol = mix3(baseInk, giInkTint, giInkMix);
    col = mix3(col, inkCol, hatchInk);
  }

  if ((mask & STYLE_BENDAY) != 0u) {
    float keySpec = clampf(specScalar * vis * 0.45f, 0.0f, 1.0f);
    float neonSpec = clampf((specN1 + specN2) * 0.55f, 0.0f, 1.0f);
    float maxSpec = fmaxf(keySpec, neonSpec) * (isMid ? 0.52f : 1.0f);
    if (vibeId == 1u) {
      if (maxSpec > 0.10f) {
        col = mix3(col, mul3s(make3(1.0f, 0.86f, 0.62f), 1.10f), smoothstepf(0.10f, 0.55f, maxSpec) * 0.52f);
      }
    } else if (vibeId == 3u) {
      if (maxSpec > 0.22f) {
        col = mix3(col, make3(0.98f, 0.96f, 0.92f), smoothstepf(0.22f, 0.72f, maxSpec) * 0.45f);
      }
    } else {
      if (maxSpec > 0.09f) {
        float rDot = clampf(0.16f + 0.30f * maxSpec, 0.14f, 0.45f);
        float bd = evalTriplanarBenDay(hitPos, triW, u.styleParams.y, rDot, pixelFootprint);
        float3 dotCol = make3(0.96f, 0.97f, 0.99f);
        if (vibeId == 0u) {
          float cyanB = clampf(specN1 / fmaxf(1e-4f, specN1 + specN2 + specScalar), 0.0f, 1.0f);
          float magB = clampf(specN2 / fmaxf(1e-4f, specN1 + specN2 + specScalar), 0.0f, 1.0f);
          float3 cN1 = isMid ? make3(1.0f, 0.58f, 0.24f) : make3(0.18f, 0.95f, 1.0f);
          float3 cN2 = isMid ? make3(0.12f, 0.88f, 1.0f) : make3(1.0f, 0.32f, 0.72f);
          dotCol = add3(mul3s(mix3(make3(1.0f, 0.94f, 0.78f), cN1, cyanB), 1.0f - 0.5f * magB), mul3s(cN2, 0.65f * magB));
        }
        col = mix3(col, mul3s(dotCol, 1.15f), bd * smoothstepf(0.09f, 0.38f, maxSpec) * (isMid ? 0.58f : 0.86f));
      } else if (rawLit > 0.18f && rawLit < 0.48f) {
        float midBD = evalTriplanarBenDay(hitPos, triW, u.styleParams.y * 0.85f, 0.21f, pixelFootprint);
        float3 mC = (vibeId == 0u) ? make3(u.indigoShadow.x * 0.85f, u.indigoShadow.y * 0.85f, u.indigoShadow.z * 0.85f) : make3(0.18f, 0.18f, 0.18f);
        col = mix3(col, mC, midBD * 0.30f);
      }
    }
  }

  float absNdotV = fabsf(dot3(n, v));
  float inkThresh = (vibeId == 2u) ? (u.styleParams.z * 1.28f) : u.styleParams.z;
  float horizSuppress = (u.styleFlags.z == 5u) ? (1.0f - smoothstepf(0.68f, 0.90f, fabsf(n.y))) : 1.0f;
  if ((mask & STYLE_INK_OUTLINE) != 0u && absNdotV < inkThresh * 1.35f) {
    float outerC = (1.0f - smoothstepf(inkThresh * 0.52f, inkThresh * 0.92f, absNdotV)) * horizSuppress;
    float3 cCol = vibeId == 1u ? make3(0.05f, 0.04f, 0.07f)
      : (vibeId == 2u ? make3(0.008f, 0.008f, 0.012f)
      : (vibeId == 3u ? mix3(mul3s(baseAlb, 0.28f), make3(0.06f, 0.04f, 0.14f), 0.55f) : make3(0.022f, 0.018f, 0.078f)));
    float cW = outerC * (vibeId == 1u ? 0.62f : (vibeId == 2u ? 0.98f : (vibeId == 3u ? 0.72f : 0.94f)));
    if ((mask & STYLE_NEON_RIMS) != 0u && vibeId != 3u) {
      float nDC = dot3(neon1Col, make3(0.333f, 0.333f, 0.333f));
      float nDM = dot3(neon2Col, make3(0.333f, 0.333f, 0.333f));
      float rimBand = smoothstepf(inkThresh * 0.55f, inkThresh * 0.95f, absNdotV) * (1.0f - smoothstepf(inkThresh * 0.95f, inkThresh * 1.35f, absNdotV)) * horizSuppress;
      float keyRim = smoothstepf(0.18f, 0.65f, ndotl * vis);
      if (vibeId == 1u) {
        float3 arcR = mix3(make3(0.15f, 0.85f, 0.82f), make3(1.0f, 0.72f, 0.35f), keyRim);
        cCol = mix3(cCol, mul3s(arcR, 1.30f), rimBand * 0.85f);
        cW = fmaxf(cW, rimBand * 0.72f);
      } else if (vibeId == 2u) {
        if (keyRim > 0.25f) {
          cCol = mix3(cCol, make3(0.96f, 0.97f, 1.0f), rimBand * keyRim * 0.85f);
          cW = fmaxf(cW, rimBand * keyRim * 0.75f);
        }
      } else {
        float3 rN1 = isMid ? make3(1.0f * 1.45f, 0.48f * 1.45f, 0.18f * 1.45f) : make3(0.08f * 1.65f, 0.95f * 1.65f, 1.0f * 1.65f);
        float3 rN2 = isMid ? make3(0.10f * 1.45f, 0.90f * 1.45f, 1.0f * 1.45f) : make3(1.0f * 1.65f, 0.20f * 1.65f, 0.62f * 1.65f);
        if (nDC > nDM && nDC > 0.06f) {
          cCol = mix3(cCol, rN1, rimBand * 0.95f);
          cW = fmaxf(cW, rimBand * 0.88f);
        } else if (nDM > 0.06f) {
          cCol = mix3(cCol, rN2, rimBand * 0.95f);
          cW = fmaxf(cW, rimBand * 0.88f);
        } else if (giMag > 0.14f) {
          cCol = mix3(cCol, mul3s(giInkTint, 1.55f), rimBand * 0.78f);
          cW = fmaxf(cW, rimBand * 0.68f);
        } else if (keyRim > 0.2f) {
          cCol = mix3(cCol, make3(1.0f * 1.35f, 0.84f * 1.35f, 0.55f * 1.35f), rimBand * keyRim);
          cW = fmaxf(cW, rimBand * keyRim * 0.78f);
        }
      }
    }
    col = mix3(col, cCol, cW);
  }

  // 5. Cross-Portal Selective Style & Light Transport (Dimension B -> Dimension A beam)
  if (isPortal && !isWorldB && beam.aperture > 0.002f && portalFilter < 4u) {
    float beamAtten = 1.0f / (1.0f + 0.025f * beam.beamDist * beam.beamDist);
    float beamFace = smoothstepf(0.0f, 0.22f, beam.ndotl);
    float litMask = clampf(beam.aperture * beam.vis * beamFace, 0.0f, 1.0f);
    float slatMask = clampf(beam.aperture * (1.0f - beam.vis) * beamFace, 0.0f, 1.0f);

    float hatchP = evalTriplanarHatch(hitPos, triW, u.styleParams.x * 1.15f, 0.18f, pixelFootprint, false);
    float hatchQ = evalTriplanarHatch(hitPos, triW, u.styleParams.x * 1.15f, 0.16f, pixelFootprint, true);
    float rawLitB = clampf(0.14f + 0.86f * beam.ndotl * (0.08f + 0.92f * beam.vis) * beamAtten * 1.25f, 0.0f, 1.0f);

    float lumAlb = dot3(albedo, make3(0.299f, 0.587f, 0.114f));
    float redDom = clampf((albedo.x - fmaxf(albedo.y, albedo.z) - 0.18f) * 3.2f, 0.0f, 1.0f);

    float3 colBTarget = col;
    float3 shadowInkB = make3(0.015f, 0.015f, 0.024f);
    float3 riftEdgeRgb = make3(1.0f, 0.14f, 0.22f);

    if (vibeB == 2u) {
      float3 noirAlb = mix3(make3(lumAlb * 0.94f, lumAlb * 0.94f, lumAlb * 0.94f), mul3s(albedo, 1.22f), redDom);
      float k1 = smoothstepf(0.16f, 0.22f, rawLitB);
      float k2 = smoothstepf(0.52f, 0.59f, rawLitB);
      colBTarget = mix3(mul3s(noirAlb, 0.09f), mul3s(noirAlb, 1.26f), 0.05f + 0.36f * k1 + 0.59f * k2);
      float hNoir = fmaxf(hatchP * smoothstepf(0.74f, 0.28f, rawLitB), hatchQ * smoothstepf(0.32f, 0.08f, rawLitB));
      colBTarget = mix3(colBTarget, make3(0.014f, 0.014f, 0.018f), hNoir * 0.72f);
      float bdSpecN = clampf(beam.spec * beam.vis * 0.55f + rawLitB * 0.22f, 0.0f, 1.0f);
      if (bdSpecN > 0.14f) {
        float bdN = evalTriplanarBenDay(hitPos, triW, u.styleParams.y * 0.95f, clampf(0.16f + 0.28f * bdSpecN, 0.15f, 0.44f), pixelFootprint);
        colBTarget = mix3(colBTarget, make3(0.98f, 0.99f, 1.0f), bdN * smoothstepf(0.14f, 0.48f, bdSpecN) * 0.75f);
      }
      shadowInkB = mix3(make3(0.012f, 0.012f, 0.018f), make3(0.52f, 0.04f, 0.08f), redDom * 0.65f);
      riftEdgeRgb = make3(1.0f, 0.14f, 0.22f);
    } else if (vibeB == 1u) {
      float3 arcAlb = clamp3(mul3(albedo, mix3(make3(0.94f, 0.92f, 0.86f), make3(1.16f, 1.06f, 0.92f), strokeSeed)), 0.02f, 1.0f);
      float ab1 = smoothstepf(0.06f, 0.22f, rawLitB);
      float ab2 = smoothstepf(0.26f, 0.46f, rawLitB);
      float ab3 = smoothstepf(0.52f, 0.70f, rawLitB);
      float ab4 = smoothstepf(0.75f, 0.92f, rawLitB);
      float aStep = 0.10f + 0.18f * ab1 + 0.24f * ab2 + 0.26f * ab3 + 0.22f * ab4;
      float3 aSh = mix3(mul3s(arcAlb, 0.26f), make3(0.032f, 0.095f, 0.125f), 0.58f);
      float3 aWarm = mul3(arcAlb, mix3(make3(1.02f, 0.96f, 0.88f), make3(1.30f, 1.06f, 0.72f), ab2));
      colBTarget = add3(mix3(aSh, aWarm, aStep), mul3s(make3(1.0f, 0.74f, 0.34f), beam.spec * beam.vis * 0.22f));
      shadowInkB = make3(0.035f, 0.065f, 0.085f);
      riftEdgeRgb = make3(1.0f, 0.76f, 0.28f);
    } else if (vibeB == 0u) {
      float sv1 = smoothstepf(0.10f, 0.17f, rawLitB);
      float sv2 = smoothstepf(0.38f, 0.46f, rawLitB);
      float sv3 = smoothstepf(0.70f, 0.78f, rawLitB);
      float svStep = 0.08f + 0.22f * sv1 + 0.36f * sv2 + 0.34f * sv3;
      float3 svIndigo = mix3(mul3s(albedo, 0.22f), make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z), 0.65f);
      float3 svLit = mul3(albedo, mix3(make3(0.92f, 0.96f, 1.08f), make3(1.15f, 0.86f, 1.20f), sv2));
      colBTarget = mix3(svIndigo, svLit, svStep);
      float bdS = clampf(beam.spec * beam.vis * 0.55f + rawLitB * 0.24f, 0.0f, 1.0f);
      if (bdS > 0.14f) {
        float bd = evalTriplanarBenDay(hitPos, triW, u.styleParams.y, clampf(0.16f + 0.28f * bdS, 0.15f, 0.44f), pixelFootprint);
        float3 cMag = mix3(make3(0.08f, 0.94f, 1.0f), make3(1.0f, 0.22f, 0.64f), clampf(0.5f + 0.5f * sinf(hitPos.x * 2.2f), 0.0f, 1.0f));
        colBTarget = mix3(colBTarget, mul3s(cMag, 1.18f), bd * 0.75f);
      }
      shadowInkB = mul3s(make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z), 0.55f);
      riftEdgeRgb = mix3(make3(0.06f, 0.94f, 1.0f), make3(1.0f, 0.20f, 0.62f), clampf(0.5f + 0.5f * cosf(hitPos.y * 3.0f), 0.0f, 1.0f));
    } else {
      float3 wcSh = mix3(mul3s(albedo, 0.25f), make3(0.055f, 0.045f, 0.165f), 0.52f);
      float3 wcL = mul3(albedo, mix3(make3(0.96f, 0.94f, 1.04f), make3(1.16f, 1.06f, 0.92f), rawLitB));
      colBTarget = mix3(wcSh, wcL, smoothstepf(0.08f, 0.88f, rawLitB));
      shadowInkB = make3(0.05f, 0.04f, 0.15f);
      riftEdgeRgb = make3(0.42f, 0.74f, 1.0f);
    }

    if ((mask & STYLE_INK_OUTLINE) != 0u && absNdotV < inkThresh * 1.15f) {
      float bEdge = 1.0f - smoothstepf(inkThresh * 0.52f, inkThresh * 0.95f, absNdotV);
      colBTarget = mix3(colBTarget, make3(0.012f, 0.012f, 0.020f), bEdge * 0.85f);
    }

    if (portalFilter == 0u) {
      col = mix3(col, colBTarget, litMask * 0.94f);
      col = mix3(col, shadowInkB, slatMask * clampf(0.56f + 0.38f * fmaxf(hatchP, hatchQ), 0.0f, 0.94f));
      col = add3(col, mul3s(riftEdgeRgb, beam.edgeGlow * beam.vis * 0.92f));
    } else if (portalFilter == 1u) {
      float curLum = fmaxf(0.04f, dot3(col, make3(0.299f, 0.587f, 0.114f)));
      float tgtLum = fmaxf(0.04f, dot3(colBTarget, make3(0.299f, 0.587f, 0.114f)));
      float3 chromaTr = mul3s(colBTarget, clampf(curLum / tgtLum, 0.35f, 2.25f));
      col = mix3(col, chromaTr, litMask * 0.92f);
      col = add3(col, mul3s(riftEdgeRgb, beam.edgeGlow * 0.58f));
    } else if (portalFilter == 2u) {
      float bdSpec = clampf(beam.spec * beam.vis * 0.65f + litMask * 0.28f, 0.0f, 1.0f);
      float bdMask = evalTriplanarBenDay(hitPos, triW, u.styleParams.y * 0.92f, clampf(0.16f + 0.28f * bdSpec, 0.14f, 0.44f), pixelFootprint);
      float3 bdTint = (vibeB == 2u) ? make3(0.98f, 0.99f, 1.0f) : (vibeB == 1u ? make3(1.0f, 0.80f, 0.38f) : make3(0.12f, 0.94f, 1.0f));
      col = mix3(col, mul3s(bdTint, 1.15f), bdMask * litMask * 0.82f);
      col = mix3(col, shadowInkB, slatMask * clampf(0.42f + 0.48f * fmaxf(hatchP, hatchQ), 0.0f, 0.92f));
      float beamRim = beam.aperture * smoothstepf(0.15f, 0.68f, 1.0f - absNdotV);
      col = mix3(col, mul3s(riftEdgeRgb, 1.25f), beamRim * 0.36f + beam.edgeGlow * 0.65f);
    } else if (portalFilter == 3u) {
      col = mix3(col, add3(mul3s(col, 0.18f), mul3s(shadowInkB, 0.85f)), slatMask * clampf(0.62f + 0.34f * fmaxf(hatchP, hatchQ), 0.0f, 0.95f));
      col = add3(col, mul3s(riftEdgeRgb, beam.edgeGlow * 0.62f));
    }
  }
  return col;
}

__global__ void shadeKernel(
  const Uniforms u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  GBufferPixel* __restrict__ gbuf,
  uint32_t* __restrict__ stats
) {
  uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
  uint32_t width = u.renderParams.x, height = u.renderParams.y;
  if (gx >= width || gy >= height) return;

  float px = static_cast<float>(gx) + 0.5f, py = static_cast<float>(gy) + 0.5f;
  float jx = 0.0f, jy = 0.0f;
  if ((u.renderParams.w & OPT_ACCUMULATE) != 0u && u.renderParams.z > 0u) {
    jx = ign(static_cast<float>(gx), static_cast<float>(gy), u.renderParams.z) - 0.5f;
    jy = ign(static_cast<float>(gx) + 17.0f, static_cast<float>(gy) + 31.0f, u.renderParams.z) - 0.5f;
  }
  float ndcX = ((px + jx) / static_cast<float>(width)) * 2.0f - 1.0f;
  float ndcY = 1.0f - ((py + jy) / static_cast<float>(height)) * 2.0f;

  float3 ro = make3(u.camPos.x, u.camPos.y, u.camPos.z);
  float3 fwd = make3(u.camForward.x, u.camForward.y, u.camForward.z);
  float3 rgt = make3(u.camRight.x, u.camRight.y, u.camRight.z);
  float3 upv = make3(u.camUp.x, u.camUp.y, u.camUp.z);
  float3 rd = norm3(add3(fwd, add3(mul3s(rgt, ndcX * u.camForward.w * u.camRight.w), mul3s(upv, ndcY * u.camRight.w))));

  uint32_t pixelIdx = gy * width + gx;
  GBufferPixel gb = gbuf[pixelIdx];
  uint32_t debugMode = u.renderParams2.y, nodeCount = u.renderParams2.w, shadowSamples = u.renderParams2.x;
  float hitDist = gb.hitT;
  float2 rg = unpackHalf2f(gb.albedoRG), bs = unpackHalf2f(gb.albedoBSurfT);
  float3 albedo = make3(rg.x, rg.y, bs.x);
  float surfT = bs.y;
  uint32_t biasU8 = gb.biasAndCost & 0xffu;
  float shadowBias = static_cast<float>(biasU8) * 0.001f;
  uint32_t prevBvh = (gb.biasAndCost >> 8u) & 0xfffu;
  uint32_t prevG = (gb.biasAndCost >> 20u) & 0xfffu;

  float tLight = 1e20f;
  bool hitLightOrb = false;
  if (debugMode == 0u && u.styleFlags.z != 3u && u.styleFlags.z != 4u && u.styleFlags.z != 5u && u.styleFlags.z != 6u && (u.renderParams.w & OPT_SHOW_LIGHT) != 0u) {
    float lRad = fmaxf(0.03f, u.lightPos.w);
    float3 oc = sub3(ro, make3(u.lightPos.x, u.lightPos.y, u.lightPos.z));
    float lb = dot3(oc, rd), lc = dot3(oc, oc) - lRad * lRad;
    float lDisc = lb * lb - lc;
    if (lDisc > 0.0f) {
      float th = -lb - sqrtf(lDisc);
      if (th > 0.01f) { tLight = th; hitLightOrb = true; }
    }
  }

  float3 surfColor = make3(0, 0, 0);
  float tSurface = hitDist;
  uint32_t sRays = 0u, bvhVisits = 0u, gTests = 0u;

  if (hitLightOrb && tLight < hitDist) {
    surfColor = mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), fmaxf(1.8f, u.lightColor.w * 0.9f));
    surfT = 0.0f; tSurface = tLight;
  } else if (hitDist < 1e19f) {
    float3 n = unpackOct(gb.normalOct);
    float3 t1 = unpackOct(gb.tangentOct);

    if (debugMode == 1u) {
      surfColor = mul3s(add3(mul3s(n, 0.5f), make3(0.5f, 0.5f, 0.5f)), 1.0f - surfT);
    } else if (debugMode == 2u) {
      float3 t2 = norm3(cross3(n, t1));
      float3 sh = make3(
        fabsf(dot3(t1, make3(1.0f, 0.3f, 0.2f))),
        fabsf(dot3(t2, make3(0.2f, 1.0f, 0.4f))),
        fabsf(dot3(n, make3(0.2f, 0.3f, 1.0f)))
      );
      surfColor = mul3s(sh, 1.0f - surfT);
    } else if (debugMode == 4u || debugMode == 5u) {
      surfColor = make3(0, 0, 0);
    } else {
      float3 hitPos = add3(ro, mul3s(rd, hitDist));
      bool isPortal = (u.styleFlags.z == 4u || u.styleFlags.z == 6u);
      uint32_t hitWorld = (isPortal && (gb.packedMat & (MAT_WORLD_B << 16u)) != 0u) ? 1u : 0u;
      float vis = 1.0f;
      if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
        vis = evalAreaShadowSetCuda(
          u, gaussians, bvhNodes, hitPos, n, shadowBias, gb.domPrim,
          static_cast<float>(gx), static_cast<float>(gy), shadowSamples, nodeCount,
          isPortal, hitWorld, sRays, bvhVisits, gTests
        );
      }
      PortalBeamCuda beam = evalCrossPortalBeamCuda(
        u, gaussians, bvhNodes, hitPos, n, rd, shadowBias, gb.domPrim, gb.packedMat,
        static_cast<float>(gx), static_cast<float>(gy), nodeCount, hitWorld, sRays, bvhVisits, gTests
      );

      if (debugMode == 3u) {
        float dVis = mixf(vis, beam.vis, beam.aperture * 0.65f);
        surfColor = make3(dVis, dVis, dVis);
        surfT = 0.0f;
      } else {
        float uNorm = px / static_cast<float>(max(1u, width));
        uint32_t effMode = u.styleFlags.x;
        if (effMode == 1u) {
          effMode = (uNorm < u.styleParams2.y) ? 2u : (uNorm < u.styleParams2.z ? 3u : 0u);
        }

        uint32_t surfFlags = (gb.packedMat >> 16u) & 0xffu;
        float3 giBounce = make3(0, 0, 0);
        if (
          effMode != 3u &&
          (surfFlags & MAT_EMISSIVE) == 0u &&
          (u.styleFlags.y & STYLE_NEON_GI) != 0u &&
          (u.styleFlags.w & 1u) == 0u &&
          surfT < 0.85f
        ) {
          float3 gU, gV;
          makeUpperHemisphereONB(n, gU, gV);
          float uA = ign(static_cast<float>(gx) + 41.0f, static_cast<float>(gy) + 73.0f, u.renderParams.z);
          float uB = ign(static_cast<float>(gx) + 97.0f, static_cast<float>(gy) + 29.0f, u.renderParams.z);
          float phi = uA * 6.2831853f;
          float rC = sqrtf(clampf(uB, 0.0f, 0.999f));
          float3 giDir = norm3(add3(add3(mul3s(gU, cosf(phi) * rC), mul3s(gV, sinf(phi) * rC)), mul3s(n, sqrtf(fmaxf(0.01f, 1.0f - uB)))));
          float3 giOrig = add3(hitPos, mul3s(n, fmaxf(shadowBias * 1.6f, 0.028f)));
          sRays += 1u;
          giBounce = traceBounceGICuda(u, gaussians, bvhNodes, giOrig, giDir, nodeCount, isPortal, hitWorld, bvhVisits, gTests);
        }

        float3 shaded = shadeSurfaceResolvedCuda(
          u, gaussians, hitPos, rd, n, albedo, gb.packedMat, gb.domPrim, vis, hitDist,
          gx, gy, height, effMode, giBounce, beam
        );

        if (
          effMode != 3u &&
          (surfFlags & MAT_REFLECTIVE) != 0u &&
          (u.styleFlags.y & STYLE_REFLECTIONS) != 0u &&
          u.camUp.w > 0.01f &&
          surfT < 0.85f
        ) {
          float rippleAmp = __uint_as_float(u.bvhRoots.z) * 0.036f;
          float tAnim = u.tuning.w;
          float dx1 = hitPos.x + 0.32f, dz1 = hitPos.z - 0.25f;
          float dx2 = hitPos.x - 0.24f, dz2 = hitPos.z + 0.55f;
          float dR1 = sqrtf(dx1 * dx1 + dz1 * dz1);
          float dR2 = sqrtf(dx2 * dx2 + dz2 * dz2);
          float gxW = cosf(dR1 * 18.0f - tAnim * 0.45f) * 0.55f + sinf(hitPos.z * 9.5f + hitPos.x * 4.2f + tAnim * 0.30f) * 0.45f;
          float gzW = sinf(dR2 * 20.0f - tAnim * 0.50f) * 0.55f + cosf(hitPos.x * 11.0f - hitPos.z * 3.8f - tAnim * 0.25f) * 0.45f;
          float3 nr = norm3(add3(n, mul3s(make3(gxW, 0.0f, gzW), rippleAmp)));
          float nd = dot3(rd, nr);
          float3 rDir = norm3(sub3(rd, mul3s(nr, 2.0f * nd)));
          if (n.y > 0.65f && rDir.y < 0.022f) {
            rDir = norm3(make3(rDir.x, 0.022f, rDir.z));
          }
          float3 rOrig = add3(hitPos, mul3s(n, fmaxf(shadowBias * 1.5f, 0.024f)));
          sRays += 1u;

          ReflHitCuda rHit = traceReflectionRayCuda(u, gaussians, bvhNodes, rOrig, rDir, nodeCount, isPortal, bvhVisits, gTests);
          float3 reflCol = evalSkyAndOrbCuda(u, rOrig, rDir, rHit.hitT);
          if (rHit.didHit && rHit.hitT < 1e19f) {
            uint32_t rFlags = (rHit.packedMat >> 16u) & 0xffu;
            bool rIsEmissive = (rFlags & MAT_EMISSIVE) != 0u;
            float3 rPos = add3(rOrig, mul3s(rDir, rHit.hitT));
            uint32_t rWorld = (isPortal && (rFlags & MAT_WORLD_B) != 0u) ? 1u : 0u;
            float rVis = 1.0f;
            if (!rIsEmissive && (u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
              rVis = evalAreaShadowSetCuda(
                u, gaussians, bvhNodes, rPos, rHit.normal, 0.022f, rHit.domPrim,
                static_cast<float>(gx) + 5.0f, static_cast<float>(gy) + 9.0f, 1u, nodeCount,
                isPortal, rWorld, sRays, bvhVisits, gTests
              );
            }
            PortalBeamCuda rBeam = evalCrossPortalBeamCuda(
              u, gaussians, bvhNodes, rPos, rHit.normal, rDir, 0.022f, rHit.domPrim, rHit.packedMat,
              static_cast<float>(gx) + 5.0f, static_cast<float>(gy) + 9.0f, nodeCount, rWorld, sRays, bvhVisits, gTests
            );
            float3 rShaded = shadeSurfaceResolvedCuda(
              u, gaussians, rPos, rDir, rHit.normal, rHit.albedo, rHit.packedMat, rHit.domPrim,
              rVis, hitDist + rHit.hitT, gx, gy, height, effMode, mul3s(giBounce, 0.5f), rBeam
            );
            reflCol = mix3(rShaded, reflCol, rHit.surfT);
          }
          if (isPortal) {
            float4 rg4 = evalPortalRimGlowCuda(rOrig, rDir, rHit.didHit ? (rHit.hitT + 0.08f) : 1e20f, u.tuning.w, u.styleFlags.z == 6u);
            reflCol = add3(reflCol, mul3s(make3(rg4.x, rg4.y, rg4.z), rg4.w));
          }

          float surfMetal = static_cast<float>((gb.packedMat >> 8u) & 0xffu) / 255.0f;
          float f0Ref = mixf(0.16f, 0.86f, surfMetal);
          float ndotvR = clampf(dot3(nr, mul3s(rd, -1.0f)), 0.0f, 1.0f);
          float fres = f0Ref + (1.0f - f0Ref) * powf(fmaxf(0.0f, 1.0f - ndotvR), 3.2f);
          float rW = clampf(fres * u.camUp.w * 1.25f, 0.0f, 0.92f);
          shaded = mix3(shaded, mul3(reflCol, make3(0.90f, 0.96f, 1.06f)), rW);
        }

        surfColor = mul3s(shaded, 1.0f - surfT);
      }
    }
  }

  uint32_t totalBvh = min(prevBvh + bvhVisits, 4095u);
  uint32_t totalG = min(prevG + gTests, 4095u);
  gbuf[pixelIdx] = {
    tSurface,
    *reinterpret_cast<uint32_t*>(&surfColor.x),
    *reinterpret_cast<uint32_t*>(&surfColor.y),
    *reinterpret_cast<uint32_t*>(&surfColor.z),
    *reinterpret_cast<uint32_t*>(&surfT),
    gb.domPrim,
    gb.packedMat,
    biasU8 | (totalBvh << 8u) | (totalG << 20u)
  };

  atomicAdd(&stats[1], sRays);
  atomicAdd(&stats[2], bvhVisits);
  atomicAdd(&stats[3], gTests);
}

__device__ __forceinline__ bool evalVolGaussian(
  const Gaussian* __restrict__ gaussians, float volDensityScale,
  float3 ro, float3 rd, uint32_t primIdx, float maxT,
  bool isPortalScene, uint32_t startW, float portalT,
  float& outTRep, float& outAlpha
) {
  Gaussian g = gaussians[primIdx];
  if (isPortalScene && portalT < 0.0f && !primVisibleInWorld(g.packedMat, startW)) return false;
  float3 center = make3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z);
  float3 toCenter = sub3(center, ro);
  float proj = dot3(toCenter, rd);
  float maxS = fmaxf(g.scaleX, fmaxf(g.scaleY, g.scaleZ));
  float rBound = 3.0f * maxS;
  if (proj + rBound < 0.001f || proj - rBound > maxT) return false;
  if (dot3(toCenter, toCenter) - proj * proj >= rBound * rBound) return false;

  float3 invS = make3(1.0f / g.scaleX, 1.0f / g.scaleY, 1.0f / g.scaleZ);
  float3 r0, r1, r2;
  basisFromQuat(g.quat, r0, r1, r2);
  float3 rel = mul3s(toCenter, -1.0f);
  float3 oT = mul3(make3(dot3(r0, rel), dot3(r1, rel), dot3(r2, rel)), invS);
  float3 dT = mul3(make3(dot3(r0, rd), dot3(r1, rd), dot3(r2, rd)), invS);
  float a = dot3(dT, dT);
  if (a <= 1e-12f) return false;
  float tStar = -dot3(oT, dT) / a;
  float3 qPerp = add3(oT, mul3s(dT, tStar));
  float dPerp2 = dot3(qPerp, qPerp);
  if (dPerp2 >= 9.0f) return false;
  float halfSpan = sqrtf((9.0f - dPerp2) / a);
  float tEnter = tStar - halfSpan, tExit = tStar + halfSpan;
  float t0 = fmaxf(tEnter, 0.001f), t1 = fminf(tExit, maxT);
  if (t1 <= t0) return false;

  float tRep = clampf(tStar, t0, t1);
  if (isPortalScene && portalT > 0.0f) {
    uint32_t rayW = (tRep >= portalT) ? (1u - startW) : startW;
    if (!primVisibleInWorld(g.packedMat, rayW)) return false;
  }

  float F = (tEnter >= 0.001f && tExit <= maxT)
    ? erfApprox(sqrtf(0.5f * (9.0f - dPerp2)))
    : clampf(0.5f * (erfApprox(sqrtf(0.5f * a) * (t1 - tStar)) - erfApprox(sqrtf(0.5f * a) * (t0 - tStar))), 0.0f, 1.0f);
  float tau = g.posOpacity.w * volDensityScale * expf(-0.5f * dPerp2) * sqrtf(6.283185307f / a) * F;
  float alpha = 1.0f - expf(-tau);
  if (alpha < 0.005f) return false;
  outTRep = tRep;
  outAlpha = alpha;
  return true;
}

__global__ void volumetricKernel(
  const Uniforms u,
  const Gaussian* __restrict__ gaussians,
  const BVHNode* __restrict__ bvhNodes,
  const GBufferPixel* __restrict__ gbuf,
  float4* __restrict__ accumBuf,
  uint32_t* __restrict__ stats
) {
  uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
  uint32_t width = u.renderParams.x, height = u.renderParams.y;
  if (gx >= width || gy >= height) return;

  float px = static_cast<float>(gx) + 0.5f, py = static_cast<float>(gy) + 0.5f;
  float jx = 0.0f, jy = 0.0f;
  if ((u.renderParams.w & OPT_ACCUMULATE) != 0u && u.renderParams.z > 0u) {
    jx = ign(static_cast<float>(gx), static_cast<float>(gy), u.renderParams.z) - 0.5f;
    jy = ign(static_cast<float>(gx) + 17.0f, static_cast<float>(gy) + 31.0f, u.renderParams.z) - 0.5f;
  }
  float ndcX = ((px + jx) / static_cast<float>(width)) * 2.0f - 1.0f;
  float ndcY = 1.0f - ((py + jy) / static_cast<float>(height)) * 2.0f;

  float3 ro = make3(u.camPos.x, u.camPos.y, u.camPos.z);
  float3 fwd = make3(u.camForward.x, u.camForward.y, u.camForward.z);
  float3 rgt = make3(u.camRight.x, u.camRight.y, u.camRight.z);
  float3 upv = make3(u.camUp.x, u.camUp.y, u.camUp.z);
  float3 rd = norm3(add3(fwd, add3(mul3s(rgt, ndcX * u.camForward.w * u.camRight.w), mul3s(upv, ndcY * u.camRight.w))));
  float3 invD = safeInvDir(rd);
  float3 negRoInvD = mul3(mul3s(ro, -1.0f), invD);

  uint32_t pixelIdx = gy * width + gx;
  GBufferPixel gb = gbuf[pixelIdx];
  float tSurface = gb.hitT;
  float3 surfColor = make3(
    *reinterpret_cast<const float*>(&gb.albedoRG),
    *reinterpret_cast<const float*>(&gb.albedoBSurfT),
    *reinterpret_cast<const float*>(&gb.normalOct)
  );
  float surfT = *reinterpret_cast<const float*>(&gb.tangentOct);
  uint32_t prevBvh = (gb.biasAndCost >> 8u) & 0xfffu;
  uint32_t prevG = (gb.biasAndCost >> 20u) & 0xfffu;

  uint32_t nodeCount = u.renderParams2.w, debugMode = u.renderParams2.y, volRoot = u.bvhRoots.y;
  bool isPortal = (u.styleFlags.z == 4u || u.styleFlags.z == 6u);
  uint32_t vibeAV = (u.styleFlags.y >> 16u) & 7u;
  uint32_t vibeBV = (u.styleFlags.y >> 19u) & 7u;
  uint32_t portalFilterV = (u.styleFlags.y >> 22u) & 7u;
  uint32_t startW = isPortal ? portalStartWorld(ro) : 0u;
  float pCt = -1.0f, pChd = 1e9f;
  if (isPortal) evalPortalCrossing(ro, rd, pCt, pChd);
  bool hasCross = isPortal && pCt > 0.0f && pChd < PORTAL_RADIUS;
  float portalT = hasCross ? pCt : -1.0f;
  uint32_t skyWorld = hasCross ? (1u - startW) : startW;

  float3 volColor = make3(0, 0, 0);
  float volT = 1.0f;
  uint32_t sRays = 0u, bvhVisits = 0u, gTests = 0u;

  if (nodeCount > 0u && (u.renderParams.w & OPT_VOLUMETRIC) != 0u && volRoot != INVALID_NODE) {
    float3 rBox = intersectAABBFma(negRoInvD, invD, bvhNodes[volRoot], 0.001f, tSurface);
    bvhVisits += 1u;
    if (rBox.x <= rBox.y) {
      float volTMax = tSurface;
      bool volTMaxChanged = false;
      uint32_t volHitCount = 0u, sp = 0u, curNode = volRoot;
      bool needBoxTest = false;
      float vT[K_BUFFER];
      uint32_t vP[K_BUFFER];
      uint32_t stack[STACK_CAP];

      while (true) {
        BVHNode node = bvhNodes[curNode];
        bool nodeActive = true;
        if (needBoxTest) {
          float3 sb = intersectAABBFma(negRoInvD, invD, node, 0.001f, volTMax);
          if (sb.x > sb.y) nodeActive = false;
        }
        if (nodeActive) {
          if (node.primCount > 0u) {
            uint32_t first = node.leftOrFirst, end = first + node.primCount;
            for (uint32_t i = first; i < end; ++i) {
              gTests += 1u;
              float newT = 0.0f, va = 0.0f;
              if (!evalVolGaussian(gaussians, u.tuning.z, ro, rd, i, volTMax, isPortal, startW, portalT, newT, va)) continue;
              uint32_t packed = (i & 0x00ffffffu) | (static_cast<uint32_t>(clampf(va * 255.0f + 0.5f, 0.0f, 255.0f)) << 24u);
              if (volHitCount < K_BUFFER) {
                uint32_t ins = volHitCount;
                while (ins > 0u && (newT < vT[ins - 1u] || (newT == vT[ins - 1u] && i < (vP[ins - 1u] & 0x00ffffffu)))) {
                  vT[ins] = vT[ins - 1u]; vP[ins] = vP[ins - 1u]; ins--;
                }
                vT[ins] = newT; vP[ins] = packed; volHitCount++;
                if (volHitCount == K_BUFFER) { volTMax = vT[K_BUFFER - 1u]; volTMaxChanged = true; }
              } else if (newT < vT[K_BUFFER - 1u] || (newT == vT[K_BUFFER - 1u] && i < (vP[K_BUFFER - 1u] & 0x00ffffffu))) {
                uint32_t ins = K_BUFFER - 1u;
                while (ins > 0u && (newT < vT[ins - 1u] || (newT == vT[ins - 1u] && i < (vP[ins - 1u] & 0x00ffffffu)))) {
                  vT[ins] = vT[ins - 1u]; vP[ins] = vP[ins - 1u]; ins--;
                }
                vT[ins] = newT; vP[ins] = packed;
                volTMax = vT[K_BUFFER - 1u]; volTMaxChanged = true;
              }
            }
          } else {
            uint32_t leftIdx = node.leftOrFirst, rightIdx = leftIdx + 1u;
            float3 lb = intersectAABBFma(negRoInvD, invD, bvhNodes[leftIdx], 0.001f, volTMax);
            float3 rb = intersectAABBFma(negRoInvD, invD, bvhNodes[rightIdx], 0.001f, volTMax);
            bvhVisits += 2u;
            bool hitL = lb.x <= lb.y, hitR = rb.x <= rb.y;
            if (hitL && hitR) {
              bool leftCloser = lb.x < rb.x || (lb.x == rb.x && lb.z <= rb.z);
              if (sp < STACK_CAP) stack[sp++] = leftCloser ? rightIdx : leftIdx;
              curNode = leftCloser ? leftIdx : rightIdx; needBoxTest = false; continue;
            } else if (hitL) { curNode = leftIdx; needBoxTest = false; continue; }
            else if (hitR) { curNode = rightIdx; needBoxTest = false; continue; }
          }
        }
        if (sp == 0u) break;
        curNode = stack[--sp]; needBoxTest = volTMaxChanged;
      }

      float godRayStr = __uint_as_float(u.bvhRoots.w);
      bool godRaysOn = (u.styleFlags.y & STYLE_GOD_RAYS) != 0u && godRayStr > 0.01f;
      float uNormV = px / static_cast<float>(max(1u, width));
      uint32_t effModeV = u.styleFlags.x;
      if (effModeV == 1u) {
        effModeV = (uNormV < u.styleParams2.y) ? 2u : (uNormV < u.styleParams2.z ? 3u : 0u);
      }

      float cacheJit = ign(static_cast<float>(gx) + 7.0f, static_cast<float>(gy) + 13.0f, u.renderParams.z);
      float cacheStep = godRaysOn ? (0.24f + 0.08f * cacheJit) : (1.55f + 0.45f * cacheJit);
      float lastT = -1.0f, lastVis = 1.0f;
      bool hasCached = false;
      for (uint32_t k = 0u; k < volHitCount; ++k) {
        float hT = vT[k];
        uint32_t hP = vP[k];
        uint32_t primIdx = hP & 0x00ffffffu;
        float alpha = static_cast<float>(hP >> 24u) * (1.0f / 255.0f);
        float3 hitPos = add3(ro, mul3s(rd, hT));
        float3 hitColor;
        if (debugMode == 1u) hitColor = add3(mul3s(rd, -0.5f), make3(0.5f, 0.5f, 0.5f));
        else if (debugMode == 2u) hitColor = make3(0.5f, 0.7f, 1.0f);
        else if (debugMode == 4u || debugMode == 5u) hitColor = make3(0, 0, 0);
        else {
          uint32_t vPacked = gaussians[primIdx].packedMat;
          uint32_t vWorld = (isPortal && (vPacked & (MAT_WORLD_B << 16u)) != 0u) ? 1u : 0u;
          bool isVolWorldB = isPortal && vWorld == 1u;
          float vis = 1.0f;
          if (alpha < 0.015f) vis = hasCached ? lastVis : 1.0f;
          else if (hasCached && fabsf(hT - lastT) < cacheStep) vis = lastVis;
          else {
            if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u && u.bvhRoots.x != INVALID_NODE) {
              float3 lc = make3(u.lightPos.x, u.lightPos.y, u.lightPos.z);
              float lr = fmaxf(0.005f, u.lightPos.w);
              if (isVolWorldB) {
                float3 dB = (u.styleFlags.z == 6u || vibeBV == 2u) ? norm3(make3(-0.32f, 0.80f, 0.50f)) : norm3(make3(0.45f, 0.78f, 0.42f));
                lc = add3(hitPos, mul3s(dB, 12.0f));
                lr = 0.55f;
              } else if (u.styleFlags.z == 5u) {
                lc = add3(hitPos, mul3s(norm3(make3(0.32f, 0.84f, -0.44f)), 16.0f));
                lr = 0.75f;
              }
              float3 cDir = norm3(sub3(lc, hitPos));
              float3 targetP = lc;
              if (lr > 0.01f) {
                float3 bU, bV;
                makeUpperHemisphereONB(cDir, bU, bV);
                float ang = ign(static_cast<float>(gx), static_cast<float>(gy), u.renderParams.z) * 6.2831853f;
                float rf = sqrtf(0.5f);
                targetP = add3(lc, add3(mul3s(bU, cosf(ang) * rf * lr), mul3s(bV, sinf(ang) * rf * lr)));
              }
              float3 sOrig = sub3(hitPos, mul3s(rd, 0.02f));
              float3 delta = sub3(targetP, sOrig);
              float dist = sqrtf(dot3(delta, delta));
              float maxTrace = fmaxf(0.03f, dist - lr * 0.25f);
              if (maxTrace > 0.025f) {
                sRays += 1u;
                float3 srd = mul3s(delta, 1.0f / fmaxf(dist, 1e-6f));
                float3 sinv = safeInvDir(srd);
                float3 sneg = mul3(mul3s(sOrig, -1.0f), sinv);
                float T = 1.0f;
                traceShadowSubtree(u.bvhRoots.x, false, u.tuning.z, gaussians, bvhNodes, sOrig, srd, sinv, sneg, 0.02f, maxTrace, INVALID_NODE, isPortal, vWorld, fmaxf(0.75f, u.indigoShadow.w), T, bvhVisits, gTests);
                vis = T;
              }
            }
            lastT = hT; lastVis = vis; hasCached = true;
          }
          if (debugMode == 3u) {
            hitColor = make3(vis, vis, vis);
          } else {
            float3 gAlb = make3(gaussians[primIdx].albedoEmissive.x, gaussians[primIdx].albedoEmissive.y, gaussians[primIdx].albedoEmissive.z);
            float3 lDir, lIrr;
            if (isVolWorldB) {
              if (u.styleFlags.z == 6u || vibeBV == 2u) {
                lDir = norm3(make3(-0.32f, 0.80f, 0.50f));
                lIrr = make3(0.96f * 3.0f, 0.98f * 3.0f, 1.05f * 3.0f);
              } else {
                lDir = norm3(make3(0.45f, 0.78f, 0.42f));
                lIrr = make3(3.1f, 3.1f * 0.86f, 3.1f * 0.62f);
              }
            } else if (u.styleFlags.z == 5u) {
              lDir = norm3(make3(0.32f, 0.84f, -0.44f));
              lIrr = mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), u.lightColor.w * 0.85f);
            } else {
              float3 toL = sub3(make3(u.lightPos.x, u.lightPos.y, u.lightPos.z), hitPos);
              float d2 = fmaxf(1.0f, dot3(toL, toL));
              lDir = norm3(toL);
              lIrr = mul3s(make3(u.lightColor.x, u.lightColor.y, u.lightColor.z), u.lightColor.w / (1.0f + 0.032f * d2));
            }
            float cosT = dot3(rd, lDir);
            float gg = godRaysOn ? 0.54f : 0.35f;
            float gg2 = gg * gg;
            float phase = (1.0f - gg2) / (4.0f * PI_F * powf(fmaxf(0.05f, 1.0f + gg2 - 2.0f * gg * cosT), 1.5f));
            float visF = vis;
            float sGain = 1.65f;
            if (godRaysOn) {
              sGain = 1.45f + 1.15f * godRayStr;
              if (effModeV == 0u || effModeV == 3u) {
                visF = smoothstepf(0.16f, 0.28f, vis) * 0.42f + smoothstepf(0.56f, 0.70f, vis) * 0.58f;
              }
            }
            float3 scat = mul3s(lIrr, phase * sGain * visF);
            if (isPortal && !isVolWorldB && (portalFilterV == 0u || portalFilterV == 3u) && hitPos.z > PORTAL_CENTER_Z + 0.05f) {
              float3 pLightP = (u.styleFlags.z == 6u) ? make3(-0.85f, 3.30f, -3.45f) : make3(-0.25f, 2.85f, -3.45f);
              float3 toLB = sub3(pLightP, hitPos);
              float distB = sqrtf(dot3(toLB, toLB));
              float3 dirB = mul3s(toLB, 1.0f / fmaxf(distB, 1e-6f));
              if (dirB.z < -0.02f) {
                float tp = (PORTAL_CENTER_Z - hitPos.z) / dirB.z;
                if (tp > 0.02f && tp < distB) {
                  float hd = hexPortalDist(hitPos.x + dirB.x * tp - PORTAL_CENTER_X, hitPos.y + dirB.y * tp - PORTAL_CENTER_Y);
                  if (hd < PORTAL_RADIUS) {
                    float ap = 1.0f - smoothstepf(PORTAL_RADIUS - 0.10f, PORTAL_RADIUS, hd);
                    float pVis = 1.0f;
                    if ((u.renderParams.w & OPT_AREA_SHADOWS) != 0u) {
                      sRays += 1u;
                      pVis = traceCrossPortalShadowCuda(u, gaussians, bvhNodes, sub3(hitPos, mul3s(rd, 0.02f)), dirB, distB - 0.15f, tp, INVALID_NODE, nodeCount, bvhVisits, gTests);
                    }
                    float pVisSt = (effModeV == 0u) ? (smoothstepf(0.16f, 0.30f, pVis) * 0.38f + smoothstepf(0.56f, 0.72f, pVis) * 0.62f) : pVis;
                    float cT = dot3(rd, dirB);
                    float pPhase = (1.0f - 0.52f * 0.52f) / (4.0f * PI_F * powf(fmaxf(0.05f, 1.0f + 0.52f * 0.52f - 1.04f * cT), 1.5f));
                    float3 shaftRgb = (vibeBV == 2u) ? make3(0.98f, 0.96f, 1.02f) : (vibeBV == 1u ? make3(1.0f, 0.78f, 0.36f) : make3(0.24f, 0.92f, 1.0f));
                    float valveGain = (portalFilterV == 3u ? 4.4f : 2.6f) * (1.0f + 0.65f * godRayStr);
                    scat = add3(scat, mul3s(shaftRgb, ap * pVisSt * pPhase * valveGain));
                  }
                }
              }
            }
            if (u.styleFlags.z == 3u) {
              float3 d1 = sub3(make3(u.neon1PosInt.x, u.neon1PosInt.y, u.neon1PosInt.z), hitPos);
              float3 d2v = sub3(make3(u.neon2PosInt.x, u.neon2PosInt.y, u.neon2PosInt.z), hitPos);
              float p1 = 0.35f + 0.65f * fmaxf(dot3(rd, norm3(d1)), 0.0f);
              float p2 = 0.35f + 0.65f * fmaxf(dot3(rd, norm3(d2v)), 0.0f);
              scat = add3(scat, mul3s(make3(1.0f, 0.36f, 0.14f), u.neon1PosInt.w * 0.28f * p1 / (1.0f + 0.45f * dot3(d1, d1))));
              scat = add3(scat, mul3s(make3(0.08f, 0.85f, 0.95f), u.neon2PosInt.w * 0.28f * p2 / (1.0f + 0.45f * dot3(d2v, d2v))));
            } else if (isVolWorldB) {
              if (u.styleFlags.z == 6u) {
                float3 d1 = sub3(make3(0.96f, 1.88f, -3.38f), hitPos);
                scat = add3(scat, mul3s(make3(1.0f, 0.08f, 0.14f), 1.35f / (1.0f + 0.35f * dot3(d1, d1))));
              } else {
                float3 d1 = sub3(make3(-2.2f, 2.6f, -3.5f), hitPos);
                float3 d2v = sub3(make3(2.4f, 3.0f, -4.2f), hitPos);
                scat = add3(scat, mul3s(make3(0.05f, 0.94f, 1.0f), 1.2f / (1.0f + 0.35f * dot3(d1, d1))));
                scat = add3(scat, mul3s(make3(1.0f, 0.14f, 0.62f), 1.2f / (1.0f + 0.35f * dot3(d2v, d2v))));
              }
            } else if ((u.styleFlags.z == 0u || u.styleFlags.z == 2u || isPortal) && u.styleParams2.w > 0.01f) {
              float ng = (u.styleFlags.z == 2u ? 0.20f : 0.36f) * u.styleParams2.w;
              float3 d1 = sub3(make3(u.neon1PosInt.x, u.neon1PosInt.y, u.neon1PosInt.z), hitPos);
              float3 d2v = sub3(make3(u.neon2PosInt.x, u.neon2PosInt.y, u.neon2PosInt.z), hitPos);
              float p1 = 0.35f + 0.65f * fmaxf(dot3(rd, norm3(d1)), 0.0f);
              float p2 = 0.35f + 0.65f * fmaxf(dot3(rd, norm3(d2v)), 0.0f);
              float3 c1 = isPortal ? make3(0.08f, 0.92f, 0.72f) : make3(0.06f, 0.90f, 1.0f);
              float3 c2 = isPortal ? (u.styleFlags.z == 6u ? make3(1.0f, 0.12f, 0.20f) : make3(0.95f, 0.24f, 0.68f)) : make3(1.0f, 0.16f, 0.56f);
              scat = add3(scat, mul3s(c1, u.neon1PosInt.w * ng * p1 / (1.0f + 0.35f * fmaxf(0.5f, dot3(d1, d1)))));
              scat = add3(scat, mul3s(c2, u.neon2PosInt.w * ng * p2 / (1.0f + 0.35f * fmaxf(0.5f, dot3(d2v, d2v)))));
            }
            float3 ambM = (u.styleFlags.z == 0u || u.styleFlags.z == 2u)
              ? mul3s(make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z), 0.95f)
              : make3(0.09f, 0.12f, 0.19f);
            if (u.styleFlags.z == 3u) {
              ambM = make3(0.016f, 0.018f, 0.038f);
            } else if (isPortal) {
              ambM = isVolWorldB ? mul3s(make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z), 0.95f) : make3(0.025f, 0.075f, 0.088f);
            }
            uint32_t vibeV = isVolWorldB ? vibeBV : vibeAV;
            if (vibeV == 1u) ambM = make3(0.028f, 0.078f, 0.094f);
            else if (vibeV == 2u) {
              float lSc = dot3(scat, make3(0.299f, 0.587f, 0.114f));
              scat = mix3(make3(lSc, lSc, lSc), scat, 0.25f);
              ambM = make3(0.05f, 0.05f, 0.06f);
            } else if (vibeV == 3u) {
              scat = mul3s(scat, 0.78f);
              ambM = make3(0.045f, 0.055f, 0.11f);
            }
            if (godRaysOn && (effModeV == 0u || effModeV == 3u)) {
              ambM = mix3(ambM, mul3s(make3(u.indigoShadow.x, u.indigoShadow.y, u.indigoShadow.z), 1.15f), 0.55f * (1.0f - visF));
            }
            hitColor = mul3(gAlb, add3(scat, ambM));
          }
        }
        volColor = add3(volColor, mul3s(hitColor, volT * alpha));
        volT *= (1.0f - alpha);
        if (volT < 0.03f) break;
      }
    }
  }

  float3 bgCol = surfColor;
  if (surfT >= 0.001f) {
    bgCol = add3(bgCol, mul3s(evalSkyAndOrbCuda(u, ro, rd, 1e20f), surfT));
  }
  float3 finalCol = add3(volColor, mul3s(bgCol, volT));
  if (isPortal && debugMode == 0u) {
    float4 rg = evalPortalRimGlowCuda(ro, rd, tSurface + 0.08f, u.tuning.w, u.styleFlags.z == 6u);
    finalCol = add3(finalCol, mul3s(make3(rg.x, rg.y, rg.z), rg.w * volT));
  }

  if (debugMode == 4u) {
    float cost = clampf(static_cast<float>(prevBvh + bvhVisits) / 140.0f, 0.0f, 1.0f);
    float3 cL = make3(0.04f, 0.14f, 0.45f), cM = make3(0.12f, 0.82f, 0.45f), cH = make3(0.98f, 0.25f, 0.08f);
    finalCol = cost < 0.5f ? mix3(cL, cM, cost * 2.0f) : mix3(cM, cH, (cost - 0.5f) * 2.0f);
  } else if (debugMode == 5u) {
    float totalT = volT * surfT;
    finalCol = make3(1.0f - totalT, totalT * 0.45f, clampf(static_cast<float>(prevG + gTests) / 120.0f, 0.0f, 1.0f));
  }

  float accumDepth = fminf(tSurface, 100.0f);
  bool isWorldBPix = isPortal && (((gb.packedMat & (MAT_WORLD_B << 16u)) != 0u) || (tSurface >= 1e19f && skyWorld == 1u));
  float accumDepthSigned = isWorldBPix ? -fmaxf(0.02f, accumDepth) : accumDepth;
  if ((u.renderParams.w & OPT_ACCUMULATE) != 0u && u.renderParams.z > 0u) {
    float w = 1.0f / static_cast<float>(min(u.renderParams.z + 1u, 64u));
    float4 prev = accumBuf[pixelIdx];
    finalCol = mix3(make3(prev.x, prev.y, prev.z), finalCol, w);
  }
  accumBuf[pixelIdx] = make_float4(finalCol.x, finalCol.y, finalCol.z, accumDepthSigned);

  atomicAdd(&stats[1], sRays);
  atomicAdd(&stats[2], bvhVisits);
  atomicAdd(&stats[3], gTests);
}

__device__ __forceinline__ float4 sampleAccumBilinear(const float4* __restrict__ accumBuf, float uvX, float uvY, uint32_t w, uint32_t h) {
  float fx = clampf(uvX, 0.0f, 0.999999f) * static_cast<float>(w) - 0.5f;
  float fy = clampf(uvY, 0.0f, 0.999999f) * static_cast<float>(h) - 0.5f;
  uint32_t x0 = static_cast<uint32_t>(fmaxf(0.0f, floorf(fx)));
  uint32_t y0 = static_cast<uint32_t>(fmaxf(0.0f, floorf(fy)));
  uint32_t x1 = min(x0 + 1u, w - 1u);
  uint32_t y1 = min(y0 + 1u, h - 1u);
  float tx = clampf(fx - floorf(fx), 0.0f, 1.0f);
  float ty = clampf(fy - floorf(fy), 0.0f, 1.0f);

  float4 c00 = accumBuf[y0 * w + x0];
  float4 c10 = accumBuf[y0 * w + x1];
  float4 c01 = accumBuf[y1 * w + x0];
  float4 c11 = accumBuf[y1 * w + x1];
  return make_float4(
    mixf(mixf(c00.x, c10.x, tx), mixf(c01.x, c11.x, tx), ty),
    mixf(mixf(c00.y, c10.y, tx), mixf(c01.y, c11.y, tx), ty),
    mixf(mixf(c00.z, c10.z, tx), mixf(c01.z, c11.z, tx), ty),
    mixf(mixf(c00.w, c10.w, tx), mixf(c01.w, c11.w, tx), ty)
  );
}

__global__ void blitKernel(
  const Uniforms u,
  const float4* __restrict__ accumBuf,
  uint8_t* __restrict__ rgbOut
) {
  uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
  uint32_t w = u.renderParams.x, h = u.renderParams.y;
  if (gx >= w || gy >= h) return;

  float uvX = (static_cast<float>(gx) + 0.5f) / static_cast<float>(w);
  float uvY = (static_cast<float>(gy) + 0.5f) / static_cast<float>(h);
  float4 center = accumBuf[gy * w + gx];
  bool isPortalWorldB = center.w < 0.0f;
  float3 col = make3(center.x, center.y, center.z);

  uint32_t debugMode = u.renderParams2.y;
  uint32_t styleMode = u.styleFlags.x;
  uint32_t mask = u.styleFlags.y;
  bool isComic = debugMode == 0u && (styleMode == 0u || (styleMode == 1u && uvX >= u.styleParams2.z));
  uint32_t baseVibe = (mask >> 16u) & 7u;
  uint32_t worldBVibe = (mask >> 19u) & 7u;
  uint32_t effVibe = isPortalWorldB ? worldBVibe : baseVibe;

  if (isComic && (mask & STYLE_CMYK) != 0u && u.styleParams.w > 0.01f) {
    float depth = fminf(fabsf(center.w), 14.0f);
    float coc = clampf(fmaxf(0.0f, fabsf(depth - u.styleParams2.x) - 1.10f) * 0.20f, 0.0f, 1.0f) * u.styleParams.w;
    if (effVibe == 1u) {
      coc *= 0.18f;
    }
    if (coc > 0.02f) {
      float sx = (coc * 5.2f) / static_cast<float>(w);
      float sy = (coc * 5.2f * 0.38f) / static_cast<float>(h);
      float rS = sampleAccumBilinear(accumBuf, clampf(uvX + sx, 0.0f, 0.9999f), clampf(uvY + sy, 0.0f, 0.9999f), w, h).x;
      float bS = sampleAccumBilinear(accumBuf, clampf(uvX - sx, 0.0f, 0.9999f), clampf(uvY - sy, 0.0f, 0.9999f), w, h).z;
      col.x = mixf(col.x, rS, 0.85f);
      col.z = mixf(col.z, bS, 0.85f);
    }
  }

  if (debugMode == 0u) {
    float expScale = (isComic && effVibe == 3u) ? (u.tuning.x * 0.85f) : u.tuning.x;
    col = mul3s(col, expScale);
    col.x = clampf((col.x * (2.51f * col.x + 0.03f)) / (col.x * (2.43f * col.x + 0.59f) + 0.14f), 0.0f, 1.0f);
    col.y = clampf((col.y * (2.51f * col.y + 0.03f)) / (col.y * (2.43f * col.y + 0.59f) + 0.14f), 0.0f, 1.0f);
    col.z = clampf((col.z * (2.51f * col.z + 0.03f)) / (col.z * (2.43f * col.z + 0.59f) + 0.14f), 0.0f, 1.0f);
    if (isComic) {
      if (effVibe == 1u) {
        float wv = sinf(uvX * static_cast<float>(w) * 1.1f) * sinf(uvY * static_cast<float>(h) * 1.1f) * 0.012f;
        col = clamp3(make3(col.x * 1.03f + wv, col.y * 0.99f + wv, col.z * 0.93f + wv), 0.0f, 1.0f);
      } else if (effVibe == 2u) {
        col.x = smoothstepf(0.04f, 0.94f, col.x);
        col.y = smoothstepf(0.04f, 0.94f, col.y);
        col.z = smoothstepf(0.04f, 0.94f, col.z);
      } else if (effVibe == 3u) {
        float gr = sinf(uvX * static_cast<float>(w) * 0.85f + sinf(uvY * 42.0f)) * cosf(uvY * static_cast<float>(h) * 0.85f);
        float lumP = dot3(col, make3(0.299f, 0.587f, 0.114f));
        float paperMask = smoothstepf(0.08f, 0.65f, lumP);
        float3 paperMod = make3(
          1.0f + paperMask * (0.02f + gr * 0.028f),
          1.0f + paperMask * (-0.01f + gr * 0.028f),
          1.0f + paperMask * (-0.06f + gr * 0.028f)
        );
        col = clamp3(mul3(col, paperMod), 0.0f, 1.0f);
      }
    }
    col.x = powf(col.x, 1.0f / 2.2f);
    col.y = powf(col.y, 1.0f / 2.2f);
    col.z = powf(col.z, 1.0f / 2.2f);
  } else {
    col = clamp3(col, 0.0f, 1.0f);
    if (debugMode == 3u) {
      col.x = powf(col.x, 1.0f / 2.2f);
      col.y = powf(col.y, 1.0f / 2.2f);
      col.z = powf(col.z, 1.0f / 2.2f);
    }
  }

  if (styleMode == 1u && debugMode == 0u) {
    float hw = 1.6f / static_cast<float>(w);
    if (fabsf(uvX - u.styleParams2.y) < hw) col = mix3(col, make3(0.05f, 0.90f, 1.0f), 0.95f);
    else if (fabsf(uvX - u.styleParams2.z) < hw) col = mix3(col, make3(1.0f, 0.22f, 0.60f), 0.95f);
  }

  size_t outIdx = static_cast<size_t>(gy * w + gx) * 3ULL;
  rgbOut[outIdx]     = static_cast<uint8_t>(clampf(col.x * 255.0f + 0.5f, 0.0f, 255.0f));
  rgbOut[outIdx + 1] = static_cast<uint8_t>(clampf(col.y * 255.0f + 0.5f, 0.0f, 255.0f));
  rgbOut[outIdx + 2] = static_cast<uint8_t>(clampf(col.z * 255.0f + 0.5f, 0.0f, 255.0f));
}

// Persistent device state managed by C ABI for zero per-frame allocation
static Gaussian* d_gaussians = nullptr;
static size_t g_maxGaussBytes = 0;
static BVHNode* d_bvh = nullptr;
static size_t g_maxBvhBytes = 0;
static GBufferPixel* d_gbuf = nullptr;
static float4* d_accum = nullptr;
static uint8_t* d_rgb = nullptr;
static uint32_t* d_stats = nullptr;
static uint32_t g_maxW = 0, g_maxH = 0;
static cudaEvent_t ev0, ev1, ev2, ev3;
static bool g_initialized = false;

extern "C" {

int rt_init(uint32_t maxW, uint32_t maxH) {
  if (g_initialized) return 0;
  g_maxW = maxW;
  g_maxH = maxH;
  size_t maxPx = static_cast<size_t>(maxW) * static_cast<size_t>(maxH);
  if (cudaMalloc(&d_gbuf, maxPx * sizeof(GBufferPixel)) != cudaSuccess) return -1;
  if (cudaMalloc(&d_accum, maxPx * sizeof(float4)) != cudaSuccess) return -2;
  if (cudaMalloc(&d_rgb, maxPx * 3ULL) != cudaSuccess) return -3;
  if (cudaMalloc(&d_stats, 16) != cudaSuccess) return -4;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventCreate(&ev2);
  cudaEventCreate(&ev3);
  g_initialized = true;
  return 0;
}

int rt_upload_scene(const void* gaussPtr, uint32_t primCount, const void* bvhPtr, uint32_t nodeCount) {
  size_t gBytes = static_cast<size_t>(primCount) * sizeof(Gaussian);
  size_t bBytes = static_cast<size_t>(nodeCount) * sizeof(BVHNode);
  if (gBytes > g_maxGaussBytes) {
    if (d_gaussians) cudaFree(d_gaussians);
    g_maxGaussBytes = gBytes + (1ULL << 20);
    if (cudaMalloc(&d_gaussians, g_maxGaussBytes) != cudaSuccess) return -1;
  }
  if (bBytes > g_maxBvhBytes) {
    if (d_bvh) cudaFree(d_bvh);
    g_maxBvhBytes = bBytes + (1ULL << 19);
    if (cudaMalloc(&d_bvh, g_maxBvhBytes) != cudaSuccess) return -2;
  }
  if (cudaMemcpy(d_gaussians, gaussPtr, gBytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
  if (cudaMemcpy(d_bvh, bvhPtr, bBytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  return 0;
}

int rt_render_frame(
  const void* uniformsPtr,
  uint8_t* hostRgbOut,
  FrameStatsOut* hostStatsOut
) {
  if (!g_initialized || !d_gaussians || !d_bvh) return -1;
  Uniforms u;
  memcpy(&u, uniformsPtr, sizeof(Uniforms));
  uint32_t w = min(u.renderParams.x, g_maxW);
  uint32_t h = min(u.renderParams.y, g_maxH);
  u.renderParams.x = w;
  u.renderParams.y = h;
  if (w == 0 || h == 0) return -2;

  cudaMemset(d_stats, 0, 16);
  dim3 block(8, 8, 1);
  dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, 1);

  cudaEventRecord(ev0);
  primaryKernel<<<grid, block>>>(u, d_gaussians, d_bvh, d_gbuf, d_stats);
  cudaEventRecord(ev1);
  shadeKernel<<<grid, block>>>(u, d_gaussians, d_bvh, d_gbuf, d_stats);
  cudaEventRecord(ev2);
  volumetricKernel<<<grid, block>>>(u, d_gaussians, d_bvh, d_gbuf, d_accum, d_stats);
  cudaEventRecord(ev3);
  blitKernel<<<grid, block>>>(u, d_accum, d_rgb);

  if (cudaDeviceSynchronize() != cudaSuccess) return -3;

  float pMs = 0, sMs = 0, vMs = 0;
  cudaEventElapsedTime(&pMs, ev0, ev1);
  cudaEventElapsedTime(&sMs, ev1, ev2);
  cudaEventElapsedTime(&vMs, ev2, ev3);

  uint32_t hStats[4] = {0, 0, 0, 0};
  cudaMemcpy(hStats, d_stats, 16, cudaMemcpyDeviceToHost);
  cudaMemcpy(hostRgbOut, d_rgb, static_cast<size_t>(w) * h * 3ULL, cudaMemcpyDeviceToHost);

  hostStatsOut->gpuPassMs = pMs + sMs + vMs;
  hostStatsOut->primaryMs = pMs;
  hostStatsOut->shadeMs = sMs;
  hostStatsOut->volMs = vMs;
  hostStatsOut->primaryRays = hStats[0];
  hostStatsOut->shadowRays = hStats[1];
  hostStatsOut->bvhVisits = hStats[2];
  hostStatsOut->gTests = hStats[3];
  return 0;
}

void rt_free() {
  if (!g_initialized) return;
  if (d_gaussians) cudaFree(d_gaussians);
  if (d_bvh) cudaFree(d_bvh);
  if (d_gbuf) cudaFree(d_gbuf);
  if (d_accum) cudaFree(d_accum);
  if (d_rgb) cudaFree(d_rgb);
  if (d_stats) cudaFree(d_stats);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaEventDestroy(ev2);
  cudaEventDestroy(ev3);
  d_gaussians = nullptr; d_bvh = nullptr; d_gbuf = nullptr; d_accum = nullptr; d_rgb = nullptr; d_stats = nullptr;
  g_initialized = false;
}

} // extern "C"
