#pragma once

namespace af::native_shaders {

// Unified Root Signature across ALL native FG compute kernels:
//   b0: 16 DWORDs root constants (uint4 c[4])
//   t0: ByteAddressBuffer weights/constRes (root SRV)
//   t1: ByteAddressBuffer srcA (root SRV)
//   t2: ByteAddressBuffer srcB (root SRV)
//   u0: RWByteAddressBuffer dstA (root UAV)
//   t10..t19: DescriptorTable of 10 Texture SRVs
//   u10..u17: DescriptorTable of 8 Texture UAVs
//   s0: Linear Clamp sampler, s1: Point Clamp sampler
static const char* kCommonHeader = R"(
cbuffer CB : register(b0) { uint4 c0; uint4 c1; uint4 c2; uint4 c3; };
ByteAddressBuffer gConst : register(t0);
ByteAddressBuffer gSrcA  : register(t1);
ByteAddressBuffer gSrcB  : register(t2);
RWByteAddressBuffer gDst : register(u0);

SamplerState gSampLin : register(s0);
SamplerState gSampPt  : register(s1);

int4 quantI8(float4 v, float invQ) {
  return int4(round(clamp(v * invQ, -127.0f, 127.0f)));
}
uint packI8(int4 q) {
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}
uint quantPackI8(float4 v, float invQ) {
  return packI8(quantI8(v, invQ));
}
)";

// -----------------------------------------------------------------------------
// 1. Ingest + Front (luma pyramid L0..L4)
// Reads prev/cur eye textures (t10..t13: [prev_e0, cur_e0, prev_e1, cur_e1]),
// computes area-averaged RGB at W x H, converts to 2*luma - 1, and writes
// mip0..mip4 of RWTexture2DArray<float> u10..u14 (slices 0..2*eyes-1).
// c0 = (W, H, OW, OH), c1 = (eyes, asuint(lw0), asuint(lw1), asuint(lw2)),
// c2 = (asuint(lb), 0, 0, 0)
// Dispatch: ((W+31)/32, (H+31)/32, 2*eyes) with [numthreads(16, 16, 1)]
// -----------------------------------------------------------------------------
static const char* kIngestLumaPyrHLSL = R"(
Texture2D<float4> gIn0 : register(t10);
Texture2D<float4> gIn1 : register(t11);
Texture2D<float4> gIn2 : register(t12);
Texture2D<float4> gIn3 : register(t13);
RWTexture2DArray<float> gPyr0 : register(u10);
RWTexture2DArray<float> gPyr1 : register(u11);
RWTexture2DArray<float> gPyr2 : register(u12);
RWTexture2DArray<float> gPyr3 : register(u13);
RWTexture2DArray<float> gPyr4 : register(u14);

groupshared float sh[256];

[numthreads(16, 16, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint slice = wid.z;
  uint W = c0.x, H = c0.y, OW = c0.z, OH = c0.w;
  float3 lw = float3(asfloat(c1.y), asfloat(c1.z), asfloat(c1.w));
  float lb = asfloat(c2.x);
  uint li = lid.y * 16 + lid.x;
  uint x0 = wid.x * 32 + lid.x * 2;
  uint y0 = wid.y * 32 + lid.y * 2;

  float sx = (float)OW / (float)W;
  float sy = (float)OH / (float)H;

  float luma[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  [unroll] for (uint q = 0; q < 4; q++) {
    uint px = x0 + (q & 1);
    uint py = y0 + (q >> 1);
    if (px < W && py < H) {
      float fx0 = px * sx, fx1 = fx0 + sx;
      float fy0 = py * sy, fy1 = fy0 + sy;
      int ix0 = (int)floor(fx0), ix1 = min((int)ceil(fx1), (int)OW);
      int iy0 = (int)floor(fy0), iy1 = min((int)ceil(fy1), (int)OH);
      float3 acc = 0.0f;
      float ws = 0.0f;
      for (int ty = iy0; ty < iy1; ty++) {
        float wy = min(fy1, (float)(ty + 1)) - max(fy0, (float)ty);
        for (int tx = ix0; tx < ix1; tx++) {
          float wt = wy * (min(fx1, (float)(tx + 1)) - max(fx0, (float)tx));
          float3 rgb;
          if (slice == 0) rgb = gIn0.Load(int3(tx, ty, 0)).rgb;
          else if (slice == 1) rgb = gIn1.Load(int3(tx, ty, 0)).rgb;
          else if (slice == 2) rgb = gIn2.Load(int3(tx, ty, 0)).rgb;
          else rgb = gIn3.Load(int3(tx, ty, 0)).rgb;
          acc += rgb * wt;
          ws += wt;
        }
      }
      float y = lb + dot(acc / ws, lw);
      luma[q] = y;
      gPyr0[uint3(px, py, slice)] = y;
    }
  }
  float v1 = 0.25f * (luma[0] + luma[1] + luma[2] + luma[3]);
  sh[li] = v1;
  if ((x0 >> 1) < (W >> 1) && (y0 >> 1) < (H >> 1)) {
    gPyr1[uint3(x0 >> 1, y0 >> 1, slice)] = v1;
  }
  GroupMemoryBarrierWithGroupSync();

  bool on2 = (lid.x < 8 && lid.y < 8);
  float v2 = 0.0f;
  if (on2) {
    uint b = (2 * lid.y) * 16 + (2 * lid.x);
    v2 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 16] + sh[b + 17]);
    uint px2 = wid.x * 8 + lid.x, py2 = wid.y * 8 + lid.y;
    if (px2 < (W >> 2) && py2 < (H >> 2)) gPyr2[uint3(px2, py2, slice)] = v2;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on2) sh[lid.y * 8 + lid.x] = v2;
  GroupMemoryBarrierWithGroupSync();

  bool on3 = (lid.x < 4 && lid.y < 4);
  float v3 = 0.0f;
  if (on3) {
    uint b = (2 * lid.y) * 8 + (2 * lid.x);
    v3 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 8] + sh[b + 9]);
    uint px3 = wid.x * 4 + lid.x, py3 = wid.y * 4 + lid.y;
    if (px3 < (W >> 3) && py3 < (H >> 3)) gPyr3[uint3(px3, py3, slice)] = v3;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on3) sh[lid.y * 4 + lid.x] = v3;
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 2 && lid.y < 2) {
    uint b = (2 * lid.y) * 4 + (2 * lid.x);
    float v4 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 4] + sh[b + 5]);
    uint px4 = wid.x * 2 + lid.x, py4 = wid.y * 2 + lid.y;
    if (px4 < (W >> 4) && py4 < (H >> 4)) gPyr4[uint3(px4, py4, slice)] = v4;
  }
}
)";

// Fast path when OW == 2*W && OH == 2*H: each SampleLevel at texel-quad center is an exact 2x2 box average!
static const char* kIngestLumaPyr2xHLSL = R"(
Texture2D<float4> gIn0 : register(t10);
Texture2D<float4> gIn1 : register(t11);
Texture2D<float4> gIn2 : register(t12);
Texture2D<float4> gIn3 : register(t13);
RWTexture2DArray<float> gPyr0 : register(u10);
RWTexture2DArray<float> gPyr1 : register(u11);
RWTexture2DArray<float> gPyr2 : register(u12);
RWTexture2DArray<float> gPyr3 : register(u13);
RWTexture2DArray<float> gPyr4 : register(u14);

groupshared float sh[256];

[numthreads(16, 16, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint slice = wid.z;
  uint W = c0.x, H = c0.y;
  float3 lw = float3(asfloat(c1.y), asfloat(c1.z), asfloat(c1.w));
  float lb = asfloat(c2.x);
  uint li = lid.y * 16 + lid.x;
  uint x0 = wid.x * 32 + lid.x * 2;
  uint y0 = wid.y * 32 + lid.y * 2;
  float2 invN = 1.0f / float2((float)W, (float)H);

  float luma[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  if (x0 < W && y0 < H) {
    float2 uv00 = (float2((float)x0, (float)y0) + 0.5f) * invN;
    float2 uv10 = uv00 + float2(invN.x, 0.0f);
    float2 uv01 = uv00 + float2(0.0f, invN.y);
    float2 uv11 = uv00 + invN;
    float3 r00, r10, r01, r11;
    if (slice == 0) {
      r00 = gIn0.SampleLevel(gSampLin, uv00, 0).rgb;
      r10 = gIn0.SampleLevel(gSampLin, uv10, 0).rgb;
      r01 = gIn0.SampleLevel(gSampLin, uv01, 0).rgb;
      r11 = gIn0.SampleLevel(gSampLin, uv11, 0).rgb;
    } else if (slice == 1) {
      r00 = gIn1.SampleLevel(gSampLin, uv00, 0).rgb;
      r10 = gIn1.SampleLevel(gSampLin, uv10, 0).rgb;
      r01 = gIn1.SampleLevel(gSampLin, uv01, 0).rgb;
      r11 = gIn1.SampleLevel(gSampLin, uv11, 0).rgb;
    } else if (slice == 2) {
      r00 = gIn2.SampleLevel(gSampLin, uv00, 0).rgb;
      r10 = gIn2.SampleLevel(gSampLin, uv10, 0).rgb;
      r01 = gIn2.SampleLevel(gSampLin, uv01, 0).rgb;
      r11 = gIn2.SampleLevel(gSampLin, uv11, 0).rgb;
    } else {
      r00 = gIn3.SampleLevel(gSampLin, uv00, 0).rgb;
      r10 = gIn3.SampleLevel(gSampLin, uv10, 0).rgb;
      r01 = gIn3.SampleLevel(gSampLin, uv01, 0).rgb;
      r11 = gIn3.SampleLevel(gSampLin, uv11, 0).rgb;
    }
    luma[0] = lb + dot(r00, lw);
    luma[1] = lb + dot(r10, lw);
    luma[2] = lb + dot(r01, lw);
    luma[3] = lb + dot(r11, lw);
    gPyr0[uint3(x0 + 0, y0 + 0, slice)] = luma[0];
    gPyr0[uint3(x0 + 1, y0 + 0, slice)] = luma[1];
    gPyr0[uint3(x0 + 0, y0 + 1, slice)] = luma[2];
    gPyr0[uint3(x0 + 1, y0 + 1, slice)] = luma[3];
  }
  float v1 = 0.25f * (luma[0] + luma[1] + luma[2] + luma[3]);
  sh[li] = v1;
  if ((x0 >> 1) < (W >> 1) && (y0 >> 1) < (H >> 1)) {
    gPyr1[uint3(x0 >> 1, y0 >> 1, slice)] = v1;
  }
  GroupMemoryBarrierWithGroupSync();

  bool on2 = (lid.x < 8 && lid.y < 8);
  float v2 = 0.0f;
  if (on2) {
    uint b = (2 * lid.y) * 16 + (2 * lid.x);
    v2 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 16] + sh[b + 17]);
    uint px2 = wid.x * 8 + lid.x, py2 = wid.y * 8 + lid.y;
    if (px2 < (W >> 2) && py2 < (H >> 2)) gPyr2[uint3(px2, py2, slice)] = v2;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on2) sh[lid.y * 8 + lid.x] = v2;
  GroupMemoryBarrierWithGroupSync();

  bool on3 = (lid.x < 4 && lid.y < 4);
  float v3 = 0.0f;
  if (on3) {
    uint b = (2 * lid.y) * 8 + (2 * lid.x);
    v3 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 8] + sh[b + 9]);
    uint px3 = wid.x * 4 + lid.x, py3 = wid.y * 4 + lid.y;
    if (px3 < (W >> 3) && py3 < (H >> 3)) gPyr3[uint3(px3, py3, slice)] = v3;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on3) sh[lid.y * 4 + lid.x] = v3;
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 2 && lid.y < 2) {
    uint b = (2 * lid.y) * 4 + (2 * lid.x);
    float v4 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 4] + sh[b + 5]);
    uint px4 = wid.x * 2 + lid.x, py4 = wid.y * 2 + lid.y;
    if (px4 < (W >> 4) && py4 < (H >> 4)) gPyr4[uint3(px4, py4, slice)] = v4;
  }
}
)";

// Verification helper: builds pyr_alpha mip0..4 from planar fp32 RGB in gSrcA (in0/in1.bin)
// c0 = (W, H, eye, frameIdx), c1 = (slice, lw0, lw1, lw2), c2 = (lb, 0, 0, 0)
static const char* kIngestFromPlanarHLSL = R"(
RWTexture2DArray<float> gPyr0 : register(u10);
RWTexture2DArray<float> gPyr1 : register(u11);
RWTexture2DArray<float> gPyr2 : register(u12);
RWTexture2DArray<float> gPyr3 : register(u13);
RWTexture2DArray<float> gPyr4 : register(u14);

groupshared float sh[256];

[numthreads(16, 16, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y;
  uint n = W * H;
  uint slice = c1.x;
  float3 lw = float3(asfloat(c1.y), asfloat(c1.z), asfloat(c1.w));
  float lb = asfloat(c2.x);
  uint li = lid.y * 16 + lid.x;
  uint x0 = wid.x * 32 + lid.x * 2;
  uint y0 = wid.y * 32 + lid.y * 2;

  float luma[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  [unroll] for (uint q = 0; q < 4; q++) {
    uint px = x0 + (q & 1);
    uint py = y0 + (q >> 1);
    if (px < W && py < H) {
      uint idx = py * W + px;
      float3 rgb = float3(
        asfloat(gSrcA.Load(idx * 4)),
        asfloat(gSrcA.Load((n + idx) * 4)),
        asfloat(gSrcA.Load((2 * n + idx) * 4)));
      float y = lb + dot(rgb, lw);
      luma[q] = y;
      gPyr0[uint3(px, py, slice)] = y;
    }
  }
  float v1 = 0.25f * (luma[0] + luma[1] + luma[2] + luma[3]);
  sh[li] = v1;
  if ((x0 >> 1) < (W >> 1) && (y0 >> 1) < (H >> 1)) gPyr1[uint3(x0 >> 1, y0 >> 1, slice)] = v1;
  GroupMemoryBarrierWithGroupSync();

  bool on2 = (lid.x < 8 && lid.y < 8);
  float v2 = 0.0f;
  if (on2) {
    uint b = (2 * lid.y) * 16 + (2 * lid.x);
    v2 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 16] + sh[b + 17]);
    uint px2 = wid.x * 8 + lid.x, py2 = wid.y * 8 + lid.y;
    if (px2 < (W >> 2) && py2 < (H >> 2)) gPyr2[uint3(px2, py2, slice)] = v2;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on2) sh[lid.y * 8 + lid.x] = v2;
  GroupMemoryBarrierWithGroupSync();

  bool on3 = (lid.x < 4 && lid.y < 4);
  float v3 = 0.0f;
  if (on3) {
    uint b = (2 * lid.y) * 8 + (2 * lid.x);
    v3 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 8] + sh[b + 9]);
    uint px3 = wid.x * 4 + lid.x, py3 = wid.y * 4 + lid.y;
    if (px3 < (W >> 3) && py3 < (H >> 3)) gPyr3[uint3(px3, py3, slice)] = v3;
  }
  GroupMemoryBarrierWithGroupSync();
  if (on3) sh[lid.y * 4 + lid.x] = v3;
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 2 && lid.y < 2) {
    uint b = (2 * lid.y) * 4 + (2 * lid.x);
    float v4 = 0.25f * (sh[b] + sh[b + 1] + sh[b + 4] + sh[b + 5]);
    uint px4 = wid.x * 2 + lid.x, py4 = wid.y * 2 + lid.y;
    if (px4 < (W >> 4) && py4 < (H >> 4)) gPyr4[uint3(px4, py4, slice)] = v4;
  }
}
)";

// -----------------------------------------------------------------------------
// 2. Alpha Feature Pyramid (c0..c3)
// All 4 inputs (or 2 cur inputs when featCache=true) batched via wid.z = sliceIdx
// -----------------------------------------------------------------------------
// c0: 1->4, k=3, s=2, p=1, lrelu -> quantize & pack int8 (NC4HW in gDst)
// c0 = (inW, inH, outW, outH), c1 = (wByteOff, bByteOff, asuint(invQNext), asuint(slope))
// c2 = (pyrBase, pyrStep, dstByteOff, mipLevel), c3 = (dstStrideBytes, 0, 0, 0)
static const char* kAlphaC0HLSL = R"(
Texture2DArray<float> gPyr : register(t10);

groupshared float sh[18 * 18];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint inW = c0.x, inH = c0.y, outW = c0.z, outH = c0.w;
  uint slice = c2.x + wid.z * c2.y;
  uint mip = c2.w;
  uint li = lid.y * 8 + lid.x;

  // Load 18x18 input tile (for 8x8 s=2 output: input covers [wid*16 - 1 .. wid*16 + 16])
  int bx = (int)(wid.x * 16) - 1;
  int by = (int)(wid.y * 16) - 1;
  for (uint t = li; t < 324; t += 64) {
    int gx = bx + (int)(t % 18);
    int gy = by + (int)(t / 18);
    float v = 0.0f;
    if (gx >= 0 && gx < (int)inW && gy >= 0 && gy < (int)inH) {
      v = gPyr.Load(int4(gx, gy, (int)slice, (int)mip));
    }
    sh[t] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= outW || oy >= outH) return;

  uint wOff = c1.x;
  uint bOff = c1.y;
  float4 acc = asfloat(gConst.Load4(bOff));
  uint base = (lid.y * 2) * 18 + (lid.x * 2);
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      float iv = sh[base + ky * 18 + kx];
      uint tap = ky * 3 + kx;
      // wFloat layout: [oc, ic=0, tap] -> 4 floats at stride 9 floats
      float4 wt = float4(
        asfloat(gConst.Load(wOff + (0 * 9 + tap) * 4)),
        asfloat(gConst.Load(wOff + (1 * 9 + tap) * 4)),
        asfloat(gConst.Load(wOff + (2 * 9 + tap) * 4)),
        asfloat(gConst.Load(wOff + (3 * 9 + tap) * 4)));
      acc += iv * wt;
    }
  }
  float slope = asfloat(c1.w);
  acc = max(acc, acc * slope);
  // Match f16 intermediate rounding before quantizing for c1
  acc = float4(float16_t4(acc));
  uint dstBase = c2.z + wid.z * c3.x;
  gDst.Store(dstBase + (oy * outW + ox) * 4, quantPackI8(acc, asfloat(c1.z)));
}
)";

// Generic INT8 3x3 conv for small/medium cin4<=3, cout4<=4 (s=1 or s=2, padded NC4HW input -> packed int8 or f16 or snorm8 tex)
// Specialised clean shaders per task keep registers low and avoid branch overhead:

// Alpha c1: 4->4, k=3, s=1, i8 -> packed int8 (1 uint / px)
// c0 = (W, H, strideInBytes, strideOutBytes), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (sliceSrcOff, srcByteOff, dstByteOff, asuint(slope))
static const char* kAlphaC1I8HLSL = R"(
groupshared uint sh[100];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.y + wid.z * c0.z;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint v = 0;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      v = gSrcA.Load(srcBase + ((uint)gy * W + (uint)gx) * 4);
    }
    sh[t] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 acc = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint xv = sh[base + ky * 10 + kx];
      uint tap = ky * 3 + kx;
      uint4 wv = gConst.Load4(wOff + tap * 16);
      acc.x = dot4add_i8packed(xv, wv.x, acc.x);
      acc.y = dot4add_i8packed(xv, wv.y, acc.y);
      acc.z = dot4add_i8packed(xv, wv.z, acc.z);
      acc.w = dot4add_i8packed(xv, wv.w, acc.w);
    }
  }
  float4 sc = asfloat(gConst.Load4(c1.z));
  float4 bs = asfloat(gConst.Load4(c1.y));
  float4 r = float4(acc) * sc + bs;
  r = max(r, r * asfloat(c2.w));
  r = float4(float16_t4(r));
  uint dstBase = c2.z + wid.z * c0.w;
  gDst.Store(dstBase + (oy * W + ox) * 4, quantPackI8(r, asfloat(c1.w)));
}
)";

// Alpha c2: 4->12, k=3, s=2, i8 -> packed int8 (NC4HW, 3 uint groups)
// c0 = (inW, inH, outW, outH), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kAlphaC2I8HLSL = R"(
groupshared uint sh[18 * 18];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint inW = c0.x, inH = c0.y, outW = c0.z, outH = c0.w;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 16) - 1;
  int by = (int)(wid.y * 16) - 1;
  for (uint t = li; t < 324; t += 64) {
    int gx = bx + (int)(t % 18);
    int gy = by + (int)(t / 18);
    uint v = 0;
    if (gx >= 0 && gx < (int)inW && gy >= 0 && gy < (int)inH) {
      v = gSrcA.Load(srcBase + ((uint)gy * inW + (uint)gx) * 4);
    }
    sh[t] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= outW || oy >= outH) return;

  int4 a0 = 0, a1 = 0, a2 = 0;
  uint base = (lid.y * 2) * 18 + (lid.x * 2);
  uint wOff = c1.x;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint xv = sh[base + ky * 18 + kx];
      uint tap = ky * 3 + kx;
      uint4 wv0 = gConst.Load4(wOff + (0 * 9 + tap) * 16);
      uint4 wv1 = gConst.Load4(wOff + (1 * 9 + tap) * 16);
      uint4 wv2 = gConst.Load4(wOff + (2 * 9 + tap) * 16);
      a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
      a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
      a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
      a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
      a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
      a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
    }
  }
  float slope = asfloat(c3.x);
  float invQ = asfloat(c1.w);
  uint plane = outW * outH;
  uint pi = oy * outW + ox;
  uint dstBase = c2.y + wid.z * c2.w;

  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  r0 = float4(float16_t4(max(r0, r0 * slope)));
  gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(r0, invQ));

  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  r1 = float4(float16_t4(max(r1, r1 * slope)));
  gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(r1, invQ));

  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  r2 = float4(float16_t4(max(r2, r2 * slope)));
  gDst.Store(dstBase + (2 * plane + pi) * 4, quantPackI8(r2, invQ));
}
)";

// Alpha c3: 12->12, k=3, s=1, i8, tanh_snorm8 -> writes RWTexture2DArray<int4> (R8G8B8A8_SINT)
// 3 slices per input slice: sliceBase = (featBase + wid.z * featStep) * 3
// c0 = (W, H, srcByteOff, srcStrideBytes), c1 = (wOff, bOff, sOff, featBase), c2 = (featStep, 0, 0, 0)
static const char* kAlphaC3I8HLSL = R"(
RWTexture2DArray<int4> gOutFeat : register(u10);
groupshared uint sh[300];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c0.z + wid.z * c0.w;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 3;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      sh[sb + 0] = gSrcA.Load(srcBase + (0 * plane + idx) * 4);
      sh[sb + 1] = gSrcA.Load(srcBase + (1 * plane + idx) * 4);
      sh[sb + 2] = gSrcA.Load(srcBase + (2 * plane + idx) * 4);
    } else {
      sh[sb + 0] = 0; sh[sb + 1] = 0; sh[sb + 2] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0, a2 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 3;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 3; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * 3 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * (27 * 16) + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * (27 * 16) + wIdx);
        uint4 wv2 = gConst.Load4(wOff + 2 * (27 * 16) + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
      }
    }
  }
  uint sliceBase = (c1.w + wid.z * c2.x) * 3;
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));

  gOutFeat[uint3(ox, oy, sliceBase + 0)] = int4(round(clamp(tanh(clamp(r0, -20.0f, 20.0f)), -1.0f, 1.0f) * 127.0f));
  gOutFeat[uint3(ox, oy, sliceBase + 1)] = int4(round(clamp(tanh(clamp(r1, -20.0f, 20.0f)), -1.0f, 1.0f) * 127.0f));
  gOutFeat[uint3(ox, oy, sliceBase + 2)] = int4(round(clamp(tanh(clamp(r2, -20.0f, 20.0f)), -1.0f, 1.0f) * 127.0f));
}
)";

// -----------------------------------------------------------------------------
// 3. Tinit (prev_flow + feats[4] -> dTex at L4)
// 1 workgroup of 16x16=256 threads per (gx, gy, eye) cell!
// t10 = prev_flow (Texture2DArray<float2>, W/4 x H/4, eyes slices)
// t11 = feats[4] (Texture2DArray<float4>, R8G8B8A8_SNORM, 12 slices)
// u10 = dTexOut (RWTexture2DArray<float2>, W/64 x H/64, eyes slices)
// c0 = (prevW, prevH, gW, gH), c1 = (prevSliceOffset, curSliceOffset, gate, 0)
// -----------------------------------------------------------------------------
static const char* kTinitHLSL = R"(
Texture2DArray<float2> gPrevFlow : register(t10);
Texture2DArray<float4> gFeat4    : register(t11);
RWTexture2DArray<float2> gDOut   : register(u10);

groupshared float2 s_wsum[16];
groupshared float2 s_d0;
groupshared float3 s_cos1[3];
groupshared float3 s_cos0[3];

[numthreads(16, 16, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint prevW = c0.x, prevH = c0.y, gW = c0.z, gH = c0.w;
  uint gx = wid.x, gy = wid.y, eye = wid.z;
  uint li = lid.y * 16 + lid.x;

  uint fx = gx * 16 + lid.x;
  uint fy = gy * 16 + lid.y;
  float2 pf = gPrevFlow.Load(int4((int)fx, (int)fy, (int)eye, 0));
  float2 uv = (float2((float)fx - 2.0f * pf.x, (float)fy - 2.0f * pf.y) + 0.5f) / float2((float)prevW, (float)prevH);
  float2 warped = gPrevFlow.SampleLevel(gSampLin, float3(uv, (float)eye), 0);

  float2 wsum = WaveActiveSum(warped);
  uint lane = WaveGetLaneIndex();
  uint waveCount = (256 + WaveGetLaneCount() - 1) / WaveGetLaneCount();
  if (lane == 0) s_wsum[li / WaveGetLaneCount()] = wsum;
  GroupMemoryBarrierWithGroupSync();

  if (li == 0) {
    float2 tot = 0.0f;
    for (uint i = 0; i < waveCount; i++) tot += s_wsum[i];
    // The flow of the last frame feeds this one, so a broken value (NaN / Inf) must end here: a feature read at a NaN
    // coordinate gives a finite texel, the test below may then keep the NaN, and it stays on screen for seconds.
    s_d0 = any((asuint(tot) & 0x7f800000u) == 0x7f800000u) ? 0.0f : tot / 4096.0f;
  }
  GroupMemoryBarrierWithGroupSync();

  if (c1.z != 0 && li < 3) {
    float2 d0 = s_d0;
    float2 invSz = 1.0f / float2((float)gW, (float)gH);
    float2 uvp = (float2((float)gx - d0.x, (float)gy - d0.y) + 0.5f) * invSz;
    float2 uvn = (float2((float)gx + d0.x, (float)gy + d0.y) + 0.5f) * invSz;
    uint pSlice = (eye * 2 + c1.x) * 3 + li;
    uint cSlice = (eye * 2 + c1.y) * 3 + li;
    float4 wp = gFeat4.SampleLevel(gSampLin, float3(uvp, (float)pSlice), 0);
    float4 wn = gFeat4.SampleLevel(gSampLin, float3(uvn, (float)cSlice), 0);
    float4 a0 = gFeat4.Load(int4((int)gx, (int)gy, (int)pSlice, 0));
    float4 b0 = gFeat4.Load(int4((int)gx, (int)gy, (int)cSlice, 0));
    s_cos1[li] = float3(dot(wp, wn), dot(wp, wp), dot(wn, wn));
    s_cos0[li] = float3(dot(a0, b0), dot(a0, a0), dot(b0, b0));
  }
  GroupMemoryBarrierWithGroupSync();

  if (li == 0) {
    float2 d0 = s_d0;
    if (c1.z != 0) {
      float3 c1s = s_cos1[0] + s_cos1[1] + s_cos1[2];
      float3 c0s = s_cos0[0] + s_cos0[1] + s_cos0[2];
      float cos1 = c1s.x / max(sqrt(c1s.y) * sqrt(c1s.z), 1e-6f);
      float cos0 = c0s.x / max(sqrt(c0s.y) * sqrt(c0s.z), 1e-6f);
      if (!(cos1 > cos0)) d0 = 0.0f;
    }
    gDOut[uint3(gx, gy, eye)] = d0;
  }
}
)";

// -----------------------------------------------------------------------------
// 4. Fused Warp + Bicorr for coarse levels L4, L3, L2 (and L1/L0 pack variant)
// t10 = feats[l] (R8G8B8A8_SNORM, 12 slices), t11 = dTex (R32G32_FLOAT, eyes slices)
// c0 = (W, H, prevSliceOffset, curSliceOffset), c1 = (asuint(dMul), dstByteOff, dstStrideBytes, 0)
// Writes 3 uints/px (9ch bicorr snorm8 padded to 12ch) in NC4HW into gDst.
// -----------------------------------------------------------------------------
static const char* kWarpBicorrHLSL = R"(
Texture2DArray<float4> gFeat : register(t10);
Texture2DArray<float2> gDTex : register(t11);

groupshared float16_t4 shWp[100][3];
groupshared float16_t4 shWn[100][3];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint li = lid.y * 8 + lid.x;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  float2 invSz = 1.0f / float2((float)W, (float)H);
  float dMul = asfloat(c1.x);
  uint pBase = (eye * 2 + c0.z) * 3;
  uint cBase = (eye * 2 + c0.w) * 3;

  for (uint t = li; t < 100; t += 64) {
    int gx = clamp(bx + (int)(t % 10), 0, (int)W - 1);
    int gy = clamp(by + (int)(t / 10), 0, (int)H - 1);
    float2 uvBase = (float2((float)gx, (float)gy) + 0.5f) * invSz;
    float2 d = (dMul == 1.0f)
      ? gDTex.Load(int4(gx, gy, (int)eye, 0))
      : gDTex.SampleLevel(gSampLin, float3(uvBase, (float)eye), 0) * dMul;
    float2 uvp = (float2((float)gx - d.x, (float)gy - d.y) + 0.5f) * invSz;
    float2 uvn = (float2((float)gx + d.x, (float)gy + d.y) + 0.5f) * invSz;
    [unroll] for (uint s = 0; s < 3; s++) {
      shWp[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvp, (float)(pBase + s)), 0));
      shWn[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvn, (float)(cBase + s)), 0));
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  uint ly = lid.y + 1, lx = lid.x + 1;
  float corr[9];
  uint k = 0;
  [unroll] for (int dy = -1; dy <= 1; dy++) {
    [unroll] for (int dx = -1; dx <= 1; dx++) {
      uint ia = (uint)((int)ly - dy) * 10 + (uint)((int)lx - dx);
      uint ib = (uint)((int)ly + dy) * 10 + (uint)((int)lx + dx);
      float s = 0.0f;
      [unroll] for (uint g = 0; g < 3; g++) {
        s += dot(float4(shWp[ia][g]), float4(shWn[ib][g]));
      }
      corr[k++] = s * (1.0f / 12.0f);
    }
  }
  uint plane = W * H;
  uint pi = oy * W + ox;
  uint dstBase = c1.y + eye * c1.z;
  gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(float4(corr[0], corr[1], corr[2], corr[3]), 127.0f));
  gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(float4(corr[4], corr[5], corr[6], corr[7]), 127.0f));
  gDst.Store(dstBase + (2 * plane + pi) * 4, quantPackI8(float4(corr[8], 0.0f, 0.0f, 0.0f), 127.0f));
}
)";

// -----------------------------------------------------------------------------
// 4b. Fused Warp + Bicorr + multi_corr for coarse levels (SPIRE 1.7, 2026-12-27)
// Same bindings/constants as WarpBicorr, but a 12x12 tile (halo 2) and 17 channels:
//   ch 0..8  : r=1 bicorr (dy outer, dx inner)
//   ch 9..16 : stride-2 ring, offsets (dy, dx) in {-2,0,2}^2 minus (0,0), dy outer, dx inner
// Writes 5 uints/px (17ch snorm8 padded to 20ch) in NC4HW into gDst.
// -----------------------------------------------------------------------------
static const char* kWarpBicorrMsHLSL = R"(
Texture2DArray<float4> gFeat : register(t10);
Texture2DArray<float2> gDTex : register(t11);

groupshared float16_t4 shWp[144][3];
groupshared float16_t4 shWn[144][3];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint li = lid.y * 8 + lid.x;
  int bx = (int)(wid.x * 8) - 2;
  int by = (int)(wid.y * 8) - 2;
  float2 invSz = 1.0f / float2((float)W, (float)H);
  float dMul = asfloat(c1.x);
  uint pBase = (eye * 2 + c0.z) * 3;
  uint cBase = (eye * 2 + c0.w) * 3;

  for (uint t = li; t < 144; t += 64) {
    int gx = clamp(bx + (int)(t % 12), 0, (int)W - 1);
    int gy = clamp(by + (int)(t / 12), 0, (int)H - 1);
    float2 uvBase = (float2((float)gx, (float)gy) + 0.5f) * invSz;
    float2 d = (dMul == 1.0f)
      ? gDTex.Load(int4(gx, gy, (int)eye, 0))
      : gDTex.SampleLevel(gSampLin, float3(uvBase, (float)eye), 0) * dMul;
    float2 uvp = (float2((float)gx - d.x, (float)gy - d.y) + 0.5f) * invSz;
    float2 uvn = (float2((float)gx + d.x, (float)gy + d.y) + 0.5f) * invSz;
    [unroll] for (uint s = 0; s < 3; s++) {
      shWp[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvp, (float)(pBase + s)), 0));
      shWn[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvn, (float)(cBase + s)), 0));
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  uint ly = lid.y + 2, lx = lid.x + 2;
  float corr[20];
  uint k = 0;
  [unroll] for (int dy = -1; dy <= 1; dy++) {
    [unroll] for (int dx = -1; dx <= 1; dx++) {
      uint ia = (uint)((int)ly - dy) * 12 + (uint)((int)lx - dx);
      uint ib = (uint)((int)ly + dy) * 12 + (uint)((int)lx + dx);
      float s = 0.0f;
      [unroll] for (uint g = 0; g < 3; g++) s += dot(float4(shWp[ia][g]), float4(shWn[ib][g]));
      corr[k++] = s * (1.0f / 12.0f);
    }
  }
  [unroll] for (int ey = -2; ey <= 2; ey += 2) {
    [unroll] for (int ex = -2; ex <= 2; ex += 2) {
      if (ey == 0 && ex == 0) continue;
      uint ia = (uint)((int)ly - ey) * 12 + (uint)((int)lx - ex);
      uint ib = (uint)((int)ly + ey) * 12 + (uint)((int)lx + ex);
      float s = 0.0f;
      [unroll] for (uint g = 0; g < 3; g++) s += dot(float4(shWp[ia][g]), float4(shWn[ib][g]));
      corr[k++] = s * (1.0f / 12.0f);
    }
  }
  corr[17] = 0.0f; corr[18] = 0.0f; corr[19] = 0.0f;
  uint plane = W * H;
  uint pi = oy * W + ox;
  uint dstBase = c1.y + eye * c1.z;
  [unroll] for (uint q = 0; q < 5; q++) {
    gDst.Store(dstBase + (q * plane + pi) * 4,
               quantPackI8(float4(corr[q * 4 + 0], corr[q * 4 + 1], corr[q * 4 + 2], corr[q * 4 + 3]), 127.0f));
  }
}
)";

// -----------------------------------------------------------------------------
// 5. GammaC convs (L4, L3, L2):
//    gc0: 9(12)->16 (writes 4 uints int8)
//    gc1: 16->16 (writes 4 uints int8)
//    gc2: 16->16 (writes 4 float16_t4s = 8 uints f16)
//    gc3: 16->2 + residual d -> dTexOut (R32G32_FLOAT)
// -----------------------------------------------------------------------------
// Generic I8 3x3 conv for cout4=4, cin4 in {3, 4, 5}:
// c0 = (W, H, cin4, outMode: 0=packI8, 1=f16), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kConvI8_16OutHLSL = R"(
groupshared uint sh[100 * 5];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, cin4 = c0.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 5;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      for (uint wi = 0; wi < cin4; wi++) sh[sb + wi] = gSrcA.Load(srcBase + (wi * plane + idx) * 4);
    } else {
      for (uint wi = 0; wi < cin4; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  uint wStrideOg = 9 * cin4 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 5;
      uint tap = ky * 3 + kx;
      for (uint wi = 0; wi < cin4; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * cin4 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        uint4 wv2 = gConst.Load4(wOff + 2 * wStrideOg + wIdx);
        uint4 wv3 = gConst.Load4(wOff + 3 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
        a3.x = dot4add_i8packed(xv, wv3.x, a3.x); a3.y = dot4add_i8packed(xv, wv3.y, a3.y);
        a3.z = dot4add_i8packed(xv, wv3.z, a3.z); a3.w = dot4add_i8packed(xv, wv3.w, a3.w);
      }
    }
  }
  float slope = asfloat(c3.x);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  float4 r3 = float4(a3) * asfloat(gConst.Load4(c1.z + 48)) + asfloat(gConst.Load4(c1.y + 48));
  r0 = float4(float16_t4(max(r0, r0 * slope)));
  r1 = float4(float16_t4(max(r1, r1 * slope)));
  r2 = float4(float16_t4(max(r2, r2 * slope)));
  r3 = float4(float16_t4(max(r3, r3 * slope)));

  uint pi = oy * W + ox;
  uint dstBase = c2.y + wid.z * c2.w;
  if (c0.w == 0) {
    float invQ = asfloat(c1.w);
    gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(r0, invQ));
    gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(r1, invQ));
    gDst.Store(dstBase + (2 * plane + pi) * 4, quantPackI8(r2, invQ));
    gDst.Store(dstBase + (3 * plane + pi) * 4, quantPackI8(r3, invQ));
  } else {
    // Store 16 f16 channels as 4 packed float16_t4s (2 uints per pixel per group, NC4HW)
    uint4 p01 = uint4(f32tof16(r0.x) | (f32tof16(r0.y) << 16), f32tof16(r0.z) | (f32tof16(r0.w) << 16),
                      f32tof16(r1.x) | (f32tof16(r1.y) << 16), f32tof16(r1.z) | (f32tof16(r1.w) << 16));
    uint4 p23 = uint4(f32tof16(r2.x) | (f32tof16(r2.y) << 16), f32tof16(r2.z) | (f32tof16(r2.w) << 16),
                      f32tof16(r3.x) | (f32tof16(r3.y) << 16), f32tof16(r3.z) | (f32tof16(r3.w) << 16));
    gDst.Store2(dstBase + (0 * plane + pi) * 8, p01.xy);
    gDst.Store2(dstBase + (1 * plane + pi) * 8, p01.zw);
    gDst.Store2(dstBase + (2 * plane + pi) * 8, p23.xy);
    gDst.Store2(dstBase + (3 * plane + pi) * 8, p23.zw);
  }
}
)";

// GammaC out: 16(f16 NC4HW)->2 + d (sampled from t10 dTex * dMul) -> u10 dTexOut (R32G32_FLOAT)
// c0 = (W, H, srcByteOff, srcStrideBytes), c1 = (wOff, bOff, asuint(dMul), 0)
static const char* kGammaCOutHLSL = R"(
Texture2DArray<float2> gDTexIn  : register(t10);
RWTexture2DArray<float2> gDTexOut : register(u10);

groupshared float16_t4 sh[100 * 4];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c0.z + eye * c0.w;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 4;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      [unroll] for (uint g = 0; g < 4; g++) {
        uint2 pk = gSrcA.Load2(srcBase + (g * plane + idx) * 8);
        sh[sb + g] = float16_t4(f16tof32(pk.x), f16tof32(pk.x >> 16), f16tof32(pk.y), f16tof32(pk.y >> 16));
      }
    } else {
      [unroll] for (uint g = 0; g < 4; g++) sh[sb + g] = (float16_t4)0.0h;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  float2 acc = float2(asfloat(gConst.Load(c1.y)), asfloat(gConst.Load(c1.y + 4)));
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  // wFloat is [cout=2, cin=16, k=3, k=3]: oc0 at +0, oc1 at +16*9*4
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sb = (base + ky * 10 + kx) * 4;
      uint tap = ky * 3 + kx;
      [unroll] for (uint g = 0; g < 4; g++) {
        float4 xv = float4(sh[sb + g]);
        uint icBase = g * 4;
        float4 w0 = float4(
          asfloat(gConst.Load(wOff + ((0 * 16 + icBase + 0) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((0 * 16 + icBase + 1) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((0 * 16 + icBase + 2) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((0 * 16 + icBase + 3) * 9 + tap) * 4)));
        float4 w1 = float4(
          asfloat(gConst.Load(wOff + ((1 * 16 + icBase + 0) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((1 * 16 + icBase + 1) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((1 * 16 + icBase + 2) * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + ((1 * 16 + icBase + 3) * 9 + tap) * 4)));
        acc.x += dot(xv, w0);
        acc.y += dot(xv, w1);
      }
    }
  }
  float dMul = asfloat(c1.z);
  float2 uv = (float2((float)ox, (float)oy) + 0.5f) / float2((float)W, (float)H);
  float2 d = (dMul == 1.0f)
    ? gDTexIn.Load(int4((int)ox, (int)oy, (int)eye, 0))
    : gDTexIn.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * dMul;
  gDTexOut[uint3(ox, oy, eye)] = d + acc;
}
)";

// -----------------------------------------------------------------------------
// 6. Fine levels L1, L0: Fused Warp + Bicorr + Quantize-Pack [corr(9), wp(12), wn(12), d*0.25(2), pf(4), opt tflow(3)] -> 10 or 11 uints/px
// t10 = feats[l] (R8G8B8A8_SNORM), t11 = dTexIn (R32G32_FLOAT), t12 = pfTexIn (R16G16B16A16_FLOAT), t13 = dpTex (R32G32_FLOAT mips)
// c0 = (W, H, prevSliceOffset, curSliceOffset), c1 = (asuint(dMul), dstByteOff, dstStrideBytes, hasPf),
// c2 = (asuint(invQNext), hasTFlow, hasPrevFlow, dpMipLevel),
// c3 = (dstCtxByteOff, dstCtxStrideBytes, asuint(invQCtx), writeCtxIn)
// -----------------------------------------------------------------------------
static const char* kWarpBicorrPackHLSL = R"(
Texture2DArray<float4> gFeat   : register(t10);
Texture2DArray<float2> gDTex   : register(t11);
Texture2DArray<float4> gPfTex  : register(t12);
Texture2DArray<float2> gDpTex  : register(t13);

groupshared float16_t4 shWp[100][3];
groupshared float16_t4 shWn[100][3];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint li = lid.y * 8 + lid.x;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  float2 invSz = 1.0f / float2((float)W, (float)H);
  float dMul = asfloat(c1.x);
  uint pBase = (eye * 2 + c0.z) * 3;
  uint cBase = (eye * 2 + c0.w) * 3;

  float2 centerD = 0.0f;
  for (uint t = li; t < 100; t += 64) {
    int gx = clamp(bx + (int)(t % 10), 0, (int)W - 1);
    int gy = clamp(by + (int)(t / 10), 0, (int)H - 1);
    float2 uvBase = (float2((float)gx, (float)gy) + 0.5f) * invSz;
    float2 d = (dMul == 1.0f)
      ? gDTex.Load(int4(gx, gy, (int)eye, 0))
      : gDTex.SampleLevel(gSampLin, float3(uvBase, (float)eye), 0) * dMul;
    float2 uvp = (float2((float)gx - d.x, (float)gy - d.y) + 0.5f) * invSz;
    float2 uvn = (float2((float)gx + d.x, (float)gy + d.y) + 0.5f) * invSz;
    [unroll] for (uint s = 0; s < 3; s++) {
      shWp[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvp, (float)(pBase + s)), 0));
      shWn[t][s] = float16_t4(gFeat.SampleLevel(gSampLin, float3(uvn, (float)(cBase + s)), 0));
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  float2 uvSelf = (float2((float)ox, (float)oy) + 0.5f) * invSz;
  centerD = (dMul == 1.0f)
    ? gDTex.Load(int4((int)ox, (int)oy, (int)eye, 0))
    : gDTex.SampleLevel(gSampLin, float3(uvSelf, (float)eye), 0) * dMul;
  float4 pf = (c1.w != 0) ? gPfTex.SampleLevel(gSampLin, float3(uvSelf, (float)eye), 0) : (float4)0.0f;

  float3 tflow = 0.0f;
  if (c2.y != 0 && c2.z != 0) {
    float2 dPr = gDpTex.Load(int4((int)ox, (int)oy, (int)eye, (int)c2.w));
    if (dot(dPr, dPr) > 1e-4f) {
      float2 uvpPr = (float2((float)ox - dPr.x, (float)oy - dPr.y) + 0.5f) * invSz;
      float2 uvnPr = (float2((float)ox + dPr.x, (float)oy + dPr.y) + 0.5f) * invSz;
      float3 cPrAcc = 0.0f, c0Acc = 0.0f;
      [unroll] for (uint s = 0; s < 3; s++) {
        float4 wpPr = gFeat.SampleLevel(gSampLin, float3(uvpPr, (float)(pBase + s)), 0);
        float4 wnPr = gFeat.SampleLevel(gSampLin, float3(uvnPr, (float)(cBase + s)), 0);
        float4 fp0 = gFeat.Load(int4((int)ox, (int)oy, (int)(pBase + s), 0));
        float4 fn0 = gFeat.Load(int4((int)ox, (int)oy, (int)(cBase + s), 0));
        cPrAcc += float3(dot(wpPr, wnPr), dot(wpPr, wpPr), dot(wnPr, wnPr));
        c0Acc += float3(dot(fp0, fn0), dot(fp0, fp0), dot(fn0, fn0));
      }
      float cosPr = cPrAcc.x / max(sqrt(cPrAcc.y) * sqrt(cPrAcc.z), 1e-6f);
      float cos0 = c0Acc.x / max(sqrt(c0Acc.y) * sqrt(c0Acc.z), 1e-6f);
      if (cosPr > cos0 + 1e-3f) {
        float2 ddPr = clamp((dPr - centerD) * 0.25f, -4.0f, 4.0f);
        tflow = float3(ddPr.x, ddPr.y, cosPr);
      }
    }
  }

  uint ly = lid.y + 1, lx = lid.x + 1;
  uint ic = ly * 10 + lx;
  float corr[9];
  uint k = 0;
  [unroll] for (int dy = -1; dy <= 1; dy++) {
    [unroll] for (int dx = -1; dx <= 1; dx++) {
      uint ia = (uint)((int)ly - dy) * 10 + (uint)((int)lx - dx);
      uint ib = (uint)((int)ly + dy) * 10 + (uint)((int)lx + dx);
      float s = 0.0f;
      [unroll] for (uint g = 0; g < 3; g++) s += dot(float4(shWp[ia][g]), float4(shWn[ib][g]));
      // Match bicorr q8=1 snorm8 rounding before gamma0 quantization
      float cv = clamp(s * (1.0f / 12.0f), -1.0f, 1.0f);
      corr[k++] = round(cv * 127.0f) / 127.0f;
    }
  }

  float4 wp0 = float4(shWp[ic][0]), wp1 = float4(shWp[ic][1]), wp2 = float4(shWp[ic][2]);
  float4 wn0 = float4(shWn[ic][0]), wn1 = float4(shWn[ic][1]), wn2 = float4(shWn[ic][2]);

  float invQ = asfloat(c2.x);
  uint plane = W * H;
  uint pi = oy * W + ox;
  uint dstBase = c1.y + eye * c1.z;

  gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(float4(corr[0], corr[1], corr[2], corr[3]), invQ));
  gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(float4(corr[4], corr[5], corr[6], corr[7]), invQ));
  gDst.Store(dstBase + (2 * plane + pi) * 4, quantPackI8(float4(corr[8], wp0.x, wp0.y, wp0.z), invQ));
  gDst.Store(dstBase + (3 * plane + pi) * 4, quantPackI8(float4(wp0.w, wp1.x, wp1.y, wp1.z), invQ));
  gDst.Store(dstBase + (4 * plane + pi) * 4, quantPackI8(float4(wp1.w, wp2.x, wp2.y, wp2.z), invQ));
  gDst.Store(dstBase + (5 * plane + pi) * 4, quantPackI8(float4(wp2.w, wn0.x, wn0.y, wn0.z), invQ));
  gDst.Store(dstBase + (6 * plane + pi) * 4, quantPackI8(float4(wn0.w, wn1.x, wn1.y, wn1.z), invQ));
  gDst.Store(dstBase + (7 * plane + pi) * 4, quantPackI8(float4(wn1.w, wn2.x, wn2.y, wn2.z), invQ));
  gDst.Store(dstBase + (8 * plane + pi) * 4, quantPackI8(float4(wn2.w, centerD.x * 0.25f, centerD.y * 0.25f, pf.x), invQ));
  gDst.Store(dstBase + (9 * plane + pi) * 4, quantPackI8(float4(pf.y, pf.z, pf.w, (c2.y != 0) ? tflow.x : 0.0f), invQ));
  if (c2.y != 0) {
    gDst.Store(dstBase + (10 * plane + pi) * 4, quantPackI8(float4(tflow.y, tflow.z, 0.0f, 0.0f), invQ));
  }
  if (c3.w != 0) {
    float invQCtx = asfloat(c3.z);
    uint ctxBase = c3.x + eye * c3.y;
    gDst.Store(ctxBase + (0 * plane + pi) * 4, quantPackI8(float4(corr[0], corr[1], corr[2], corr[3]), invQCtx));
    gDst.Store(ctxBase + (1 * plane + pi) * 4, quantPackI8(float4(corr[4], corr[5], corr[6], corr[7]), invQCtx));
    gDst.Store(ctxBase + (2 * plane + pi) * 4, quantPackI8(float4(corr[8], centerD.x * 0.25f, centerD.y * 0.25f, pf.x), invQCtx));
    gDst.Store(ctxBase + (3 * plane + pi) * 4, quantPackI8(float4(pf.y, pf.z, pf.w, tflow.x), invQCtx));
    if (c2.y != 0) {
      gDst.Store(ctxBase + (4 * plane + pi) * 4, quantPackI8(float4(tflow.y, tflow.z, 0.0f, 0.0f), invQCtx));
    }
  }
}
)";

// Gamma0: 39(40)->8 or 42(44)->8 (tflow), k=3, i8 -> packed int8 (2 uints/px, quantized by gamma1.qin)
// c0 = (W, H, cin4=10|11, 0), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kGamma0I8HLSL = R"(
groupshared uint sh[100 * 11];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y;
  bool g11 = c0.z > 10;  // 42(44)ch with tflow (SPIRE 1.7: 8ch fine gamma + temporal flow)
  uint cin4 = g11 ? 11u : 10u;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 11;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      [unroll] for (uint wi = 0; wi < 10; wi++) sh[sb + wi] = gSrcA.Load(srcBase + (wi * plane + idx) * 4);
      sh[sb + 10] = g11 ? gSrcA.Load(srcBase + (10 * plane + idx) * 4) : 0u;
    } else {
      [unroll] for (uint wi = 0; wi < 11; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  uint wStrideOg = 9 * cin4 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 11;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 11; wi++) {
        if (wi == 10 && !g11) break;
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * cin4 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
      }
    }
  }
  float slope = asfloat(c3.x);
  float invQ = asfloat(c1.w);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  r0 = float4(float16_t4(max(r0, r0 * slope)));
  r1 = float4(float16_t4(max(r1, r1 * slope)));

  uint pi = oy * W + ox;
  uint dstBase = c2.y + wid.z * c2.w;
  gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(r0, invQ));
  gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(r1, invQ));
}
)";

// Gamma1: 8->8, k=3, i8 -> writes f16 (2 float16_t4s per px, NC4HW)
// c0 = (W, H, 0, 0), c1 = (wOff, bOff, sOff, 0),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kGamma1I8HLSL = R"(
groupshared uint sh[100 * 2];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 2;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      sh[sb + 0] = gSrcA.Load(srcBase + (0 * plane + idx) * 4);
      sh[sb + 1] = gSrcA.Load(srcBase + (1 * plane + idx) * 4);
    } else {
      sh[sb + 0] = 0; sh[sb + 1] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  uint wStrideOg = 9 * 2 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 2;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 2; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * 2 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
      }
    }
  }
  float slope = asfloat(c3.x);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  r0 = max(r0, r0 * slope);
  r1 = max(r1, r1 * slope);

  uint pi = oy * W + ox;
  uint dstBase = c2.y + wid.z * c2.w;
  uint2 p0 = uint2(f32tof16(r0.x) | (f32tof16(r0.y) << 16), f32tof16(r0.z) | (f32tof16(r0.w) << 16));
  uint2 p1 = uint2(f32tof16(r1.x) | (f32tof16(r1.y) << 16), f32tof16(r1.z) | (f32tof16(r1.w) << 16));
  gDst.Store2(dstBase + (0 * plane + pi) * 8, p0);
  gDst.Store2(dstBase + (1 * plane + pi) * 8, p1);
}
)";

// Gamma2 out: 8(f16 NC4HW)->6 + residual d (from t10 dTex * dMul) -> u10 dTexOut (R32G32_FLOAT), optional u11 pfOut (R16G16B16A16_FLOAT)
// c0 = (W, H, srcByteOff, srcStrideBytes), c1 = (wOff, bOff, asuint(dMul), writePf)
static const char* kGammaOutHLSL = R"(
Texture2DArray<float2> gDTexIn   : register(t10);
RWTexture2DArray<float2> gDTexOut  : register(u10);
RWTexture2DArray<float4> gPfTexOut : register(u11);

groupshared float16_t4 sh[100 * 2];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c0.z + eye * c0.w;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 2;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      uint2 pk0 = gSrcA.Load2(srcBase + (0 * plane + idx) * 8);
      uint2 pk1 = gSrcA.Load2(srcBase + (1 * plane + idx) * 8);
      sh[sb + 0] = float16_t4(f16tof32(pk0.x), f16tof32(pk0.x >> 16), f16tof32(pk0.y), f16tof32(pk0.y >> 16));
      sh[sb + 1] = float16_t4(f16tof32(pk1.x), f16tof32(pk1.x >> 16), f16tof32(pk1.y), f16tof32(pk1.y >> 16));
    } else {
      sh[sb + 0] = (float16_t4)0.0h;
      sh[sb + 1] = (float16_t4)0.0h;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  uint nOut = (c1.w != 0) ? 6u : 2u;
  float acc[6];
  [unroll] for (uint oc = 0; oc < 6; oc++) acc[oc] = (oc < nOut) ? asfloat(gConst.Load(c1.y + oc * 4)) : 0.0f;

  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sb = (base + ky * 10 + kx) * 2;
      uint tap = ky * 3 + kx;
      float4 xv0 = float4(sh[sb + 0]);
      float4 xv1 = float4(sh[sb + 1]);
      for (uint oc = 0; oc < nOut; oc++) {
        uint ocBase = oc * 8 * 9;
        float4 w0 = float4(
          asfloat(gConst.Load(wOff + (ocBase + 0 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 1 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 2 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 3 * 9 + tap) * 4)));
        float4 w1 = float4(
          asfloat(gConst.Load(wOff + (ocBase + 4 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 5 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 6 * 9 + tap) * 4)),
          asfloat(gConst.Load(wOff + (ocBase + 7 * 9 + tap) * 4)));
        acc[oc] += dot(xv0, w0) + dot(xv1, w1);
      }
    }
  }
  float2 uv = (float2((float)ox, (float)oy) + 0.5f) / float2((float)W, (float)H);
  float dMul = asfloat(c1.z);
  float2 d = (dMul == 1.0f)
    ? gDTexIn.Load(int4((int)ox, (int)oy, (int)eye, 0))
    : gDTexIn.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * dMul;
  float2 dNew = d + float2(acc[0], acc[1]);
  if (any((asuint(dNew) & 0x7f800000u) == 0x7f800000u)) dNew = 0.0f;  // see kTinitHLSL
  gDTexOut[uint3(ox, oy, eye)] = dNew;
  if (c1.w != 0) {
    gPfTexOut[uint3(ox, oy, eye)] = float4(float16_t4(acc[2], acc[3], acc[4], acc[5]));
  }
}
)";

// -----------------------------------------------------------------------------
// 7. Fused RefineUpStem (refine_up_in + refineStem 50->16, lrelu, quantize int8)
// Uses 16 threads per s=4 cell (4 cells per 64-thread workgroup) + WaveReadLaneAt butterfly!
// Zero groupshared, zero barriers, hardware SampleLevel on pyr0 and flow_grid!
// Dispatch: ((w4 + 3) / 4, h4, eyes) with [numthreads(64, 1, 1)]
// t10 = pyr0 (R16_FLOAT Texture2DArray, 4 slices), t11 = flow_grid (R32G32_FLOAT, eyes slices)
// c0 = (w4, h4, prevSliceOffset, curSliceOffset), c1 = (wOff, bOff, asuint(invQNext), asuint(slope)),
// c2 = (dstByteOff, dstStrideBytes, 0, 0)
// -----------------------------------------------------------------------------
static const char* kRefineUpStemHLSL = R"(
Texture2DArray<float>  gPyr0     : register(t10);
Texture2DArray<float2> gFlowGrid : register(t11);

groupshared float3 s_v[4][16];
groupshared float2 s_gf[4];
groupshared float  s_out[4][16];

[numthreads(64, 1, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint w4 = c0.x, h4 = c0.y, eye = wid.z;
  uint li = lid.x;
  uint cellInWg = li >> 4;     // 0..3
  uint sub = li & 15;          // 0..15 (4x4 subpixel in cell)
  uint cx = wid.x * 4 + cellInWg;
  uint cy = wid.y;
  bool valid = (cx < w4 && cy < h4);

  float3 v = 0.0f;
  if (valid) {
    uint sx = sub & 3, sy = sub >> 2;
    uint x = cx * 4 + sx, y = cy * 4 + sy;
    uint W = w4 * 4, H = h4 * 4;
    float2 uvG = (float2((float)x + 0.5f, (float)y + 0.5f) * 0.25f) / float2((float)w4, (float)h4);
    float2 flow = gFlowGrid.SampleLevel(gSampLin, float3(uvG, (float)eye), 0) * 4.0f;
    float2 invFull = 1.0f / float2((float)W, (float)H);
    float2 uvp = (float2((float)x - flow.x, (float)y - flow.y) + 0.5f) * invFull;
    float2 uvn = (float2((float)x + flow.x, (float)y + flow.y) + 0.5f) * invFull;
    float y0 = gPyr0.SampleLevel(gSampLin, float3(uvp, (float)(eye * 2 + c0.z)), 0);
    float y1 = gPyr0.SampleLevel(gSampLin, float3(uvn, (float)(eye * 2 + c0.w)), 0);
    v = float3(y0, y1, abs(y0 - y1));
    if (sub == 0) s_gf[cellInWg] = gFlowGrid.Load(int4((int)cx, (int)cy, (int)eye, 0));
  }
  s_v[cellInWg][sub] = v;
  GroupMemoryBarrierWithGroupSync();

  // All 64 threads active: each thread sub=0..15 computes output channel k=sub
  if (valid) {
    uint k = sub;
    uint wOff = c1.x, bOff = c1.y;
    uint kb = wOff + k * 50 * 4;
    float2 gf = s_gf[cellInWg];
    float s = asfloat(gConst.Load(bOff + k * 4))
            + asfloat(gConst.Load(kb + 48 * 4)) * gf.x
            + asfloat(gConst.Load(kb + 49 * 4)) * gf.y;
    if (c2.z != 0) s += asfloat(gConst.Load(c2.w + k * 4)) * asfloat(c3.x);
    [unroll] for (uint q = 0; q < 16; q++) {
      float3 vq = s_v[cellInWg][q];
      s += asfloat(gConst.Load(kb + (0 + q) * 4)) * vq.x
         + asfloat(gConst.Load(kb + (16 + q) * 4)) * vq.y
         + asfloat(gConst.Load(kb + (32 + q) * 4)) * vq.z;
    }
    s_out[cellInWg][k] = max(s, s * asfloat(c1.w));
  }
  GroupMemoryBarrierWithGroupSync();

  if (valid && sub < 4) {
    float4 r = float4(s_out[cellInWg][sub * 4 + 0], s_out[cellInWg][sub * 4 + 1],
                      s_out[cellInWg][sub * 4 + 2], s_out[cellInWg][sub * 4 + 3]);
    uint plane = w4 * h4;
    uint dstBase = c2.x + eye * c2.y;
    gDst.Store(dstBase + (sub * plane + cy * w4 + cx) * 4, quantPackI8(r, asfloat(c1.z)));
  }
}
)";

// -----------------------------------------------------------------------------
// 8. Fused RefineBody1 (16->16 k=3 i8) + RefineOut (16->20 k=1) + UpTail (PixelShuffle 2x2)
// Reads 4 packed int8 uints from gSrcA (t112 output), computes 16ch lrelu in registers,
// applies 16->20 1x1 conv in registers, writes flowDeltaS2 (W/2 x H/2 R16G16B16A16_FLOAT)
// and maskDeltaS2 (W/2 x H/2 R16_FLOAT).
// c0 = (w4, h4, srcByteOff, srcStrideBytes), c1 = (w1Off, b1Off, s1Off, wOutOff),
// c2 = (bOutOff, asuint(slope), 0, 0)
// -----------------------------------------------------------------------------
static const char* kRefineBody1OutTailHLSL = R"(
RWTexture2DArray<float4> gFlowDeltaS2 : register(u10);
RWTexture2DArray<float>  gMaskDeltaS2 : register(u11);

groupshared uint sh[100 * 4];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c0.z + eye * c0.w;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 4;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      [unroll] for (uint wi = 0; wi < 4; wi++) sh[sb + wi] = gSrcA.Load(srcBase + (wi * plane + idx) * 4);
    } else {
      [unroll] for (uint wi = 0; wi < 4; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint base = lid.y * 10 + lid.x;
  uint w1Off = c1.x;
  uint wStrideOg = 9 * 4 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 4;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 4; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * 4 + wi) * 16;
        uint4 wv0 = gConst.Load4(w1Off + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(w1Off + 1 * wStrideOg + wIdx);
        uint4 wv2 = gConst.Load4(w1Off + 2 * wStrideOg + wIdx);
        uint4 wv3 = gConst.Load4(w1Off + 3 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
        a3.x = dot4add_i8packed(xv, wv3.x, a3.x); a3.y = dot4add_i8packed(xv, wv3.y, a3.y);
        a3.z = dot4add_i8packed(xv, wv3.z, a3.z); a3.w = dot4add_i8packed(xv, wv3.w, a3.w);
      }
    }
  }
  float slope = asfloat(c2.y);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  float4 r3 = float4(a3) * asfloat(gConst.Load4(c1.z + 48)) + asfloat(gConst.Load4(c1.y + 48));
  r0 = float4(float16_t4(max(r0, r0 * slope)));
  r1 = float4(float16_t4(max(r1, r1 * slope)));
  r2 = float4(float16_t4(max(r2, r2 * slope)));
  r3 = float4(float16_t4(max(r3, r3 * slope)));

  // 1x1 conv 16 -> 20 directly in registers, then PixelShuffle 2x2 into s=2 textures:
  // Channels: 0..3 -> df.x, 4..7 -> df.y, 8..11 -> df.z, 12..15 -> df.w, 16..19 -> dmask
  uint wOut = c1.w, bOut = c2.x;
  float o[20];
  [unroll] for (uint oc = 0; oc < 20; oc++) {
    uint wo = wOut + oc * 16 * 4;
    float s = asfloat(gConst.Load(bOut + oc * 4));
    s += dot(r0, asfloat(gConst.Load4(wo + 0)));
    s += dot(r1, asfloat(gConst.Load4(wo + 16)));
    s += dot(r2, asfloat(gConst.Load4(wo + 32)));
    s += dot(r3, asfloat(gConst.Load4(wo + 48)));
    o[oc] = s;
  }
  [unroll] for (uint sy = 0; sy < 2; sy++) {
    [unroll] for (uint sx = 0; sx < 2; sx++) {
      uint sub = sy * 2 + sx;
      uint tx = ox * 2 + sx, ty = oy * 2 + sy;
      gFlowDeltaS2[uint3(tx, ty, eye)] = float4(float16_t4(o[0 + sub], o[4 + sub], o[8 + sub], o[12 + sub]));
      gMaskDeltaS2[uint3(tx, ty, eye)] = (float)float16_t(o[16 + sub]);
    }
  }
}
)";

// -----------------------------------------------------------------------------
// 9. Hardware-Sampled Composite (OW x OH, batched over both eyes via wid.z)
// t10..t13: [prev_e0, cur_e0, prev_e1, cur_e1] (external ring textures)
// t14: flowGridTex (R32G32_FLOAT), t15: flowDeltaS2 (R16G16B16A16_FLOAT), t16: maskDeltaS2 (R16_FLOAT)
// u10..u11: [out_e0, out_e1] (RWTexture2D<unorm float4>)
// c0 = (W, H, OW, OH), c1 = (asuint(rule), asuint(alpha), asuint(maskBias), 0)
// -----------------------------------------------------------------------------
static const char* kNativeCompositeHLSL = R"(
Texture2D<float4>       gPrev0 : register(t10);
Texture2D<float4>       gCur0  : register(t11);
Texture2D<float4>       gPrev1 : register(t12);
Texture2D<float4>       gCur1  : register(t13);
Texture2DArray<float2>  gFlowG : register(t14);
Texture2DArray<float4>  gFlowD : register(t15);
Texture2DArray<float>   gMaskD : register(t16);
RWTexture2D<unorm float4> gOut0 : register(u10);
RWTexture2D<unorm float4> gOut1 : register(u11);

#ifdef SR_ONCE
// SR once per app frame (2027-01-03; Vulkan only, NativeCompositeOnce.spv): gPrev / gCur are the two upscaled real frames.
// The previous one still has its own pose: c2, c3 = this eye's homography, uv in the current pose -> uv in it (h22 = 1).
// c1.w: bit 0 = the previous frame was turned (af_d3d11_bridge.cpp kWarpHLSL), rest = the eye. The frames FG saw (gTurned,
// the turned previous one) say in their alpha where the turn found nothing to take and used the current frame: so do we.
Texture2D<float4>       gTurned0 : register(t17);
Texture2D<float4>       gTurned1 : register(t18);
float3 cubic(Texture2D<float4> t, float2 uv) {  // Catmull-Rom without its four corners (under 1 % of the weight), 5 taps
  float2 sz;
  t.GetDimensions(sz.x, sz.y);
  float2 p = uv * sz, c = floor(p - 0.5f) + 0.5f, f = p - c;
  float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f)), w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
  float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f)), w3 = f * f * (-0.5f + 0.5f * f);
  float2 w12 = w1 + w2, p0 = (c - 1.0f) / sz, p3 = (c + 2.0f) / sz, p12 = (c + w2 / w12) / sz;
  float a = w12.x * w12.y, b0 = w12.x * w0.y, b1 = w12.x * w3.y, b2 = w0.x * w12.y, b3 = w3.x * w12.y;
  float3 s = t.SampleLevel(gSampLin, p12, 0).rgb * a;
  s += t.SampleLevel(gSampLin, float2(p12.x, p0.y), 0).rgb * b0;
  s += t.SampleLevel(gSampLin, float2(p12.x, p3.y), 0).rgb * b1;
  s += t.SampleLevel(gSampLin, float2(p0.x, p12.y), 0).rgb * b2;
  s += t.SampleLevel(gSampLin, float2(p3.x, p12.y), 0).rgb * b3;
  return saturate(s / (a + b0 + b1 + b2 + b3));
}
float3 previous(Texture2D<float4> prev, Texture2D<float4> cur, Texture2D<float4> turned, float2 uv) {
  uv = saturate(uv);
  if ((c1.w & 1u) != 0 && turned.SampleLevel(gSampLin, uv, 0).a < 0.999f) return cubic(cur, uv);
  float4 h0 = asfloat(c2), h1 = asfloat(c3);
  float3 p = float3(h0.x * uv.x + h0.y * uv.y + h0.z, h0.w * uv.x + h1.x * uv.y + h1.y, h1.z * uv.x + h1.w * uv.y + 1.0f);
  return cubic(prev, p.xy / p.z);
}
#define PREV(e, uv) previous(gPrev##e, gCur##e, gTurned##e, uv)
#define CUR(e, uv) cubic(gCur##e, uv)
#define CUR_HERE(e) gCur##e[g.xy].rgb  // the output's size, so this pixel: no filter needed
#define EYE(z) ((z) + (c1.w >> 1))
#else
#define PREV(e, uv) gPrev##e.SampleLevel(gSampLin, uv, 0).rgb
#define CUR(e, uv) gCur##e.SampleLevel(gSampLin, uv, 0).rgb
#define CUR_HERE(e) CUR(e, uv)
#define EYE(z) (z)
#endif

[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  uint W = c0.x, H = c0.y, OW = c0.z, OH = c0.w;
  if (g.x >= OW || g.y >= OH) return;
  uint eye = EYE(g.z);
  float rule = asfloat(c1.x);
  float alpha = asfloat(c1.y);
  float maskBias = asfloat(c1.z);

  float2 uv = (float2(g.xy) + 0.5f) / float2((float)OW, (float)OH);
  float2 size = float2((float)W, (float)H);
  float2 q = uv * size - 0.5f;

  // Sample flow_grid (s=4) and flow_delta/mask_delta (s=2) with hardware bilinear
  float2 gf = gFlowG.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * 4.0f;
  float4 df = gFlowD.SampleLevel(gSampLin, float3(uv, (float)eye), 0);
  float4 flow = float4(-gf.x, -gf.y, gf.x, gf.y) + df;

  // t != 0.5 (fg_vsync): the flows are made for the middle frame. The point at pixel q at time alpha was at
  // x = q - (2 alpha - 1) * fn(x) at the middle time (fn = flow.zw, two fixed-point steps); the flows and mask are
  // read there, not at q, else a boundary between differently moving regions picks up the neighbour's flow and
  // looks bent. Same as the WebGPU display (Youtube_MLSR src/fg/interp.ts, VRFG scripts/eval_mfg.py 12/02: t = 3/4
  // boundary PSNR +0.58 dB, nothing worse); t = 0.5 is unchanged.
  float2 uvy = uv;
  const float k = 2.0f * alpha - 1.0f;
  if (abs(k) > 1e-4f) {
    float2 qs = q;
    [unroll] for (int it = 0; it < 2; it++) {
      qs = q - k * flow.zw;
      uvy = (qs + 0.5f) / size;
      gf = gFlowG.SampleLevel(gSampLin, float3(uvy, (float)eye), 0) * 4.0f;
      df = gFlowD.SampleLevel(gSampLin, float3(uvy, (float)eye), 0);
      flow = float4(-gf.x, -gf.y, gf.x, gf.y) + df;
    }
  }
  float m0 = clamp(gMaskD.SampleLevel(gSampLin, float3(uvy, (float)eye), 0) + maskBias, 0.0f, 1.0f);

  float2 f0 = flow.xy * (2.0f * alpha);
  float2 f1 = flow.zw * (2.0f * (1.0f - alpha));
  float w0 = (1.0f - alpha) * m0;
  float w1 = alpha * (1.0f - m0);
  float m0_t = w0 / max(w0 + w1, 1e-6f);
  float2 p0 = q + f0;
  float2 p1 = q + f1;
  float2 uv0 = (p0 + 0.5f) / size;
  float2 uv1 = (p1 + 0.5f) / size;

  float16_t3 a, b, pa = 0.0h, pb = 0.0h;
  if (eye == 0) {
    a = float16_t3(PREV(0, uv0));
    b = float16_t3(CUR(0, uv1));
    if (rule > 0.0f) {
      pa = float16_t3(PREV(0, uv));
      pb = float16_t3(CUR_HERE(0));
    }
  } else {
    a = float16_t3(PREV(1, uv0));
    b = float16_t3(CUR(1, uv1));
    if (rule > 0.0f) {
      pa = float16_t3(PREV(1, uv));
      pb = float16_t3(CUR_HERE(1));
    }
  }

  float2 d0 = max(0.0f, max(-p0, p0 - (size - 1.0f)));
  float2 d1 = max(0.0f, max(-p1, p1 - (size - 1.0f)));
  float16_t v0 = saturate(1.0h - (float16_t)max(d0.x, d0.y) * 0.5h);
  float16_t v1 = saturate(1.0h - (float16_t)max(d1.x, d1.y) * 0.5h);
  float16_t m = saturate((float16_t)m0_t + 0.5h * (v0 - v1));
  float16_t3 col = lerp(b, a, m);

  if (rule > 0.0f) {
    float16_t3 d = abs(pb - pa);
    float16_t s = max(0.0h, 1.0h - (d.x + d.y + d.z) / (float16_t)(3.0f * rule));
    col = lerp(col, lerp(pa, pb, (float16_t)alpha), s);
  }
  if (eye == 0) gOut0[g.xy] = float4(float3(col), 1.0f);
  else gOut1[g.xy] = float4(float3(col), 1.0f);
}
)";

// -----------------------------------------------------------------------------
// 10. Verification helper: materializes W x H planar flow (4ch) and mask (1ch) into gDst
// c0 = (W, H, maskOffsetBytes, eyeStrideFlowBytes), c1 = (eyeStrideMaskBytes, asuint(maskBias), 0, 0)
// -----------------------------------------------------------------------------
static const char* kVerifyFlowMaskHLSL = R"(
Texture2DArray<float2> gFlowG : register(t10);
Texture2DArray<float4> gFlowD : register(t11);
Texture2DArray<float>  gMaskD : register(t12);

[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  uint W = c0.x, H = c0.y, eye = g.z;
  if (g.x >= W || g.y >= H) return;
  float2 uv = (float2(g.xy) + 0.5f) / float2((float)W, (float)H);
  float2 gf = gFlowG.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * 4.0f;
  float4 df = gFlowD.SampleLevel(gSampLin, float3(uv, (float)eye), 0);
  float4 flow = float4(-gf.x, -gf.y, gf.x, gf.y) + df;
  float mask = clamp(gMaskD.SampleLevel(gSampLin, float3(uv, (float)eye), 0) + asfloat(c1.y), 0.0f, 1.0f);

  uint plane = W * H;
  uint pi = g.y * W + g.x;
  uint fBase = eye * c0.w;
  gDst.Store(fBase + (0 * plane + pi) * 4, asuint(flow.x));
  gDst.Store(fBase + (1 * plane + pi) * 4, asuint(flow.y));
  gDst.Store(fBase + (2 * plane + pi) * 4, asuint(flow.z));
  gDst.Store(fBase + (3 * plane + pi) * 4, asuint(flow.w));
  gDst.Store(c0.z + eye * c1.x + pi * 4, asuint(mask));
}
)";

// -----------------------------------------------------------------------------
// 11. Temporal multi-level helpers (PrepareDp0 pyramid + TemporalGate)
// -----------------------------------------------------------------------------
// Compute d_p0 = warp(prev_flow, -2 * prev_flow) at L0 (W/4 x H/4) and downsample mips 0..3 (L0..L3)
// t10 = prevFlow (W/4 x H/4), u10..u13 = dpTex mip 0..3
// c0 = (w0, h0, w1, h1), c1 = (w2, h2, w3, h3)
// Dispatch: ((w0+15)/16, (h0+15)/16, eyes) with [numthreads(16, 16, 1)]
static const char* kPrepareDp0HLSL = R"(
Texture2DArray<float2>   gPrevFlow : register(t10);
RWTexture2DArray<float2> gDp0      : register(u10);
RWTexture2DArray<float2> gDp1      : register(u11);
RWTexture2DArray<float2> gDp2      : register(u12);
RWTexture2DArray<float2> gDp3      : register(u13);

groupshared float2 s_dp0[256];
groupshared float2 s_dp1[64];
groupshared float2 s_dp2[16];

[numthreads(16, 16, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint w0 = c0.x, h0 = c0.y, eye = wid.z;
  uint fx = wid.x * 16 + lid.x, fy = wid.y * 16 + lid.y;
  float2 d0 = 0.0f;
  if (fx < w0 && fy < h0) {
    float2 pf = gPrevFlow.Load(int4((int)fx, (int)fy, (int)eye, 0));
    float2 uv = (float2((float)fx - 2.0f * pf.x, (float)fy - 2.0f * pf.y) + 0.5f) / float2((float)w0, (float)h0);
    d0 = gPrevFlow.SampleLevel(gSampLin, float3(uv, (float)eye), 0);
    gDp0[uint3(fx, fy, eye)] = d0;
  }
  s_dp0[lid.y * 16 + lid.x] = d0;
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 8 && lid.y < 8) {
    uint bx = lid.x * 2, by = lid.y * 2;
    float2 v = (s_dp0[by * 16 + bx] + s_dp0[by * 16 + bx + 1] +
                s_dp0[(by + 1) * 16 + bx] + s_dp0[(by + 1) * 16 + bx + 1]) * 0.125f;
    s_dp1[lid.y * 8 + lid.x] = v;
    uint x1 = wid.x * 8 + lid.x, y1 = wid.y * 8 + lid.y;
    if (x1 < c0.z && y1 < c0.w) gDp1[uint3(x1, y1, eye)] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 4 && lid.y < 4) {
    uint bx = lid.x * 2, by = lid.y * 2;
    float2 v = (s_dp1[by * 8 + bx] + s_dp1[by * 8 + bx + 1] +
                s_dp1[(by + 1) * 8 + bx] + s_dp1[(by + 1) * 8 + bx + 1]) * 0.125f;
    s_dp2[lid.y * 4 + lid.x] = v;
    uint x2 = wid.x * 4 + lid.x, y2 = wid.y * 4 + lid.y;
    if (x2 < c1.x && y2 < c1.y) gDp2[uint3(x2, y2, eye)] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  if (lid.x < 2 && lid.y < 2) {
    uint bx = lid.x * 2, by = lid.y * 2;
    float2 v = (s_dp2[by * 4 + bx] + s_dp2[by * 4 + bx + 1] +
                s_dp2[(by + 1) * 4 + bx] + s_dp2[(by + 1) * 4 + bx + 1]) * 0.125f;
    uint x3 = wid.x * 2 + lid.x, y3 = wid.y * 2 + lid.y;
    if (x3 < c1.z && y3 < c1.w) gDp3[uint3(x3, y3, eye)] = v;
  }
}
)";

// Temporal gate per level: chooses d_pr (if nz && c_pr > c_0 + 1e-3 && c_pr >= c_up - margin) vs upsampled d_prev*2
// t10 = feats[l] (R8G8B8A8_SNORM), t11 = dPrevTex (R32G32_FLOAT), t12 = dpTex (R32G32_FLOAT mips)
// u10 = dGatedTex[l] (R32G32_FLOAT)
// c0 = (lw, lh, prevSliceOffset, curSliceOffset), c1 = (dpMipLevel, asuint(margin), 0, 0)
static const char* kTemporalGateHLSL = R"(
Texture2DArray<float4>   gFeat    : register(t10);
Texture2DArray<float2>   gDPrev   : register(t11);
Texture2DArray<float2>   gDpTex   : register(t12);
RWTexture2DArray<float2> gDGated  : register(u10);

[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  uint W = c0.x, H = c0.y, eye = g.z;
  if (g.x >= W || g.y >= H) return;
  float2 invSz = 1.0f / float2((float)W, (float)H);
  float2 uv = (float2(g.xy) + 0.5f) * invSz;
  float2 dUp = gDPrev.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * 2.0f;
  float2 dPr = gDpTex.Load(int4((int)g.x, (int)g.y, (int)eye, (int)c1.x));
  float2 dOut = dUp;

  if (dot(dPr, dPr) > 1e-4f) {
    uint pBase = (eye * 2 + c0.z) * 3;
    uint cBase = (eye * 2 + c0.w) * 3;
    float2 uvpU = (float2((float)g.x - dUp.x, (float)g.y - dUp.y) + 0.5f) * invSz;
    float2 uvnU = (float2((float)g.x + dUp.x, (float)g.y + dUp.y) + 0.5f) * invSz;
    float2 uvpP = (float2((float)g.x - dPr.x, (float)g.y - dPr.y) + 0.5f) * invSz;
    float2 uvnP = (float2((float)g.x + dPr.x, (float)g.y + dPr.y) + 0.5f) * invSz;
    float3 cUp = 0.0f, cPr = 0.0f, c0s = 0.0f;
    [unroll] for (uint s = 0; s < 3; s++) {
      float4 wpu = gFeat.SampleLevel(gSampLin, float3(uvpU, (float)(pBase + s)), 0);
      float4 wnu = gFeat.SampleLevel(gSampLin, float3(uvnU, (float)(cBase + s)), 0);
      float4 wpp = gFeat.SampleLevel(gSampLin, float3(uvpP, (float)(pBase + s)), 0);
      float4 wnp = gFeat.SampleLevel(gSampLin, float3(uvnP, (float)(cBase + s)), 0);
      float4 fp0 = gFeat.Load(int4((int)g.x, (int)g.y, (int)(pBase + s), 0));
      float4 fn0 = gFeat.Load(int4((int)g.x, (int)g.y, (int)(cBase + s), 0));
      cUp += float3(dot(wpu, wnu), dot(wpu, wpu), dot(wnu, wnu));
      cPr += float3(dot(wpp, wnp), dot(wpp, wpp), dot(wnp, wnp));
      c0s += float3(dot(fp0, fn0), dot(fp0, fp0), dot(fn0, fn0));
    }
    float cosUp = cUp.x / max(sqrt(cUp.y) * sqrt(cUp.z), 1e-6f);
    float cosPr = cPr.x / max(sqrt(cPr.y) * sqrt(cPr.z), 1e-6f);
    float cos0 = c0s.x / max(sqrt(c0s.y) * sqrt(c0s.z), 1e-6f);
    if (cosPr > cos0 + 1e-3f && cosPr >= cosUp - asfloat(c1.y)) {
      dOut = dPr;
    }
  }
  gDGated[uint3(g.xy, eye)] = dOut;
}
)";

// -----------------------------------------------------------------------------
// 12. ContextBranch + Gamma(ch=16) shaders
// -----------------------------------------------------------------------------
// Stride-2 I8 3x3 conv 16->16, p=1, lrelu -> packI8 (4 uints/px)
// c0 = (inW, inH, outW, outH), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kConvI8_16_S2HLSL = R"(
groupshared uint sh[289 * 4];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint inW = c0.x, inH = c0.y, outW = c0.z, outH = c0.w;
  uint inPlane = inW * inH, outPlane = outW * outH;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 16) - 1;
  int by = (int)(wid.y * 16) - 1;
  for (uint t = li; t < 289; t += 64) {
    int gx = bx + (int)(t % 17);
    int gy = by + (int)(t / 17);
    uint sb = t * 4;
    if (gx >= 0 && gx < (int)inW && gy >= 0 && gy < (int)inH) {
      uint idx = (uint)gy * inW + (uint)gx;
      [unroll] for (uint wi = 0; wi < 4; wi++) sh[sb + wi] = gSrcA.Load(srcBase + (wi * inPlane + idx) * 4);
    } else {
      [unroll] for (uint wi = 0; wi < 4; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= outW || oy >= outH) return;

  int4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint wOff = c1.x;
  uint wStrideOg = 9 * 4 * 16;
  uint sx0 = lid.x * 2, sy0 = lid.y * 2;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = ((sy0 + ky) * 17 + (sx0 + kx)) * 4;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 4; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * 4 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        uint4 wv2 = gConst.Load4(wOff + 2 * wStrideOg + wIdx);
        uint4 wv3 = gConst.Load4(wOff + 3 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
        a3.x = dot4add_i8packed(xv, wv3.x, a3.x); a3.y = dot4add_i8packed(xv, wv3.y, a3.y);
        a3.z = dot4add_i8packed(xv, wv3.z, a3.z); a3.w = dot4add_i8packed(xv, wv3.w, a3.w);
      }
    }
  }
  float slope = asfloat(c3.x);
  float invQ = asfloat(c1.w);
  float4 f0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 f1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  float4 f2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  float4 f3 = float4(a3) * asfloat(gConst.Load4(c1.z + 48)) + asfloat(gConst.Load4(c1.y + 48));
  f0 = float4(float16_t4(max(f0, f0 * slope)));
  f1 = float4(float16_t4(max(f1, f1 * slope)));
  f2 = float4(float16_t4(max(f2, f2 * slope)));
  f3 = float4(float16_t4(max(f3, f3 * slope)));

  uint pi = oy * outW + ox;
  uint dstBase = c2.y + wid.z * c2.w;
  gDst.Store(dstBase + (0 * outPlane + pi) * 4, quantPackI8(f0, invQ));
  gDst.Store(dstBase + (1 * outPlane + pi) * 4, quantPackI8(f1, invQ));
  gDst.Store(dstBase + (2 * outPlane + pi) * 4, quantPackI8(f2, invQ));
  gDst.Store(dstBase + (3 * outPlane + pi) * 4, quantPackI8(f3, invQ));
}
)";

// ContextBranch up1: bilinear2x(gSrcA f16 16ch @ W4xH4) + gSrcB(i8 16ch @ W2xH2) -> 32->16 k=3 s=1 lrelu -> f16 NC4HW @ W2xH2
// c0 = (W2, H2, W4, H4), c1 = (wOff, bOff, sOff, asuint(invQ)),
// c2 = (srcAByteOff, srcBByteOff, dstByteOff, srcAStrideBytes),
// c3 = (srcBStrideBytes, dstStrideBytes, asuint(slope), asuint(x2ScaleRatio))
static const char* kCtxUp1HLSL = R"(
groupshared uint sh[100 * 8];

float4 unpackI8Vec(uint pk) {
  int4 q = int4(int(pk << 24) >> 24, int(pk << 16) >> 24, int(pk << 8) >> 24, int(pk) >> 24);
  return float4(q);
}

float4 loadF16G(ByteAddressBuffer buf, uint base, uint plane, uint g, uint idx) {
  uint2 pk = buf.Load2(base + (g * plane + idx) * 8);
  return float4(f16tof32(pk.x), f16tof32(pk.x >> 16), f16tof32(pk.y), f16tof32(pk.y >> 16));
}

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W2 = c0.x, H2 = c0.y, W4 = c0.z, H4 = c0.w;
  uint plane2 = W2 * H2, plane4 = W4 * H4;
  uint li = lid.y * 8 + lid.x;
  uint srcABase = c2.x + wid.z * c2.w;
  uint srcBBase = c2.y + wid.z * c3.x;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  float invQ = asfloat(c1.w);
  float x2Ratio = asfloat(c3.w);

  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 8;
    if (gx >= 0 && gx < (int)W2 && gy >= 0 && gy < (int)H2) {
      float fx = ((float)gx + 0.5f) * 0.5f - 0.5f;
      float fy = ((float)gy + 0.5f) * 0.5f - 0.5f;
      int ix0 = (int)floor(fx), iy0 = (int)floor(fy);
      float wx = fx - (float)ix0, wy = fy - (float)iy0;
      int ix1 = min(ix0 + 1, (int)W4 - 1), iy1 = min(iy0 + 1, (int)H4 - 1);
      ix0 = clamp(ix0, 0, (int)W4 - 1); iy0 = clamp(iy0, 0, (int)H4 - 1);
      uint i00 = (uint)iy0 * W4 + (uint)ix0, i10 = (uint)iy0 * W4 + (uint)ix1;
      uint i01 = (uint)iy1 * W4 + (uint)ix0, i11 = (uint)iy1 * W4 + (uint)ix1;
      uint idx2 = (uint)gy * W2 + (uint)gx;
      [unroll] for (uint g = 0; g < 4; g++) {
        float4 v00 = loadF16G(gSrcA, srcABase, plane4, g, i00);
        float4 v10 = loadF16G(gSrcA, srcABase, plane4, g, i10);
        float4 v01 = loadF16G(gSrcA, srcABase, plane4, g, i01);
        float4 v11 = loadF16G(gSrcA, srcABase, plane4, g, i11);
        float4 u2 = lerp(lerp(v00, v10, wx), lerp(v01, v11, wx), wy);
        sh[sb + g] = quantPackI8(u2, invQ);
        uint x2pk = gSrcB.Load(srcBBase + (g * plane2 + idx2) * 4);
        sh[sb + 4 + g] = (x2Ratio == 1.0f) ? x2pk : quantPackI8(unpackI8Vec(x2pk), x2Ratio);
      }
    } else {
      [unroll] for (uint wi = 0; wi < 8; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W2 || oy >= H2) return;

  int4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  uint wStrideOg = 9 * 8 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 8;
      uint tap = ky * 3 + kx;
      [unroll] for (uint wi = 0; wi < 8; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * 8 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        uint4 wv2 = gConst.Load4(wOff + 2 * wStrideOg + wIdx);
        uint4 wv3 = gConst.Load4(wOff + 3 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
        a3.x = dot4add_i8packed(xv, wv3.x, a3.x); a3.y = dot4add_i8packed(xv, wv3.y, a3.y);
        a3.z = dot4add_i8packed(xv, wv3.z, a3.z); a3.w = dot4add_i8packed(xv, wv3.w, a3.w);
      }
    }
  }
  float slope = asfloat(c3.z);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  r0 = max(r0, r0 * slope);
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  r1 = max(r1, r1 * slope);
  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  r2 = max(r2, r2 * slope);
  float4 r3 = float4(a3) * asfloat(gConst.Load4(c1.z + 48)) + asfloat(gConst.Load4(c1.y + 48));
  r3 = max(r3, r3 * slope);

  uint pi = oy * W2 + ox;
  uint dstBase = c2.z + wid.z * c3.y;
  uint4 p01 = uint4(f32tof16(r0.x) | (f32tof16(r0.y) << 16), f32tof16(r0.z) | (f32tof16(r0.w) << 16),
                    f32tof16(r1.x) | (f32tof16(r1.y) << 16), f32tof16(r1.z) | (f32tof16(r1.w) << 16));
  uint4 p23 = uint4(f32tof16(r2.x) | (f32tof16(r2.y) << 16), f32tof16(r2.z) | (f32tof16(r2.w) << 16),
                    f32tof16(r3.x) | (f32tof16(r3.y) << 16), f32tof16(r3.z) | (f32tof16(r3.w) << 16));
  gDst.Store2(dstBase + (0 * plane2 + pi) * 8, p01.xy);
  gDst.Store2(dstBase + (1 * plane2 + pi) * 8, p01.zw);
  gDst.Store2(dstBase + (2 * plane2 + pi) * 8, p23.xy);
  gDst.Store2(dstBase + (3 * plane2 + pi) * 8, p23.zw);
}
)";

// ContextBranch out (k=1 i8, bilinear2x input from gSrcA f16 @ W2xH2) + residual h (gSrcB f16 @ W1xH1) -> quantPackI8
// c0 = (W1, H1, W2, H2), c1 = (wOff, bOff, sOff, asuint(invQCtxOut)),
// c2 = (srcAByteOff, srcBByteOff, dstByteOff, srcAStrideBytes),
// c3 = (srcBStrideBytes, dstStrideBytes, asuint(invQNext), 0)
static const char* kCtxOutAddHLSL = R"(
float4 loadF16G(ByteAddressBuffer buf, uint base, uint plane, uint g, uint idx) {
  uint2 pk = buf.Load2(base + (g * plane + idx) * 8);
  return float4(f16tof32(pk.x), f16tof32(pk.x >> 16), f16tof32(pk.y), f16tof32(pk.y >> 16));
}

[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  uint W1 = c0.x, H1 = c0.y, W2 = c0.z, H2 = c0.w;
  if (g.x >= W1 || g.y >= H1) return;
  uint plane1 = W1 * H1, plane2 = W2 * H2;
  uint srcABase = c2.x + g.z * c2.w;
  uint srcBBase = c2.y + g.z * c3.x;
  uint dstBase = c2.z + g.z * c3.y;

  float fx = ((float)g.x + 0.5f) * 0.5f - 0.5f;
  float fy = ((float)g.y + 0.5f) * 0.5f - 0.5f;
  int ix0 = (int)floor(fx), iy0 = (int)floor(fy);
  float wx = fx - (float)ix0, wy = fy - (float)iy0;
  int ix1 = min(ix0 + 1, (int)W2 - 1), iy1 = min(iy0 + 1, (int)H2 - 1);
  ix0 = clamp(ix0, 0, (int)W2 - 1); iy0 = clamp(iy0, 0, (int)H2 - 1);
  uint i00 = (uint)iy0 * W2 + (uint)ix0, i10 = (uint)iy0 * W2 + (uint)ix1;
  uint i01 = (uint)iy1 * W2 + (uint)ix0, i11 = (uint)iy1 * W2 + (uint)ix1;

  float invQCtx = asfloat(c1.w);
  uint xv[4];
  [unroll] for (uint wg = 0; wg < 4; wg++) {
    float4 v00 = loadF16G(gSrcA, srcABase, plane2, wg, i00);
    float4 v10 = loadF16G(gSrcA, srcABase, plane2, wg, i10);
    float4 v01 = loadF16G(gSrcA, srcABase, plane2, wg, i01);
    float4 v11 = loadF16G(gSrcA, srcABase, plane2, wg, i11);
    float4 u1 = lerp(lerp(v00, v10, wx), lerp(v01, v11, wx), wy);
    xv[wg] = quantPackI8(u1, invQCtx);
  }

  uint pi = g.y * W1 + g.x;
  uint wOff = c1.x;
  float invQNext = asfloat(c3.z);
  [unroll] for (uint og = 0; og < 4; og++) {
    int4 a = 0;
    uint ogBase = wOff + og * 4 * 16;
    [unroll] for (uint wg = 0; wg < 4; wg++) {
      uint4 wv = gConst.Load4(ogBase + wg * 16);
      a.x = dot4add_i8packed(xv[wg], wv.x, a.x);
      a.y = dot4add_i8packed(xv[wg], wv.y, a.y);
      a.z = dot4add_i8packed(xv[wg], wv.z, a.z);
      a.w = dot4add_i8packed(xv[wg], wv.w, a.w);
    }
    float4 ctxV = float4(a) * asfloat(gConst.Load4(c1.z + og * 16)) + asfloat(gConst.Load4(c1.y + og * 16));
    float4 hV = loadF16G(gSrcB, srcBBase, plane1, og, pi);
    float4 sum = float4(float16_t4(hV + ctxV));
    gDst.Store(dstBase + (og * plane1 + pi) * 4, quantPackI8(sum, invQNext));
  }
}
)";

// Gamma0 (cin4 <= 11, cout = 16): 39(40) or 42(44) -> 16, k=3, i8 -> outMode: 0=packI8, 1=f16 NC4HW
// c0 = (W, H, cin4, outMode), c1 = (wOff, bOff, sOff, asuint(invQNext)),
// c2 = (srcByteOff, dstByteOff, srcStrideBytes, dstStrideBytes), c3 = (asuint(slope), 0, 0, 0)
static const char* kGamma0_16HLSL = R"(
groupshared uint sh[100 * 11];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, cin4 = c0.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c2.x + wid.z * c2.z;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 11;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      for (uint wi = 0; wi < cin4; wi++) sh[sb + wi] = gSrcA.Load(srcBase + (wi * plane + idx) * 4);
    } else {
      for (uint wi = 0; wi < cin4; wi++) sh[sb + wi] = 0;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  int4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  uint wStrideOg = 9 * cin4 * 16;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sbase = (base + ky * 10 + kx) * 11;
      uint tap = ky * 3 + kx;
      for (uint wi = 0; wi < cin4; wi++) {
        uint xv = sh[sbase + wi];
        uint wIdx = (tap * cin4 + wi) * 16;
        uint4 wv0 = gConst.Load4(wOff + 0 * wStrideOg + wIdx);
        uint4 wv1 = gConst.Load4(wOff + 1 * wStrideOg + wIdx);
        uint4 wv2 = gConst.Load4(wOff + 2 * wStrideOg + wIdx);
        uint4 wv3 = gConst.Load4(wOff + 3 * wStrideOg + wIdx);
        a0.x = dot4add_i8packed(xv, wv0.x, a0.x); a0.y = dot4add_i8packed(xv, wv0.y, a0.y);
        a0.z = dot4add_i8packed(xv, wv0.z, a0.z); a0.w = dot4add_i8packed(xv, wv0.w, a0.w);
        a1.x = dot4add_i8packed(xv, wv1.x, a1.x); a1.y = dot4add_i8packed(xv, wv1.y, a1.y);
        a1.z = dot4add_i8packed(xv, wv1.z, a1.z); a1.w = dot4add_i8packed(xv, wv1.w, a1.w);
        a2.x = dot4add_i8packed(xv, wv2.x, a2.x); a2.y = dot4add_i8packed(xv, wv2.y, a2.y);
        a2.z = dot4add_i8packed(xv, wv2.z, a2.z); a2.w = dot4add_i8packed(xv, wv2.w, a2.w);
        a3.x = dot4add_i8packed(xv, wv3.x, a3.x); a3.y = dot4add_i8packed(xv, wv3.y, a3.y);
        a3.z = dot4add_i8packed(xv, wv3.z, a3.z); a3.w = dot4add_i8packed(xv, wv3.w, a3.w);
      }
    }
  }
  float slope = asfloat(c3.x);
  float4 r0 = float4(a0) * asfloat(gConst.Load4(c1.z + 0)) + asfloat(gConst.Load4(c1.y + 0));
  float4 r1 = float4(a1) * asfloat(gConst.Load4(c1.z + 16)) + asfloat(gConst.Load4(c1.y + 16));
  float4 r2 = float4(a2) * asfloat(gConst.Load4(c1.z + 32)) + asfloat(gConst.Load4(c1.y + 32));
  float4 r3 = float4(a3) * asfloat(gConst.Load4(c1.z + 48)) + asfloat(gConst.Load4(c1.y + 48));
  r0 = float4(float16_t4(max(r0, r0 * slope)));
  r1 = float4(float16_t4(max(r1, r1 * slope)));
  r2 = float4(float16_t4(max(r2, r2 * slope)));
  r3 = float4(float16_t4(max(r3, r3 * slope)));

  uint pi = oy * W + ox;
  uint dstBase = c2.y + wid.z * c2.w;
  if (c0.w == 0) {
    float invQ = asfloat(c1.w);
    gDst.Store(dstBase + (0 * plane + pi) * 4, quantPackI8(r0, invQ));
    gDst.Store(dstBase + (1 * plane + pi) * 4, quantPackI8(r1, invQ));
    gDst.Store(dstBase + (2 * plane + pi) * 4, quantPackI8(r2, invQ));
    gDst.Store(dstBase + (3 * plane + pi) * 4, quantPackI8(r3, invQ));
  } else {
    uint4 p01 = uint4(f32tof16(r0.x) | (f32tof16(r0.y) << 16), f32tof16(r0.z) | (f32tof16(r0.w) << 16),
                      f32tof16(r1.x) | (f32tof16(r1.y) << 16), f32tof16(r1.z) | (f32tof16(r1.w) << 16));
    uint4 p23 = uint4(f32tof16(r2.x) | (f32tof16(r2.y) << 16), f32tof16(r2.z) | (f32tof16(r2.w) << 16),
                      f32tof16(r3.x) | (f32tof16(r3.y) << 16), f32tof16(r3.z) | (f32tof16(r3.w) << 16));
    gDst.Store2(dstBase + (0 * plane + pi) * 8, p01.xy);
    gDst.Store2(dstBase + (1 * plane + pi) * 8, p01.zw);
    gDst.Store2(dstBase + (2 * plane + pi) * 8, p23.xy);
    gDst.Store2(dstBase + (3 * plane + pi) * 8, p23.zw);
  }
}
)";

// Gamma2 out (16ch f16 NC4HW -> 6 or 2 + residual d)
// c0 = (W, H, srcByteOff, srcStrideBytes), c1 = (wOff, bOff, asuint(dMul), writePf)
static const char* kGammaOut16HLSL = R"(
Texture2DArray<float2> gDTexIn   : register(t10);
RWTexture2DArray<float2> gDTexOut  : register(u10);
RWTexture2DArray<float4> gPfTexOut : register(u11);

groupshared float16_t4 sh[100 * 4];

[numthreads(8, 8, 1)]
void main(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint W = c0.x, H = c0.y, eye = wid.z;
  uint plane = W * H;
  uint li = lid.y * 8 + lid.x;
  uint srcBase = c0.z + eye * c0.w;
  int bx = (int)(wid.x * 8) - 1;
  int by = (int)(wid.y * 8) - 1;
  for (uint t = li; t < 100; t += 64) {
    int gx = bx + (int)(t % 10);
    int gy = by + (int)(t / 10);
    uint sb = t * 4;
    if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
      uint idx = (uint)gy * W + (uint)gx;
      [unroll] for (uint g = 0; g < 4; g++) {
        uint2 pk = gSrcA.Load2(srcBase + (g * plane + idx) * 8);
        sh[sb + g] = float16_t4(f16tof32(pk.x), f16tof32(pk.x >> 16), f16tof32(pk.y), f16tof32(pk.y >> 16));
      }
    } else {
      [unroll] for (uint g = 0; g < 4; g++) sh[sb + g] = (float16_t4)0.0h;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint ox = wid.x * 8 + lid.x;
  uint oy = wid.y * 8 + lid.y;
  if (ox >= W || oy >= H) return;

  uint nOut = (c1.w != 0) ? 6u : 2u;
  float acc[6];
  [unroll] for (uint oc = 0; oc < 6; oc++) acc[oc] = (oc < nOut) ? asfloat(gConst.Load(c1.y + oc * 4)) : 0.0f;

  uint base = lid.y * 10 + lid.x;
  uint wOff = c1.x;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint sb = (base + ky * 10 + kx) * 4;
      uint tap = ky * 3 + kx;
      [unroll] for (uint g = 0; g < 4; g++) {
        float4 xv = float4(sh[sb + g]);
        uint icBase = g * 4;
        for (uint oc = 0; oc < nOut; oc++) {
          uint ocBase = oc * 16 * 9;
          float4 wv = float4(
            asfloat(gConst.Load(wOff + (ocBase + (icBase + 0) * 9 + tap) * 4)),
            asfloat(gConst.Load(wOff + (ocBase + (icBase + 1) * 9 + tap) * 4)),
            asfloat(gConst.Load(wOff + (ocBase + (icBase + 2) * 9 + tap) * 4)),
            asfloat(gConst.Load(wOff + (ocBase + (icBase + 3) * 9 + tap) * 4)));
          acc[oc] += dot(xv, wv);
        }
      }
    }
  }
  float2 uv = (float2((float)ox, (float)oy) + 0.5f) / float2((float)W, (float)H);
  float dMul = asfloat(c1.z);
  float2 d = (dMul == 1.0f)
    ? gDTexIn.Load(int4((int)ox, (int)oy, (int)eye, 0))
    : gDTexIn.SampleLevel(gSampLin, float3(uv, (float)eye), 0) * dMul;
  float2 dNew = d + float2(acc[0], acc[1]);
  if (any((asuint(dNew) & 0x7f800000u) == 0x7f800000u)) dNew = 0.0f;  // see kTinitHLSL
  gDTexOut[uint3(ox, oy, eye)] = dNew;
  if (c1.w != 0) {
    gPfTexOut[uint3(ox, oy, eye)] = float4(float16_t4(acc[2], acc[3], acc[4], acc[5]));
  }
}
)";

}  // namespace af::native_shaders
