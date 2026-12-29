// Architecture 1 micro-benchmark shaders:
//   Single-pass INT8 mini U-Net + HW-sampled Texture2D history warp + fused Head/TAA clamp.
// Compiled with -enable-16bit-types, cs_6_4, -HV 2021.

struct Consts {
  uint gw, gh;      // 1/2 grid (W/2, H/2)
  uint pw, ph;      // padded 1/2 grid
  uint plane;       // pw * ph
  uint qw, qh;      // 1/4 grid (W/4, H/4)
  uint qpw, qph;    // padded 1/4 grid
  uint qplane;      // qpw * qph
  uint eyeFeat2;    // bytes per eye in 1/2-grid feat buffer
  uint eyeFeat4;    // bytes per eye in 1/4-grid feat buffer
  float qScale;     // quantization multiplier or dequant multiplier
  uint pad0, pad1;
};
ConstantBuffer<Consts> C : register(b0);

SamplerState linSamp : register(s0);
Texture2D<float4> InTex[2] : register(t0);
Texture2D<float4> HistTex[2] : register(t2);
ByteAddressBuffer FinA : register(t4);
ByteAddressBuffer FinB : register(t5);

RWByteAddressBuffer OutBuf : register(u0);
RWTexture2D<unorm float4> OutTex[2] : register(u1);
RWTexture2D<unorm float4> HistOutTex[2] : register(u3);

float16_t4 unpackF16_lo(uint2 u) {
  return asfloat16(uint16_t4(uint16_t(u.x & 0xFFFF), uint16_t(u.x >> 16),
                             uint16_t(u.y & 0xFFFF), uint16_t(u.y >> 16)));
}

uint quantPackI8(float4 v, float invQ) {
  int4 q = int4(round(clamp(v * invQ, -127.0f, 127.0f)));
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}

uint packRgbI8(float3 rgb) {
  int3 q = int3(round(saturate(rgb) * 255.0f)) - 128;
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | 0x80000000u;
}

float2 warpUv(float px, float py, float3 r0, float3 r1, float3 r2, float invW2, float invH2) {
  float3 p = float3(px, py, 1.0f);
  float iw = 1.0f / dot(r2, p);
  return float2(dot(r0, p) * iw * invW2, dot(r1, p) * iw * invH2);
}

// ============================================================================
// 1. PASS_ENTRY_HW_I8: [x(12ch) + HW_warp_ds(HistTex)(12ch)] -> F2 (16ch) INT8
// ============================================================================
#ifdef PASS_ENTRY_HW_I8
#define C4 (F2 / 4)
struct EntryHwCB {
  float4 m[6];                 // eye 0: m[0..2], eye 1: m[3..5]
  uint4 w[9 * 8 * C4];         // [tap 0..8][subpx 0..7 (x:0..3, h:4..7)][co4] -> 4 out ch x packed i8
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
  float4 quantOut;
};
ConstantBuffer<EntryHwCB> CB : register(b1);

#define GX 16
#define GY 8
#define TW (GX + 2)
#define TH (GY + 2)
groupshared uint shEntry[TW * TH][8];

[numthreads(GX, GY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * GX) - 1;
  int by = int(gid.y * GY) - 1;
  uint tid = gt.y * GX + gt.x;

  const float3 r0 = CB.m[eye * 3u].xyz;
  const float3 r1 = CB.m[eye * 3u + 1u].xyz;
  const float3 r2 = CB.m[eye * 3u + 2u].xyz;
  const float invW2 = 1.0f / float(C.gw * 4u);
  const float invH2 = 1.0f / float(C.gh * 4u);
  const int W = int(C.gw * 2u);
  const int H = int(C.gh * 2u);

  for (uint i = tid; i < TW * TH; i += GX * GY) {
    int cx = bx + int(i % TW);
    int cy = by + int(i / TW);
    if (cx >= 0 && cy >= 0 && cx < int(C.gw) && cy < int(C.gh)) {
      int px = cx * 2;
      int py = cy * 2;
      shEntry[i][0] = packRgbI8(InTex[eye].Load(int3(px, py, 0)).rgb);
      shEntry[i][1] = packRgbI8(InTex[eye].Load(int3(px + 1, py, 0)).rgb);
      shEntry[i][2] = packRgbI8(InTex[eye].Load(int3(px, py + 1, 0)).rgb);
      shEntry[i][3] = packRgbI8(InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb);

      float ox = float(cx * 4);
      float oy = float(cy * 4);
      shEntry[i][4] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 1.0f, oy + 1.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][5] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 3.0f, oy + 1.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][6] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 1.0f, oy + 3.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][7] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 3.0f, oy + 3.0f, r0, r1, r2, invW2, invH2), 0).rgb);
    } else {
      [unroll] for (uint k = 0; k < 8; k++) shEntry[i][k] = 0x80808080u;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * GX + gt.x;
  uint cy = gid.y * GY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  int4 acc[C4];
  [unroll] for (uint o = 0; o < C4; o++) acc[o] = 0;

  [loop] for (uint t = 0; t < 9; t++) {
    uint lidx = (gt.y + t / 3u) * TW + gt.x + (t % 3u);
    [unroll] for (uint sp = 0; sp < 8; sp++) {
      uint pv = shEntry[lidx][sp];
      uint wBase = (t * 8u + sp) * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 wv = CB.w[wBase + co];
        acc[co].x = dot4add_i8packed(pv, wv.x, acc[co].x);
        acc[co].y = dot4add_i8packed(pv, wv.y, acc[co].y);
        acc[co].z = dot4add_i8packed(pv, wv.z, acc[co].z);
        acc[co].w = dot4add_i8packed(pv, wv.w, acc[co].w);
      }
    }
  }

  uint idx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 val = float4(acc[co2]) * CB.scale[co2] + CB.bias[co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * C.eyeFeat2 + (co2 * C.plane + idx) * 4u, quantPackI8(r, CB.quantOut.x));
  }
}
#endif

// ============================================================================
// 2. PASS_BODY_I8: 3x3 F->F + PReLU via dot4add_i8packed (works on 1/2 or 1/4 grid)
// ============================================================================
#ifdef PASS_BODY_I8
#define C4 (F / 4)
#ifndef USE_GRID4
#define USE_GRID4 0
#endif
struct BodyI8CB {
  uint4 w[9 * C4 * C4];
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
  float4 quantOut;
};
ConstantBuffer<BodyI8CB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x = gid.x * 16u + gt.x;
  uint y = gid.y * 8u + gt.y;
#if USE_GRID4
  uint gw = C.qw, gh = C.qh, pw = C.qpw, plane = C.qplane, eyeFeat = C.eyeFeat4;
#else
  uint gw = C.gw, gh = C.gh, pw = C.pw, plane = C.plane, eyeFeat = C.eyeFeat2;
#endif
  if (x >= gw || y >= gh) return;

  int4 acc[C4];
  [unroll] for (uint o = 0; o < C4; o++) acc[o] = 0;

  [loop] for (uint ci = 0; ci < C4; ci++) {
    uint base = eye * eyeFeat + (ci * plane + y * pw + x) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint4 xv = FinA.Load4(base + ky * pw * 4u);
      uint wBase = (ci * 9u + ky * 3u) * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 w0 = CB.w[wBase + 0u * C4 + co];
        uint4 w1 = CB.w[wBase + 1u * C4 + co];
        uint4 w2 = CB.w[wBase + 2u * C4 + co];
        acc[co].x = dot4add_i8packed(xv.x, w0.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.x, w0.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.x, w0.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.x, w0.w, acc[co].w);

        acc[co].x = dot4add_i8packed(xv.y, w1.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.y, w1.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.y, w1.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.y, w1.w, acc[co].w);

        acc[co].x = dot4add_i8packed(xv.z, w2.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.z, w2.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.z, w2.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.z, w2.w, acc[co].w);
      }
    }
  }

  uint idx = (y + 1u) * pw + (x + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 val = float4(acc[co2]) * CB.scale[co2] + CB.bias[co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * eyeFeat + (co2 * plane + idx) * 4u, quantPackI8(r, CB.quantOut.x));
  }
}
#endif

// ============================================================================
// 3. PASS_DOWN_I8: 1/2 grid F2 -> 1/4 grid F4, stride=2 3x3 + PReLU
// ============================================================================
#ifdef PASS_DOWN_I8
#define C2 (F2 / 4)
#define C4 (F4 / 4)
struct DownI8CB {
  uint4 w[9 * C2 * C4];
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
  float4 quantOut;
};
ConstantBuffer<DownI8CB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint qx = gid.x * 16u + gt.x;
  uint qy = gid.y * 8u + gt.y;
  if (qx >= C.qw || qy >= C.qh) return;

  uint cx = qx * 2u;
  uint cy = qy * 2u;

  int4 acc[C4];
  [unroll] for (uint o = 0; o < C4; o++) acc[o] = 0;

  [unroll] for (uint ci = 0; ci < C2; ci++) {
    uint base = eye * C.eyeFeat2 + (ci * C.plane + cy * C.pw + cx) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint4 xv = FinA.Load4(base + ky * C.pw * 4u);
      uint wBase = (ci * 9u + ky * 3u) * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 w0 = CB.w[wBase + 0u * C4 + co];
        uint4 w1 = CB.w[wBase + 1u * C4 + co];
        uint4 w2 = CB.w[wBase + 2u * C4 + co];
        acc[co].x = dot4add_i8packed(xv.x, w0.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.x, w0.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.x, w0.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.x, w0.w, acc[co].w);

        acc[co].x = dot4add_i8packed(xv.y, w1.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.y, w1.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.y, w1.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.y, w1.w, acc[co].w);

        acc[co].x = dot4add_i8packed(xv.z, w2.x, acc[co].x);
        acc[co].y = dot4add_i8packed(xv.z, w2.y, acc[co].y);
        acc[co].z = dot4add_i8packed(xv.z, w2.z, acc[co].z);
        acc[co].w = dot4add_i8packed(xv.z, w2.w, acc[co].w);
      }
    }
  }

  uint idx = (qy + 1u) * C.qpw + (qx + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 val = float4(acc[co2]) * CB.scale[co2] + CB.bias[co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * C.eyeFeat4 + (co2 * C.qplane + idx) * 4u, quantPackI8(r, CB.quantOut.x));
  }
}
#endif

// ============================================================================
// 4. PASS_DEC_FUSE_I8: 3x3(skip F2) + phase-aware 1x1(bot F4) -> F2 + PReLU
// ============================================================================
#ifdef PASS_DEC_FUSE_I8
#define C2 (F2 / 4)
#define C4 (F4 / 4)
struct DecFuseCB {
  uint4 wSkip[9 * C2 * C2];
  uint4 wUp[4 * C4 * C2];  // 4 sub-cell phases ((cy&1)<<1 | (cx&1))
  float4 scaleSkip[C2];
  float4 scaleUp[C2];
  float4 bias[4 * C2];
  float4 alpha[C2];
  float4 quantOut;
};
ConstantBuffer<DecFuseCB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  int4 accS[C2], accU[C2];
  [unroll] for (uint o = 0; o < C2; o++) { accS[o] = 0; accU[o] = 0; }

  // Skip 3x3 from FinA (1/2 grid)
  [unroll] for (uint ci = 0; ci < C2; ci++) {
    uint base = eye * C.eyeFeat2 + (ci * C.plane + cy * C.pw + cx) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint4 xv = FinA.Load4(base + ky * C.pw * 4u);
      uint wBase = (ci * 9u + ky * 3u) * C2;
      [unroll] for (uint co = 0; co < C2; co++) {
        uint4 w0 = CB.wSkip[wBase + 0u * C2 + co];
        uint4 w1 = CB.wSkip[wBase + 1u * C2 + co];
        uint4 w2 = CB.wSkip[wBase + 2u * C2 + co];
        accS[co].x = dot4add_i8packed(xv.x, w0.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.x, w0.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.x, w0.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.x, w0.w, accS[co].w);

        accS[co].x = dot4add_i8packed(xv.y, w1.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.y, w1.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.y, w1.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.y, w1.w, accS[co].w);

        accS[co].x = dot4add_i8packed(xv.z, w2.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.z, w2.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.z, w2.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.z, w2.w, accS[co].w);
      }
    }
  }

  // Up phase-aware 1x1 from FinB (1/4 grid)
  uint qIdx = ((cy >> 1u) + 1u) * C.qpw + ((cx >> 1u) + 1u);
  uint phase = ((cy & 1u) << 1u) | (cx & 1u);
  [unroll] for (uint ci4 = 0; ci4 < C4; ci4++) {
    uint pk = FinB.Load(eye * C.eyeFeat4 + (ci4 * C.qplane + qIdx) * 4u);
    uint wBase = (phase * C4 + ci4) * C2;
    [unroll] for (uint co = 0; co < C2; co++) {
      uint4 wv = CB.wUp[wBase + co];
      accU[co].x = dot4add_i8packed(pk, wv.x, accU[co].x);
      accU[co].y = dot4add_i8packed(pk, wv.y, accU[co].y);
      accU[co].z = dot4add_i8packed(pk, wv.z, accU[co].z);
      accU[co].w = dot4add_i8packed(pk, wv.w, accU[co].w);
    }
  }

  uint idx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint co2 = 0; co2 < C2; co2++) {
    float4 val = float4(accS[co2]) * CB.scaleSkip[co2] + float4(accU[co2]) * CB.scaleUp[co2] + CB.bias[phase * C2 + co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * C.eyeFeat2 + (co2 * C.plane + idx) * 4u, quantPackI8(r, CB.quantOut.x));
  }
}
#endif

// ============================================================================
// 5. PASS_HEAD_TAA_HW:
//    s = lin(x, 3x3 g=3 FP16) + nl_s(g, 1x1 INT8) -> 48ch
//    alpha = aMin + (1 - aMin) * sigmoid(nl_a(g, 1x1 INT8) -> 16ch)
//    LDS 3x3 min/max clamp of s + HW SampleLevel(HistTex) -> OutTex (& HistOutTex)
// ============================================================================
#ifdef PASS_HEAD_TAA_HW
#define C4 (F2 / 4)
#ifndef DUAL_OUT
#define DUAL_OUT 1
#endif
struct HeadTaaCB {
  float4 m[6];            // eye 0: m[0..2], eye 1: m[3..5]
  uint4 nlS[C4 * 12];     // 16 -> 48 ch packed i8
  uint4 nlA[C4 * 4];      // 16 -> 16 ch packed i8
  float4 nlScaleS[12];
  float4 nlScaleA[4];
  uint4 lin[9 * 3 * 8];   // 3x3 groups=3 FP16
  uint4 biasS[6];         // 48 f16
  float4 biasA[4];        // 16 f32
  float4 prm;             // x = alphaMin
};
ConstantBuffer<HeadTaaCB> CB : register(b1);

#define HGX 16
#define HGY 8
#define HTW (HGX + 2)
#define HTH (HGY + 2)
groupshared float16_t4 shHead[HTW * HTH][3];
// 64 x 32 output pixels per 16x8 cell group: 3 * 32 * 64 * 2B = 12 KB
groupshared float16_t shS[3][HGY * 4][HGX * 4];

float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

[numthreads(HGX, HGY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * HGX) - 1;
  int by = int(gid.y * HGY) - 1;
  uint tid = gt.y * HGX + gt.x;

  for (uint i = tid; i < HTW * HTH; i += HGX * HGY) {
    int cx = clamp(bx + int(i % HTW), 0, int(C.gw) - 1);
    int cy = clamp(by + int(i / HTW), 0, int(C.gh) - 1);
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    shHead[i][0] = float16_t4(p00.r, p10.r, p01.r, p11.r);
    shHead[i][1] = float16_t4(p00.g, p10.g, p01.g, p11.g);
    shHead[i][2] = float16_t4(p00.b, p10.b, p01.b, p11.b);
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * HGX + gt.x;
  uint cy = gid.y * HGY + gt.y;
  bool inBounds = (cx < C.gw && cy < C.gh);

  float16_t4 accS[12];
  float4 alpha4[4];
  if (inBounds) {
    uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
    int4 nlAccS[12];
    int4 nlAccA[4];
    [unroll] for (uint no = 0; no < 12; no++) nlAccS[no] = 0;
    [unroll] for (uint ao = 0; ao < 4; ao++) nlAccA[ao] = 0;

    [unroll] for (uint ci = 0; ci < C4; ci++) {
      uint pk = FinA.Load(eye * C.eyeFeat2 + (ci * C.plane + fIdx) * 4u);
      uint wBaseS = ci * 12u;
      [unroll] for (uint co = 0; co < 12; co++) {
        uint4 wv = CB.nlS[wBaseS + co];
        nlAccS[co].x = dot4add_i8packed(pk, wv.x, nlAccS[co].x);
        nlAccS[co].y = dot4add_i8packed(pk, wv.y, nlAccS[co].y);
        nlAccS[co].z = dot4add_i8packed(pk, wv.z, nlAccS[co].z);
        nlAccS[co].w = dot4add_i8packed(pk, wv.w, nlAccS[co].w);
      }
      uint wBaseA = ci * 4u;
      [unroll] for (uint coa = 0; coa < 4; coa++) {
        uint4 wv = CB.nlA[wBaseA + coa];
        nlAccA[coa].x = dot4add_i8packed(pk, wv.x, nlAccA[coa].x);
        nlAccA[coa].y = dot4add_i8packed(pk, wv.y, nlAccA[coa].y);
        nlAccA[coa].z = dot4add_i8packed(pk, wv.z, nlAccA[coa].z);
        nlAccA[coa].w = dot4add_i8packed(pk, wv.w, nlAccA[coa].w);
      }
    }

    [unroll] for (uint o = 0; o < 6; o++) {
      uint4 bq = CB.biasS[o];
      accS[o * 2] = unpackF16_lo(bq.xy) + float16_t4(float4(nlAccS[o * 2]) * CB.nlScaleS[o * 2]);
      accS[o * 2 + 1] = unpackF16_lo(bq.zw) + float16_t4(float4(nlAccS[o * 2 + 1]) * CB.nlScaleS[o * 2 + 1]);
    }
    const float aMin = CB.prm.x;
    [unroll] for (uint dy = 0; dy < 4; dy++) {
      float4 v = float4(nlAccA[dy]) * CB.nlScaleA[dy] + CB.biasA[dy];
      alpha4[dy] = float4(
        aMin + (1.0f - aMin) * sigm(v.x),
        aMin + (1.0f - aMin) * sigm(v.y),
        aMin + (1.0f - aMin) * sigm(v.z),
        aMin + (1.0f - aMin) * sigm(v.w));
    }

    [unroll] for (uint t = 0; t < 9; t++) {
      uint lidx = (gt.y + t / 3u) * HTW + gt.x + (t % 3u);
      [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
        float16_t4 r = shHead[lidx][ci2];
        uint wBase = (t * 3u + ci2) * 8u;
        [unroll] for (uint co2 = 0; co2 < 4; co2++) {
          uint4 q01 = CB.lin[wBase + co2 * 2u];
          uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
          float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
          float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
          uint outIdx = ci2 * 4u + co2;
          accS[outIdx] = mad(c0, r.xxxx, mad(c1, r.yyyy, mad(c2, r.zzzz, mad(c3, r.wwww, accS[outIdx]))));
        }
      }
    }

    uint lx = gt.x * 4u;
    uint ly = gt.y * 4u;
    [unroll] for (uint dy2 = 0; dy2 < 4; dy2++) {
      shS[0][ly + dy2][lx + 0u] = accS[dy2].x;
      shS[0][ly + dy2][lx + 1u] = accS[dy2].y;
      shS[0][ly + dy2][lx + 2u] = accS[dy2].z;
      shS[0][ly + dy2][lx + 3u] = accS[dy2].w;

      shS[1][ly + dy2][lx + 0u] = accS[4u + dy2].x;
      shS[1][ly + dy2][lx + 1u] = accS[4u + dy2].y;
      shS[1][ly + dy2][lx + 2u] = accS[4u + dy2].z;
      shS[1][ly + dy2][lx + 3u] = accS[4u + dy2].w;

      shS[2][ly + dy2][lx + 0u] = accS[8u + dy2].x;
      shS[2][ly + dy2][lx + 1u] = accS[8u + dy2].y;
      shS[2][ly + dy2][lx + 2u] = accS[8u + dy2].z;
      shS[2][ly + dy2][lx + 3u] = accS[8u + dy2].w;
    }
  }
  GroupMemoryBarrierWithGroupSync();
  if (!inBounds) return;

  const int maxLx = min(int(HGX * 4) - 1, int(C.gw - gid.x * HGX) * 4 - 1);
  const int maxLy = min(int(HGY * 4) - 1, int(C.gh - gid.y * HGY) * 4 - 1);
  const float3 r0 = CB.m[eye * 3u].xyz;
  const float3 r1 = CB.m[eye * 3u + 1u].xyz;
  const float3 r2 = CB.m[eye * 3u + 2u].xyz;
  const float invW2 = 1.0f / float(C.gw * 4u);
  const float invH2 = 1.0f / float(C.gh * 4u);

  uint lx0 = gt.x * 4u;
  uint ly0 = gt.y * 4u;
  uint ox0 = cx * 4u;
  uint oy0 = cy * 4u;

  [loop] for (uint dy = 0; dy < 4; dy++) {
    int ly = int(ly0 + dy);
    int ym = max(ly - 1, 0), yp = min(ly + 1, maxLy);
    [unroll] for (uint dx = 0; dx < 4; dx++) {
      int lx = int(lx0 + dx);
      int xm = max(lx - 1, 0), xp = min(lx + 1, maxLx);
      uint X = ox0 + dx, Y = oy0 + dy;
      float3 h = HistTex[eye].SampleLevel(linSamp, warpUv(float(X) + 0.5f, float(Y) + 0.5f, r0, r1, r2, invW2, invH2), 0).rgb;
      float al = alpha4[dy][dx];
      float3 y;
      [unroll] for (uint c = 0; c < 3; c++) {
        float s00 = float(shS[c][ym][xm]), s01 = float(shS[c][ym][lx]), s02 = float(shS[c][ym][xp]);
        float s10 = float(shS[c][ly][xm]), s11 = float(shS[c][ly][lx]), s12 = float(shS[c][ly][xp]);
        float s20 = float(shS[c][yp][xm]), s21 = float(shS[c][yp][lx]), s22 = float(shS[c][yp][xp]);
        float lo = min(min(min(s00, s01), min(s02, s10)), min(min(s11, s12), min(min(s20, s21), s22)));
        float hi = max(max(max(s00, s01), max(s02, s10)), max(max(s11, s12), max(max(s20, s21), s22)));
        float hc = min(max(h[c], lo), hi);
        y[c] = al * s11 + (1.0f - al) * hc;
      }
      OutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#if DUAL_OUT
      HistOutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#endif
    }
  }
}
#endif

// ============================================================================
// 6. PASS_HEAD_PACK_I8 (1b part 1):
//    Write (s.rgb, alpha) into OutTex[eye] (used as temp RGBA8 S+alpha texture)
// ============================================================================
#ifdef PASS_HEAD_PACK_I8
#define C4 (F2 / 4)
struct HeadPackCB {
  float4 m[6];
  uint4 nlS[C4 * 12];
  uint4 nlA[C4 * 4];
  float4 nlScaleS[12];
  float4 nlScaleA[4];
  uint4 lin[9 * 3 * 8];
  uint4 biasS[6];
  float4 biasA[4];
  float4 prm;
};
ConstantBuffer<HeadPackCB> CB : register(b1);

#define HGX 32
#define HGY 8
#define HTW (HGX + 2)
#define HTH (HGY + 2)
groupshared float16_t4 shHead[HTW * HTH][3];

float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

[numthreads(HGX, HGY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * HGX) - 1;
  int by = int(gid.y * HGY) - 1;
  uint tid = gt.y * HGX + gt.x;

  for (uint i = tid; i < HTW * HTH; i += HGX * HGY) {
    int cx = clamp(bx + int(i % HTW), 0, int(C.gw) - 1);
    int cy = clamp(by + int(i / HTW), 0, int(C.gh) - 1);
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    shHead[i][0] = float16_t4(p00.r, p10.r, p01.r, p11.r);
    shHead[i][1] = float16_t4(p00.g, p10.g, p01.g, p11.g);
    shHead[i][2] = float16_t4(p00.b, p10.b, p01.b, p11.b);
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * HGX + gt.x;
  uint cy = gid.y * HGY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  float16_t4 accS[12];
  int4 nlAccS[12], nlAccA[4];
  [unroll] for (uint no = 0; no < 12; no++) nlAccS[no] = 0;
  [unroll] for (uint ao = 0; ao < 4; ao++) nlAccA[ao] = 0;

  uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint ci = 0; ci < C4; ci++) {
    uint pk = FinA.Load(eye * C.eyeFeat2 + (ci * C.plane + fIdx) * 4u);
    uint wBaseS = ci * 12u;
    [unroll] for (uint co = 0; co < 12; co++) {
      uint4 wv = CB.nlS[wBaseS + co];
      nlAccS[co].x = dot4add_i8packed(pk, wv.x, nlAccS[co].x);
      nlAccS[co].y = dot4add_i8packed(pk, wv.y, nlAccS[co].y);
      nlAccS[co].z = dot4add_i8packed(pk, wv.z, nlAccS[co].z);
      nlAccS[co].w = dot4add_i8packed(pk, wv.w, nlAccS[co].w);
    }
    uint wBaseA = ci * 4u;
    [unroll] for (uint coa = 0; coa < 4; coa++) {
      uint4 wv = CB.nlA[wBaseA + coa];
      nlAccA[coa].x = dot4add_i8packed(pk, wv.x, nlAccA[coa].x);
      nlAccA[coa].y = dot4add_i8packed(pk, wv.y, nlAccA[coa].y);
      nlAccA[coa].z = dot4add_i8packed(pk, wv.z, nlAccA[coa].z);
      nlAccA[coa].w = dot4add_i8packed(pk, wv.w, nlAccA[coa].w);
    }
  }

  [unroll] for (uint o = 0; o < 6; o++) {
    uint4 bq = CB.biasS[o];
    accS[o * 2] = unpackF16_lo(bq.xy) + float16_t4(float4(nlAccS[o * 2]) * CB.nlScaleS[o * 2]);
    accS[o * 2 + 1] = unpackF16_lo(bq.zw) + float16_t4(float4(nlAccS[o * 2 + 1]) * CB.nlScaleS[o * 2 + 1]);
  }

  [unroll] for (uint t = 0; t < 9; t++) {
    uint lidx = (gt.y + t / 3u) * HTW + gt.x + (t % 3u);
    [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
      float16_t4 r = shHead[lidx][ci2];
      uint wBase = (t * 3u + ci2) * 8u;
      [unroll] for (uint co2 = 0; co2 < 4; co2++) {
        uint4 q01 = CB.lin[wBase + co2 * 2u];
        uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
        float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
        float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
        uint outIdx = ci2 * 4u + co2;
        accS[outIdx] = mad(c0, r.xxxx, mad(c1, r.yyyy, mad(c2, r.zzzz, mad(c3, r.wwww, accS[outIdx]))));
      }
    }
  }

  const float aMin = CB.prm.x;
  uint ox = cx * 4u;
  uint oy = cy * 4u;
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    float4 av = float4(nlAccA[dy]) * CB.nlScaleA[dy] + CB.biasA[dy];
    float16_t4 rr = accS[dy];
    float16_t4 gg = accS[4u + dy];
    float16_t4 bb = accS[8u + dy];
    float a0 = aMin + (1.0f - aMin) * sigm(av.x);
    float a1 = aMin + (1.0f - aMin) * sigm(av.y);
    float a2 = aMin + (1.0f - aMin) * sigm(av.z);
    float a3 = aMin + (1.0f - aMin) * sigm(av.w);
    OutTex[eye][uint2(ox + 0u, oy + dy)] = float4(rr.x, gg.x, bb.x, a0);
    OutTex[eye][uint2(ox + 1u, oy + dy)] = float4(rr.y, gg.y, bb.y, a1);
    OutTex[eye][uint2(ox + 2u, oy + dy)] = float4(rr.z, gg.z, bb.z, a2);
    OutTex[eye][uint2(ox + 3u, oy + dy)] = float4(rr.w, gg.w, bb.w, a3);
  }
}
#endif

// ============================================================================
// 7. PASS_TAA_HW_1PX (1b part 2):
//    1 thread = 1 output pixel, coalesced read of InTex (packed S+alpha) via LDS 3x3
//    + single SampleLevel(HistTex) -> OutTex (& HistOutTex)
// ============================================================================
#ifdef PASS_TAA_HW_1PX
#ifndef DUAL_OUT
#define DUAL_OUT 1
#endif
struct Taa1PxCB {
  float4 m[6];
};
ConstantBuffer<Taa1PxCB> CB : register(b1);

#define TGX 32
#define TGY 8
#define TTW (TGX + 2)
#define TTH (TGY + 2)
groupshared float16_t4 shTile[TTH][TTW];  // RGB = s, A = alpha

[numthreads(TGX, TGY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int W2 = int(C.gw * 4u);
  int H2 = int(C.gh * 4u);
  int bx = int(gid.x * TGX) - 1;
  int by = int(gid.y * TGY) - 1;
  uint tid = gt.y * TGX + gt.x;

  for (uint i = tid; i < TTW * TTH; i += TGX * TGY) {
    int lx = int(i % TTW);
    int ly = int(i / TTW);
    int px = clamp(bx + lx, 0, W2 - 1);
    int py = clamp(by + ly, 0, H2 - 1);
    shTile[ly][lx] = float16_t4(InTex[eye].Load(int3(px, py, 0)));
  }
  GroupMemoryBarrierWithGroupSync();

  uint X = gid.x * TGX + gt.x;
  uint Y = gid.y * TGY + gt.y;
  if (int(X) >= W2 || int(Y) >= H2) return;

  uint tx = gt.x + 1u;
  uint ty = gt.y + 1u;
  float16_t4 c = shTile[ty][tx];
  float16_t3 lo = c.rgb;
  float16_t3 hi = c.rgb;
  [unroll] for (int dy = -1; dy <= 1; dy++) {
    [unroll] for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      float16_t3 v = shTile[int(ty) + dy][int(tx) + dx].rgb;
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }

  const float3 r0 = CB.m[eye * 3u].xyz;
  const float3 r1 = CB.m[eye * 3u + 1u].xyz;
  const float3 r2 = CB.m[eye * 3u + 2u].xyz;
  float2 uv = warpUv(float(X) + 0.5f, float(Y) + 0.5f, r0, r1, r2, 1.0f / float(W2), 1.0f / float(H2));
  float3 h = HistTex[eye].SampleLevel(linSamp, uv, 0).rgb;
  float3 hc = min(max(h, float3(lo)), float3(hi));
  float al = float(c.a);
  float3 y = al * float3(c.rgb) + (1.0f - al) * hc;

  OutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#if DUAL_OUT
  HistOutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#endif
}
#endif

// ============================================================================
// 8. Plan 2 - PASS_HEAD_DIRECT_I8:
//    No TAA clamp, no alpha: directly write OutTex (& HistOutTex) from lin(x) + nl(g)
// ============================================================================
#ifdef PASS_HEAD_DIRECT_I8
#define C4 (F2 / 4)
#ifndef DUAL_OUT
#define DUAL_OUT 0
#endif
struct HeadDirectCB {
  uint4 nl[C4 * 12];      // 16 -> 48 ch packed i8
  float4 nlScale[12];
  uint4 lin[9 * 3 * 8];   // 3x3 groups=3 FP16
  uint4 bias[6];          // 48 f16
};
ConstantBuffer<HeadDirectCB> CB : register(b1);

#define HGX 32
#define HGY 8
#define HTW (HGX + 2)
#define HTH (HGY + 2)
groupshared float16_t4 shHead[HTW * HTH][3];

[numthreads(HGX, HGY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * HGX) - 1;
  int by = int(gid.y * HGY) - 1;
  uint tid = gt.y * HGX + gt.x;

  for (uint i = tid; i < HTW * HTH; i += HGX * HGY) {
    int cx = clamp(bx + int(i % HTW), 0, int(C.gw) - 1);
    int cy = clamp(by + int(i / HTW), 0, int(C.gh) - 1);
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    shHead[i][0] = float16_t4(p00.r, p10.r, p01.r, p11.r);
    shHead[i][1] = float16_t4(p00.g, p10.g, p01.g, p11.g);
    shHead[i][2] = float16_t4(p00.b, p10.b, p01.b, p11.b);
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * HGX + gt.x;
  uint cy = gid.y * HGY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  float16_t4 acc[12];
  int4 nlAcc[12];
  [unroll] for (uint no = 0; no < 12; no++) nlAcc[no] = 0;

  uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint ci = 0; ci < C4; ci++) {
    uint pk = FinA.Load(eye * C.eyeFeat2 + (ci * C.plane + fIdx) * 4u);
    uint wBase = ci * 12u;
    [unroll] for (uint co = 0; co < 12; co++) {
      uint4 wv = CB.nl[wBase + co];
      nlAcc[co].x = dot4add_i8packed(pk, wv.x, nlAcc[co].x);
      nlAcc[co].y = dot4add_i8packed(pk, wv.y, nlAcc[co].y);
      nlAcc[co].z = dot4add_i8packed(pk, wv.z, nlAcc[co].z);
      nlAcc[co].w = dot4add_i8packed(pk, wv.w, nlAcc[co].w);
    }
  }

  [unroll] for (uint o = 0; o < 6; o++) {
    uint4 bq = CB.bias[o];
    acc[o * 2] = unpackF16_lo(bq.xy) + float16_t4(float4(nlAcc[o * 2]) * CB.nlScale[o * 2]);
    acc[o * 2 + 1] = unpackF16_lo(bq.zw) + float16_t4(float4(nlAcc[o * 2 + 1]) * CB.nlScale[o * 2 + 1]);
  }

  [unroll] for (uint t = 0; t < 9; t++) {
    uint lidx = (gt.y + t / 3u) * HTW + gt.x + (t % 3u);
    [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
      float16_t4 r = shHead[lidx][ci2];
      uint wBase = (t * 3u + ci2) * 8u;
      [unroll] for (uint co2 = 0; co2 < 4; co2++) {
        uint4 q01 = CB.lin[wBase + co2 * 2u];
        uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
        float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
        float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
        uint outIdx = ci2 * 4u + co2;
        acc[outIdx] = mad(c0, r.xxxx, mad(c1, r.yyyy, mad(c2, r.zzzz, mad(c3, r.wwww, acc[outIdx]))));
      }
    }
  }

  uint ox = cx * 4u;
  uint oy = cy * 4u;
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    float16_t4 rr = acc[dy];
    float16_t4 gg = acc[4u + dy];
    float16_t4 bb = acc[8u + dy];
    OutTex[eye][uint2(ox + 0u, oy + dy)] = float4(rr.x, gg.x, bb.x, 1.0f);
    OutTex[eye][uint2(ox + 1u, oy + dy)] = float4(rr.y, gg.y, bb.y, 1.0f);
    OutTex[eye][uint2(ox + 2u, oy + dy)] = float4(rr.z, gg.z, bb.z, 1.0f);
    OutTex[eye][uint2(ox + 3u, oy + dy)] = float4(rr.w, gg.w, bb.w, 1.0f);
#if DUAL_OUT
    HistOutTex[eye][uint2(ox + 0u, oy + dy)] = float4(rr.x, gg.x, bb.x, 1.0f);
    HistOutTex[eye][uint2(ox + 1u, oy + dy)] = float4(rr.y, gg.y, bb.y, 1.0f);
    HistOutTex[eye][uint2(ox + 2u, oy + dy)] = float4(rr.z, gg.z, bb.z, 1.0f);
    HistOutTex[eye][uint2(ox + 3u, oy + dy)] = float4(rr.w, gg.w, bb.w, 1.0f);
#endif
  }
}
#endif

// ============================================================================
// 9. Plan 3 (Arm NSS / KPN style):
//    - PASS_ENTRY_F8_I8: [x(12ch) + HW_H(12ch) + HW_F_prev(8ch)] -> F2 (16ch)
//    - PASS_DEC_FUSE_F8_I8: Skip(16ch) + Bot(24ch) -> feat2_out(16ch) + F_t(8ch via HistOutTex[0..1] 1/2 grid)
//    - PASS_HEAD_KPN_I8: 1x1 INT8 predicts 3x3 spatial filter weights (16*9=144ch) + alpha (16ch),
//                        applies to x 3x3 -> writes (s.rgb, alpha) to OutTex (then PASS_TAA_HW_1PX)
// ============================================================================
#ifdef PASS_ENTRY_F8_I8
#define C4 (F2 / 4)
Texture2D<float4> FPrev0[2] : register(t6);
Texture2D<float4> FPrev1[2] : register(t8);
struct EntryF8CB {
  float4 m[6];
  uint4 w[9 * 10 * C4];       // 10 packed i8 inputs/tap: x(0..3), h(4..7), f0(8), f1(9)
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
};
ConstantBuffer<EntryF8CB> CB : register(b1);

#define GX 16
#define GY 8
#define TW (GX + 2)
#define TH (GY + 2)
groupshared uint shEntry[TW * TH][10];

uint packUnormI8(float4 v) {
  int4 q = int4(round(saturate(v) * 255.0f)) - 128;
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}

[numthreads(GX, GY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * GX) - 1;
  int by = int(gid.y * GY) - 1;
  uint tid = gt.y * GX + gt.x;

  const float3 r0 = CB.m[eye * 3u].xyz;
  const float3 r1 = CB.m[eye * 3u + 1u].xyz;
  const float3 r2 = CB.m[eye * 3u + 2u].xyz;
  const float invW2 = 1.0f / float(C.gw * 4u);
  const float invH2 = 1.0f / float(C.gh * 4u);

  for (uint i = tid; i < TW * TH; i += GX * GY) {
    int cx = bx + int(i % TW);
    int cy = by + int(i / TW);
    if (cx >= 0 && cy >= 0 && cx < int(C.gw) && cy < int(C.gh)) {
      int px = cx * 2;
      int py = cy * 2;
      shEntry[i][0] = packRgbI8(InTex[eye].Load(int3(px, py, 0)).rgb);
      shEntry[i][1] = packRgbI8(InTex[eye].Load(int3(px + 1, py, 0)).rgb);
      shEntry[i][2] = packRgbI8(InTex[eye].Load(int3(px, py + 1, 0)).rgb);
      shEntry[i][3] = packRgbI8(InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb);

      float ox = float(cx * 4);
      float oy = float(cy * 4);
      shEntry[i][4] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 1.0f, oy + 1.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][5] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 3.0f, oy + 1.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][6] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 1.0f, oy + 3.0f, r0, r1, r2, invW2, invH2), 0).rgb);
      shEntry[i][7] = packRgbI8(HistTex[eye].SampleLevel(linSamp, warpUv(ox + 3.0f, oy + 3.0f, r0, r1, r2, invW2, invH2), 0).rgb);

      float2 fuv = warpUv(ox + 2.0f, oy + 2.0f, r0, r1, r2, invW2, invH2);
      shEntry[i][8] = packUnormI8(FPrev0[eye].SampleLevel(linSamp, fuv, 0));
      shEntry[i][9] = packUnormI8(FPrev1[eye].SampleLevel(linSamp, fuv, 0));
    } else {
      [unroll] for (uint k = 0; k < 10; k++) shEntry[i][k] = 0x80808080u;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * GX + gt.x;
  uint cy = gid.y * GY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  int4 acc[C4];
  [unroll] for (uint o = 0; o < C4; o++) acc[o] = 0;

  [loop] for (uint t = 0; t < 9; t++) {
    uint lidx = (gt.y + t / 3u) * TW + gt.x + (t % 3u);
    [unroll] for (uint sp = 0; sp < 10; sp++) {
      uint pv = shEntry[lidx][sp];
      uint wBase = (t * 10u + sp) * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 wv = CB.w[wBase + co];
        acc[co].x = dot4add_i8packed(pv, wv.x, acc[co].x);
        acc[co].y = dot4add_i8packed(pv, wv.y, acc[co].y);
        acc[co].z = dot4add_i8packed(pv, wv.z, acc[co].z);
        acc[co].w = dot4add_i8packed(pv, wv.w, acc[co].w);
      }
    }
  }

  uint idx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 val = float4(acc[co2]) * CB.scale[co2] + CB.bias[co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * C.eyeFeat2 + (co2 * C.plane + idx) * 4u, quantPackI8(r, C.qScale));
  }
}
#endif

#ifdef PASS_DEC_FUSE_F8_I8
#define C2 (F2 / 4)
#define C4 (F4 / 4)
// OutTex[eye] -> F_t[0..3], HistOutTex[eye] -> F_t[4..7] (at 1/2 grid gw x gh)
struct DecFuseF8CB {
  uint4 wSkip[9 * C2 * (C2 + 2)];  // outputs F2 + 8ch F_t
  uint4 wUp[4 * C4 * (C2 + 2)];
  float4 scaleSkip[C2 + 2];
  float4 scaleUp[C2 + 2];
  float4 bias[C2 + 2];
  float4 alpha[C2 + 2];
};
ConstantBuffer<DecFuseF8CB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  const uint OC4 = C2 + 2u;
  int4 accS[C2 + 2], accU[C2 + 2];
  [unroll] for (uint o = 0; o < OC4; o++) { accS[o] = 0; accU[o] = 0; }

  [unroll] for (uint ci = 0; ci < C2; ci++) {
    uint base = eye * C.eyeFeat2 + (ci * C.plane + cy * C.pw + cx) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint4 xv = FinA.Load4(base + ky * C.pw * 4u);
      uint wBase = (ci * 9u + ky * 3u) * OC4;
      [unroll] for (uint co = 0; co < OC4; co++) {
        uint4 w0 = CB.wSkip[wBase + 0u * OC4 + co];
        uint4 w1 = CB.wSkip[wBase + 1u * OC4 + co];
        uint4 w2 = CB.wSkip[wBase + 2u * OC4 + co];
        accS[co].x = dot4add_i8packed(xv.x, w0.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.x, w0.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.x, w0.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.x, w0.w, accS[co].w);

        accS[co].x = dot4add_i8packed(xv.y, w1.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.y, w1.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.y, w1.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.y, w1.w, accS[co].w);

        accS[co].x = dot4add_i8packed(xv.z, w2.x, accS[co].x);
        accS[co].y = dot4add_i8packed(xv.z, w2.y, accS[co].y);
        accS[co].z = dot4add_i8packed(xv.z, w2.z, accS[co].z);
        accS[co].w = dot4add_i8packed(xv.z, w2.w, accS[co].w);
      }
    }
  }

  uint qIdx = ((cy >> 1u) + 1u) * C.qpw + ((cx >> 1u) + 1u);
  uint phase = ((cy & 1u) << 1u) | (cx & 1u);
  [unroll] for (uint ci4 = 0; ci4 < C4; ci4++) {
    uint pk = FinB.Load(eye * C.eyeFeat4 + (ci4 * C.qplane + qIdx) * 4u);
    uint wBase = (phase * C4 + ci4) * OC4;
    [unroll] for (uint co = 0; co < OC4; co++) {
      uint4 wv = CB.wUp[wBase + co];
      accU[co].x = dot4add_i8packed(pk, wv.x, accU[co].x);
      accU[co].y = dot4add_i8packed(pk, wv.y, accU[co].y);
      accU[co].z = dot4add_i8packed(pk, wv.z, accU[co].z);
      accU[co].w = dot4add_i8packed(pk, wv.w, accU[co].w);
    }
  }

  uint idx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint co2 = 0; co2 < C2; co2++) {
    float4 val = float4(accS[co2]) * CB.scaleSkip[co2] + float4(accU[co2]) * CB.scaleUp[co2] + CB.bias[co2];
    float4 r = select(val > 0.0f, val, val * CB.alpha[co2]);
    OutBuf.Store(eye * C.eyeFeat2 + (co2 * C.plane + idx) * 4u, quantPackI8(r, C.qScale));
  }
  // F_t (8ch -> 2 x RGBA8 textures at 1/2 grid)
  float4 f0 = saturate(float4(accS[C2]) * CB.scaleSkip[C2] + float4(accU[C2]) * CB.scaleUp[C2] + CB.bias[C2]);
  float4 f1 = saturate(float4(accS[C2 + 1]) * CB.scaleSkip[C2 + 1] + float4(accU[C2 + 1]) * CB.scaleUp[C2 + 1] + CB.bias[C2 + 1]);
  OutTex[eye][uint2(cx, cy)] = f0;
  HistOutTex[eye][uint2(cx, cy)] = f1;
}
#endif

#ifdef PASS_HEAD_KPN_I8
#define C4 (F2 / 4)
// Predicts 4x4 output pixels' 3x3 spatial filter weights over x (4 phases x 9 taps, or per-pixel 9 taps = 36 C4)
// plus 16ch alpha (4 C4) = 40 C4 groups total via 1x1 INT8 dot4add_i8packed, then applies to x 3x3 -> (s.rgb, alpha)
struct HeadKpnCB {
  uint4 nlK[C4 * 36];     // 16 -> 144 ch (16 pixels x 9 taps)
  uint4 nlA[C4 * 4];      // 16 -> 16 ch
  float4 nlScaleK[36];
  float4 nlScaleA[4];
  float4 biasK[36];
  float4 biasA[4];
  float4 prm;
};
ConstantBuffer<HeadKpnCB> CB : register(b1);

#define HGX 16
#define HGY 8
#define KPW (HGX * 2 + 2)
#define KPH (HGY * 2 + 2)
groupshared float16_t4 shX[KPH][KPW];

float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

[numthreads(HGX, HGY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int W = int(C.gw * 2u);
  int H = int(C.gh * 2u);
  int bx = int(gid.x * HGX * 2u) - 1;
  int by = int(gid.y * HGY * 2u) - 1;
  uint tid = gt.y * HGX + gt.x;

  for (uint i = tid; i < KPW * KPH; i += HGX * HGY) {
    int lx = int(i % KPW);
    int ly = int(i / KPW);
    int px = clamp(bx + lx, 0, W - 1);
    int py = clamp(by + ly, 0, H - 1);
    shX[ly][lx] = float16_t4(InTex[eye].Load(int3(px, py, 0)));
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * HGX + gt.x;
  uint cy = gid.y * HGY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
  uint pk[C4];
  [unroll] for (uint ci = 0; ci < C4; ci++)
    pk[ci] = FinA.Load(eye * C.eyeFeat2 + (ci * C.plane + fIdx) * 4u);

  int4 nlAccA[4];
  [unroll] for (uint ao = 0; ao < 4; ao++) nlAccA[ao] = 0;
  [unroll] for (uint ciA = 0; ciA < C4; ciA++) {
    uint wBaseA = ciA * 4u;
    [unroll] for (uint coa = 0; coa < 4; coa++) {
      uint4 wv = CB.nlA[wBaseA + coa];
      nlAccA[coa].x = dot4add_i8packed(pk[ciA], wv.x, nlAccA[coa].x);
      nlAccA[coa].y = dot4add_i8packed(pk[ciA], wv.y, nlAccA[coa].y);
      nlAccA[coa].z = dot4add_i8packed(pk[ciA], wv.z, nlAccA[coa].z);
      nlAccA[coa].w = dot4add_i8packed(pk[ciA], wv.w, nlAccA[coa].w);
    }
  }

  const float aMin = CB.prm.x;
  uint ox = cx * 4u;
  uint oy = cy * 4u;
  uint lxBase = gt.x * 2u + 1u;
  uint lyBase = gt.y * 2u + 1u;

  // Process 4 output rows (2x2 input pixels = 4x4 output pixels; each 2x2 sub-block shares center LR pixel)
  [loop] for (uint dy = 0; dy < 4; dy++) {
    float4 av = float4(nlAccA[dy]) * CB.nlScaleA[dy] + CB.biasA[dy];
    int4 kAcc[9];  // 9 taps x 4 horizontal output pixels dx=0..3
    [unroll] for (uint t = 0; t < 9; t++) kAcc[t] = 0;
    [unroll] for (uint ciK = 0; ciK < C4; ciK++) {
      uint wBase = (ciK * 36u) + dy * 9u;
      [unroll] for (uint t = 0; t < 9; t++) {
        uint4 wv = CB.nlK[wBase + t];
        kAcc[t].x = dot4add_i8packed(pk[ciK], wv.x, kAcc[t].x);
        kAcc[t].y = dot4add_i8packed(pk[ciK], wv.y, kAcc[t].y);
        kAcc[t].z = dot4add_i8packed(pk[ciK], wv.z, kAcc[t].z);
        kAcc[t].w = dot4add_i8packed(pk[ciK], wv.w, kAcc[t].w);
      }
    }
    uint iy = lyBase + (dy >> 1u);
    [unroll] for (uint dx = 0; dx < 4; dx++) {
      uint ix = lxBase + (dx >> 1u);
      float w[9];
      float wsum = 1e-4f;
      [unroll] for (uint t = 0; t < 9; t++) {
        float val = float(kAcc[t][dx]) * CB.nlScaleK[dy * 9u + t][dx] + CB.biasK[dy * 9u + t][dx];
        w[t] = exp(clamp(val, -6.0f, 6.0f));
        wsum += w[t];
      }
      float invSum = 1.0f / wsum;
      float3 rgb = 0.0f;
      [unroll] for (uint t2 = 0; t2 < 9; t2++) {
        int kx = int(t2 % 3u) - 1;
        int ky = int(t2 / 3u) - 1;
        rgb += float3(shX[int(iy) + ky][int(ix) + kx].rgb) * (w[t2] * invSum);
      }
      float al = aMin + (1.0f - aMin) * sigm(av[dx]);
      OutTex[eye][uint2(ox + dx, oy + dy)] = float4(rgb, al);
    }
  }
}
#endif

// ============================================================================
// 10. PASS_INIT_HIST: 2x bilinear upscale (align_corners=False) of InTex -> HistOutTex
// ============================================================================
#ifdef PASS_INIT_HIST
[numthreads(16, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
  uint eye = gid.z;
  uint W2 = C.gw * 4u;
  uint H2 = C.gh * 4u;
  if (gid.x >= W2 || gid.y >= H2) return;
  int maxX = int(C.gw * 2u) - 1;
  int maxY = int(C.gh * 2u) - 1;
  float u = max((float(gid.x) + 0.5f) * 0.5f - 0.5f, 0.0f);
  float v = max((float(gid.y) + 0.5f) * 0.5f - 0.5f, 0.0f);
  int x0 = min(int(floor(u)), maxX);
  int y0 = min(int(floor(v)), maxY);
  int x1 = min(x0 + 1, maxX);
  int y1 = min(y0 + 1, maxY);
  float fx = u - float(x0);
  float fy = v - float(y0);
  float3 c00 = InTex[eye].Load(int3(x0, y0, 0)).rgb;
  float3 c10 = InTex[eye].Load(int3(x1, y0, 0)).rgb;
  float3 c01 = InTex[eye].Load(int3(x0, y1, 0)).rgb;
  float3 c11 = InTex[eye].Load(int3(x1, y1, 0)).rgb;
  float3 c = lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
  HistOutTex[eye][gid.xy] = float4(saturate(c), 1.0f);
}
#endif

// ============================================================================
// PASS_HEAD_TAA_FUSED (2026-12-08): head_pack + taa_1px in one pass. The group computes the head of a tile of
// FT x FT half-grid cells plus a 1-cell ring (each thread one cell) into LDS, as RGBA8 like sTex (same rounding, so
// the output matches the two-pass path), then runs the TAA of the tile's (4 FT)^2 output pixels from LDS. sTex never
// goes to VRAM. Uses HeadPackCB (its m[] carries the motion rows too).
// ============================================================================
#ifdef PASS_HEAD_TAA_FUSED
#ifndef DUAL_OUT
#define DUAL_OUT 1
#endif
#ifndef HIST_ONLY
#define HIST_ONLY 0  // 1: only the kept output (the driver's resample reads it), no OutTex
#endif
#define C4 (F2 / 4)
struct HeadPackCB {
  float4 m[6];
  uint4 nlS[C4 * 12];
  uint4 nlA[C4 * 4];
  float4 nlScaleS[12];
  float4 nlScaleA[4];
  uint4 lin[9 * 3 * 8];
  uint4 biasS[6];
  float4 biasA[4];
  float4 prm;
};
ConstantBuffer<HeadPackCB> CB : register(b1);

#define FT 14                 // interior cells per side
#define FC (FT + 2)           // cells with the ring = threads per side (16 x 16 = 256)
#define FI (FC + 2)           // input cells for the head's 3x3 linear part
#define FP (FC * 4)           // LDS pixels per side
groupshared float16_t4 shIn[FI * FI][3];
groupshared uint shS[FP * FP];  // RGBA8: s.rgb, alpha

float sigmF(float x) { return 1.0f / (1.0f + exp(-x)); }
uint packUnorm4(float4 v) {
  uint4 q = uint4(round(saturate(v) * 255.0f));
  return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}
float4 unpackUnorm4(uint u) {
  return float4(u & 255u, (u >> 8) & 255u, (u >> 16) & 255u, u >> 24) / 255.0f;
}

[numthreads(FC, FC, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint tid = gt.y * FC + gt.x;
  int c0x = int(gid.x * FT) - 1;  // cell of thread (0, 0)
  int c0y = int(gid.y * FT) - 1;

  for (uint i = tid; i < FI * FI; i += FC * FC) {
    int cx = clamp(c0x - 1 + int(i % FI), 0, int(C.gw) - 1);
    int cy = clamp(c0y - 1 + int(i / FI), 0, int(C.gh) - 1);
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    shIn[i][0] = float16_t4(p00.r, p10.r, p01.r, p11.r);
    shIn[i][1] = float16_t4(p00.g, p10.g, p01.g, p11.g);
    shIn[i][2] = float16_t4(p00.b, p10.b, p01.b, p11.b);
  }
  GroupMemoryBarrierWithGroupSync();

  // ---- head: one cell per thread (cells outside the image are never read: skipped) ----
  int cxs = c0x + int(gt.x);
  int cys = c0y + int(gt.y);
  if (cxs >= 0 && cys >= 0 && cxs < int(C.gw) && cys < int(C.gh)) {
    uint cx = uint(cxs), cy = uint(cys);
    float16_t4 accS[12];
    int4 nlAccS[12], nlAccA[4];
    [unroll] for (uint no = 0; no < 12; no++) nlAccS[no] = 0;
    [unroll] for (uint ao = 0; ao < 4; ao++) nlAccA[ao] = 0;

    uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
    [unroll] for (uint ci = 0; ci < C4; ci++) {
      uint pk = FinA.Load(eye * C.eyeFeat2 + (ci * C.plane + fIdx) * 4u);
      uint wBaseS = ci * 12u;
      [unroll] for (uint co = 0; co < 12; co++) {
        uint4 wv = CB.nlS[wBaseS + co];
        nlAccS[co].x = dot4add_i8packed(pk, wv.x, nlAccS[co].x);
        nlAccS[co].y = dot4add_i8packed(pk, wv.y, nlAccS[co].y);
        nlAccS[co].z = dot4add_i8packed(pk, wv.z, nlAccS[co].z);
        nlAccS[co].w = dot4add_i8packed(pk, wv.w, nlAccS[co].w);
      }
      uint wBaseA = ci * 4u;
      [unroll] for (uint coa = 0; coa < 4; coa++) {
        uint4 wv = CB.nlA[wBaseA + coa];
        nlAccA[coa].x = dot4add_i8packed(pk, wv.x, nlAccA[coa].x);
        nlAccA[coa].y = dot4add_i8packed(pk, wv.y, nlAccA[coa].y);
        nlAccA[coa].z = dot4add_i8packed(pk, wv.z, nlAccA[coa].z);
        nlAccA[coa].w = dot4add_i8packed(pk, wv.w, nlAccA[coa].w);
      }
    }
    [unroll] for (uint o = 0; o < 6; o++) {
      uint4 bq = CB.biasS[o];
      accS[o * 2] = unpackF16_lo(bq.xy) + float16_t4(float4(nlAccS[o * 2]) * CB.nlScaleS[o * 2]);
      accS[o * 2 + 1] = unpackF16_lo(bq.zw) + float16_t4(float4(nlAccS[o * 2 + 1]) * CB.nlScaleS[o * 2 + 1]);
    }
    [unroll] for (uint t = 0; t < 9; t++) {
      uint lidx = (gt.y + t / 3u) * FI + gt.x + (t % 3u);
      [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
        float16_t4 r = shIn[lidx][ci2];
        uint wBase = (t * 3u + ci2) * 8u;
        [unroll] for (uint co2 = 0; co2 < 4; co2++) {
          uint4 q01 = CB.lin[wBase + co2 * 2u];
          uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
          float16_t4 k0 = unpackF16_lo(q01.xy), k1 = unpackF16_lo(q01.zw);
          float16_t4 k2 = unpackF16_lo(q23.xy), k3 = unpackF16_lo(q23.zw);
          uint outIdx = ci2 * 4u + co2;
          accS[outIdx] = mad(k0, r.xxxx, mad(k1, r.yyyy, mad(k2, r.zzzz, mad(k3, r.wwww, accS[outIdx]))));
        }
      }
    }
    const float aMin = CB.prm.x;
    uint lb = gt.x * 4u;
    [unroll] for (uint dy = 0; dy < 4; dy++) {
      float4 av = float4(nlAccA[dy]) * CB.nlScaleA[dy] + CB.biasA[dy];
      float16_t4 rr = accS[dy];
      float16_t4 gg = accS[4u + dy];
      float16_t4 bb = accS[8u + dy];
      uint row = (gt.y * 4u + dy) * FP + lb;
      shS[row + 0u] = packUnorm4(float4(rr.x, gg.x, bb.x, aMin + (1.0f - aMin) * sigmF(av.x)));
      shS[row + 1u] = packUnorm4(float4(rr.y, gg.y, bb.y, aMin + (1.0f - aMin) * sigmF(av.y)));
      shS[row + 2u] = packUnorm4(float4(rr.z, gg.z, bb.z, aMin + (1.0f - aMin) * sigmF(av.z)));
      shS[row + 3u] = packUnorm4(float4(rr.w, gg.w, bb.w, aMin + (1.0f - aMin) * sigmF(av.w)));
    }
  }
  GroupMemoryBarrierWithGroupSync();

  // ---- TAA over the interior (4 FT)^2 output pixels (same arithmetic as taa_1px) ----
  const int W2 = int(C.gw * 4u);
  const int H2 = int(C.gh * 4u);
  const int ox0 = int(gid.x * FT) * 4;  // output pixel of LDS pixel (4, 4)
  const int oy0 = int(gid.y * FT) * 4;
  const float3 r0 = CB.m[eye * 3u].xyz;
  const float3 r1 = CB.m[eye * 3u + 1u].xyz;
  const float3 r2 = CB.m[eye * 3u + 2u].xyz;
  for (uint p = tid; p < FT * 4u * FT * 4u; p += FC * FC) {
    int X = ox0 + int(p % (FT * 4u));
    int Y = oy0 + int(p / (FT * 4u));
    if (X >= W2 || Y >= H2) continue;
    // neighbours clamped to the image in output pixels, then to LDS (the ring covers +-1 px of the interior)
    int lxm = clamp(X - 1, 0, W2 - 1) - ox0 + 4, lx0 = X - ox0 + 4, lxp = clamp(X + 1, 0, W2 - 1) - ox0 + 4;
    int lym = clamp(Y - 1, 0, H2 - 1) - oy0 + 4, ly0 = Y - oy0 + 4, lyp = clamp(Y + 1, 0, H2 - 1) - oy0 + 4;
    float16_t4 c = float16_t4(unpackUnorm4(shS[ly0 * FP + lx0]));
    float16_t3 lo = c.rgb, hi = c.rgb;
    int lxs[3] = {lxm, lx0, lxp};
    int lys[3] = {lym, ly0, lyp};
    [unroll] for (int a = 0; a < 3; a++) {
      [unroll] for (int b = 0; b < 3; b++) {
        if (a == 1 && b == 1) continue;
        float16_t3 v = float16_t3(unpackUnorm4(shS[lys[a] * FP + lxs[b]]).rgb);
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
    float2 uv = warpUv(float(X) + 0.5f, float(Y) + 0.5f, r0, r1, r2, 1.0f / float(W2), 1.0f / float(H2));
    float3 h = HistTex[eye].SampleLevel(linSamp, uv, 0).rgb;
    float3 hc = min(max(h, float3(lo)), float3(hi));
    float al = float(c.a);
    float3 y = al * float3(c.rgb) + (1.0f - al) * hc;
#if !HIST_ONLY
    OutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#endif
#if DUAL_OUT
    HistOutTex[eye][uint2(X, Y)] = float4(y, 1.0f);
#endif
  }
}
#endif
