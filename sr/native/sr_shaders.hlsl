// Native D3D12 RenderSR (s2d 2, rgb, base none, head_split, x2) shaders (2026-12-03).
// Compiled with -enable-16bit-types, cs_6_4, -HV 2021.
// Defines: F (trunk width, multiple of 4), and one of:
//   PASS_ENTRY / PASS_ENTRY_I8
//   PASS_BODY_FP16 / PASS_BODY_WINO / PASS_BODY_I8
//   PASS_HEAD / PASS_HEAD_I8
// Optional tuning defines:
//   BODY_PX (1 or 2), BODY_UNROLL (0 or 1), BODY_WG_X/Y,
//   ENTRY_I8_DOT4 (0 or 1), ENTRY_PX (1 or 2), ENTRY_NOLDS (0 or 1),
//   HEAD_NL_I8 (0 or 1), HEAD_UNROLL (0 or 1), HEAD_NOLDS (0 or 1), HEAD_WG_X/Y, TEX_IO (0 or 1)

struct Consts {
  uint gw, gh;      // grid (LR / 2)
  uint pw, ph;      // padded grid (even >= gw+2, gh+2)
  uint plane;       // pw * ph (elements per C4 plane)
  uint eyeIn;       // bytes between eyes: input image
  uint eyeFeat;     // bytes between eyes: feature buffer
  uint eyeOut;      // bytes between eyes: output image
  float qScale;     // quantization multiplier (entry_i8: invQ1, body_i8: invQNext, head_i8: qLast)
  uint pad0, pad1, pad2;
};
ConstantBuffer<Consts> C : register(b0);
ByteAddressBuffer Fin : register(t1);    // features in (NC4HW padded)
RWByteAddressBuffer Out : register(u0);  // features out (NC4HW padded) or output RGBA8
// Recurrent mode (TaaRecSR, section 6): Z = s and the warped history, H = the previous output, Bin = blend features
RWByteAddressBuffer Zb : register(u4);
RWByteAddressBuffer Hb : register(u5);
RWByteAddressBuffer Bin : register(u6);
#ifndef HEAD_REC
#define HEAD_REC 0
#endif
#define ZPLANES 24u
uint zAddr(uint eye, uint g, int cx, int cy) {
  return eye * (ZPLANES * C.plane * 8u) + (g * C.plane + uint(cy + 1) * C.pw + uint(cx + 1)) * 8u;
}
#ifndef TEX_IO
#define TEX_IO 0
#endif
#if TEX_IO
Texture2D<float4> InTex[2] : register(t2);
RWTexture2D<unorm float4> OutTex[2] : register(u2);
#else
ByteAddressBuffer Img : register(t0);    // input RGBA8 (W = 2*gw)
#endif

#define C4 (F / 4)

#ifndef BODY_PX
#define BODY_PX 2
#endif
#ifndef BODY_UNROLL
#define BODY_UNROLL 1
#endif
#ifndef BODY_WG_X
#define BODY_WG_X 16
#endif
#ifndef BODY_WG_Y
#define BODY_WG_Y 8
#endif
#ifndef ENTRY_NOLDS
#define ENTRY_NOLDS 1
#endif
#ifndef ENTRY_I8_DOT4
#define ENTRY_I8_DOT4 1
#endif
#ifndef ENTRY_PX
#define ENTRY_PX 1
#endif
#ifndef HEAD_NOLDS
#define HEAD_NOLDS 0
#endif
#ifndef HEAD_NL_I8
#define HEAD_NL_I8 0
#endif
#ifndef HEAD_UNROLL
#define HEAD_UNROLL 1
#endif
#ifndef HEAD_WG_X
#define HEAD_WG_X 16
#endif
#ifndef HEAD_WG_Y
#define HEAD_WG_Y 8
#endif
#ifndef HEAD_GROUPS
#define HEAD_GROUPS 1
#endif

float16_t4 unpackF16_lo(uint2 u) {
  return asfloat16(uint16_t4(uint16_t(u.x & 0xFFFF), uint16_t(u.x >> 16),
                             uint16_t(u.y & 0xFFFF), uint16_t(u.y >> 16)));
}
uint2 packF16(float16_t4 v) {
  uint16_t4 h = asuint16(v);
  return uint2(uint(h.x) | (uint(h.y) << 16), uint(h.z) | (uint(h.w) << 16));
}
uint4 packF16_2(float16_t4 a, float16_t4 b) {
  return uint4(packF16(a), packF16(b));
}

uint quantPackI8(float4 v, float invQ) {
  int4 q = int4(round(clamp(v * invQ, -127.0f, 127.0f)));
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}

#if TEX_IO
uint loadTexPxI8(uint eye, int px, int py) {
  int W = int(C.gw * 2u);
  int H = int(C.gh * 2u);
  if (px < 0 || py < 0 || px >= W || py >= H) return 0x80808080u;
  float3 rgb = InTex[eye].Load(int3(px, py, 0)).rgb;
  int3 q = int3(round(saturate(rgb) * 255.0f)) - 128;
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | 0x80000000u;
}
#else
void unpackCellRGB(uint4 p, out float16_t4 r, out float16_t4 g, out float16_t4 b) {
  float s = 1.0f / 255.0f;
  r = float16_t4(float4(p & 255u) * s);
  g = float16_t4(float4((p >> 8) & 255u) * s);
  b = float16_t4(float4((p >> 16) & 255u) * s);
}

uint4 loadCellRGBA(uint eye, int cx, int cy) {
  uint x = uint(cx) * 2u;
  uint y = uint(cy) * 2u;
  uint W = C.gw * 2u;
  uint base = eye * C.eyeIn;
  uint2 r0 = Img.Load2(base + (y * W + x) * 4u);
  uint2 r1 = Img.Load2(base + ((y + 1u) * W + x) * 4u);
  return uint4(r0, r1);
}
#endif

// ============================================================================
// 1. PASS_ENTRY / PASS_ENTRY_I8: 3x3 (12 -> F) + PReLU, zero padding
// ============================================================================
#if defined(PASS_ENTRY_I8) && ENTRY_I8_DOT4
struct EntryI8CB {
  // [tap 0..8][pixel_in_2x2 0..3][co 0..C4-1] -> uint4 (4 out channels x packed (R, G, B, 0) i8)
  uint4 w[9 * 4 * C4];
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
};
ConstantBuffer<EntryI8CB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x0 = gid.x * (16u * ENTRY_PX) + gt.x * ENTRY_PX;
  uint y = gid.y * 8u + gt.y;
  if (x0 >= C.gw || y >= C.gh) return;

  int4 acc0[C4];
#if ENTRY_PX == 2
  int4 acc1[C4];
#endif
  [unroll] for (uint o = 0; o < C4; o++) {
    acc0[o] = 0;
#if ENTRY_PX == 2
    acc1[o] = 0;
#endif
  }

  uint W = C.gw * 2u;
  uint imgBase = eye * C.eyeIn;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
#if TEX_IO
    int px0 = (int(x0) - 1) * 2;
    int py = (int(y) + int(ky) - 1) * 2;
    uint4 c0 = uint4(loadTexPxI8(eye, px0 + 0, py), loadTexPxI8(eye, px0 + 1, py),
                     loadTexPxI8(eye, px0 + 0, py + 1), loadTexPxI8(eye, px0 + 1, py + 1));
    uint4 c1 = uint4(loadTexPxI8(eye, px0 + 2, py), loadTexPxI8(eye, px0 + 3, py),
                     loadTexPxI8(eye, px0 + 2, py + 1), loadTexPxI8(eye, px0 + 3, py + 1));
    uint4 c2 = uint4(loadTexPxI8(eye, px0 + 4, py), loadTexPxI8(eye, px0 + 5, py),
                     loadTexPxI8(eye, px0 + 4, py + 1), loadTexPxI8(eye, px0 + 5, py + 1));
#if ENTRY_PX == 2
    uint4 c3 = uint4(loadTexPxI8(eye, px0 + 6, py), loadTexPxI8(eye, px0 + 7, py),
                     loadTexPxI8(eye, px0 + 6, py + 1), loadTexPxI8(eye, px0 + 7, py + 1));
#endif
#else
    int cy = int(y) + int(ky) - 1;
    uint4 rA0 = 0x80808080u, rA1 = 0x80808080u;
    uint4 rB0 = 0x80808080u, rB1 = 0x80808080u;
    if (cy >= 0 && cy < int(C.gh)) {
      uint py = uint(cy) * 2u;
      if (x0 > 0u) {
        rA0 = Img.Load4(imgBase + (py * W + (x0 - 1u) * 2u) * 4u) ^ 0x80808080u;
        rA1 = Img.Load4(imgBase + ((py + 1u) * W + (x0 - 1u) * 2u) * 4u) ^ 0x80808080u;
      } else {
        rA0.zw = Img.Load2(imgBase + (py * W) * 4u) ^ 0x80808080u;
        rA1.zw = Img.Load2(imgBase + ((py + 1u) * W) * 4u) ^ 0x80808080u;
      }
      if ((x0 + 1u) < C.gw) {
#if ENTRY_PX == 2
        if ((x0 + 2u) < C.gw) {
          rB0 = Img.Load4(imgBase + (py * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
          rB1 = Img.Load4(imgBase + ((py + 1u) * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
        } else {
          rB0.xy = Img.Load2(imgBase + (py * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
          rB1.xy = Img.Load2(imgBase + ((py + 1u) * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
        }
#else
        rB0.xy = Img.Load2(imgBase + (py * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
        rB1.xy = Img.Load2(imgBase + ((py + 1u) * W + (x0 + 1u) * 2u) * 4u) ^ 0x80808080u;
#endif
      }
    }
    // 4 cells: c0=rA.{xy}, c1=rA.{zw}, c2=rB.{xy}, c3=rB.{zw}
    uint4 c0 = uint4(rA0.xy, rA1.xy);
    uint4 c1 = uint4(rA0.zw, rA1.zw);
    uint4 c2 = uint4(rB0.xy, rB1.xy);
#if ENTRY_PX == 2
    uint4 c3 = uint4(rB0.zw, rB1.zw);
#endif
#endif
    uint4 cells0[3] = { c0, c1, c2 };
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint4 p = cells0[kx];
      uint wBase = (ky * 3u + kx) * 4u * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 w0 = CB.w[wBase + 0u * C4 + co];
        uint4 w1 = CB.w[wBase + 1u * C4 + co];
        uint4 w2 = CB.w[wBase + 2u * C4 + co];
        uint4 w3 = CB.w[wBase + 3u * C4 + co];
        acc0[co].x = dot4add_i8packed(p.x, w0.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(p.x, w0.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(p.x, w0.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(p.x, w0.w, acc0[co].w);

        acc0[co].x = dot4add_i8packed(p.y, w1.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(p.y, w1.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(p.y, w1.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(p.y, w1.w, acc0[co].w);

        acc0[co].x = dot4add_i8packed(p.z, w2.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(p.z, w2.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(p.z, w2.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(p.z, w2.w, acc0[co].w);

        acc0[co].x = dot4add_i8packed(p.w, w3.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(p.w, w3.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(p.w, w3.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(p.w, w3.w, acc0[co].w);
      }
    }
#if ENTRY_PX == 2
    uint4 cells1[3] = { c1, c2, c3 };
    [unroll] for (uint kx2 = 0; kx2 < 3; kx2++) {
      uint4 p = cells1[kx2];
      uint wBase = (ky * 3u + kx2) * 4u * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 w0 = CB.w[wBase + 0u * C4 + co];
        uint4 w1 = CB.w[wBase + 1u * C4 + co];
        uint4 w2 = CB.w[wBase + 2u * C4 + co];
        uint4 w3 = CB.w[wBase + 3u * C4 + co];
        acc1[co].x = dot4add_i8packed(p.x, w0.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(p.x, w0.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(p.x, w0.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(p.x, w0.w, acc1[co].w);

        acc1[co].x = dot4add_i8packed(p.y, w1.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(p.y, w1.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(p.y, w1.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(p.y, w1.w, acc1[co].w);

        acc1[co].x = dot4add_i8packed(p.z, w2.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(p.z, w2.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(p.z, w2.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(p.z, w2.w, acc1[co].w);

        acc1[co].x = dot4add_i8packed(p.w, w3.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(p.w, w3.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(p.w, w3.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(p.w, w3.w, acc1[co].w);
      }
    }
#endif
  }

  uint idx = (y + 1u) * C.pw + (x0 + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 sc = CB.scale[co2], bs = CB.bias[co2], al = CB.alpha[co2];
    float4 r0 = float4(acc0[co2]) * sc + bs;
    r0 = select(r0 > 0.0f, r0, r0 * al);
    int4 q0 = int4(round(clamp(r0, -127.0f, 127.0f)));
    uint p0 = (uint(q0.x & 255)) | (uint(q0.y & 255) << 8) | (uint(q0.z & 255) << 16) | (uint(q0.w & 255) << 24);
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 4u;
#if ENTRY_PX == 2
    float4 r1 = float4(acc1[co2]) * sc + bs;
    r1 = select(r1 > 0.0f, r1, r1 * al);
    int4 q1 = int4(round(clamp(r1, -127.0f, 127.0f)));
    uint p1 = (uint(q1.x & 255)) | (uint(q1.y & 255) << 8) | (uint(q1.z & 255) << 16) | (uint(q1.w & 255) << 24);
    if ((x0 + 1u) < C.gw) Out.Store2(byteOff, uint2(p0, p1));
    else Out.Store(byteOff, p0);
#else
    Out.Store(byteOff, p0);
#endif
  }
}
#elif defined(PASS_ENTRY) || defined(PASS_ENTRY_I8)
struct EntryCB {
  uint4 w[54 * C4];
  uint4 bias[(C4 + 1) / 2];
  uint4 alpha[(C4 + 1) / 2];
};
ConstantBuffer<EntryCB> CB : register(b1);

#if ENTRY_NOLDS
[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x0 = gid.x * 32u + gt.x * 2u;
  uint y = gid.y * 8u + gt.y;
  if (x0 >= C.gw || y >= C.gh) return;

  float16_t4 acc0[C4], acc1[C4];
  [unroll] for (uint o = 0; o < C4; o++) {
    uint4 bq = CB.bias[o >> 1];
    float16_t4 bv = unpackF16_lo((o & 1) ? bq.zw : bq.xy);
    acc0[o] = bv;
    acc1[o] = bv;
  }

  uint W = C.gw * 2u;
  uint imgBase = eye * C.eyeIn;
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    int cy = int(y) + int(ky) - 1;
    if (cy >= 0 && cy < int(C.gh)) {
      uint py = uint(cy) * 2u;
      // Load 4 cells (cx = x0-1 .. x0+2) = 8 pixels per row
      uint4 rowA0 = (x0 > 0u) ? Img.Load4(imgBase + (py * W + (x0 - 1u) * 2u) * 4u)
                              : uint4(0u, 0u, Img.Load2(imgBase + (py * W) * 4u));
      uint4 rowA1 = (x0 > 0u) ? Img.Load4(imgBase + ((py + 1u) * W + (x0 - 1u) * 2u) * 4u)
                              : uint4(0u, 0u, Img.Load2(imgBase + ((py + 1u) * W) * 4u));
      uint4 rowB0 = ((x0 + 2u) < C.gw) ? Img.Load4(imgBase + (py * W + (x0 + 1u) * 2u) * 4u)
                  : ((x0 + 1u) < C.gw) ? uint4(Img.Load2(imgBase + (py * W + (x0 + 1u) * 2u) * 4u), 0u, 0u)
                                       : uint4(0u, 0u, 0u, 0u);
      uint4 rowB1 = ((x0 + 2u) < C.gw) ? Img.Load4(imgBase + ((py + 1u) * W + (x0 + 1u) * 2u) * 4u)
                  : ((x0 + 1u) < C.gw) ? uint4(Img.Load2(imgBase + ((py + 1u) * W + (x0 + 1u) * 2u) * 4u), 0u, 0u)
                                       : uint4(0u, 0u, 0u, 0u);
      float16_t4 rr[4], gg[4], bb[4];
      unpackCellRGB(uint4(rowA0.xy, rowA1.xy), rr[0], gg[0], bb[0]);
      unpackCellRGB(uint4(rowA0.zw, rowA1.zw), rr[1], gg[1], bb[1]);
      unpackCellRGB(uint4(rowB0.xy, rowB1.xy), rr[2], gg[2], bb[2]);
      unpackCellRGB(uint4(rowB0.zw, rowB1.zw), rr[3], gg[3], bb[3]);

      [unroll] for (uint kx = 0; kx < 3; kx++) {
        uint t = ky * 3u + kx;
        float16_t4 v0[3] = { rr[kx], gg[kx], bb[kx] };
        float16_t4 v1[3] = { rr[kx + 1u], gg[kx + 1u], bb[kx + 1u] };
        [unroll] for (uint ci = 0; ci < 3; ci++) {
          uint wBase = (t * 3u + ci) * C4 * 2u;
          [unroll] for (uint co = 0; co < C4; co++) {
            uint4 q01 = CB.w[wBase + co * 2u];
            uint4 q23 = CB.w[wBase + co * 2u + 1u];
            float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
            float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
            acc0[co] = mad(c0, v0[ci].xxxx, mad(c1, v0[ci].yyyy, mad(c2, v0[ci].zzzz, mad(c3, v0[ci].wwww, acc0[co]))));
            acc1[co] = mad(c0, v1[ci].xxxx, mad(c1, v1[ci].yyyy, mad(c2, v1[ci].zzzz, mad(c3, v1[ci].wwww, acc1[co]))));
          }
        }
      }
    }
  }

  uint idx = (y + 1u) * C.pw + (x0 + 1u);
  bool write2 = (x0 + 1u) < C.gw;
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    uint4 aq = CB.alpha[co2 >> 1];
    float16_t4 al = unpackF16_lo((co2 & 1) ? aq.zw : aq.xy);
    float16_t4 r0 = select(acc0[co2] > (float16_t4)0.0h, acc0[co2], acc0[co2] * al);
    float16_t4 r1 = select(acc1[co2] > (float16_t4)0.0h, acc1[co2], acc1[co2] * al);
#ifdef PASS_ENTRY_I8
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 4u;
    uint p0 = quantPackI8(float4(r0), C.qScale);
    if (write2) Out.Store2(byteOff, uint2(p0, quantPackI8(float4(r1), C.qScale)));
    else Out.Store(byteOff, p0);
#else
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 8u;
    if (write2) Out.Store4(byteOff, packF16_2(r0, r1));
    else Out.Store2(byteOff, packF16(r0));
#endif
  }
}
#else
#define GX 16
#define GY 8
#define TW (GX * 2 + 2)
#define TH (GY + 2)
groupshared float16_t4 shIn[TW * TH][3];

[numthreads(GX, GY, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  int bx = int(gid.x * GX * 2) - 1;
  int by = int(gid.y * GY) - 1;
  uint tid = gt.y * GX + gt.x;
  for (uint i = tid; i < TW * TH; i += GX * GY) {
    int cx = bx + int(i % TW), cy = by + int(i / TW);
    if (cx >= 0 && cy >= 0 && cx < int(C.gw) && cy < int(C.gh)) {
      float16_t4 r, g, b;
  #if TEX_IO
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    r = float16_t4(p00.r, p10.r, p01.r, p11.r);
    g = float16_t4(p00.g, p10.g, p01.g, p11.g);
    b = float16_t4(p00.b, p10.b, p01.b, p11.b);
#else
    unpackCellRGB(loadCellRGBA(eye, cx, cy), r, g, b);
#endif
      shIn[i][0] = r; shIn[i][1] = g; shIn[i][2] = b;
    } else {
      shIn[i][0] = 0.0h; shIn[i][1] = 0.0h; shIn[i][2] = 0.0h;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  uint x0 = gid.x * GX * 2 + gt.x * 2;
  uint y = gid.y * GY + gt.y;
  if (x0 >= C.gw || y >= C.gh) return;

  float16_t4 acc0[C4], acc1[C4];
  [unroll] for (uint o = 0; o < C4; o++) {
    uint4 bq = CB.bias[o >> 1];
    float16_t4 bv = unpackF16_lo((o & 1) ? bq.zw : bq.xy);
    acc0[o] = bv;
    acc1[o] = bv;
  }

  [loop] for (uint t = 0; t < 9; t++) {
    uint lidx = (gt.y + t / 3) * TW + gt.x * 2 + (t % 3);
    [unroll] for (uint ci = 0; ci < 3; ci++) {
      float16_t4 v0 = shIn[lidx][ci];
      float16_t4 v1 = shIn[lidx + 1][ci];
      uint wBase = (t * 3 + ci) * C4 * 2;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 q01 = CB.w[wBase + co * 2];
        uint4 q23 = CB.w[wBase + co * 2 + 1];
        float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
        float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
        acc0[co] = mad(c0, v0.xxxx, mad(c1, v0.yyyy, mad(c2, v0.zzzz, mad(c3, v0.wwww, acc0[co]))));
        acc1[co] = mad(c0, v1.xxxx, mad(c1, v1.yyyy, mad(c2, v1.zzzz, mad(c3, v1.wwww, acc1[co]))));
      }
    }
  }

  uint idx = (y + 1u) * C.pw + (x0 + 1u);
  bool write2 = (x0 + 1u) < C.gw;
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    uint4 aq = CB.alpha[co2 >> 1];
    float16_t4 al = unpackF16_lo((co2 & 1) ? aq.zw : aq.xy);
    float16_t4 r0 = select(acc0[co2] > (float16_t4)0.0h, acc0[co2], acc0[co2] * al);
    float16_t4 r1 = select(acc1[co2] > (float16_t4)0.0h, acc1[co2], acc1[co2] * al);
#ifdef PASS_ENTRY_I8
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 4u;
    uint p0 = quantPackI8(float4(r0), C.qScale);
    if (write2) Out.Store2(byteOff, uint2(p0, quantPackI8(float4(r1), C.qScale)));
    else Out.Store(byteOff, p0);
#else
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 8u;
    if (write2) Out.Store4(byteOff, packF16_2(r0, r1));
    else Out.Store2(byteOff, packF16(r0));
#endif
  }
}
#endif
#endif

// ============================================================================
// 2A. PASS_BODY_FP16: 3x3 F->F + PReLU on NC4HW padded f16
// ============================================================================
#ifdef PASS_BODY_FP16
struct BodyCB {
  uint4 w[9 * C4 * C4 * 2];
  uint4 bias[(C4 + 1) / 2];
  uint4 alpha[(C4 + 1) / 2];
};
ConstantBuffer<BodyCB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x0 = gid.x * (16u * BODY_PX) + gt.x * BODY_PX;
  uint y = gid.y * 8u + gt.y;
  if (x0 >= C.gw || y >= C.gh) return;

  float16_t4 acc0[C4];
#if BODY_PX == 2
  float16_t4 acc1[C4];
#endif
  [unroll] for (uint o = 0; o < C4; o++) {
    uint4 bq = CB.bias[o >> 1];
    float16_t4 bv = unpackF16_lo((o & 1) ? bq.zw : bq.xy);
    acc0[o] = bv;
#if BODY_PX == 2
    acc1[o] = bv;
#endif
  }

#if BODY_UNROLL
  [unroll] for (uint ci = 0; ci < C4; ci++) {
#else
  [loop] for (uint ci = 0; ci < C4; ci++) {
#endif
    uint base = eye * C.eyeFeat + (ci * C.plane + y * C.pw + x0) * 8u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint rowOff = base + ky * C.pw * 8u;
      uint4 qA = Fin.Load4(rowOff);
      float16_t4 v[4];
      v[0] = unpackF16_lo(qA.xy);
      v[1] = unpackF16_lo(qA.zw);
#if BODY_PX == 2
      uint4 qB = Fin.Load4(rowOff + 16u);
      v[2] = unpackF16_lo(qB.xy);
      v[3] = unpackF16_lo(qB.zw);
#else
      v[2] = unpackF16_lo(Fin.Load2(rowOff + 16u));
#endif
      [unroll] for (uint kx = 0; kx < 3; kx++) {
        float16_t4 iv0 = v[kx];
#if BODY_PX == 2
        float16_t4 iv1 = v[kx + 1];
#endif
        uint wBase = ((ci * 9u + ky * 3u + kx) * C4) * 2u;
        [unroll] for (uint co = 0; co < C4; co++) {
          uint4 q01 = CB.w[wBase + co * 2u];
          uint4 q23 = CB.w[wBase + co * 2u + 1u];
          float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
          float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
          acc0[co] = mad(c0, iv0.xxxx, mad(c1, iv0.yyyy, mad(c2, iv0.zzzz, mad(c3, iv0.wwww, acc0[co]))));
#if BODY_PX == 2
          acc1[co] = mad(c0, iv1.xxxx, mad(c1, iv1.yyyy, mad(c2, iv1.zzzz, mad(c3, iv1.wwww, acc1[co]))));
#endif
        }
      }
    }
  }

  uint idx = (y + 1u) * C.pw + (x0 + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    uint4 aq = CB.alpha[co2 >> 1];
    float16_t4 al = unpackF16_lo((co2 & 1) ? aq.zw : aq.xy);
    float16_t4 r0 = select(acc0[co2] > (float16_t4)0.0h, acc0[co2], acc0[co2] * al);
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 8u;
#if BODY_PX == 2
    float16_t4 r1 = select(acc1[co2] > (float16_t4)0.0h, acc1[co2], acc1[co2] * al);
    if ((x0 + 1u) < C.gw) Out.Store4(byteOff, packF16_2(r0, r1));
    else Out.Store2(byteOff, packF16(r0));
#else
    Out.Store2(byteOff, packF16(r0));
#endif
  }
}
#endif

// ============================================================================
// 2B. PASS_BODY_WINO: Winograd F(2x2, 3x3) F->F + PReLU on NC4HW padded f16
// ============================================================================
#ifdef PASS_BODY_WINO
struct WinoCB {
  uint4 w[16 * C4 * C4 * 2];
  uint4 bias[(C4 + 1) / 2];
  uint4 alpha[(C4 + 1) / 2];
};
ConstantBuffer<WinoCB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x0 = gid.x * 32u + gt.x * 2u;
  uint y0 = gid.y * 16u + gt.y * 2u;
  if (x0 >= C.gw || y0 >= C.gh) return;

  float16_t4 m[C4][16];
  [unroll] for (uint o = 0; o < C4; o++)
    [unroll] for (uint p = 0; p < 16; p++)
      m[o][p] = (float16_t4)0.0h;

  [loop] for (uint ci = 0; ci < C4; ci++) {
    uint base = eye * C.eyeFeat + (ci * C.plane + y0 * C.pw + x0) * 8u;
    float16_t4 t[4][4];
    [unroll] for (uint r = 0; r < 4; r++) {
      uint rowOff = base + r * C.pw * 8u;
      uint4 qA = Fin.Load4(rowOff);
      uint4 qB = Fin.Load4(rowOff + 16u);
      t[r][0] = unpackF16_lo(qA.xy); t[r][1] = unpackF16_lo(qA.zw);
      t[r][2] = unpackF16_lo(qB.xy); t[r][3] = unpackF16_lo(qB.zw);
    }
    float16_t4 s[4][4];
    [unroll] for (uint q = 0; q < 4; q++) {
      s[0][q] = t[0][q] - t[2][q];
      s[1][q] = t[1][q] + t[2][q];
      s[2][q] = t[2][q] - t[1][q];
      s[3][q] = t[1][q] - t[3][q];
    }
    float16_t4 v[16];
    [unroll] for (uint r2 = 0; r2 < 4; r2++) {
      v[r2 * 4 + 0] = s[r2][0] - s[r2][2];
      v[r2 * 4 + 1] = s[r2][1] + s[r2][2];
      v[r2 * 4 + 2] = s[r2][2] - s[r2][1];
      v[r2 * 4 + 3] = s[r2][1] - s[r2][3];
    }
    [unroll] for (uint pos = 0; pos < 16; pos++) {
      float16_t4 vp = v[pos];
      uint wBase = (ci * 16u + pos) * C4 * 2u;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 q01 = CB.w[wBase + co * 2u];
        uint4 q23 = CB.w[wBase + co * 2u + 1u];
        float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
        float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
        m[co][pos] = mad(c0, vp.xxxx, mad(c1, vp.yyyy, mad(c2, vp.zzzz, mad(c3, vp.wwww, m[co][pos]))));
      }
    }
  }

  uint idx0 = (y0 + 1u) * C.pw + (x0 + 1u);
  bool writeX1 = (x0 + 1u) < C.gw;
  bool writeY1 = (y0 + 1u) < C.gh;
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    uint4 bq = CB.bias[co2 >> 1];
    float16_t4 bv = unpackF16_lo((co2 & 1) ? bq.zw : bq.xy);
    uint4 aq = CB.alpha[co2 >> 1];
    float16_t4 al = unpackF16_lo((co2 & 1) ? aq.zw : aq.xy);

    float16_t4 r0[4], r1[4];
    [unroll] for (uint q = 0; q < 4; q++) {
      r0[q] = m[co2][0 * 4 + q] + m[co2][1 * 4 + q] + m[co2][2 * 4 + q];
      r1[q] = m[co2][1 * 4 + q] - m[co2][2 * 4 + q] - m[co2][3 * 4 + q];
    }
    float16_t4 y00 = r0[0] + r0[1] + r0[2] + bv;
    float16_t4 y01 = r0[1] - r0[2] - r0[3] + bv;
    float16_t4 y10 = r1[0] + r1[1] + r1[2] + bv;
    float16_t4 y11 = r1[1] - r1[2] - r1[3] + bv;
    y00 = select(y00 > (float16_t4)0.0h, y00, y00 * al);
    y01 = select(y01 > (float16_t4)0.0h, y01, y01 * al);
    y10 = select(y10 > (float16_t4)0.0h, y10, y10 * al);
    y11 = select(y11 > (float16_t4)0.0h, y11, y11 * al);

    uint byteOff0 = eye * C.eyeFeat + (co2 * C.plane + idx0) * 8u;
    if (writeX1) Out.Store4(byteOff0, packF16_2(y00, y01));
    else Out.Store2(byteOff0, packF16(y00));
    if (writeY1) {
      uint byteOff1 = byteOff0 + C.pw * 8u;
      if (writeX1) Out.Store4(byteOff1, packF16_2(y10, y11));
      else Out.Store2(byteOff1, packF16(y10));
    }
  }
}
#endif

// ============================================================================
// 2C. PASS_BODY_I8: 3x3 F->F + PReLU via dot4add_i8packed on NC4HW padded int8x4
// ============================================================================
#ifdef PASS_BODY_I8
struct BodyI8CB {
  uint4 w[9 * C4 * C4];
  float4 scale[C4];
  float4 bias[C4];
  float4 alpha[C4];
};
ConstantBuffer<BodyI8CB> CB : register(b1);

[numthreads(BODY_WG_X, BODY_WG_Y, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint x0 = gid.x * (BODY_WG_X * BODY_PX) + gt.x * BODY_PX;
  uint y = gid.y * BODY_WG_Y + gt.y;
  if (x0 >= C.gw || y >= C.gh) return;

  int4 acc0[C4];
#if BODY_PX == 2
  int4 acc1[C4];
#endif
  [unroll] for (uint o = 0; o < C4; o++) {
    acc0[o] = 0;
#if BODY_PX == 2
    acc1[o] = 0;
#endif
  }

#if BODY_UNROLL
  [unroll] for (uint ci = 0; ci < C4; ci++) {
#else
  [loop] for (uint ci = 0; ci < C4; ci++) {
#endif
    uint base = eye * C.eyeFeat + (ci * C.plane + y * C.pw + x0) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint4 xv = Fin.Load4(base + ky * C.pw * 4u);
      uint wBase = (ci * 9u + ky * 3u) * C4;
      [unroll] for (uint co = 0; co < C4; co++) {
        uint4 w0 = CB.w[wBase + 0u * C4 + co];
        uint4 w1 = CB.w[wBase + 1u * C4 + co];
        uint4 w2 = CB.w[wBase + 2u * C4 + co];
        acc0[co].x = dot4add_i8packed(xv.x, w0.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(xv.x, w0.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(xv.x, w0.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(xv.x, w0.w, acc0[co].w);

        acc0[co].x = dot4add_i8packed(xv.y, w1.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(xv.y, w1.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(xv.y, w1.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(xv.y, w1.w, acc0[co].w);

        acc0[co].x = dot4add_i8packed(xv.z, w2.x, acc0[co].x);
        acc0[co].y = dot4add_i8packed(xv.z, w2.y, acc0[co].y);
        acc0[co].z = dot4add_i8packed(xv.z, w2.z, acc0[co].z);
        acc0[co].w = dot4add_i8packed(xv.z, w2.w, acc0[co].w);
#if BODY_PX == 2
        acc1[co].x = dot4add_i8packed(xv.y, w0.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(xv.y, w0.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(xv.y, w0.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(xv.y, w0.w, acc1[co].w);

        acc1[co].x = dot4add_i8packed(xv.z, w1.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(xv.z, w1.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(xv.z, w1.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(xv.z, w1.w, acc1[co].w);

        acc1[co].x = dot4add_i8packed(xv.w, w2.x, acc1[co].x);
        acc1[co].y = dot4add_i8packed(xv.w, w2.y, acc1[co].y);
        acc1[co].z = dot4add_i8packed(xv.w, w2.z, acc1[co].z);
        acc1[co].w = dot4add_i8packed(xv.w, w2.w, acc1[co].w);
#endif
      }
    }
  }

  uint idx = (y + 1u) * C.pw + (x0 + 1u);
  [unroll] for (uint co2 = 0; co2 < C4; co2++) {
    float4 sc = CB.scale[co2], bs = CB.bias[co2], al = CB.alpha[co2];
    float4 r0 = float4(acc0[co2]) * sc + bs;
    r0 = select(r0 > 0.0f, r0, r0 * al);
    int4 q0 = int4(round(clamp(r0, -127.0f, 127.0f)));
    uint p0 = (uint(q0.x & 255)) | (uint(q0.y & 255) << 8) | (uint(q0.z & 255) << 16) | (uint(q0.w & 255) << 24);
    uint byteOff = eye * C.eyeFeat + (co2 * C.plane + idx) * 4u;
#if BODY_PX == 2
    float4 r1 = float4(acc1[co2]) * sc + bs;
    r1 = select(r1 > 0.0f, r1, r1 * al);
    int4 q1 = int4(round(clamp(r1, -127.0f, 127.0f)));
    uint p1 = (uint(q1.x & 255)) | (uint(q1.y & 255) << 8) | (uint(q1.z & 255) << 16) | (uint(q1.w & 255) << 24);
    if ((x0 + 1u) < C.gw) Out.Store2(byteOff, uint2(p0, p1));
    else Out.Store(byteOff, p0);
#else
    Out.Store(byteOff, p0);
#endif
  }
}
#endif

// ============================================================================
// 3. PASS_HEAD / PASS_HEAD_I8: lin (3x3 12->48 replicate) + nl (1x1 F->48) + ps4 -> RGBA8
// ============================================================================
#if defined(PASS_HEAD) || defined(PASS_HEAD_I8)
struct HeadCB {
#if HEAD_GROUPS == 3
  uint4 lin[216];
#else
  uint4 lin[648];
#endif
#if defined(PASS_HEAD_I8) && HEAD_NL_I8
  uint4 nl[12 * C4];
  float4 nlScale[12];
#else
  uint4 nl[24 * C4];
#endif
  uint4 bias[6];
};
ConstantBuffer<HeadCB> CB : register(b1);

#if HEAD_NOLDS
[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  float16_t4 acc[12];
  [unroll] for (uint o = 0; o < 6; o++) {
    uint4 bq = CB.bias[o];
    acc[o * 2] = unpackF16_lo(bq.xy);
    acc[o * 2 + 1] = unpackF16_lo(bq.zw);
  }

  // nl: 1x1 on features at (cx+1, cy+1)
  uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
  [unroll] for (uint ci = 0; ci < C4; ci++) {
#ifdef PASS_HEAD_I8
    uint pk = Fin.Load(eye * C.eyeFeat + (ci * C.plane + fIdx) * 4u);
    int4 iq = int4((int(pk << 24) >> 24), (int(pk << 16) >> 24), (int(pk << 8) >> 24), (int(pk) >> 24));
    float16_t4 f = float16_t4(float4(iq) * C.qScale);
#else
    float16_t4 f = unpackF16_lo(Fin.Load2(eye * C.eyeFeat + (ci * C.plane + fIdx) * 8u));
#endif
    uint wBase = ci * 24u;
    [unroll] for (uint co = 0; co < 12; co++) {
      uint4 q01 = CB.nl[wBase + co * 2u];
      uint4 q23 = CB.nl[wBase + co * 2u + 1u];
      float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
      float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
      acc[co] = mad(c0, f.xxxx, mad(c1, f.yyyy, mad(c2, f.zzzz, mad(c3, f.wwww, acc[co]))));
    }
  }

  // lin: 3x3 on raw12 directly via coalesced Img loads (replicate padding)
  uint W = C.gw * 2u;
  uint imgBase = eye * C.eyeIn;
  uint mx = (cx > 0u) ? (cx - 1u) : 0u;
  uint rx = min(cx + 1u, C.gw - 1u);
  [loop] for (uint ky = 0; ky < 3; ky++) {
    uint sy = uint(clamp(int(cy) + int(ky) - 1, 0, int(C.gh) - 1)) * 2u;
    float16_t4 rr[3], gg[3], bb[3];
    if (cx > 0u && (cx + 1u) < C.gw) {
      // Fast interior path: 3 adjacent cells = 6 pixels -> Load4 + Load2 per row
      uint4 a0 = Img.Load4(imgBase + (sy * W + mx * 2u) * 4u);
      uint2 b0 = Img.Load2(imgBase + (sy * W + (cx + 1u) * 2u) * 4u);
      uint4 a1 = Img.Load4(imgBase + ((sy + 1u) * W + mx * 2u) * 4u);
      uint2 b1 = Img.Load2(imgBase + ((sy + 1u) * W + (cx + 1u) * 2u) * 4u);
      unpackCellRGB(uint4(a0.xy, a1.xy), rr[0], gg[0], bb[0]);
      unpackCellRGB(uint4(a0.zw, a1.zw), rr[1], gg[1], bb[1]);
      unpackCellRGB(uint4(b0, b1), rr[2], gg[2], bb[2]);
    } else {
      unpackCellRGB(loadCellRGBA(eye, int(mx), int(sy / 2u)), rr[0], gg[0], bb[0]);
      unpackCellRGB(loadCellRGBA(eye, int(cx), int(sy / 2u)), rr[1], gg[1], bb[1]);
      unpackCellRGB(loadCellRGBA(eye, int(rx), int(sy / 2u)), rr[2], gg[2], bb[2]);
    }
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      uint t = ky * 3u + kx;
      float16_t4 raw[3] = { rr[kx], gg[kx], bb[kx] };
      [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
        uint wBase = (t * 3u + ci2) * 24u;
        float16_t4 r = raw[ci2];
        [unroll] for (uint co2 = 0; co2 < 12; co2++) {
          uint4 q01 = CB.lin[wBase + co2 * 2u];
          uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
          float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
          float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
          acc[co2] = mad(c0, r.xxxx, mad(c1, r.yyyy, mad(c2, r.zzzz, mad(c3, r.wwww, acc[co2]))));
        }
      }
    }
  }

  uint W2 = 4u * C.gw;
  uint outBase = eye * C.eyeOut + (4u * cy * W2 + 4u * cx) * 4u;
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    uint4 rq = uint4(round(saturate(float4(acc[dy])) * 255.0f));
    uint4 gq = uint4(round(saturate(float4(acc[4u + dy])) * 255.0f));
    uint4 bq = uint4(round(saturate(float4(acc[8u + dy])) * 255.0f));
    Out.Store4(outBase + dy * W2 * 4u, rq | (gq << 8) | (bq << 16) | (255u << 24));
  }
}
#else
#define HGX HEAD_WG_X
#define HGY HEAD_WG_Y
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
    float16_t4 r, g, b;
#if TEX_IO
    int px = cx * 2;
    int py = cy * 2;
    float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
    float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
    float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
    float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
    r = float16_t4(p00.r, p10.r, p01.r, p11.r);
    g = float16_t4(p00.g, p10.g, p01.g, p11.g);
    b = float16_t4(p00.b, p10.b, p01.b, p11.b);
#else
    unpackCellRGB(loadCellRGBA(eye, cx, cy), r, g, b);
#endif
    shHead[i][0] = r; shHead[i][1] = g; shHead[i][2] = b;
  }
  GroupMemoryBarrierWithGroupSync();

  uint cx = gid.x * HGX + gt.x;
  uint cy = gid.y * HGY + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;

  float16_t4 acc[12];
  uint fIdx = (cy + 1u) * C.pw + (cx + 1u);
#if defined(PASS_HEAD_I8) && HEAD_NL_I8
  {
    int4 nlAcc[12];
    [unroll] for (uint no = 0; no < 12; no++) nlAcc[no] = 0;
    [unroll] for (uint ci = 0; ci < C4; ci++) {
      uint pk = Fin.Load(eye * C.eyeFeat + (ci * C.plane + fIdx) * 4u);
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
  }
#else
  [unroll] for (uint o = 0; o < 6; o++) {
    uint4 bq = CB.bias[o];
    acc[o * 2] = unpackF16_lo(bq.xy);
    acc[o * 2 + 1] = unpackF16_lo(bq.zw);
  }
  [unroll] for (uint ci = 0; ci < C4; ci++) {
#ifdef PASS_HEAD_I8
    uint pk = Fin.Load(eye * C.eyeFeat + (ci * C.plane + fIdx) * 4u);
    int4 iq = int4((int(pk << 24) >> 24), (int(pk << 16) >> 24), (int(pk << 8) >> 24), (int(pk) >> 24));
    float16_t4 f = float16_t4(float4(iq) * C.qScale);
#else
    float16_t4 f = unpackF16_lo(Fin.Load2(eye * C.eyeFeat + (ci * C.plane + fIdx) * 8u));
#endif
    uint wBase = ci * 24u;
    [unroll] for (uint co = 0; co < 12; co++) {
      uint4 q01 = CB.nl[wBase + co * 2u];
      uint4 q23 = CB.nl[wBase + co * 2u + 1u];
      float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
      float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
      acc[co] = mad(c0, f.xxxx, mad(c1, f.yyyy, mad(c2, f.zzzz, mad(c3, f.wwww, acc[co]))));
    }
  }
#endif

#if HEAD_UNROLL
  [unroll] for (uint t = 0; t < 9; t++) {
#else
  [loop] for (uint t = 0; t < 9; t++) {
#endif
    uint lidx = (gt.y + t / 3) * HTW + gt.x + (t % 3);
#if HEAD_GROUPS == 3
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
#else
    [unroll] for (uint ci2 = 0; ci2 < 3; ci2++) {
      float16_t4 r = shHead[lidx][ci2];
      uint wBase = (t * 3u + ci2) * 24u;
      [unroll] for (uint co2 = 0; co2 < 12; co2++) {
        uint4 q01 = CB.lin[wBase + co2 * 2u];
        uint4 q23 = CB.lin[wBase + co2 * 2u + 1u];
        float16_t4 c0 = unpackF16_lo(q01.xy), c1 = unpackF16_lo(q01.zw);
        float16_t4 c2 = unpackF16_lo(q23.xy), c3 = unpackF16_lo(q23.zw);
        acc[co2] = mad(c0, r.xxxx, mad(c1, r.yyyy, mad(c2, r.zzzz, mad(c3, r.wwww, acc[co2]))));
      }
    }
#endif
  }

#if TEX_IO && HEAD_REC
  // s (f16) into Z planes 0..11: acc[c * 4 + dy] is output row dy of colour c (lanes dx) = pixel_unshuffle(s, 4) group
  [unroll] for (uint k = 0; k < 12; k++) Zb.Store2(zAddr(eye, k, int(cx), int(cy)), packF16(acc[k]));
#elif TEX_IO
  uint ox = 4u * cx;
  uint oy = 4u * cy;
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    float16_t4 rr = acc[dy];
    float16_t4 gg = acc[4u + dy];
    float16_t4 bb = acc[8u + dy];
    OutTex[eye][uint2(ox + 0u, oy + dy)] = float4(rr.x, gg.x, bb.x, 1.0f);
    OutTex[eye][uint2(ox + 1u, oy + dy)] = float4(rr.y, gg.y, bb.y, 1.0f);
    OutTex[eye][uint2(ox + 2u, oy + dy)] = float4(rr.z, gg.z, bb.z, 1.0f);
    OutTex[eye][uint2(ox + 3u, oy + dy)] = float4(rr.w, gg.w, bb.w, 1.0f);
  }
#else
  uint W2 = 4u * C.gw;
  uint outBase = eye * C.eyeOut + (4u * cy * W2 + 4u * cx) * 4u;
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    uint4 rq = uint4(round(saturate(acc[dy]) * (float16_t4)255.0h));
    uint4 gq = uint4(round(saturate(acc[4u + dy]) * (float16_t4)255.0h));
    uint4 bq = uint4(round(saturate(acc[8u + dy]) * (float16_t4)255.0h));
    Out.Store4(outBase + dy * W2 * 4u, rq | (gq << 8) | (bq << 16) | (255u << 24));
  }
#endif
}
#endif
#endif

// ============================================================================
// 6. Recurrent mode (TaaRecSR, 2026-12-07, AGENTS.md 3), TEX_IO only:
//      y = alpha * s + (1 - alpha) * clamp(h, min3x3(s) - m, max3x3(s) + m) + r
//    s = the trunk + head above with HEAD_REC=1 (written to Z planes 0..11 instead of the output texture), h = the
//    previous output warped to this frame. Passes, all one thread per trunk cell (4 x 4 output pixels):
//      PASS_REC_WARP   H (previous output) -> Z planes 12..23 through the homography in CB (output px of this frame,
//                      corner origin -> previous frame; bilinear, edges clamp = grid_sample border). With C.pad0 bit 0
//                      (reset) the 2x bilinear upscale of the input instead (frame 0 of training).
//      PASS_REC_BCONV0 [unshuffle(x, 2), unshuffle(s, 4), unshuffle(h, 4)] (27 C4 groups) -> 3x3 conv + PReLU -> Out
//      PASS_REC_BCONV  Bin -> 3x3 conv + PReLU -> Out (BLEND_C4 groups)
//      PASS_REC_TAA    Bin -> 3x3 conv (20 C4 groups: alpha, m, r rgb, each r^2 = 16 channels) and the blend ->
//                      OutTex, and saturate(y) into H for the next frame
//    Z, B: f16 NC4HW on the padded grid (zero border, like the trunk). H: RGBA f16 per output pixel (4gw x 4gh).
//    Convs accumulate each tap in f16 and the taps in f32.
// ============================================================================
#ifndef BLEND_C4
#define BLEND_C4 4
#endif
#define MAD4(accv, q01, q23, v) \
  accv = mad(unpackF16_lo((q01).xy), (v).xxxx, mad(unpackF16_lo((q01).zw), (v).yyyy, \
         mad(unpackF16_lo((q23).xy), (v).zzzz, mad(unpackF16_lo((q23).zw), (v).wwww, accv))))

uint bAddr(uint eye, uint g, int cx, int cy) {
  return eye * (BLEND_C4 * C.plane * 8u) + (g * C.plane + uint(cy + 1) * C.pw + uint(cx + 1)) * 8u;
}
uint hAddr(uint eye, uint x, uint y) { return eye * (16u * C.gw * C.gh * 8u) + (y * 4u * C.gw + x) * 8u; }
float4 halfBias(uint4 q, uint i) { return float4(unpackF16_lo((i & 1u) ? q.zw : q.xy)); }

#if TEX_IO && defined(PASS_REC_WARP)
struct WarpCB { float4 m[6]; };  // eye e: rows m[3e .. 3e + 2].xyz
ConstantBuffer<WarpCB> CB : register(b1);
float3 loadH(uint eye, int x, int y) { return float3(unpackF16_lo(Hb.Load2(hAddr(eye, uint(x), uint(y)))).xyz); }

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;
  const bool reset = (C.pad0 & 1u) != 0u;
  const float3 r0 = CB.m[eye * 3u].xyz, r1 = CB.m[eye * 3u + 1u].xyz, r2 = CB.m[eye * 3u + 2u].xyz;
  const int mw = reset ? int(2u * C.gw) - 1 : int(4u * C.gw) - 1;
  const int mh = reset ? int(2u * C.gh) - 1 : int(4u * C.gh) - 1;
  float4 v[3][4];
  [unroll] for (uint dy = 0; dy < 4; dy++) {
    [unroll] for (uint dx = 0; dx < 4; dx++) {
      float px = float(4u * cx + dx) + 0.5f, py = float(4u * cy + dy) + 0.5f;
      float sx, sy;
      if (reset) {
        sx = px * 0.5f - 0.5f;
        sy = py * 0.5f - 0.5f;
      } else {
        float3 p = float3(px, py, 1.0f);
        float iw = 1.0f / dot(r2, p);
        sx = dot(r0, p) * iw - 0.5f;
        sy = dot(r1, p) * iw - 0.5f;
      }
      sx = clamp(sx, 0.0f, float(mw));
      sy = clamp(sy, 0.0f, float(mh));
      int x0 = int(floor(sx)), y0 = int(floor(sy));
      float fx = sx - float(x0), fy = sy - float(y0);
      int x1 = min(x0 + 1, mw), y1 = min(y0 + 1, mh);
      float3 a, b, c, d;
      if (reset) {
        a = InTex[eye].Load(int3(x0, y0, 0)).rgb;
        b = InTex[eye].Load(int3(x1, y0, 0)).rgb;
        c = InTex[eye].Load(int3(x0, y1, 0)).rgb;
        d = InTex[eye].Load(int3(x1, y1, 0)).rgb;
      } else {
        a = loadH(eye, x0, y0);
        b = loadH(eye, x1, y0);
        c = loadH(eye, x0, y1);
        d = loadH(eye, x1, y1);
      }
      float3 o = (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
      v[0][dy][dx] = o.r;
      v[1][dy][dx] = o.g;
      v[2][dy][dx] = o.b;
    }
  }
  [unroll] for (uint c = 0; c < 3; c++) {
    [unroll] for (uint dy = 0; dy < 4; dy++) {
      Zb.Store2(zAddr(eye, 12u + c * 4u + dy, int(cx), int(cy)), packF16(float16_t4(v[c][dy])));
    }
  }
}
#endif

#if TEX_IO && defined(PASS_REC_BCONV0)
struct BConv0CB {
  uint4 w[9 * 27 * BLEND_C4 * 2];
  uint4 bias[BLEND_C4 / 2];
  uint4 alpha[BLEND_C4 / 2];
};
ConstantBuffer<BConv0CB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;
  float4 acc[BLEND_C4];
  [unroll] for (uint o = 0; o < BLEND_C4; o++) acc[o] = halfBias(CB.bias[o / 2u], o);
  [loop] for (uint t = 0; t < 9; t++) {
    int nx = int(cx) + int(t % 3u) - 1;
    int ny = int(cy) + int(t / 3u) - 1;
    float16_t4 part[BLEND_C4];
    [unroll] for (uint o2 = 0; o2 < BLEND_C4; o2++) part[o2] = (float16_t4)0;
    float16_t4 xg[3] = {(float16_t4)0, (float16_t4)0, (float16_t4)0};
    if (nx >= 0 && ny >= 0 && nx < int(C.gw) && ny < int(C.gh)) {
      int px = nx * 2, py = ny * 2;
      float3 p00 = InTex[eye].Load(int3(px, py, 0)).rgb;
      float3 p10 = InTex[eye].Load(int3(px + 1, py, 0)).rgb;
      float3 p01 = InTex[eye].Load(int3(px, py + 1, 0)).rgb;
      float3 p11 = InTex[eye].Load(int3(px + 1, py + 1, 0)).rgb;
      xg[0] = float16_t4(p00.r, p10.r, p01.r, p11.r);
      xg[1] = float16_t4(p00.g, p10.g, p01.g, p11.g);
      xg[2] = float16_t4(p00.b, p10.b, p01.b, p11.b);
    }
    [unroll] for (uint g = 0; g < 27; g++) {
      float16_t4 v;
      if (g < 3u) {
        v = xg[g];
      } else {
        v = unpackF16_lo(Zb.Load2(zAddr(eye, g - 3u, nx, ny)));
      }
      [unroll] for (uint co = 0; co < BLEND_C4; co++) {
        uint wb = ((t * 27u + g) * BLEND_C4 + co) * 2u;
        MAD4(part[co], CB.w[wb], CB.w[wb + 1u], v);
      }
    }
    [unroll] for (uint o3 = 0; o3 < BLEND_C4; o3++) acc[o3] += float4(part[o3]);
  }
  [unroll] for (uint o4 = 0; o4 < BLEND_C4; o4++) {
    float4 a = halfBias(CB.alpha[o4 / 2u], o4);
    float4 r = select(acc[o4] >= 0.0f, acc[o4], acc[o4] * a);
    Out.Store2(bAddr(eye, o4, int(cx), int(cy)), packF16(float16_t4(r)));
  }
}
#endif

#if TEX_IO && defined(PASS_REC_BCONV)
struct BConvCB {
  uint4 w[9 * BLEND_C4 * BLEND_C4 * 2];
  uint4 bias[BLEND_C4 / 2];
  uint4 alpha[BLEND_C4 / 2];
};
ConstantBuffer<BConvCB> CB : register(b1);

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;
  float4 acc[BLEND_C4];
  [unroll] for (uint o = 0; o < BLEND_C4; o++) acc[o] = halfBias(CB.bias[o / 2u], o);
  [unroll] for (uint t = 0; t < 9; t++) {
    int nx = int(cx) + int(t % 3u) - 1;
    int ny = int(cy) + int(t / 3u) - 1;
    float16_t4 part[BLEND_C4];
    [unroll] for (uint o2 = 0; o2 < BLEND_C4; o2++) part[o2] = (float16_t4)0;
    [unroll] for (uint g = 0; g < BLEND_C4; g++) {
      float16_t4 v = unpackF16_lo(Bin.Load2(bAddr(eye, g, nx, ny)));
      [unroll] for (uint co = 0; co < BLEND_C4; co++) {
        uint wb = ((t * BLEND_C4 + g) * BLEND_C4 + co) * 2u;
        MAD4(part[co], CB.w[wb], CB.w[wb + 1u], v);
      }
    }
    [unroll] for (uint o3 = 0; o3 < BLEND_C4; o3++) acc[o3] += float4(part[o3]);
  }
  [unroll] for (uint o4 = 0; o4 < BLEND_C4; o4++) {
    float4 a = halfBias(CB.alpha[o4 / 2u], o4);
    float4 r = select(acc[o4] >= 0.0f, acc[o4], acc[o4] * a);
    Out.Store2(bAddr(eye, o4, int(cx), int(cy)), packF16(float16_t4(r)));
  }
}
#endif

#if TEX_IO && defined(PASS_REC_TAA)
struct TaaCB {
  uint4 w[9 * BLEND_C4 * 20 * 2];
  uint4 bias[10];
  float4 prm;  // alpha_min, margin, corr
};
ConstantBuffer<TaaCB> CB : register(b1);
float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
float4 loadS(uint eye, uint g, int cx, int cy) { return float4(unpackF16_lo(Zb.Load2(zAddr(eye, g, cx, cy)))); }
// output row j (-1 .. 4) of colour c of s, columns -1 .. 4 of the cell; outside the picture replicated from the edge,
// so the 3 x 3 min / max equals the in-bounds-only one (max_pool2d with -inf padding)
void sRow(uint eye, uint c, int j, int cx, int cy, bool hasL, bool hasR, bool hasT, bool hasB, out float r[6]) {
  int ccy = cy;
  uint g;
  if (j < 0) {
    if (hasT) { ccy = cy - 1; g = c * 4u + 3u; } else { g = c * 4u; }
  } else if (j > 3) {
    if (hasB) { ccy = cy + 1; g = c * 4u; } else { g = c * 4u + 3u; }
  } else {
    g = c * 4u + uint(j);
  }
  float4 m = loadS(eye, g, cx, ccy);
  r[1] = m.x; r[2] = m.y; r[3] = m.z; r[4] = m.w;
  r[0] = hasL ? loadS(eye, g, cx - 1, ccy).w : m.x;
  r[5] = hasR ? loadS(eye, g, cx + 1, ccy).x : m.w;
}

[numthreads(16, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z;
  uint cx = gid.x * 16u + gt.x;
  uint cy = gid.y * 8u + gt.y;
  if (cx >= C.gw || cy >= C.gh) return;
  const float aMin = CB.prm.x, mg = CB.prm.y, cr = CB.prm.z;
  const bool hasL = cx > 0u, hasR = cx + 1u < C.gw, hasT = cy > 0u, hasB = cy + 1u < C.gh;
  const int icx = int(cx), icy = int(cy);

  // one output row dy at a time: o groups k * 4 + dy (k: 0 alpha, 1 m, 2..4 r rgb), lanes dx
  [loop] for (uint dy = 0; dy < 4; dy++) {
    float4 o[5];
    [unroll] for (uint k = 0; k < 5; k++) o[k] = halfBias(CB.bias[(k * 4u + dy) / 2u], k * 4u + dy);
    [loop] for (uint t = 0; t < 9; t++) {
      int nx = icx + int(t % 3u) - 1;
      int ny = icy + int(t / 3u) - 1;
      float16_t4 part[5];
      [unroll] for (uint k2 = 0; k2 < 5; k2++) part[k2] = (float16_t4)0;
      [unroll] for (uint g = 0; g < BLEND_C4; g++) {
        float16_t4 v = unpackF16_lo(Bin.Load2(bAddr(eye, g, nx, ny)));
        [unroll] for (uint k3 = 0; k3 < 5; k3++) {
          uint wb = ((t * BLEND_C4 + g) * 20u + k3 * 4u + dy) * 2u;
          MAD4(part[k3], CB.w[wb], CB.w[wb + 1u], v);
        }
      }
      [unroll] for (uint k4 = 0; k4 < 5; k4++) o[k4] += float4(part[k4]);
    }
    float4 al, m;
    [unroll] for (uint dx = 0; dx < 4; dx++) {
      al[dx] = aMin + (1.0f - aMin) * sigm(o[0][dx]);
      m[dx] = mg * sigm(o[1][dx]);
    }
    float3 y[4];
    [unroll] for (uint c = 0; c < 3; c++) {
      float ra[6], rb[6], rc[6];
      sRow(eye, c, int(dy) - 1, icx, icy, hasL, hasR, hasT, hasB, ra);
      sRow(eye, c, int(dy), icx, icy, hasL, hasR, hasT, hasB, rb);
      sRow(eye, c, int(dy) + 1, icx, icy, hasL, hasR, hasT, hasB, rc);
      float4 hh = loadS(eye, 12u + c * 4u + dy, icx, icy);
      [unroll] for (uint dx2 = 0; dx2 < 4; dx2++) {
        float lo = min(min(min(ra[dx2], ra[dx2 + 1]), min(ra[dx2 + 2], rb[dx2])),
                       min(min(rb[dx2 + 1], rb[dx2 + 2]), min(min(rc[dx2], rc[dx2 + 1]), rc[dx2 + 2])));
        float hi = max(max(max(ra[dx2], ra[dx2 + 1]), max(ra[dx2 + 2], rb[dx2])),
                       max(max(rb[dx2 + 1], rb[dx2 + 2]), max(max(rc[dx2], rc[dx2 + 1]), rc[dx2 + 2])));
        float hc = min(max(hh[dx2], lo - m[dx2]), hi + m[dx2]);
        y[dx2][c] = al[dx2] * rb[dx2 + 1] + (1.0f - al[dx2]) * hc + cr * tanh(o[2u + c][dx2]);
      }
    }
    [unroll] for (uint dx3 = 0; dx3 < 4; dx3++) {
      uint X = 4u * cx + dx3, Y = 4u * cy + dy;
      OutTex[eye][uint2(X, Y)] = float4(y[dx3], 1.0f);
      Hb.Store2(hAddr(eye, X, Y), packF16(float16_t4(float4(saturate(y[dx3]), 1.0f))));
    }
  }
}
#endif
