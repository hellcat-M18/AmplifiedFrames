// DispUNetSR on the display grid, fp16 (2026-12-08, AGENTS.md 7). Compiled per pass with -D PASS_* and the layer
// shapes / weight offsets as defines (export_disp_unet.py writes the weights; disp_unet_bench.cpp runs it).
//
// Grids per eye: the display D x D (output), the 1/2 grid hw x hh = (D + pad) / 2 (pad: D up to a multiple of 4,
// replicate), the 1/4 grid qw x qh. A feature tensor of C channels is C / 4 planes of half4 (8 B per texel), each plane
// (w + 2) x (h + 2) with a zero border (the convs' zero padding), eye-major: ((eye * C4 + c4) * plane + (y + 1) * pw +
// (x + 1)) * 8. Buffers are created zeroed and only the interior is written, so the border stays zero.
//
// Passes: BASE (Catmull-Rom input -> D, written as its s2d2: fs, 12 ch on the 1/2 grid), CONV (3x3 stride 1 or 2 +
// PReLU: entry, enc, down, bottom), DEC (per 1/4 cell its 2x2 1/2 cells: dec_skip 3x3 + dec_up 1x1 of the cell's
// pixel-shuffle phase + PReLU, then head_f 1x1 + head 3x3 on fs (replicate) + fs -> the 4x4 output pixels).
// 12/12 SEP_IO (the VR driver): one Texture2D / RWTexture2D per eye (descriptor table: in eye 0, in eye 1, out eye 0,
// out eye 1) instead of the arrays; LIN_IO: the textures hold linear values (float formats), the net works on sRGB
#ifndef SEP_IO
#define SEP_IO 0
#endif
#ifndef LIN_IO
#define LIN_IO 0
#endif
#ifndef HIST_DIFF
#define HIST_DIFF 0
#endif
#ifndef DIFF_P4
#define DIFF_P4 1u
#endif
#ifndef OUT_HIST
#define OUT_HIST 0
#endif
#if SEP_IO
#define RS "RootConstants(num32BitConstants=33, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0), " \
           "DescriptorTable(SRV(t4, numDescriptors=4), UAV(u1, numDescriptors=4)), UAV(u5), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"
#else
#define RS "RootConstants(num32BitConstants=18, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0), " \
           "DescriptorTable(SRV(t4), UAV(u1)), UAV(u2), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"
#endif

struct Consts {
  uint inW, inH, D, Dh;  // 12/12: D the display width, Dh its height (the bench: square, Dh = D)
  uint hw, hh, hpw, hplane;
  uint qw, qh, qpw, qplane;
#if SEP_IO
  float m00, m01, m02, m10, m11, m12, m20, m21, m22;  // 12/14 eye 0 homography: frame t-1 px = M (frame t px, 1), D/Dh pixel units
  float n00, n01, n02, n10, n11, n12, n20, n21, n22;  // eye 1 homography
  float jitX, jitY;  // current frame jitter in input eye pixels (removed by baseAt / catrom)
  uint hasHist;
#else
  float m00, m01, m02, m10, m11, m12;  // 12/09 hist: frame t-1 px = M (frame t px, 1), D-pixel units
#endif
};
ConstantBuffer<Consts> C : register(b0);
ByteAddressBuffer FinA : register(t0);
ByteAddressBuffer FinB : register(t1);
ByteAddressBuffer Wt : register(t2);
ByteAddressBuffer Fs : register(t3);
#if SEP_IO
Texture2D<float4> InTexS[2] : register(t4);
Texture2D<float4> HistTexS[2] : register(t6);
RWTexture2D<float4> OutTexS[2] : register(u1);
RWTexture2D<float4> HistOutS[2] : register(u3);
#define JX C.jitX
#define JY C.jitY
#else
Texture2DArray<float4> InTex : register(t4);
RWTexture2DArray<float4> OutTex : register(u1);
#define JX 0.0f
#define JY 0.0f
#endif
RWByteAddressBuffer Out : register(u0);
float3 srgbEnc(float3 c) { c = saturate(c); return select(c <= 0.0031308f, 12.92f * c, 1.055f * pow(c, 1.0f / 2.4f) - 0.055f); }
float3 srgbDec(float3 c) { return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f)); }
// the input pixel (x, y) of eye p.z, and the output store
float4 inLoad(int4 p) {
#if SEP_IO
  float4 v = InTexS[p.z].Load(int3(p.xy, 0));
#else
  float4 v = InTex.Load(p);
#endif
#if LIN_IO
  v.rgb = srgbEnc(v.rgb);
#endif
  return v;
}
// 12/12 IN_SAMPLE / DEC_SAMPLE: the bilinear base (train base "bilinear": tent, taps clamped to the edge) at output
// pixel (px, py) straight from the input with the texture unit's filtering: no base planes. Not with LIN_IO (the
// hardware would blend linear values; the net saw sRGB ones). 12/14: + (jitX, jitY) unjitters the posed frame.
SamplerState SmpL : register(s0);
float3 baseAt(uint eye, uint px, uint py) {
#if SEP_IO
  float2 uv = float2((min(px, C.D - 1u) + 0.5f) / float(C.D) + C.jitX / float(C.inW),
                     (min(py, C.Dh - 1u) + 0.5f) / float(C.Dh) + C.jitY / float(C.inH));
  return InTexS[eye].SampleLevel(SmpL, uv, 0).rgb;
#else
  float2 uv = float2((min(px, C.D - 1u) + 0.5f) / float(C.D), (min(py, C.Dh - 1u) + 0.5f) / float(C.Dh));
  return InTex.SampleLevel(SmpL, float3(uv, eye), 0).rgb;
#endif
}
void outStore(uint3 p, float4 v) {
#if LIN_IO
  v.rgb = srgbDec(v.rgb);
#endif
#if SEP_IO
  OutTexS[p.z][p.xy] = v;
#else
  OutTex[p] = v;
#endif
}
#if SEP_IO
RWByteAddressBuffer Out2 : register(u5);  // (SEP_IO: u1..u4 are output and history textures)
#else
RWByteAddressBuffer Out2 : register(u2);
#endif  // 12/09 FEAT_OUT: this frame's bottom features, for the next frame

#ifndef DOT2
#define DOT2 1
#endif
// fs planes per eye (12/09): 3 (the base), or 7 with HIST (+ the warped previous base R, G, B and its mask, the entry's
// channels 12..27 in pixel_unshuffle order)
#ifndef HIST
#define HIST 0
#endif
#define FS_C4 (HIST ? 7u : 3u)
// LUMA (12/09, user idea): the net sees the base's luma (BT.709, s2d2 -> 1 plane) and, with HIST, the luma of the
// warped previous base minus this one's times the in-bounds mask (1 plane); it gives one luma residual, added to R, G
// and B alike. fs: per eye the entry planes (luma, diff) first, eye-major (what the entry conv reads as its input
// tensor), then per eye the base's R, G, B (for the decoder and the next frame). Logical plane c: 0..2 RGB, 3 luma,
// 4 diff. With FS_U8 only the R, G, B planes are 8-bit (the luma and the signed diff stay fp16)
#ifndef LUMA
#define LUMA 0
#endif
#ifndef FS_U8
#define FS_U8 0
#endif
#define E4 (1u + (HIST ? 1u : 0u))
uint fsp(uint eye, uint c) {
#if LUMA
  return c >= 3u ? eye * E4 + (c - 3u) : 2u * E4 + eye * 3u + c;
#else
  return eye * FS_C4 + c;
#endif
}
#define FS_RGB8 (LUMA && FS_U8)
// byte address of texel `cell` of logical plane c, and whether it is 8-bit
uint fsaddr(uint eye, uint c, uint cell) {
#if LUMA && FS_U8
  return c >= 3u ? (fsp(eye, c) * C.hplane + cell) * 8u : (2u * E4 * C.hplane) * 8u + ((eye * 3u + c) * C.hplane + cell) * 4u;
#elif FS_U8
  return (fsp(eye, c) * C.hplane + cell) * 4u;
#else
  return (fsp(eye, c) * C.hplane + cell) * 8u;
#endif
}
bool fs8(uint c) { return FS_U8 && !(LUMA && c >= 3u); }
// FS_U8 (12/09): fs (and the hist planes) as 8-bit unorm, the 4 pixel-unshuffle components of a plane in one uint (4 B
// a texel instead of 8): the base pass writes half, the entry and the decoder read half. The base is clamped to [0, 1]
#ifndef FS_U8
#define FS_U8 0
#endif
#ifndef IN_FS
#define IN_FS 0
#endif
#ifndef WAVE32
#define WAVE32 1
#endif
#if WAVE32
#define WAVE_ATTR [WaveSize(32)]
#else
#define WAVE_ATTR
#endif
#ifndef ACC16
#define ACC16 1
#endif
#if ACC16
typedef float16_t4 acc_t;
typedef float16_t sc_t;
#else
typedef float4 acc_t;
typedef float sc_t;
#endif

float16_t4 h4(uint2 u) {
  return asfloat16(uint16_t4(uint16_t(u.x & 0xFFFF), uint16_t(u.x >> 16), uint16_t(u.y & 0xFFFF), uint16_t(u.y >> 16)));
}
uint2 pack4(float16_t4 v) {
  uint16_t4 b = asuint16(v);
  return uint2(uint(b.x) | (uint(b.y) << 16), uint(b.z) | (uint(b.w) << 16));
}
float16_t4 u8h4(uint u) {
  // 12/09: byte | 0x6400 is the half 1024 + byte, exact. The plain unpack (shifts, masks, or unpack_u8u16, to float)
  // gave wrong values in the entry conv on the RX 7800 XT when all 4 bytes were in use
  uint lo = (u & 0x00FF00FFu) | 0x64006400u, hi = ((u >> 8u) & 0x00FF00FFu) | 0x64006400u;
  float16_t4 v = asfloat16(uint16_t4(uint16_t(lo & 0xFFFFu), uint16_t(hi & 0xFFFFu), uint16_t(lo >> 16u), uint16_t(hi >> 16u)));
  return (v - (float16_t)1024.0) * (float16_t)(1.0 / 255.0);
}
uint packU8(float4 v) {
  uint4 q = uint4(saturate(v) * 255.0f + 0.5f);
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}
// fs plane c of an eye at padded texel `cell`
float16_t4 fsld(uint eye, uint c, uint cell) {
  uint a = fsaddr(eye, c, cell);
  return fs8(c) ? u8h4(Fs.Load(a)) : h4(Fs.Load2(a));
}
#ifndef FS_OUT
#define FS_OUT Out
#endif
void fsst(uint eye, uint c, uint cell, float4 v) {
  uint a = fsaddr(eye, c, cell);
  if (fs8(c)) FS_OUT.Store(a, packU8(v));
  else FS_OUT.Store2(a, pack4(float16_t4(v)));
}
acc_t ldw(uint addr) { return (acc_t)h4(Wt.Load2(addr)); }
float4 ldf(uint addr) { return asfloat(Wt.Load4(addr)); }

// acc[co4] += conv3 of a (CI_ / 4)-plane tensor at the window whose top-left padded texel is (x0, y0)
#define CONV3_ACC(BUF, CI_, CO4_, WOFF_, EYE, PLANE, PW, X0, Y0, ACC)                                         \
  [loop] for (uint ci4 = 0; ci4 < (CI_) / 4; ci4++) {                                                         \
    uint base_ = (((EYE) * ((CI_) / 4) + ci4) * (PLANE) + (Y0) * (PW) + (X0)) * 8u;                           \
    [unroll] for (uint t_ = 0; t_ < 9; t_++) {                                                               \
      acc_t v_ = (acc_t)h4(BUF.Load2(base_ + ((t_ / 3u) * (PW) + (t_ % 3u)) * 8u));                          \
      uint wb_ = (WOFF_) + (ci4 * 9u + t_) * 4u * (CO4_) * 8u;                                                \
      [unroll] for (uint cs_ = 0; cs_ < 4; cs_++)                                                             \
        [unroll] for (uint co_ = 0; co_ < (CO4_); co_++)                                                      \
          ACC[co_] = mad((acc_t)v_[cs_], ldw(wb_ + (cs_ * (CO4_) + co_) * 8u), ACC[co_]);                     \
    }                                                                                                         \
  }

// DOT2 (12/09): the same conv with dot2add (fp16 pairs into an fp32 sum; v_dot2_f32_f16, dual-issued in wave32).
// Weights [ci4][tap][co][cs] (TOFF): per output channel a half4 of 4 input channels. ACC: float[CO]
#define CONV3_DOT2(BUF, CI_, CO_, TOFF_, EYE, PLANE, PW, X0, Y0, ACC)                                          [loop] for (uint ci4 = 0; ci4 < (CI_) / 4; ci4++) {                                                             uint base_ = (((EYE) * ((CI_) / 4) + ci4) * (PLANE) + (Y0) * (PW) + (X0)) * 8u;                               [unroll] for (uint t_ = 0; t_ < 9; t_++) {                                                                     float16_t4 v_ = h4(BUF.Load2(base_ + ((t_ / 3u) * (PW) + (t_ % 3u)) * 8u));                                  uint wb_ = (TOFF_) + (ci4 * 9u + t_) * (CO_) * 8u;                                                            [unroll] for (uint co_ = 0; co_ < (CO_); co_++) {                                                               float16_t4 w_ = h4(Wt.Load2(wb_ + co_ * 8u));                                                                 ACC[co_] = dot2add(v_.xy, w_.xy, ACC[co_]);                                                                   ACC[co_] = dot2add(v_.zw, w_.zw, ACC[co_]);                                                                 }                                                                                                           }                                                                                                           }

float4 prelu(float4 v, float4 a) { return select(v > 0.0f, v, v * a); }
uint quantPackI8(float4 v, float inv) {
  int4 q = int4(round(clamp(v * inv, -127.0f, 127.0f)));
  return uint(q.x & 255) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}
#ifndef IN_I8
#define IN_I8 0
#endif
int4 unpackI8(uint u) { return int4(int(u << 24u) >> 24, int(u << 16u) >> 24, int(u << 8u) >> 24, int(u) >> 24); }
#ifndef SKIP_I8
#define SKIP_I8 0
#endif
#ifndef OUT_I8
#define OUT_I8 0
#endif
#ifndef SKIP1
#define SKIP1 0
#endif

// 12/11 BILIN (speed only, the weights are not trained for it): the base (net input and output) bilinear instead of
// Catmull-Rom: a 3-tap window per cell (4 per 2x2 cells), tent weights
#ifndef BILIN
#define BILIN 0
#endif
#define KW (BILIN ? 3 : 5)
#define KW4 (BILIN ? 4 : 7)
#define KOFF (BILIN ? 0 : 1)
#define KF(x) (BILIN ? max(0.0f, 1.0f - abs(x)) : cr(x))
float cr(float x) {  // Catmull-Rom (B 0, C 0.5)
  x = abs(x);
  return x < 1.0f ? (1.5f * x - 2.5f) * x * x + 1.0f : x < 2.0f ? ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f : 0.0f;
}
// the Catmull-Rom base of 1/2 cell (x, y)'s 2x2 output pixels, pixel_unshuffle order k = dy * 2 + dx (past D: the
// replicate pad). 12/09: the 4 pixels share one 5x5 input window (the step in input px per output px is < 1, so the
// two columns' 4-tap spans start at most 1 apart): 25 reads, separable, instead of 4 x 16
void cellCatrom(uint eye, uint x, uint y, out float3 p[4]) {
  float cx[2], cy[2];
  [unroll] for (uint k = 0; k < 2; k++) {
    cx[k] = (min(2u * x + k, C.D - 1u) + 0.5f) * C.inW / C.D - 0.5f + JX;
    cy[k] = (min(2u * y + k, C.Dh - 1u) + 0.5f) * C.inH / C.Dh - 0.5f + JY;
  }
  int x0 = int(floor(cx[0])) - KOFF, y0 = int(floor(cy[0])) - KOFF;
  float wx[2][KW], wy[2][KW];
  [unroll] for (uint k2 = 0; k2 < 2; k2++)
    [unroll] for (int j = 0; j < KW; j++) { wx[k2][j] = KF(float(x0 + j) - cx[k2]); wy[k2][j] = KF(float(y0 + j) - cy[k2]); }
  float3 h[2][KW];
  [unroll] for (int r = 0; r < KW; r++) {
    int yy = clamp(y0 + r, 0, int(C.inH) - 1);
    float3 v[KW];
    [unroll] for (int j2 = 0; j2 < KW; j2++) v[j2] = inLoad(int4(clamp(x0 + j2, 0, int(C.inW) - 1), yy, eye, 0)).rgb;
    [unroll] for (uint k3 = 0; k3 < 2; k3++) {
      float3 t = 0;
      [unroll] for (int j3 = 0; j3 < KW; j3++) t += wx[k3][j3] * v[j3];
      h[k3][r] = t;
    }
  }
  [unroll] for (uint k4 = 0; k4 < 4; k4++) {
    float3 t = 0;
    [unroll] for (int r2 = 0; r2 < KW; r2++) t += wy[k4 >> 1u][r2] * h[k4 & 1u][r2];
    p[k4] = t;
  }
}
// 12/11: the same for the luma only (Catmull-Rom is linear: the luma of the RGB base, up to rounding). Each tap's
// luma once, then one channel to interpolate instead of three
static const float3 Y709 = float3(0.2126f, 0.7152f, 0.0722f);
float4 cellCatromY(uint eye, uint x, uint y) {
  float cx[2], cy[2];
  [unroll] for (uint k = 0; k < 2; k++) {
    cx[k] = (min(2u * x + k, C.D - 1u) + 0.5f) * C.inW / C.D - 0.5f + JX;
    cy[k] = (min(2u * y + k, C.Dh - 1u) + 0.5f) * C.inH / C.Dh - 0.5f + JY;
  }
  int x0 = int(floor(cx[0])) - KOFF, y0 = int(floor(cy[0])) - KOFF;
  float wx[2][KW], wy[2][KW];
  [unroll] for (uint k2 = 0; k2 < 2; k2++)
    [unroll] for (int j = 0; j < KW; j++) { wx[k2][j] = KF(float(x0 + j) - cx[k2]); wy[k2][j] = KF(float(y0 + j) - cy[k2]); }
  float h[2][KW];
  [unroll] for (int r = 0; r < KW; r++) {
    int yy = clamp(y0 + r, 0, int(C.inH) - 1);
    float v[KW];
    [unroll] for (int j2 = 0; j2 < KW; j2++) v[j2] = dot(inLoad(int4(clamp(x0 + j2, 0, int(C.inW) - 1), yy, eye, 0)).rgb, Y709);
    [unroll] for (uint k3 = 0; k3 < 2; k3++) {
      float t = 0;
      [unroll] for (int j3 = 0; j3 < KW; j3++) t += wx[k3][j3] * v[j3];
      h[k3][r] = t;
    }
  }
  float4 o;
  [unroll] for (uint k4 = 0; k4 < 4; k4++) {
    float t = 0;
    [unroll] for (int r2 = 0; r2 < KW; r2++) t += wy[k4 >> 1u][r2] * h[k4 & 1u][r2];
    o[k4] = t;
  }
  return o;
}
#define BASE_YONLY (LUMA && !BASE_RGB && !HIST)
// 12/11 CELL2: one thread per 2x2 cells (4x4 output pixels) sharing one 7x7 input window (the 4 columns' 4-tap spans
// lie within 7 taps for a step < 1): 49 reads for 16 pixels instead of 25 for 4. T: float3 (RGB) or float (YONLY).
// out[ky * 4 + kx]: output pixel (4 X + kx, 4 Y + ky)
#define CATROM4X4(NAME, T, LOADV)                                                                                     \
  void NAME(uint eye, uint X, uint Y, out T o[16]) {                                                                  \
    float cx[4], cy[4];                                                                                               \
    [unroll] for (uint k = 0; k < 4; k++) {                                                                           \
      cx[k] = (min(4u * X + k, C.D - 1u) + 0.5f) * C.inW / C.D - 0.5f + JX;                                          \
      cy[k] = (min(4u * Y + k, C.Dh - 1u) + 0.5f) * C.inH / C.Dh - 0.5f + JY;                                        \
    }                                                                                                                 \
    int x0 = int(floor(cx[0])) - KOFF, y0 = int(floor(cy[0])) - KOFF;                                                       \
    float wx[4][KW4], wy[4][KW4];                                                                                         \
    [unroll] for (uint k2 = 0; k2 < 4; k2++)                                                                          \
      [unroll] for (int j = 0; j < KW4; j++) { wx[k2][j] = KF(float(x0 + j) - cx[k2]); wy[k2][j] = KF(float(y0 + j) - cy[k2]); } \
    T h[4][KW4];                                                                                                        \
    [unroll] for (int r = 0; r < KW4; r++) {                                                                            \
      int yy = clamp(y0 + r, 0, int(C.inH) - 1);                                                                      \
      T v[KW4];                                                                                                         \
      [unroll] for (int j2 = 0; j2 < KW4; j2++) v[j2] = LOADV(inLoad(int4(clamp(x0 + j2, 0, int(C.inW) - 1), yy, eye, 0)).rgb); \
      [unroll] for (uint k3 = 0; k3 < 4; k3++) {                                                                      \
        T t = 0;                                                                                                      \
        [unroll] for (int j3 = 0; j3 < KW4; j3++) t += wx[k3][j3] * v[j3];                                              \
        h[k3][r] = t;                                                                                                 \
      }                                                                                                               \
    }                                                                                                                 \
    [unroll] for (uint ky = 0; ky < 4; ky++)                                                                          \
      [unroll] for (uint kx = 0; kx < 4; kx++) {                                                                      \
        T t = 0;                                                                                                      \
        [unroll] for (int r2 = 0; r2 < KW4; r2++) t += wy[ky][r2] * h[kx][r2];                                         \
        o[ky * 4u + kx] = t;                                                                                          \
      }                                                                                                               \
  }
#define LD_RGB(v) (v)
#define LD_Y(v) dot((v), Y709)
CATROM4X4(blockCatrom, float3, LD_RGB)
CATROM4X4(blockCatromY, float, LD_Y)
#ifndef CELL2
#define CELL2 0
#endif
// 12/11 PACK (user idea): the decoder gives the cell's 4 luma residuals as one RGBA8 snorm texel on the 1/2 grid (x
// = top-left, y = top-right, z = bottom-left, w = bottom-right), +-PACK_R full scale; COMPOSE (or the compositor's
// lens-distortion sampling) adds them to the Catmull-Rom base. BASE_RGB 0: the base pass writes only the entry planes
// (the decoder / composer computes the base from the input itself)
#ifndef PACK_R
#define PACK_R 0.25f
#endif
#ifndef BASE_RGB
#define BASE_RGB 1
#endif
uint packAddr(uint eye, uint x, uint y) { return ((eye * C.hh + y) * C.hw + x) * 4u; }

// ============================================================================ BASE
#ifdef PASS_BASE
float3 catrom(uint eye, uint ox, uint oy) {
  // output pixel o has its centre at (o + 0.5) * in / D in input pixel units (upscalers.direct); taps clamp to the edge
  float cx = (ox + 0.5f) * C.inW / C.D - 0.5f + JX, cy = (oy + 0.5f) * C.inH / C.Dh - 0.5f + JY;
  float fx = floor(cx), fy = floor(cy);
  float tx = cx - fx, ty = cy - fy;
  float wx[4] = {cr(1.0f + tx), cr(tx), cr(1.0f - tx), cr(2.0f - tx)};
  float wy[4] = {cr(1.0f + ty), cr(ty), cr(1.0f - ty), cr(2.0f - ty)};
  float3 s = 0;
  [unroll] for (int j = 0; j < 4; j++) {
    int y = clamp(int(fy) - 1 + j, 0, int(C.inH) - 1);
    float3 row = 0;
    [unroll] for (int i = 0; i < 4; i++) {
      int x = clamp(int(fx) - 1 + i, 0, int(C.inW) - 1);
      row += wx[i] * inLoad(int4(x, y, eye, 0)).rgb;
    }
    s += wy[j] * row;
  }
  return s;
}
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
#if CELL2 && !HIST
  // x, y: a 2x2 block of cells
  if (2u * x >= C.hw || 2u * y >= C.hh) return;
#if BASE_YONLY
  float o[16];
  blockCatromY(eye, x, y, o);
#else
  float3 o[16];
  blockCatrom(eye, x, y, o);
#endif
  [unroll] for (uint cj = 0; cj < 2; cj++)
    [unroll] for (uint ci = 0; ci < 2; ci++) {
      uint cx = 2u * x + ci, cy = 2u * y + cj;
      if (cx >= C.hw || cy >= C.hh) continue;
      uint i0 = (2u * cj) * 4u + 2u * ci;  // the cell's top-left pixel in o; pixel_unshuffle order k = dy * 2 + dx
      uint cidx = (cy + 1u) * C.hpw + (cx + 1u);
#if BASE_YONLY
      fsst(eye, 3, cidx, float4(o[i0], o[i0 + 1u], o[i0 + 4u], o[i0 + 5u]));
#else
      float3 p0 = o[i0], p1 = o[i0 + 1u], p2 = o[i0 + 4u], p3 = o[i0 + 5u];
#if BASE_RGB
      [unroll] for (uint c = 0; c < 3; c++) fsst(eye, c, cidx, float4(p0[c], p1[c], p2[c], p3[c]));
#endif
#if LUMA
      fsst(eye, 3, cidx, float4(dot(p0, Y709), dot(p1, Y709), dot(p2, Y709), dot(p3, Y709)));
#endif
#endif
    }
  return;
#endif
  if (x >= C.hw || y >= C.hh) return;
  uint idx = (y + 1u) * C.hpw + (x + 1u);
#if BASE_YONLY
  fsst(eye, 3, idx, cellCatromY(eye, x, y));
  return;
#endif
  float3 p[4];
  cellCatrom(eye, x, y, p);
#if BASE_RGB
  [unroll] for (uint c = 0; c < 3; c++) fsst(eye, c, idx, float4(p[0][c], p[1][c], p[2][c], p[3][c]));
#endif
#if LUMA
  float4 lum = float4(dot(p[0], Y709), dot(p[1], Y709), dot(p[2], Y709), dot(p[3], Y709));
  fsst(eye, 3, idx, lum);
#define HC 1u
#define HP(c) 3u
#else
#define HC 3u
#define HP(c) (c)
#endif
#if HIST
  // (12/12: square displays only, D = Dh; the VR driver has no HIST)
  // the previous frame's base (Fs: last frame's fs buffer) pulled to this frame: bilinear, border clamp, mask = the
  // sample point inside [0, D]^2 (rec_common.warp_to_display: grid_sample, align_corners False). Pixel (sx, sy) of the
  // base is component (sy & 1) * 2 + (sx & 1) of fs cell (sx / 2, sy / 2)
  // the 4 pixels' bilinear taps: with a near-identity motion (head rotation per frame) they lie in one 2 x 2 block of
  // fs cells: 12 loads for the cell. Otherwise (a large motion) the per-tap path
  float sxs[4], sys[4], mk[4];
  [unroll] for (uint k5 = 0; k5 < 4; k5++) {
    float ox = min(2u * x + (k5 & 1u), C.D - 1u) + 0.5f, oy = min(2u * y + (k5 >> 1u), C.D - 1u) + 0.5f;
    float px = C.m00 * ox + C.m01 * oy + C.m02, py = C.m10 * ox + C.m11 * oy + C.m12;
    mk[k5] = (px >= 0.0f && px <= float(C.D) && py >= 0.0f && py <= float(C.D)) ? 1.0f : 0.0f;
    sxs[k5] = clamp(px - 0.5f, 0.0f, float(C.D - 1u));
    sys[k5] = clamp(py - 0.5f, 0.0f, float(C.D - 1u));
  }
  uint lx = uint(min(min(sxs[0], sxs[1]), min(sxs[2], sxs[3]))), ly = uint(min(min(sys[0], sys[1]), min(sys[2], sys[3])));
  uint hx = min(uint(max(max(sxs[0], sxs[1]), max(sxs[2], sxs[3]))) + 1u, C.D - 1u);
  uint hy = min(uint(max(max(sys[0], sys[1]), max(sys[2], sys[3]))) + 1u, C.D - 1u);
  float4 hv[4];
#ifdef HIST_NOWARP
#define HIST_NOWARP_V 1
  [unroll] for (uint z9 = 0; z9 < 4; z9++) hv[z9] = float4(sxs[z9], sys[z9], 0, mk[z9]);
  if (false) {
#else
#define HIST_NOWARP_V 0
  if ((hx >> 1u) - (lx >> 1u) <= 1u && (hy >> 1u) - (ly >> 1u) <= 1u) {
#endif
    uint cx0 = lx >> 1u, cy0 = ly >> 1u;
    float16_t4 blk[2][2][3];  // [cell row][cell col][colour]: 4 x 4 base pixels
    [unroll] for (uint r6 = 0; r6 < 2; r6++)
      [unroll] for (uint q6 = 0; q6 < 2; q6++)
        [unroll] for (uint c6 = 0; c6 < HC; c6++)
          blk[r6][q6][c6] = fsld(eye, HP(c6), (cy0 + r6 + 1u) * C.hpw + cx0 + q6 + 1u);
    [unroll] for (uint k6 = 0; k6 < 4; k6++) {
      uint x0 = uint(sxs[k6]), y0 = uint(sys[k6]);
      float fx = sxs[k6] - float(x0), fy = sys[k6] - float(y0);
      float3 acc6 = 0;
      [unroll] for (uint t6 = 0; t6 < 4; t6++) {
        uint xx = min(x0 + (t6 & 1u), C.D - 1u) - 2u * cx0, yy = min(y0 + (t6 >> 1u), C.D - 1u) - 2u * cy0;  // 0..3
        float wgt = ((t6 & 1u) ? fx : 1.0f - fx) * ((t6 >> 1u) ? fy : 1.0f - fy);
        uint comp = (yy & 1u) * 2u + (xx & 1u);
        float3 v6 = 0;
        [unroll] for (uint c7 = 0; c7 < HC; c7++) v6[c7] = float(blk[yy >> 1u][xx >> 1u][c7][comp]);
        acc6 += wgt * v6;
      }
      hv[k6] = float4(acc6, mk[k6]);
    }
  } else if (!HIST_NOWARP_V) {
    [unroll] for (uint k5 = 0; k5 < 4; k5++) {
      uint x0 = uint(sxs[k5]), y0 = uint(sys[k5]);
      float fx = sxs[k5] - float(x0), fy = sys[k5] - float(y0);
      float3 acc5 = 0;
      [unroll] for (uint t5 = 0; t5 < 4; t5++) {
        uint xx = min(x0 + (t5 & 1u), C.D - 1u), yy = min(y0 + (t5 >> 1u), C.D - 1u);
        float wgt = ((t5 & 1u) ? fx : 1.0f - fx) * ((t5 >> 1u) ? fy : 1.0f - fy);
        uint cell = ((yy >> 1u) + 1u) * C.hpw + (xx >> 1u) + 1u, comp = (yy & 1u) * 2u + (xx & 1u);
        float3 v5 = 0;
        [unroll] for (uint c5 = 0; c5 < HC; c5++) v5[c5] = float(fsld(eye, HP(c5), cell)[comp]);
        acc5 += wgt * v5;
      }
      hv[k5] = float4(acc5, mk[k5]);
    }
  }
#if LUMA
  // previous luma (warped) - this luma, 0 out of bounds
  fsst(eye, 4, idx, (float4(hv[0].x, hv[1].x, hv[2].x, hv[3].x) - lum) * float4(hv[0].w, hv[1].w, hv[2].w, hv[3].w));
#else
  [unroll] for (uint c6 = 0; c6 < 4; c6++)
    fsst(eye, 3u + c6, idx, float4(hv[0][c6], hv[1][c6], hv[2][c6], hv[3][c6]));
#endif
#endif
}
#endif

// ============================================================================ DIFF (12/14 prev_out_diff)
// Warps HistTexS[eye] (frame t-1 display luma in sRGB R8_UNORM) to frame t with 5-tap Keys bicubic (a = -0.75 via
// hardware bilinear SmpL), subtracts this frame's base luma, masks outside [0, D] x [0, Dh], and writes plane 0 of
// Out (stride DIFF_P4 planes per eye, half4 on 1/2 grid).
#ifdef PASS_DIFF
#if SEP_IO
void warpCoord(uint eye, float ox, float oy, out float px, out float py, out float pw) {
  if (eye == 0u) {
    px = C.m00 * ox + C.m01 * oy + C.m02;
    py = C.m10 * ox + C.m11 * oy + C.m12;
    pw = C.m20 * ox + C.m21 * oy + C.m22;
  } else {
    px = C.n00 * ox + C.n01 * oy + C.n02;
    py = C.n10 * ox + C.n11 * oy + C.n12;
    pw = C.n20 * ox + C.n21 * oy + C.n22;
  }
}
float warpHist5Tap(uint eye, float px, float py) {
  float sx = px - 0.5f, sy = py - 0.5f;
  float fx = floor(sx), fy = floor(sy);
  float t = sx - fx, s = sy - fy;
  float wx0 = (-0.75f * t + 1.5f) * t * t - 0.75f * t;
  float wx1 = (1.25f * t - 2.25f) * t * t + 1.0f;
  float t1 = 1.0f - t;
  float wx2 = (1.25f * t1 - 2.25f) * t1 * t1 + 1.0f;
  float wx3 = (-0.75f * t1 + 1.5f) * t1 * t1 - 0.75f * t1;
  float wy0 = (-0.75f * s + 1.5f) * s * s - 0.75f * s;
  float wy1 = (1.25f * s - 2.25f) * s * s + 1.0f;
  float s1 = 1.0f - s;
  float wy2 = (1.25f * s1 - 2.25f) * s1 * s1 + 1.0f;
  float wy3 = (-0.75f * s1 + 1.5f) * s1 * s1 - 0.75f * s1;
  float wx12 = wx1 + wx2, wy12 = wy1 + wy2;
  float invD = rcp(float(C.D)), invDh = rcp(float(C.Dh));
  float u12 = (fx + 0.5f + wx2 * rcp(wx12)) * invD;
  float v12 = (fy + 0.5f + wy2 * rcp(wy12)) * invDh;
  float wC = wx12 * wy12, wT = wx12 * wy0, wB = wx12 * wy3, wL = wx0 * wy12, wR = wx3 * wy12;
  float o = HistTexS[eye].SampleLevel(SmpL, float2(u12, (fy - 0.5f) * invDh), 0).r * wT
          + HistTexS[eye].SampleLevel(SmpL, float2((fx - 0.5f) * invD, v12), 0).r * wL
          + HistTexS[eye].SampleLevel(SmpL, float2(u12, v12), 0).r * wC
          + HistTexS[eye].SampleLevel(SmpL, float2((fx + 2.5f) * invD, v12), 0).r * wR
          + HistTexS[eye].SampleLevel(SmpL, float2(u12, (fy + 2.5f) * invDh), 0).r * wB;
  return saturate(o * rcp(wC + wT + wB + wL + wR));
}
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.hw || y >= C.hh) return;
  uint idx = (y + 1u) * C.hpw + x + 1u;
  if (C.hasHist == 0u) {
    Out.Store2(((eye * DIFF_P4) * C.hplane + idx) * 8u, pack4((float16_t4)0));
    return;
  }
#if !IN_SAMPLE
  float4 r0 = float4(h4(Fs.Load2(((eye * 3u + 0u) * C.hplane + idx) * 8u)));
  float4 g0 = float4(h4(Fs.Load2(((eye * 3u + 1u) * C.hplane + idx) * 8u)));
  float4 b0 = float4(h4(Fs.Load2(((eye * 3u + 2u) * C.hplane + idx) * 8u)));
#endif
  float4 diff;
  [unroll] for (uint k = 0; k < 4; k++) {
    uint ox_u = min(2u * x + (k & 1u), C.D - 1u), oy_u = min(2u * y + (k >> 1u), C.Dh - 1u);
    float px_, py_, pw_;
    warpCoord(eye, float(ox_u) + 0.5f, float(oy_u) + 0.5f, px_, py_, pw_);
    float iw = pw_ > 1e-6f ? rcp(pw_) : 0.0f;
    float px = px_ * iw, py = py_ * iw;
    float mk = (pw_ > 1e-6f && px >= 0.0f && px <= float(C.D) && py >= 0.0f && py <= float(C.Dh)) ? 1.0f : 0.0f;
#if IN_SAMPLE
    float lum = dot(baseAt(eye, ox_u, oy_u), Y709);
#else
    float lum = dot(float3(r0[k], g0[k], b0[k]), Y709);
#endif
    diff[k] = (warpHist5Tap(eye, px, py) - lum) * mk;
  }
  Out.Store2(((eye * DIFF_P4) * C.hplane + idx) * 8u, pack4(float16_t4(diff)));
}
#endif
#endif

// ============================================================================ CONV: 3x3 + PReLU, CI -> CO
// IN_Q / OUT_Q: the 1/4 grid (else the 1/2 grid); STRIDE 2 only from the 1/2 to the 1/4 grid
// COB (12/09, DOT2 only): output channels per thread, CO / COB blocks in the dispatch's z (eye * NBLK + block): wide
// layers (f4 48..96) ran out of registers with all CO in one thread
#ifdef PASS_CONV
#ifndef COB
#define COB CO
#endif
#define NBLK (CO / COB)
#define CO4 (COB / 4)
#ifndef PIX
#define PIX 1
#endif
#define NCOL ((PIX - 1) * STRIDE + 3)
#if UNROLL_CI
#define CI_LOOP [unroll]
#else
#define CI_LOOP [loop]
#endif
#if IN_SAMPLE
#if PIX != 1 || STRIDE != 1
#error IN_SAMPLE: PIX 1, stride 1
#endif
// the group's 8 x 8 cells and a 1-cell rim: R, G, B of each cell's 2x2 pixels, sampled once per group (+ diff when HIST_DIFF)
groupshared float16_t4 Tile[HIST_DIFF ? 4 : 3][10][10];
#endif
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z / NBLK, blk = id.z % NBLK;
#if IN_SAMPLE
  {
    int gx0 = int(x & ~7u) - 1, gy0 = int(y & ~7u) - 1;
    for (uint i = (y & 7u) * 8u + (x & 7u); i < 100u; i += 64u) {
      int cx = gx0 + int(i % 10u), cy = gy0 + int(i / 10u);
      float3 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      float16_t4 df = (float16_t4)0;
      if (cx >= 0 && cy >= 0 && cx < int(C.hw) && cy < int(C.hh)) {  // else the conv's zero padding
        s0 = baseAt(eye, 2u * cx, 2u * cy); s1 = baseAt(eye, 2u * cx + 1u, 2u * cy);
        s2 = baseAt(eye, 2u * cx, 2u * cy + 1u); s3 = baseAt(eye, 2u * cx + 1u, 2u * cy + 1u);
#if HIST_DIFF && SEP_IO
        if (C.hasHist != 0u) df = h4(FinA.Load2(((eye * DIFF_P4) * C.hplane + (uint(cy) + 1u) * C.hpw + uint(cx) + 1u) * 8u));
#endif
      }
      [unroll] for (uint ch = 0; ch < 3; ch++) Tile[ch][i / 10u][i % 10u] = float16_t4(s0[ch], s1[ch], s2[ch], s3[ch]);
#if HIST_DIFF
      Tile[3][i / 10u][i % 10u] = df;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
  }
#endif
#if OUT_Q
  uint ow = C.qw, oh = C.qh, opw = C.qpw, oplane = C.qplane;
#else
  uint ow = C.hw, oh = C.hh, opw = C.hpw, oplane = C.hplane;
#endif
#if IN_Q
  uint ipw = C.qpw, iplane = C.qplane;
#else
  uint ipw = C.hpw, iplane = C.hplane;
#endif
  if (x * PIX >= ow || y >= oh) return;
  acc_t acc[CO4];
  [unroll] for (uint o = 0; o < CO4; o++) acc[o] = (acc_t)0;
  // output (x, y) is centred at unpadded (S x, S y) = padded (S x + 1, S y + 1): window top-left (S x, S y)
#if IN_I8
  // INT8 (12/09): input 4 ch per uint (4 B a texel), weights [ci4][tap][co] uint of 4 input ch, int32 sums scaled per
  // output channel (SOFF: weight scale x input scale). PIX pixels per thread share each weight load
  int ai[PIX][COB];
  [unroll] for (uint q0 = 0; q0 < PIX; q0++) [unroll] for (uint o0 = 0; o0 < COB; o0++) ai[q0][o0] = 0;
  CI_LOOP for (uint ci4 = 0; ci4 < CI / 4; ci4++) {
    uint base_ = ((eye * (CI / 4) + ci4) * iplane + y * STRIDE * ipw + x * PIX * STRIDE) * 4u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint v_[NCOL];
      [unroll] for (uint c = 0; c < NCOL; c++) v_[c] = FinA.Load(base_ + (ky * ipw + c) * 4u);
      [unroll] for (uint kx = 0; kx < 3; kx++) {
        uint wb_ = QOFF + ((ci4 * 9u + ky * 3u + kx) * CO + blk * COB) * 4u;
        [unroll] for (uint co_ = 0; co_ < COB; co_++) {
          uint w_ = Wt.Load(wb_ + co_ * 4u);
          [unroll] for (uint q = 0; q < PIX; q++) ai[q][co_] = dot4add_i8packed(v_[q * STRIDE + kx], w_, ai[q][co_]);
        }
      }
    }
  }
  [unroll] for (uint q1 = 0; q1 < PIX; q1++) {
    uint xo = x * PIX + q1;
    [unroll] for (uint o2 = 0; o2 < CO4; o2++)
      acc[o2] = (acc_t)(float4(ai[q1][4 * o2], ai[q1][4 * o2 + 1], ai[q1][4 * o2 + 2], ai[q1][4 * o2 + 3]) * ldf(SOFF + (blk * COB + 4 * o2) * 4u));
#elif DOT2
  // PIX (12/09) output pixels side by side per thread: each weight load and the overlapping input columns are shared
  float a1[PIX][COB];
  [unroll] for (uint q0 = 0; q0 < PIX; q0++) [unroll] for (uint o1 = 0; o1 < COB; o1++) a1[q0][o1] = 0;
  // weights [ci4][tap][co][cs]: this block's channels start at blk * COB in each (ci4, tap) row of CO
#if IN_SAMPLE
  // 12/12: the entry's 12 input channels (+ 4 diff channels with HIST_DIFF) from the group's sampled tile
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    float16_t4 v3[HIST_DIFF ? 4 : 3][NCOL];
    [unroll] for (uint c = 0; c < NCOL; c++)
      [unroll] for (uint ch = 0; ch < (HIST_DIFF ? 4u : 3u); ch++) v3[ch][c] = Tile[ch][(y & 7u) + ky][(x & 7u) + c];
    [unroll] for (uint ci4 = 0; ci4 < (HIST_DIFF ? 4u : 3u); ci4++)
      [unroll] for (uint kx = 0; kx < 3; kx++) {
        uint wb_ = TOFF + ((ci4 * 9u + ky * 3u + kx) * CO + blk * COB) * 8u;
        [unroll] for (uint co_ = 0; co_ < COB; co_++) {
          float16_t4 w_ = h4(Wt.Load2(wb_ + co_ * 8u));
          [unroll] for (uint q = 0; q < PIX; q++) {
            a1[q][co_] = dot2add(v3[ci4][q * STRIDE + kx].xy, w_.xy, a1[q][co_]);
            a1[q][co_] = dot2add(v3[ci4][q * STRIDE + kx].zw, w_.zw, a1[q][co_]);
          }
        }
      }
  }
  if (false)
#endif
  CI_LOOP for (uint ci4 = 0; ci4 < CI / 4; ci4++) {
#if IN_FS && HIST_DIFF && SEP_IO
    const bool fromDiff = (ci4 == 3u);
    uint base_ = fromDiff ? ((eye * DIFF_P4) * iplane + y * STRIDE * ipw + x * PIX * STRIDE) * 8u
                          : ((eye * 3u + ci4) * iplane + y * STRIDE * ipw + x * PIX * STRIDE) * 8u;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      float16_t4 v_[NCOL];
      [unroll] for (uint c = 0; c < NCOL; c++) {
        if (fromDiff) v_[c] = (C.hasHist != 0u) ? h4(FinB.Load2(base_ + (ky * ipw + c) * 8u)) : (float16_t4)0;
        else v_[c] = h4(FinA.Load2(base_ + (ky * ipw + c) * 8u));
      }
#else
#if IN_FS && FS_U8 && !LUMA
    uint base_ = ((eye * (CI / 4) + ci4) * iplane + y * STRIDE * ipw + x * PIX * STRIDE) * 4u;
#else
    uint base_ = ((eye * (CI / 4) + ci4) * iplane + y * STRIDE * ipw + x * PIX * STRIDE) * 8u;
#endif
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      float16_t4 v_[NCOL];
#if IN_FS && FS_U8 && !LUMA
      [unroll] for (uint c = 0; c < NCOL; c++) v_[c] = u8h4(FinA.Load(base_ + (ky * ipw + c) * 4u));
#else
      [unroll] for (uint c = 0; c < NCOL; c++) v_[c] = h4(FinA.Load2(base_ + (ky * ipw + c) * 8u));
#endif
#endif
      [unroll] for (uint kx = 0; kx < 3; kx++) {
        uint wb_ = TOFF + ((ci4 * 9u + ky * 3u + kx) * CO + blk * COB) * 8u;
        [unroll] for (uint co_ = 0; co_ < COB; co_++) {
          float16_t4 w_ = h4(Wt.Load2(wb_ + co_ * 8u));
          [unroll] for (uint q = 0; q < PIX; q++) {
            a1[q][co_] = dot2add(v_[q * STRIDE + kx].xy, w_.xy, a1[q][co_]);
            a1[q][co_] = dot2add(v_[q * STRIDE + kx].zw, w_.zw, a1[q][co_]);
          }
        }
      }
    }
  }
  [unroll] for (uint q1 = 0; q1 < PIX; q1++) {
    uint xo = x * PIX + q1;
    [unroll] for (uint o2 = 0; o2 < CO4; o2++)
      acc[o2] = (acc_t)float4(a1[q1][4 * o2], a1[q1][4 * o2 + 1], a1[q1][4 * o2 + 2], a1[q1][4 * o2 + 3]);
#else
  {
    uint xo = x;
  CONV3_ACC(FinA, CI, CO4, WOFF, eye, iplane, ipw, x * STRIDE, y * STRIDE, acc)
#endif
#ifndef UP_FUSE
  uint idx = (y + 1u) * opw + (xo + 1u);
#if FEAT_Q
  // 12/09 feat "q" (down only, all CO in one thread): + feat_in 1x1 of the previous frame's bottom features (Fs, CO
  // ch on the 1/4 grid) pulled to this frame with the head motion (train_disp.warp_feat: bilinear, border clamp, 0
  // outside the grid), bias always
  float4 fe[CO4];
  {
    float ox = 4.0f * (xo + 0.5f), oy = 4.0f * (y + 0.5f);
    float px = (C.m00 * ox + C.m01 * oy + C.m02) * 0.25f, py = (C.m10 * ox + C.m11 * oy + C.m12) * 0.25f;
    float mk = (px >= 0.0f && px <= float(C.qw) && py >= 0.0f && py <= float(C.qh)) ? 1.0f : 0.0f;
    float sx = clamp(px - 0.5f, 0.0f, float(C.qw - 1u)), sy = clamp(py - 0.5f, 0.0f, float(C.qh - 1u));
    uint x0 = uint(sx), y0 = uint(sy), x1 = min(x0 + 1u, C.qw - 1u), y1 = min(y0 + 1u, C.qh - 1u);
    float fx = sx - float(x0), fy = sy - float(y0);
    float w00 = (1 - fx) * (1 - fy) * mk, w01 = fx * (1 - fy) * mk, w10 = (1 - fx) * fy * mk, w11 = fx * fy * mk;
    [unroll] for (uint o5 = 0; o5 < CO4; o5++) fe[o5] = ldf(FB + o5 * 16u);
    [unroll] for (uint ci5 = 0; ci5 < CO4; ci5++) {
      uint pb = (eye * CO4 + ci5) * C.qplane;
#if FEAT_I8
      // int8 features (FEAT_I8: FSC = their scale): 4 B a texel
      float4 sv = (w00 * float4(unpackI8(Fs.Load((pb + (y0 + 1u) * C.qpw + x0 + 1u) * 4u)))
                 + w01 * float4(unpackI8(Fs.Load((pb + (y0 + 1u) * C.qpw + x1 + 1u) * 4u)))
                 + w10 * float4(unpackI8(Fs.Load((pb + (y1 + 1u) * C.qpw + x0 + 1u) * 4u)))
                 + w11 * float4(unpackI8(Fs.Load((pb + (y1 + 1u) * C.qpw + x1 + 1u) * 4u)))) * ldf(FSC).x;
#else
      float4 sv = w00 * float4(h4(Fs.Load2((pb + (y0 + 1u) * C.qpw + x0 + 1u) * 8u)))
                + w01 * float4(h4(Fs.Load2((pb + (y0 + 1u) * C.qpw + x1 + 1u) * 8u)))
                + w10 * float4(h4(Fs.Load2((pb + (y1 + 1u) * C.qpw + x0 + 1u) * 8u)))
                + w11 * float4(h4(Fs.Load2((pb + (y1 + 1u) * C.qpw + x1 + 1u) * 8u)));
#endif
      [unroll] for (uint cs5 = 0; cs5 < 4; cs5++)
        [unroll] for (uint o6 = 0; o6 < CO4; o6++)
          fe[o6] += sv[cs5] * float4(h4(Wt.Load2(FW + ((ci5 * 4u + cs5) * CO4 + o6) * 8u)));
    }
  }
#endif
  [unroll] for (uint co = 0; co < CO4; co++) {
    uint g = blk * CO4 + co;
    float4 v = prelu(float4(acc[co]) + ldf(BOFF + g * 16u), ldf(AOFF + g * 16u));
#if FEAT_Q
    v += fe[co];
#endif
#if OUT_I8
    Out.Store(((eye * (CO / 4) + g) * oplane + idx) * 4u, quantPackI8(v, ldf(OOFF).x));
#else
    Out.Store2(((eye * (CO / 4) + g) * oplane + idx) * 8u, pack4(float16_t4(v)));
#endif
  }
#else
  // the last bottom layer (1/4 grid) also runs dec_up (1x1 F4 -> 4 F2) and writes it pixel-shuffled onto the 1/2 grid
  // (F2 ch, dec_up's bias included): the decoder then reads it like a plain 1/2-grid tensor
  float16_t4 b[CO4];
  [unroll] for (uint co = 0; co < CO4; co++)
    b[co] = float16_t4(prelu(float4(acc[co]) + ldf(BOFF + co * 16u), ldf(AOFF + co * 16u)));
#if FEAT_OUT
  [unroll] for (uint co9 = 0; co9 < CO4; co9++)
#if FEAT_I8
    Out2.Store(((eye * CO4 + co9) * C.qplane + (y + 1u) * C.qpw + xo + 1u) * 4u, quantPackI8(float4(b[co9]), 1.0f / ldf(FSC).x));
#else
    Out2.Store2(((eye * CO4 + co9) * C.qplane + (y + 1u) * C.qpw + xo + 1u) * 8u, pack4(b[co9]));
#endif
#endif
  [unroll] for (uint p = 0; p < 4; p++) {
    acc_t u[F2 / 4];
    [unroll] for (uint o2 = 0; o2 < F2 / 4; o2++) u[o2] = (acc_t)0;
    [unroll] for (uint ci4 = 0; ci4 < CO4; ci4++)
      [unroll] for (uint cs = 0; cs < 4; cs++)
        [unroll] for (uint o3 = 0; o3 < F2 / 4; o3++)
          u[o3] = mad((acc_t)b[ci4][cs], ldw(W_UP + ((p * CO4 + ci4) * 4u + cs) * (F2 / 4) * 8u + o3 * 8u), u[o3]);
    uint hidx = (2u * y + (p >> 1u) + 1u) * C.hpw + 2u * xo + (p & 1u) + 1u;
    [unroll] for (uint o4 = 0; o4 < F2 / 4; o4++)
      Out.Store2(((eye * (F2 / 4) + o4) * C.hplane + hidx) * 8u,
                 pack4(float16_t4(float4(u[o4]) + ldf(B_UP + (p * (F2 / 4) + o4) * 16u))));
  }
#endif
  }
}
#endif

// ============================================================================ UP (when not fused)
// dec_up 1x1 F4 -> 4 F2 of a 1/4-grid tensor (FinA), pixel-shuffled onto the 1/2 grid (Out, F2 ch, bias included).
// z = eye * 4 + p: one phase per thread, the same in the whole dispatch slice.
#ifdef PASS_UP
#define F4_4 (F4 / 4)
#define F2_4 (F2 / 4)
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z >> 2u, p = id.z & 3u;
  if (x >= C.qw || y >= C.qh) return;
  acc_t u[F2_4];
  [unroll] for (uint o = 0; o < F2_4; o++) u[o] = (acc_t)0;
  [loop] for (uint ci4 = 0; ci4 < F4_4; ci4++) {
    acc_t b = (acc_t)h4(FinA.Load2(((eye * F4_4 + ci4) * C.qplane + (y + 1u) * C.qpw + x + 1u) * 8u));
    [unroll] for (uint cs = 0; cs < 4; cs++)
      [unroll] for (uint o3 = 0; o3 < F2_4; o3++)
        u[o3] = mad((acc_t)b[cs], ldw(W_UP + ((p * F4_4 + ci4) * 4u + cs) * F2_4 * 8u + o3 * 8u), u[o3]);
  }
  uint hidx = (2u * y + (p >> 1u) + 1u) * C.hpw + 2u * x + (p & 1u) + 1u;
  [unroll] for (uint o4 = 0; o4 < F2_4; o4++)
    Out.Store2(((eye * F2_4 + o4) * C.hplane + hidx) * 8u, pack4(float16_t4(float4(u[o4]) + ldf(B_UP + (p * F2_4 + o4) * 16u))));
}
#endif

// ============================================================================ DEC + HEAD
// FinA: skip (F2, 1/2 grid), FinB: dec_up's output (F2, 1/2 grid, from the last bottom pass), Fs: fs (12, 1/2 grid).
// One thread per 1/2 cell.
#ifdef PASS_DEC
#define F2_4 (F2 / 4)
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.hw || y >= C.hh) return;
  {
    acc_t acc[F2_4];
    [unroll] for (uint o = 0; o < F2_4; o++) acc[o] = (acc_t)0;
#if SKIP_I8
    {
      int ai[F2];
      [unroll] for (uint o0 = 0; o0 < F2; o0++) ai[o0] = 0;
      [loop] for (uint ci4 = 0; ci4 < F2_4; ci4++) {
        uint base_ = ((eye * F2_4 + ci4) * C.hplane + y * C.hpw + x) * 4u;
        [unroll] for (uint t_ = SKIP1 ? 4u : 0u; t_ < (SKIP1 ? 5u : 9u); t_++) {  // 12/11 SKIP1 (speed only): the centre tap
          uint v_ = FinA.Load(base_ + ((t_ / 3u) * C.hpw + (t_ % 3u)) * 4u);
          uint wb_ = Q_SKIP + (ci4 * 9u + t_) * F2 * 4u;
          [unroll] for (uint co_ = 0; co_ < F2; co_++) ai[co_] = dot4add_i8packed(v_, Wt.Load(wb_ + co_ * 4u), ai[co_]);
        }
      }
      [unroll] for (uint o2 = 0; o2 < F2_4; o2++)
        acc[o2] = (acc_t)(float4(ai[4 * o2], ai[4 * o2 + 1], ai[4 * o2 + 2], ai[4 * o2 + 3]) * ldf(S_SKIP + o2 * 16u));
    }
#elif !defined(NO_SKIP) && DOT2 && defined(T_SKIP)
    {
      float as_[F2];
      [unroll] for (uint o0 = 0; o0 < F2; o0++) as_[o0] = 0;
      CONV3_DOT2(FinA, F2, F2, T_SKIP, eye, C.hplane, C.hpw, x, y, as_)
      [unroll] for (uint o2 = 0; o2 < F2_4; o2++) acc[o2] = (acc_t)float4(as_[4 * o2], as_[4 * o2 + 1], as_[4 * o2 + 2], as_[4 * o2 + 3]);
    }
#elif !defined(NO_SKIP)
    CONV3_ACC(FinA, F2, F2_4, W_SKIP, eye, C.hplane, C.hpw, x, y, acc)
#endif
    uint idx = (y + 1u) * C.hpw + x + 1u;
    float16_t4 g[F2_4];
    [unroll] for (uint co2 = 0; co2 < F2_4; co2++)
      g[co2] = float16_t4(prelu(float4(acc[co2]) + float4(h4(FinB.Load2(((eye * F2_4 + co2) * C.hplane + idx) * 8u)))
                                + ldf(B_SKIP + co2 * 16u), ldf(A_SKIP + co2 * 16u)));
    // head: head_f 1x1 on g + head 3x3 on fs (replicate: clamped) + both biases (in B_HF)
    // LUMA: head_f gives 4 ch (the luma residual of the cell's 4 pixels), one group instead of 3
#if LUMA
#define HO4 1u
#ifndef NO_HEAD3
#error LUMA needs no raw head
#endif
#else
#define HO4 3u
#endif
    acc_t r[3];
    [unroll] for (uint c = 0; c < 3; c++) r[c] = (acc_t)0;
    [unroll] for (uint ci = 0; ci < F2_4; ci++)
      [unroll] for (uint cs2 = 0; cs2 < 4; cs2++)
        [unroll] for (uint c2 = 0; c2 < HO4; c2++)
          r[c2] = mad((acc_t)g[ci][cs2], ldw(W_HF + (ci * 4u + cs2) * HO4 * 8u + c2 * 8u), r[c2]);
    float16_t4 fc[3] = {(float16_t4)0, (float16_t4)0, (float16_t4)0};
#ifndef NO_HEAD3
    float hr[12];
    [unroll] for (uint h0 = 0; h0 < 12; h0++) hr[h0] = 0;
    [loop] for (uint ci3 = 0; ci3 < 3; ci3++) {
      [unroll] for (uint t = 0; t < 9; t++) {
        uint sx = (uint)clamp(int(x) + int(t % 3u) - 1, 0, int(C.hw) - 1);
        uint sy = (uint)clamp(int(y) + int(t / 3u) - 1, 0, int(C.hh) - 1);
        float16_t4 v = fsld(eye, ci3, (sy + 1u) * C.hpw + sx + 1u);
        if (t == 4) { [unroll] for (uint k3 = 0; k3 < 3; k3++) if (k3 == ci3) fc[k3] = v; }
#if DOT2 && defined(T_HEAD)
        [unroll] for (uint co3 = 0; co3 < 12; co3++) {
          float16_t4 w3 = h4(Wt.Load2(T_HEAD + ((ci3 * 9u + t) * 12u + co3) * 8u));
          hr[co3] = dot2add(v.zw, w3.zw, dot2add(v.xy, w3.xy, hr[co3]));
        }
#else
        [unroll] for (uint cs3 = 0; cs3 < 4; cs3++)
          [unroll] for (uint c3 = 0; c3 < 3; c3++)
            r[c3] = mad((acc_t)v[cs3], ldw(W_HEAD + ((ci3 * 9u + t) * 4u + cs3) * 3u * 8u + c3 * 8u), r[c3]);
#endif
      }
    }
#if DOT2 && defined(T_HEAD)
    [unroll] for (uint c5 = 0; c5 < 3; c5++) r[c5] += (acc_t)float4(hr[4 * c5], hr[4 * c5 + 1], hr[4 * c5 + 2], hr[4 * c5 + 3]);
#endif
#elif PACK_OUT
    // 12/11 PACK: the 4 luma residuals as one RGBA8 snorm texel, no base read, no display-size write
    {
      float4 dl = float4(r[0]) + ldf(B_HF);
      Out.Store(packAddr(eye, x, y), quantPackI8(dl, 127.0f / PACK_R));
      return;
    }
#elif DEC_CATROM
    // 12/11 fuse: the base from the input here (no fs RGB planes written by the base pass, none read)
    {
      float3 pc[4];
#if DEC_SAMPLE
      [unroll] for (uint k9 = 0; k9 < 4; k9++) pc[k9] = baseAt(eye, 2u * x + (k9 & 1u), 2u * y + (k9 >> 1u));
#else
      cellCatrom(eye, x, y, pc);
#endif
      [unroll] for (uint c8 = 0; c8 < 3; c8++) fc[c8] = float16_t4(pc[0][c8], pc[1][c8], pc[2][c8], pc[3][c8]);
    }
#else
    // no head 3x3 (raw head dropped): only the cell's own base (12/09; before, NO_HEAD3 also skipped this read)
    [unroll] for (uint c7 = 0; c7 < 3; c7++) fc[c7] = fsld(eye, c7, (y + 1u) * C.hpw + x + 1u);
#endif
    float4 o[3];
    [unroll] for (uint c4 = 0; c4 < 3; c4++) o[c4] = float4(fc[c4]) + float4(r[LUMA ? 0u : c4]) + ldf(B_HF + (LUMA ? 0u : c4) * 16u);
    [unroll] for (uint k = 0; k < 4; k++) {  // output pixel (2 x + dx, 2 y + dy), k = dy * 2 + dx
      uint ox = 2u * x + (k & 1u), oy = 2u * y + (k >> 1u);
#ifdef NO_STORE
      if (o[0][k] == 12345.0f)
#endif
      if (ox < C.D && oy < C.Dh) {
        float4 ov = float4(saturate(float3(o[0][k], o[1][k], o[2][k])), 1.0f);
        outStore(uint3(ox, oy, eye), ov);
#if OUT_HIST && SEP_IO
        HistOutS[eye][uint2(ox, oy)] = float4(dot(ov.rgb, Y709), 0.0f, 0.0f, 1.0f);
#endif
      }
    }
  }
}
#endif

// ============================================================================ COMPOSE (12/11 PACK)
// FinA: the packed luma residuals (1/2 grid, one uint per cell). Catmull-Rom base from the input + the residual on R,
// G and B alike -> the display-size output. One thread per 1/2 cell. With the residuals handed to the compositor this
// pass is what its lens-distortion sampling would do instead
#ifdef PASS_COMPOSE
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.hw || y >= C.hh) return;
  float3 p[4];
  cellCatrom(eye, x, y, p);
  float4 dl = float4(unpackI8(FinA.Load(packAddr(eye, x, y)))) * (PACK_R / 127.0f);
  [unroll] for (uint k = 0; k < 4; k++) {
    uint ox = 2u * x + (k & 1u), oy = 2u * y + (k >> 1u);
    if (ox < C.D && oy < C.Dh) outStore(uint3(ox, oy, eye), float4(saturate(p[k] + dl[k]), 1.0f));
  }
}
#endif

// ============================================================================ BASE + ENTRY (12/11)
// The base pass and the entry conv (LUMA, no HIST: 4 ch = the luma of the cell's 2x2 pixels -> CO) in one pass: per
// group a (T + 2)^2 tile of luma cells in groupshared (the halo recomputed by the neighbours), then the 3x3. With
// BASE_RGB the group's own cells also write the RGB planes (FS_OUT = Out2) for the decoder. Out: the entry output
#ifdef PASS_BASE_ENTRY
#ifndef TILE
#define TILE 8
#endif
#define TP (TILE + 2u)
groupshared float16_t4 lt[TP * TP];
[RootSignature(RS)]
WAVE_ATTR
[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
  uint eye = gid.z, bx = gid.x * TILE, by = gid.y * TILE, li = gt.y * TILE + gt.x;
  for (uint i = li; i < TP * TP; i += TILE * TILE) {
    uint tx = i % TP, ty = i / TP;
    int cx = int(bx + tx) - 1, cy = int(by + ty) - 1;
    float4 lum = 0;  // outside the 1/2 grid: the conv's zero padding
    if (cx >= 0 && cx < int(C.hw) && cy >= 0 && cy < int(C.hh)) {
#if BASE_RGB
      if (tx >= 1u && tx <= TILE && ty >= 1u && ty <= TILE) {
        float3 p[4];
        cellCatrom(eye, uint(cx), uint(cy), p);
        uint idx = (uint(cy) + 1u) * C.hpw + uint(cx) + 1u;
        [unroll] for (uint c = 0; c < 3; c++) fsst(eye, c, idx, float4(p[0][c], p[1][c], p[2][c], p[3][c]));
        lum = float4(dot(p[0], Y709), dot(p[1], Y709), dot(p[2], Y709), dot(p[3], Y709));
      } else
#endif
        lum = cellCatromY(eye, uint(cx), uint(cy));
    }
    lt[i] = float16_t4(lum);
  }
  GroupMemoryBarrierWithGroupSync();
  uint x = bx + gt.x, y = by + gt.y;
  if (x >= C.hw || y >= C.hh) return;
  float a1[CO];
  [unroll] for (uint o1 = 0; o1 < CO; o1++) a1[o1] = 0;
  [unroll] for (uint t = 0; t < 9; t++) {
    float16_t4 v = lt[(gt.y + t / 3u) * TP + gt.x + t % 3u];
    [unroll] for (uint co = 0; co < CO; co++) {
      float16_t4 w = h4(Wt.Load2(TOFF + (t * CO + co) * 8u));
      a1[co] = dot2add(v.zw, w.zw, dot2add(v.xy, w.xy, a1[co]));
    }
  }
  uint idx = (y + 1u) * C.hpw + (x + 1u);
  [unroll] for (uint g = 0; g < CO / 4u; g++) {
    float4 v = prelu(float4(a1[4 * g], a1[4 * g + 1], a1[4 * g + 2], a1[4 * g + 3]) + ldf(BOFF + g * 16u), ldf(AOFF + g * 16u));
#if OUT_I8
    Out.Store(((eye * (CO / 4) + g) * C.hplane + idx) * 4u, quantPackI8(v, ldf(OOFF).x));
#else
    Out.Store2(((eye * (CO / 4) + g) * C.hplane + idx) * 8u, pack4(float16_t4(v)));
#endif
  }
}
#endif

// ============================================================================ LR_IN (12/12)
// cfg lr_in: a 3x3 conv (3 -> F2, replicate padding) + PReLU on the input itself (LRCONV, F2 / 4 planes of half4 per
// eye, W x W, no border), bilinearly resampled onto the 1/2 grid (LRSAMP: cell k at input (k + 0.5) * 2 W / D - 0.5,
// align_corners False, replicate past floor(D / 2)) and written after the luma plane (copied from fs) as the entry's
// input tensor (1 + F2 / 4 planes per eye, zero border)
#ifdef PASS_LRCONV
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.inW || y >= C.inH) return;
  float3 v[9];
  [unroll] for (uint t = 0; t < 9; t++)
    v[t] = inLoad(int4(clamp(int(x) + int(t % 3u) - 1, 0, int(C.inW) - 1), clamp(int(y) + int(t / 3u) - 1, 0, int(C.inH) - 1), eye, 0)).rgb;
  [unroll] for (uint c4 = 0; c4 < F2 / 4u; c4++) {
    float4 o = ldf(LB + c4 * 16u);
    [unroll] for (uint k = 0; k < 4; k++) {
      uint co = c4 * 4u + k;
      [unroll] for (uint ci = 0; ci < 3; ci++)
        [unroll] for (uint t2 = 0; t2 < 9; t2++) o[k] += asfloat(Wt.Load(LW + ((co * 3u + ci) * 9u + t2) * 4u)) * v[t2][ci];
    }
    o = prelu(o, ldf(LA + c4 * 16u));
    Out.Store2((((eye * (F2 / 4u) + c4) * C.inH + y) * C.inW + x) * 8u, pack4(float16_t4(o)));
  }
}
#endif
#ifdef PASS_LRSAMP
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.hw || y >= C.hh) return;
  uint idx = (y + 1u) * C.hpw + x + 1u;
  const uint CE4 = 1u + F2 / 4u;
  Out.Store2(((eye * CE4) * C.hplane + idx) * 8u, pack4(fsld(eye, 3, idx)));
  uint nh = C.D / 2u;
  float sx = max((min(x, nh - 1u) + 0.5f) * 2.0f * C.inW / C.D - 0.5f, 0.0f);
  float sy = max((min(y, C.Dh / 2u - 1u) + 0.5f) * 2.0f * C.inH / C.Dh - 0.5f, 0.0f);
  uint x0 = uint(sx), y0 = uint(sy), x1 = min(x0 + 1u, C.inW - 1u), y1 = min(y0 + 1u, C.inH - 1u);
  float fx = sx - float(x0), fy = sy - float(y0);
  [unroll] for (uint c4 = 0; c4 < F2 / 4u; c4++) {
    uint pb = (eye * (F2 / 4u) + c4) * C.inH;
    float4 a = float4(h4(FinA.Load2(((pb + y0) * C.inW + x0) * 8u))), b = float4(h4(FinA.Load2(((pb + y0) * C.inW + x1) * 8u)));
    float4 c = float4(h4(FinA.Load2(((pb + y1) * C.inW + x0) * 8u))), d = float4(h4(FinA.Load2(((pb + y1) * C.inW + x1) * 8u)));
    float4 o = lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    Out.Store2(((eye * CE4 + 1u + c4) * C.hplane + idx) * 8u, pack4(float16_t4(o)));
  }
}
#endif
// LRFUSE (12/12): LRCONV + LRSAMP in one pass, no input-resolution features: per cell the conv at the 4 bilinear taps
// (a 2 x 2 block of input pixels) from one shared 4 x 4 window of the input, then the bilinear mix
#ifdef PASS_LRFUSE
#ifndef LRK1
#define LRK1 0
#endif
#ifndef LRC
#define LRC F2
#endif
[RootSignature(RS)]
WAVE_ATTR
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint x = id.x, y = id.y, eye = id.z;
  if (x >= C.hw || y >= C.hh) return;
  uint idx = (y + 1u) * C.hpw + x + 1u;
  const uint CE4 = 1u + LRC / 4u;
  Out.Store2(((eye * CE4) * C.hplane + idx) * 8u, pack4(fsld(eye, 3, idx)));
  uint nh = C.D / 2u;
  float sx = max((min(x, nh - 1u) + 0.5f) * 2.0f * C.inW / C.D - 0.5f, 0.0f);
  float sy = max((min(y, C.Dh / 2u - 1u) + 0.5f) * 2.0f * C.inH / C.Dh - 0.5f, 0.0f);
  int x0 = int(sx), y0 = int(sy);
  float fx = sx - float(x0), fy = sy - float(y0);
  float3 v[4][4];  // input pixels (x0 - 1 .. x0 + 2, y0 - 1 .. y0 + 2), clamped (the conv's replicate padding)
#if LRK1  // 12/12 lr_k 1: only the 2 x 2 centre is read (the other taps' weights are zero)
  [unroll] for (int j = 0; j < 4; j++) [unroll] for (int i = 0; i < 4; i++) v[j][i] = 0;
  [unroll] for (int j1 = 1; j1 < 3; j1++)
    [unroll] for (int i1 = 1; i1 < 3; i1++)
      v[j1][i1] = inLoad(int4(clamp(x0 - 1 + i1, 0, int(C.inW) - 1), clamp(y0 - 1 + j1, 0, int(C.inH) - 1), eye, 0)).rgb;
#else
  [unroll] for (int j = 0; j < 4; j++)
    [unroll] for (int i = 0; i < 4; i++)
      v[j][i] = inLoad(int4(clamp(x0 - 1 + i, 0, int(C.inW) - 1), clamp(y0 - 1 + j, 0, int(C.inH) - 1), eye, 0)).rgb;
#endif
  // tap (dx, dy) of the bilinear: input pixel min(x0 + dx, W - 1); past the edge it repeats x0 (fx is then unused
  // only when x0 = W - 1, where the clamped window gives the same pixel)
  float wb[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
  [unroll] for (uint c4 = 0; c4 < LRC / 4u; c4++) {
    float4 o = 0;
    float4 bb = ldf(LB + c4 * 16u), al = ldf(LA + c4 * 16u);
    [unroll] for (uint tp = 0; tp < 4; tp++) {
      uint dx = tp & 1u, dy = tp >> 1u;
      float4 s = bb;
      [unroll] for (uint k = 0; k < 4; k++) {
        uint co = c4 * 4u + k;
        [unroll] for (uint ci = 0; ci < 3; ci++)
          [unroll] for (uint t2 = LRK1 ? 4u : 0u; t2 < (LRK1 ? 5u : 9u); t2++)
            s[k] += asfloat(Wt.Load(LW + ((co * 3u + ci) * 9u + t2) * 4u)) * v[dy + t2 / 3u][dx + t2 % 3u][ci];
      }
      o += wb[tp] * prelu(s, al);
    }
    Out.Store2(((eye * CE4 + 1u + c4) * C.hplane + idx) * 8u, pack4(float16_t4(o)));
  }
}
#endif
