// Vulkan kern engine (2026-12-19, AGENTS.md "Vulkan kern engine"): the DispUNetSR kern net on the input grid
// (kern_in, 4x4-input-pixel cells), kern_sub S (S x S parameter sets per cell), TAA. A port of
// Youtube_MLSR/src/engine/kern.ts (matched to PyTorch there) to HLSL for DXC -spirv -enable-16bit-types.
// Passes (one entry point each): load (RGBA8 -> rgb + luma), diff (taa: luma(history) - luma(bilinear base), area-
// averaged per input pixel), entry (the cell's 48 input values + 16 differences -> 1x1 -> PReLU), bot / botCM (3x3 +
// PReLU, FiLM folded per r; botCM on cooperative matrices), head (1x1 -> S x S sets of 8 parameters, written into the
// parameter grid of 4 / S input px), filterRcas (per 30 x 30 output tile + apron in groupshared: 12-tap anisotropic
// filter, 2x2 clamp, TAA blend = the next frame's history, then RCAS).
// Storage: the image fp16 (rgb + luma), the history RGB10 (saturated, all TAA uses), the output RGBA8 or fp16 (OUT8). Feature maps
// fp16 NHWC with a 1-cell zero border and rows padded to a multiple of 16 cells (+ 2 border):
// x[((y + 1) * pw + x + 1) * F4 + c], pw = roundup(qw, 16) + 2; the border and the padding stay 0 (= zero padding).
// MFSR_K > 0 (12/20, Plan B B1, Youtube_MLSR disp_unet.mfsr_blend mode b1): no TAA. load also writes the raw input into
// a ring of K + 1 RGBA8 layers (ringW); entryCM pulls each of the K past raw inputs to this frame's input pixels (mfsrP's
// E_k, hardware bilinear, clamp to edge = border) and feeds luma(past) - luma(cur) (x the in-bounds mask) as 16 K more
// inputs; the head writes 12 parameters per cell (prm 3 x half4: p0..5 kernel, p6..6+K-1 frame trust, p6+K colour
// sigma); filterRcas blends the 12-tap result s0 with each past frame fetched bilinearly at F_k (display px), weight
// sigmoid(w_k) x mask x exp(-mean((c_k - s0)^2) / sigma^2), then RCAS.

#ifndef HALF_PACKED
#include "vk/khr/cooperative_matrix.h"
#endif

#ifndef F4
#define F4 16
#endif

[[vk::constant_id(0)]] const uint SUB = 1;
[[vk::constant_id(1)]] const uint TAA = 1;
[[vk::constant_id(2)]] const uint OUT8 = 1;
[[vk::constant_id(3)]] const uint Q8 = 0;  // qat8 model: entry writes int8 features (xoutQ) for botQ
[[vk::constant_id(4)]] const uint BGRA = 0;  // VR: the input and the RGBA8 output are B8G8R8A8
[[vk::constant_id(5)]] const uint IN_IMG = 0;  // 1: load reads binding 16 (imported D3D11 VkImage) directly
[[vk::constant_id(6)]] const uint OUT_IMG = 0; // 1: filterRcas writes binding 17 (imported D3D11 VkImage) directly
[[vk::constant_id(7)]] const uint NO_LOAD = 0; // 1: skip load pass; diff/entryCM/filterRcas read inImg directly (requires IN_IMG=1)
[[vk::constant_id(8)]] const uint MFSR_K = 0;  // B1: past raw inputs in the ring (0: off; 1..5)
// 1 (12/20, Youtube_MLSR disp_unet.tmu_filter, --kern-taps 3; MFSR only): the 12-tap filter replaced by 3 hardware-
// bilinear fetches, the centre and a pair at +-u along the stretch axis (u = q / sqrt(1 + |q|^2) (0.5 + 1.5 sig(p2))
// input px, weight sig(p3)); no 2x2 clamp, p5 unused
[[vk::constant_id(9)]] const uint TAPS3 = 0;
[[vk::constant_id(10)]] const uint LOCAL_AA = 0; // 1: gY 3x3 cmaa_fix, 2: gY 3x3 fxaa_3x3
[[vk::constant_id(11)]] const uint IN_AA = 0;    // 1: load 3x3 cmaa_fix, 2: load 3x3 fxaa_3x3, 3: FXAA 3.11 mild, 4: FXAA 3.11, 5: FXAA 3.11 ultra
#define PRM_N (MFSR_K > 0 ? 3u : 2u)          // half4 parameter blocks per cell

struct PC {
  uint W, H, OW, OH;      // input, output size
  uint qw, qh, fw, fh;    // net cells (ceil(W / 4)), parameter grid (S qw x S qh)
  float sx, sy;           // W / OW, H / OH
  uint histOn;            // taa: a history exists
  uint wOff, bOff, aOff;  // weight / bias / PReLU alpha offsets (elements) of this pass's layer
  float rcasMax, taaMax;
  uint pw, pad0, pad1, pad2;  // padded feature row (cells)
  float hm[9];            // VR (hwarp): the history's motion, output px of this frame -> previous frame, corner origin
  uint32_t hwarp;         // 1: diff / filterRcas read histWarp (warpHist's bicubic pull + in-bounds mask)
  float jx, jy;           // VR: current frame pose jitter in input eye px (removed by +jx/+jy in diff & filterRcas)
};
[[vk::push_constant]] PC p;

[[vk::binding(0, 0)]] ByteAddressBuffer inRGBA;          // W x H RGBA8
[[vk::binding(1, 0)]] RWStructuredBuffer<half4> img;     // rgb, luma
[[vk::binding(2, 0)]] RWStructuredBuffer<half> diffB;    // per input pixel
#ifdef HALF_PACKED
struct Half8 { half4 a; half4 b; };
[[vk::binding(3, 0)]] RWStructuredBuffer<Half8> xin8;
[[vk::binding(4, 0)]] RWStructuredBuffer<Half8> xout8;
#else
[[vk::binding(3, 0)]] RWStructuredBuffer<half> xin;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> xout;
#endif
[[vk::binding(5, 0)]] RWStructuredBuffer<half4> prm;     // (fy * fw + fx) * 2 + k
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> histR;    // previous picture before RCAS, saturated, RGB10 (taa)
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> histW;    // this one
[[vk::binding(8, 0)]] RWByteAddressBuffer outB;          // OW x OH, RGBA8 (OUT8) or RGBA16F
[[vk::binding(9, 0)]] StructuredBuffer<float> wts;       // the weight file's floats
#ifdef HALF_PACKED
[[vk::binding(10, 0)]] StructuredBuffer<Half8> wtsH8;
#else
[[vk::binding(10, 0)]] StructuredBuffer<half> wtsH;      // the same in fp16 (cooperative matrix B)
#endif
[[vk::binding(11, 0)]] StructuredBuffer<float> rowMask;  // 32 rows x 16: rows 0..15 one, 16..31 zero
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> xinQ;    // Q8: int8 features, same layout as xin (bytes), 4 per uint
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> xoutQ;
[[vk::binding(14, 0)]] StructuredBuffer<uint> wtsQ;      // Q8: bot weights int8 [layer][tap][out][in], 4 per uint
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> histWarp; // hwarp: histR pulled to this frame, RGB10 + bit 30 in bounds
[[vk::binding(16, 0)]] Texture2D<unorm float4> inImg;     // IN_IMG: imported D3D11 input texture
[[vk::binding(17, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<unorm float4> outImg;  // OUT_IMG: imported D3D11 output texture
[[vk::binding(18, 0)]] SamplerState linSamp;  // immutable linear clamp sampler (NO_LOAD diff bilinear base luma)
// MFSR: per frame floats: [0] this frame's ring layer, [1 + k] past frame k's layer, [1 + K + k] valid (0 / 1),
// [1 + 2K + 9k ..] E_k (3x3 row major: this frame's input pixel centre (ix + .5, iy + .5) -> past frame k's input px),
// [1 + 11K + 9k ..] F_k (display px centre in unjittered input px ((ox + .5) W / OW, ..) -> past frame k's input px)
[[vk::binding(19, 0)]] StructuredBuffer<float> mfsrP;
[[vk::binding(20, 0)]] Texture2DArray<unorm float4> ringR;
[[vk::binding(21, 0)]] [[vk::image_format("rgba8")]] RWTexture2DArray<unorm float4> ringW;
[[vk::binding(22, 0)]] Texture2DArray<unorm float> lumR;  // the same ring's luma, R16 (entryCM)
[[vk::binding(23, 0)]] [[vk::image_format("r16")]] RWTexture2DArray<unorm float> lumW;
[[vk::binding(24, 0)]] Texture2DArray<float4> prmR;  // parameter grid, RGBA16F layers 0..PRM_N-1 (hardware bilinear)
[[vk::binding(25, 0)]] [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> prmW;

static const float3 LW = float3(0.2126, 0.7152, 0.0722);
float sig(float x) { return 1.0 / (1.0 + exp(-x)); }
uint packHist(float3 c) {
  uint3 q = uint3(saturate(c) * 1023.0 + 0.5);
  return q.x | (q.y << 10) | (q.z << 20);
}
float3 unpackHist(uint v) { return float3(v & 1023u, (v >> 10) & 1023u, (v >> 20) & 1023u) / 1023.0; }
// the history at output pixel i for this frame: (packed RGB10, in-bounds mask 0 / 1)
uint histAt(uint i, out half m) {
  if (p.hwarp != 0) {
    uint v = histWarp[i];
    m = half((v >> 30) & 1u);
    return v;
  }
  m = 1.0h;
  return histR[i];
}

// VR: the previous frame's picture (histR) pulled into this frame with the head motion hm, as the training's
// warp_to_display(mode="bicubic"): sample at hm (x + 0.5, y + 0.5), torch grid_sample bicubic (a = -0.75,
// align_corners False, border), clamp 0..1; mask = the sample point inside 0..OW x 0..OH.
float4 cubicW(float t) {
  const float A = -0.75;
  float t1 = t + 1.0, t2 = t, t3 = 1.0 - t, t4 = 2.0 - t;
  return float4(((A * t1 - 5.0 * A) * t1 + 8.0 * A) * t1 - 4.0 * A,
                ((A + 2.0) * t2 - (A + 3.0)) * t2 * t2 + 1.0,
                ((A + 2.0) * t3 - (A + 3.0)) * t3 * t3 + 1.0,
                ((A * t4 - 5.0 * A) * t4 + 8.0 * A) * t4 - 4.0 * A);
}

[numthreads(16, 8, 1)]
void warpHist(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.OW || id.y >= p.OH) return;
  float3 q = float3(id.x + 0.5, id.y + 0.5, 1.0);
  float3 h = float3(p.hm[0] * q.x + p.hm[1] * q.y + p.hm[2], p.hm[3] * q.x + p.hm[4] * q.y + p.hm[5],
                    p.hm[6] * q.x + p.hm[7] * q.y + p.hm[8]);
  float2 s = h.xy / h.z;
  uint inb = (s.x >= 0.0 && s.y >= 0.0 && s.x <= float(p.OW) && s.y <= float(p.OH)) ? 1u : 0u;
  float2 u = s - 0.5;
  float2 f = floor(u);
  float4 wx = cubicW(u.x - f.x), wy = cubicW(u.y - f.y);
  int ix = int(f.x) - 1, iy = int(f.y) - 1;
  float3 acc = 0.0;
  [unroll] for (int j = 0; j < 4; j++) {
    uint row = uint(clamp(iy + j, 0, int(p.OH) - 1)) * p.OW;
    float3 r = 0.0;
    [unroll] for (int k = 0; k < 4; k++) r += wx[k] * unpackHist(histR[row + uint(clamp(ix + k, 0, int(p.OW) - 1))]);
    acc += wy[j] * r;
  }
  histWarp[id.y * p.OW + id.x] = packHist(acc) | (inb << 30);
}

// MFSR: the projective map at offset o of mfsrP (pre-normalized to past UV [0, 1], invalid mapped to 1e6) applied to
// raw pixel index q -> past UV, in-bounds flag
float2 mfsrMap(uint o, float2 q, out float inb) {
  float3 h = float3(mfsrP[o] * q.x + mfsrP[o + 1] * q.y + mfsrP[o + 2], mfsrP[o + 3] * q.x + mfsrP[o + 4] * q.y + mfsrP[o + 5],
                    mfsrP[o + 6] * q.x + mfsrP[o + 7] * q.y + mfsrP[o + 8]);
  float iz = (abs(h.z) < 1e-6) ? 1.0 : rcp(h.z);
  float2 s = h.xy * iz;
  inb = (s.x >= 0.0 && s.y >= 0.0 && s.x <= 1.0 && s.y <= 1.0) ? 1.0 : 0.0;
  return s;
}

float3 loadRawPx(uint2 xy) {
  if (IN_IMG != 0) return inImg.Load(int3(xy, 0)).rgb;
  uint v = inRGBA.Load((xy.y * p.W + xy.x) * 4);
  float3 c = float3(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u) / 255.0;
  return (BGRA != 0) ? c.zyx : c;
}

// Shared 3x3 AA helpers (used by both load IN_AA and filterRcas LOCAL_AA).
half smoothH(half a, half b, half x) {
  half t = saturate((x - a) / (b - a + 1e-4h));
  return t * t * (3.0h - 2.0h * t);
}

half2 cmaaEdge0(half3 o, half3 cW, half3 cN, half3 cE, half3 cS) {
  half dL = max(abs(o.r - cW.r), max(abs(o.g - cW.g), abs(o.b - cW.b)));
  half dT = max(abs(o.r - cN.r), max(abs(o.g - cN.g), abs(o.b - cN.b)));
  half dR = max(abs(o.r - cE.r), max(abs(o.g - cE.g), abs(o.b - cE.b)));
  half dB = max(abs(o.r - cS.r), max(abs(o.g - cS.g), abs(o.b - cS.b)));
  half mx = max(max(dL, dT), max(dR, dB));
  half eL0 = smoothH(0.084h, 0.156h, dL) * smoothH(0.4h, 0.6h, dL / (mx * 0.5h + 1e-4h));
  half eT0 = smoothH(0.084h, 0.156h, dT) * smoothH(0.4h, 0.6h, dT / (mx * 0.5h + 1e-4h));
  return half2(eL0, eT0);
}

half3 applyFxaa3x3(half3 o, half3 cN, half3 cS, half3 cW, half3 cE,
                   half lM, half lN, half lS, half lW, half lE,
                   half lNW, half lNE, half lSW, half lSE) {
  half rMax = max(lM, max(max(lN, lS), max(lW, lE)));
  half rMin = min(lM, min(min(lN, lS), min(lW, lE)));
  half lRange = rMax - rMin;
  half th = max(0.0833h, rMax * 0.250h);
  half eGate = smoothH(th * 0.75h, th * 1.25h, lRange);
  if (eGate <= 0.0h) return o;
  half lAvg = (2.0h * (lN + lS + lW + lE) + (lNW + lNE + lSW + lSE)) * (1.0h / 12.0h);
  half subA = saturate(abs(lAvg - lM) / (lRange + 1e-4h));
  half subB = (-2.0h * subA + 3.0h) * (subA * subA);
  half subOff = subB * subB * 0.50h;
  half eH = abs(-2.0h*lW + lNW + lSW) + 2.0h*abs(-2.0h*lM + lN + lS) + abs(-2.0h*lE + lNE + lSE);
  half eV = abs(-2.0h*lN + lNW + lNE) + 2.0h*abs(-2.0h*lM + lW + lE) + abs(-2.0h*lS + lSW + lSE);
  bool horz = eH >= eV;
  half l1 = horz ? lN : lW, l2 = horz ? lS : lE;
  half g1 = abs(l1 - lM), g2 = abs(l2 - lM);
  bool is1 = g1 >= g2;
  half gs = 0.25h * max(g1, g2);
  half lAvgLoc = 0.5h * (lM + (is1 ? l1 : l2));
  half lt1 = horz ? lW : lN, lt2 = horz ? lE : lS;
  half ld1 = horz ? (is1 ? lNW : lSW) : (is1 ? lNW : lNE);
  half ld2 = horz ? (is1 ? lNE : lSE) : (is1 ? lSW : lSE);
  half dn = 0.5h * (lt1 + ld1) - lAvgLoc;
  half dp = 0.5h * (lt2 + ld2) - lAvgLoc;
  bool hn = abs(dn) >= gs && ((lM < lAvgLoc) != (dn < 0.0h));
  bool hp = abs(dp) >= gs && ((lM < lAvgLoc) != (dp < 0.0h));
  half spOff = (hn || hp) ? ((hn && hp) ? 0.167h : 0.25h) : 0.0h;
  half off = max(spOff, subOff) * eGate;
  half3 cStep = horz ? (is1 ? cN : cS) : (is1 ? cW : cE);
  return lerp(o, cStep, off);
}

#define IN_TW 18u
#define IN_TH 10u
groupshared half4 gIn[IN_TW * IN_TH];
groupshared half2 gInE[IN_TW * IN_TH];

float3 loadRawClamped(int2 xy) {
  return loadRawPx(uint2(clamp(xy.x, 0, int(p.W) - 1), clamp(xy.y, 0, int(p.H) - 1)));
}

float3 sampleInBilin(float2 px) {
  if (IN_IMG != 0) {
    float2 uv = (px + 0.5) / float2(p.W, p.H);
    return inImg.SampleLevel(linSamp, uv, 0).rgb;
  }
  float2 f = floor(px);
  float2 t = px - f;
  int2 i0 = int2(f);
  float3 c00 = loadRawClamped(i0);
  float3 c10 = loadRawClamped(i0 + int2(1, 0));
  float3 c01 = loadRawClamped(i0 + int2(0, 1));
  float3 c11 = loadRawClamped(i0 + int2(1, 1));
  return lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
}

float fxaaLuma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

float3 applyFxaa311(uint2 xy, float edgeThresh, float edgeThreshMin, float subpix) {
  int2 ip = int2(xy);
  float3 cM = loadRawPx(xy);
  float lM = fxaaLuma(cM);
  float lN = fxaaLuma(loadRawClamped(ip + int2(0, -1)));
  float lS = fxaaLuma(loadRawClamped(ip + int2(0,  1)));
  float lW = fxaaLuma(loadRawClamped(ip + int2(-1, 0)));
  float lE = fxaaLuma(loadRawClamped(ip + int2( 1, 0)));
  float rMax = max(lM, max(max(lN, lS), max(lW, lE)));
  float rMin = min(lM, min(min(lN, lS), min(lW, lE)));
  float lRange = rMax - rMin;
  float thresh = max(edgeThreshMin, rMax * edgeThresh);
  if (lRange < thresh) return cM;

  float lNW = fxaaLuma(loadRawClamped(ip + int2(-1, -1)));
  float lNE = fxaaLuma(loadRawClamped(ip + int2( 1, -1)));
  float lSW = fxaaLuma(loadRawClamped(ip + int2(-1,  1)));
  float lSE = fxaaLuma(loadRawClamped(ip + int2( 1,  1)));

  float lAvg = (2.0 * (lN + lS + lW + lE) + (lNW + lNE + lSW + lSE)) * (1.0 / 12.0);
  float spA = saturate(abs(lAvg - lM) / (lRange + 1e-6));
  float spB = (-2.0 * spA + 3.0) * (spA * spA);
  float spOff = (spB * spB) * subpix;

  float eH = abs(-2.0 * lW + lNW + lSW) + 2.0 * abs(-2.0 * lM + lN + lS) + abs(-2.0 * lE + lNE + lSE);
  float eV = abs(-2.0 * lN + lNW + lNE) + 2.0 * abs(-2.0 * lM + lW + lE) + abs(-2.0 * lS + lSW + lSE);
  bool isHorz = (eH >= eV);

  float l1 = isHorz ? lN : lW;
  float l2 = isHorz ? lS : lE;
  float g1 = abs(l1 - lM);
  float g2 = abs(l2 - lM);
  bool is1Steep = (g1 >= g2);
  float gradScaled = 0.25 * max(g1, g2);
  float stepSign = is1Steep ? -1.0 : 1.0;
  float lLocalAvg = 0.5 * (lM + (is1Steep ? l1 : l2));

  float2 nrm = isHorz ? float2(0.0, stepSign) : float2(stepSign, 0.0);
  float2 tan = isHorz ? float2(1.0, 0.0) : float2(0.0, 1.0);
  float2 p0 = float2(xy) + nrm * 0.5;

  static const float dists[9]  = { 1.0, 2.0, 3.5, 5.5, 8.5, 12.5, 17.5, 24.0, 32.0 };
  static const float widths[9] = { 1.0, 1.0, 1.5, 2.0, 3.0,  4.0,  5.0,  6.5,  8.0 };
  float dstN = 0.0, dstP = 0.0, dltN = 0.0, dltP = 0.0;
  [unroll] for (int i = 0; i < 9; i++) {
    dstN += widths[i];
    dltN = fxaaLuma(sampleInBilin(p0 - tan * dists[i])) - lLocalAvg;
    if (abs(dltN) >= gradScaled) break;
  }
  [unroll] for (int j = 0; j < 9; j++) {
    dstP += widths[j];
    dltP = fxaaLuma(sampleInBilin(p0 + tan * dists[j])) - lLocalAvg;
    if (abs(dltP) >= gradScaled) break;
  }

  bool isN = (dstN < dstP);
  float dstSpan = dstN + dstP + 1e-6;
  float dstMin = min(dstN, dstP);
  float dltMin = isN ? dltN : dltP;
  bool goodSpan = ((lM < lLocalAvg) != (dltMin < 0.0));
  float pxOff = goodSpan ? saturate(0.5 - dstMin / dstSpan) : 0.0;
  float finalOff = max(pxOff, spOff);
  return sampleInBilin(float2(xy) + nrm * finalOff);
}

// IN_AA == 6 (tan_fxaa): FXAA 3.11 span/subpix offsets steered along structure-tensor continuous normal
// on coherence-gated edges. 20x12 luma LDS tile (2 px halo for 5x5 Sobel-tensor support), 480 B, no RGB
// intermediate buffer. Matches Youtube_MLSR/tools/eval/aa_tan_fxaa.py tan_fxaa().
groupshared half gAaLum[20 * 12];

half aaTileL(int ix, int iy) { return gAaLum[uint(iy) * 20u + uint(ix)]; }

void aaSobelAt(int x, int y, out half gx, out half gy) {
  half tl = aaTileL(x - 1, y - 1), t = aaTileL(x, y - 1), tr = aaTileL(x + 1, y - 1);
  half l = aaTileL(x - 1, y), r = aaTileL(x + 1, y);
  half bl = aaTileL(x - 1, y + 1), b = aaTileL(x, y + 1), br = aaTileL(x + 1, y + 1);
  gx = ((tr + 2.0h * r + br) - (tl + 2.0h * l + bl)) * 0.125h;
  gy = ((bl + 2.0h * b + br) - (tl + 2.0h * t + tr)) * 0.125h;
}

half3 applyTanFxaa(uint2 xy, uint2 lt) {
  int cx = int(lt.x) + 2, cy = int(lt.y) + 2;
  half lM = aaTileL(cx, cy);
  half lN = aaTileL(cx, cy - 1), lS = aaTileL(cx, cy + 1), lW = aaTileL(cx - 1, cy), lE = aaTileL(cx + 1, cy);
  half lNW = aaTileL(cx - 1, cy - 1), lNE = aaTileL(cx + 1, cy - 1), lSW = aaTileL(cx - 1, cy + 1), lSE = aaTileL(cx + 1, cy + 1);
  half rMax = max(lM, max(max(lN, lS), max(lW, lE)));
  half rMin = min(lM, min(min(lN, lS), min(lW, lE)));
  half lRange = rMax - rMin;
  // Flat pixels always fail actStd (>=0.0833) and have softGate==0 (<=0.03): skip 5x5 structure tensor.
  if (lRange <= 0.03h) return half3(loadRawPx(xy));

  half lAvg = (2.0h * (lN + lS + lW + lE) + (lNW + lNE + lSW + lSE)) * (1.0h / 12.0h);
  float spA = saturate(float(abs(lAvg - lM)) / (float(lRange) + 1e-6));
  float spB = (-2.0 * spA + 3.0) * (spA * spA);
  half spBase = half(spB * spB);

  half eH = abs(-2.0h * lW + lNW + lSW) + 2.0h * abs(-2.0h * lM + lN + lS) + abs(-2.0h * lE + lNE + lSE);
  half eV = abs(-2.0h * lN + lNW + lNE) + 2.0h * abs(-2.0h * lM + lW + lE) + abs(-2.0h * lS + lSW + lSE);
  bool isHorz = (eH >= eV);
  half l1 = isHorz ? lN : lW, l2 = isHorz ? lS : lE;
  half g1 = abs(l1 - lM), g2 = abs(l2 - lM);
  bool is1Steep = (g1 >= g2);
  half gradScaled = 0.25h * max(g1, g2);
  half stepSign = is1Steep ? -1.0h : 1.0h;
  half steepL = is1Steep ? l1 : l2;
  half lLocalAvg = 0.5h * (lM + steepL);

  // structure tensor from 3x3 box of 3x3 Sobel (5x5 support), pure LDS reads
  half sGx = 0.0h, sGy = 0.0h, sJxx = 0.0h, sJyy = 0.0h, sJxy = 0.0h;
  [unroll] for (int dy = -1; dy <= 1; dy++) {
    [unroll] for (int dx = -1; dx <= 1; dx++) {
      half gx, gy;
      aaSobelAt(cx + dx, cy + dy, gx, gy);
      sGx += gx; sGy += gy;
      sJxx += gx * gx; sJyy += gy * gy; sJxy += gx * gy;
    }
  }
  half nMx = sGx * (1.0h / 9.0h), nMy = sGy * (1.0h / 9.0h);
  half Jxx = sJxx * (1.0h / 9.0h), Jyy = sJyy * (1.0h / 9.0h), Jxy = sJxy * (1.0h / 9.0h);
  half coh = sqrt((Jxx - Jyy) * (Jxx - Jyy) + 4.0h * Jxy * Jxy) / (Jxx + Jyy + 1e-4h);
  float gn = sqrt(float(nMx) * float(nMx) + float(nMy) * float(nMy) + 1e-4);
  float cnx = float(nMx) / gn, cny = float(nMy) / gn;
  float nx = isHorz ? 0.0 : float(stepSign), ny = isHorz ? float(stepSign) : 0.0;
  float sgn = (cnx * nx + cny * ny >= 0.0) ? 1.0 : -1.0;
  float2 sn = float2(cnx * sgn, cny * sgn);

  bool actStd = lRange >= max(0.0833h, rMax * 0.166h);
  float tS = saturate((float(lRange) - 0.03) / 0.07);
  half softGate = half(tS * tS * (3.0 - 2.0 * tS));
  float tC = saturate((float(coh) - 0.25) / 0.35);
  half cohW = half(tC * tC * (3.0 - 2.0 * tC));

  half3 cM = half3(loadRawPx(xy));
  if (!actStd && (softGate <= 0.0h || cohW <= 0.0h)) return cM;

  // FXAA tangent span search for pxOff (threshold independent)
  float stepS = float(stepSign);
  float2 tanV = isHorz ? float2(1.0, 0.0) : float2(0.0, 1.0);
  float2 nrm = isHorz ? float2(0.0, stepS) : float2(stepS, 0.0);
  float2 p0 = float2(xy) + nrm * 0.5;
  static const half dists[9]  = { 1.0h, 2.0h, 3.5h, 5.5h, 8.5h, 12.5h, 17.5h, 24.0h, 32.0h };
  static const half widths[9] = { 1.0h, 1.0h, 1.5h, 2.0h, 3.0h,  4.0h,  5.0h,  6.5h,  8.0h };
  half dstN = 0.0h, dstP = 0.0h, dltN = 0.0h, dltP = 0.0h;
  [unroll] for (int i = 0; i < 9; i++) {
    dstN += widths[i];
    dltN = half(fxaaLuma(sampleInBilin(p0 - tanV * float(dists[i])))) - lLocalAvg;
    if (abs(dltN) >= gradScaled) break;
  }
  [unroll] for (int j = 0; j < 9; j++) {
    dstP += widths[j];
    dltP = half(fxaaLuma(sampleInBilin(p0 + tanV * float(dists[j])))) - lLocalAvg;
    if (abs(dltP) >= gradScaled) break;
  }
  bool isN = (dstN < dstP);
  float dstSpan = float(dstN) + float(dstP) + 1e-6;
  float dstMin = float(min(dstN, dstP));
  half dltMin = isN ? dltN : dltP;
  bool goodSpan = ((lM < lLocalAvg) != (dltMin < 0.0h));
  half pxOff = goodSpan ? half(saturate(0.5 - dstMin / dstSpan)) : 0.0h;

  half offStd = max(pxOff, 0.75h * spBase);
  half offU = max(pxOff, 0.85h * spBase);
  half off = actStd ? offStd : offU;

  half3 steepRgb = half3(loadRawClamped(int2(xy) + int2(nrm)));
  half3 cSteer = half3(sampleInBilin(float2(xy) + sn * float(off)));

  half wIn = 0.85h * cohW;
  half wOut = cohW * 0.85h * 0.8h * softGate;
  if (actStd) {
    half3 cStd = lerp(cM, steepRgb, offStd);
    return lerp(cStd, cSteer, wIn);
  }
  return lerp(cM, cSteer, wOut);
}

[numthreads(16, 8, 1)]
void load(uint3 id : SV_DispatchThreadID, uint3 lt : SV_GroupThreadID, uint3 gid : SV_GroupID) {
  float3 c;
  if (IN_AA == 0) {
    if (id.x >= p.W || id.y >= p.H) return;
    c = loadRawPx(id.xy);
  } else if (IN_AA == 6) {
    uint tid6 = lt.y * 16u + lt.x;
    for (uint k6 = tid6; k6 < 240u; k6 += 128u) {
      uint ty6 = k6 / 20u, tx6 = k6 % 20u;
      int ix6 = clamp(int(gid.x) * 16 + int(tx6) - 2, 0, int(p.W) - 1);
      int iy6 = clamp(int(gid.y) * 8  + int(ty6) - 2, 0, int(p.H) - 1);
      half3 rgb6 = half3(loadRawPx(uint2(ix6, iy6)));
      gAaLum[k6] = dot(rgb6, half3(0.299h, 0.587h, 0.114h));
    }
    GroupMemoryBarrierWithGroupSync();  // uniform across the workgroup; returns happen only after it
    if (id.x >= p.W || id.y >= p.H) return;
    c = float3(applyTanFxaa(id.xy, lt.xy));
  } else if (IN_AA >= 3) {
    if (id.x >= p.W || id.y >= p.H) return;
    c = (IN_AA == 3) ? applyFxaa311(id.xy, 0.250, 0.0833, 0.50)
      : (IN_AA == 4) ? applyFxaa311(id.xy, 0.166, 0.0833, 0.75)
                     : applyFxaa311(id.xy, 0.063, 0.0312, 1.00);
  } else {
    uint tid = lt.y * 16u + lt.x;
    for (uint k = tid; k < IN_TW * IN_TH; k += 128u) {
      uint ty = k / IN_TW, tx = k % IN_TW;
      int ix = clamp(int(gid.x) * 16 + int(tx) - 1, 0, int(p.W) - 1);
      int iy = clamp(int(gid.y) * 8  + int(ty) - 1, 0, int(p.H) - 1);
      half3 rgb = half3(loadRawPx(uint2(ix, iy)));
      gIn[k] = half4(rgb, dot(rgb, half3(0.299h, 0.587h, 0.114h)));
    }
    GroupMemoryBarrierWithGroupSync();
    if (IN_AA == 1) {
      for (uint k = tid; k < IN_TW * IN_TH; k += 128u) {
        uint ty = k / IN_TW, tx = k % IN_TW;
        half3 o0 = gIn[k].rgb;
        half3 cW = gIn[ty * IN_TW + (tx > 0u ? tx - 1u : 0u)].rgb;
        half3 cE = gIn[ty * IN_TW + (tx + 1u < IN_TW ? tx + 1u : IN_TW - 1u)].rgb;
        half3 cN = gIn[(ty > 0u ? ty - 1u : 0u) * IN_TW + tx].rgb;
        half3 cS = gIn[(ty + 1u < IN_TH ? ty + 1u : IN_TH - 1u) * IN_TW + tx].rgb;
        gInE[k] = cmaaEdge0(o0, cW, cN, cE, cS);
      }
      GroupMemoryBarrierWithGroupSync();
    }
    if (id.x >= p.W || id.y >= p.H) return;
    uint lx = lt.x + 1u, ly = lt.y + 1u;
    uint c0 = ly * IN_TW + lx;
    half3 o = gIn[c0].rgb;
    if (IN_AA == 1) {
      half3 cW = gIn[c0 - 1u].rgb, cE = gIn[c0 + 1u].rgb, cN = gIn[c0 - IN_TW].rgb, cS = gIn[c0 + IN_TW].rgb;
      half eL = gInE[c0].x, eT = gInE[c0].y;
      half eL_u = gInE[c0 - IN_TW].x, eL_ur = gInE[c0 - IN_TW + 1u].x, eL_dr = gInE[c0 + 1u].x;
      half eT_d = gInE[c0 + IN_TW].y, eL_d = gInE[c0 + IN_TW].x, eL_dr2 = gInE[c0 + IN_TW + 1u].x;
      half eT_d2 = gInE[(ly + 2u < IN_TH ? ly + 2u : IN_TH - 1u) * IN_TW + lx].y;
      half zH = max(min(eL_u, eL_dr), min(eL, eL_ur));
      half wT = eT * (1.0h - 0.85h * eT_d) * 0.25h * max(zH, 0.5h * max(eL, eL_dr));
      half zHd = max(min(eL, eL_dr2), min(eL_d, eL_dr));
      half wB = eT_d * (1.0h - 0.85h * eT_d2) * 0.25h * max(zHd, 0.5h * max(eL_d, eL_dr2));
      half eT_l = gInE[c0 - 1u].y, eT_ld = gInE[c0 + IN_TW - 1u].y, eT_rd = gInE[c0 + IN_TW].y;
      half eL_r = gInE[c0 + 1u].x, eT_r = gInE[c0 + 1u].y, eT_rd2 = gInE[c0 + IN_TW + 1u].y;
      half eL_r2 = gInE[ly * IN_TW + (lx + 2u < IN_TW ? lx + 2u : IN_TW - 1u)].x;
      half zV = max(min(eT_l, eT_rd), min(eT, eT_ld));
      half wL = eL * (1.0h - 0.85h * eL_r) * 0.25h * max(zV, 0.5h * max(eT, eT_rd));
      half zVr = max(min(eT, eT_rd2), min(eT_r, eT_rd));
      half wR = eL_r * (1.0h - 0.85h * eL_r2) * 0.25h * max(zVr, 0.5h * max(eT_r, eT_rd2));
      half wH = max(wT, wB), wV = max(wL, wR);
      if (wH >= wV) { o = lerp(o, (wT >= wB) ? cN : cS, min(wH, 0.40h)); }
      else { o = lerp(o, (wL >= wR) ? cW : cE, min(wV, 0.40h)); }
    } else {
      o = applyFxaa3x3(o, gIn[c0 - IN_TW].rgb, gIn[c0 + IN_TW].rgb, gIn[c0 - 1u].rgb, gIn[c0 + 1u].rgb,
                       gIn[c0].a, gIn[c0 - IN_TW].a, gIn[c0 + IN_TW].a, gIn[c0 - 1u].a, gIn[c0 + 1u].a,
                       gIn[c0 - IN_TW - 1u].a, gIn[c0 - IN_TW + 1u].a, gIn[c0 + IN_TW - 1u].a, gIn[c0 + IN_TW + 1u].a);
    }
    c = float3(o);
  }
  if (MFSR_K > 0) {
    uint layer = uint(mfsrP[0]);
    ringW[uint3(id.xy, layer)] = float4(c, 1.0);
    lumW[uint3(id.xy, layer)] = dot(c, LW);  // the entry's differences read only luma: 2 B / px instead of 4
  } else {
    img[id.y * p.W + id.x] = half4(float4(c, dot(c, LW)));
  }
}



float tapc(uint o, float s, uint n, float j, out uint i0, out uint i1) {
  float c = (float(o) + 0.5) * s - 0.5 + j;
  float fl = floor(c);
  i0 = uint(clamp(int(fl), 0, int(n) - 1));
  i1 = uint(clamp(int(fl) + 1, 0, int(n) - 1));
  return c - fl;
}

float baseLuma(uint ox, uint oy) {
  uint x0, x1, y0, y1;
  float fx = tapc(ox, p.sx, p.W, p.jx, x0, x1);
  float fy = tapc(oy, p.sy, p.H, p.jy, y0, y1);
  float a = lerp(float(img[y0 * p.W + x0].w), float(img[y0 * p.W + x1].w), fx);
  float b = lerp(float(img[y1 * p.W + x0].w), float(img[y1 * p.W + x1].w), fx);
  return lerp(a, b, fy);
}

// per input pixel (taa): adaptive_avg_pool2d of (luma(history) - luma(bilinear base)) over its display pixels.
// A 16 x 16 tile of input pixels first computes the difference of every display pixel it covers once into groupshared
// (neighbouring pools overlap), then pools from there; scales past DS (> 3x) pool directly.
#define DT 16
#define DS 51  // (DT * 3 + 3): the display span of DT input pixels up to a 3x scale
groupshared half gD[DS * DS];
uint lo(uint i, uint O, uint I) { return (i * O) / I; }
uint hi(uint i, uint O, uint I) { return ((i + 1) * O + I - 1) / I; }

half baseLumaH(uint ox, uint oy, float2 invO, float2 jitUv) {
  if (NO_LOAD != 0) {
    float2 uv = (float2(ox, oy) + 0.5) * invO + jitUv;
    return dot(half3(inImg.SampleLevel(linSamp, uv, 0).rgb), half3(0.2126h, 0.7152h, 0.0722h));
  }
  uint x0, x1, y0, y1;
  half fx = half(tapc(ox, p.sx, p.W, p.jx, x0, x1));
  half fy = half(tapc(oy, p.sy, p.H, p.jy, y0, y1));
  uint r0 = y0 * p.W, r1 = y1 * p.W;
  half a = lerp(img[r0 + x0].w, img[r0 + x1].w, fx);
  half b = lerp(img[r1 + x0].w, img[r1 + x1].w, fx);
  return lerp(a, b, fy);
}

[numthreads(DT, DT, 1)]
void diff(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID) {
  uint tx0 = gid.x * DT, ty0 = gid.y * DT;
  uint ox0 = lo(tx0, p.OW, p.W), ox1 = hi(min(tx0 + DT, p.W) - 1, p.OW, p.W);
  uint oy0 = lo(ty0, p.OH, p.H), oy1 = hi(min(ty0 + DT, p.H) - 1, p.OH, p.H);
  uint sw = ox1 - ox0, shh = oy1 - oy0;
  bool tiled = sw <= DS && shh <= DS;
  const half3 LWh = half3(0.2126h, 0.7152h, 0.0722h) * half(1.0 / 1023.0);
  const float2 invO = float2(rcp(float(p.OW)), rcp(float(p.OH)));
  const float2 jitUv = float2(p.jx / float(p.W), p.jy / float(p.H));
  if (tiled) {
    for (uint dy = lt.y; dy < shh; dy += DT) {
      uint y = oy0 + dy, hRow = y * p.OW, dRow = dy * sw;
      for (uint dx = lt.x; dx < sw; dx += DT) {
        uint x = ox0 + dx;
        half m;
        uint hv = histAt(hRow + x, m);
        half3 hc = half3(half(hv & 1023u), half((hv >> 10) & 1023u), half((hv >> 20) & 1023u));
        gD[dRow + dx] = (dot(hc, LWh) - baseLumaH(x, y, invO, jitUv)) * m;
      }
    }
  }
  GroupMemoryBarrierWithGroupSync();
  if (id.x >= p.W || id.y >= p.H) return;
  uint x0 = lo(id.x, p.OW, p.W), x1 = hi(id.x, p.OW, p.W);
  uint y0 = lo(id.y, p.OH, p.H), y1 = hi(id.y, p.OH, p.H);
  half s = 0.0h;
  if (tiled) {
    uint yBase = (y0 - oy0) * sw;
    for (uint y = y0; y < y1; y++, yBase += sw)
      for (uint x = x0; x < x1; x++) s += gD[yBase + x - ox0];
  } else {
    for (uint y = y0; y < y1; y++)
      for (uint x = x0; x < x1; x++)
      {
        half m;
        uint hv = histAt(y * p.OW + x, m);
        s += (dot(half3(unpackHist(hv)), half3(0.2126h, 0.7152h, 0.0722h)) - baseLumaH(x, y, invO, jitUv)) * m;
      }
  }
  diffB[id.y * p.W + id.x] = s / half((x1 - x0) * (y1 - y0));
}

#ifndef HALF_PACKED
void storeAct(uint idx, inout float acc[F4]) {
  [unroll] for (uint c = 0; c < F4; c++) {
    float a = wts[p.aOff + c], x = acc[c];
    xout[idx + c] = half(x >= 0.0 ? x : a * x);
  }
}

// per cell: 1x1 on the cell's input values (pixel_unshuffle order: channel c * 16 + dy * 4 + dx; taa: 48 + dy * 4 + dx
// the history differences)
[numthreads(8, 8, 1)]
void entry(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  float acc[F4];
  [unroll] for (uint c = 0; c < F4; c++) acc[c] = wts[p.bOff + c];
  bool hd = TAA != 0 && p.histOn != 0;
  for (uint dy = 0; dy < 4; dy++) {
    uint iy = min(4 * id.y + dy, p.H - 1);
    for (uint dx = 0; dx < 4; dx++) {
      uint i = iy * p.W + min(4 * id.x + dx, p.W - 1);
      float4 v = float4(img[i]);
      float vals[4] = { v.x, v.y, v.z, hd ? float(diffB[i]) : 0.0 };
      uint nIn = hd ? 4 : 3;
      for (uint ch = 0; ch < nIn; ch++) {
        uint wr = p.wOff + (ch * 16 + dy * 4 + dx) * F4;
        [unroll] for (uint c = 0; c < F4; c++) acc[c] += wts[wr + c] * vals[ch];
      }
    }
  }
  storeAct(((id.y + 1) * p.pw + id.x + 1) * F4, acc);
}

// per cell: 3x3 (zero padding = the border) + PReLU, scalar (the reference for botCM)
[numthreads(8, 8, 1)]
void bot(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  float acc[F4];
  [unroll] for (uint c = 0; c < F4; c++) acc[c] = wts[p.bOff + c];
  for (uint ky = 0; ky < 3; ky++) {
    for (uint kx = 0; kx < 3; kx++) {
      uint ib = ((id.y + ky) * p.pw + id.x + kx) * F4;
      uint wb = p.wOff + (ky * 3 + kx) * F4 * F4;
      for (uint ci = 0; ci < F4; ci++) {
        float v = float(xin[ib + ci]);
        [unroll] for (uint co = 0; co < F4; co++) acc[co] += wts[wb + ci * F4 + co] * v;
      }
    }
  }
  storeAct(((id.y + 1) * p.pw + id.x + 1) * F4, acc);
}

// ---- cooperative matrix 3x3: one subgroup = 16 cells of a row x 16 output channels
typedef vk::khr::CooperativeMatrixA<half, vk::ScopeSubgroup, 16, 16> MatA;
typedef vk::khr::CooperativeMatrixB<half, vk::ScopeSubgroup, 16, 16> MatB;
typedef vk::khr::CooperativeMatrixAccumulator<float, vk::ScopeSubgroup, 16, 16> MatC;
typedef vk::khr::CooperativeMatrixAccumulator<half, vk::ScopeSubgroup, 16, 16> MatCh;
static const vk::CooperativeMatrixLayout RowMajor = vk::CooperativeMatrixLayoutRowMajorKHR;
static const vk::CooperativeMatrixLayout ColMajor = vk::CooperativeMatrixLayoutColumnMajorKHR;

// f16 x f16 -> f32 (the wrapper's cooperativeMatrixMultiplyAdd wants one component type)
MatC mma(MatA a, MatB b, MatC c) {
  MatC r;
  r._matrix = __builtin_spv_CooperativeMatrixMulAddKHR<MatC::SpirvMatrixType>(
      a._matrix, b._matrix, c._matrix, vk::CooperativeMatrixOperandsMaskNone);
  return r;
}

MatCh mmah(MatA a, MatB b, MatCh c) {
  MatCh r;
  r._matrix = __builtin_spv_CooperativeMatrixMulAddKHR<MatCh::SpirvMatrixType>(
      a._matrix, b._matrix, c._matrix, vk::CooperativeMatrixOperandsMaskNone);
  return r;
}

#ifndef BOT_ACC_F16
#define BOT_ACC_F16 0
#endif

#ifndef BOT_ROWS
#define BOT_ROWS 4
#endif
#ifndef BOT_SLIDE
#define BOT_SLIDE 1
#endif

// ---- cooperative matrix entry: one subgroup = 16 cells of a row x 16 outputs (4 x 16x16x16 WMMA)
groupshared half gER[16 * 16];
groupshared half gEG[16 * 16];
groupshared half gEB[16 * 16];
groupshared half gED[16 * 16];  // TAA diff or MFSR past luma diff (reused per k)

#define NB (F4 / 16)  // 16-channel blocks of a feature map

// Q8: the 16 x 16 block (16 cells x 16 channels, float, row major) in gQ -> int8 bytes into xoutQ (cells < valid only;
// the rest stays 0 = padding). 32 threads: 8 channels each.
groupshared float gQ[16 * 16];
void storeQ8Block(uint gi, uint cellBase, uint valid, uint cOff) {
  uint cell = gi >> 1u, c0 = (gi & 1u) * 8u;
  if (cell >= valid) return;
  uint v[2];
  [unroll] for (uint k = 0; k < 2; k++) {
    uint w = 0;
    [unroll] for (uint j = 0; j < 4; j++) {
      int q = int(gQ[cell * 16u + c0 + k * 4u + j]);
      w |= (uint(q) & 255u) << (8u * j);
    }
    v[k] = w;
  }
  uint byteOff = (cellBase + cell) * F4 + cOff + c0;
  xoutQ[byteOff / 4u] = v[0];
  xoutQ[byteOff / 4u + 1u] = v[1];
}

[numthreads(32, 1, 1)]
void entryCM(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  uint x0 = gid.x * 16u, y = gid.y;
  bool hd = TAA != 0 && p.histOn != 0;
  uint cell = gi >> 1u;
  uint dyBase = (gi & 1u) * 2u;
  uint gx = x0 + cell;
  uint dst0 = cell * 16u + dyBase * 4u;
  uint valid = min(16u, p.qw - x0);
  if (MFSR_K > 0) {
    // Load RGB directly from inImg (direct IO) or ringR (current layer) into LDS; process past frames one at a time reusing gED.
    uint curLayer = uint(mfsrP[0]);
    half lc[8];
    [unroll] for (uint dy = 0; dy < 2; dy++) {
      uint iyy = min(4u * y + dyBase + dy, p.H - 1u);
      [unroll] for (uint dx = 0; dx < 4; dx++) {
        uint ixx = min(4u * gx + dx, p.W - 1u);
        half3 rgb = (IN_IMG != 0 && IN_AA == 0) ? half3(inImg.Load(int3(ixx, iyy, 0)).rgb)
                                  : half3(ringR.Load(int4(ixx, iyy, curLayer, 0)).rgb);
        uint d = dst0 + dy * 4u + dx;
        gER[d] = rgb.x;
        gEG[d] = rgb.y;
        gEB[d] = rgb.z;
        lc[dy * 4u + dx] = dot(rgb, half3(0.2126h, 0.7152h, 0.0722h));
      }
    }
    GroupMemoryBarrierWithGroupSync();
    MatA aR = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gER[0]), 16u);
    MatA aG = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gEG[0]), 16u);
    MatA aB = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gEB[0]), 16u);
    MatC acc[NB];
    [unroll] for (uint nb = 0; nb < NB; nb++) {
      acc[nb] = MatC::Load<RowMajor>(wts, p.bOff + nb * 16u, 0);
      acc[nb] = mma(aR, MatB::Load<ColMajor>(wtsH, p.wOff + 0u * F4 * 16u + nb * 256u, 16u), acc[nb]);
      acc[nb] = mma(aG, MatB::Load<ColMajor>(wtsH, p.wOff + 1u * F4 * 16u + nb * 256u, 16u), acc[nb]);
      acc[nb] = mma(aB, MatB::Load<ColMajor>(wtsH, p.wOff + 2u * F4 * 16u + nb * 256u, 16u), acc[nb]);
    }
    [loop] for (uint k = 0; k < MFSR_K; k++) {
      uint eo = 1u + 2u * MFSR_K + 9u * k;
      float e0 = mfsrP[eo], e1 = mfsrP[eo + 1u], e2 = mfsrP[eo + 2u];
      float e3 = mfsrP[eo + 3u], e4 = mfsrP[eo + 4u], e5 = mfsrP[eo + 5u];
      float e6 = mfsrP[eo + 6u], e7 = mfsrP[eo + 7u], e8 = mfsrP[eo + 8u];
      float layer = mfsrP[1u + k];
      [unroll] for (uint dy = 0; dy < 2; dy++) {
        uint iyy = min(4u * y + dyBase + dy, p.H - 1u);
        float fy = float(iyy);
        float r0 = e1 * fy + e2, r1 = e4 * fy + e5, r2 = e7 * fy + e8;
        [unroll] for (uint dx = 0; dx < 4; dx++) {
          uint ixx = min(4u * gx + dx, p.W - 1u);
          float fx = float(ixx);
          float hx = e0 * fx + r0, hy = e3 * fx + r1, hz = e6 * fx + r2;
          float iz = (abs(hz) < 1e-6) ? 1.0 : rcp(hz);
          float2 sp = float2(hx, hy) * iz;
          float inb = (sp.x >= 0.0 && sp.y >= 0.0 && sp.x <= 1.0 && sp.y <= 1.0) ? 1.0 : 0.0;
          float lk = lumR.SampleLevel(linSamp, float3(sp, layer), 0);
          gED[dst0 + dy * 4u + dx] = half((lk - float(lc[dy * 4u + dx])) * inb);
        }
      }
      GroupMemoryBarrierWithGroupSync();
      MatA aK = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gED[0]), 16u);
      [unroll] for (uint nb = 0; nb < NB; nb++)
        acc[nb] = mma(aK, MatB::Load<ColMajor>(wtsH, p.wOff + (3u + k) * F4 * 16u + nb * 256u, 16u), acc[nb]);
      GroupMemoryBarrierWithGroupSync();
    }
    uint n = MatC::GetLength();
    [unroll] for (uint nb = 0; nb < NB; nb++) {
      MatC al = MatC::Load<RowMajor>(wts, p.aOff + nb * 16u, 0);
      for (uint i = 0; i < n; i++) {
        float xv = acc[nb].Get(i);
        acc[nb].Set(xv >= 0.0 ? xv : al.Get(i) * xv, i);
      }
      if (valid < 16u) {
        MatC mk = MatC::Load<RowMajor>(rowMask, (16u - valid) * 16u, 16u);
        acc[nb] = acc[nb] * mk;
      }
      acc[nb].cast<half>().Store<RowMajor>(xout, ((y + 1u) * p.pw + x0 + 1u) * F4 + nb * 16u, F4);
    }
    return;
  }
  [unroll] for (uint dy = 0; dy < 2; dy++) {
    uint iyy = min(4u * y + dyBase + dy, p.H - 1u);
    uint iy = iyy * p.W;
    [unroll] for (uint dx = 0; dx < 4; dx++) {
      uint ixx = min(4u * gx + dx, p.W - 1u);
      uint idx = iy + ixx;
      half3 rgb = (NO_LOAD != 0) ? half3(inImg.Load(int3(ixx, iyy, 0)).rgb) : img[idx].rgb;
      uint d = dst0 + dy * 4u + dx;
      gER[d] = rgb.x;
      gEG[d] = rgb.y;
      gEB[d] = rgb.z;
      if (hd) gED[d] = diffB[idx];
    }
  }

  GroupMemoryBarrierWithGroupSync();
  MatA aR = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gER[0]), 16u);
  MatA aG = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gEG[0]), 16u);
  MatA aB = MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gEB[0]), 16u);
  // wtsH entry: [input group (r, g, b, diff)][out F4][in 16]; block nb of outputs at + nb * 256
  [unroll] for (uint nb = 0; nb < NB; nb++) {
    MatC acc = MatC::Load<RowMajor>(wts, p.bOff + nb * 16u, 0);
    acc = mma(aR, MatB::Load<ColMajor>(wtsH, p.wOff + 0u * F4 * 16u + nb * 256u, 16u), acc);
    acc = mma(aG, MatB::Load<ColMajor>(wtsH, p.wOff + 1u * F4 * 16u + nb * 256u, 16u), acc);
    acc = mma(aB, MatB::Load<ColMajor>(wtsH, p.wOff + 2u * F4 * 16u + nb * 256u, 16u), acc);
    if (hd) {
      acc = mma(MatA::Load<RowMajor>(vk::GetGroupSharedAddress(gED[0]), 16u),
                MatB::Load<ColMajor>(wtsH, p.wOff + 3u * F4 * 16u + nb * 256u, 16u), acc);
    }
    MatC al = MatC::Load<RowMajor>(wts, p.aOff + nb * 16u, 0);
    uint n = MatC::GetLength();
    if (Q8 != 0) {
      float inv = asfloat(p.pad1);  // 1 / scale of bot 0's input
      for (uint i = 0; i < n; i++) {
        float x = acc.Get(i);
        x = x >= 0.0 ? x : al.Get(i) * x;
        acc.Set(clamp(round(x * inv), -127.0, 127.0), i);
      }
      acc.Store<RowMajor>(vk::GetGroupSharedAddress(gQ[0]), 16u);
      GroupMemoryBarrierWithGroupSync();
      storeQ8Block(gi, (y + 1u) * p.pw + x0 + 1u, valid, nb * 16u);
      GroupMemoryBarrierWithGroupSync();
    } else {
      for (uint i = 0; i < n; i++) {
        float x = acc.Get(i);
        acc.Set(x >= 0.0 ? x : al.Get(i) * x, i);
      }
      if (valid < 16u) {
        MatC mk = MatC::Load<RowMajor>(rowMask, (16u - valid) * 16u, 16u);
        acc = acc * mk;
      }
      acc.cast<half>().Store<RowMajor>(xout, ((y + 1u) * p.pw + x0 + 1u) * F4 + nb * 16u, F4);
    }
  }
}

// ---- cooperative matrix head: one subgroup = 16 cells of a row x (S*S sets of 8 params), stored in 16-out blocks
// p.pad0 = headWH offset in wtsH (padded to 16-channel blocks, transposed [block][out16][in16]).
groupshared half gH[16 * 16];

[numthreads(32, 1, 1)]
void headCM(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  uint x0 = gid.x * 16u, y = gid.y;
  MatA a[NB];
  [unroll] for (uint kb = 0; kb < NB; kb++) a[kb] = MatA::Load<RowMajor>(xin, ((y + 1u) * p.pw + x0 + 1u) * F4 + kb * 16u, F4);
  uint ss = SUB * SUB;
  uint nBlk = (ss + 1u) >> 1u;  // 2 sub-cells (16 params) per block
  uint cell = gi >> 1u;
  uint slot = gi & 1u;
  if (MFSR_K > 0) {  // SUB 1, one block of 16 outputs = the cell's parameters 0..11 (+ 4 zero)
    MatC acc = MatC::Load<RowMajor>(wts, p.bOff, 0);
    [unroll] for (uint kb = 0; kb < NB; kb++)
      acc = mma(a[kb], MatB::Load<ColMajor>(wtsH, p.pad0 + kb * 16u, F4), acc);
    acc.cast<half>().Store<RowMajor>(vk::GetGroupSharedAddress(gH[0]), 16u);
    GroupMemoryBarrierWithGroupSync();
    if ((x0 + cell) < p.qw) {
      uint gx = x0 + cell;
      uint g = cell * 16u;
      if (slot == 0u) {
        prmW[uint3(gx, y, 0u)] = float4(gH[g], gH[g + 1u], gH[g + 2u], gH[g + 3u]);
        prmW[uint3(gx, y, 1u)] = float4(gH[g + 4u], gH[g + 5u], gH[g + 6u], gH[g + 7u]);
      } else {
        prmW[uint3(gx, y, 2u)] = float4(gH[g + 8u], gH[g + 9u], gH[g + 10u], gH[g + 11u]);
      }
    }
    return;
  }
  for (uint b = 0; b < nBlk; b++) {
    uint s = b * 2u + slot;
    MatC acc = MatC::Load<RowMajor>(wts, p.bOff + b * 16u, 0);
    // wtsH head: [block][out 16][in F4]
    [unroll] for (uint kb = 0; kb < NB; kb++)
      acc = mma(a[kb], MatB::Load<ColMajor>(wtsH, p.pad0 + b * 16u * F4 + kb * 16u, F4), acc);
    acc.cast<half>().Store<RowMajor>(vk::GetGroupSharedAddress(gH[0]), 16u);
    GroupMemoryBarrierWithGroupSync();
    if (s < ss && (x0 + cell) < p.qw) {
      uint gx = x0 + cell;
      uint fy = y * SUB + s / SUB, fx = gx * SUB + s % SUB;
      uint gOff = cell * 16u + slot * 8u;
      prmW[uint3(fx, fy, 0u)] = float4(gH[gOff], gH[gOff + 1u], gH[gOff + 2u], gH[gOff + 3u]);
      prmW[uint3(fx, fy, 1u)] = float4(gH[gOff + 4u], gH[gOff + 5u], gH[gOff + 6u], gH[gOff + 7u]);
    }
    GroupMemoryBarrierWithGroupSync();
  }
}

[numthreads(32, 1, 1)]
void botCM(uint3 gid : SV_GroupID) {
  uint x0 = gid.x * 16, y0 = gid.y * BOT_ROWS;
#if F4 != 16
  // generic width: NB x NB blocks of 16 x 16 per tap; weights [tap][out F4][in F4] (ColMajor B of block (kb, nb) at
  // + nb * 16 F4 + kb * 16, stride F4)
  bool edge = (x0 + 16u > p.qw);
  MatC mk;
  if (edge) mk = MatC::Load<RowMajor>(rowMask, (16u - (p.qw - x0)) * 16u, 16u);
  uint n = MatC::GetLength();
  for (uint r = 0; r < BOT_ROWS; r++) {
    uint y = y0 + r;
    if (y >= p.qh) break;
    MatC acc[NB];
    [unroll] for (uint nb = 0; nb < NB; nb++) acc[nb] = MatC::Load<RowMajor>(wts, p.bOff + nb * 16u, 0);
    [unroll] for (uint t = 0; t < 9; t++) {
      uint rb = (y + t / 3u) * p.pw + x0 + t % 3u;
      [unroll] for (uint kb = 0; kb < NB; kb++) {
        MatA a = MatA::Load<RowMajor>(xin, rb * F4 + kb * 16u, F4);
        [unroll] for (uint nb = 0; nb < NB; nb++)
          acc[nb] = mma(a, MatB::Load<ColMajor>(wtsH, p.wOff + t * F4 * F4 + nb * 16u * F4 + kb * 16u, F4), acc[nb]);
      }
    }
    [unroll] for (uint nb = 0; nb < NB; nb++) {
      MatC al = MatC::Load<RowMajor>(wts, p.aOff + nb * 16u, 0);
      for (uint i = 0; i < n; i++) {
        float x = acc[nb].Get(i);
        acc[nb].Set(x >= 0.0 ? x : al.Get(i) * x, i);
      }
      if (edge) acc[nb] = acc[nb] * mk;
      acc[nb].cast<half>().Store<RowMajor>(xout, ((y + 1u) * p.pw + x0 + 1u) * F4 + nb * 16u, F4);
    }
  }
#elif BOT_ACC_F16
  MatCh acc = MatCh::Load<RowMajor>(wtsH, p.bOff, 0);
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      MatA a = MatA::Load<RowMajor>(xin, ((y0 + ky) * p.pw + x0 + kx) * F4, F4);
      MatB b = MatB::Load<ColMajor>(wtsH, p.wOff + (ky * 3 + kx) * F4 * F4, F4);
      acc = mmah(a, b, acc);
    }
  }
  MatCh al = MatCh::Load<RowMajor>(wtsH, p.aOff, 0);
  uint n = MatCh::GetLength();
  for (uint i = 0; i < n; i++) {
    half x = acc.Get(i);
    acc.Set(x >= half(0.0) ? x : al.Get(i) * x, i);
  }
  if (x0 + 16u > p.qw) {
    uint valid = p.qw - x0;
    MatC mk = MatC::Load<RowMajor>(rowMask, (16 - valid) * 16, 16);
    acc = (acc.cast<float>() * mk).cast<half>();
  }
  acc.Store<RowMajor>(xout, ((y0 + 1) * p.pw + x0 + 1) * F4, F4);
#elif BOT_ROWS > 1
  MatC bias = MatC::Load<RowMajor>(wts, p.bOff, 0);
  MatC al = MatC::Load<RowMajor>(wts, p.aOff, 0);
  MatB B[9];
  [unroll] for (uint t = 0; t < 9; t++) {
    B[t] = MatB::Load<ColMajor>(wtsH, p.wOff + t * F4 * F4, F4);
  }
  bool edge = (x0 + 16u > p.qw);
  MatC mk;
  if (edge) mk = MatC::Load<RowMajor>(rowMask, (16u - (p.qw - x0)) * 16u, 16u);
  uint n = MatC::GetLength();
#if BOT_SLIDE
  MatA a0[3], a1[3];
  uint r0b = y0 * p.pw + x0;
  uint r1b = (y0 + 1u) * p.pw + x0;
  [unroll] for (uint kx = 0; kx < 3; kx++) {
    a0[kx] = MatA::Load<RowMajor>(xin, (r0b + kx) * F4, F4);
    a1[kx] = MatA::Load<RowMajor>(xin, (r1b + kx) * F4, F4);
  }
  for (uint r = 0; r < BOT_ROWS; r++) {
    uint y = y0 + r;
    if (y >= p.qh) break;
    MatA a2[3];
    uint r2b = (y + 2u) * p.pw + x0;
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      a2[kx] = MatA::Load<RowMajor>(xin, (r2b + kx) * F4, F4);
    }
    MatC acc = bias;
    [unroll] for (uint kx = 0; kx < 3; kx++) acc = mma(a0[kx], B[kx], acc);
    [unroll] for (uint kx = 0; kx < 3; kx++) acc = mma(a1[kx], B[3u + kx], acc);
    [unroll] for (uint kx = 0; kx < 3; kx++) acc = mma(a2[kx], B[6u + kx], acc);
    for (uint i = 0; i < n; i++) {
      float x = acc.Get(i);
      acc.Set(x >= 0.0 ? x : al.Get(i) * x, i);
    }
    if (edge) acc = acc * mk;
    acc.cast<half>().Store<RowMajor>(xout, ((y + 1u) * p.pw + x0 + 1u) * F4, F4);
    [unroll] for (uint kx = 0; kx < 3; kx++) { a0[kx] = a1[kx]; a1[kx] = a2[kx]; }
  }
#else
  for (uint r = 0; r < BOT_ROWS; r++) {
    uint y = y0 + r;
    if (y >= p.qh) break;
    MatC acc = bias;
    [unroll] for (uint ky = 0; ky < 3; ky++) {
      uint rb = (y + ky) * p.pw + x0;
      [unroll] for (uint kx = 0; kx < 3; kx++) {
        MatA a = MatA::Load<RowMajor>(xin, (rb + kx) * F4, F4);
        acc = mma(a, B[ky * 3u + kx], acc);
      }
    }
    for (uint i = 0; i < n; i++) {
      float x = acc.Get(i);
      acc.Set(x >= 0.0 ? x : al.Get(i) * x, i);
    }
    if (edge) acc = acc * mk;
    acc.cast<half>().Store<RowMajor>(xout, ((y + 1u) * p.pw + x0 + 1u) * F4, F4);
  }
#endif
#else
  // rows = cells x0 .. x0 + 15, columns = channels; the bias as every row (stride 0)
  MatC acc = MatC::Load<RowMajor>(wts, p.bOff, 0);
  [unroll] for (uint ky = 0; ky < 3; ky++) {
    [unroll] for (uint kx = 0; kx < 3; kx++) {
      // bordered input cell (y - 1 + ky) + 1, (x0 + i - 1 + kx) + 1
      MatA a = MatA::Load<RowMajor>(xin, ((y0 + ky) * p.pw + x0 + kx) * F4, F4);
      MatB b = MatB::Load<ColMajor>(wtsH, p.wOff + (ky * 3 + kx) * F4 * F4, F4);
      acc = mma(a, b, acc);
    }
  }
  // PReLU (alpha per column, same element layout as acc), then zero the cells past the row's end
  MatC al = MatC::Load<RowMajor>(wts, p.aOff, 0);
  uint n = MatC::GetLength();
  for (uint i = 0; i < n; i++) {
    float x = acc.Get(i);
    acc.Set(x >= 0.0 ? x : al.Get(i) * x, i);
  }
  if (x0 + 16u > p.qw) {
    uint valid = p.qw - x0;
    MatC mk = MatC::Load<RowMajor>(rowMask, (16 - valid) * 16, 16);
    acc = acc * mk;
  }
  MatCh o = acc.cast<half>();
  o.Store<RowMajor>(xout, ((y0 + 1) * p.pw + x0 + 1) * F4, F4);
#endif
}

// ---- int8 3x3 (Q8, qat8 models): s8 x s8 -> s32 cooperative matrices. One subgroup = 16 cells of a row x F4 outputs.
// In: int8 features (xinQ, scale s_l); weights int8 per output channel (wtsQ at p.wOff uints, [tap][out][in]).
// Out per element: z = acc * mul[o] + add[o] (mul = s_l sw[o] (1 + gamma) / s_next, add = (b (1 + gamma) + beta) / s_next,
// FiLM folded per r; p.bOff = mul, p.pad1 = add offsets in wts), PReLU (alpha at p.aOff), round, clamp to int8 ->
// xoutQ; the last layer (p.pad2 = 1) writes q * s_next as fp16 to xout for the head (s_next = asfloat(p.pad0)).
typedef vk::SpirvType</* OpTypeInt */ 21, 8, 8, vk::Literal<vk::integral_constant<uint, 8> >,
                      vk::Literal<vk::integral_constant<uint, 1> > > s8_t;
// the header's CooperativeMatrix class needs an HLSL component type (it tests ComponentType(0)), so int8 A / B are raw
// SPIR-V cooperative matrix types, loaded straight from uint buffers (4 int8 per uint; stride in uints)
typedef vk::SpirvOpaqueType</* OpTypeCooperativeMatrixKHR */ 4456, s8_t, vk::integral_constant<uint, vk::ScopeSubgroup>,
    vk::integral_constant<uint, 16>, vk::integral_constant<uint, 16>,
    vk::integral_constant<uint, vk::CooperativeMatrixUseMatrixAKHR> > MatAq;
typedef vk::SpirvOpaqueType</* OpTypeCooperativeMatrixKHR */ 4456, s8_t, vk::integral_constant<uint, vk::ScopeSubgroup>,
    vk::integral_constant<uint, 16>, vk::integral_constant<uint, 16>,
    vk::integral_constant<uint, vk::CooperativeMatrixUseMatrixBKHR> > MatBq;
typedef vk::khr::CooperativeMatrixAccumulator<int, vk::ScopeSubgroup, 16, 16> MatCi;

MatCi mmaq(MatAq a, MatBq b, MatCi c) {
  MatCi r;
  r._matrix = __builtin_spv_CooperativeMatrixMulAddKHR<MatCi::SpirvMatrixType>(a, b, c._matrix,
      vk::CooperativeMatrixOperandsMatrixASignedComponentsKHRMask | vk::CooperativeMatrixOperandsMatrixBSignedComponentsKHRMask |
      vk::CooperativeMatrixOperandsMatrixCSignedComponentsKHRMask | vk::CooperativeMatrixOperandsMatrixResultSignedComponentsKHRMask);
  return r;
}

#ifndef BOTQ_ROWS
#define BOTQ_ROWS 4
#endif

[[vk::ext_capability(/* Int8 */ 39)]]
[numthreads(32, 1, 1)]
void botQ(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  uint x0 = gid.x * 16u, y0 = gid.y * BOTQ_ROWS;
  uint valid = min(16u, p.qw - x0);
  bool last = p.pad2 != 0;
  float sNext = asfloat(p.pad0);
  MatCi acc[BOTQ_ROWS][NB];
  [unroll] for (uint r = 0; r < BOTQ_ROWS; r++)
    [unroll] for (uint nb = 0; nb < NB; nb++) acc[r][nb] = MatCi::Splat(0);
  // Tap-outer loop: holds only NB*NB (4) weight matrices live (~95 VGPR, 16 waves/SIMD vs 191 VGPR when preloading all 36).
  [loop] for (uint t = 0; t < 9; t++) {
    uint ty = t / 3u, tx = t % 3u;
    MatBq B[NB * NB];
    [unroll] for (uint nb = 0; nb < NB; nb++)
      [unroll] for (uint kb = 0; kb < NB; kb++)
        B[nb * NB + kb] = __builtin_spv_CooperativeMatrixLoadKHR<MatBq>(
            wtsQ[p.wOff + (t * F4 * F4 + nb * 16u * F4 + kb * 16u) / 4u], ColMajor, F4 / 4u, vk::MemoryAccessMaskNone);
    [unroll] for (uint r = 0; r < BOTQ_ROWS; r++) {
      uint y = y0 + r;
      if (y < p.qh) {
        uint rb = (y + ty) * p.pw + x0 + tx;
        [unroll] for (uint kb = 0; kb < NB; kb++) {
          MatAq a = __builtin_spv_CooperativeMatrixLoadKHR<MatAq>(xinQ[(rb * F4 + kb * 16u) / 4u], RowMajor, F4 / 4u,
                                                                 vk::MemoryAccessMaskNone);
          [unroll] for (uint nb = 0; nb < NB; nb++) acc[r][nb] = mmaq(a, B[nb * NB + kb], acc[r][nb]);
        }
      }
    }
  }
  uint n = MatCi::GetLength();
  for (uint r = 0; r < BOTQ_ROWS; r++) {
    uint y = y0 + r;
    if (y >= p.qh) break;
    uint cellBase = (y + 1u) * p.pw + x0 + 1u;
    [unroll] for (uint nb = 0; nb < NB; nb++) {
      MatC z = acc[r][nb].cast<float>();
      MatC mu = MatC::Load<RowMajor>(wts, p.bOff + nb * 16u, 0);
      MatC ad = MatC::Load<RowMajor>(wts, p.pad1 + nb * 16u, 0);
      MatC al = MatC::Load<RowMajor>(wts, p.aOff + nb * 16u, 0);
      for (uint i = 0; i < n; i++) {
        float x = z.Get(i) * mu.Get(i) + ad.Get(i);
        x = x >= 0.0 ? x : al.Get(i) * x;
        z.Set(clamp(round(x), -127.0, 127.0), i);
      }
      z.Store<RowMajor>(vk::GetGroupSharedAddress(gQ[0]), 16u);
      GroupMemoryBarrierWithGroupSync();
      if (last) {
        uint cell = gi >> 1u, c0 = (gi & 1u) * 8u;
        if (cell < valid) {
          uint o = (cellBase + cell) * F4 + nb * 16u + c0;
          [unroll] for (uint j = 0; j < 8; j++) xout[o + j] = half(gQ[cell * 16u + c0 + j] * sNext);
        }
      } else {
        storeQ8Block(gi, cellBase, valid, nb * 16u);
      }
      GroupMemoryBarrierWithGroupSync();
    }
  }
}
#endif // !HALF_PACKED

#ifdef HALF_PACKED
void accum4H(half4 v, uint wBase, inout half4 acc[F4 / 4]) {
  const uint nCg = F4 / 8u;
  half vs[4] = { v.x, v.y, v.z, v.w };
  [unroll] for (uint k = 0; k < 4; k++) {
    uint w0 = wBase + k * nCg;
    half xk = vs[k];
    [unroll] for (uint co = 0; co < nCg; co++) {
      Half8 w = wtsH8[w0 + co];
      acc[co * 2u]      = mad(w.a, xk, acc[co * 2u]);
      acc[co * 2u + 1u] = mad(w.b, xk, acc[co * 2u + 1u]);
    }
  }
}

half3 loadEntryRgbH(uint ix, uint iy, uint curLayer) {
  return (IN_IMG != 0 && IN_AA == 0) ? half3(inImg.Load(int3(ix, iy, 0)).rgb)
                                     : half3(ringR.Load(int4(ix, iy, curLayer, 0)).rgb);
}

[numthreads(16, 8, 1)]
void entryH(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  const uint nCg = F4 / 8u;
  const uint chStride = 16u * nCg;
  const uint wBase0 = p.wOff / 8u;
  half4 acc[F4 / 4];
  [unroll] for (uint c = 0; c < nCg; c++) {
    Half8 b = wtsH8[p.bOff / 8u + c];
    acc[c * 2u] = b.a;
    acc[c * 2u + 1u] = b.b;
  }
  if (MFSR_K > 0) {
    float curLayer = mfsrP[0];
    float2 invIn = float2(rcp(float(p.W)), rcp(float(p.H)));
    float2 g00 = (float2(float(4u * id.x + 1u), float(4u * id.y + 1u)) + 0.001) * invIn;
    float2 g10 = g00 + float2(2.0 * invIn.x, 0.0);
    float2 g01 = g00 + float2(0.0, 2.0 * invIn.y);
    float2 g11 = g00 + float2(2.0 * invIn.x, 2.0 * invIn.y);
    half4 lc4[4];
    [unroll] for (uint halfY = 0; halfY < 2; halfY++) {
      float2 qa = (halfY == 0u) ? g00 : g01;
      float2 qb = (halfY == 0u) ? g10 : g11;
      half4 r0, r1, g0, g1, b0, b1;
      if (IN_IMG != 0 && IN_AA == 0) {
        r0 = half4(inImg.GatherRed(linSamp, qa));   r1 = half4(inImg.GatherRed(linSamp, qb));
        g0 = half4(inImg.GatherGreen(linSamp, qa)); g1 = half4(inImg.GatherGreen(linSamp, qb));
        b0 = half4(inImg.GatherBlue(linSamp, qa));  b1 = half4(inImg.GatherBlue(linSamp, qb));
      } else {
        r0 = half4(ringR.GatherRed(linSamp, float3(qa, curLayer)));   r1 = half4(ringR.GatherRed(linSamp, float3(qb, curLayer)));
        g0 = half4(ringR.GatherGreen(linSamp, float3(qa, curLayer))); g1 = half4(ringR.GatherGreen(linSamp, float3(qb, curLayer)));
        b0 = half4(ringR.GatherBlue(linSamp, float3(qa, curLayer)));  b1 = half4(ringR.GatherBlue(linSamp, float3(qb, curLayer)));
      }
      half4 rr0 = half4(r0.w, r0.z, r1.w, r1.z), gg0 = half4(g0.w, g0.z, g1.w, g1.z), bb0 = half4(b0.w, b0.z, b1.w, b1.z);
      half4 rr1 = half4(r0.x, r0.y, r1.x, r1.y), gg1 = half4(g0.x, g0.y, g1.x, g1.y), bb1 = half4(b0.x, b0.y, b1.x, b1.y);
      lc4[halfY * 2u]      = 0.2126h * rr0 + 0.7152h * gg0 + 0.0722h * bb0;
      lc4[halfY * 2u + 1u] = 0.2126h * rr1 + 0.7152h * gg1 + 0.0722h * bb1;
      uint pOff0 = (halfY * 2u) * 4u * nCg;
      uint pOff1 = (halfY * 2u + 1u) * 4u * nCg;
      accum4H(rr0, wBase0 + 0u * chStride + pOff0, acc);
      accum4H(gg0, wBase0 + 1u * chStride + pOff0, acc);
      accum4H(bb0, wBase0 + 2u * chStride + pOff0, acc);
      accum4H(rr1, wBase0 + 0u * chStride + pOff1, acc);
      accum4H(gg1, wBase0 + 1u * chStride + pOff1, acc);
      accum4H(bb1, wBase0 + 2u * chStride + pOff1, acc);
    }
    float fx0 = float(min(4u * id.x + 0u, p.W - 1u));
    float fx1 = float(min(4u * id.x + 1u, p.W - 1u));
    float fx2 = float(min(4u * id.x + 2u, p.W - 1u));
    float fx3 = float(min(4u * id.x + 3u, p.W - 1u));
    [loop] for (uint k = 0; k < MFSR_K; k++) {
      uint eo = 1u + 2u * MFSR_K + 9u * k;
      float e0 = mfsrP[eo], e1 = mfsrP[eo + 1u], e2 = mfsrP[eo + 2u];
      float e3 = mfsrP[eo + 3u], e4 = mfsrP[eo + 4u], e5 = mfsrP[eo + 5u];
      float e6 = mfsrP[eo + 6u], e7 = mfsrP[eo + 7u], e8 = mfsrP[eo + 8u];
      float layer = mfsrP[1u + k];
      uint wK = wBase0 + (3u + k) * chStride;
      [unroll] for (uint halfY = 0; halfY < 2; halfY++) {
        half4 dv[2];
        [unroll] for (uint d = 0; d < 2; d++) {
          uint dy = halfY * 2u + d;
          float fy = float(min(4u * id.y + dy, p.H - 1u));
          float r0 = e1 * fy + e2, r1 = e4 * fy + e5, r2 = e7 * fy + e8;
          float fxs[4] = { fx0, fx1, fx2, fx3 };
          float lks[4], inbs[4];
          [unroll] for (uint dx = 0; dx < 4; dx++) {
            float fx = fxs[dx];
            float hx = e0 * fx + r0, hy = e3 * fx + r1, hz = e6 * fx + r2;
            float iz = (abs(hz) < 1e-6) ? 1.0 : rcp(hz);
            float2 sp = float2(hx, hy) * iz;
            inbs[dx] = (sp.x >= 0.0 && sp.y >= 0.0 && sp.x <= 1.0 && sp.y <= 1.0) ? 1.0 : 0.0;
            lks[dx] = lumR.SampleLevel(linSamp, float3(sp, layer), 0);
          }
          half4 lc = lc4[dy];
          dv[d] = half4(half((lks[0] - float(lc.x)) * inbs[0]),
                        half((lks[1] - float(lc.y)) * inbs[1]),
                        half((lks[2] - float(lc.z)) * inbs[2]),
                        half((lks[3] - float(lc.w)) * inbs[3]));
        }
        accum4H(dv[0], wK + (halfY * 2u) * 4u * nCg, acc);
        accum4H(dv[1], wK + (halfY * 2u + 1u) * 4u * nCg, acc);
      }
    }
  } else {
    uint ix0 = min(4u * id.x + 0u, p.W - 1u);
    uint ix1 = min(4u * id.x + 1u, p.W - 1u);
    uint ix2 = min(4u * id.x + 2u, p.W - 1u);
    uint ix3 = min(4u * id.x + 3u, p.W - 1u);
    bool hd = TAA != 0 && p.histOn != 0;
    [unroll] for (uint dy = 0; dy < 4; dy++) {
      uint iy = min(4u * id.y + dy, p.H - 1u);
      uint row = iy * p.W;
      half3 c0 = (NO_LOAD != 0) ? half3(inImg.Load(int3(ix0, iy, 0)).rgb) : img[row + ix0].rgb;
      half3 c1 = (NO_LOAD != 0) ? half3(inImg.Load(int3(ix1, iy, 0)).rgb) : img[row + ix1].rgb;
      half3 c2 = (NO_LOAD != 0) ? half3(inImg.Load(int3(ix2, iy, 0)).rgb) : img[row + ix2].rgb;
      half3 c3 = (NO_LOAD != 0) ? half3(inImg.Load(int3(ix3, iy, 0)).rgb) : img[row + ix3].rgb;
      uint pOff = dy * 4u * nCg;
      accum4H(half4(c0.x, c1.x, c2.x, c3.x), wBase0 + 0u * chStride + pOff, acc);
      accum4H(half4(c0.y, c1.y, c2.y, c3.y), wBase0 + 1u * chStride + pOff, acc);
      accum4H(half4(c0.z, c1.z, c2.z, c3.z), wBase0 + 2u * chStride + pOff, acc);
      if (hd) {
        half4 dv = half4(diffB[row + ix0], diffB[row + ix1], diffB[row + ix2], diffB[row + ix3]);
        accum4H(dv, wBase0 + 3u * chStride + pOff, acc);
      }
    }
  }
  uint ob = ((id.y + 1u) * p.pw + id.x + 1u) * nCg;
  [unroll] for (uint c = 0; c < nCg; c++) {
    Half8 a = wtsH8[p.aOff / 8u + c];
    half4 x0 = acc[c * 2u], x1 = acc[c * 2u + 1u];
    Half8 o;
    o.a = max(x0, 0.0h) + a.a * min(x0, 0.0h);
    o.b = max(x1, 0.0h) + a.b * min(x1, 0.0h);
    xout8[ob + c] = o;
  }
}

void accumTapH(Half8 x0, Half8 x1, uint wb, inout half4 acc[F4 / 4]) {
  const uint nCg = F4 / 8u;
  half s0[8] = { x0.a.x, x0.a.y, x0.a.z, x0.a.w, x0.b.x, x0.b.y, x0.b.z, x0.b.w };
  [unroll] for (uint k = 0; k < 8; k++) {
    uint w0 = wb + k * nCg;
    half xk = s0[k];
    [unroll] for (uint co = 0; co < nCg; co++) {
      Half8 w = wtsH8[w0 + co];
      acc[co * 2u]      = mad(w.a, xk, acc[co * 2u]);
      acc[co * 2u + 1u] = mad(w.b, xk, acc[co * 2u + 1u]);
    }
  }
  half s1[8] = { x1.a.x, x1.a.y, x1.a.z, x1.a.w, x1.b.x, x1.b.y, x1.b.z, x1.b.w };
  [unroll] for (uint k = 0; k < 8; k++) {
    uint w0 = wb + (8u + k) * nCg;
    half xk = s1[k];
    [unroll] for (uint co = 0; co < nCg; co++) {
      Half8 w = wtsH8[w0 + co];
      acc[co * 2u]      = mad(w.a, xk, acc[co * 2u]);
      acc[co * 2u + 1u] = mad(w.b, xk, acc[co * 2u + 1u]);
    }
  }
}

[numthreads(16, 8, 1)]
void botH(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  const uint nCg = F4 / 8u;
  half4 acc[F4 / 4];
  [unroll] for (uint c = 0; c < nCg; c++) {
    Half8 b = wtsH8[p.bOff / 8u + c];
    acc[c * 2u] = b.a;
    acc[c * 2u + 1u] = b.b;
  }
#if F4 == 16
  uint ib0 = (id.y * p.pw + id.x) * 2u;
  Half8 c0 = xin8[ib0], c1 = xin8[ib0 + 1u];
  [loop] for (uint t = 0; t < 8; t++) {
    uint nt = t + 1u;
    uint nib = ((id.y + nt / 3u) * p.pw + id.x + nt % 3u) * 2u;
    Half8 n0 = xin8[nib], n1 = xin8[nib + 1u];
    accumTapH(c0, c1, (p.wOff + t * 256u) / 8u, acc);
    c0 = n0; c1 = n1;
  }
  accumTapH(c0, c1, (p.wOff + 8u * 256u) / 8u, acc);
#else
  [loop] for (uint t = 0; t < 9; t++) {
    uint ib = ((id.y + t / 3u) * p.pw + id.x + t % 3u) * nCg;
    uint wb = (p.wOff + t * F4 * F4) / 8u;
    [unroll] for (uint cg = 0; cg < nCg; cg++) {
      Half8 x8 = xin8[ib + cg];
      half xs[8] = { x8.a.x, x8.a.y, x8.a.z, x8.a.w, x8.b.x, x8.b.y, x8.b.z, x8.b.w };
      [unroll] for (uint k = 0; k < 8; k++) {
        uint w0 = wb + (cg * 8u + k) * nCg;
        half xk = xs[k];
        [unroll] for (uint co = 0; co < nCg; co++) {
          Half8 w = wtsH8[w0 + co];
          acc[co * 2u]      = mad(w.a, xk, acc[co * 2u]);
          acc[co * 2u + 1u] = mad(w.b, xk, acc[co * 2u + 1u]);
        }
      }
    }
  }
#endif
  uint ob = ((id.y + 1u) * p.pw + id.x + 1u) * nCg;
  [unroll] for (uint c = 0; c < nCg; c++) {
    Half8 a = wtsH8[p.aOff / 8u + c];
    half4 x0 = acc[c * 2u], x1 = acc[c * 2u + 1u];
    Half8 o;
    o.a = max(x0, 0.0h) + a.a * min(x0, 0.0h);
    o.b = max(x1, 0.0h) + a.b * min(x1, 0.0h);
    xout8[ob + c] = o;
  }
}

[numthreads(16, 8, 1)]
void headH(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  const uint nCg = F4 / 8u;
  uint ib = ((id.y + 1u) * p.pw + id.x + 1u) * nCg;
  Half8 xv[F4 / 8];
  [unroll] for (uint cg = 0; cg < nCg; cg++) xv[cg] = xin8[ib + cg];
  uint wBase = p.pad0 / 8u;
  uint bBase = p.bOff / 8u;
  if (MFSR_K > 0) {
    Half8 b0 = wtsH8[bBase];
    Half8 b1 = wtsH8[bBase + 1u];
    half4 a0 = b0.a, a1 = b0.b, a2 = b1.a;
    [unroll] for (uint cg = 0; cg < nCg; cg++) {
      Half8 x8 = xv[cg];
      half xs[8] = { x8.a.x, x8.a.y, x8.a.z, x8.a.w, x8.b.x, x8.b.y, x8.b.z, x8.b.w };
      [unroll] for (uint k = 0; k < 8; k++) {
        uint w0 = wBase + (cg * 8u + k) * 2u;
        Half8 wh0 = wtsH8[w0];
        Half8 wh1 = wtsH8[w0 + 1u];
        half xk = xs[k];
        a0 = mad(wh0.a, xk, a0);
        a1 = mad(wh0.b, xk, a1);
        a2 = mad(wh1.a, xk, a2);
      }
    }
    prmW[uint3(id.x, id.y, 0u)] = float4(a0);
    prmW[uint3(id.x, id.y, 1u)] = float4(a1);
    prmW[uint3(id.x, id.y, 2u)] = float4(a2);
    return;
  }
  uint ss = SUB * SUB;
  uint nBlk = (ss + 1u) >> 1u;
  for (uint b = 0; b < nBlk; b++) {
    Half8 b0 = wtsH8[bBase + b * 2u];
    Half8 b1 = wtsH8[bBase + b * 2u + 1u];
    half4 a0 = b0.a, a1 = b0.b, a2 = b1.a, a3 = b1.b;
    uint wb = wBase + b * F4 * 2u;
    [unroll] for (uint cg = 0; cg < nCg; cg++) {
      Half8 x8 = xv[cg];
      half xs[8] = { x8.a.x, x8.a.y, x8.a.z, x8.a.w, x8.b.x, x8.b.y, x8.b.z, x8.b.w };
      [unroll] for (uint k = 0; k < 8; k++) {
        uint w0 = wb + (cg * 8u + k) * 2u;
        Half8 wh0 = wtsH8[w0];
        Half8 wh1 = wtsH8[w0 + 1u];
        half xk = xs[k];
        a0 = mad(wh0.a, xk, a0);
        a1 = mad(wh0.b, xk, a1);
        a2 = mad(wh1.a, xk, a2);
        a3 = mad(wh1.b, xk, a3);
      }
    }
    uint s0 = b * 2u;
    if (s0 < ss) {
      uint fy = id.y * SUB + s0 / SUB, fx = id.x * SUB + s0 % SUB;
      prmW[uint3(fx, fy, 0u)] = float4(a0);
      prmW[uint3(fx, fy, 1u)] = float4(a1);
    }
    uint s1 = s0 + 1u;
    if (s1 < ss) {
      uint fy = id.y * SUB + s1 / SUB, fx = id.x * SUB + s1 % SUB;
      prmW[uint3(fx, fy, 0u)] = float4(a2);
      prmW[uint3(fx, fy, 1u)] = float4(a3);
    }
  }
}
#endif

#ifndef HALF_PACKED
// per cell: 1x1 -> S x S sets of 8 parameters (set s = sy S + sx, channel 8 s + c), into the parameter grid
[numthreads(8, 8, 1)]
void head(uint3 id : SV_DispatchThreadID) {
  if (id.x >= p.qw || id.y >= p.qh) return;
  uint ii = ((id.y + 1) * p.pw + id.x + 1) * F4;
  float xv[F4];
  [unroll] for (uint c = 0; c < F4; c++) xv[c] = float(xin[ii + c]);
  uint po = 8 * SUB * SUB;
  for (uint s = 0; s < SUB * SUB; s++) {
    float a[8];
    [unroll] for (uint k = 0; k < 8; k++) a[k] = wts[p.bOff + 8 * s + k];
    [unroll] for (uint ci = 0; ci < F4; ci++)
      [unroll] for (uint k2 = 0; k2 < 8; k2++) a[k2] += wts[p.wOff + ci * po + 8 * s + k2] * xv[ci];
    uint fy = id.y * SUB + s / SUB, fx = id.x * SUB + s % SUB;
    prmW[uint3(fx, fy, 0u)] = float4(a[0], a[1], a[2], a[3]);
    prmW[uint3(fx, fy, 1u)] = float4(a[4], a[5], a[6], a[7]);
  }
}
#endif // !HALF_PACKED

#ifndef FA
#define FA 32
#endif
#define FT (FA - 2)
groupshared half4 gY[FA * FA];
groupshared half2 gE[FA * FA];

half sigh(half x) { return 1.0h / (1.0h + exp(-x)); }

// Compute 2 anisotropic filter taps in packed half2 (weight polynomial: 25/16*(0.4*x2-1)^2 - 9/16 = (0.25*x2-1.25)*x2+1).
// lob in [0.25, 0.50] => 1/lob in [2, 4]; clamping x2 to 4 keeps wb finite while wa = min(lob*x2 - 1, 0) zeros taps >= 1/lob.
void tapPair(half2 x2_raw, half2 lob2, half3 va, half3 vb,
             inout half2 accRG, inout half2 accBW,
             inout half2 loRG, inout half loB, inout half2 hiRG, inout half hiB) {
  half2 x2 = min(x2_raw, half2(4.0h, 4.0h));
  half2 wb = mad(mad(half2(0.25h, 0.25h), x2, half2(-1.25h, -1.25h)), x2, half2(1.0h, 1.0h));
  half2 wa = min(mad(lob2, x2, half2(-1.0h, -1.0h)), half2(0.0h, 0.0h));
  half2 w = wb * (wa * wa);
  accRG = mad(w.xx, va.rg, accRG);
  accBW = mad(w.xx, half2(va.b, 1.0h), accBW);
  accRG = mad(w.yy, vb.rg, accRG);
  accBW = mad(w.yy, half2(vb.b, 1.0h), accBW);
  loRG = min(loRG, min(va.rg, vb.rg));
  loB = min(loB, min(va.b, vb.b));
  hiRG = max(hiRG, max(va.rg, vb.rg));
  hiB = max(hiB, max(va.b, vb.b));
}

// B1: blend the current frame's filtered picture y with the K past raw inputs (sigmoid(w_k) x in-bounds x colour guard)
half3 mfsrBlend(half3 y, uint ox, uint oy, uint c0, float mfsrNegK, half mfsrW4) {
  if (MFSR_K == 4) {
    half4 w4 = gY[c0];
    float2 q = float2(float(ox), float(oy));
    float inb0, inb1, inb2, inb3;
    float2 sp0 = mfsrMap(1u + 44u, q, inb0);
    float2 sp1 = mfsrMap(1u + 53u, q, inb1);
    float3 ck0 = ringR.SampleLevel(linSamp, float3(sp0, mfsrP[1u]), 0).rgb;
    float3 ck1 = ringR.SampleLevel(linSamp, float3(sp1, mfsrP[2u]), 0).rgb;
    float2 sp2 = mfsrMap(1u + 62u, q, inb2);
    float2 sp3 = mfsrMap(1u + 71u, q, inb3);
    float3 ck2 = ringR.SampleLevel(linSamp, float3(sp2, mfsrP[3u]), 0).rgb;
    float3 ck3 = ringR.SampleLevel(linSamp, float3(sp3, mfsrP[4u]), 0).rgb;
    float3 s0 = float3(y);
    float3 d0 = ck0 - s0, d1 = ck1 - s0, d2 = ck2 - s0, d3 = ck3 - s0;
    float e0 = float(w4.x) * inb0 * exp2(dot(d0, d0) * mfsrNegK);
    float e1 = float(w4.y) * inb1 * exp2(dot(d1, d1) * mfsrNegK);
    float e2 = float(w4.z) * inb2 * exp2(dot(d2, d2) * mfsrNegK);
    float e3 = float(w4.w) * inb3 * exp2(dot(d3, d3) * mfsrNegK);
    float3 num = s0 + e0 * ck0 + e1 * ck1 + e2 * ck2 + e3 * ck3;
    float den = 1.0 + e0 + e1 + e2 + e3;
    y = half3(num * rcp(den));
  } else if (MFSR_K > 0) {
    half4 w4 = gY[c0];
    float2 q = float2(float(ox), float(oy));
    float3 s0 = float3(y);
    float3 num = s0;
    float den = 1.0;
    float ww[5] = {float(w4.x), float(w4.y), float(w4.z), float(w4.w), float(mfsrW4)};
    [loop] for (uint k = 0; k < MFSR_K; k++) {
      float inb;
      float2 sp = mfsrMap(1u + 11u * MFSR_K + 9u * k, q, inb);
      float3 ck = ringR.SampleLevel(linSamp, float3(sp, mfsrP[1u + k]), 0).rgb;
      float3 dd = ck - s0;
      float eff = ww[k] * inb * exp2(dot(dd, dd) * mfsrNegK);
      num += eff * ck;
      den += eff;
    }
    y = half3(num * rcp(den));
  }
  return y;
}

// The picture before RCAS at one output pixel: the parameters at its input position (bilinear between cells of 4 / S
// input px, border-clamped), the 12-tap filter (4x4 without the corners), the 2x2 clamp, (taa) the history blend.
// .w = the RCAS amount.
half4 filterAt(uint ox, uint oy, uint c0) {
  float sxp = (float(ox) + 0.5) * p.sx - 0.5 + p.jx;
  float syp = (float(oy) + 0.5) * p.sy - 0.5 + p.jy;
  float cs = float(SUB) * 0.25;
  // the parameters at the unjittered position (disp_unet._params_at_out has no jitter, 12/20) via hardware bilinear
  float2 puv = float2((float(ox) + 0.5) * p.sx * cs / float(p.fw),
                      (float(oy) + 0.5) * p.sy * cs / float(p.fh));
  float4 r0p = prmR.SampleLevel(linSamp, float3(puv, 0.0), 0), r1p = prmR.SampleLevel(linSamp, float3(puv, 1.0), 0);
  float4 r2p = 0.0;
  if (MFSR_K > 0) r2p = prmR.SampleLevel(linSamp, float3(puv, 2.0), 0);
  // 2026-12-31: a cell that is not a number (NaN / Inf) would come out as a black square two cells wide (a user's
  // picture on NVIDIA): such pixels get the neutral parameters, a plain bilinear one. The exponent bits, not isnan():
  // a driver may assume there are no NaNs.
  if ((asuint(dot(r0p + r1p + r2p, float4(1.0, 1.0, 1.0, 1.0))) & 0x7f800000u) == 0x7f800000u) r0p = r1p = r2p = 0.0;
  half4 P0 = half4(r0p), P1 = half4(r1p);
  // MFSR: read P2 and stash sigmoid(w_0..3) in gY[c0] (unused until after filterAt finishes) to keep VGPR <= 48.
  float mfsrNegK = 0.0;
  half mfsrW4 = 0.0h;
  if (MFSR_K > 0) {
    half4 P2s = half4(r2p);
    float4 ws = float4(P1.z, P1.w, P2s.x, P2s.y);
    float wsc = float(MFSR_K == 5 ? P2s.w : (MFSR_K == 4 ? P2s.z : (MFSR_K == 3 ? P2s.y : (MFSR_K == 2 ? P2s.x : P1.w))));
    float sc = 0.02 + 0.28 * sig(wsc);
    mfsrNegK = -0.48089834696 / (sc * sc);  // -(1/3) * log2(e) / sc^2
    gY[c0] = half4(1.0 / (1.0 + exp(-ws)));
    if (MFSR_K == 5) mfsrW4 = half(sig(float(P2s.z)));
  }

  half4 s1 = half4(1.0h, 1.0h, 1.0h, 1.0h) / (half4(1.0h, 1.0h, 1.0h, 1.0h) + exp(-(P1 - half4(1.0h, 2.0h, 0.0h, 0.0h))));
  if (TAPS3 != 0) {
    float fq0 = float(P0.x), fq1 = float(P0.y);
    float uL = (0.5 + 1.5 * sig(float(P0.z))) * rsqrt(1.0 + fq0 * fq0 + fq1 * fq1);
    float2 invIn = float2(rcp(float(p.W)), rcp(float(p.H)));
    float2 cuv = (float2(sxp, syp) + 0.5) * invIn;
    float2 duv = float2(fq0, fq1) * uL * invIn;
    float tw = sig(float(P0.w));
    float3 cC, cP, cM;
    if (NO_LOAD != 0) {
      cC = inImg.SampleLevel(linSamp, cuv, 0).rgb;
      cP = inImg.SampleLevel(linSamp, cuv + duv, 0).rgb;
      cM = inImg.SampleLevel(linSamp, cuv - duv, 0).rgb;
    } else {
      float cl = mfsrP[0];
      cC = ringR.SampleLevel(linSamp, float3(cuv, cl), 0).rgb;
      cP = ringR.SampleLevel(linSamp, float3(cuv + duv, cl), 0).rgb;
      cM = ringR.SampleLevel(linSamp, float3(cuv - duv, cl), 0).rgb;
    }
    half3 y3 = half3((cC + tw * (cP + cM)) * rcp(1.0 + 2.0 * tw));
    if (MFSR_K > 0) y3 = mfsrBlend(y3, ox, oy, c0, mfsrNegK, mfsrW4);
    return half4(y3, half(p.rcasMax) * s1.x);
  }
  half q0 = P0.x, q1 = P0.y;
  half a = min(exp(P0.z), 2048.0h);
  half lob = 0.25h + 0.25h * sigh(P0.w);
  half kq = a * rsqrt(1.0h + q0 * q0 + q1 * q1);
  half bc = kq * q0, bs = kq * q1;
  half qa = a + bc, qc = a - bc, qb = 2.0h * bs;
  half2 lob2 = half2(lob, lob);

  float bx = floor(sxp), by = floor(syp);
  int ibx = int(bx), iby = int(by);
  uint ix0 = uint(clamp(ibx - 1, 0, int(p.W) - 1));
  uint ix1 = uint(clamp(ibx,     0, int(p.W) - 1));
  uint ix2 = uint(clamp(ibx + 1, 0, int(p.W) - 1));
  uint ix3 = uint(clamp(ibx + 2, 0, int(p.W) - 1));
  uint iy0 = uint(clamp(iby - 1, 0, int(p.H) - 1)) * p.W;
  uint iy1 = uint(clamp(iby,     0, int(p.H) - 1)) * p.W;
  uint iy2 = uint(clamp(iby + 1, 0, int(p.H) - 1)) * p.W;
  uint iy3 = uint(clamp(iby + 2, 0, int(p.H) - 1)) * p.W;

  half dx1 = half(bx - sxp);
  half dx0 = dx1 - 1.0h, dx2 = dx1 + 1.0h, dx3 = dx1 + 2.0h;
  half dy1 = half(by - syp);
  half dy0 = dy1 - 1.0h, dy2 = dy1 + 1.0h, dy3 = dy1 + 2.0h;

  half2 qx12 = qa * half2(dx1 * dx1, dx2 * dx2);
  half2 qx03 = qa * half2(dx0 * dx0, dx3 * dx3);
  half2 qbx12 = qb * half2(dx1, dx2);
  half2 qbx03 = qb * half2(dx0, dx3);
  half qy0 = qc * dy0 * dy0, qy1 = qc * dy1 * dy1, qy2 = qc * dy2 * dy2, qy3 = qc * dy3 * dy3;

  half2 accRG = 0.0h, accBW = 0.0h;
  half2 loRG = half2(10.0h, 10.0h), hiRG = half2(-10.0h, -10.0h);
  half loB = 10.0h, hiB = -10.0h;
  half2 loARG = half2(10.0h, 10.0h), hiARG = half2(-10.0h, -10.0h);
  half loAB = 10.0h, hiAB = -10.0h;

  if (NO_LOAD != 0 || MFSR_K > 0) {
    // 4-quad Gather (clamped by linSamp) fetches the 4x4 neighbourhood in 12 gathers with ~47 VGPR (vs 56-59 for Load).
    // +0.001 keeps the bilinear footprint boundary firmly in the intended 2x2 cell against fp32 rounding.
    float2 invIn = float2(rcp(float(p.W)), rcp(float(p.H)));
    float2 g00 = (float2(bx, by) + 0.001) * invIn;
    float2 g10 = g00 + float2(2.0 * invIn.x, 0.0);
    float2 g01 = g00 + float2(0.0, 2.0 * invIn.y);
    float2 g11 = g00 + float2(2.0 * invIn.x, 2.0 * invIn.y);
    half4 r0, r1, g0, g1, b0, b1;
    if (NO_LOAD != 0) {
      r0 = half4(inImg.GatherRed(linSamp, g00));   r1 = half4(inImg.GatherRed(linSamp, g10));
      g0 = half4(inImg.GatherGreen(linSamp, g00)); g1 = half4(inImg.GatherGreen(linSamp, g10));
      b0 = half4(inImg.GatherBlue(linSamp, g00));  b1 = half4(inImg.GatherBlue(linSamp, g10));
    } else {
      float cl = mfsrP[0];
      r0 = half4(ringR.GatherRed(linSamp, float3(g00, cl)));   r1 = half4(ringR.GatherRed(linSamp, float3(g10, cl)));
      g0 = half4(ringR.GatherGreen(linSamp, float3(g00, cl))); g1 = half4(ringR.GatherGreen(linSamp, float3(g10, cl)));
      b0 = half4(ringR.GatherBlue(linSamp, float3(g00, cl)));  b1 = half4(ringR.GatherBlue(linSamp, float3(g10, cl)));
    }
    {
      // Row ty = -1 (outer): (0,-1), (1,-1)
      tapPair(mad(qbx12, half2(dy0, dy0), qx12 + half2(qy0, qy0)), lob2,
              half3(r0.z, g0.z, b0.z), half3(r1.w, g1.w, b1.w), accRG, accBW, loARG, loAB, hiARG, hiAB);
      // Row ty = 0 (outer): (-1,0), (2,0)
      tapPair(mad(qbx03, half2(dy1, dy1), qx03 + half2(qy1, qy1)), lob2,
              half3(r0.x, g0.x, b0.x), half3(r1.y, g1.y, b1.y), accRG, accBW, loARG, loAB, hiARG, hiAB);
      // Row ty = 0 (inner): (0,0), (1,0)
      tapPair(mad(qbx12, half2(dy1, dy1), qx12 + half2(qy1, qy1)), lob2,
              half3(r0.y, g0.y, b0.y), half3(r1.x, g1.x, b1.x), accRG, accBW, loRG, loB, hiRG, hiB);
    }
    if (NO_LOAD != 0) {
      r0 = half4(inImg.GatherRed(linSamp, g01));   r1 = half4(inImg.GatherRed(linSamp, g11));
      g0 = half4(inImg.GatherGreen(linSamp, g01)); g1 = half4(inImg.GatherGreen(linSamp, g11));
      b0 = half4(inImg.GatherBlue(linSamp, g01));  b1 = half4(inImg.GatherBlue(linSamp, g11));
    } else {
      float cl = mfsrP[0];
      r0 = half4(ringR.GatherRed(linSamp, float3(g01, cl)));   r1 = half4(ringR.GatherRed(linSamp, float3(g11, cl)));
      g0 = half4(ringR.GatherGreen(linSamp, float3(g01, cl))); g1 = half4(ringR.GatherGreen(linSamp, float3(g11, cl)));
      b0 = half4(ringR.GatherBlue(linSamp, float3(g01, cl)));  b1 = half4(ringR.GatherBlue(linSamp, float3(g11, cl)));
    }
    {
      // Row ty = 1 (outer): (-1,1), (2,1)
      tapPair(mad(qbx03, half2(dy2, dy2), qx03 + half2(qy2, qy2)), lob2,
              half3(r0.w, g0.w, b0.w), half3(r1.z, g1.z, b1.z), accRG, accBW, loARG, loAB, hiARG, hiAB);
      // Row ty = 1 (inner): (0,1), (1,1)
      tapPair(mad(qbx12, half2(dy2, dy2), qx12 + half2(qy2, qy2)), lob2,
              half3(r0.z, g0.z, b0.z), half3(r1.w, g1.w, b1.w), accRG, accBW, loRG, loB, hiRG, hiB);
      // Row ty = 2 (outer): (0,2), (1,2)
      tapPair(mad(qbx12, half2(dy3, dy3), qx12 + half2(qy3, qy3)), lob2,
              half3(r0.y, g0.y, b0.y), half3(r1.x, g1.x, b1.x), accRG, accBW, loARG, loAB, hiARG, hiAB);
    }
  } else {
    // Row ty = -1 (outer): (0,-1), (1,-1)
    tapPair(mad(qbx12, half2(dy0, dy0), qx12 + half2(qy0, qy0)), lob2,
            img[iy0 + ix1].rgb, img[iy0 + ix2].rgb, accRG, accBW, loARG, loAB, hiARG, hiAB);
    // Row ty = 0 (outer): (-1,0), (2,0)
    tapPair(mad(qbx03, half2(dy1, dy1), qx03 + half2(qy1, qy1)), lob2,
            img[iy1 + ix0].rgb, img[iy1 + ix3].rgb, accRG, accBW, loARG, loAB, hiARG, hiAB);
    // Row ty = 0 (inner): (0,0), (1,0)
    tapPair(mad(qbx12, half2(dy1, dy1), qx12 + half2(qy1, qy1)), lob2,
            img[iy1 + ix1].rgb, img[iy1 + ix2].rgb, accRG, accBW, loRG, loB, hiRG, hiB);
    // Row ty = 1 (outer): (-1,1), (2,1)
    tapPair(mad(qbx03, half2(dy2, dy2), qx03 + half2(qy2, qy2)), lob2,
            img[iy2 + ix0].rgb, img[iy2 + ix3].rgb, accRG, accBW, loARG, loAB, hiARG, hiAB);
    // Row ty = 1 (inner): (0,1), (1,1)
    tapPair(mad(qbx12, half2(dy2, dy2), qx12 + half2(qy2, qy2)), lob2,
            img[iy2 + ix1].rgb, img[iy2 + ix2].rgb, accRG, accBW, loRG, loB, hiRG, hiB);
    // Row ty = 2 (outer): (0,2), (1,2)
    tapPair(mad(qbx12, half2(dy3, dy3), qx12 + half2(qy3, qy3)), lob2,
            img[iy3 + ix1].rgb, img[iy3 + ix2].rgb, accRG, accBW, loARG, loAB, hiARG, hiAB);
  }

  half invW = 1.0h / max(accBW.y, 1e-2h);
  half3 y = half3(accRG.x, accRG.y, accBW.x) * invW;
  half3 lo = half3(loRG.x, loRG.y, loB);
  half3 hi = half3(hiRG.x, hiRG.y, hiB);
  half3 rr = (0.5h * s1.y) * (hi - lo);
  y = clamp(y, lo - rr, hi + rr);
  if (MFSR_K > 0) y = mfsrBlend(y, ox, oy, c0, mfsrNegK, mfsrW4);
  if (TAA != 0 && p.histOn != 0) {
    half3 loA = min(lo, half3(loARG.x, loARG.y, loAB));
    half3 hiA = max(hi, half3(hiARG.x, hiARG.y, hiAB));
    half3 lo2 = lo + s1.w * (loA - lo), hi2 = hi + s1.w * (hiA - hi);
    half m;
    half3 h = half3(unpackHist(histAt(oy * p.OW + ox, m)));
    half al = half(p.taaMax) * s1.z * m;
    y = y + al * (clamp(h, lo2, hi2) - y);
  }
  return half4(y, half(p.rcasMax) * s1.x);
}

// per output tile: one thread per pixel of the tile plus a 1-pixel apron (FA x FA threads, FT = FA - 2 output pixels;
// edge-clamped = RCAS's replicated edges) computes the picture before RCAS into groupshared; the tile's threads write the
// history (taa) and RCAS with the per-pixel amount, clamped to 0..1.
[numthreads(FA, FA, 1)]
void filterRcas(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID) {
  int px = int(gid.x * FT + lt.x) - 1, py = int(gid.y * FT + lt.y) - 1;
  uint c0 = lt.y * FA + lt.x;
  gY[c0] = filterAt(uint(clamp(px, 0, int(p.OW) - 1)), uint(clamp(py, 0, int(p.OH) - 1)), c0);
  GroupMemoryBarrierWithGroupSync();
  bool inner = (lt.x > 0 && lt.y > 0 && lt.x < FA - 1 && lt.y < FA - 1 && px < int(p.OW) && py < int(p.OH));
  if (LOCAL_AA == 0 && !inner) return;
  half4 c = gY[c0];
  half3 vh = c.rgb;
  uint i = uint(py) * p.OW + uint(px);
  if (TAA != 0 && inner) histW[i] = packHist(float3(vh));
  uint lx = lt.x, ly = lt.y;
  half3 nh = gY[(LOCAL_AA != 0 && ly == 0 ? 0 : ly - 1) * FA + lx].rgb;
  half3 sh = gY[(LOCAL_AA != 0 && ly == FA - 1 ? FA - 1 : ly + 1) * FA + lx].rgb;
  half3 wh = gY[ly * FA + (LOCAL_AA != 0 && lx == 0 ? 0 : lx - 1)].rgb;
  half3 eh = gY[ly * FA + (LOCAL_AA != 0 && lx == FA - 1 ? FA - 1 : lx + 1)].rgb;
  half3 mnh = min(min(nh, sh), min(wh, eh));
  half3 mxh = max(max(nh, sh), max(wh, eh));
  half3 mnV = min(mnh, vh), mxV = max(mxh, vh);
  half3 hitMin = mnV * rcp(max(mxV, 2.5e-5h));
  half3 hitMax = (1.0h - mxV) * rcp(min(mnV - 1.0h, -2.5e-5h));
  half3 l3 = max(-hitMin, hitMax);
  half rcasAmt = min(c.w + half(asfloat(p.pad0)), 1.15h);
  half lobe = clamp(max(l3.x, max(l3.y, l3.z)) * 0.25h, -0.1875h, 0.0h) * rcasAmt;
  half3 o = saturate((lobe * (nh + sh + wh + eh) + vh) / (4.0h * lobe + 1.0h));
  if (LOCAL_AA != 0) {
    GroupMemoryBarrierWithGroupSync();
    gY[c0] = half4(o, dot(o, half3(0.299h, 0.587h, 0.114h)));
    GroupMemoryBarrierWithGroupSync();
    if (LOCAL_AA == 1) {
      half3 cW = gY[ly * FA + (lx > 0 ? lx - 1 : 0)].rgb;
      half3 cE = gY[ly * FA + (lx < FA - 1 ? lx + 1 : FA - 1)].rgb;
      half3 cN = gY[(ly > 0 ? ly - 1 : 0) * FA + lx].rgb;
      half3 cS = gY[(ly < FA - 1 ? ly + 1 : FA - 1) * FA + lx].rgb;
      gE[c0] = cmaaEdge0(o, cW, cN, cE, cS);
      GroupMemoryBarrierWithGroupSync();
      if (!inner) return;
      half eL = gE[c0].x, eT = gE[c0].y;
      half eL_u = gE[c0 - FA].x, eL_ur = gE[c0 - FA + 1].x, eL_dr = gE[c0 + 1].x;
      half eT_d = gE[c0 + FA].y, eL_d = gE[c0 + FA].x, eL_dr2 = gE[c0 + FA + 1].x;
      half eT_d2 = gE[(ly + 2 < FA ? ly + 2 : FA - 1) * FA + lx].y;
      half zH = max(min(eL_u, eL_dr), min(eL, eL_ur));
      half wT = eT * (1.0h - 0.85h * eT_d) * 0.25h * max(zH, 0.5h * max(eL, eL_dr));
      half zHd = max(min(eL, eL_dr2), min(eL_d, eL_dr));
      half wB = eT_d * (1.0h - 0.85h * eT_d2) * 0.25h * max(zHd, 0.5h * max(eL_d, eL_dr2));
      half eT_l = gE[c0 - 1].y, eT_ld = gE[c0 + FA - 1].y, eT_rd = gE[c0 + FA].y;
      half eL_r = gE[c0 + 1].x, eT_r = gE[c0 + 1].y, eT_rd2 = gE[c0 + FA + 1].y;
      half eL_r2 = gE[ly * FA + (lx + 2 < FA ? lx + 2 : FA - 1)].x;
      half zV = max(min(eT_l, eT_rd), min(eT, eT_ld));
      half wL = eL * (1.0h - 0.85h * eL_r) * 0.25h * max(zV, 0.5h * max(eT, eT_rd));
      half zVr = max(min(eT, eT_rd2), min(eT_r, eT_rd));
      half wR = eL_r * (1.0h - 0.85h * eL_r2) * 0.25h * max(zVr, 0.5h * max(eT_r, eT_rd2));
      half wH = max(wT, wB), wV = max(wL, wR);
      if (wH >= wV) { o = lerp(o, (wT >= wB) ? cN : cS, min(wH, 0.40h)); }
      else { o = lerp(o, (wL >= wR) ? cW : cE, min(wV, 0.40h)); }
    } else {
      if (!inner) return;
      o = applyFxaa3x3(o, gY[c0 - FA].rgb, gY[c0 + FA].rgb, gY[c0 - 1].rgb, gY[c0 + 1].rgb,
                       gY[c0].a, gY[c0 - FA].a, gY[c0 + FA].a, gY[c0 - 1].a, gY[c0 + 1].a,
                       gY[c0 - FA - 1].a, gY[c0 - FA + 1].a, gY[c0 + FA - 1].a, gY[c0 + FA + 1].a);
    }
  }
  if (OUT_IMG != 0) {
    outImg[uint2(px, py)] = float4(float3(o), 1.0);
  } else if (OUT8 != 0) {
    uint3 q = uint3(half3(o * 255.0h + 0.5h));
    if (BGRA != 0) q = q.zyx;
    outB.Store(i * 4, q.x | (q.y << 8) | (q.z << 16) | (255u << 24));
  } else {
    uint3 h = f32tof16(float3(o));
    outB.Store2(i * 8, uint2(h.x | (h.y << 16), h.z | (0x3C00u << 16)));
  }
}
