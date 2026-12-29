#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace af {

struct ConvLayerSpec {
  int cin = 0;
  int cout = 0;
  int k = 3;
  int s = 1;
  int p = 1;
  std::string act;   // "none", "lrelu", "tanh_snorm8"
  float slope = 0.1f;
  bool quantized = false;
  float qin = 0.0f;  // input quantization scale (divided by qin, clamped -127..127)
  std::vector<float> inScale;  // optional per-input-group scale (e.g. gamma layer 0)

  // Raw weights from .bin (float32), plus packed formats ready for GPU upload:
  std::vector<float> wFloat;    // [cout, cin, k, k]
  std::vector<float> bias;      // [cout]
  std::vector<float> wScale;    // [cout] (only when quantized)
  std::vector<float> totScale;  // [cout] = qin * wScale[oc] (padded to multiple of 4)

  // Packed INT8 weights: for each og in 0..ceil(cout/4)-1, tap in 0..k*k-1, wg in 0..ceil(cin/4)-1:
  // 4 uint32 words (one per output channel in the group of 4), each packing 4 consecutive input channels.
  std::vector<uint32_t> wPackedI8;  // size = cout4 * k*k * cin4 * 4
};

struct SpireModelData {
  std::string name;
  bool temporal = false;
  bool temporalAllLevels = false;
  uint32_t gateLevelMask = 0;
  float temporalGateMargin = 0.02f;
  float staticRule = 0.01f;
  int levels = 5;  // L0..L4 (s = 4, 8, 16, 32, 64)

  // 4 alpha layers (shared across all 5 levels and both frames):
  //   [0] 1->4 k=3 s=2 lrelu (float)
  //   [1] 4->4 k=3 s=1 lrelu (i8)
  //   [2] 4->12 k=3 s=2 lrelu (i8)
  //   [3] 12->12 k=3 s=1 tanh_snorm8 (i8)
  ConvLayerSpec alpha[4];

  // 4 gamma_c layers (shared across L4, L3, L2):
  //   [0] 9->16 k=3 s=1 lrelu (i8, qin=1/127)
  //   [1] 16->16 k=3 s=1 lrelu (i8)
  //   [2] 16->16 k=3 s=1 lrelu (i8)
  //   [3] 16->2 k=3 s=1 none (float)
  ConvLayerSpec gammaC[4];
  // SPIRE 1.7 (2026-12-27): coarse bicorr carries the stride-2 ring (multi_corr), gammaC[0] is 17(20)->16
  bool gcMultiCorr = false;

  // 3 gamma layers (shared across L1, L0):
  //   [0] 39(or 42)->gammaCh k=3 s=1 lrelu (i8, in_scale=[1,1,1,0.25,1,(1)])
  //   [1] gammaCh->gammaCh k=3 s=1 lrelu (i8)
  //   [2] gammaCh->6 k=3 s=1 none (float)
  ConvLayerSpec gamma[3];
  int gammaCh = 8;
  bool hasTFlow = false;

  // Optional ContextBranch for gamma.0 (in1, down1, down2, bot, up1, out):
  bool hasGammaCtx = false;
  ConvLayerSpec gammaCtx[6];

  // RefineUp layers (s=4):
  //   stem: 50->16 k=1 s=1 lrelu (float, fused with refine_up_in; optional t_in bias weight)
  //   body0: 16->16 k=3 s=1 lrelu (i8)
  //   ctx[0..5]: optional ContextBranch after body0 (takes stem output)
  //   body1: 16->16 k=3 s=1 lrelu (i8)
  //   out: 16->20 k=1 s=1 none (float, fused with body1 or standalone)
  ConvLayerSpec refineStem;
  bool refineTIn = false;
  float refineTWeight[16]{};
  ConvLayerSpec refineBody[2];
  bool hasRefineCtx = false;
  ConvLayerSpec refineCtx[6];
  ConvLayerSpec refineOut;
  int refineR = 2;       // up_flow/up_mask pixel-shuffle factor (2)
  float upMaskBias = 0.5f;

  // Luma coefficients (from ops[0]: 2*LUMA, bias=-1)
  float lumaW[3] = {0.598f, 1.174f, 0.228f};
  float lumaB = -1.0f;

  /** Load directly from <modelBase>.json and <modelBase>.bin (e.g. "models/fg/spire_1_5"),
   *  or from a directory containing spire_1_5.json / spire_1_5.bin (fallback: spire_1_4, spire_1_3). */
  static SpireModelData load(const std::string& modelPath);
};

}  // namespace af
