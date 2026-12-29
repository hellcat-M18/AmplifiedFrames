#pragma once
#include "common.h"
#include "spire_model.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace af {

struct NativeConfig {
  std::string modelPath = "models/fg/spire_1_5";
  std::wstring cacheDir;  // empty = default %LOCALAPPDATA%\AmplifiedFrames\dxil_cache (or dxil_cache)
  int W = 0, H = 0;       // network resolution (multiples of 64; 0 = infer from texSize / 2)
  int OW = 0, OH = 0;     // texture resolution (default 2*W x 2*H)
  int eyes = 2;
  std::string queue = "compute", priority = "high";
  bool featCache = true;
  int pairSlots = 1;
  bool verify = false;
  float rule = -1.0f;     // < 0 uses model.staticRule
};

/** Native D3D12 SPIRE 1.3 frame-interpolation engine (no capture.json / Tint HLSL). */
class NativeFgEngine {
 public:
  NativeConfig cfg;
  SpireModelData model;

  int W = 0, H = 0, OW = 0, OH = 0;
  float rule = 0.01f;

  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q, compQ;
  D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  std::unique_ptr<Fence> fence, compFence;
  std::unique_ptr<Dxc> dxc;

  void load();
  void createDevice(const LUID* adapterLuid = nullptr);
  void adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type,
                   ID3D12CommandQueue* compQueue = nullptr);
  void createResources();
  void createPipelines();
  void createTextures(const std::vector<uint8_t>* prevImg = nullptr, const std::vector<uint8_t>* curImg = nullptr);
  /** 2026-12-13: drops set i's resources (its textures and buffers; the index stays, empty). The queue must be idle. */
  void releaseSet(int i) {
    if (i >= 0 && i < (int)texSets.size()) texSets[i] = TexSet{};
  }
  int addExternalSet(ID3D12Resource* const ringIn[2][2], ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);
  // fg_vsync: up to kVsPairs network pairs (shown / running / queued) over kVsRings raw frames
  static constexpr int kVsPairs = 3;
  static constexpr int kVsRings = 4;
  int addExternalVsyncSet(ID3D12Resource* const ringIn[2][kVsRings], ID3D12Resource* const pairPrevIn[kVsPairs][2],
                          ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);
  void selectSet(int i);
  void createFrameObjects();

  // ---- execution
  uint64_t submitFrame(int slot, int parity, bool ingest, float alpha = 0.5f, bool doComposite = true, int pair = 0,
                       int ringIdx = -1);
  uint64_t submitCompositeOnly(int slot, int parity, float alpha, int pair = 0, int ringIdx = -1, int setIdx = -1);
  void readTimes(int slot, uint64_t ts[6]);

  // ---- verification helpers (when cfg.verify = true)
  void uploadPlanarInput(int eye, const std::vector<uint8_t>& in0Bytes, const std::vector<uint8_t>& in1Bytes);
  void advanceVerifyFlow(int pair);
  void resetVerifyHistory();
  std::vector<float> readVerifyFlow(int eye);
  std::vector<float> readVerifyMask(int eye);
  std::vector<float> readFlowGrid(int eye);
  std::vector<uint8_t> readOutTex(int eye);

  // ---- stats
  int lastBarriers = 0;
  size_t totalGpuBytes = 0;

 private:
  struct LayerOff {
    uint32_t w = 0, b = 0, s = 0;
    float invQ = 0.0f;
  };
  struct TexSet {
    ComPtr<ID3D12DescriptorHeap> heap;
    ComPtr<ID3D12Resource> ring[2][2], outTex[2];
    ComPtr<ID3D12Resource> vsRing[2][kVsRings], vsPrev[kVsPairs][2];
    int OW = 0, OH = 0;
    bool external = false;
    bool vsync = false;
  };

  // Constant/weight buffer + offsets
  ComPtr<ID3D12Resource> constRes;
  LayerOff offAlpha[4], offGammaC[4], offGamma[3], offGammaCtx[6], offRefStem, offRefBody[2], offRefCtx[6], offRefOut;
  uint32_t offRefTWeight = 0;

  // Texture resources (Texture2DArray across eyes / slices)
  ComPtr<ID3D12Resource> pyrTex;         // R16_FLOAT, 5 mips, 2*eyes slices
  ComPtr<ID3D12Resource> featTex[5];     // R8G8B8A8_TYPELESS (SINT UAV / SNORM SRV), 3*2*eyes slices
  ComPtr<ID3D12Resource> dInitTex;       // R32G32_FLOAT, W/64 x H/64 (Tinit output)
  ComPtr<ID3D12Resource> dLvlTex[5];     // R32G32_FLOAT: [4]=W/64, [3]=W/32, [2]=W/16, [1]=W/8 (L4..L1 outputs)
  ComPtr<ID3D12Resource> dGatedTex[4];   // R32G32_FLOAT: [1..3] gated d inputs for L1..L3
  ComPtr<ID3D12Resource> dpTex;          // R32G32_FLOAT, W/4 x H/4, 4 mips (L0..L3 warped prev flow)
  ComPtr<ID3D12Resource> pfTex;          // R16G16B16A16_FLOAT for L1->L0 pass_ch, eyes slices
  ComPtr<ID3D12Resource> flowGridTex[kVsPairs + 1]; // R32G32_FLOAT: [p]=pair p, [kVsPairs]=prev_flow (zero)
  ComPtr<ID3D12Resource> flowDeltaS2[kVsPairs]; // R16G16B16A16_FLOAT, W/2 x H/2, eyes slices
  ComPtr<ID3D12Resource> maskDeltaS2[kVsPairs]; // R16_FLOAT, W/2 x H/2, eyes slices

  // Aliased scratch buffer (16 MB range suballocated across non-overlapping phases)
  ComPtr<ID3D12Resource> scratchBuf;
  uint64_t offA0 = 0, offA1 = 0, offA2 = 0;
  uint64_t strideA0 = 0, strideA1 = 0, strideA2 = 0;
  uint64_t offGc0 = 0, offGc1 = 0, offGc2 = 0;
  uint64_t strideGc = 0;
  uint64_t offGIn = 0, offGCtxIn = 0, offG0 = 0, offG1 = 0;
  uint64_t strideGIn = 0, strideGCtxIn = 0, strideG0 = 0, strideG1 = 0;
  uint64_t offRStem = 0, offRB0 = 0;
  uint64_t strideRef = 0, strideRefB0 = 0;
  uint64_t offGCtx1 = 0, offGCtx2 = 0, offGCtx4A = 0, offGCtx4B = 0;
  uint64_t offRCtx1 = 0, offRCtx2 = 0, offRCtx4A = 0, offRCtx4B = 0;
  uint64_t strideCtx1 = 0, strideCtx2 = 0, strideCtx4A = 0, strideCtx4B = 0;

  // Verification buffers (only allocated when cfg.verify = true)
  ComPtr<ID3D12Resource> verifyInBuf[2][2];
  ComPtr<ID3D12Resource> verifyOutBuf;
  uint64_t verifyFlowEyeStride = 0, verifyMaskOff = 0, verifyMaskEyeStride = 0;

  // External / internal texture sets & descriptors
  std::vector<TexSet> texSets;
  int curSet = -1;
  UINT incr = 0;

  // Contiguous descriptor block offsets inside each TexSet's shader-visible heap (P = kVsPairs):
  //   pyrUav (5 UAVs: mip0..4), pyrSrv (1 SRV: all 5 mips), featUav[0..4] (5 x 1 UAV: SINT),
  //   tinitSrv[0..P] ((P+1) x 2 SRVs: flowGrid[idx], feat[4] SNORM),
  //   dOutUav[0..4] (5 x 1 UAV: [0]=dInitTex, [1..4]=dLvlTex[1..4]),
  //   wbSrv[0..4] (5 x 3 SRVs: feat[l] SNORM, dInForLevel(l), pfTex),
  //   dInSrv[0..4] (5 x 1 SRV: [0]=dInitTex, [1..4]=dLvlTex[1..4]), gammaOutUav (2 UAVs: dLvlTex[1], pfTex),
  //   flowOutUav[p] (P x 2 UAVs: flowGrid[pair], pfTex), refStemSrv[p] (P x 2 SRVs: pyrTex, flowGrid[pair]),
  //   refTailUav[p] (P x 2 UAVs: flowDeltaS2[pair], maskDeltaS2[pair]),
  //   verifySrv[p] (P x 3 SRVs: flowGrid[pair], flowDeltaS2[pair], maskDeltaS2[pair]),
  //   external composite/ingest blocks (kExtBlocks x 7 SRVs) + 2 out UAVs
  static constexpr int kBlkPyrUav = 0;
  static constexpr int kBlkPyrSrv = 5;
  static constexpr int kBlkFeatUav = 6;
  static constexpr int kBlkTinitSrv = 11;
  static constexpr int kBlkDOutUav = kBlkTinitSrv + (kVsPairs + 1) * 2;
  static constexpr int kBlkWbSrv = kBlkDOutUav + 5;           // 5 x 4 SRVs: feat[l], dIn, pfTex, dpTex
  static constexpr int kBlkWbGatedSrv = kBlkWbSrv + 20;       // 3 x 4 SRVs: l=1..3 using dGatedTex[l]
  static constexpr int kBlkDInSrv = kBlkWbGatedSrv + 12;      // 5 x 1 SRV: [0]=dInitTex, [1..4]=dLvlTex[1..4]
  static constexpr int kBlkDInGatedSrv = kBlkDInSrv + 5;      // 3 x 1 SRV: l=1..3 dGatedTex[l]
  static constexpr int kBlkDpUav = kBlkDInGatedSrv + 3;       // 4 UAVs: dpTex mip0..3
  static constexpr int kBlkDpSrv = kBlkDpUav + 4;             // 1 SRV: dpTex all 4 mips
  static constexpr int kBlkTgateSrv = kBlkDpSrv + 1;          // 3 x 3 SRVs: l=1..3 (feat[l], dLvlTex[l+1], dpTex)
  static constexpr int kBlkGateUav = kBlkTgateSrv + 9;        // 3 UAVs: l=1..3 dGatedTex[l]
  static constexpr int kBlkGammaOutUav = kBlkGateUav + 3;
  static constexpr int kBlkFlowOutUav = kBlkGammaOutUav + 2;
  static constexpr int kBlkRefStemSrv = kBlkFlowOutUav + kVsPairs * 2;
  static constexpr int kBlkRefTailUav = kBlkRefStemSrv + kVsPairs * 2;
  static constexpr int kBlkVerifySrv = kBlkRefTailUav + kVsPairs * 2;
  static constexpr int kBlkExtBase = kBlkVerifySrv + kVsPairs * 3;
  static constexpr int kExtBlocks = kVsPairs * kVsRings;  // >= 2 (legacy parity blocks)
  static constexpr int kBlkExtOut = kBlkExtBase + kExtBlocks * 7;
  static constexpr int kHeapTotal = kBlkExtOut + 2;

  // Unified root signature + pipelines
  ComPtr<ID3D12RootSignature> rs;
  ComPtr<ID3D12PipelineState> psoIngestPyr, psoIngestPyr2x, psoIngestPlanar;
  ComPtr<ID3D12PipelineState> psoAlphaC0, psoAlphaC1, psoAlphaC2, psoAlphaC3;
  ComPtr<ID3D12PipelineState> psoPrepareDp0, psoTemporalGate;
  ComPtr<ID3D12PipelineState> psoTinit, psoWarpBicorr, psoConvI8_16, psoConvI8_16S2, psoGammaCOut;
  ComPtr<ID3D12PipelineState> psoWarpBicorrPack, psoGamma0, psoGamma0_16, psoGamma1, psoGammaOut, psoGammaOut16;
  ComPtr<ID3D12PipelineState> psoCtxUp1, psoCtxOutAdd;
  ComPtr<ID3D12PipelineState> psoRefineStem, psoRefineTail, psoComposite, psoVerifyOut;

  // Frame objects
  ComPtr<ID3D12CommandAllocator> alloc[2], compAlloc[4];
  ComPtr<ID3D12GraphicsCommandList> cl, compCl;
  uint64_t compFenceVal[4] = {};
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> tsRb;

  int prevFlowIdx = kVsPairs;  // index into flowGridTex[] holding previous frame's flow_grid (kVsPairs: zero)
  bool hasPrevFlow = false;
  int lastCurFeatSlot = 1;  // 0 or 1: which slot holds the previous frame's cur features

  void checkDeviceFeatures();
  void populateInternalDescriptors(ID3D12DescriptorHeap* h);
  D3D12_GPU_DESCRIPTOR_HANDLE descAt(const TexSet& ts, int i) const;
  void uavBarriers(ID3D12GraphicsCommandList* c, ID3D12Resource* const* res, int n);
  void externalBarriers(ID3D12GraphicsCommandList* c, bool in, int pair, int ringIdx, bool needOut, int setIdx);
  void recordComposite(ID3D12GraphicsCommandList* c, int parity, float alpha, int pair, int ringIdx, int setIdx);
  void recordContextBranch(ID3D12GraphicsCommandList* c, UINT w1, UINT h1, const LayerOff ctxOff[6],
                           const ConvLayerSpec ctxSpec[6], uint64_t inOff, uint64_t inStride, uint64_t hOff,
                           uint64_t hStride, uint64_t outOff, uint64_t outStride, uint64_t c1Off, uint64_t c2Off,
                           uint64_t c4aOff, uint64_t c4bOff, float invQNext);
  void oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn);
};

}  // namespace af
