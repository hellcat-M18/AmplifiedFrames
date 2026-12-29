#pragma once
#include "native_sr_engine.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace af {

/** Native D3D12 RecUNetSR 2x recurrent super-resolution engine (INT8 mini U-Net + HW-sampled TAA). */
class NativeSrUnetEngine {
 public:
  SrConfig cfg;

  int f2 = 16, f4 = 24, nEnc = 2, nBot = 2, headGroups = 3;
  float alphaMin = 0.05f;
  /** 2026-12-08: head + TAA in one pass (sTex stays in LDS). Off with the environment variable AF_SR_NOFUSE=1. */
  bool fuseHeadTaa = true;
  std::vector<float> actScale;
  size_t totalGpuBytes = 0;

  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q;
  D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  std::unique_ptr<Fence> fence;
  std::unique_ptr<Dxc> dxc;

  void load();
  void createDevice(const LUID* adapterLuid = nullptr);
  void adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type = D3D12_COMMAND_LIST_TYPE_COMPUTE);
  void createResources();
  void createPipelines();

  /** Registers an external input/output texture set (w x h input -> 2w x 2h output). */
  /** 2026-12-13: drops set i's resources (its textures and buffers; the index stays, empty). The queue must be idle. */
  void releaseSet(int i) {
    if (i >= 0 && i < (int)texSets.size()) texSets[i] = TexSet{};
  }
  int addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2], ID3D12Resource* const extra[2],
                     ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);

  /** Sets per-eye homography (row-major 3x3: new output px -> previous output px, corner origin) for the next submit. */
  void setRecMotion(const float m[2][9], bool reset);
  void resetHistory(int setIdx);
  /** 2026-12-08: the set's output textures are not written (fused path only): the caller reads the kept output
   *  (histTex(set, lastHistParity(set), eye), R8G8B8A8_TYPELESS, left in NON_PIXEL_SHADER_RESOURCE) instead. */
  void setHistOnly(int setIdx, bool v) { texSets.at(setIdx).histOnly = v; }
  ID3D12Resource* histTex(int setIdx, int parity, int eye) const { return texSets.at(setIdx).hist[parity][eye].Get(); }
  /** Parity of the hist the last submit wrote. */
  int lastHistParity(int setIdx) const { return texSets.at(setIdx).histParity ^ 1; }

  uint64_t submit(int slot, int setIdx, int inIdx, bool transitionIO = true);
  bool readTimesMs(int slot, double outMs[4]) const;
  /** Per-pass split of readTimesMs' last part: [0] head (or fused head+taa), [1] taa (0 when fused). */
  bool readHeadTaaMs(int slot, double outMs[2]) const;
  /** Dumps s (sTex RGB) and kept output (hist) of the last submitted frame as planar f32 (3 x 2h x 2w). */
  void readRecDump(int setIdx, int eye, std::vector<float>& s, std::vector<float>& y);

 private:
  struct SlotDesc {
    uint64_t offset = 0;
    uint64_t size = 0;
  };
  struct TexSet {
    int w = 0, h = 0;
    uint32_t gw = 0, gh = 0, pw = 0, ph = 0, plane = 0;
    uint32_t qw = 0, qh = 0, qpw = 0, qph = 0, qplane = 0;
    uint64_t feat2Bytes = 0, feat4Bytes = 0;
    ComPtr<ID3D12Resource> feat2[2], feat4[2];
    ComPtr<ID3D12Resource> sTex[2];
    ComPtr<ID3D12Resource> hist[2][2];  // [parity][eye]
    ComPtr<ID3D12Resource> inRes[3][2];
    ComPtr<ID3D12Resource> outRes[2];
    // [0..23]: 6 blocks of 4 SRVs (in[bIdx][0..1], hist[prev][0..1])
    // [24..31]: 2 blocks of 4 SRVs (sTex[0..1], hist[prev][0..1])
    // [32..35]: 4 UAVs (sTex[0..1], sTex[0..1])
    // [36..43]: 2 blocks of 4 UAVs (outRes[0..1], hist[cur][0..1])
    ComPtr<ID3D12DescriptorHeap> heap;
    int histParity = 0;
    bool histValid = false;
    bool histOnly = false;
  };

  std::array<SlotDesc, 8> slotsMeta{};  // entry, enc0, enc1, down, bot0, bot1, dec, head
  std::vector<uint8_t> weightsBin;

  ComPtr<ID3D12Resource> staticCb;
  std::array<uint64_t, 8> staticOff{};
  ComPtr<ID3D12Resource> dynCb;
  uint8_t* dynMap = nullptr;
  uint64_t dynStride = 0, offDynEntry = 0, offDynHead = 0, offDynTaa = 0;

  ComPtr<ID3D12RootSignature> rs;
  ComPtr<ID3D12PipelineState> pInitHist, pEntry, pBody, pDown, pBot, pDec, pHead, pTaa, pHeadTaa, pHeadTaaHist;

  ComPtr<ID3D12CommandAllocator> alloc[2];
  ComPtr<ID3D12GraphicsCommandList> cl;
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> tsRb;
  double gpuFreq = 0.0;
  UINT incr = 0;
  std::vector<TexSet> texSets;
  static constexpr int kTs = 5;

  float recM[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  bool recReset = false;

  void checkDeviceFeatures();
  void oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn);
};

}  // namespace af
