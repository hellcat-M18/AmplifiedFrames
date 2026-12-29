#pragma once
#include "common.h"
#include "json.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace af {

struct SrConfig {
  std::string modelDir = "outputs/sr_native/s16x6_g3_rep_qat";
  std::wstring cacheDir;  // empty = default %LOCALAPPDATA%\AmplifiedFrames\dxil_cache (or dxil_cache)
  int eyes = 2;
};

/** Native D3D12 RenderSR 2x super-resolution engine (INT8 dot4add_i8packed, Texture2D I/O). */
class NativeSrEngine {
 public:
  SrConfig cfg;

  int F = 0, C4 = 0, L = 0, headGroups = 1;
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

  /** Registers an external input/output texture set (w x h input -> 2w x 2h output).
   *  in1 and extra are optional (fallback to in0 if null); select them at submit via inIdx (0, 1, 2). */
  /** 2026-12-13: drops set i's resources (its textures and buffers; the index stays, empty). The queue must be idle. */
  void releaseSet(int i) {
    if (i >= 0 && i < (int)texSets.size()) texSets[i] = TexSet{};
  }
  int addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2], ID3D12Resource* const extra[2],
                     ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);

  /** Records and submits one SR pass for all eyes using slot (0 or 1), setIdx, and input block inIdx (0..2). */
  uint64_t submit(int slot, int setIdx, int inIdx, bool transitionIO = true);

  /** Returns GPU pass timings in ms from the last completed run on slot: [entry, body_sum, head, total]
   *  (total includes the recurrent passes). */
  bool readTimesMs(int slot, double outMs[4]) const;

  // ---- Recurrent mode (TaaRecSR, meta.json "rec", 2026-12-07): the output of each submit is kept per texture set and
  // eye, warped to the next frame and blended in (sr_shaders.hlsl section 6).
  bool rec = false;
  int blendFeat = 0, blendConv = 0;
  float recAlphaMin = 0.0f, recMargin = 0.0f, recCorr = 0.0f;

  /** Recurrent mode: for the next submit, per eye the homography (row-major 3 x 3) that maps output pixel positions
   *  (corner origin) of the new frame to the previous frame, or reset = start again from the upscaled input (also
   *  done by itself on the first frame of a texture set). */
  void setRecMotion(const float m[2][9], bool reset);
  /** Recurrent mode: forget the history of a texture set (the next submit starts from the upscaled input). */
  void resetHistory(int setIdx);
  /** Recurrent mode, for tests: s (the single-frame SR) and the kept output of the last frame of a texture set, as
   *  planar f32 (3 x 2h x 2w). Waits for the queue to go idle. */
  void readRecDump(int setIdx, int eye, std::vector<float>& s, std::vector<float>& y);
  /** Recurrent mode: GPU time of the recurrent passes of the last completed run on slot, and optionally per pass
   *  [warp, first blend conv, other blend convs, output conv + TAA]. */
  bool readRecMs(int slot, double& ms, double passMs[4] = nullptr) const;

 private:
  struct TexSet {
    int w = 0, h = 0;
    uint32_t gw = 0, gh = 0, pw = 0, ph = 0;
    uint64_t featBytes = 0;
    ComPtr<ID3D12Resource> feat[2];
    ComPtr<ID3D12Resource> inRes[3][2];
    ComPtr<ID3D12Resource> outRes[2];
    ComPtr<ID3D12DescriptorHeap> heap;  // [in0(2), in1(2), extra(2), out(2)]
    // recurrent mode: Z (s + warped history, f16), H (kept output, RGBA f16), blend features (f16); per eye strides
    ComPtr<ID3D12Resource> z, hist, bfeat[2];
    uint64_t zBytes = 0, hBytes = 0, bBytes = 0;
    bool histValid = false;
  };

  std::vector<uint8_t> cbBlob;
  uint64_t offEntry = 0, offHead = 0;
  std::vector<uint64_t> offBody;
  uint64_t offTaa = 0;
  std::vector<uint64_t> offBlend;
  ComPtr<ID3D12PipelineState> pHeadRec, pWarp, pBconv0, pBconv, pTaa;
  ComPtr<ID3D12Resource> warpUp;  // 2 slots x 256 B of WarpCB, persistently mapped
  uint8_t* warpMap = nullptr;
  float recM[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  bool recReset = false;
  static constexpr int kTs = 8;  // timestamps per slot

  int bodyPx = 1, bodyUnroll = 0, bodyWgX = 16, bodyWgY = 8;
  int entryI8Dot4 = 1, entryPx = 1;
  int headNlI8 = 1, headUnroll = 1, headWgX = 32, headWgY = 8;

  ComPtr<ID3D12Resource> cbuf;
  ComPtr<ID3D12RootSignature> rs;
  ComPtr<ID3D12PipelineState> pEntry, pBody, pHead;

  ComPtr<ID3D12CommandAllocator> alloc[2];
  ComPtr<ID3D12GraphicsCommandList> cl;
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> tsRb;
  double gpuFreq = 0.0;
  UINT incr = 0;

  std::vector<TexSet> texSets;

  void checkDeviceFeatures();
  void loadRec(const Json& meta, const uint8_t* wb);
  void oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn);
};

}  // namespace af
