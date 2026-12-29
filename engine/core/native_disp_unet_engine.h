#pragma once
#include "native_sr_engine.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace af {

/** Native D3D12 DispUNetSR (2026-12-12): any-scale SR straight to the display size (t3_luma family: luma in, a luma
 *  residual on the Catmull-Rom base out). Shaders: sr/native/disp_unet_shaders.hlsl (SEP_IO), the same passes as
 *  sr/native/disp_unet_bench.cpp --dec fuse --cell2 --fs8. fp16 by default, INT8 with AF_DISP_I8=1. */
class NativeDispUnetEngine {
 public:
  SrConfig cfg;

  int f2 = 8, f4 = 16, nEnc = 1, nBot = 2;
  size_t totalGpuBytes = 0;
  bool i8 = false;
  /** 12/12: the t3_luma family (luma in, one luma residual) or RGB (12 ch in and out, e.g. rgb_rcas075) */
  bool luma = true;
  /** 12/12: the decoder reads the base pass's RGB planes (cur) instead of computing the Catmull-Rom again (fuse) */
  bool decCur = true;

  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q;
  D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  std::unique_ptr<Fence> fence;
  std::unique_ptr<Dxc> dxc;

  void load();
  void createDevice(const LUID* adapterLuid = nullptr);
  void adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type = D3D12_COMMAND_LIST_TYPE_COMPUTE);
  /** Uploads the weights (no pipelines yet: they depend on the texture set's scale and format). */
  void createResources();

  /** Registers an external texture set: per eye in (w x h) -> out (outW x outH), any scale >= 1 (the bottom convs of
   *  the nearest r in meta.bot_r). in1 / extra are optional (in0 instead); pick one at submit with inIdx 0..2.
   *  Compiles the set's pipelines (DXIL cache). */
  /** 2026-12-13: drops set i's resources (its textures and buffers; the index stays, empty). The queue must be idle. */
  void releaseSet(int i) {
    if (i >= 0 && i < (int)texSets.size()) texSets[i] = TexSet{};
  }
  int addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2], ID3D12Resource* const extra[2],
                     ID3D12Resource* const out[2], int w, int h, int outW, int outH, DXGI_FORMAT viewFmt);

  /** Sets per-eye recurrent homography (frame t display px -> frame t-1 display px, corner origin); reset drops history. */
  void setRecMotion(const float m[2][9], bool reset);
  /** Sets current frame pose jitter in input eye-texture pixels (removed by baseAt / catrom). */
  void setJitter(float jx, float jy);
  bool hasHistory() const { return histDiff; }

  /** Records and submits one frame (both eyes) on slot 0 / 1; the IO textures go COMMON -> ... -> COMMON. */
  uint64_t submit(int slot, int setIdx, int inIdx);
  /** GPU ms of the last completed run on slot: [base, entry..bottom, decoder + head, total]. */
  bool readTimesMs(int slot, double outMs[4]) const;
  /** The scale the set runs at (the nearest of meta.bot_r). */
  float setScale(int setIdx) const { return texSets.at(setIdx).r; }

 private:
  struct Layer {
    int w = -1, b = -1, a = -1, t = -1, q = -1, s = -1, o = -1;
  };
  struct Pass {
    std::string name;
    ID3D12PipelineState* pso = nullptr;
    int a = -1, b = -1, fs = -1, out = -1;  // indices into TexSet::bufs (-1: a dummy)
    uint32_t gx = 1, gy = 1, gz = 2;
  };
  struct TexSet {
    int w = 0, h = 0, outW = 0, outH = 0;
    float r = 1.0f;
    uint32_t consts[33] = {};
    std::vector<ComPtr<ID3D12Resource>> bufs;  // fs, g0, g1, q0, q1
    std::vector<D3D12_RESOURCE_STATES> state;
    ComPtr<ID3D12Resource> inRes[3][2];
    ComPtr<ID3D12Resource> outRes[2];
    ComPtr<ID3D12Resource> histRes[2];
    bool histValid = false;
    bool sampleMode = false;
    ComPtr<ID3D12DescriptorHeap> heap;  // per input block b (8 descriptors): [in0, in1, hist0, hist1, out0, out1, hist0, hist1]
    std::vector<Pass> passes;
  };

  std::string metaText;
  std::vector<uint8_t> weightsBin;
  std::map<std::string, Layer> layers;
  std::vector<std::pair<float, std::map<std::string, Layer>>> botR;
  bool skip1 = false, bilin = false, histDiff = false;
  float recM[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  bool recReset = true;
  float jitX = 0.0f, jitY = 0.0f;

  ComPtr<ID3D12Resource> wBuf, dummyR, dummyW;
  ComPtr<ID3D12RootSignature> rs;
  std::map<std::string, ComPtr<ID3D12PipelineState>> psos;
  std::string hlsl;

  ComPtr<ID3D12CommandAllocator> alloc[2];
  ComPtr<ID3D12GraphicsCommandList> cl;
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> tsRb;
  double gpuFreq = 0.0;
  UINT incr = 0;
  static constexpr int kTs = 16;  // timestamps per slot (passes + 1)
  int nTs[2] = {0, 0};
  std::vector<int> tsGroup;  // per pass: 0 base, 1 net, 2 decoder (of the last submitted set)

  std::vector<TexSet> texSets;

  ID3D12PipelineState* pso(std::vector<std::string> defs);
  void checkDeviceFeatures();
  void oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn);
};

}  // namespace af
