#pragma once
#define NOMINMAX
#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace af {

class NativeFgEngine;
class NativeSrEngine;
class NativeSrUnetEngine;
class NativeDispUnetEngine;
class VkSr;

using Microsoft::WRL::ComPtr;

// D3D12 side of the bridge (2026-12-03, AGENTS.md task 2-1): runs work on textures that the D3D11 bridge shares
// with NT handles, ordered against the D3D11 immediate context by one shared fence, with GPU-side waits only:
//
//   D3D11: ingest copy into ring -> Signal(v1) ................................ Wait(v2) -> copy out -> Present
//   D3D12:                          Wait(v1) -> pass (reads ring, writes out) -> Signal(v2)
//
// The pass is a 50/50 blend (d3d12_blend) or the FG engine (fg: engine/core FgEngine on this device and queue,
// loaded on a worker thread by startFg so that Present never waits for the shader compilation).
// Shared textures are kept in COMMON between frames (transitions in and out inside each command list).
class D3D12Stage {
 public:
  using LogFn = std::function<void(const char*)>;

  /** One set of opened shared textures (one bridge size slot): ring[eye][parity] read (w x h),
   *  out[eye] written (outW x outH). */
  struct Target {
    uint32_t w = 0, h = 0;
    uint32_t outW = 0, outH = 0;
    bool sr = false;  // 2026-12-13: SR runs ring -> out (also at 1x); the blend / FG-only passes need !sr
    DXGI_FORMAT viewFmt = DXGI_FORMAT_UNKNOWN;
    int fgSet = -1;  // the FG engine's texture set for ring[2][2]
    uint32_t fgGen = 0;  // the FG engine generation fgSet belongs to (the engine is rebuilt when the eye size changes)
    int srSet = -1;  // the D3D12 SR engine's texture set for ring[2][2] (and mid[2] when present) -> out[2]
    uint32_t srGen = 0;  // the D3D12 SR engine generation srSet belongs to (bumped on SR reload)
    int vkSet = -1;  // 2026-12-20: shared Vulkan backend (VkSr) texture set for FG and/or SR
    uint32_t vkGen = 0;
    ComPtr<ID3D12Resource> ring[2][2], out[2];
    // fg + sr (2026-12-05): w x h texture the FG engine writes the generated frame into (out is 2w x 2h), then SR
    // upscales it into out. Null when out has the ring's size.
    ComPtr<ID3D12Resource> mid[2];
    // sr + downscale (2026-12-06): out is smaller than 2w x 2h (the HMD's recommended size), so SR writes into these
    // 2w x 2h textures (not shared) and a linear-light antialiased resample (kDown12) writes out. Made by
    // ensureSr2 at the first frame of a D3D12 SR engine; null otherwise.
    ComPtr<ID3D12Resource> sr2[2];
    // per eye: [ring0 SRV, ring1 SRV, out UAV]; then [6] sr2[0] SRV, [7] sr2[1] SRV, [8] sr2[1] SRV again (the SRV
    // table has 2 entries); [9 + 2p + e] the UNet engine's hist[p][e] (_SRGB view for 8-bit sRGB), [13] = [12] again
    bool downFromHist = false;  // 2026-12-08: the resample reads the engine's kept output (sr2 unused, not written)
    ComPtr<ID3D12DescriptorHeap> heap;
    // 2026-12-19: the bridge's NT handles (duplicated, closed with the target) for the Vulkan kern SR, which imports
    // them when it first runs on this target (srSet / srGen as for the D3D12 engines)
    HANDLE ringNt[2][2] = {}, midNt[2] = {}, outNt[2] = {};
    // SR once per app frame (2027-01-03): the upscaled real frames (outW x outH) by ring parity, instead of mid. Vulkan only.
    HANDLE realNt[2][2] = {};
    bool once() const { return realNt[0][0] != nullptr; }
    ~Target() {
      for (auto& r : realNt)
        for (HANDLE h : r)
          if (h) CloseHandle(h);
      for (auto& r : ringNt)
        for (HANDLE h : r)
          if (h) CloseHandle(h);
      for (HANDLE h : midNt)
        if (h) CloseHandle(h);
      for (HANDLE h : outNt)
        if (h) CloseHandle(h);
    }
  };

  D3D12Stage();  // out of line: NativeFgEngine is incomplete here
  ~D3D12Stage();
  /** Creates the D3D12 device on dev11's adapter, compute queue, and shared fence. */
  bool init(ID3D11Device* dev11, LogFn log);
  void shutdown();
  bool ready() const { return ready_; }

  /** Opens the NT handles (D3D11 textures with MISC_SHARED_NTHANDLE); viewFmt is the UNORM view format. */
  std::shared_ptr<Target> open(HANDLE ring[2][2], HANDLE out[2], uint32_t w, uint32_t h, DXGI_FORMAT viewFmt) {
    return open(ring, out, w, h, w, h, viewFmt);
  }
  std::shared_ptr<Target> open(HANDLE ring[2][2], HANDLE out[2], uint32_t w, uint32_t h, uint32_t outW, uint32_t outH,
                               DXGI_FORMAT viewFmt, HANDLE mid[2] = nullptr, int sr = -1,  // sr -1: out != in
                               HANDLE (*real)[2] = nullptr);

  ID3D11Fence* fence11() const { return fence11_.Get(); }
  uint64_t nextValue() { return ++fenceValue_; }

  /** Queues the blend: waits for waitValue on the GPU, blends ring[e][0], ring[e][1] into out[e], signals
   *  signalValue. Does not wait on the CPU (except for a command allocator still in flight 4 frames back). */
  bool blend(Target& t, uint64_t waitValue, uint64_t signalValue);

  /** Starts loading the FG engine from a capture directory on a worker thread. Called every frame: when capDir
   *  (its name carries the network size) differs from the loaded engine's for kFgReloadFrames calls in a row (the eye
   *  size changed in SteamVR, 2026-12-06), the engine is dropped and loaded again for it. staticRule < 0 keeps the
   *  capture's own. */
  void startFg(const std::string& capDir, float staticRule, const std::string& backend = "");
  void setVkQueue(const std::string& q) { vkQueueMode_ = (q == "gfx") ? 1 : (q == "async") ? 0 : -1; }
  /** SR path (af_vk_sr.h setSrPath); used when the Vulkan device is created. */
  void setSrPath(const std::string& p) { srPath_ = p; }
  bool fgStarted() const { return fgState_ != 0; }
  /** 2026-12-16: an engine is loading on its worker thread (unloadEngines would wait for it). */
  bool enginesLoading() const { return fgState_ == 1 || srState_ == 1; }
  bool enginesLoaded() const { return fgState_ != 0 || srState_ != 0; }
  /** Drops the FG and SR engines (their weights, buffers and every target's sets); startFg / startSr load them again.
   *  Waits for the queue. The targets keep their set ids, which the generation counters mark as stale. */
  void unloadEngines();
  bool fgReady() const { return fgState_ == 2; }
  bool fgFailed() const { return fgState_ == 3; }
  /** Queues one interpolation: waits waitValue, interpolates at time alpha between ring[e][1 - parity] (previous
   *  frame) and ring[e][parity] (current) into out[e], signals signalValue. False (nothing queued) when the engine
   *  is not ready or failed. With t.mid (fg + sr) the frame is generated into mid[e] and then upscaled into out[e]
   *  (both engines must be ready). */
  bool interpolate(Target& t, int parity, float alpha, uint64_t waitValue, uint64_t signalValue);
  /** SR once (targets with realNt): for the next interpolate. prevUv[e]: uv in the current pose -> uv in the previous real
   *  frame as it was drawn (row-major, h22 = 1); turned: the ring's previous frame was turned to the current pose. */
  void setOncePrev(const float prevUv[2][8], bool turned);

  /** Starts loading the SR engine from an exported model directory on a worker thread (reloads on srDir change). */
  void startSr(const std::string& srDir);
  bool srStarted() const { return srState_ != 0; }
  bool srReady() const { return srState_ == 2; }
  bool srFailed() const { return srState_ == 3; }
  /** Loading this model failed (Present thread, as startSr). Another model name is tried again. */
  bool srFailedFor(const std::string& srDir) const { return srState_ == 3 && srSpec_ == srDir; }
  /** Sets per-eye recurrent SR motion homography (row-major 3x3: output px t -> t-1, corner origin) and current frame
   *  jitter in input eye px for next SR pass. */
  void setSrMotion(const float m[2][9], bool reset, float jx = 0.0f, float jy = 0.0f, float rcas = 0.0f);
  /** 2026-12-19: the SR engine is the Vulkan kern engine (meta.json arch "kern_vk"). */
  bool srIsVulkan() const { return ready_ && srState_ == 2 && srIsVk_; }
  /** 2026-12-20: the FG engine is the Vulkan SPIRE engine (fg/vulkan). */
  bool fgIsVulkan() const { return ready_ && fgState_ == 2 && fgIsVk_; }
  /** Queues one 2x SR pass: waits waitValue, upscales ring[e][parity] (w x h) into out[e] (2w x 2h; or into sr2[e]
   *  and then resampled to out[e] when out is smaller), signals signalValue. False when the engine is not ready or
   *  failed, or out is not larger than the ring. */
  bool upscaleRing(Target& t, int parity, uint64_t waitValue, uint64_t signalValue);
  bool lastSrTimes(double outMs[4]);
  /** 2026-12-26: pure engine-only GPU time in ms for the most recent FG / SR run, excluding game GPU draw time,
   *  shared-fence handoffs, input/output copies and Present/PostPresent pacing. */
  bool lastFgOnlyMs(double& ms);
  bool lastSrOnlyMs(double& ms);
  /** True when the most recent interpolate / upscaleRing actually queued an SR pass (not FG-only or failed). */
  bool lastSubmittedSr() const { return lastSubmittedSr_; }
  /** 2026-12-13: drops t's sets from the engines (they held t's textures and their own buffers for good: every
   *  SteamVR resolution change left one more set of each). Call with the queue idle, before t is released. */
  void releaseTarget(Target& t);
  /** SR I/O profile (2026-12-08) of the upscaleRing pass that signalled signalValue: GPU time from after the shared
   *  fence wait to the end of the SR (and the resample), and the CPU time upscaleRing spent waiting (SR slot,
   *  command allocators). 1 = read, 0 = not done on the GPU yet, -1 = not recorded / overwritten. */
  int srPassTimes(uint64_t signalValue, double& gpuMs, double& cpuWaitMs, double* downMs = nullptr);

  /** CPU wait until the queue is idle (before the bridge drops a slot whose textures the queue may still use). */
  void waitIdle();
  /** GPU timestamps of the last network run converted to QPC ms (start, after the stages, end); false until its fence
   *  completed. */
  bool lastNetTimes(double outMs[6]);
  uint64_t completedValue() const { return fence12_ ? fence12_->GetCompletedValue() : 0; }

 private:
  bool createPipeline();
  /** Records one SR pass (input block inIdx: 0/1 = ring parity, 2 = mid) on the queue, after what is queued. */
  template <class Engine>
  bool submitSrEngine(Engine& g, Target& t, int inIdx, uint64_t signalValue);
  /** 12/12 DispUNetSR: straight to out (any scale, no 2x texture and no resample). */
  bool submitDisp(Target& t, int inIdx, uint64_t signalValue);
  bool submitSr(Target& t, int inIdx, uint64_t signalValue);
  /** 12/19 Vulkan kern SR: ring (parity 0/1) or FG mid (parity 2) -> out on the Vulkan queue. When fgWaitValue != 0,
   *  waits on vkFgFence_ instead of fence12_, then signals fence12_ with signalValue. */
  bool upscaleVk(Target& t, int parity, uint64_t waitValue, uint64_t signalValue, uint64_t fgWaitValue = 0);
  /** 12/20 Vulkan FG (and optional Vulkan SR in the same submit). */
  bool ensureVkSet(Target& t);
  VkSr* ensureVk();
  void dropFgLocked();
  bool interpolateVk(Target& t, int parity, float alpha, uint64_t waitValue, uint64_t signalValue, bool thenSr);
  bool ensureSr2(Target& t);
  /** Records the sr2 -> out resample (t.sr2 set) on the queue, after what is queued. */
  bool submitDown(Target& t, uint64_t signalValue, int histParity = 0);
  /** Queues a list holding only timestamp q of srTsHeap_ (resolve: also resolves q-1, q into srTsRb_). */
  bool stampSr(UINT q, uint64_t signalValue, bool resolve);
  /** Next command allocator / list (waits, bounded, for the one recorded kAllocs lists ago). */
  ID3D12GraphicsCommandList* beginList(uint64_t signalValue);
  void log(const char* fmt, ...);

  bool ready_ = false;
  LogFn log_;
  ComPtr<ID3D12Device> dev_;
  ComPtr<ID3D12CommandQueue> q_;
  ComPtr<ID3D12Fence> fence12_;
  ComPtr<ID3D11Fence> fence11_;
  HANDLE fenceHandle_ = nullptr;
  // 12/20: secondary shared fence ordering D3D12 FG (mid write) -> Vulkan SR (mid read)
  ComPtr<ID3D12Fence> vkFgFence_;
  ComPtr<ID3D12Fence> idleFence_;  // waitIdle's own
  uint64_t idleValue_ = 0;
  HANDLE vkFgFenceHandle_ = nullptr;
  uint64_t vkFgVal_ = 0;
  HANDLE ev_ = nullptr;
  uint64_t fenceValue_ = 0;
  static constexpr int kAllocs = 8;  // 2026-12-08: 4 -> 8 (up to 3 lists per SR frame with the profile stamps)
  ComPtr<ID3D12CommandAllocator> alloc_[kAllocs];
  uint64_t allocValue_[kAllocs] = {};
  int allocIdx_ = 0;
  ComPtr<ID3D12GraphicsCommandList> cl_;
  ComPtr<ID3D12RootSignature> rs_;
  ComPtr<ID3D12PipelineState> pso_;
  ComPtr<ID3D12PipelineState> psoDown_;
  UINT incr_ = 0;

  std::unique_ptr<NativeFgEngine> fg_;
  std::thread fgThread_;
  std::atomic<int> fgState_{0};  // 0 not started, 1 loading, 2 ready, 3 failed
  bool fgIsVk_ = false;
  bool fgForceD3d12_ = false;
  std::string fgBackend_;
  std::string srPath_ = "compat";
  int vkQueueMode_ = 0;  // 0 async compute (default), 1 graphics+compute, -1 env
  std::string fgCap_;            // capDir of the engine loaded (or loading)
  std::string fgPendCap_;        // a different capDir asked for, and for how many calls in a row
  int fgPendCount_ = 0;
  static constexpr int kFgReloadFrames = 45;
  uint32_t fgGen_ = 1;           // bumped on each reload; Targets with another fgGen add their set again
  uint64_t fgSlotValue_[2] = {};  // the engine fence value of the last frame recorded with each slot
  int fgSlot_ = 0;
  int lastNetSlot_ = -1;
  uint64_t lastNetValue_ = 0;

  std::unique_ptr<NativeSrEngine> sr_;
  std::unique_ptr<NativeSrUnetEngine> srUnet_;
  bool srIsUnet_ = false;
  std::unique_ptr<NativeDispUnetEngine> srDisp_;
  bool srIsDisp_ = false;
  bool lastSubmittedSr_ = false;
  std::mutex vkMtx_;
  std::unique_ptr<VkSr> vk_;
  uint32_t vkGen_ = 1;
  bool srIsVk_ = false;
  std::string srSpec_;
  std::thread srThread_;
  std::atomic<int> srState_{0};  // 0 not started, 1 loading, 2 ready, 3 failed
  uint32_t srGen_ = 1;
  uint64_t srSlotValue_[2] = {};
  int srSlot_ = 0;
  int lastSrSlot_ = -1;
  uint64_t lastSrValue_ = 0;
  // SR I/O profile (2026-12-08): three timestamps per pass (start, resample start, end), kSrProf passes in a ring
  int srDownQ_ = -1;
  bool srDownStamped_ = false;
  static constexpr int kSrProf = 8;
  ComPtr<ID3D12QueryHeap> srTsHeap_;
  ComPtr<ID3D12Resource> srTsRb_;
  double srTsFreq_ = 0.0;
  struct SrProf {
    uint64_t value = 0;  // signalValue of the pass, 0 = none
    double cpuWaitMs = 0.0;
  };
  SrProf srProf_[kSrProf];
  int srProfIdx_ = 0;
  double srCpuWaitMs_ = 0.0;  // CPU waits inside the current upscaleRing
  float srM_[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  bool srReset_ = true;
  float srJx_ = 0.0f, srJy_ = 0.0f, srRcas_ = 0.0f;
  float oncePrevUv_[2][8] = {{1, 0, 0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0}};
  bool onceTurned_ = false;
};

}  // namespace af
