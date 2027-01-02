#pragma once
// Shared Vulkan backend for Amplified Frames driver (2026-12-19 SR, 2026-12-20 FG):
// Hosts both sr/vulkan (kern_vk) and fg/vulkan (SPIRE 1.3-1.6) on one Vulkan device/queue (the D3D12 stage's adapter
// by LUID), ordered against the D3D11 bridge by the D3D12 stage's shared fence (imported as a timeline semaphore):
//
//   FG only (Vulkan):    wait v1 -> FG (ring -> out) -> signal v2
//   FG + SR (Vulkan):    wait v1 -> FG (ring -> mid) -> memBarrier -> SR (mid -> out) -> signal v2
//   SR only (Vulkan):    wait v1 -> SR (ring -> out) -> signal v2
//   SR once (2027-01-03): wait v1 -> SR (ring[cur] -> real[cur]) -> FG (flow from the ring; real -> out) -> signal v2;
//                        without FG: SR (ring[cur] -> real[cur]). The real frame is real[cur] itself.
//   FG(D3D12)+SR(Vk):    wait fgSem(midVal) -> SR (mid -> out) -> signal v2
//
// Errors throw std::runtime_error.
#define NOMINMAX
#include <windows.h>
#include <dxgi.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace af {

class VkSr {
 public:
  using LogFn = std::function<void(const char*)>;
  VkSr();
  ~VkSr();
  /** Initializes the Vulkan device on luid and imports fenceNt (and optional fgFenceNt). When modelDir/spvDir are
   *  non-empty, also loads the SR model immediately. queueMode: 0 = async compute, 1 = graphics+compute, -1 = env. */
  void init(const LUID& luid, HANDLE fenceNt, const std::string& modelDir, const std::string& spvDir, LogFn log,
            HANDLE fgFenceNt = nullptr, int queueMode = -1);
  /** Before init(): "matrix" = that path if the stored check (af_gpu_check.h) says it works, else compat; "force-matrix" /
   *  "force-compat" = without asking the check (tests); anything else = compat. srSpvDir: the shaders the check has to match. Fixed for the device's life (the extension is a device creation choice). */
  void setSrPath(const std::string& path, const std::string& srSpvDir);
  bool hasIntDot() const;

  // SR lifecycle (can be loaded/unloaded independently of FG on the same device)
  void initSr(const std::string& modelDir, const std::string& spvDir);
  void unloadSr();
  bool srLoaded() const;

  // FG lifecycle (SPIRE 1.3-1.6 via fg/vulkan on the same device & queue)
  void initFg(const std::string& modelPath, int w, int h, float staticRule, const std::string& spvDir);
  void unloadFg();
  bool fgLoaded() const;

  /** Imports one bridge slot's textures (NT handles, not taken) for w x h -> outW x outH; -1 when the format is not
   *  RGBA8 / BGRA8. mid (optional): FG output at w x h (with SHADER_RESOURCE | UNORDERED_ACCESS) used when FG+SR runs
   *  or when submit() is called with parity == 2. real (optional, instead of mid): the upscaled real frames, outW x outH,
   *  by parity; the set then runs SR once per app frame: submit() writes real[e][parity] instead of out[e], submitFg(thenSr)
   *  does that first and then makes the generated frame in out[e] from real[e][0..1] (real[e][parity ^ 1]: the last one). */
  int addSet(HANDLE ring[2][2], HANDLE out[2], uint32_t w, uint32_t h, uint32_t outW, uint32_t outH, DXGI_FORMAT fmt,
             HANDLE mid[2] = nullptr, HANDLE (*real)[2] = nullptr);
  void releaseSet(int set);

  /** Queues one SR frame: waits waitValue (or fgWaitValue on fgFence when non-zero), upscales ring[e][parity] (or
   *  mid[e] when parity == 2) into out[e], signals signalValue. */
  bool submit(int set, int parity, uint64_t waitValue, uint64_t signalValue, const float m[2][9], bool reset,
              float jx = 0.0f, float jy = 0.0f, uint64_t fgWaitValue = 0, float rcas = 0.0f);

  /** Queues one FG frame (and optionally SR right after in the SAME command buffer and submit): waits waitValue on
   *  the shared fence, runs FG into out[e] (or mid[e] when thenSr), optionally runs SR mid[e] -> out[e], signals
   *  signalValue. once (sets with real only): per eye the homography uv in the current pose -> uv in real[e][parity ^ 1],
   *  and whether ring[e][parity ^ 1] was turned to the current pose (its alpha then 0 where there was nothing to take). */
  struct Once {
    float prevUv[2][8] = {{1, 0, 0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0}};
    bool turned = false;
  };
  bool submitFg(int set, int parity, float alpha, uint64_t waitValue, uint64_t signalValue, bool thenSr,
                const float m[2][9], bool reset, float jx = 0.0f, float jy = 0.0f, float rcas = 0.0f,
                const Once* once = nullptr);

  void waitIdle();
  /** GPU ms of the last completed frame per mode (0 when not known yet). */
  double lastGpuMs() const { return lastGpuMs_; }
  double lastFgGpuMs() const { return lastFgGpuMs_; }
  double lastFgSrGpuMs() const { return lastFgSrGpuMs_; }
  /** Pure engine-only GPU times (timestamps around FG recordInto / SR recordEyes on the Vulkan queue, after the
   *  shared-fence semaphore wait: excludes game GPU draw time, cross-API fence waits, copies and Present pacing).
   *  Updated independently: FG+SR in one submit updates both lastFgPureGpuMs() and lastSrPureGpuMs(). */
  double lastFgPureGpuMs() const { return lastFgPureMs_; }
  double lastSrPureGpuMs() const { return lastSrPureMs_; }
  /** Polls completed submissions and updates the GPU-time fields above (non-blocking). */
  void pollGpuTimes();
  /** Start and end GPU timestamps of the most recent submitFg() in QPC ms (false until completed). */
  bool lastFgTimes(double& startQpcMs, double& endQpcMs);
  std::string describe() const;
  std::string describeFg() const;

 private:
  struct Impl;
  void pollTimestampsImpl();
  std::unique_ptr<Impl> d_;
  double lastGpuMs_ = 0.0;
  double lastFgGpuMs_ = 0.0;
  double lastFgSrGpuMs_ = 0.0;
  double lastFgPureMs_ = 0.0;
  double lastSrPureMs_ = 0.0;
};

}  // namespace af
