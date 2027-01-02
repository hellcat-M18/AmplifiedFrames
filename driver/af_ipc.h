#pragma once
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace af {

struct DriverConfig {
  bool enabled = true;
  std::string mode = "passthrough";  // passthrough | copy_passthrough | double_blend | d3d12_blend | fg
  std::string realVdDll = R"(C:\Program Files\Virtual Desktop Streamer\OpenVRDriver\bin\win64\driver_VirtualDesktop.dll)";
  int netSize = 0;  // fg: square network size; 0 (default, 2026-12-05) = half the eye texture, multiple of 64
  std::string fgModel = "spire_1_7";  // fg: the model, <repo>/models/fg/<fgModel>.{json,bin} (2026-12-05: spire_1_4; 2026-12-06: spire_1_5; 2026-12-08: spire_1_6 = g16+ctx+tflow2+t_in; 2026-12-27: spire_1_7 = coarse multi_corr, Vulkan only)
  std::string fgBackend = "auto";  // fg: auto (prefers Vulkan when fg_vk_spv exists) | vulkan | d3d12
  std::string vkQueue = "async";   // vulkan queue family: async (dedicated compute) | gfx (graphics+compute); restart to apply
  // sr (2026-12-05): 2x super-resolution, on its own switch on top of passthrough / copy_passthrough / fg (fg + sr: the
  // frame is generated at the app's resolution, then the generated and the real frame are both upscaled). The blend
  // modes ignore it.
  std::string srPath = "compat";   // SR path: compat | matrix (only if verified, af_gpu_check.h); restart to apply
  bool srEnabled = false;
  std::string srModel = "vass_1_3_tanfxaa";  // sr: <repo>/outputs/sr_native/<srModel> or <repo>/models/sr/<srModel> (2026-12-27: vass_1_3_tanfxaa = mfsr_k=2; prev vass_1_1_tanfxaa)
  // sr (2026-12-06): the output size, as a factor of the HMD driver's recommended eye size (SteamVR's 100 %). SR runs at
  // 2x and the driver resamples it down to this (antialiased, linear light) instead of leaving a 2x texture to the
  // compositor; an eye texture already at least this size is not upscaled. 0 = always 2x (before 2026-12-06).
  float srOutScale = 1.0f;
  // Input render scale as total pixel ratio relative to the HMD's recommended eye size (0.25 .. 1.00).
  // When SR is enabled and < 1.0, GetRecommendedRenderTargetSize reports rec * sqrt(srInputScale).
  float srInputScale = 1.0f;
  float srRcas = 0.0f;  // sr: user-requested additive RCAS sharpening (0.0 .. 1.0, applied only when SR is enabled)
  std::string captureDir;  // fg: empty = <repo>/models/captures, found from the driver DLL's place in dist/
  float staticRule = 0.01f;
  // fg on/off (2026-12-04): aggressive / balanced = on under 90 % / 75 % of the refresh rate | adaptive = on at 60 fps or slower
  std::string fgPolicy = "balanced";
  float fgAlpha = -1.0f;  // fg: time of the generated frame between n-1 (0) and n (1); < 0 = from VD's pacing (auto)
  // while the SteamVR dashboard is open present every frame once (no generated frame). The layer count could not tell
  // the dashboard (vrcompositor adds a 2nd layer at other times too), so the GUI asks SteamVR (IsDashboardVisible).
  bool fgOffDashboard = false;
  // jitter (2026-12-14): a sub-pixel rotation added to the HMD pose VD reports (Halton(2,3), jitterPhases phases,
  // advanced once per Present), so the app renders each frame from a slightly different direction (temporal AA needs
  // the sample positions to move). Amplitude in eye-texture pixels at the centre (the jitter spans +-jitterPx / 2);
  // 0 = off. Only while SR is on; paused while the dashboard is open. VD's reprojection removes it (2026-12-26).
  float jitterPx = 0.0f;
  int jitterPhases = 8;
  bool dashboardVisible = false;  // runtime state from the GUI (IPC "dashboard_visible" only, never from config.json)
  bool poseTrace = false;  // record the last 20 s and write them when the dashboard opens (af_pose_trace.h)
  // test (2027-01-01): does VD use the pose of every layer, or layer 0's for all? From 3 to 15 s after the dashboard closes
  // the overlays' pose is turned by this many degrees every other second; their picture stays as it is
  float overlayPoseTest = 0.0f;
  // 2027-01-02: while every frame goes to VD twice, the overlays (SteamVR's layer 1) are drawn into our two pictures instead
  // of being handed over as a layer: VD does not look at that layer's pose, and overlays shook along with the head
  bool overlayMerge = true;
  // 2027-01-02: the part of the picture the headset's stencil hides (black) gets the colours at its edge: it comes into view
  // when the headset turns an old frame after the head (fast turns, low frame rates), and its black flickered there
  bool edgeFill = true;
  // 2027-01-03: fg + sr upscales each of the app's frames once, and FG moves the upscaled frames; false = the generated frame is
  // upscaled as well (SR twice per app frame). Less GPU time, about 55 .. 85 MB more VRAM at 2688 x 2688
  bool srOnce = true;
  bool queueDrain = true;   // drop one frame when the app's frames always wait in SteamVR's queue (af_queue_drain.h)
  float stallTestS = 0.0f;  // test: every so many seconds PostPresent takes 108 ms longer, what brings that state about
  bool verboseLog = false;
};

struct RuntimeStats {
  std::atomic<uint64_t> presentCount{0};
  std::atomic<uint64_t> outPresentCount{0};
  std::atomic<uint64_t> submitLayerCount{0};
  std::atomic<uint64_t> newFrameCount{0};
  std::atomic<uint64_t> repeatFrameCount{0};
  std::atomic<uint64_t> swapSetCount{0};
  std::atomic<uint64_t> fgGeneratedCount{0};

  std::atomic<uint32_t> width{0};
  std::atomic<uint32_t> height{0};
  std::atomic<uint32_t> recWidth{0};
  std::atomic<uint32_t> recHeight{0};
  std::atomic<uint32_t> srOutWidth{0};
  std::atomic<uint32_t> srOutHeight{0};
  std::atomic<uint32_t> dxgiFormat{0};
  std::atomic<uint32_t> sampleCount{1};
  std::atomic<uint32_t> textureFlags{0};
  std::atomic<uint32_t> layersLastFrame{0};
  std::atomic<uint32_t> hasDepthLayer{0};
  std::atomic<uint32_t> activeComponentKind{0};  // 0=none, 1=DirectMode, 2=VirtualDisplay
  std::atomic<uint32_t> fgActive{0};

  std::atomic<double> presentFps{0.0};
  std::atomic<double> outPresentFps{0.0};
  std::atomic<double> newFrameFps{0.0};
  std::atomic<double> presentIntervalMs{0.0};
  std::atomic<double> passthroughOverheadUs{0.0};
  std::atomic<double> fgTimeMs{0.0};
  std::atomic<double> srTimeMs{0.0};
};

class IpcHub {
 public:
  static IpcHub& instance();

  void start();
  void stop();

  void log(const char* fmt, ...);
  void logVerbose(const char* fmt, ...);
  /** Test harnesses (no start()): also print log lines to stdout; onLine sees each message first. */
  void setEcho(bool v, void (*onLine)(const char*) = nullptr) { echo_ = v, onLine_ = onLine; }

  DriverConfig config();
  /** Test harnesses (no start()). */
  void setConfigForTest(const DriverConfig& c, const std::string& dataDir) {
    std::lock_guard<std::mutex> lk(cfgMu_);
    cfg_ = c;
    appDataDir_ = dataDir;
  }
  void reloadConfigFromDisk();
  RuntimeStats& stats() { return stats_; }
  void requestSnapshot() { snapshotReq_.store(true, std::memory_order_relaxed); }
  bool takeSnapshotRequest() { return snapshotReq_.exchange(false, std::memory_order_relaxed); }

  const std::string& processTag() const { return procTag_; }
  const std::string& appDataDir() const { return appDataDir_; }

 private:
  IpcHub() = default;
  ~IpcHub();
  IpcHub(const IpcHub&) = delete;
  IpcHub& operator=(const IpcHub&) = delete;

  void workerLoop();
  void handleCommandLine(const std::string& line);
  std::string formatStatsJson();
  void appendLogLineLocked(const std::string& line);

  std::mutex cfgMu_;
  DriverConfig cfg_;

  RuntimeStats stats_;

  std::mutex logMu_;
  FILE* logFile_ = nullptr;
  std::vector<std::string> pendingLines_;

  std::atomic<bool> echo_{false};
  void (*onLine_)(const char*) = nullptr;  // tests: each message of log()
  std::atomic<bool> snapshotReq_{false};
  std::atomic<bool> started_{false};
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::string procTag_;
  std::string pipeName_;
  std::string appDataDir_;
};

}  // namespace af
