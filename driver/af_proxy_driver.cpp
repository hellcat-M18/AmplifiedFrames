#define NOMINMAX
#include <windows.h>

#include <openvr_driver.h>

#include "af_d3d11_bridge.h"
#include "af_ipc.h"
#include "af_pose_trace.h"
#include "af_queue_drain.h"
#include "paths.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdio>
#include <share.h>

namespace {

using namespace vr;

/** This DLL's own file (UTF-8). */
std::string dllPath() {
  HMODULE self = nullptr;
  GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)&dllPath, &self);
  wchar_t p[MAX_PATH] = {};
  GetModuleFileNameW(self, p, MAX_PATH);
  return af::utf8Of(p);
}

// fg: the capture the FG engine loads. Default root: <repo>/models/captures, the driver DLL being
// <repo>/dist/driver_amplified_frames/bin/win64/driver_amplified_frames.dll. Only its name is used now (the native
// engine runs any size that is a multiple of 64): <fgModel>_<W>x<H>. The network size is net_size when set, else
// (net_size 0, 2026-12-05) half the eye texture (w x h) rounded to a multiple of 64, the scale SPIRE was trained at.
std::string fgCaptureDir(const af::DriverConfig& cfg, uint32_t w, uint32_t h) {
  auto half64 = [](uint32_t v) { return std::max<uint32_t>(64, (v / 2 + 32) / 64 * 64); };
  const uint32_t nw = cfg.netSize > 0 ? (uint32_t)cfg.netSize : half64(w);
  const uint32_t nh = cfg.netSize > 0 ? (uint32_t)cfg.netSize : half64(h);
  std::string root = cfg.captureDir;
  if (root.empty()) {
    root = dllPath();
    for (int i = 0; i < 5; i++) root = root.substr(0, root.find_last_of("\\/"));  // dll, win64, bin, driver_..., dist
    root += "\\models\\captures";
  }
  return root + "\\" + cfg.fgModel + "_" + std::to_string(nw) + "x" + std::to_string(nh);
}

double qpcMsNow() {
  static LARGE_INTEGER freq = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return f;
  }();
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
}

// 2026-12-07: whether pid is vrcompositor.exe (its own frames as layer 0: loading, SteamVR home / dashboard without an
// app frame). Cached per pid.
std::unordered_map<uint32_t, bool> g_compositorPids;  // af_pose_trace_test adds its stand-in
bool isCompositorPid(uint32_t pid) {
  auto& cache = g_compositorPids;
  if (!pid) return false;
  if (auto it = cache.find(pid); it != cache.end()) return it->second;
  bool comp = false;
  if (HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
    wchar_t path[MAX_PATH] = {};
    DWORD n = MAX_PATH;
    if (QueryFullProcessImageNameW(h, 0, path, &n)) {
      const wchar_t* name = wcsrchr(path, L'\\');
      comp = _wcsicmp(name ? name + 1 : path, L"vrcompositor.exe") == 0;
    }
    CloseHandle(h);
  }
  cache[pid] = comp;
  af::IpcHub::instance().log("layer owner pid=%u compositor=%d", pid, comp ? 1 : 0);
  return comp;
}

// 2026-12-03: the real HMD display component (set when SteamVR asks for it), for the raw projection of the fg warp
IVRDisplayComponent* g_realDisplay = nullptr;

// sr (2026-12-06): the output size for an eye texture w x h. SR runs at 2x; the result goes to the compositor at the
// HMD driver's recommended size times scale (resampled down on D3D12), so the compositor's warp samples it near 1:1
// instead of skipping SR pixels (temporal jaggies). An eye texture already that large is not upscaled (out = in);
// scale 0 or no recommended size = 2x. The height keeps the eye texture's aspect; both even.
void srOutputSize(float scale, uint32_t w, uint32_t h, uint32_t& outW, uint32_t& outH) {
  static uint32_t recW = 0, recH = 0;
  if (!recW && g_realDisplay) {
    g_realDisplay->GetRecommendedRenderTargetSize(&recW, &recH);
    af::IpcHub::instance().log("SR output: recommended eye size %ux%u", recW, recH);
  }
  outW = w * 2u;
  outH = h * 2u;
  if (scale <= 0.0f || !recW || !recH) return;
  const uint32_t tw = ((uint32_t)(recW * scale + 1.0f)) & ~1u;
  if (tw >= outW) return;
  if (tw <= w) {
    // 2026-12-13 (user: SR at 1x too): an eye texture already at the target keeps its size; SR still runs on it
    // (the slot's sr flag, Present): the Disp models were trained down to r = 1, the base is the identity and the
    // residual sharpens. Before, out = in meant a plain copy.
    outW = w;
    outH = h;
    return;
  }
  outW = tw;
  outH = ((uint32_t)((double)tw * h / w + 1.0)) & ~1u;
  if (outH <= h || outH > 2u * h) outH = outH <= h ? h + 2u : 2u * h;
}

// ---------------------------------------------------------------------------
// Pose jitter (2026-12-14; own implementation, the idea of jittering the HMD pose came from DLSSVRCHAT)
// ---------------------------------------------------------------------------
// The HMD pose VD reports to vrserver gets a sub-pixel rotation (Halton(2,3) over jitterPhases phases, the phase
// advanced once per Present), so the app renders every frame from a slightly different direction. The frame carries
// that pose to VD, whose reprojection turns it back (checked on the headset 2026-12-26; removing it on our side, in SR
// and in the submitted pose, made the picture shake). Only while SR is on and the dashboard is closed.
std::atomic<uint32_t> g_jitterFrame{0};
std::atomic<uint64_t> g_jitterApplied{0};
// the settings, set once per Present (the pose hook runs far more often than frames: no config copy there)
std::atomic<float> g_jitterPx{0.0f};  // 0 = off (also while the dashboard is open)
std::atomic<int> g_jitterPhases{8};
std::atomic<uint32_t> g_jitterEyeW{0}, g_jitterEyeH{0};  // actual cropped app eye size (0 = fallback to recommended)

double halton(uint32_t i, uint32_t b) {
  double f = 1.0, r = 0.0;
  for (; i; i /= b) {
    f /= b;
    r += f * (i % b);
  }
  return r;
}

HmdQuaternion_t qmul(const HmdQuaternion_t& a, const HmdQuaternion_t& b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

// the jitter of the current phase in actual input eye-texture pixels (x right, y down) and as tangents per pixel; false when off
bool jitterNow(float& jx, float& jy, double& tanX, double& tanY) {
  static double dx = 0.0, dy = 0.0;
  static uint32_t lastW = 0, lastH = 0;
  static bool lastFromInput = false;
  static double tpx = 0.0, tpy = 0.0;
  const float amp = g_jitterPx.load(std::memory_order_relaxed);
  const int phases = g_jitterPhases.load(std::memory_order_relaxed);
  if (amp <= 0.0f || !g_realDisplay) return false;
  if (dx == 0.0 || dy == 0.0) {
    float l = 0, r = 0, t = 0, b = 0;
    g_realDisplay->GetProjectionRaw(Eye_Left, &l, &r, &t, &b);
    if (r <= l || b <= t) return false;
    dx = (double)r - (double)l;
    dy = (double)b - (double)t;
  }
  uint32_t w = g_jitterEyeW.load(std::memory_order_relaxed);
  uint32_t h = g_jitterEyeH.load(std::memory_order_relaxed);
  const bool fromInput = (w > 0 && h > 0);
  if (!fromInput) g_realDisplay->GetRecommendedRenderTargetSize(&w, &h);
  if (!w || !h) return false;
  if (w != lastW || h != lastH || fromInput != lastFromInput) {
    lastW = w;
    lastH = h;
    lastFromInput = fromInput;
    tpx = dx / (double)w;
    tpy = dy / (double)h;
    af::IpcHub::instance().log("jitter: %.2f px over %d phases, eye %ux%u (%s), tan/px %.6f x %.6f (%.4f deg/px)", amp, phases,
                               w, h, fromInput ? "input" : "recommended", tpx, tpy, atan(tpx) * 180.0 / 3.14159265358979);
  }
  const uint32_t n = (uint32_t)std::max(1, phases);
  const uint32_t i = g_jitterFrame.load(std::memory_order_relaxed) % n + 1;
  jx = (float)((halton(i, 2) - 0.5) * amp);
  jy = (float)((halton(i, 3) - 0.5) * amp);
  tanX = tpx;
  tanY = tpy;
  return true;
}

// the pose turned by the jitter, in the head's own frame: yaw moves the picture by jx, pitch by jy
DriverPose_t jitteredPose(const DriverPose_t& p, float jx, float jy, double tanX, double tanY) {
  const double ay = atan(jx * tanX), ax = atan(jy * tanY);  // about the head's y (yaw) and x (pitch) axes
  const HmdQuaternion_t yaw{cos(ay / 2), 0.0, sin(ay / 2), 0.0}, pitch{cos(ax / 2), sin(ax / 2), 0.0, 0.0};
  const HmdQuaternion_t d = qmul(yaw, pitch);
  const HmdQuaternion_t& h = p.qDriverFromHeadRotation;
  const HmdQuaternion_t hc{h.w, -h.x, -h.y, -h.z};
  DriverPose_t o = p;
  o.qRotation = qmul(p.qRotation, qmul(qmul(h, d), hc));  // world <- driver <- head <- jitter
  return o;
}

// ---------------------------------------------------------------------------
// DirectMode Component Proxy
// ---------------------------------------------------------------------------
class ProxyDirectModeComponent : public IVRDriverDirectModeComponent {
 public:
  explicit ProxyDirectModeComponent(IVRDriverDirectModeComponent* real) : real_(real) {
    af::IpcHub::instance().stats().activeComponentKind = 1;
    af::IpcHub::instance().log("Wrapped IVRDriverDirectModeComponent (%p)", (void*)real_);
  }
  bool srRanForTest() const { return bridge_.lastWasSr(); }  // af_pose_trace_test

  ~ProxyDirectModeComponent() { shutdown(); }

  void shutdown() {
    std::lock_guard<std::mutex> lk(realMu_);
    trace_.releaseGpu();
    bridge_.releaseLocalSwapReferences();
    bridge_.shutdown();
  }

  void CreateSwapTextureSet(uint32_t unPid, const SwapTextureSetDesc_t* pDesc, SwapTextureSet_t* pOut) override {
    {
      std::lock_guard<std::mutex> lk(realMu_);
      real_->CreateSwapTextureSet(unPid, pDesc, pOut);
    }
    if (pDesc && pOut) {
      auto& ipc = af::IpcHub::instance();
      auto& st = ipc.stats();
      st.swapSetCount++;
      if (pDesc->nWidth >= st.width.load() || pDesc->nHeight >= st.height.load() || st.width.load() == 0) {
        st.width = pDesc->nWidth;
        st.height = pDesc->nHeight;
        st.dxgiFormat = pDesc->nFormat;
        st.sampleCount = pDesc->nSampleCount;
        st.textureFlags = pOut->unTextureFlags;
      }
      {
        std::lock_guard<std::mutex> lk(swapMu_);
        SwapSetInfo info{unPid, pDesc->nWidth, pDesc->nHeight, pDesc->nFormat, pDesc->nSampleCount, pOut->unTextureFlags};
        for (int i = 0; i < 3; i++) info.set[i] = pOut->rSharedTextureHandles[i];
        for (int i = 0; i < 3; i++) {
          if (pOut->rSharedTextureHandles[i]) swapByHandle_[pOut->rSharedTextureHandles[i]] = info;
        }
      }
      ipc.log("CreateSwapTextureSet pid=%u %ux%u fmt=%u samples=%u flags=0x%x handles=[0x%llx,0x%llx,0x%llx]",
              unPid, pDesc->nWidth, pDesc->nHeight, pDesc->nFormat, pDesc->nSampleCount, pOut->unTextureFlags,
              (unsigned long long)pOut->rSharedTextureHandles[0],
              (unsigned long long)pOut->rSharedTextureHandles[1],
              (unsigned long long)pOut->rSharedTextureHandles[2]);
    }
  }

  void DestroySwapTextureSet(SharedTextureHandle_t h) override {
    af::IpcHub::instance().logVerbose("DestroySwapTextureSet(0x%llx)", (unsigned long long)h);
    // 2026-12-13: the call names one handle of the set; all three were opened by the bridge (each kept the app's
    // texture alive after the app destroyed the set, ~60 MB per eye texture on every SteamVR resolution change)
    SharedTextureHandle_t set[3] = {h, 0, 0};
    {
      std::lock_guard<std::mutex> lk(swapMu_);
      if (auto it = swapByHandle_.find(h); it != swapByHandle_.end())
        for (int i = 0; i < 3; i++) set[i] = it->second.set[i] ? it->second.set[i] : set[i];
      for (auto x : set)
        if (x) swapByHandle_.erase(x);
    }
    {
      std::lock_guard<std::mutex> lk(realMu_);
      for (auto x : set)
        if (x) bridge_.forgetSharedHandle(x);
      real_->DestroySwapTextureSet(h);
    }
  }

  void DestroyAllSwapTextureSets(uint32_t unPid) override {
    af::IpcHub::instance().log("DestroyAllSwapTextureSets(pid=%u)", unPid);
    std::vector<SharedTextureHandle_t> removed;
    {
      std::lock_guard<std::mutex> lk(swapMu_);
      for (auto it = swapByHandle_.begin(); it != swapByHandle_.end();) {
        if (it->second.pid == unPid) {
          removed.push_back(it->first);
          it = swapByHandle_.erase(it);
        } else {
          ++it;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lk(realMu_);
      for (auto h : removed) bridge_.forgetSharedHandle(h);
      bridge_.dropSlotsForPid(real_, unPid);
      real_->DestroyAllSwapTextureSets(unPid);
    }
  }

  void GetNextSwapTextureSetIndex(SharedTextureHandle_t sharedTextureHandles[2], uint32_t (*pIndices)[2]) override {
    std::lock_guard<std::mutex> lk(realMu_);
    real_->GetNextSwapTextureSetIndex(sharedTextureHandles, pIndices);
    if (pIndices) {
      af::IpcHub::instance().logVerbose("GetNextSwapTextureSetIndex -> [%u, %u]", (*pIndices)[0], (*pIndices)[1]);
    }
  }

  void SubmitLayer(const SubmitLayerPerEye_t (&perEye)[2]) override {
    auto& ipc = af::IpcHub::instance();
    auto& st = ipc.stats();
    st.submitLayerCount++;

    uint32_t layerIdx = (uint32_t)queuedLayers_.size();
    LayerPair pair;
    pair.eye[0] = perEye[0];
    pair.eye[1] = perEye[1];
    queuedLayers_.push_back(pair);

    if (layerIdx == 0) {
      firstLayerTex_[0] = perEye[0].hTexture;
      firstLayerTex_[1] = perEye[1].hTexture;
      st.hasDepthLayer = (perEye[0].hDepthTexture != 0 || perEye[1].hDepthTexture != 0) ? 1u : 0u;
    }

    if (!loggedFirstSubmit_ || ipc.config().verboseLog) {
      SwapSetInfo infoL{}, infoR{};
      {
        std::lock_guard<std::mutex> lk(swapMu_);
        if (auto it = swapByHandle_.find(perEye[0].hTexture); it != swapByHandle_.end()) infoL = it->second;
        if (auto it = swapByHandle_.find(perEye[1].hTexture); it != swapByHandle_.end()) infoR = it->second;
      }
      ipc.log("SubmitLayer[%u]: L=(0x%llx %ux%u fmt=%u depth=0x%llx pred=%.4f) R=(0x%llx %ux%u fmt=%u depth=0x%llx) boundsL=[%.2f,%.2f..%.2f,%.2f]",
              layerIdx,
              (unsigned long long)perEye[0].hTexture, infoL.w, infoL.h, infoL.fmt, (unsigned long long)perEye[0].hDepthTexture,
              perEye[0].flHmdPosePredictionTimeInSecondsFromNow,
              (unsigned long long)perEye[1].hTexture, infoR.w, infoR.h, infoR.fmt, (unsigned long long)perEye[1].hDepthTexture,
              perEye[0].bounds.uMin, perEye[0].bounds.vMin, perEye[0].bounds.uMax, perEye[0].bounds.vMax);
      if (layerIdx == 0) loggedFirstSubmit_ = true;
    }
  }

  void Present(SharedTextureHandle_t syncTexture) override {
    double t0 = qpcMsNow();
    tlCur_ = TlRec{};
    tlCur_.call = t0;
    updateAlphaEstimate(t0);
    auto& ipc = af::IpcHub::instance();
    auto& st = ipc.stats();
    auto cfg = ipc.config();

    st.presentCount++;
    st.layersLastFrame = (uint32_t)queuedLayers_.size();

    bool isNewFrame = false;
    if (!queuedLayers_.empty()) {
      if (firstLayerTex_[0] != prevEye0Tex_ || firstLayerTex_[1] != prevEye1Tex_) {
        isNewFrame = true;
        st.newFrameCount++;
        winNewFrames_++;
        prevEye0Tex_ = firstLayerTex_[0];
        prevEye1Tex_ = firstLayerTex_[1];
      } else {
        st.repeatFrameCount++;
      }
    }

    double dtMs = 0.0;
    if (lastPresentMs_ > 0.0) {
      dtMs = t0 - lastPresentMs_;
      st.presentIntervalMs = dtMs;
    }
    lastPresentMs_ = t0;
    const double gapMs = (lastRec_.postE > 0.0) ? (t0 - lastRec_.postE) : -1.0;
    lastRec_.postE = 0.0;

    // 2026-12-02: a doubled call makes the next dt long by our own doing (VD paces Present #2), so only the dt after a
    // single Present shows the app's own rate. 2026-12-04: those go into singleDt_ for the on/off policy (fgPolicyStep).
    presentSeq_++;
    traceBegin(cfg, t0);
    overlayBegin(cfg, t0);
    if (dtMs > 100.0) {
      // 2026-12-05: an isolated stall (VD's 100 ms syncTexture timeout, about once per 45 s in VRChat) no longer turns
      // FG off: each one became an off for >= kOffHold frames and an on again, two visible changes of VD's pacing on
      // top of the hitch. A load shows as a very long dt or as stalls close together.
      if (dtMs > kLoadDtMs || presentSeq_ - lastStallSeq_ <= kStallWin) fgStall_ = true;
      lastStallSeq_ = presentSeq_;
    } else if (dtMs > 0.0 && lastRec_.call > 0.0 && lastRec_.dbl == 0) {
      singleDt_[singleIdx_++ % kSingleWin] = dtMs;
      if (singleCount_ < kSingleWin) singleCount_++;
      lastSingleDt_ = dtMs;
    }

    // App frame updates: the swap-set handle stays the same in VRChat, so count changes of the layer-0 render pose
    if (!queuedLayers_.empty()) {
      const HmdMatrix34_t& p = queuedLayers_[0].eye[0].mHmdPose;
      if (std::memcmp(&p, &prevAppPose_, sizeof(p)) != 0) {
        prevAppPose_ = p;
        diagAppNewCount_++;
      }
      if (queuedLayers_.size() > diagMaxLayers_) diagMaxLayers_ = queuedLayers_.size();
      if (queuedLayers_.size() > 1) {
        diagMultiLayerCount_++;
        std::lock_guard<std::mutex> lk(swapMu_);
        if (auto it = swapByHandle_.find(queuedLayers_[1].eye[0].hTexture); it != swapByHandle_.end()) diagLayer1Pid_ = it->second.pid;
      }
    }

    if (winStartMs_ == 0.0) winStartMs_ = t0;
    winPresents_++;
    double winElapsed = t0 - winStartMs_;
    if (winElapsed >= 500.0) {
      st.presentFps = (double)winPresents_ * 1000.0 / winElapsed;
      st.newFrameFps = (double)winNewFrames_ * 1000.0 / winElapsed;
      st.outPresentFps = (double)winOutPresents_.exchange(0) * 1000.0 / winElapsed;
      winStartMs_ = t0;
      winPresents_ = 0;
      winNewFrames_ = 0;
    }

    // Modes: passthrough (no bridge), copy_passthrough (the app's frame copied through our output swap set),
    // double_blend / d3d12_blend (one extra frame per app frame: a 50/50 blend on D3D11 / D3D12),
    // fg (the extra frame(s) from SPIRE on D3D12). sr (2x super-resolution on NativeSrEngine, 2026-12-05: its own
    // switch) goes with passthrough / copy_passthrough (every frame upscaled) and fg (FG at the app's resolution, then
    // the generated and the real frame both upscaled); the blend modes ignore it.
    const bool fgMode = cfg.mode == "fg";
    // an SR model that failed to load counts as off: FG goes on at the app's resolution (2026-12-29)
    const bool srOn = cfg.srEnabled && !bridge_.srFailedFor(cfg.srModel) && (fgMode || cfg.mode == "passthrough" || cfg.mode == "copy_passthrough");
    const bool doubleMode = fgMode || cfg.mode == "double_blend" || cfg.mode == "d3d12_blend";
    const bool useBridge = cfg.enabled && (cfg.mode == "copy_passthrough" || doubleMode || srOn) && !queuedLayers_.empty();
    bool handled = false;
    if (useBridge) {
      diagInCount_++;
      if (isNewFrame) diagNewCount_++;
      if (dtMs > 0.0) {
        diagSumDtMs_ += dtMs;
        if (dtMs > diagMaxDtMs_) diagMaxDtMs_ = dtMs;
      }
      if (gapMs >= 0.0) {
        diagGapCount_++;
        diagSumGapMs_ += gapMs;
        if (gapMs > diagMaxGapMs_) diagMaxGapMs_ = gapMs;
      }
    }

    SwapSetInfo layer0Info{};
    uint32_t eyeW = 0, eyeH = 0;
    bool compositorFrame = false;
    if (!queuedLayers_.empty() && (useBridge || g_jitterPx.load(std::memory_order_relaxed) > 0.0f)) {
      {
        std::lock_guard<std::mutex> lk(swapMu_);
        if (auto it = swapByHandle_.find(queuedLayers_[0].eye[0].hTexture); it != swapByHandle_.end()) {
          layer0Info = it->second;
        }
        if (auto it = swapByHandle_.find(queuedLayers_[0].eye[1].hTexture); it != swapByHandle_.end()) {
          layer0InfoR = it->second;
        } else {
          layer0InfoR = layer0Info;
        }
      }
      // 2026-12-13: layer 0's bounds = the part of the eye texture the app rendered into. SteamVR's resolution can
      // shrink that part instead of the texture (VRChat's texture stayed ~2700 when the user lowered it; FG's flow and
      // warp then ran on the whole texture, SR saw no upscale). The ring now holds only that part (eye size = the
      // part's size, for FG, SR and the warp alike) and our output is submitted with full bounds.
      eyeW = layer0Info.w;
      eyeH = layer0Info.h;
      updateCrop(queuedLayers_[0], layer0Info, layer0InfoR, eyeW, eyeH);
      if (eyeW > 0 && eyeH > 0) {
        st.width.store(eyeW, std::memory_order_relaxed);
        st.height.store(eyeH, std::memory_order_relaxed);
      }
      compositorFrame = isCompositorPid(layer0Info.pid);
      if (!compositorFrame && eyeW > 0 && eyeH > 0) {
        g_jitterEyeW.store(eyeW, std::memory_order_relaxed);
        g_jitterEyeH.store(eyeH, std::memory_order_relaxed);
      }
    }

    // 2027-01-01 (user report: the dashboard stops working): SteamVR's own pictures (the dashboard, its home) go through as
    // they are. They come at full size already, larger than the app's, and SR on them took a 3060 Ti 11.5 ms of every
    // 11.1 ms frame (compatibility path): nothing was left for SteamVR to draw with, down to 10 fps.
    const bool srMode = srOn && !compositorFrame;

    if (dropMs_ > 0.0) {
      ipc.log("queue: the next frame came %.1f ms after the dropped one", t0 - dropMs_);
      dropMs_ = 0.0;
    }
    const bool drop = useBridge && drainQueue(cfg, t0, gapMs, compositorFrame);
    bool dropped = false;
    if (useBridge) {
      uint64_t activeSlot = 0;  // the slot's id (2026-12-16: not its address, which a later slot can get again)
      lastBridgeUseMs_ = t0;
      bridgeIdleReleased_ = false;
      const bool validSrSize = !srMode || ((eyeW & 1u) == 0 && (eyeH & 1u) == 0);
      uint32_t outW = eyeW, outH = eyeH;
      if (srMode && validSrSize) srOutputSize(cfg.srOutScale, eyeW, eyeH, outW, outH);
      auto& st = af::IpcHub::instance().stats();
      st.srOutWidth.store(outW, std::memory_order_relaxed);
      st.srOutHeight.store(outH, std::memory_order_relaxed);
      if (eyeW > 0 && eyeH > 0 && validSrSize) {
        std::lock_guard<std::mutex> lk(realMu_);
        if (bridge_.ensureOutputSize(real_, eyeW, eyeH, layer0Info.fmt, layer0Info.samples, 0, outW, outH,
                                     srMode && validSrSize ? 1 : 0, layer0Info.pid)) {
          activeSlot = bridge_.currentSlotId();
          if (compositorFrame) bridge_.markCurrentSlotCompositor();
          // poses of slots the bridge dropped (at most 4 slots live)
          if (prevPosesBySlot_.size() > 4)
            for (auto it = prevPosesBySlot_.begin(); it != prevPosesBySlot_.end();)
              it = bridge_.slotAlive(it->first) ? std::next(it) : prevPosesBySlot_.erase(it);
          // 2026-12-07: the previous frame in the slot's ring is only the one just before this when the last Present
          // went through this slot. After the compositor's own frames (another slot), pass-throughs or a failed ingest
          // (e.g. back from the dashboard / VD's screen) it is seconds old, and the first generated frame mixed it in.
          const bool droppedSeq = (activeSlot != lastBridgeSlot_ || presentSeq_ != lastBridgeSeq_ + 1);
          if (droppedSeq) {
            bridge_.dropPrevFrame();
            diagPrevDrops_++;
          }
          // 2026-12-04: when the previous app frame was done on the GPU (the network starts right after the ingest
          // copy, which waits for the app's rendering): from our release (PostPresent return) = the app's own frame
          // time, and from its Present call. Logged in DIAG (rdy=, rdyCall=).
          if (netPend_.valid) {
            double nt[6];
            if (bridge_.netTimes(nt)) {
              netPend_.valid = false;
              if (netPend_.relMs > 0.0) {
                const double rel = nt[0] - netPend_.relMs;
                rdyHist_[rdyIdx_++ % kRdyWin] = rel;
                if (rdyCount_ < kRdyWin) rdyCount_++;
                diagRdyCount_++;
                diagRdySum_ += rel;
                diagRdyMin_ = std::min(diagRdyMin_, rel);
                diagRdyMax_ = std::max(diagRdyMax_, rel);
              }
              diagRdyCallSum_ += nt[0] - netPend_.callMs;
              diagRdyCallCount_++;
              // 2026-12-16: the generated frame's GPU time and when it was done after our Present call (VD cannot
              // take it before; a late one holds Present #2 and so the real frame)
              double end = nt[0];
              for (int i = 1; i < 6; i++) end = std::max(end, nt[i]);
              const double gpu = end - nt[0], ready = end - netPend_.callMs;
              trace_.setFgTimes(netPend_.callMs, nt[0], end);
              // st.fgTimeMs is updated at the end of Present from the pure FG engine-only GPU time (not here, where
              // nt on Vulkan covers the whole FG+SR command buffer including SR).
              diagNetGpuSum_ += gpu;
              diagNetGpuMax_ = std::max(diagNetGpuMax_, gpu);
              diagNetReadySum_ += ready;
              diagNetReadyMax_ = std::max(diagNetReadyMax_, ready);
              diagNetCount_++;
            } else if (t0 - netPend_.callMs > 200.0) {
              netPend_.valid = false;
            }
          }
          // 2026-12-02: ingest and output only Flush (no CPU wait for the GPU): reading VRChat's eye textures and
          // waiting for the copy on the CPU before the real Present made it wait its 100 ms timeout.
          bridge_.setNoWait(true);
          const float alpha = cfg.fgAlpha >= 0.0f ? std::min(1.0f, cfg.fgAlpha) : (float)alphaEma_;
          bridge_.setAlpha(alpha);
          // own sync (2026-12-26, fix A): never let VD touch the compositor's syncTexture (3-way AcquireSync(0) on
          // one key broke the mutex state in both vrcompositor and VD logs). ingestEyePair releases it right after
          // the ring copy, and every Present of ours to VD is gated by our own sync ring instead.
          bridge_.setGen(fgMode ? af::D3D11Bridge::Gen::Fg
                         : cfg.mode == "d3d12_blend" ? af::D3D11Bridge::Gen::D3D12Blend
                                                     : af::D3D11Bridge::Gen::D3D11Blend);
          if (fgMode) bridge_.setFgSource(fgCaptureDir(cfg, eyeW, eyeH), cfg.staticRule, cfg.fgBackend);
          if (srOn) bridge_.setSrSource(cfg.srModel);
          bridge_.setVkQueue(cfg.vkQueue);
          bridge_.setSrPath(cfg.srPath);
          if (srOn && compositorFrame) bridge_.preloadSr();  // ready when the app's first frame comes
          if (!compositorFrame && !cfg.dashboardVisible && af::IpcHub::instance().takeSnapshotRequest()) {
            bridge_.requestSnapshot();
          }
          if (!compositorFrame) {
            const double predMs = (double)queuedLayers_[0].eye[0].flHmdPosePredictionTimeInSecondsFromNow * 1000.0;
            diagPredSum_ += predMs;
            if (predMs < diagPredMin_) diagPredMin_ = predMs;
            if (predMs > diagPredMax_) diagPredMax_ = predMs;
            diagPredCount_++;
          }
          bridge_.setCrop(crop_.on, crop_.x, crop_.y);
          // a frame to drop goes this far too: SteamVR waits up to 100 ms for the driver to take the sync texture
          // (WaitForAcquire in vrcompositor.txt), which made two of the first three drops a visible hitch (2026-12-31)
          const bool ingested = bridge_.ingestEyePair(queuedLayers_[0].eye[0].hTexture, queuedLayers_[0].eye[1].hTexture, layer0Info.flags, syncTexture);
          if (ingested) trace_.picture(bridge_.device(), bridge_.context(), bridge_.currentRingView());
          if (ingested && drop) {
            bridge_.dropPrevFrame();  // lastBridgeSeq_ stays behind: the next frame starts without a previous one
            dropped = dropPost_ = true;
            dropMs_ = t0;
            ipc.log("queue: frame dropped (try %u, %u in it)", drain_.tries(), drain_.dropsOfTry());
          } else if (ingested) {
            traceOut_ = 0;
            if (trace_.on())
              bridge_.setOutputTap([this](ID3D11Texture2D* left, uint32_t index) {
                if (left) trace_.output(bridge_.device(), bridge_.context(), traceOut_, left, index);
                else trace_.outputCopied(bridge_.device(), bridge_.context(), traceOut_);
              });
            else
              bridge_.setOutputTap(nullptr);
            auto poseIt = prevPosesBySlot_.find(activeSlot);
            const bool havePrevPose = (poseIt != prevPosesBySlot_.end() && poseIt->second.valid);
            const bool aggressive = cfg.fgPolicy != "adaptive";
            // 2026-12-07: the compositor's own frames (layer 0 from vrcompositor) are not doubled (a generated one
            // made Present / PostPresent wait VD's 100 ms) and do not move the on/off policy, so FG comes back in the
            // state it had when the app's frames return.
            if (!compositorFrame) fgPolicyStep(doubleMode, aggressive, fgMode);
            else diagCompFrames_++;
            bool wantDouble = doubleMode && !compositorFrame && bridge_.hasPrevFrame() && havePrevPose && fgOn_;
            // probe frame (one Present, the next dt shows the app's own rate): adaptive, or without rdy (not fg)
            const bool probes = !aggressive || !fgMode;
            if (wantDouble && probes && ++doubledRun_ >= kDoubleProbeEvery) {
              doubledRun_ = 0;
              wantDouble = false;
            }
            if (!fgOn_) doubledRun_ = 0;
            // experiment (2026-12-06, fg_off_dashboard): no generated frame while the SteamVR dashboard is open
            if (wantDouble && cfg.fgOffDashboard && cfg.dashboardVisible) {
              wantDouble = false;
              diagSingleMulti_++;
            }
            SharedTextureHandle_t firstOut[2] = {0, 0};

            // fg (2026-12-03): VD does not reproject the extra frame with the pose submitted with it, so frame n-1 is
            // rotated to frame n's pose (rotation from the tracked poses) before SPIRE. SPIRE then only sees object
            // motion and head translation, and the generated frame shows frame n's pose and is submitted with it.
            af::D3D11Bridge::Warp warp;
            float deltaRot[2][9] = {};
            float proj[2][4] = {};
            const bool haveWarpProj = havePrevPose && warpProjection(proj);
            if (haveWarpProj) {
              for (int e = 0; e < 2; e++)
                computeEyeRot(poseIt->second.eye[e], queuedLayers_[0].eye[e].mHmdPose, deltaRot[e]);
            }
            if (wantDouble && fgMode && haveWarpProj) {
              fetchHiddenArea(t0);
              warp.on = true;
              std::memcpy(warp.proj, proj, sizeof proj);
              std::memcpy(warp.rot, deltaRot, sizeof deltaRot);
            }
            bridge_.setWarp(warp);

            // jitter (2026-12-26): VD's ATW removes it. SR gets no jitter offset, its motion m is the jittered
            // mHmdPose difference, and the pose handed to VD keeps the jitter (SR-side unjitter shook in VR).
            af::D3D11Bridge::SrMotion srMot;
            if (srMode) {
              srMot.rcas = std::clamp(cfg.srRcas, 0.0f, 1.0f);
              if (!droppedSeq && haveWarpProj && compositorFrame == poseIt->second.wasCompositor) {
                srMot.reset = false;
                for (int e = 0; e < 2; e++) computeSrHomography(deltaRot[e], proj[e], outW, outH, srMot.m[e]);
              }
            }
            bridge_.setSrMotion(srMot);

            // Picks the sync texture handed to the real driver's Present. Must be called AFTER our output copy
            // was issued on the D3D11 context so prepareOwnSync's Acquire/Release is ordered behind it on the GPU.
            auto syncForOurPresent = [&]() -> SharedTextureHandle_t {
              const SharedTextureHandle_t own = bridge_.prepareOwnSync();
              if (auto* r = trace_.cur()) r->syncIdx[traceOut_] = own ? bridge_.lastOwnSyncIndex() + 1 : af::PoseTrace::kCompositorSync;
              if (own) return own;
              // Extreme fallback only (all 32 ring elements busy in VD): make sure our output copy has finished
              // on the GPU before letting VD acquire the compositor's syncTexture.
              bridge_.flushWaitGpu();
              return syncTexture;
            };
            // sr: the slot is 2x, and copyRingToOutput upscales (fg + sr: blendRingToOutput runs FG then SR)
            bool merged = wantDouble && mergeOverlays(cfg, layer0Info.fmt);
            const bool doubled = wantDouble && bridge_.blendRingToOutput(real_, firstOut);
            if (!doubled) {  // one Present: the overlays go as a layer, as without FG
              bridge_.setOverlays(nullptr, 0);
              merged = false;
            }
            if (doubled) {
              if (fgMode && bridge_.lastWasFg()) netPend_ = {true, gapMs >= 0.0 ? t0 - gapMs : 0.0, t0};
              submitQueuedWithOutput(firstOut, merged);
              double tp0 = qpcMsNow();
              const double preMs = tp0 - t0;
              diagSumPreMs_ += preMs;
              if (preMs > diagMaxPreMs_) diagMaxPreMs_ = preMs;
              real_->Present(syncForOurPresent());
              double pres1Ms = qpcMsNow() - tp0;
              tlCur_.p1e = tp0 + pres1Ms;
              tlCur_.dbl = 1;
              if (auto* r = trace_.cur()) r->p1c = tp0, r->p1e = tlCur_.p1e;
              diagAlphaSum_ += alpha;
              logPresentStall("present", pres1Ms, preMs, layer0Info, syncTexture, dtMs);
              diagOut1Count_++;
              diagSumPres1Ms_ += pres1Ms;
              if (pres1Ms > diagMaxPres1Ms_) diagMaxPres1Ms_ = pres1Ms;
              st.outPresentCount++;
              winOutPresents_++;
              st.fgActive = 1;
              st.fgGeneratedCount++;

              // Pair Present #1 with PostPresent: required with VD (2026-12-02): without it, after a single doubled
              // frame every later Present waited its 100 ms timeout (9 fps) until SteamVR restarted.
              Throttling_t midThrottle{0, 0};
              double tmid0 = qpcMsNow();
              real_->PostPresent(&midThrottle);
              double midPostMs = qpcMsNow() - tmid0;
              if (auto* r = trace_.cur()) r->midE = tmid0 + midPostMs;
              diagMidPostCount_++;
              diagSumMidPostMs_ += midPostMs;
              if (midPostMs > diagMaxMidPostMs_) diagMaxMidPostMs_ = midPostMs;

              SharedTextureHandle_t secondOut[2] = {0, 0};
              traceOut_ = 1;
              if (bridge_.copyRingToOutput(real_, secondOut)) {
                submitQueuedWithOutput(secondOut, merged);
                // 2026-12-02: Present #2 must not wait on the compositor's syncTexture (the real driver acquires it at
                // key 0, which only comes back with the compositor's next frame: one app frame or the 100 ms timeout).
                // Our output textures were already copied from the ring, so gate this Present with our own sync texture.
                // VD still holds Present #2 until the extra frame was shown (1-2 vsyncs, 12/03 timeline).
                const SharedTextureHandle_t p2Sync = syncForOurPresent();
                double tp20 = qpcMsNow();
                real_->Present(p2Sync);
                const double tp2end = qpcMsNow();
                double pres2Ms = tp2end - tp20;
                tlCur_.p2e = tp2end;
                if (auto* r = trace_.cur()) r->p2c = tp20, r->p2e = tp2end;
                logPresentStall("present2", pres2Ms, 0.0, layer0Info, syncTexture, dtMs);
                diagOut2Count_++;
                diagSumPres2Ms_ += pres2Ms;
                if (pres2Ms > diagMaxPres2Ms_) diagMaxPres2Ms_ = pres2Ms;
                st.outPresentCount++;
                winOutPresents_++;
              }
              handled = true;
            } else if (bridge_.copyRingToOutput(real_, firstOut)) {
              submitQueuedWithOutput(firstOut);
              double tp0 = qpcMsNow();
              const double preMs = tp0 - t0;
              diagSumPreMs_ += preMs;
              if (preMs > diagMaxPreMs_) diagMaxPreMs_ = preMs;
              real_->Present(syncForOurPresent());
              double pres1Ms = qpcMsNow() - tp0;
              tlCur_.p1e = tp0 + pres1Ms;
              if (auto* r = trace_.cur()) r->p1c = tp0, r->p1e = tlCur_.p1e;
              logPresentStall("present", pres1Ms, preMs, layer0Info, syncTexture, dtMs);
              diagOut1Count_++;
              diagSumPres1Ms_ += pres1Ms;
              if (pres1Ms > diagMaxPres1Ms_) diagMaxPres1Ms_ = pres1Ms;
              st.outPresentCount++;
              winOutPresents_++;
              st.fgActive = 0;
              handled = true;
            }
            bridge_.setOverlays(nullptr, 0);
            if (handled) bridge_.finishFrame();
          }
          bridge_.setNoWait(false);
        }
      }
      // the pose that goes with the ring's previous frame: only when this frame was ingested (2026-12-07: a frame
      // passed through left the ring as it was, the pose went ahead of it)
      if (activeSlot && handled && !queuedLayers_.empty()) {
        auto& ps = prevPosesBySlot_[activeSlot];
        ps.eye[0] = queuedLayers_[0].eye[0].mHmdPose;
        ps.eye[1] = queuedLayers_[0].eye[1].mHmdPose;
        ps.wasCompositor = compositorFrame;
        ps.valid = true;
        lastBridgeSlot_ = activeSlot;
        lastBridgeSeq_ = presentSeq_;
      }
    } else if (!bridgeIdleReleased_ && t0 - lastBridgeUseMs_ > kBridgeIdleMs) {
      // 2026-12-16: a mode without the bridge kept every slot (ring, output sets, SR history) and the FG / SR engines
      // in VRAM for as long as it ran
      std::lock_guard<std::mutex> lk(realMu_);
      if (!bridge_.isReady() || bridge_.releaseIdle(real_)) {
        bridgeIdleReleased_ = true;
        prevPosesBySlot_.clear();
        lastBridgeSlot_ = 0;
      }
    }

    if (!handled && !dropped) {
      std::lock_guard<std::mutex> lk(realMu_);
      st.fgActive = 0;
      for (const auto& lp : queuedLayers_) {
        SubmitLayerPerEye_t arr[2] = {lp.eye[0], lp.eye[1]};
        real_->SubmitLayer(arr);
      }
      real_->Present(syncTexture);
      st.outPresentCount++;
      winOutPresents_++;
    }

    if (auto* r = trace_.cur())
      r->flags |= (tlCur_.dbl ? af::PoseTrace::kDoubled : 0u) | (compositorFrame ? af::PoseTrace::kCompositor : 0u) |
                  (fgOn_ ? af::PoseTrace::kFgOn : 0u) | (handled ? af::PoseTrace::kHandled : 0u) |
                  (dropped ? af::PoseTrace::kDropped : 0u),
          r->slot = (uint32_t)lastBridgeSlot_;

    if (useBridge && (t0 - diagLastLogMs_ >= 1000.0)) {
      if (diagLastLogMs_ > 0.0 && diagInCount_ > 0) {
        double avgDt = diagSumDtMs_ / (double)diagInCount_;
        double avgP1 = diagOut1Count_ ? diagSumPres1Ms_ / (double)diagOut1Count_ : 0.0;
        double avgMid = diagMidPostCount_ ? diagSumMidPostMs_ / (double)diagMidPostCount_ : 0.0;
        double avgP2 = diagOut2Count_ ? diagSumPres2Ms_ / (double)diagOut2Count_ : 0.0;
        double avgPost = diagPostCount_ ? diagSumPostMs_ / (double)diagPostCount_ : 0.0;
        double avgGap = diagGapCount_ ? diagSumGapMs_ / (double)diagGapCount_ : 0.0;
        ipc.log("DIAG mode=%s%s in=%llu new=%llu appNew=%llu layers=%zu multi=%llu pid1=%u o1=%llu o2=%llu fgOn=%d sw=%d kmFail=%llu d12=%llu d12fb=%llu alpha=%.2f dash=%d s1=%llu syncTo=%llu prevDrop=%llu comp=%llu ovm=%llu | dt=%.2f(max %.2f) gap=%.2f(max %.2f) rdy=%.1f(min %.1f max %.1f) rdyCall=%.1f pred=%.1f(%.1f..%.1f) | pre=%.2f(max %.2f) p1=%.2f(max %.2f) midPost=%.2f(max %.2f) p2=%.2f(max %.2f) post=%.2f(max %.2f) | ft=%llu pres=%llu mis=%llu drop=%llu flags=0x%x thr=%u/%u",
                cfg.mode.c_str(), srOn ? "+sr" : "",  // as set: SteamVR's own frames (comp=) go without
                (unsigned long long)diagInCount_, (unsigned long long)diagNewCount_,
                (unsigned long long)diagAppNewCount_, diagMaxLayers_, (unsigned long long)diagMultiLayerCount_, diagLayer1Pid_,
                (unsigned long long)diagOut1Count_, (unsigned long long)diagOut2Count_, fgOn_ ? 1 : 0, diagSwitches_,
                (unsigned long long)bridge_.syncKmFailures(), (unsigned long long)bridge_.d3d12Blends(),
                (unsigned long long)bridge_.d3d12Fallbacks(),
                diagMidPostCount_ ? diagAlphaSum_ / (double)diagMidPostCount_ : 0.0,
                cfg.dashboardVisible ? 1 : 0, (unsigned long long)diagSingleMulti_,
                (unsigned long long)bridge_.syncTimeouts(), (unsigned long long)diagPrevDrops_, (unsigned long long)diagCompFrames_,
                (unsigned long long)diagMerged_,
                avgDt, diagMaxDtMs_, avgGap, diagMaxGapMs_,
                diagRdyCount_ ? diagRdySum_ / (double)diagRdyCount_ : 0.0, diagRdyCount_ ? diagRdyMin_ : 0.0, diagRdyMax_,
                diagRdyCallCount_ ? diagRdyCallSum_ / (double)diagRdyCallCount_ : 0.0,
                diagPredCount_ ? diagPredSum_ / (double)diagPredCount_ : 0.0, diagPredCount_ ? diagPredMin_ : 0.0, diagPredMax_,
                diagOut1Count_ ? diagSumPreMs_ / (double)diagOut1Count_ : 0.0, diagMaxPreMs_, avgP1, diagMaxPres1Ms_, avgMid, diagMaxMidPostMs_,
                avgP2, diagMaxPres2Ms_, avgPost, diagMaxPostMs_,
                (unsigned long long)diagFtCount_, (unsigned long long)diagFtPres_, (unsigned long long)diagFtMis_,
                (unsigned long long)diagFtDrop_, diagFtLastFlags_,
                lastPostThrottle_ == UINT32_MAX ? 0u : lastPostThrottle_,
                lastPostPredict_ == UINT32_MAX ? 0u : lastPostPredict_);
        if (diagNetCount_) {
          ipc.log("FGLAT n=%llu netGpu=%.2f(max %.2f) netDone=%.2f(max %.2f) after Present #1 call",
                  (unsigned long long)diagNetCount_, diagNetGpuSum_ / diagNetCount_, diagNetGpuMax_,
                  diagNetReadySum_ / diagNetCount_, diagNetReadyMax_);
          diagNetCount_ = 0;
          diagNetGpuSum_ = diagNetGpuMax_ = diagNetReadySum_ = diagNetReadyMax_ = 0.0;
        }
        // 2026-12-08: SR I/O breakdown (avg(max) ms per SR frame, see D3D11Bridge::SrIoStats)
        const auto io = bridge_.takeSrIoStats();
        if (io.frames || io.lost) {
          ipc.log("SRIO n=%u lost=%u | gpu in=%.3f(%.3f) xfer=%.3f(%.3f) [d12=%.3f(%.3f) hand=%.3f(%.3f)] out=%.3f(%.3f) total=%.3f(%.3f) | cpu in=%.3f(%.3f) sr=%.3f(%.3f) wait12=%.3f(%.3f) out=%.3f(%.3f)",
                  io.frames, io.lost, io.in.avg(), io.in.max, io.xfer.avg(), io.xfer.max, io.d12.avg(), io.d12.max,
                  io.hand.avg(), io.hand.max, io.out.avg(), io.out.max, io.total.avg(), io.total.max,
                  io.cpuIn.avg(), io.cpuIn.max, io.cpuSr.avg(), io.cpuSr.max, io.wait12.avg(), io.wait12.max,
                  io.cpuOut.avg(), io.cpuOut.max);
        }
      }
      diagLastLogMs_ = t0;
      diagInCount_ = 0;
      diagNewCount_ = 0;
      diagAppNewCount_ = 0;
      diagMaxLayers_ = 0;
      diagMultiLayerCount_ = 0;
      diagLayer1Pid_ = 0;
      diagSingleMulti_ = 0;
      diagPrevDrops_ = diagCompFrames_ = 0;
      diagOut1Count_ = 0;
      diagOut2Count_ = 0;
      diagMidPostCount_ = 0;
      diagPostCount_ = 0;
      diagSumDtMs_ = 0;
      diagMaxDtMs_ = 0;
      diagGapCount_ = 0;
      diagRdyCount_ = diagRdyCallCount_ = 0;
      diagSwitches_ = 0;
      diagRdySum_ = diagRdyCallSum_ = diagRdyMax_ = 0.0;
      diagRdyMin_ = 1e9;
      diagSumGapMs_ = 0.0;
      diagMaxGapMs_ = 0.0;
      diagSumPreMs_ = 0;
      diagMaxPreMs_ = 0;
      diagSumPres1Ms_ = 0;
      diagMaxPres1Ms_ = 0;
      diagSumMidPostMs_ = 0;
      diagMaxMidPostMs_ = 0;
      diagSumPres2Ms_ = 0;
      diagMaxPres2Ms_ = 0;
      diagAlphaSum_ = 0.0;
      diagSumPostMs_ = 0;
      diagMaxPostMs_ = 0;
      diagPredCount_ = 0;
      diagPredSum_ = 0.0;
      diagPredMin_ = 1e9;
      diagPredMax_ = -1e9;
      diagFtCount_ = diagFtPres_ = diagFtMis_ = diagFtDrop_ = 0;
    }

    // 2026-12-26 (user request): GUI FG / SR time displays show the pure engine GPU compute time only, excluding
    // the game's GPU draw completion wait, cross-API fence handoffs, ring/output copies and VD Present pacing.
    // Both work also when FG+SR runs inside one Vulkan submit (VkSr measures FG and SR spans separately).
    if (!fgMode) {
      st.fgTimeMs.store(0.0, std::memory_order_relaxed);
    } else {
      double fgMs = 0.0;
      if (bridge_.lastFgOnlyMs(fgMs) && fgMs > 0.0 && fgMs < 100.0) {
        const double prevFg = st.fgTimeMs.load(std::memory_order_relaxed);
        st.fgTimeMs.store(prevFg > 0.0 ? (prevFg * 0.8 + fgMs * 0.2) : fgMs, std::memory_order_relaxed);
      }
    }
    if (!srOn) {
      st.srTimeMs = 0.0;
    } else if (!compositorFrame) {
      double srMs = 0.0;
      if (bridge_.lastSrOnlyMs(srMs) && srMs > 0.0 && srMs < 100.0) {
        const double prevSr = st.srTimeMs.load(std::memory_order_relaxed);
        st.srTimeMs.store(prevSr > 0.0 ? (prevSr * 0.8 + srMs * 0.2) : srMs, std::memory_order_relaxed);
      }
    }

    st.passthroughOverheadUs = (qpcMsNow() - t0) * 1000.0;
    if (queuedLayers_.empty() || !compositorFrame) g_jitterFrame.fetch_add(1, std::memory_order_relaxed);
    {
      // 2026-12-26: jitter is only useful when SR is active to integrate / compensate it (mode 0 leaves removal to
      // VD's ATW on SR-on output). Pause it when SR is disabled as well as while the dashboard is open.
      const float amp = (cfg.dashboardVisible || !cfg.srEnabled) ? 0.0f : std::max(0.0f, cfg.jitterPx);
      if (amp != g_jitterPx.load(std::memory_order_relaxed) || cfg.jitterPhases != g_jitterPhases.load())
        ipc.log("jitter: %.2f px, %d phases%s", cfg.jitterPx, cfg.jitterPhases,
                cfg.dashboardVisible && cfg.jitterPx > 0 ? " (paused: dashboard)"
                : (!cfg.srEnabled && cfg.jitterPx > 0 ? " (off: SR disabled)" : ""));
      g_jitterPx.store(amp, std::memory_order_relaxed);
      g_jitterPhases.store(cfg.jitterPhases, std::memory_order_relaxed);
    }
    queuedLayers_.clear();
  }

  void PostPresent(const Throttling_t* pThrottling) override {
    if (dropPost_) {  // VD did not get this frame
      dropPost_ = false;
      const double now = qpcMsNow();
      if (auto* r = trace_.cur()) r->postE = now;
      recordTimeline(now);
      return;
    }
    if (pThrottling) {
      const bool changed = (pThrottling->nFramesToThrottle != lastPostThrottle_ ||
                            pThrottling->nAdditionalFramesToPredict != lastPostPredict_);
      if (changed || af::IpcHub::instance().config().verboseLog) {
        lastPostThrottle_ = pThrottling->nFramesToThrottle;
        lastPostPredict_ = pThrottling->nAdditionalFramesToPredict;
        af::IpcHub::instance().log("PostPresent: throttle=%u additionalPredict=%u (fgOn=%d o2=%llu)",
                                   pThrottling->nFramesToThrottle, pThrottling->nAdditionalFramesToPredict,
                                   fgOn_ ? 1 : 0, (unsigned long long)diagOut2Count_);
      }
    }
    double t0 = qpcMsNow();
    std::lock_guard<std::mutex> lk(realMu_);
    real_->PostPresent(pThrottling);
    if (stallTestS_ > 0.0f && t0 - lastStallTestMs_ >= stallTestS_ * 1000.0) {
      if (lastStallTestMs_ > 0.0) Sleep(108);
      lastStallTestMs_ = qpcMsNow();
    }
    double postMs = qpcMsNow() - t0;
    lastPostMs_ = postMs;
    if (auto* r = trace_.cur()) r->postE = t0 + postMs;
    recordTimeline(t0 + postMs);
    if (postMs > 50.0 && stallLogs_ < 200) {
      stallLogs_++;
      af::IpcHub::instance().log("STALL postPresent=%.2f", postMs);
    }
    diagPostCount_++;
    diagSumPostMs_ += postMs;
    if (postMs > diagMaxPostMs_) diagMaxPostMs_ = postMs;
  }

  void GetFrameTiming(DriverDirectMode_FrameTiming* pFrameTiming) override {
    const uint32_t inFlags = pFrameTiming ? pFrameTiming->m_nReprojectionFlags : 0u;
    std::lock_guard<std::mutex> lk(realMu_);
    real_->GetFrameTiming(pFrameTiming);
    if (pFrameTiming) {
      // timing fix (B, 2026-12-26): our extra Presents to VD make VD's timing counters report
      // m_nNumFramePresents > 1 / m_nNumMisPresented > 0. Report an ordinary single-present frame to the compositor in
      // fg mode; `flags` in DIAG is what the compositor received.
      // PredictionMask passes since 2026-12-31: VD asks for 2..3 extra frames without fg too (pred ~50 ms, the way to the
      // headset). Without them the app drew ~30 ms too early a pose with fg on, and the headset had to turn the picture
      // that much further: its edge came into view when the head moved fast.
      const auto cfg = af::IpcHub::instance().config();
      if (cfg.mode == "fg") {
        pFrameTiming->m_nNumFramePresents = 1u;
        pFrameTiming->m_nNumMisPresented = 0u;
        pFrameTiming->m_nNumDroppedFrames = 0u;
        pFrameTiming->m_nReprojectionFlags &=
            ~(VRCompositor_ThrottleMask | VRCompositor_ReprojectionMotion);
      }
      diagFtCount_++;
      diagFtPres_ += pFrameTiming->m_nNumFramePresents;
      diagFtMis_ += pFrameTiming->m_nNumMisPresented;
      diagFtDrop_ += pFrameTiming->m_nNumDroppedFrames;
      diagFtLastFlags_ = pFrameTiming->m_nReprojectionFlags;
      const bool interesting = (inFlags != lastFtInFlags_ || pFrameTiming->m_nReprojectionFlags != lastFtOutFlags_ ||
                                ((pFrameTiming->m_nNumMisPresented > 0 || pFrameTiming->m_nNumDroppedFrames > 0) &&
                                 ftEventLogs_ < 60));
      if (!loggedFirstTiming_ || interesting || af::IpcHub::instance().config().verboseLog) {
        loggedFirstTiming_ = true;
        lastFtInFlags_ = inFlags;
        lastFtOutFlags_ = pFrameTiming->m_nReprojectionFlags;
        if (pFrameTiming->m_nNumMisPresented > 0 || pFrameTiming->m_nNumDroppedFrames > 0) ftEventLogs_++;
        af::IpcHub::instance().log(
            "GetFrameTiming: size=%u inFlags=0x%x outFlags=0x%x pres=%u mis=%u drop=%u (fgOn=%d)",
            pFrameTiming->m_nSize, inFlags, pFrameTiming->m_nReprojectionFlags,
            pFrameTiming->m_nNumFramePresents, pFrameTiming->m_nNumMisPresented, pFrameTiming->m_nNumDroppedFrames,
            fgOn_ ? 1 : 0);
      }
    }
  }

 private:
  struct SwapSetInfo {
    uint32_t pid = 0, w = 0, h = 0, fmt = 0, samples = 1, flags = 0;
    SharedTextureHandle_t set[3] = {};  // the set's handles (DestroySwapTextureSet names one of them)
  };
  struct LayerPair {
    SubmitLayerPerEye_t eye[2];
  };

  static void computeEyeRot(const HmdMatrix34_t& a, const HmdMatrix34_t& b, float outRot[9]) {
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        outRot[i * 3 + j] = a.m[0][i] * b.m[0][j] + a.m[1][i] * b.m[1][j] + a.m[2][i] * b.m[2][j];
  }

  static void computeSrHomography(const float a[9], const float proj[4], uint32_t w, uint32_t h, float m[9]) {
    const float l = proj[0], r = proj[1], t = proj[2], b = proj[3];
    const float dx = r - l, dy = b - t;
    const float K1[9] = {dx / (float)w, 0.0f, l, 0.0f, -dy / (float)h, -t, 0.0f, 0.0f, -1.0f};
    const float K2[9] = {(float)w / dx, 0.0f, (float)w * l / dx, 0.0f, -(float)h / dy, (float)h * t / dy, 0.0f, 0.0f, -1.0f};
    float T[9] = {};
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++) T[i * 3 + j] += a[i * 3 + k] * K1[k * 3 + j];
    float R[9] = {};
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++) R[i * 3 + j] += K2[i * 3 + k] * T[k * 3 + j];
    const float s = (std::fabs(R[8]) > 1e-6f) ? (1.0f / R[8]) : 1.0f;
    for (int i = 0; i < 9; i++) m[i] = R[i] * s;
  }

  /** Projection tangents (l, r, t, b) per eye from the real display component, read once. Here t is the upper edge and
   *  b the lower one, y down (t < 0 < b), as computeSrHomography and kWarpHLSL use them. OpenVR's names are backwards
   *  (Driver_API_Documentation.md: "bottom" is the tangent to the top, +Y, edge): hence the swap. Before 2026-12-31 it
   *  was missing: nothing on a headset with the same view up and down, the past frames shifted wrongly with every head
   *  turn on the others (Quest 3: 0.97 up, 1.43 down). */
  bool warpProjection(float proj[2][4]) {
    if (!projValid_ && g_realDisplay) {
      for (int e = 0; e < 2; e++) {
        float rawTop = 0.0f, rawBottom = 0.0f;
        g_realDisplay->GetProjectionRaw((EVREye)e, &proj_[e][0], &proj_[e][1], &rawTop, &rawBottom);
        proj_[e][2] = -rawBottom;
        proj_[e][3] = -rawTop;
      }
      projValid_ = true;
      af::IpcHub::instance().log("warp: projection L=(%.3f %.3f %.3f %.3f) R=(%.3f %.3f %.3f %.3f)", proj_[0][0], proj_[0][1],
                                 proj_[0][2], proj_[0][3], proj_[1][0], proj_[1][1], proj_[1][2], proj_[1][3]);
    }
    if (!projValid_) return false;
    std::memcpy(proj, proj_, sizeof(proj_));
    return true;
  }
  // ---- frames waiting in SteamVR's queue (af_queue_drain.h) ----
  af::QueueDrain drain_;
  bool dropPost_ = false;
  double dropMs_ = 0.0;  // Present of the dropped frame until the next one came
  float stallTestS_ = 0.0f;
  double lastStallTestMs_ = 0.0;
  bool drainQueue(const af::DriverConfig& cfg, double t0, double gapMs, bool compositorFrame) {
    stallTestS_ = cfg.stallTestS;
    if (!cfg.queueDrain || compositorFrame || cfg.dashboardVisible) {
      drain_.other();
      return false;
    }
    auto& ipc = af::IpcHub::instance();
    switch (drain_.step(t0, gapMs)) {
      case af::QueueDrain::Event::Drop:
        ipc.log("queue: the app's frames wait in SteamVR's queue (gap %.2f ms, pred %.1f ms)", gapMs,
                queuedLayers_[0].eye[0].flHmdPosePredictionTimeInSecondsFromNow * 1000.0);
        return true;
      case af::QueueDrain::Event::Cleared:
        ipc.log("queue: empty again (gap %.2f ms) after try %u", gapMs, drain_.tries());
        return false;
      case af::QueueDrain::Event::GaveUp:
        ipc.log("queue: dropping frames does not empty it, no more tries until it was empty by itself");
        return false;
      default:
        return false;
    }
  }

  // ---- overlays (layer 1, 2027-01-01) ----
  // SteamVR draws the overlays (XSOverlay, ...) on a layer of their own with a head pose of its own. How far that pose is
  // from the one of the app's picture, and how much the difference changes from frame to frame: what overlays shake by
  // when whoever puts the layers together uses one pose for all of them. Logged once a second.
  struct OverlayStats {
    uint32_t n = 0, steps = 0;
    double rot = 0, rotMax = 0, pos = 0, posMax = 0, step2 = 0, stepMax = 0, posStep2 = 0, pred0 = 0, pred1 = 0;
  } ovStats_;
  double ovLogMs_ = 0.0, ovPrev_[6] = {};
  int64_t ovPrevSeq_ = -2;
  bool ovDash_ = false;
  double ovTestMs_ = -1.0;    // overlay_pose_test: when the dashboard closed
  float ovTurn_ = 0.0f;       // the turn added now, radians
  void overlayBegin(const af::DriverConfig& cfg, double t0) {
    ovTurn_ = 0.0f;
    if (cfg.overlayPoseTest != 0.0f) {
      if (ovDash_ && !cfg.dashboardVisible) {
        ovTestMs_ = t0;
        af::IpcHub::instance().log("overlay test: %.1f deg every other second, from 3 to 15 s from now", cfg.overlayPoseTest);
      }
      const double s = ovTestMs_ < 0.0 || cfg.dashboardVisible ? -1.0 : (t0 - ovTestMs_) / 1000.0;
      if (s >= 3.0 && s < 15.0 && (int)s % 2) {
        ovTurn_ = cfg.overlayPoseTest * 0.01745329f;
        if (auto* r = trace_.cur()) r->flags |= af::PoseTrace::kOvTest;
      }
    }
    ovDash_ = cfg.dashboardVisible;
    if (queuedLayers_.size() > 1) {
      const auto& a = queuedLayers_[0].eye[0];
      const auto& b = queuedLayers_[1].eye[0];
      float r[9];
      computeEyeRot(a.mHmdPose, b.mHmdPose, r);
      const double deg = 57.2957795;
      const double d[6] = {0.5 * (r[7] - r[5]) * deg, 0.5 * (r[2] - r[6]) * deg, 0.5 * (r[3] - r[1]) * deg,
                           (b.mHmdPose.m[0][3] - a.mHmdPose.m[0][3]) * 1000.0, (b.mHmdPose.m[1][3] - a.mHmdPose.m[1][3]) * 1000.0,
                           (b.mHmdPose.m[2][3] - a.mHmdPose.m[2][3]) * 1000.0};
      auto len = [](double x, double y, double z) { return std::sqrt(x * x + y * y + z * z); };
      OverlayStats& s = ovStats_;
      const double rot = len(d[0], d[1], d[2]), pos = len(d[3], d[4], d[5]);
      s.n++;
      s.rot += rot, s.rotMax = std::max(s.rotMax, rot), s.pos += pos, s.posMax = std::max(s.posMax, pos);
      s.pred0 += a.flHmdPosePredictionTimeInSecondsFromNow, s.pred1 += b.flHmdPosePredictionTimeInSecondsFromNow;
      if (ovPrevSeq_ + 1 == presentSeq_) {
        const double st = len(d[0] - ovPrev_[0], d[1] - ovPrev_[1], d[2] - ovPrev_[2]);
        const double ps = len(d[3] - ovPrev_[3], d[4] - ovPrev_[4], d[5] - ovPrev_[5]);
        s.steps++, s.step2 += st * st, s.stepMax = std::max(s.stepMax, st), s.posStep2 += ps * ps;
      }
      std::copy(std::begin(d), std::end(d), ovPrev_);
      ovPrevSeq_ = presentSeq_;
      if (auto* rec = trace_.cur()) {
        std::memcpy(rec->ovPose, b.mHmdPose.m, sizeof rec->ovPose);
        rec->ovPred = b.flHmdPosePredictionTimeInSecondsFromNow;
        std::lock_guard<std::mutex> lk(swapMu_);
        if (auto it = swapByHandle_.find(b.hTexture); it != swapByHandle_.end())
          for (uint32_t i = 0; i < 3; i++)
            if (it->second.set[i] == b.hTexture) rec->ovIdx = i + 1;
      }
    }
    if (t0 - ovLogMs_ >= 1000.0) {
      const OverlayStats& s = ovStats_;
      if (s.n)
        af::IpcHub::instance().log(
            "OVERLAY n=%u/%u pose against the app's: %.3f deg (max %.3f) %.1f mm (max %.1f), change per frame %.3f deg (max %.3f) %.2f mm, pred %.1f / app %.1f ms%s",
            s.n, presentSeq_ > ovLogSeq_ ? (uint32_t)(presentSeq_ - ovLogSeq_) : 0u, s.rot / s.n, s.rotMax, s.pos / s.n, s.posMax,
            s.steps ? std::sqrt(s.step2 / s.steps) : 0.0, s.stepMax, s.steps ? std::sqrt(s.posStep2 / s.steps) : 0.0,
            1000.0 * s.pred1 / s.n, 1000.0 * s.pred0 / s.n, ovTurn_ != 0.0f ? " [test: turned]" : "");
      ovStats_ = OverlayStats{};
      ovLogMs_ = t0;
      ovLogSeq_ = presentSeq_;
    }
  }
  int64_t ovLogSeq_ = 0;
  // ---- overlay_merge (2027-01-02) ----
  // VD is handed the same overlays twice per app frame, and they shook along with the head; layer 0, which it turns by the
  // pose of its own, did not. SteamVR gives both layers the same pose, so the overlays can go into our two pictures.
  uint64_t diagMerged_ = 0;  // doubled frames whose overlays were drawn into our pictures
  const char* mergeWhy_ = "";
  bool mergeOverlays(const af::DriverConfig& cfg, uint32_t appFmt) {
    if (queuedLayers_.size() < 2) return false;
    const char* why = "";
    std::vector<af::D3D11Bridge::Overlay> v;
    if (!cfg.overlayMerge) why = "turned off (overlay_merge)";
    else if (cfg.overlayPoseTest != 0.0f) why = "overlay_pose_test needs the layer";
    for (size_t i = 1; i < queuedLayers_.size() && !*why; i++) {
      af::D3D11Bridge::Overlay o;
      {
        std::lock_guard<std::mutex> lk(swapMu_);
        auto it = swapByHandle_.find(queuedLayers_[i].eye[0].hTexture);
        if (it == swapByHandle_.end()) {
          why = "unknown texture";
          break;
        }
        o.fmt = it->second.fmt;
        o.flags = it->second.flags;
      }
      for (int e = 0; e < 2; e++) {
        o.h[e] = queuedLayers_[i].eye[e].hTexture;
        const VRTextureBounds_t& b = queuedLayers_[i].eye[e].bounds;
        const VRTextureBounds_t& a = crop_.on ? crop_.outBounds[e] : queuedLayers_[0].eye[e].bounds;
        const float w = a.uMax - a.uMin, h = a.vMax - a.vMin;
        if (std::fabs(w) < 1e-3f || std::fabs(h) < 1e-3f) {
          why = "empty bounds";
          break;
        }
        o.map[e][0] = (b.uMax - b.uMin) / w;
        o.map[e][1] = (b.vMax - b.vMin) / h;
        o.map[e][2] = b.uMin - a.uMin * o.map[e][0];
        o.map[e][3] = b.vMin - a.vMin * o.map[e][1];
      }
      v.push_back(o);
    }
    const bool ok = !*why && bridge_.setOverlays(v.data(), v.size(), &why);
    if (std::strcmp(why, mergeWhy_) != 0 || (ok && !diagMerged_))
      af::IpcHub::instance().log("overlays: %s%s (app fmt %u)", ok ? "drawn into our pictures while frames go out twice" : "left as a layer: ",
                                 why, appFmt);
    mergeWhy_ = why;
    diagMerged_ += ok;
    return ok;
  }
  /** pose_trace: layer 1's picture at the Present being prepared. */
  void overlayPicture() {
    if (!trace_.on() || queuedLayers_.size() < 2) return;
    const SharedTextureHandle_t h = queuedLayers_[1].eye[0].hTexture;
    uint32_t flags = 0;
    {
      std::lock_guard<std::mutex> lk(swapMu_);
      if (auto it = swapByHandle_.find(h); it != swapByHandle_.end()) flags = it->second.flags;
    }
    trace_.overlay(bridge_.device(), bridge_.context(), traceOut_, bridge_.layerTexture(h, flags));
  }

  // ---- pose_trace (af_pose_trace.h) ----
  af::PoseTrace trace_;
  bool traceDash_ = false;
  int traceOut_ = 0;  // the Present to VD being prepared: 0 = #1, 1 = #2 (the real frame of a doubled one)
  void traceBegin(const af::DriverConfig& cfg, double t0) {
    {
      std::lock_guard<std::mutex> lk(realMu_);  // against shutdown()
      // the dashboard opened: what the user saw just before goes to a file
      if (cfg.dashboardVisible && !traceDash_ && trace_.on()) {
        float proj[2][4] = {};
        if (warpProjection(proj)) trace_.dump(proj[0], t0);
      }
      traceDash_ = cfg.dashboardVisible;
      trace_.begin(cfg.poseTrace, (uint64_t)presentSeq_, t0);
    }
    af::PoseTrace::Rec* r = trace_.cur();
    if (!r || queuedLayers_.empty()) return;
    r->layers = (uint32_t)queuedLayers_.size();
    r->pred = queuedLayers_[0].eye[0].flHmdPosePredictionTimeInSecondsFromNow;
    const uint32_t extra = (diagFtLastFlags_ & VRCompositor_PredictionMask) >> 4;  // frames VD asked for on top
    if (r->pred - (float)(extra * vsyncMs_ / 1000.0) < af::PoseTrace::kLatePred) r->flags |= af::PoseTrace::kLate;
    std::memcpy(r->pose, queuedLayers_[0].eye[0].mHmdPose.m, sizeof r->pose);
    if (cfg.dashboardVisible) r->flags |= af::PoseTrace::kDashboard;
    if (auto* host = VRServerDriverHost()) {
      TrackedDevicePose_t p{};
      host->GetRawTrackedDevicePoses(0.0f, &p, 1);
      if (p.bPoseIsValid) std::memcpy(r->raw, p.mDeviceToAbsoluteTracking.m, sizeof r->raw);
    }
  }

  struct TlRec {
    double call = 0, p1e = 0, p2e = 0, postE = 0;
    int dbl = 0;
  };
  TlRec lastRec_;  // the previous frame, for the alpha estimate and PostPresent->Present gap
  double vsyncMs_ = 1000.0 / 90.0, alphaEma_ = 0.5, diagAlphaSum_ = 0.0;
  /** VD takes one frame per vsync: Present #1 is taken at once, Present #2 when the extra frame was shown. With the
   *  hand-over times rounded to vsyncs, the extra frame is shown s of the dt vsyncs of the app frame, so it should
   *  show the time n - s/dt (alpha = 1 - s/dt). The vsync length comes from frames that were not doubled. */
  void updateAlphaEstimate(double now) {
    const TlRec& r = lastRec_;
    if (r.call <= 0.0) return;
    const double dt = now - r.call;
    if (dt > 100.0) return;  // a stall says nothing about how VD shares out the vsyncs
    if (r.dbl == 1 && r.p2e > 0.0 && r.p1e > 0.0) {
      const double dtv = std::max(2.0, std::round(dt / vsyncMs_));
      const double sv = std::clamp(std::round((r.p2e - r.p1e) / vsyncMs_), 1.0, dtv - 1.0);
      const double a = std::clamp(1.0 - sv / dtv, 0.2, 0.8);
      alphaEma_ += 0.2 * (a - alphaEma_);
    } else if (!r.dbl) {
      if (dt > 6.0 && dt < 15.0) vsyncMs_ += 0.02 * (dt - vsyncMs_);
    }
  }
  TlRec tlCur_;
  void recordTimeline(double postE) {
    if (tlCur_.call == 0.0) return;
    tlCur_.postE = postE;
    lastRec_ = tlCur_;
    tlCur_ = TlRec{};
  }
  bool projValid_ = false;
  float proj_[2][4] = {};
  // 2026-12-16: the HMD's hidden area mesh, handed to the bridge for the FG warp (asked again every 5 s until there)
  bool hamOk_ = false, hamLogged_ = false;
  double hamTryMs_ = -1e9;
  void fetchHiddenArea(double now) {
    if (hamOk_ || now - hamTryMs_ < 5000.0) return;
    hamTryMs_ = now;
    std::vector<HmdVector2_t> v[2];
    ETrackedPropertyError err[2] = {};
    for (int e = 0; e < 2; e++) {
      const uint32_t n = vr::VRHiddenArea()->GetHiddenArea((EVREye)e, k_eHiddenAreaMesh_Standard, nullptr, 0, &err[e]);
      if (n == 0) continue;
      v[e].resize(n);
      const uint32_t got = vr::VRHiddenArea()->GetHiddenArea((EVREye)e, k_eHiddenAreaMesh_Standard, v[e].data(), n, &err[e]);
      v[e].resize(std::min(got, n));
    }
    if (v[0].size() < 3 || v[1].size() < 3) {
      if (!hamLogged_)
        af::IpcHub::instance().log("warp: no hidden area mesh (L %zu verts err %d, R %zu verts err %d), out of view only",
                                   v[0].size(), (int)err[0], v[1].size(), (int)err[1]);
      hamLogged_ = true;
      return;
    }
    for (int e = 0; e < 2; e++) bridge_.setHiddenArea(e, v[e].data(), (uint32_t)v[e].size());
    af::IpcHub::instance().log("warp: hidden area mesh L %zu R %zu triangles", v[0].size() / 3, v[1].size() / 3);
    hamOk_ = true;
  }

  /** 2026-12-13: layer 0's bounds as a crop of the eye textures (see Present). */
  struct Crop {
    bool on = false;
    uint32_t x[2] = {}, y[2] = {}, w = 0, h = 0;
    VRTextureBounds_t outBounds[2] = {};
    VRTextureBounds_t in[2] = {};
  } crop_;
  SwapSetInfo layer0InfoR{};
  uint32_t cropLogs_ = 0;
  // per layer-0 owner (12/13: the compositor's own frames, full bounds, alternate with the app's while the dashboard
  // or a loading screen is up; counted together they looked like flapping bounds and turned cropping off for good)
  struct CropTrack {
    uint32_t w = UINT32_MAX, h = UINT32_MAX;
    int flaps = 0;
    double lastMs = 0.0;
    bool off = false;
  };
  std::unordered_map<uint32_t, CropTrack> cropTrack_;
  /** Sets crop_ from layer 0's bounds and the eye texture sizes; eyeW, eyeH become the cropped size (even, the same
   *  for both eyes). Full (or nearly full, within 2 px) bounds = no crop. Flipped bounds keep their flip in outBounds. */
  void updateCrop(const LayerPair& lp, const SwapSetInfo& infoL, const SwapSetInfo& infoR, uint32_t& eyeW, uint32_t& eyeH) {
    Crop c;
    const SwapSetInfo* info[2] = {&infoL, &infoR};
    uint32_t w = UINT32_MAX, h = UINT32_MAX;
    bool any = false;
    for (int e = 0; e < 2; e++) {
      const VRTextureBounds_t& b = lp.eye[e].bounds;
      c.in[e] = b;
      const float u0 = std::clamp(std::min(b.uMin, b.uMax), 0.0f, 1.0f), u1 = std::clamp(std::max(b.uMin, b.uMax), 0.0f, 1.0f);
      const float v0 = std::clamp(std::min(b.vMin, b.vMax), 0.0f, 1.0f), v1 = std::clamp(std::max(b.vMin, b.vMax), 0.0f, 1.0f);
      const uint32_t W = info[e]->w, H = info[e]->h;
      if (!W || !H) return;  // unknown texture: leave the eye size as it is (no crop)
      const uint32_t x0 = (uint32_t)(u0 * W + 0.5f), x1 = (uint32_t)(u1 * W + 0.5f);
      const uint32_t y0 = (uint32_t)(v0 * H + 0.5f), y1 = (uint32_t)(v1 * H + 0.5f);
      if (x1 <= x0 + 64 || y1 <= y0 + 64) return;  // degenerate bounds: no crop
      c.x[e] = x0;
      c.y[e] = y0;
      w = std::min(w, x1 - x0);
      h = std::min(h, y1 - y0);
      if (x1 - x0 + 2 < W || y1 - y0 + 2 < H || W != infoL.w || H != infoL.h) any = true;
      c.outBounds[e].uMin = b.uMin <= b.uMax ? 0.0f : 1.0f;
      c.outBounds[e].uMax = 1.0f - c.outBounds[e].uMin;
      c.outBounds[e].vMin = b.vMin <= b.vMax ? 0.0f : 1.0f;
      c.outBounds[e].vMax = 1.0f - c.outBounds[e].vMin;
    }
    CropTrack& tr = cropTrack_[infoL.pid];
    if (any && tr.off) any = false;
    if (any) {
      c.on = true;
      c.w = w & ~1u;
      c.h = h & ~1u;
      eyeW = c.w;
      eyeH = c.h;
    }
    // bounds that keep changing (an app's dynamic resolution) would make a new size slot every few frames: after 4
    // size changes less than 3 s apart in the same owner's frames, that owner's whole texture is used again (as
    // before 12/13) for the rest of the session
    const bool changed = tr.w != (c.on ? c.w : 0u) || tr.h != (c.on ? c.h : 0u);
    if (changed) {
      const double now = qpcMsNow();
      if (tr.w != UINT32_MAX) tr.flaps = (now - tr.lastMs < 3000.0) ? tr.flaps + 1 : 0;
      tr.lastMs = now;
      if (tr.flaps >= 4 && !tr.off) {
        tr.off = true;
        af::IpcHub::instance().log("layer 0 bounds of pid %u change too often: cropping off for it", infoL.pid);
        const Crop keep = c;
        c = Crop{};
        c.in[0] = keep.in[0];
        c.in[1] = keep.in[1];
        eyeW = infoL.w;
        eyeH = infoL.h;
      }
      tr.w = c.on ? c.w : 0u;
      tr.h = c.on ? c.h : 0u;
    }
    if (changed && cropLogs_ < 200) {
      cropLogs_++;
      af::IpcHub::instance().log(
          "layer 0 (pid %u) bounds L=[%.3f,%.3f..%.3f,%.3f] R=[%.3f,%.3f..%.3f,%.3f] on %ux%u / %ux%u -> %s %ux%u at (%u,%u) (%u,%u)",
          infoL.pid, c.in[0].uMin, c.in[0].vMin, c.in[0].uMax, c.in[0].vMax, c.in[1].uMin, c.in[1].vMin, c.in[1].uMax, c.in[1].vMax,
          infoL.w, infoL.h, infoR.w, infoR.h, c.on ? "crop" : "full", c.on ? c.w : infoL.w, c.on ? c.h : infoL.h,
          c.x[0], c.y[0], c.x[1], c.y[1]);
    }
    crop_ = c;
  }

  /** Submits the queued layers with layer 0's textures replaced by ours. */
  /** merged: the overlays are in eye0Out already (mergeOverlays). */
  void submitQueuedWithOutput(const SharedTextureHandle_t eye0Out[2], bool merged = false) {
    overlayPicture();
    for (size_t i = 0; i < (merged ? 1 : queuedLayers_.size()); i++) {
      SubmitLayerPerEye_t arr[2] = {queuedLayers_[i].eye[0], queuedLayers_[i].eye[1]};
      if (i > 0 && ovTurn_ != 0.0f)
        for (auto& x : arr) {  // pose * rotation about the head's y axis
          const float c = cosf(ovTurn_), s = sinf(ovTurn_);
          for (auto& m : x.mHmdPose.m) {
            const float a = m[0], b = m[2];
            m[0] = a * c - b * s;
            m[2] = a * s + b * c;
          }
        }
      if (i == 0) {
        arr[0].hTexture = eye0Out[0];
        arr[1].hTexture = eye0Out[1];
        if (crop_.on) {  // our texture holds only the bounds' part (updateCrop)
          arr[0].bounds = crop_.outBounds[0];
          arr[1].bounds = crop_.outBounds[1];
        }
      }
      real_->SubmitLayer(arr);
    }
  }

  void logPresentStall(const char* tag, double presMs, double preMs, const SwapSetInfo& layer0Info,
                       SharedTextureHandle_t syncTexture, double dtMs) {
    if (presMs <= 50.0 || stallLogs_ >= 200) return;
    stallLogs_++;
    uint32_t pid1 = 0, w1 = 0, h1 = 0;
    if (queuedLayers_.size() > 1) {
      std::lock_guard<std::mutex> lk2(swapMu_);
      if (auto it = swapByHandle_.find(queuedLayers_[1].eye[0].hTexture); it != swapByHandle_.end()) {
        pid1 = it->second.pid;
        w1 = it->second.w;
        h1 = it->second.h;
      }
    }
    af::IpcHub::instance().log(
        "STALL %s=%.2f pre=%.2f prevPost=%.2f size=%ux%u pid0=%u layers=%zu layer1=%ux%u pid1=%u sync=0x%llx sinceLastPresent=%.2f",
        tag, presMs, preMs, lastPostMs_, layer0Info.w, layer0Info.h, layer0Info.pid, queuedLayers_.size(), w1, h1,
        pid1, (unsigned long long)syncTexture, dtMs);
  }

  IVRDriverDirectModeComponent* real_;
  std::mutex realMu_;
  std::mutex swapMu_;
  std::unordered_map<SharedTextureHandle_t, SwapSetInfo> swapByHandle_;

  af::D3D11Bridge bridge_;
  // ---- FG on/off policy (2026-12-04) ----
  // Doubling under VD holds the app to 2 vsyncs per frame (45 fps at 90 Hz), so while on the app's own rate is not
  // seen in dt. aggressive (default): on when the app's own rate (mean of the last kSingleWin single-Present dt) is
  // under 90 % of the refresh; off when the app is done well within a vsync after we release it (median rdy), then the
  // single-Present dt decides again (an off that bounces back on at once doubles the minimum on-time). adaptive: on at
  // 60 fps or slower (16.5 ms), off when a probe frame (every kDoubleProbeEvery) shows < 15 ms. Both: at least
  // fgHoldNeed_ frames on (kOffHold off) between switches, a load (see presentSeq_ / kLoadDtMs) turns off.
  static constexpr int kSingleWin = 8, kRdyWin = 9, kMinHold = 90, kMaxHold = 1440, kOffHold = 30;
  double singleDt_[kSingleWin] = {}, rdyHist_[kRdyWin] = {}, lastSingleDt_ = 0.0;
  int singleIdx_ = 0, singleCount_ = 0, rdyIdx_ = 0, rdyCount_ = 0;
  bool fgOn_ = false, fgStall_ = false, fgOffByRdy_ = false;
  // stall -> off: dt over kLoadDtMs, or a second dt over 100 ms within kStallWin Presents of the previous one
  static constexpr double kLoadDtMs = 300.0;
  static constexpr int64_t kStallWin = 30;
  int64_t presentSeq_ = 0, lastStallSeq_ = -1000000;
  int fgHold_ = 0, fgHoldNeed_ = kMinHold, diagSwitches_ = 0;

  void fgSwitch(bool on, bool byRdy) {
    fgOn_ = on;
    fgOffByRdy_ = !on && byRdy;
    fgHold_ = 0;
    singleCount_ = rdyCount_ = 0;
    lastSingleDt_ = 0.0;
    diagSwitches_++;
  }
  void fgPolicyStep(bool doubleMode, bool aggressive, bool fgMode) {
    if (!doubleMode) {
      fgOn_ = fgStall_ = false;
      return;
    }
    if (fgHold_ < 1000000) fgHold_++;
    const double V = vsyncMs_;
    if (fgStall_) {
      fgStall_ = false;
      if (fgOn_) fgSwitch(false, false);
      singleCount_ = 0;
      return;
    }
    if (!fgOn_) {
      // an off from rdy may come straight back (the app did not fit after all): no minimum wait, but count it
      const bool bounce = fgOffByRdy_ && fgHold_ < kSingleWin + 20;
      if (!fgOffByRdy_ && fgHold_ < kOffHold) return;
      if (singleCount_ < kSingleWin) return;
      double sum = 0.0;
      for (int i = 0; i < kSingleWin; i++) sum += singleDt_[i];
      const double onMs = aggressive ? V / 0.9 : 16.5;
      if (sum / kSingleWin >= onMs) {
        fgHoldNeed_ = bounce ? std::min(kMaxHold, fgHoldNeed_ * 2) : kMinHold;
        fgSwitch(true, false);
      } else if (fgOffByRdy_ && fgHold_ >= kSingleWin + 20) {
        fgOffByRdy_ = false;  // the off held: normal minimum wait from here
        fgHoldNeed_ = kMinHold;
      }
      return;
    }
    if (fgHold_ < fgHoldNeed_) return;
    if (aggressive && fgMode) {
      if (rdyCount_ < kRdyWin) return;
      double v[kRdyWin];
      std::copy(rdyHist_, rdyHist_ + kRdyWin, v);
      std::nth_element(v, v + kRdyWin / 2, v + kRdyWin);
      if (v[kRdyWin / 2] < 0.75 * V) fgSwitch(false, true);
    } else if (lastSingleDt_ > 0.0) {
      const double offMs = aggressive ? 1.05 * V : 15.0;
      if (lastSingleDt_ < offMs) fgSwitch(false, false);
      lastSingleDt_ = 0.0;
    }
  }
  struct PosePair {
    HmdMatrix34_t eye[2];
    bool wasCompositor = false;
    bool valid = false;
  };
  std::unordered_map<uint64_t, PosePair> prevPosesBySlot_;  // by slot id

  std::vector<LayerPair> queuedLayers_;
  SharedTextureHandle_t firstLayerTex_[2] = {0, 0};
  SharedTextureHandle_t prevEye0Tex_ = 0, prevEye1Tex_ = 0;
  bool loggedFirstSubmit_ = false;
  bool loggedFirstTiming_ = false;
  uint32_t lastPostThrottle_ = UINT32_MAX, lastPostPredict_ = UINT32_MAX;
  uint32_t lastFtInFlags_ = UINT32_MAX, lastFtOutFlags_ = UINT32_MAX, diagFtLastFlags_ = 0;
  int ftEventLogs_ = 0;
  uint64_t diagFtCount_ = 0, diagFtPres_ = 0, diagFtMis_ = 0, diagFtDrop_ = 0;
  uint64_t diagPredCount_ = 0;
  double diagPredSum_ = 0.0, diagPredMin_ = 1e9, diagPredMax_ = -1e9;

  double lastPresentMs_ = 0.0;
  static constexpr int kDoubleProbeEvery = 30;
  int doubledRun_ = 0;
  HmdMatrix34_t prevAppPose_{};
  uint64_t diagAppNewCount_ = 0, diagMultiLayerCount_ = 0;
  size_t diagMaxLayers_ = 0;
  uint32_t diagLayer1Pid_ = 0;
  uint64_t diagSingleMulti_ = 0;  // frames not doubled because of fg_off_dashboard
  uint64_t diagPrevDrops_ = 0;    // the ring's previous frame forgotten (not the frame just before, 2026-12-07)
  uint64_t diagCompFrames_ = 0;   // frames with layer 0 from vrcompositor (not doubled)
  uint64_t lastBridgeSlot_ = 0;  // slot id / presentSeq_ of the last frame ingested into a ring
  double lastBridgeUseMs_ = 0.0;  // last Present that used the bridge
  bool bridgeIdleReleased_ = true;
  static constexpr double kBridgeIdleMs = 10000.0;  // bridge unused this long: its slots and engines go
  int64_t lastBridgeSeq_ = -2;
  double winStartMs_ = 0.0;
  uint64_t winPresents_ = 0;
  uint64_t winNewFrames_ = 0;
  std::atomic<uint64_t> winOutPresents_{0};

  double diagLastLogMs_ = 0.0;
  uint64_t diagInCount_ = 0;
  uint64_t diagNewCount_ = 0;
  uint64_t diagOut1Count_ = 0;
  uint64_t diagOut2Count_ = 0;
  uint64_t diagMidPostCount_ = 0;
  uint64_t diagPostCount_ = 0;
  struct NetPend {
    bool valid = false;
    double relMs = 0.0, callMs = 0.0;
  } netPend_;
  uint64_t diagRdyCount_ = 0, diagRdyCallCount_ = 0, diagNetCount_ = 0;
  double diagNetGpuSum_ = 0.0, diagNetGpuMax_ = 0.0, diagNetReadySum_ = 0.0, diagNetReadyMax_ = 0.0;
  double diagRdySum_ = 0.0, diagRdyMin_ = 1e9, diagRdyMax_ = 0.0, diagRdyCallSum_ = 0.0;
  uint64_t diagGapCount_ = 0;
  double diagSumDtMs_ = 0.0, diagMaxDtMs_ = 0.0;
  double diagSumGapMs_ = 0.0, diagMaxGapMs_ = 0.0;
  double diagSumPreMs_ = 0.0, diagMaxPreMs_ = 0.0, lastPostMs_ = 0.0;
  int stallLogs_ = 0;
  double diagSumPres1Ms_ = 0.0, diagMaxPres1Ms_ = 0.0;
  double diagSumMidPostMs_ = 0.0, diagMaxMidPostMs_ = 0.0;
  double diagSumPres2Ms_ = 0.0, diagMaxPres2Ms_ = 0.0;
  double diagSumPostMs_ = 0.0, diagMaxPostMs_ = 0.0;
};

// ---------------------------------------------------------------------------
// VirtualDisplay Proxy
// ---------------------------------------------------------------------------
class ProxyVirtualDisplay : public IVRVirtualDisplay {
 public:
  explicit ProxyVirtualDisplay(IVRVirtualDisplay* real) : real_(real) {
    af::IpcHub::instance().stats().activeComponentKind = 2;
    af::IpcHub::instance().log("Wrapped IVRVirtualDisplay (%p)", (void*)real_);
  }

  void Present(const PresentInfo_t* pPresentInfo, uint32_t unPresentInfoSize) override {
    double t0 = qpcMsNow();
    auto& ipc = af::IpcHub::instance();
    auto& st = ipc.stats();
    st.presentCount++;
    st.outPresentCount++;
    if (pPresentInfo && !loggedFirst_) {
      loggedFirst_ = true;
      ipc.log("IVRVirtualDisplay::Present handle=0x%llx vsync=%d frameId=%llu",
              (unsigned long long)pPresentInfo->backbufferTextureHandle, (int)pPresentInfo->vsync,
              (unsigned long long)pPresentInfo->nFrameId);
    }
    if (lastPresentMs_ > 0.0) st.presentIntervalMs = t0 - lastPresentMs_;
    lastPresentMs_ = t0;
    real_->Present(pPresentInfo, unPresentInfoSize);
  }

  void WaitForPresent() override { real_->WaitForPresent(); }
  bool GetTimeSinceLastVsync(float* pfSecondsSinceLastVsync, uint64_t* pulFrameCounter) override {
    return real_->GetTimeSinceLastVsync(pfSecondsSinceLastVsync, pulFrameCounter);
  }

 private:
  IVRVirtualDisplay* real_;
  bool loggedFirst_ = false;
  double lastPresentMs_ = 0.0;
};

// ---------------------------------------------------------------------------
// DisplayComponent Proxy (observation)
// ---------------------------------------------------------------------------
class ProxyDisplayComponent : public IVRDisplayComponent {
 public:
  explicit ProxyDisplayComponent(IVRDisplayComponent* real) : real_(real) {
    g_realDisplay = real;
    af::IpcHub::instance().log("Wrapped IVRDisplayComponent (%p)", (void*)real_);
  }
  void GetWindowBounds(int32_t* pnX, int32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight) override {
    real_->GetWindowBounds(pnX, pnY, pnWidth, pnHeight);
  }
  bool IsDisplayOnDesktop() override { return real_->IsDisplayOnDesktop(); }
  bool IsDisplayRealDisplay() override { return real_->IsDisplayRealDisplay(); }
  void GetRecommendedRenderTargetSize(uint32_t* pnWidth, uint32_t* pnHeight) override {
    real_->GetRecommendedRenderTargetSize(pnWidth, pnHeight);
    if (pnWidth && pnHeight) {
      auto& st = af::IpcHub::instance().stats();
      st.recWidth.store(*pnWidth, std::memory_order_relaxed);
      st.recHeight.store(*pnHeight, std::memory_order_relaxed);
      if (!loggedRec_) {
        loggedRec_ = true;
        af::IpcHub::instance().log("IVRDisplayComponent::GetRecommendedRenderTargetSize -> %ux%u", *pnWidth, *pnHeight);
      }
    }
  }
  void GetEyeOutputViewport(EVREye eEye, uint32_t* pnX, uint32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight) override {
    real_->GetEyeOutputViewport(eEye, pnX, pnY, pnWidth, pnHeight);
  }
  void GetProjectionRaw(EVREye eEye, float* pfLeft, float* pfRight, float* pfTop, float* pfBottom) override {
    real_->GetProjectionRaw(eEye, pfLeft, pfRight, pfTop, pfBottom);
  }
  DistortionCoordinates_t ComputeDistortion(EVREye eEye, float fU, float fV) override {
    return real_->ComputeDistortion(eEye, fU, fV);
  }
  bool ComputeInverseDistortion(HmdVector2_t* pResult, EVREye eEye, uint32_t unChannel, float fU, float fV) override {
    return real_->ComputeInverseDistortion(pResult, eEye, unChannel, fU, fV);
  }

 private:
  IVRDisplayComponent* real_;
  bool loggedRec_ = false;
};

// ---------------------------------------------------------------------------
// DirectMode_008 <-> DirectMode_009 bridge (for drivers like PICO Connect)
// 008's SubmitLayerPerEye_t lacks flHmdPosePredictionTimeInSecondsFromNow.
// ---------------------------------------------------------------------------
struct SubmitLayerPerEye008_t {
  SharedTextureHandle_t hTexture, hDepthTexture;
  VRTextureBounds_t bounds;
  HmdMatrix44_t mProjection;
  HmdMatrix34_t mHmdPose;
};

class IVRDriverDirectModeComponent008 {
 public:
  virtual void CreateSwapTextureSet(uint32_t unPid, const IVRDriverDirectModeComponent::SwapTextureSetDesc_t* pDesc,
                                    IVRDriverDirectModeComponent::SwapTextureSet_t* pOut) = 0;
  virtual void DestroySwapTextureSet(SharedTextureHandle_t sharedTextureHandle) = 0;
  virtual void DestroyAllSwapTextureSets(uint32_t unPid) = 0;
  virtual void GetNextSwapTextureSetIndex(SharedTextureHandle_t sharedTextureHandles[2], uint32_t (*pIndices)[2]) = 0;
  virtual void SubmitLayer(const SubmitLayerPerEye008_t (&perEye)[2]) = 0;
  virtual void Present(SharedTextureHandle_t syncTexture) = 0;
  virtual void PostPresent(const IVRDriverDirectModeComponent::Throttling_t* pThrottling) = 0;
  virtual void GetFrameTiming(DriverDirectMode_FrameTiming* pFrameTiming) = 0;
};

class RealDirectMode008As009 : public IVRDriverDirectModeComponent {
 public:
  explicit RealDirectMode008As009(IVRDriverDirectModeComponent008* real008) : real_(real008) {}
  void CreateSwapTextureSet(uint32_t unPid, const SwapTextureSetDesc_t* pDesc, SwapTextureSet_t* pOut) override {
    real_->CreateSwapTextureSet(unPid, pDesc, pOut);
  }
  void DestroySwapTextureSet(SharedTextureHandle_t h) override { real_->DestroySwapTextureSet(h); }
  void DestroyAllSwapTextureSets(uint32_t unPid) override { real_->DestroyAllSwapTextureSets(unPid); }
  void GetNextSwapTextureSetIndex(SharedTextureHandle_t h[2], uint32_t (*pIndices)[2]) override {
    real_->GetNextSwapTextureSetIndex(h, pIndices);
  }
  void SubmitLayer(const SubmitLayerPerEye_t (&perEye)[2]) override {
    SubmitLayerPerEye008_t e008[2];
    for (int i = 0; i < 2; i++) {
      e008[i].hTexture = perEye[i].hTexture;
      e008[i].hDepthTexture = perEye[i].hDepthTexture;
      e008[i].bounds = perEye[i].bounds;
      e008[i].mProjection = perEye[i].mProjection;
      e008[i].mHmdPose = perEye[i].mHmdPose;
    }
    real_->SubmitLayer(e008);
  }
  void Present(SharedTextureHandle_t syncTexture) override { real_->Present(syncTexture); }
  void PostPresent(const Throttling_t* pThrottling) override { real_->PostPresent(pThrottling); }
  void GetFrameTiming(DriverDirectMode_FrameTiming* pFrameTiming) override { real_->GetFrameTiming(pFrameTiming); }

 private:
  IVRDriverDirectModeComponent008* real_;
};

class ExposeDirectMode008 : public IVRDriverDirectModeComponent008 {
 public:
  explicit ExposeDirectMode008(ProxyDirectModeComponent* proxy) : proxy_(proxy) {}
  void CreateSwapTextureSet(uint32_t unPid, const IVRDriverDirectModeComponent::SwapTextureSetDesc_t* pDesc,
                            IVRDriverDirectModeComponent::SwapTextureSet_t* pOut) override {
    proxy_->CreateSwapTextureSet(unPid, pDesc, pOut);
  }
  void DestroySwapTextureSet(SharedTextureHandle_t h) override { proxy_->DestroySwapTextureSet(h); }
  void DestroyAllSwapTextureSets(uint32_t unPid) override { proxy_->DestroyAllSwapTextureSets(unPid); }
  void GetNextSwapTextureSetIndex(SharedTextureHandle_t h[2], uint32_t (*pIndices)[2]) override {
    proxy_->GetNextSwapTextureSetIndex(h, pIndices);
  }
  void SubmitLayer(const SubmitLayerPerEye008_t (&perEye)[2]) override {
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t e009[2]{};
    for (int i = 0; i < 2; i++) {
      e009[i].hTexture = perEye[i].hTexture;
      e009[i].hDepthTexture = perEye[i].hDepthTexture;
      e009[i].bounds = perEye[i].bounds;
      e009[i].mProjection = perEye[i].mProjection;
      e009[i].mHmdPose = perEye[i].mHmdPose;
      e009[i].flHmdPosePredictionTimeInSecondsFromNow = 0.0f;
    }
    proxy_->SubmitLayer(e009);
  }
  void Present(SharedTextureHandle_t syncTexture) override { proxy_->Present(syncTexture); }
  void PostPresent(const IVRDriverDirectModeComponent::Throttling_t* pThrottling) override {
    proxy_->PostPresent(pThrottling);
  }
  void GetFrameTiming(DriverDirectMode_FrameTiming* pFrameTiming) override { proxy_->GetFrameTiming(pFrameTiming); }

 private:
  ProxyDirectModeComponent* proxy_;
};

// ---------------------------------------------------------------------------
// TrackedDeviceServerDriver Shim (wraps HMD added by oculus/vrlink/VD/PICO)
// ---------------------------------------------------------------------------
class ShimTrackedDeviceServerDriver : public ITrackedDeviceServerDriver {
 public:
  ShimTrackedDeviceServerDriver(ITrackedDeviceServerDriver* real, std::string serial)
      : real_(real), serial_(std::move(serial)) {}

  EVRInitError Activate(uint32_t unObjectId) override {
    EVRInitError err = real_->Activate(unObjectId);
    af::IpcHub::instance().log("Shim HMD '%s' Activate(id=%u) -> %d", serial_.c_str(), unObjectId, (int)err);
    return err;
  }
  void Deactivate() override {
    af::IpcHub::instance().log("Shim HMD '%s' Deactivate()", serial_.c_str());
    if (directMode_) directMode_->shutdown();
    real_->Deactivate();
  }
  void EnterStandby() override { real_->EnterStandby(); }

  void* GetComponent(const char* pchComponentNameAndVersion) override {
    void* comp = real_->GetComponent(pchComponentNameAndVersion);
    af::IpcHub::instance().log("Shim HMD GetComponent('%s') -> %p",
                               pchComponentNameAndVersion ? pchComponentNameAndVersion : "(null)", comp);
    if (!comp || !pchComponentNameAndVersion) return comp;

    if (strcmp(pchComponentNameAndVersion, IVRDriverDirectModeComponent_Version) == 0) {
      if (!directMode_) directMode_ = std::make_unique<ProxyDirectModeComponent>((IVRDriverDirectModeComponent*)comp);
      return directMode_.get();
    }
    if (strcmp(pchComponentNameAndVersion, "IVRDriverDirectModeComponent_008") == 0) {
      if (!expose008_) {
        real008As009_ = std::make_unique<RealDirectMode008As009>((IVRDriverDirectModeComponent008*)comp);
        directMode_ = std::make_unique<ProxyDirectModeComponent>(real008As009_.get());
        expose008_ = std::make_unique<ExposeDirectMode008>(directMode_.get());
      }
      return expose008_.get();
    }
    if (strcmp(pchComponentNameAndVersion, IVRVirtualDisplay_Version) == 0) {
      if (!virtDisplay_) virtDisplay_ = std::make_unique<ProxyVirtualDisplay>((IVRVirtualDisplay*)comp);
      return virtDisplay_.get();
    }
    if (strcmp(pchComponentNameAndVersion, IVRDisplayComponent_Version) == 0 ||
        strcmp(pchComponentNameAndVersion, "IVRDisplayComponent_002") == 0) {
      if (!displayComp_) displayComp_ = std::make_unique<ProxyDisplayComponent>((IVRDisplayComponent*)comp);
      return displayComp_.get();
    }
    return comp;
  }

  void DebugRequest(const char* pchRequest, char* pchResponseBuffer, uint32_t unResponseBufferSize) override {
    real_->DebugRequest(pchRequest, pchResponseBuffer, unResponseBufferSize);
  }
  DriverPose_t GetPose() override { return real_->GetPose(); }

 private:
  ITrackedDeviceServerDriver* real_;
  std::string serial_;
  std::unique_ptr<RealDirectMode008As009> real008As009_;
  std::unique_ptr<ProxyDirectModeComponent> directMode_;
  std::unique_ptr<ExposeDirectMode008> expose008_;
  std::unique_ptr<ProxyVirtualDisplay> virtDisplay_;
  std::unique_ptr<ProxyDisplayComponent> displayComp_;
};

// ---------------------------------------------------------------------------
// IVRServerDriverHost::TrackedDeviceAdded vtable hook
// ---------------------------------------------------------------------------
using TrackedDeviceAddedFn = bool(__fastcall*)(IVRServerDriverHost* self, const char* pchSerial, ETrackedDeviceClass eClass, ITrackedDeviceServerDriver* pDriver);
using PoseUpdatedFn = void(__fastcall*)(IVRServerDriverHost* self, uint32_t which, const DriverPose_t& pose, uint32_t size);
PoseUpdatedFn g_origPoseUpdated = nullptr;

// 2026-12-14: vtable slot 1, the HMD's pose (device 0) with the jitter added
void __fastcall HookedPoseUpdated(IVRServerDriverHost* self, uint32_t which, const DriverPose_t& pose, uint32_t size) {
  float jx, jy;
  double tx, ty;
  if (which == k_unTrackedDeviceIndex_Hmd && pose.poseIsValid && size >= sizeof(DriverPose_t) && jitterNow(jx, jy, tx, ty)) {
    const DriverPose_t p = jitteredPose(pose, jx, jy, tx, ty);
    const uint64_t n = g_jitterApplied.fetch_add(1, std::memory_order_relaxed);
    if (n % 20000 == 0) af::IpcHub::instance().log("jitter: %llu HMD pose updates jittered (frame %u: %.3f, %.3f px)",
                                                   (unsigned long long)n, g_jitterFrame.load(), jx, jy);
    g_origPoseUpdated(self, which, p, size);
    return;
  }
  g_origPoseUpdated(self, which, pose, size);
}

std::mutex g_hookMu;
void** g_hookedVtable = nullptr;
TrackedDeviceAddedFn g_origTrackedDeviceAdded = nullptr;
std::vector<std::unique_ptr<ShimTrackedDeviceServerDriver>> g_shimmedHmds;

bool __fastcall HookedTrackedDeviceAdded(IVRServerDriverHost* self, const char* pchSerial, ETrackedDeviceClass eClass, ITrackedDeviceServerDriver* pDriver) {
  auto& ipc = af::IpcHub::instance();
  ipc.log("HookedTrackedDeviceAdded(serial='%s', class=%d, ptr=%p)",
          pchSerial ? pchSerial : "", (int)eClass, (void*)pDriver);

  if (eClass == TrackedDeviceClass_HMD && pDriver) {
    auto shim = std::make_unique<ShimTrackedDeviceServerDriver>(pDriver, pchSerial ? pchSerial : "HMD");
    ITrackedDeviceServerDriver* raw = shim.get();
    {
      std::lock_guard<std::mutex> lk(g_hookMu);
      g_shimmedHmds.push_back(std::move(shim));
    }
    return g_origTrackedDeviceAdded(self, pchSerial, eClass, raw);
  }
  return g_origTrackedDeviceAdded(self, pchSerial, eClass, pDriver);
}

void installTrackedDeviceAddedHook(IVRDriverContext* ctx) {
  if (!ctx) return;
  auto& ipc = af::IpcHub::instance();
  EVRInitError err = VRInitError_None;
  auto* host = (IVRServerDriverHost*)ctx->GetGenericInterface(IVRServerDriverHost_Version, &err);
  ipc.log("GetGenericInterface('%s') -> %p (err=%d)", IVRServerDriverHost_Version, (void*)host, (int)err);
  if (!host) return;

  std::lock_guard<std::mutex> lk(g_hookMu);
  void** vtbl = *(void***)host;
  if (g_hookedVtable == vtbl && g_origTrackedDeviceAdded) return;
  if (vtbl[0] == (void*)&HookedTrackedDeviceAdded) return;

  DWORD oldProt = 0;
  if (!VirtualProtect(&vtbl[0], 2 * sizeof(void*), PAGE_READWRITE, &oldProt)) {
    ipc.log("ERROR: VirtualProtect failed on vtable %p (err=%lu)", (void*)vtbl, (unsigned long)GetLastError());
    return;
  }
  g_origTrackedDeviceAdded = (TrackedDeviceAddedFn)vtbl[0];
  vtbl[0] = (void*)&HookedTrackedDeviceAdded;
  g_origPoseUpdated = (PoseUpdatedFn)vtbl[1];  // 2026-12-14: the pose jitter (off unless jitter_px > 0)
  vtbl[1] = (void*)&HookedPoseUpdated;
  g_hookedVtable = vtbl;
  DWORD dummy = 0;
  VirtualProtect(&vtbl[0], 2 * sizeof(void*), oldProt, &dummy);
  ipc.log("Installed IVRServerDriverHost::TrackedDeviceAdded hook (vtbl=%p, orig=%p)",
          (void*)vtbl, (void*)g_origTrackedDeviceAdded);
}

void removeTrackedDeviceAddedHook() {
  std::lock_guard<std::mutex> lk(g_hookMu);
  if (g_hookedVtable && g_origTrackedDeviceAdded && g_hookedVtable[0] == (void*)&HookedTrackedDeviceAdded) {
    DWORD oldProt = 0;
    if (VirtualProtect(&g_hookedVtable[0], 2 * sizeof(void*), PAGE_READWRITE, &oldProt)) {
      g_hookedVtable[0] = (void*)g_origTrackedDeviceAdded;
      if (g_origPoseUpdated && g_hookedVtable[1] == (void*)&HookedPoseUpdated) g_hookedVtable[1] = (void*)g_origPoseUpdated;
      DWORD dummy = 0;
      VirtualProtect(&g_hookedVtable[0], 2 * sizeof(void*), oldProt, &dummy);
    }
  }
  g_hookedVtable = nullptr;
  g_origTrackedDeviceAdded = nullptr;
  for (auto& h : g_shimmedHmds) {
    // Cleanup handled in Deactivate, safe clear here
  }
  g_shimmedHmds.clear();
}

const char* const kInterfaceVersions[] = {
    IServerTrackedDeviceProvider_Version,
    ITrackedDeviceServerDriver_Version,
    IVRDisplayComponent_Version,
    IVRDriverDirectModeComponent_Version,
    IVRVirtualDisplay_Version,
    IVRCompositorPluginProvider_Version,
    nullptr,
};

// 2026-12-13: SteamVR's resolution settings, logged at start and whenever they change (to tell apart what SteamVR
// asks for from what the app renders: the eye texture size and layer 0's bounds are logged separately). The global
// scale (steamvr/supersampleScale, used when supersampleManualOverride is on) and VRChat's per-app resolutionScale (%).
// SteamVR's % is read as a pixel count, so the expected eye size per axis is the HMD's recommended size times
// sqrt(scale) (an assumption to check against the log).
struct ResSettings {
  float ss = -1.0f;
  int manual = -1;
  float vrcPct = -1.0f;
  bool operator!=(const ResSettings& o) const { return ss != o.ss || manual != o.manual || vrcPct != o.vrcPct; }
};
ResSettings readResSettings() {
  ResSettings r;
  IVRSettings* st = VRSettings();
  if (!st) return r;
  EVRSettingsError e = VRSettingsError_None;
  const float ss = st->GetFloat(k_pch_SteamVR_Section, k_pch_SteamVR_SupersampleScale_Float, &e);
  r.ss = e == VRSettingsError_None ? ss : -1.0f;  // -1: not set (SteamVR's default 1.0)
  e = VRSettingsError_None;
  const bool man = st->GetBool(k_pch_SteamVR_Section, k_pch_SteamVR_SupersampleManualOverride_Bool, &e);
  r.manual = e == VRSettingsError_None ? (man ? 1 : 0) : -1;
  e = VRSettingsError_None;
  const float pct = st->GetFloat("steam.app.438100", "resolutionScale", &e);
  r.vrcPct = e == VRSettingsError_None ? pct : -1.0f;
  return r;
}
void logResSettings(const ResSettings& r, const char* why) {
  uint32_t recW = 0, recH = 0;
  if (g_realDisplay) g_realDisplay->GetRecommendedRenderTargetSize(&recW, &recH);
  const double g = r.ss > 0.0f ? r.ss : 1.0, a = r.vrcPct > 0.0f ? r.vrcPct / 100.0 : 1.0;
  const double f = std::sqrt(g * a);
  af::IpcHub::instance().log(
      "SteamVR resolution (%s): supersampleScale=%s%.3f manualOverride=%d VRChat resolutionScale=%s%.0f%% | HMD "
      "recommended %ux%u -> expected VRChat eye ~%ux%u (x%.3f per axis, if %% = pixel count)",
      why, r.ss < 0.0f ? "unset/" : "", g, r.manual, r.vrcPct < 0.0f ? "unset/" : "", a * 100.0, recW, recH,
      (uint32_t)(recW * f + 0.5), (uint32_t)(recH * f + 0.5), f);
}

class AmplifiedFramesServerProvider : public IServerTrackedDeviceProvider {
 public:
  EVRInitError Init(IVRDriverContext* pDriverContext) override {
    af::IpcHub::instance().start();
    af::IpcHub::instance().log("AmplifiedFramesServerProvider::Init()");
    af::IpcHub::instance().log("driver: %s", dllPath().c_str());
    // our own driver context (the real HMD driver keeps its own): for VRSettings and this driver's event queue
    VR_INIT_SERVER_DRIVER_CONTEXT(pDriverContext);
    installTrackedDeviceAddedHook(pDriverContext);
    res_ = readResSettings();
    logResSettings(res_, "start");
    return VRInitError_None;
  }
  void Cleanup() override {
    af::IpcHub::instance().log("AmplifiedFramesServerProvider::Cleanup()");
    removeTrackedDeviceAddedHook();
    af::IpcHub::instance().stop();
  }
  const char* const* GetInterfaceVersions() override { return kInterfaceVersions; }
  void RunFrame() override {
    // settings change events (and a re-read every ~2 s: a per-app section may change without one reaching us)
    bool check = false;
    VREvent_t ev{};
    while (VRServerDriverHost() && VRServerDriverHost()->PollNextEvent(&ev, sizeof(ev)))
      if (ev.eventType == VREvent_SteamVRSectionSettingChanged) check = true;
    const double now = qpcMsNow();
    if (now - resCheckMs_ > 2000.0) check = true;
    if (!check) return;
    resCheckMs_ = now;
    const ResSettings r = readResSettings();
    if (r != res_) {
      res_ = r;
      logResSettings(r, "changed");
    } else if (!resWithHmd_ && g_realDisplay) {  // at Init the HMD was not added yet (no recommended size)
      logResSettings(r, "HMD up");
    }
    if (g_realDisplay) resWithHmd_ = true;
  }
  bool ShouldBlockStandbyMode() override { return false; }
  void EnterStandby() override {}
  void LeaveStandby() override {}

 private:
  ResSettings res_;
  double resCheckMs_ = 0.0;
  bool resWithHmd_ = false;
};

class AmplifiedFramesCompositorProvider : public IVRCompositorPluginProvider {
 public:
  EVRInitError Init(IVRDriverContext* pDriverContext) override {
    af::IpcHub::instance().start();
    af::IpcHub::instance().log("AmplifiedFramesCompositorProvider::Init()");
    installTrackedDeviceAddedHook(pDriverContext);
    return VRInitError_None;
  }
  void Cleanup() override {
    af::IpcHub::instance().log("AmplifiedFramesCompositorProvider::Cleanup()");
    removeTrackedDeviceAddedHook();
    af::IpcHub::instance().stop();
  }
  const char* const* GetInterfaceVersions() override { return kInterfaceVersions; }
  void* GetComponent(const char* pchComponentNameAndVersion) override {
    af::IpcHub::instance().log("AmplifiedFramesCompositorProvider::GetComponent('%s')",
                               pchComponentNameAndVersion ? pchComponentNameAndVersion : "(null)");
    return nullptr;
  }
};

AmplifiedFramesServerProvider g_serverProvider;
AmplifiedFramesCompositorProvider g_compProvider;

}  // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID) {
  if (ul_reason_for_call == DLL_PROCESS_ATTACH) {
    DisableThreadLibraryCalls(hModule);
  }
  return TRUE;
}

extern "C" __declspec(dllexport) void* HmdDriverFactory(const char* pInterfaceName, int* pReturnCode) {
  if (pInterfaceName && strcmp(pInterfaceName, IServerTrackedDeviceProvider_Version) == 0) {
    if (pReturnCode) *pReturnCode = VRInitError_None;
    return &g_serverProvider;
  }
  if (pInterfaceName && strcmp(pInterfaceName, IVRCompositorPluginProvider_Version) == 0) {
    if (pReturnCode) *pReturnCode = VRInitError_None;
    return &g_compProvider;
  }

  if (pReturnCode) *pReturnCode = VRInitError_Init_InterfaceNotFound;
  return nullptr;
}
