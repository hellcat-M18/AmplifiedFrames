#pragma once
#define NOMINMAX
#include <windows.h>
#include <d3d11_1.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <openvr_driver.h>

#include "af_d3d12_stage.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

namespace af {

using Microsoft::WRL::ComPtr;

// Manages D3D11 shared texture interop inside vrserver.exe:
// - Opens incoming game eye textures (legacy or NT shared handles)
// - Caches a 2-frame ping-pong ring and proxy-owned swap texture sets per (w, h, fmt, samples)
// - Provides a 50% blend compute pass for Step 2-A 2x Present verification
class D3D11Bridge {
 public:
  bool init();
  void shutdown();

  // Ensures a cached slot exists for (w, h, outW, outH, dxgiFmt, samples, sr) and selects it as active.
  // outW/outH = 0 defaults to (w, h). sr: the slot runs SR (2026-12-13: an explicit flag, so SR also runs at 1x);
  // -1 = SR when the output size differs from the input (the old rule).
  bool ensureOutputSize(vr::IVRDriverDirectModeComponent* real, uint32_t w, uint32_t h, uint32_t dxgiFmt, uint32_t samples,
                        uint32_t ownerPid = 0, uint32_t outW = 0, uint32_t outH = 0, int sr = -1, uint32_t appPid = 0);
  // Drops the slots last used by app pid (appPid of ensureOutputSize) or whose output swap sets belong to pid, destroying
  // their output swap sets (call before the real DestroyAllSwapTextureSets).
  void dropSlotsForPid(vr::IVRDriverDirectModeComponent* real, uint32_t pid);
  /** 2026-12-16: the bridge has not been used for a while (a mode without it): drops every slot and unloads the D3D12
   *  engines (they load again on the next use). False (nothing done) while an engine is still loading. */
  bool releaseIdle(vr::IVRDriverDirectModeComponent* real);
  bool hasSlots() const { return !slots_.empty(); }
  /** 2026-12-16: the current slot took vrcompositor's own frame (dashboard, VD's screen): it is kept when stale (made
   *  again on the next dashboard it would hitch). Only the latest such slot is kept; LRU, releaseIdle and
   *  dropSlotsForPid still drop it. */
  void markCurrentSlotCompositor() {
    if (!curSlot_) return;
    curSlot_->tookCompositor = true;
    if (curSlot_->compositor) return;
    for (auto& s : slots_) s->compositor = false;
    curSlot_->compositor = true;
  }
  /** Id of the current slot (unique for the bridge's life, never reused; 0 = none) and whether a slot still exists. */
  uint64_t currentSlotId() const { return curSlot_ ? curSlot_->id : 0; }
  bool slotAlive(uint64_t id) const;

  // Copies incoming eye textures [L, R] into curSlot->ring[parity], optionally synchronizing via syncTexture.
  bool ingestEyePair(vr::SharedTextureHandle_t leftHandle, vr::SharedTextureHandle_t rightHandle, uint32_t flags,
                     vr::SharedTextureHandle_t syncTex);

  // Queries real_->GetNextSwapTextureSetIndex for curSlot's output swap sets, copies ring[parity] into them,
  // waits for GPU copy completion, and returns the output handles [L, R]. A 2x slot (sr) upscales instead
  // (upscaleRingToOutput).
  bool copyRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]);

  // Runs 0.5*prev + 0.5*cur blend (or FG interpolation) into curSlot's output swap sets at the index chosen by real_,
  // waits for GPU completion, and returns output handles [L, R]. A 2x slot (fg + sr) only runs FG then SR on D3D12
  // and returns false (nothing done) while either engine is not ready.
  bool blendRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]);

  // Runs 2x SR on ring[parity] -> blendTex -> curSlot's output swap sets (outW = 2*w, outH = 2*h; or smaller, between
  // w and 2w: SR at 2x, then resampled down to it on D3D12, 2026-12-06), falling back
  // to D3D11 bilinear 2x while NativeSrEngine is still loading on its worker thread.
  bool upscaleRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]);

  /** Whether the last blendRingToOutput ran on the FG engine. */
  bool lastWasFg() const { return lastWasFg_; }
  bool lastWasSr() const { return lastWasSr_; }
  bool netTimes(double outMs[6]) { return stage12State_ == 2 && stage12_.lastNetTimes(outMs); }
  bool srTimes(double outMs[4]) { return stage12State_ == 2 && stage12_.lastSrTimes(outMs); }
  double lastSrMs() const { return lastSrMs_; }
  /** 2026-12-26: pure engine-only GPU ms of the latest FG / SR runs (excludes game draw/fence/copy wait). */
  bool lastFgOnlyMs(double& ms) { return stage12State_ == 2 && stage12_.lastFgOnlyMs(ms); }
  bool lastSrOnlyMs(double& ms) { return stage12State_ == 2 && stage12_.lastSrOnlyMs(ms); }

  void finishFrame();

  /** SR I/O profile (2026-12-08) of the frames that went ingest -> D3D12 SR -> output copy (not doubled), since the
   *  last takeSrIoStats. GPU (D3D11 timestamps): in = ingest copies, xfer = after the ingest copies until the D3D11
   *  queue passed the Wait for the SR (Signal -> D3D12 -> Signal -> Wait), out = output copies, total = all of it;
   *  d12 = the D3D12 SR submission alone (D3D12 timestamps), hand = xfer - d12 (the two fence hand-offs). CPU:
   *  cpuIn = ingestEyePair (keyed mutexes, copies), cpuSr = Signal .. Wait (D3D12 recording + submit), wait12 = the
   *  CPU waits inside it, cpuOut = output copy. ms. */
  struct Acc {
    double sum = 0.0, max = 0.0;
    uint32_t n = 0;
    void add(double v) {
      sum += v;
      if (v > max) max = v;
      n++;
    }
    double avg() const { return n ? sum / n : 0.0; }
  };
  struct SrIoStats {
    uint32_t frames = 0, lost = 0;
    Acc in, xfer, d12, down, hand, out, total, cpuIn, cpuSr, wait12, cpuOut;  // down: the resample inside d12
  };
  SrIoStats takeSrIoStats() {
    profPoll();
    SrIoStats r = srIo_;
    srIo_ = SrIoStats{};
    return r;
  }
  /** 2026-12-07: forget the previous frame of the current slot (the next frame is not generated from it): the frame
   *  before this one did not go through this slot (another slot, a pass-through, a failed ingest). */
  void dropPrevFrame() {
    if (curSlot_) curSlot_->hasPrev = false;
  }

  // Ring of 32 own 1x1 keyed-mutex sync textures (legacy shared handles), each left released at key 0. Picks one
  // the real driver is not still holding and returns its handle; the Acquire/Release commands are issued on ctx_
  // after the caller's output-copy commands, so on the GPU timeline the mutex reaches key 0 only after our output
  // copy has finished. Using a ring avoids handing the same handle twice while the driver still reads it.
  // Returns 0 only if every slot stays busy (caller then falls back, see flushWaitGpu).
  vr::SharedTextureHandle_t prepareOwnSync();
  /** Waits (bounded by GPU work) for all D3D11 commands issued so far to complete on the GPU. Used only by the
   *  emergency fallback when the own-sync ring is exhausted and a Present must use the compositor's syncTexture. */
  void flushWaitGpu() { waitGpu(); }

  // Releases cached opened shared texture handles (e.g. on DestroySwapTextureSet).
  void forgetSharedHandle(vr::SharedTextureHandle_t h);
  void releaseLocalSwapReferences();

  // 2026-12-02: only Flush after GPU copies/dispatches instead of CPU-spinning in waitGpu()
  void setNoWait(bool v) { ingestNoWait_ = v; outputNoWait_ = v; }
  /** 2026-12-13: the next ingestEyePair copies only the part of each eye texture at (x[e], y[e]) with the current
   *  slot's size (layer 0's bounds), instead of the whole texture. */
  void setCrop(bool on, const uint32_t x[2], const uint32_t y[2]) {
    cropOn_ = on;
    for (int e = 0; e < 2; e++) {
      cropX_[e] = x[e];
      cropY_[e] = y[e];
    }
  }
  // 2026-12-03: what blendRingToOutput generates. D3D12Blend (d3d12_blend) and Fg (fg) run on D3D12 (D3D12Stage)
  // on the shared ring / blend textures, ordered by the shared fence; both fall back to the D3D11 blend while the
  // D3D12 side is not available (Fg: also while the engine is still loading on its worker thread).
  enum class Gen { D3D11Blend, D3D12Blend, Fg };
  void setGen(Gen g) { gen_ = g; }
  /** fg: the capture directory the engine loads (started on the first fg frame) and the static rule (< 0: the
   *  capture's own). */
  void setFgSource(const std::string& capDir, float staticRule, const std::string& backend = "") {
    fgCap_ = capDir; fgRule_ = staticRule; fgBackend_ = backend;
  }
  /** sr: exported SR model directory/name loaded by NativeSrEngine on its worker thread. */
  void setSrSource(const std::string& srDir) { srDir_ = srDir; }
  /** Loads the SR engine (on its own thread) without a frame for it yet. */
  void preloadSr();
  void setVkQueue(const std::string& q) { stage12_.setVkQueue(q); }
  void setSrPath(const std::string& p) { stage12_.setSrPath(p); }
  bool srFailedFor(const std::string& model) const { return stage12_.srFailedFor(model); }
  void requestSnapshot() { snapshotPending_ = true; }
  /** fg: rotation-only reprojection of the previous frame to the current frame's pose before generation (kWarpHLSL):
   *  rot[e] = Rs^T * Rt row-major (source = previous, target = current pose), proj[e] = projection tangents
   *  l, r, t, b (t: the upper edge, b: the lower one, y down; not OpenVR's raw order). on=false: off. */
  struct Warp {
    bool on = false;
    float rot[2][9] = {};
    float proj[2][4] = {};
    float prevUv[2][8] = {{1, 0, 0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0}};  // the same turn as a homography of uv (sr once)
  };
  void setWarp(const Warp& w) { warp_ = w; }
  /** 2026-12-16: the HMD's hidden area mesh of eye (triangles, 0..1 UV, v down): the warp takes nothing from it. */
  void setHiddenArea(int eye, const vr::HmdVector2_t* tris, uint32_t n) {
    ham_[eye & 1].assign(tris, tris + n);
    hamSeq_++;
  }
  /** 2027-01-02: fills the hidden area of the frame ingested last with the colours at its edge (fillHidden in the .cpp). */
  void setEdgeFill(bool on) {
    if (on && !edgeFill_) hamSeq_++;  // the masks made without it have no fill
    edgeFill_ = on;
  }
  void fillHidden();
  /** sr: per-eye recurrent homography (new output px -> previous output px, corner origin); reset restarts history. */
  struct SrMotion {
    bool reset = true;
    float m[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
    float jx = 0.0f, jy = 0.0f;  // current frame pose jitter in input eye px
    float rcas = 0.0f;           // user-requested additive RCAS sharpening (0..1)
  };
  void setSrMotion(const SrMotion& m) { srMotion_ = m; }
  /** 2027-01-03, sr_once: fg + sr upscales only the app's own frames, once each, and the generated frame is made by moving and
   *  blending the upscaled ones (it was made at the input's size and upscaled too). Before ensureOutputSize: the slot has the
   *  textures for one way or the other. Vulkan FG and SR only; with another engine it is off by itself. */
  void setSrOnce(bool on) {
    if (on && !srOnce_) onceRefused_ = false;
    srOnce_ = on;
  }
  bool srOnceActive() const { return curSlot_ && curSlot_->once; }
  /** fg: time of the generated frame between the previous (0) and the current (1) frame. */
  void setAlpha(float a) { alpha_ = a; }
  uint64_t d3d12Blends() const { return d3d12Blends_; }
  uint64_t d3d12Fallbacks() const { return d3d12Fallbacks_; }
  bool isReady() const { return ready_; }
  bool hasPrevFrame() const;
  /** The left eye as ingested last (af_pose_trace.h), and the device it lives on. */
  ID3D11ShaderResourceView* currentRingView() const { return curSlot_ ? curSlot_->ringSrv[0][curSlot_->parity].Get() : nullptr; }
  /** pose_trace: called with the left output texture and its swap index right after the copy into it (inside its keyed
   *  mutex, if any), then with null after both eyes' copies, before the Flush. Empty = off. */
  void setOutputTap(std::function<void(ID3D11Texture2D* left, uint32_t index)> f) { outputTap_ = std::move(f); }
  /** Index in the own sync ring that the last successful prepareOwnSync returned. */
  uint32_t lastOwnSyncIndex() const { return (uint32_t)((ownSyncNext_ + kOwnSyncCount - 1) % kOwnSyncCount); }
  /** pose_trace: another layer's texture on our device; null when it cannot be read without its own mutex. */
  ID3D11Texture2D* layerTexture(vr::SharedTextureHandle_t h, uint32_t flags) {
    OpenedTex* t = getOrOpen(h, flags);
    return t && !t->km ? t->tex.Get() : nullptr;
  }
  /** 2027-01-02: a layer of overlays drawn over every output from now on (after FG and SR), until setOverlays is called
   *  again. fmt: as the swap set was made; map[e]: output texture uv -> this layer's uv (scale x y, offset x y). */
  struct Overlay {
    vr::SharedTextureHandle_t h[2] = {};
    uint32_t flags = 0, fmt = 0;
    float map[2][4] = {{1, 1, 0, 0}, {1, 1, 0, 0}};
  };
  /** False, with the reason in why: they cannot be drawn into the current slot's outputs, and nothing will be. n = 0: off. */
  bool setOverlays(const Overlay* o, size_t n, const char** why = nullptr);
  ID3D11Device* device() const { return dev_.Get(); }
  ID3D11DeviceContext* context() const { return ctx_.Get(); }
  uint32_t width() const;
  uint32_t height() const;
  uint64_t syncKmFailures() const { return syncKmFailures_; }
  /** Frames whose syncTexture could not be acquired within kSyncWaitMs (passed through, 2026-12-07). */
  uint64_t syncTimeouts() const { return syncTimeouts_; }

 private:
  struct OpenedTex {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<IDXGIKeyedMutex> km;
    ComPtr<ID3D11ShaderResourceView> srv;  // setOverlays: an overlay layer's texture
    ComPtr<ID3D11RenderTargetView> rtv;    // setOverlays: one of our outputs
  };
  struct SizeSlot {
    uint32_t w = 0, h = 0, outW = 0, outH = 0, fmt = 0, samples = 1, pid = 0;
    uint32_t appPid = 0;  // the app whose layer 0 used this slot last (0 = not given)
    uint64_t id = 0;
    bool compositor = false;  // the latest slot that took vrcompositor's frames (kept when stale)
    bool tookCompositor = false;  // took them at any time (never superseded, dropSuperseded)
    ComPtr<ID3D11Texture2D> hamTex[2];  // hidden area mask, quarter resolution (buildHamMask)
    ComPtr<ID3D11ShaderResourceView> hamSrv[2];
    uint64_t hamBuilt = 0;  // hamSeq_ it was built for
    struct Fill {  // fillHidden, per eye
      bool ok = false, reading = false;
      int shown = -1;  // the check's answer as logged
      double readMs = -1e9;
      uint32_t tiles = 0;
      std::vector<D3D11_BOX> boxes;
      ComPtr<ID3D11Buffer> state, readback;
      ComPtr<ID3D11ShaderResourceView> edgeSrv, stripSrv, ptSrv, tileSrv, stateSrv;
      ComPtr<ID3D11UnorderedAccessView> stripUav[7], stateUav;
    } fill[2];
    bool sr = false;  // SR runs on this slot's frames (ring -> out), also when out has the ring's size
    bool hasPrev = false;
    int parity = 0;
    uint64_t lastUsedSeq = 0;
    static constexpr int kRings = 2;
    ComPtr<ID3D11Texture2D> ringTex[2][kRings];
    ComPtr<ID3D11ShaderResourceView> ringSrv[2][kRings];
    ComPtr<ID3D11Texture2D> blendTex[2];
    ComPtr<ID3D11UnorderedAccessView> blendUav[2];
    // fg + sr (2x slot): the generated frame at the ring's size, shared with the D3D12 stage (FG writes, SR reads)
    ComPtr<ID3D11Texture2D> midTex[2];
    HANDLE midNt[2] = {};
    // sr_once: the upscaled real frames by ring parity (Vulkan writes them), instead of midTex. realOk: of the frame in the ring
    bool once = false, realOk[kRings] = {};
    ComPtr<ID3D11Texture2D> realTex[2][kRings];
    HANDLE realNt[2][kRings] = {};
    ComPtr<ID3D11Texture2D> warpTex[2];
    ComPtr<ID3D11UnorderedAccessView> warpUav[2];
    bool hasOutSwap = false;
    vr::IVRDriverDirectModeComponent::SwapTextureSet_t outSwap[2] = {};
    OpenedTex* outOpened[2][3] = {};
    // NT handles of ringTex / blendTex (MISC_SHARED_NTHANDLE), opened by the D3D12 stage
    HANDLE ringNt[2][kRings] = {}, blendNt[2] = {};
    std::shared_ptr<D3D12Stage::Target> t12;
    bool t12Failed = false;
    ~SizeSlot() {
      for (auto& r : ringNt)
        for (HANDLE h : r)
          if (h) CloseHandle(h);
      for (auto& r : realNt)
        for (HANDLE h : r)
          if (h) CloseHandle(h);
      for (HANDLE h : blendNt)
        if (h) CloseHandle(h);
      for (HANDLE h : midNt)
        if (h) CloseHandle(h);
    }
  };

  OpenedTex* openSharedOn(ID3D11Device* dev, std::unordered_map<vr::SharedTextureHandle_t, OpenedTex>& cache,
                          vr::SharedTextureHandle_t h, uint32_t flags);
  OpenedTex* getOrOpen(vr::SharedTextureHandle_t h, uint32_t flags);
  bool startStage12();
  bool ensureD3D12Target();
  bool blendOnD3D12();
  void releaseSlot(SizeSlot* s);
  std::vector<std::unique_ptr<SizeSlot>>::iterator dropSlot(vr::IVRDriverDirectModeComponent* real,
                                                           std::vector<std::unique_ptr<SizeSlot>>::iterator it,
                                                           const char* why);
  void dropSuperseded(vr::IVRDriverDirectModeComponent* real, uint32_t appPid, uint64_t minUnused);
  void dropRetiredOuts(vr::IVRDriverDirectModeComponent* real, uint64_t minAge);
  void dropStaleSlots(vr::IVRDriverDirectModeComponent* real);  // before a slot is erased: lets the D3D12 queue finish with its textures
  bool createBlendResources();
  bool createWarpResources(ID3D11Device* dev, ComPtr<ID3D11ComputeShader>& cs, ComPtr<ID3D11Buffer>& cb,
                           ComPtr<ID3D11SamplerState>& samp);
  bool copyBlendToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]);
  /** Copies src[e] into the next output swap textures. */
  bool copyToOutput(vr::IVRDriverDirectModeComponent* real, ID3D11Texture2D* const src[2],
                    vr::SharedTextureHandle_t outHandles[2]);
  bool createOverlayResources();
  bool drawOverlays(int eye, OpenedTex* dst);
  void saveSnapshotPair(ID3D11Texture2D* inTex, ID3D11Texture2D* outTex, const char* tag);
  void waitGpu();
  void runWarp(const Warp& w, ID3D11ShaderResourceView* const src[2], ID3D11ShaderResourceView* const cur[2]);
  void buildHamMask(SizeSlot* s);
  bool createFillResources();
  void buildFill(SizeSlot* s, int e, const std::vector<uint8_t>& m, uint32_t mw, uint32_t mh);
  bool edgeFill_ = false;
  int fillState_ = 0;  // 0 not made yet, 1 ready, 2 failed
  uint32_t fillLogs_ = 0;
  ComPtr<ID3D11ComputeShader> csFillStrip_, csFillCheck_, csFill_;
  ComPtr<ID3D11Buffer> cbFill_;
  ComPtr<ID3D11SamplerState> sampAround_;
  std::vector<vr::HmdVector2_t> ham_[2];
  uint64_t hamSeq_ = 0;

  bool ready_ = false;
  ComPtr<ID3D11Device> dev_;
  ComPtr<ID3D11DeviceContext> ctx_;
  ComPtr<ID3D11DeviceContext4> ctx4_;
  ComPtr<ID3D11Query> qEvent_;

  std::vector<std::unique_ptr<SizeSlot>> slots_;
  SizeSlot* curSlot_ = nullptr;
  bool cropOn_ = false;
  uint32_t cropX_[2] = {}, cropY_[2] = {};
  uint64_t useSeq_ = 0, slotIdSeq_ = 0;
  static constexpr uint64_t kStaleUses = 1800;  // ~20 s at 90 Hz (ensureOutputSize calls)
  // 2026-12-30: a slot whose app went on to another size goes before the new one is made; when the app changed its size
  // less than kSizeSettleUses calls ago (sizes that alternate), only once it has not been used for that long
  static constexpr uint64_t kSizeSettleUses = 90;
  uint64_t lastNewSlotSeq_ = 0;
  // output sets of dropped slots: VD can still be reading the one it was handed last, so they go kOutKeepUses later
  struct RetiredOut {
    vr::SharedTextureHandle_t h[3];
    uint64_t seq;
  };
  std::vector<RetiredOut> retiredOuts_;
  static constexpr uint64_t kOutKeepUses = 30;
  uint64_t syncKmFailures_ = 0, syncTimeouts_ = 0;
  static constexpr UINT kSyncWaitMs = 5;
  bool ingestNoWait_ = false;
  bool outputNoWait_ = false;

  static constexpr int kOwnSyncCount = 32;
  ComPtr<ID3D11Texture2D> ownSyncTex_[kOwnSyncCount];
  ComPtr<IDXGIKeyedMutex> ownSyncKm_[kOwnSyncCount];
  vr::SharedTextureHandle_t ownSyncHandle_[kOwnSyncCount] = {};
  int ownSyncNext_ = 0;
  uint64_t ownSyncFailures_ = 0;

  D3D12Stage stage12_;
  Gen gen_ = Gen::D3D11Blend;
  // the D3D12 device is made on a worker thread (it took ~200 ms inside Present on 12/03): 0 not started,
  // 1 starting, 2 ready, 3 failed
  std::atomic<int> stage12State_{0};
  std::thread stage12Thread_;
  std::string fgCap_;
  std::string fgBackend_;
  float fgRule_ = -1.0f;
  std::string srDir_;
  uint64_t d3d12Blends_ = 0, d3d12Fallbacks_ = 0;

  ComPtr<ID3D11ComputeShader> csBlend_;
  ComPtr<ID3D11ComputeShader> csUpscale2x_;
  ComPtr<ID3D11Buffer> cbBlend_;
  ComPtr<ID3D11ComputeShader> csWarp_;
  ComPtr<ID3D11Buffer> cbWarp_;
  ComPtr<ID3D11SamplerState> sampLinear_;
  Warp warp_;
  bool srOnce_ = false, onceRefused_ = false;
  SrMotion srMotion_;
  float alpha_ = 0.5f;
  bool lastWasFg_ = false;
  bool lastWasSr_ = false;
  bool snapshotPending_ = false;
  std::function<void(ID3D11Texture2D*, uint32_t)> outputTap_;

  struct OverlayDraw {
    OpenedTex* tex[2];
    float map[2][4];
  };
  std::vector<OverlayDraw> overlays_;
  int ovlState_ = 0;  // 0 not made, 1 ready, -1 failed
  ComPtr<ID3D11VertexShader> vsOverlay_;
  ComPtr<ID3D11PixelShader> psOverlay_;
  ComPtr<ID3D11Buffer> cbOverlay_;
  ComPtr<ID3D11BlendState> bsOverlay_;
  ComPtr<ID3D11RasterizerState> rsOverlay_;

  std::unordered_map<vr::SharedTextureHandle_t, OpenedTex> cache_;

  // SR I/O profile (2026-12-08): ts[0] before / ts[1] after the ingest copies, ts[2] after the D3D11 Wait for the SR,
  // ts[3] after the output copies, in a TIMESTAMP_DISJOINT block. A record is opened at the ingest and kept only
  // when the frame went through upscaleRingToOutput on D3D12.
  struct ProfRec {
    ComPtr<ID3D11Query> disj, ts[4];
    int state = 0;  // 0 free, 1 recording, 2 waiting for the GPU
    uint64_t v2 = 0;
    double cpuIn = 0.0, cpuSr = 0.0, cpuOut = 0.0;
  };
  static constexpr int kProf = 6;
  ProfRec prof_[kProf];
  int profIdx_ = 0;
  ProfRec* profCur_ = nullptr;
  bool profOk_ = false;
  SrIoStats srIo_;
  double lastSrMs_ = 0.0;
  void profBegin();
  void profAbort();
  void profPoll();
};

}  // namespace af
