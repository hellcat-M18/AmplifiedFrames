#pragma once
// Flight recorder for the FG pose mismatch (2026-12-30, config "pose_trace", off by default): per Present the times of
// every call to VD, the pose handed over with layer 0, the HMD's tracked pose at that moment and a 128x128 luma picture
// of the left eye as it was ingested. The last kFrames are kept in memory and written to
// %LOCALAPPDATA%\AmplifiedFrames\pose_trace\ when the SteamVR dashboard opens (what the user does when the picture is
// off). tools/pose_trace.py then measures whether the pictures turn by what their poses say (content and pose belong
// together when they reach us) or by what the poses one frame before said.
// Version 2 (2026-12-30) also covers our own output: per Present to VD the picture read back from VD's swap texture after
// our copy (generated and real frame), the swap texture and sync texture it was handed over with, and when the GPU was
// done with the copy.
// Version 3 (2027-01-01) adds the overlays (layer 1: XSOverlay and the like, drawn by SteamVR on a layer of its own): the
// pose handed over with it and its coverage (alpha) as it was when Present #1 and #2 were submitted.
#include <windows.h>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "af_ipc.h"
#include "../engine/core/paths.h"

namespace af {

class PoseTrace {
 public:
  static constexpr uint32_t kN = 128, kFrames = 1800, kMaxFiles = 12;  // 1800 = 20 s at 90 fps, ~150 MB
  enum Flags : uint32_t { kDoubled = 1, kCompositor = 2, kFgOn = 4, kHandled = 8, kThumb = 16, kDashboard = 32, kOut1 = 64, kOut2 = 128, kDropped = 256, kLate = 512, kOv1 = 1024, kOv2 = 2048, kOvTest = 4096 };
  static constexpr uint32_t kCompositorSync = 0xffffffffu;
  // the app's frames reach us about one app frame late: pred of doubled frames, without the extra frames VD asks for
  // (PredictionMask), falls from 16-30 ms to below this (kLate) and stays there. In ordinary recordings it does so for 3 frames in a row at most
  static constexpr float kLatePred = 0.012f;
  static constexpr uint32_t kLateRun = 20;
#pragma pack(push, 4)
  struct Rec {
    uint64_t seq;
    double t0, p1c, p1e, midE, p2c, p2e, postE;  // Present call, #1 call / end, PostPresent end, #2 call / end, last PostPresent end (QPC ms)
    double fgStart, fgEnd;                       // the generated frame's GPU work (QPC ms), 0 = unknown
    float pred;                                  // flHmdPosePredictionTimeInSecondsFromNow
    uint32_t flags, layers, slot;
    float pose[12];                              // layer 0, left eye: mHmdPose (3x4, row-major)
    float raw[12];                               // the HMD's tracked pose at t0
    double outDone[2];                           // Present #1 / #2: our output copy done on the GPU (QPC ms), 0 = unknown
    uint32_t outIdx[2];                          // the swap texture handed over, 1 + its index (0 = none)
    uint32_t syncIdx[2];                         // 1 + index in our sync ring, kCompositorSync = the compositor's (fallback)
    float ovPose[12];                            // layer 1, left eye: mHmdPose as SteamVR handed it over (layers > 1)
    float ovPred;                                // its flHmdPosePredictionTimeInSecondsFromNow
    uint32_t ovIdx;                              // its swap texture, 1 + index in the set (0 = none)
    uint8_t luma[kN * kN];                       // as ingested
    uint8_t out[2][kN * kN];                     // read back from VD's swap texture (valid with kOut1 / kOut2)
    uint8_t ov[2][kN * kN];                      // layer 1's alpha at Present #1 / #2 (valid with kOv1 / kOv2)
  };
  struct Header {
    char magic[4];
    uint32_t version, recSize, count, n;
    float proj[4];  // left eye: tangents l, r, t (upper edge), b (lower), y down
    double qpcMs;   // at the dump, with the local time below
    char localTime[32];
  };
#pragma pack(pop)

  ~PoseTrace() {
    stopWatch();
    if (writer_.joinable()) writer_.join();
  }
  bool on() const { return cur_ != nullptr; }
  Rec* cur() { return cur_; }

  /** Starts the record of one Present; enabled = false drops everything. */
  void begin(bool enabled, uint64_t seq, double t0) {
    if (!enabled) {
      cur_ = nullptr;
      if (ring_) release();
      return;
    }
    if (!ring_) {
      ring_.reset(new Rec[kFrames]);
      for (uint32_t i = 0; i < kFrames; i++) ring_[i].seq = 0;
    }
    cur_ = &ring_[seq % kFrames];
    std::memset(cur_, 0, offsetof(Rec, luma));
    cur_->seq = seq;
    cur_->t0 = t0;
  }
  /** The generated frame's GPU times are known one Present later: into the record of the Present called at callMs. */
  void setFgTimes(double callMs, double start, double end) {
    if (!cur_) return;
    for (uint64_t k = 1; k <= 8 && k < cur_->seq; k++) {
      Rec& r = ring_[(cur_->seq - k) % kFrames];
      if (r.seq == cur_->seq - k && r.t0 == callMs) {
        r.fgStart = start;
        r.fgEnd = end;
        return;
      }
    }
  }
  /** Queues the small picture of the texture behind srv (GPU, no wait) and collects the finished ones. */
  void picture(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* srv) {
    if (!srv || !ready(dev, ctx)) return;
    collect(ctx);
    shrink(ctx, srv, 0, 0);
  }
  /** Present k (0 / 1): VD's swap texture idx right after our copy into it (before a keyed mutex is released). */
  void output(ID3D11Device* dev, ID3D11DeviceContext* ctx, int k, ID3D11Texture2D* tex, uint32_t idx) {
    if (!cur_) return;
    cur_->outIdx[k] = idx + 1;
    bool srgb = false;
    if (!tex || !ready(dev, ctx)) return;
    // the ingested picture is read as stored (UNORM view): undo the linearization of an sRGB view
    if (auto srv = viewOf(dev, ctx, tex, tmp_, srgb)) shrink(ctx, srv.Get(), srgb ? 1 : 0, 1 + k);
  }
  /** Present k: layer 1's texture as VD is about to get it. */
  void overlay(ID3D11Device* dev, ID3D11DeviceContext* ctx, int k, ID3D11Texture2D* tex) {
    bool srgb = false;
    if (!tex || !ready(dev, ctx)) return;
    if (auto srv = viewOf(dev, ctx, tex, tmpOv_, srgb)) shrink(ctx, srv.Get(), 2, 3 + k);
  }

 private:
  Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> viewOf(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex,
                                                          Microsoft::WRL::ComPtr<ID3D11Texture2D>& tmp, bool& srgb) {
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    if (!(td.BindFlags & D3D11_BIND_SHADER_RESOURCE)) {  // not readable by a shader: through a copy of our own
      D3D11_TEXTURE2D_DESC have{};
      if (tmp) tmp->GetDesc(&have);
      if (have.Width != td.Width || have.Height != td.Height || have.Format != td.Format) {
        D3D11_TEXTURE2D_DESC nd{td.Width, td.Height, 1, 1, td.Format, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0};
        tmp.Reset();
        if (FAILED(dev->CreateTexture2D(&nd, nullptr, &tmp))) return noOutput("copy texture"), nullptr;
      }
      ctx->CopySubresourceRegion(tmp.Get(), 0, 0, 0, 0, tex, 0, nullptr);
      tex = tmp.Get();
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
    vd.Format = td.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS   ? DXGI_FORMAT_R8G8B8A8_UNORM
                : td.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS ? DXGI_FORMAT_B8G8R8A8_UNORM
                                                             : td.Format;
    vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    vd.Texture2D.MipLevels = 1;
    if (FAILED(dev->CreateShaderResourceView(tex, &vd, &srv))) return noOutput("view"), nullptr;
    srgb = vd.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || vd.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    return srv;
  }

 public:
  /** After both eyes' output copies of Present k, before their Flush: a thread notes when the GPU gets here. */
  void outputCopied(ID3D11Device* dev, ID3D11DeviceContext* ctx, int k) {
    if (!cur_ || !ready(dev, ctx) || !fence_ || FAILED(ctx4_->Signal(fence_.Get(), ++fenceValue_))) return;
    {
      std::lock_guard<std::mutex> lk(watchMu_);
      waiting_.push_back({cur_->seq, k, fenceValue_, 0.0});
    }
    watchCv_.notify_one();
  }
  /** Writes the ring to a file on a thread and starts a new one. At most kMaxFiles are kept per start: the oldest file of
   *  this start without a late stretch or a dropped frame makes room, those with one stay. */
  void dump(const float proj[4], double nowMs) {
    if (!ring_ || !cur_) return;
    if (writer_.joinable()) writer_.join();  // saved_ belongs to the writer until here
    const uint64_t last = cur_->seq;
    const uint64_t first = last >= kFrames ? last - kFrames + 1 : 1;
    Header h{};
    std::memcpy(h.magic, "AFPT", 4);
    h.version = 3;
    h.recSize = sizeof(Rec);
    h.n = kN;
    std::memcpy(h.proj, proj, sizeof h.proj);
    h.qpcMs = nowMs;
    SYSTEMTIME st;
    GetLocalTime(&st);
    snprintf(h.localTime, sizeof h.localTime, "%04d-%02d-%02d %02d:%02d:%02d.%03d", st.wYear, st.wMonth, st.wDay, st.wHour,
             st.wMinute, st.wSecond, st.wMilliseconds);
    char name[96];
    snprintf(name, sizeof name, "\\pose_%02d%02d_%02d%02d%02d_%lu.bin", st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond,
             GetCurrentProcessId());
    const std::string dir = IpcHub::instance().appDataDir() + "\\pose_trace";
    cur_ = nullptr;
    for (auto& s : slot_) s.seq = 0;  // their records leave with the ring
    writer_ = std::thread([this, ring = std::move(ring_), h, first, last, dir, path = dir + name]() mutable {
      std::error_code ec;
      std::filesystem::create_directories(pathOf(dir), ec);
      uint32_t run = 0, longest = 0;
      bool dropped = false;
      for (uint64_t q = first; q <= last; q++) {
        const Rec& r = ring[q % kFrames];
        dropped |= r.seq == q && (r.flags & kDropped);
        if (r.seq != q || (r.flags & (kDoubled | kCompositor | kDashboard)) != kDoubled) continue;
        run = r.flags & kLate ? run + 1 : 0;
        if (run > longest) longest = run;
      }
      const bool late = longest >= kLateRun || dropped;
      if (saved_.size() >= kMaxFiles) {
        auto old = saved_.begin();
        while (old != saved_.end() && old->late) ++old;
        if (old == saved_.end()) {
          IpcHub::instance().log("pose_trace: not written, %u recordings with late frames are kept already", kMaxFiles);
          return;
        }
        std::filesystem::remove(pathOf(old->path), ec);
        saved_.erase(old);
      }
      for (uint64_t q = first; q <= last; q++) h.count += ring[q % kFrames].seq == q;
      FILE* f = nullptr;
      bool ok = _wfopen_s(&f, pathOf(path).c_str(), L"wb") == 0 && f;
      if (ok) {
        ok = fwrite(&h, sizeof h, 1, f) == 1;
        for (uint64_t q = first; ok && q <= last; q++) {
          const Rec& r = ring[q % kFrames];
          if (r.seq == q) ok = fwrite(&r, sizeof r, 1, f) == 1;
        }
        ok = fclose(f) == 0 && ok;
      }
      if (f) saved_.push_back({path, late});
      IpcHub::instance().log("pose_trace: %s (%u frames, %u late in a row) %s", path.c_str(), h.count, longest, ok ? "written" : "FAILED");
    });
  }
  /** Before the device goes away. */
  void releaseGpu() {
    stopWatch();
    fence_.Reset();
    ctx4_.Reset();
    tmp_.Reset();
    tmpOv_.Reset();
    for (auto& s : slot_) s = Slot{};
    for (auto& c : cs_) c.Reset();
    samp_.Reset();
    small_.Reset();
    uav_.Reset();
    dev_ = nullptr;
  }

 private:
  struct Saved {
    std::string path;
    bool late;
  };
  static constexpr uint32_t kSlots = 40;  // 8 frames of up to 5 pictures
  struct Slot {
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    uint64_t seq = 0;  // 0 = free
    int which = 0;     // 0 = luma, 1 + k = out[k], 3 + k = ov[k]
  };
  struct Copied {
    uint64_t seq;
    int k;
    uint64_t value;
    double ms;
  };
  static double nowMs() {
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
  }
  bool ready(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    if (!cur_ || !dev || !ctx || failed_) return false;
    if (dev == dev_) return true;
    releaseGpu();
    if (!create(dev)) {
      failed_ = true;
      IpcHub::instance().log("pose_trace: no GPU resources, pictures off");
      return false;
    }
    dev_ = dev;
    startWatch(dev, ctx);
    return true;
  }
  void noOutput(const char* what) {
    if (!outFailLogged_) IpcHub::instance().log("pose_trace: output pictures off (%s)", what);
    outFailLogged_ = true;
  }
  void shrink(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* srv, int shader, int which) {
    Slot& s = slot_[next_ % kSlots];
    if (s.seq) return;  // the GPU is kSlots pictures behind: this one is left out
    ctx->CSSetShader(cs_[shader].Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &srv);
    ID3D11SamplerState* smp = samp_.Get();
    ctx->CSSetSamplers(0, 1, &smp);
    ID3D11UnorderedAccessView* uav = uav_.Get();
    ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
    ctx->Dispatch(kN / 8, kN / 8, 1);
    ID3D11UnorderedAccessView* nu = nullptr;
    ID3D11ShaderResourceView* ns = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
    ctx->CSSetShaderResources(0, 1, &ns);
    ctx->CopyResource(s.tex.Get(), small_.Get());
    s.seq = cur_->seq;
    s.which = which;
    next_++;
  }
  void startWatch(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Microsoft::WRL::ComPtr<ID3D11Device5> dev5;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dev5))) || FAILED(ctx->QueryInterface(IID_PPV_ARGS(&ctx4_))) ||
        FAILED(dev5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) {
      fence_.Reset();
      IpcHub::instance().log("pose_trace: no fence, copy times off");
      return;
    }
    fenceValue_ = 0;
    stop_ = false;
    watch_ = std::thread([this, fence = fence_] {
      SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
      HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      std::unique_lock<std::mutex> lk(watchMu_);
      while (ev) {
        watchCv_.wait(lk, [this] { return stop_ || !waiting_.empty(); });
        if (stop_) break;
        Copied c = waiting_.front();
        waiting_.pop_front();
        lk.unlock();
        bool ok = SUCCEEDED(fence->SetEventOnCompletion(c.value, ev));
        // the value decides, not the event: one given up on earlier may still set it
        for (int i = 0; ok && fence->GetCompletedValue() < c.value; i++) {
          WaitForSingleObject(ev, 50);
          ok = i < 10 && !stop_;
        }
        c.ms = ok ? nowMs() : 0.0;
        lk.lock();
        if (ok) done_.push_back(c);
      }
      if (ev) CloseHandle(ev);
    });
  }
  void stopWatch() {
    {
      std::lock_guard<std::mutex> lk(watchMu_);
      stop_ = true;
    }
    watchCv_.notify_all();
    if (watch_.joinable()) watch_.join();
    waiting_.clear();
    done_.clear();
  }
  void release() {
    releaseGpu();
    ring_.reset();
  }
  void collect(ID3D11DeviceContext* ctx) {
    for (auto& s : slot_) {
      if (!s.seq) continue;
      D3D11_MAPPED_SUBRESOURCE m;
      if (ctx->Map(s.tex.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m) != S_OK) continue;
      Rec& r = ring_[s.seq % kFrames];
      if (r.seq == s.seq) {
        uint8_t* to = s.which > 2 ? r.ov[s.which - 3] : s.which ? r.out[s.which - 1] : r.luma;
        for (uint32_t y = 0; y < kN; y++) std::memcpy(to + y * kN, (const uint8_t*)m.pData + y * m.RowPitch, kN);
        constexpr uint32_t kHas[] = {kThumb, kOut1, kOut2, kOv1, kOv2};
        r.flags |= kHas[s.which];
      }
      ctx->Unmap(s.tex.Get(), 0);
      s.seq = 0;
    }
    std::lock_guard<std::mutex> lk(watchMu_);
    for (const Copied& c : done_) {
      Rec& r = ring_[c.seq % kFrames];
      if (r.seq == c.seq) r.outDone[c.k] = c.ms;
    }
    done_.clear();
  }
  bool create(ID3D11Device* dev) {
    // 8x8 bilinear samples per output pixel (2688 / 128 = 21 texels); the alpha of thin overlays with 16x16
    static const char* kHlsl = R"(
Texture2D<float4> src : register(t0);
SamplerState samp : register(s0);
RWTexture2D<unorm float> dst : register(u0);
float3 stored(float3 c) {
#if SRGB
  return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(abs(c), 1.0 / 2.4) - 0.055;
#else
  return c;
#endif
}
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  float s = 0.0;
#if ALPHA
  for (uint y = 0; y < 16; y++)
    for (uint x = 0; x < 16; x++)
      s += src.SampleLevel(samp, (g.xy + (float2(x, y) + 0.5) / 16.0) / 128.0, 0).a;
  dst[g.xy] = s / 256.0;
#else
  for (uint y = 0; y < 8; y++)
    for (uint x = 0; x < 8; x++)
      s += dot(stored(src.SampleLevel(samp, (g.xy + (float2(x, y) + 0.5) / 8.0) / 128.0, 0).rgb), float3(0.299, 0.587, 0.114));
  dst[g.xy] = s / 64.0;
#endif
}
)";
    for (int i = 0; i < 3; i++) {
      const D3D_SHADER_MACRO defs[] = {{"SRGB", i == 1 ? "1" : "0"}, {"ALPHA", i == 2 ? "1" : "0"}, {nullptr, nullptr}};
      Microsoft::WRL::ComPtr<ID3DBlob> code, err;
      if (FAILED(D3DCompile(kHlsl, strlen(kHlsl), "af_pose_trace.hlsl", defs, nullptr, "main", "cs_5_0",
                            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err)))
        return false;
      if (FAILED(dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &cs_[i]))) return false;
    }
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(dev->CreateSamplerState(&sd, &samp_))) return false;
    D3D11_TEXTURE2D_DESC td{kN, kN, 1, 1, DXGI_FORMAT_R8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, 0};
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &small_))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(small_.Get(), nullptr, &uav_))) return false;
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    for (auto& s : slot_)
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &s.tex))) return false;
    return true;
  }

  std::unique_ptr<Rec[]> ring_;
  Rec* cur_ = nullptr;
  std::vector<Saved> saved_;  // this start's files, oldest first
  uint32_t next_ = 0;
  bool failed_ = false;
  ID3D11Device* dev_ = nullptr;
  Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_[3];  // [1]: the source view is sRGB, [2]: alpha
  Microsoft::WRL::ComPtr<ID3D11SamplerState> samp_;
  Microsoft::WRL::ComPtr<ID3D11Texture2D> small_;
  Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> uav_;
  Slot slot_[kSlots];
  Microsoft::WRL::ComPtr<ID3D11Texture2D> tmp_, tmpOv_;
  bool outFailLogged_ = false;
  // when the GPU is done with an output copy: a fence signalled behind it, waited for on a thread
  Microsoft::WRL::ComPtr<ID3D11DeviceContext4> ctx4_;
  Microsoft::WRL::ComPtr<ID3D11Fence> fence_;
  uint64_t fenceValue_ = 0;
  std::thread watch_;
  std::mutex watchMu_;
  std::condition_variable watchCv_;
  std::deque<Copied> waiting_;
  std::vector<Copied> done_;
  std::atomic<bool> stop_{false};
  std::thread writer_;
};

}  // namespace af
