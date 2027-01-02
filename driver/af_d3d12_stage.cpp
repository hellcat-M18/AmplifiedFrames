#include "af_d3d12_stage.h"
#include "af_vk_sr.h"

#include "native_fg_engine.h"
#include "native_sr_engine.h"
#include "native_sr_unet_engine.h"
#include "native_disp_unet_engine.h"
#include "paths.h"

#include <d3dcompiler.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fstream>
#include <type_traits>
#include <algorithm>

namespace af {

namespace {

// Same as the D3D11 bridge's blend; DXBC (cs_5_1) from d3dcompiler, which D3D12 accepts.
const char* kBlend12 = R"(
cbuffer C : register(b0) { uint w; uint h; uint pad0; uint pad1; };
Texture2D<float4> ringT[2] : register(t0);
RWTexture2D<unorm float4> outT : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= w || g.y >= h) return;
  float4 a = ringT[0].Load(int3(g.xy, 0));
  float4 b = ringT[1].Load(int3(g.xy, 0));
  outT[g.xy] = float4(0.5 * (a.rgb + b.rgb), 1.0);
}
)";

// sr + downscale (2026-12-06): resamples the 2x SR output (sw x sh) to the HMD's recommended size (ow x oh) with a
// tent filter whose half-width is the scale (antialiased bilinear, as the 'disp' resolve of render_temporal.py), in
// linear light (gam: the UNORM view holds sRGB values). The compositor then only warps near 1:1, so the edges the
// SR output has are averaged here instead of skipped by its bilinear sampling (temporal jaggies).
const char* kDown12 = R"(
cbuffer C : register(b0) { uint sw; uint sh; uint ow; uint oh; float sx; float sy; uint gam; uint pad; };
Texture2D<float4> srcT[2] : register(t0);
RWTexture2D<unorm float4> outT : register(u0);
float3 toLin(float3 c) { return (gam && pad == 0) ? (c <= 0.04045 ? c / 12.92 : pow(abs((c + 0.055) / 1.055), 2.4)) : c; }
float3 toEnc(float3 c) { c = saturate(c); return gam ? (c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055) : c; }
SamplerState smp : register(s0);  // bilinear, clamp
// 2026-12-08: when the source is the engine's hist through its _SRGB view (pad = 1), the texture unit decodes to linear
// before filtering, so pairs of adjacent tent taps are fetched as one bilinear sample placed at w1 / (w0 + w1): 2 x 2
// fetches for r ~ 1.4 instead of ~16 Loads (the Load loop was fetch bound: 1 tap 0.31 ms, all taps 1.18 ms; an LDS
// separable version measured 1.12 ms). Otherwise (gamma-encoded UNORM source) the exact per-tap loop below.
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= ow || g.y >= oh) return;
  const float2 c = (float2(g.xy) + 0.5) * float2(sx, sy);
  const float2 r = max(float2(sx, sy), 1.0);
  float3 acc = 0;
  float wsum = 0;
  if (pad) {
    // taps i with weight > 0: |i + 0.5 - c| < r
    const int2 i0 = int2(floor(c - r - 0.5)) + 1, i1 = int2(ceil(c + r - 0.5)) - 1;
    const float2 inv = 1.0 / float2(sw, sh);
    for (int y = i0.y; y <= i1.y; y += 2) {
      const float wy0 = max(0.0, 1.0 - abs(y + 0.5 - c.y) / r.y);
      const float wy1 = y + 1 <= i1.y ? max(0.0, 1.0 - abs(y + 1.5 - c.y) / r.y) : 0.0;
      const float wy = wy0 + wy1;
      const float uy = (y + 0.5 + wy1 / wy) * inv.y;
      for (int x = i0.x; x <= i1.x; x += 2) {
        const float wx0 = max(0.0, 1.0 - abs(x + 0.5 - c.x) / r.x);
        const float wx1 = x + 1 <= i1.x ? max(0.0, 1.0 - abs(x + 1.5 - c.x) / r.x) : 0.0;
        const float wx = wx0 + wx1;
        const float w = wx * wy;
        acc += w * srcT[0].SampleLevel(smp, float2((x + 0.5 + wx1 / wx) * inv.x, uy), 0).rgb;
        wsum += w;
      }
    }
  } else {
    const int2 lo = int2(floor(c - r)), hi = int2(ceil(c + r));
    for (int y = lo.y; y <= hi.y; y++) {
      const float wy = max(0.0, 1.0 - abs(y + 0.5 - c.y) / r.y);
      if (wy <= 0.0) continue;
      const int yy = clamp(y, 0, (int)sh - 1);
      for (int x = lo.x; x <= hi.x; x++) {
        const float wx = max(0.0, 1.0 - abs(x + 0.5 - c.x) / r.x);
        if (wx <= 0.0) continue;
        const float w = wx * wy;
        acc += w * toLin(srcT[0].Load(int3(clamp(x, 0, (int)sw - 1), yy, 0)).rgb);
        wsum += w;
      }
    }
  }
  outT[g.xy] = float4(toEnc(acc / max(wsum, 1e-6)), 1.0);
}
)";

}  // namespace

D3D12Stage::D3D12Stage() = default;
D3D12Stage::~D3D12Stage() { shutdown(); }

void D3D12Stage::log(const char* fmt, ...) {
  if (!log_) return;
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  log_(buf);
}

bool D3D12Stage::init(ID3D11Device* dev11, LogFn logFn) {
  if (ready_) return true;
  log_ = std::move(logFn);
  ComPtr<IDXGIDevice> dxgiDev;
  ComPtr<IDXGIAdapter> adapter;
  if (FAILED(dev11->QueryInterface(IID_PPV_ARGS(&dxgiDev))) || FAILED(dxgiDev->GetAdapter(&adapter))) {
    log("D3D12Stage: cannot get the D3D11 adapter");
    return false;
  }
  HRESULT hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev_));
  if (FAILED(hr)) {
    log("D3D12Stage: D3D12CreateDevice failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  // global realtime first (needs the privilege vrserver may or may not have), then high: helps keep FG work ahead
  // of a GPU-bound game.
  {
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME};
    if (SUCCEEDED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_)))) {
      log("D3D12Stage: queue priority GLOBAL_REALTIME");
    } else if (qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH, SUCCEEDED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_)))) {
      log("D3D12Stage: queue priority HIGH");
    } else {
      qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
      if (FAILED(hr = dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_)))) {
        log("D3D12Stage: CreateCommandQueue failed 0x%08lx", (unsigned long)hr);
        return false;
      }
    }
  }
  ComPtr<ID3D11Device5> dev5;
  if (FAILED(hr = dev11->QueryInterface(IID_PPV_ARGS(&dev5))) ||
      FAILED(hr = dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence12_))) ||
      FAILED(hr = dev_->CreateSharedHandle(fence12_.Get(), nullptr, GENERIC_ALL, nullptr, &fenceHandle_)) ||
      FAILED(hr = dev5->OpenSharedFence(fenceHandle_, IID_PPV_ARGS(&fence11_))) ||
      FAILED(hr = dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&idleFence_))) ||
      FAILED(hr = dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&vkFgFence_))) ||
      FAILED(hr = dev_->CreateSharedHandle(vkFgFence_.Get(), nullptr, GENERIC_ALL, nullptr, &vkFgFenceHandle_))) {
    log("D3D12Stage: shared fence failed 0x%08lx", (unsigned long)hr);
    shutdown();
    return false;
  }
  ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  for (auto& a : alloc_)
    if (FAILED(hr = dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a)))) {
      log("D3D12Stage: CreateCommandAllocator failed 0x%08lx", (unsigned long)hr);
      shutdown();
      return false;
    }
  if (FAILED(hr = dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc_[0].Get(), nullptr, IID_PPV_ARGS(&cl_)))) {
    log("D3D12Stage: CreateCommandList failed 0x%08lx", (unsigned long)hr);
    shutdown();
    return false;
  }
  cl_->Close();
  {
    // SR I/O profile timestamps (optional: without them srPassTimes reports nothing)
    D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 3 * kSrProf, 0};
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = 3 * kSrProf * sizeof(uint64_t);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    UINT64 f = 0;
    if (FAILED(dev_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&srTsHeap_))) ||
        FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&srTsRb_))) ||
        FAILED(q_->GetTimestampFrequency(&f)) || !f) {
      log("D3D12Stage: SR profile timestamps unavailable");
      srTsHeap_.Reset();
      srTsRb_.Reset();
    } else {
      srTsFreq_ = (double)f;
    }
  }
  incr_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  if (!createPipeline()) {
    shutdown();
    return false;
  }
  ready_ = true;
  log("D3D12Stage initialized (shared fence)");
  return true;
}

bool D3D12Stage::createPipeline() {
  ComPtr<ID3DBlob> code, err;
  HRESULT hr = D3DCompile(kBlend12, strlen(kBlend12), "af_blend12.hlsl", nullptr, nullptr, "main", "cs_5_1",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
  if (FAILED(hr)) {
    log("D3D12Stage: D3DCompile failed: %s", err ? (const char*)err->GetBufferPointer() : "?");
    return false;
  }
  D3D12_DESCRIPTOR_RANGE srv2{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
  D3D12_DESCRIPTOR_RANGE uav1{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};  // its own table (3rd descriptor of the eye's block)
  D3D12_ROOT_PARAMETER ps[3]{};
  ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  ps[0].Constants = {0, 0, 8};
  ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  ps[1].DescriptorTable = {1, &srv2};
  ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  ps[2].DescriptorTable = {1, &uav1};
  D3D12_STATIC_SAMPLER_DESC smp{};  // s0: kDown12's paired-tap fetches (bilinear, clamp = the Load path's clamp)
  smp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  smp.AddressU = smp.AddressV = smp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  smp.MaxLOD = D3D12_FLOAT32_MAX;
  smp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC rd{3, ps, 1, &smp, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsb;
  if (FAILED(hr = D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err)) ||
      FAILED(hr = dev_->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs_)))) {
    log("D3D12Stage: root signature failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = rs_.Get();
  pd.CS = {code->GetBufferPointer(), code->GetBufferSize()};
  if (FAILED(hr = dev_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_)))) {
    log("D3D12Stage: CreateComputePipelineState failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  code.Reset();
  err.Reset();
  if (FAILED(hr = D3DCompile(kDown12, strlen(kDown12), "af_down12.hlsl", nullptr, nullptr, "main", "cs_5_1",
                             D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err))) {
    log("D3D12Stage: D3DCompile (down) failed: %s", err ? (const char*)err->GetBufferPointer() : "?");
    return false;
  }
  pd.CS = {code->GetBufferPointer(), code->GetBufferSize()};
  if (FAILED(hr = dev_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoDown_)))) {
    log("D3D12Stage: CreateComputePipelineState (down) failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  return true;
}

void D3D12Stage::waitIdle() {
  // its own fence: on the shared one this value could arrive before those the D3D11 and Vulkan queues still have to
  // signal, and everything waiting for them would start too early
  if (!q_ || !idleFence_) return;
  const uint64_t v = ++idleValue_;
  if (FAILED(q_->Signal(idleFence_.Get(), v))) return;
  if (idleFence_->GetCompletedValue() < v && SUCCEEDED(idleFence_->SetEventOnCompletion(v, ev_)))
    WaitForSingleObject(ev_, 1000);
}

void D3D12Stage::releaseTarget(Target& t) {
  if (t.fgSet >= 0 && fgState_ == 2 && !fgIsVk_ && fg_ && t.fgGen == fgGen_) fg_->releaseSet(t.fgSet);
  if (t.srSet >= 0 && srState_ == 2 && !srIsVk_ && t.srGen == srGen_) {
    if (srIsDisp_ && srDisp_) srDisp_->releaseSet(t.srSet);
    else if (srIsUnet_ && srUnet_) srUnet_->releaseSet(t.srSet);
    else if (sr_) sr_->releaseSet(t.srSet);
  }
  if (t.vkSet >= 0 && vk_ && t.vkGen == vkGen_) vk_->releaseSet(t.vkSet);
  if (t.fgSet >= 0 || t.srSet >= 0 || t.vkSet >= 0)
    log("D3D12Stage: released sets fg %d sr %d vk %d of %ux%u -> %ux%u", t.fgSet, t.srSet, t.vkSet, t.w, t.h, t.outW, t.outH);
  t.fgSet = -1;
  t.srSet = -1;
  t.vkSet = -1;
}

void D3D12Stage::unloadEngines() {
  if (fgThread_.joinable()) fgThread_.join();
  if (srThread_.joinable()) srThread_.join();
  if (!fg_ && !sr_ && !srUnet_ && !srDisp_ && !vk_ && fgState_ == 0 && srState_ == 0) return;
  if (ready_) waitIdle();  // their work on the queue is done before their resources go
  fg_.reset();
  fgIsVk_ = false;
  fgForceD3d12_ = false;
  fgBackend_.clear();
  fgState_ = 0;
  fgCap_.clear();
  fgPendCap_.clear();
  fgPendCount_ = 0;
  fgSlotValue_[0] = fgSlotValue_[1] = 0;
  fgSlot_ = 0;
  lastNetSlot_ = -1;
  lastNetValue_ = 0;
  fgGen_++;
  sr_.reset();
  srUnet_.reset();
  srIsUnet_ = false;
  srDisp_.reset();
  srIsDisp_ = false;
  {
    std::lock_guard<std::mutex> lk(vkMtx_);
    vk_.reset();
    vkGen_++;
  }
  srIsVk_ = false;
  srSpec_.clear();
  srState_ = 0;
  srSlotValue_[0] = srSlotValue_[1] = 0;
  srSlot_ = 0;
  lastSrSlot_ = -1;
  lastSrValue_ = 0;
  srGen_++;
  log("D3D12Stage: engines unloaded");
}

void D3D12Stage::shutdown() {
  if (fgThread_.joinable()) fgThread_.join();  // a load in progress finishes first (it uses the queue)
  if (srThread_.joinable()) srThread_.join();
  if (ready_) waitIdle();
  ready_ = false;
  fg_.reset();
  fgIsVk_ = false;
  fgForceD3d12_ = false;
  fgBackend_.clear();
  fgState_ = 0;
  fgCap_.clear();
  fgPendCap_.clear();
  fgPendCount_ = 0;
  fgGen_++;
  fgSlotValue_[0] = fgSlotValue_[1] = 0;
  sr_.reset();
  srUnet_.reset();
  srIsUnet_ = false;
  srDisp_.reset();
  srIsDisp_ = false;
  {
    std::lock_guard<std::mutex> lk(vkMtx_);
    vk_.reset();
    vkGen_++;
  }
  srIsVk_ = false;
  srSpec_.clear();
  srState_ = 0;
  srGen_++;
  srSlotValue_[0] = srSlotValue_[1] = 0;
  for (auto& p : srProf_) p = SrProf{};
  srTsHeap_.Reset();
  srTsRb_.Reset();
  pso_.Reset();
  psoDown_.Reset();
  rs_.Reset();
  cl_.Reset();
  for (auto& a : alloc_) a.Reset();
  fence11_.Reset();
  fence12_.Reset();
  vkFgFence_.Reset();
  idleFence_.Reset();
  q_.Reset();
  dev_.Reset();
  if (fenceHandle_) CloseHandle(fenceHandle_);
  fenceHandle_ = nullptr;
  if (vkFgFenceHandle_) CloseHandle(vkFgFenceHandle_);
  vkFgFenceHandle_ = nullptr;
  if (ev_) CloseHandle(ev_);
  ev_ = nullptr;
}

std::shared_ptr<D3D12Stage::Target> D3D12Stage::open(HANDLE ring[2][2], HANDLE out[2], uint32_t w, uint32_t h,
                                                   uint32_t outW, uint32_t outH, DXGI_FORMAT viewFmt, HANDLE mid[2],
                                                   int sr, HANDLE (*real)[2]) {
  if (!ready_) return nullptr;
  auto t = std::make_shared<Target>();
  t->w = w;
  t->h = h;
  t->outW = outW;
  t->outH = outH;
  t->sr = sr < 0 ? (outW != w || outH != h) : sr != 0;
  t->viewFmt = viewFmt;
  HRESULT hr = S_OK;
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (FAILED(hr = dev_->OpenSharedHandle(ring[e][p], IID_PPV_ARGS(&t->ring[e][p])))) {
        log("D3D12Stage: OpenSharedHandle(ring %d/%d) failed 0x%08lx", e, p, (unsigned long)hr);
        return nullptr;
      }
    if (FAILED(hr = dev_->OpenSharedHandle(out[e], IID_PPV_ARGS(&t->out[e])))) {
      log("D3D12Stage: OpenSharedHandle(out %d) failed 0x%08lx", e, (unsigned long)hr);
      return nullptr;
    }
    const HANDLE self = GetCurrentProcess();
    for (int p = 0; p < 2; p++) DuplicateHandle(self, ring[e][p], self, &t->ringNt[e][p], 0, FALSE, DUPLICATE_SAME_ACCESS);
    DuplicateHandle(self, out[e], self, &t->outNt[e], 0, FALSE, DUPLICATE_SAME_ACCESS);
    for (int p = 0; real && p < 2; p++) DuplicateHandle(self, real[e][p], self, &t->realNt[e][p], 0, FALSE, DUPLICATE_SAME_ACCESS);
    if (mid && mid[e]) {
      if (FAILED(hr = dev_->OpenSharedHandle(mid[e], IID_PPV_ARGS(&t->mid[e])))) {
        log("D3D12Stage: OpenSharedHandle(mid %d) failed 0x%08lx", e, (unsigned long)hr);
        return nullptr;
      }
      DuplicateHandle(self, mid[e], self, &t->midNt[e], 0, FALSE, DUPLICATE_SAME_ACCESS);
    }
  }
  const bool down = t->sr && (outW < 2 * w || outH < 2 * h);
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 14, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  if (FAILED(hr = dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&t->heap)))) {
    log("D3D12Stage: CreateDescriptorHeap failed 0x%08lx", (unsigned long)hr);
    return nullptr;
  }
  auto base = t->heap->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) { auto x = base; x.ptr += (SIZE_T)i * incr_; return x; };
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = viewFmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  for (int e = 0; e < 2; e++) {
    dev_->CreateShaderResourceView(t->ring[e][0].Get(), &sd, at(e * 3 + 0));
    dev_->CreateShaderResourceView(t->ring[e][1].Get(), &sd, at(e * 3 + 1));
    dev_->CreateUnorderedAccessView(t->out[e].Get(), nullptr, &ud, at(e * 3 + 2));
  }
  log("D3D12Stage: opened in %ux%u out %ux%u fmt=%u%s%s%s", w, h, outW, outH, (unsigned)viewFmt, t->sr ? " sr" : "",
      t->once() ? " once" : t->mid[0] ? " (+mid)" : "", down ? " (out under 2x)" : "");
  return t;
}

/** The 2w x 2h textures a 2x D3D12 SR engine writes when out is smaller (down to 1x). Made at its first frame (2027-01-02):
 *  the Vulkan SR writes out at any scale and never needs them, and at 1x they are the largest textures here. */
bool D3D12Stage::ensureSr2(Target& t) {
  if (t.sr2[1] || !t.sr || (t.outW >= 2 * t.w && t.outH >= 2 * t.h)) return true;
  D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = 2ull * t.w;
  rd.Height = 2u * t.h;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = t.viewFmt;
  rd.SampleDesc.Count = 1;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ComPtr<ID3D12Resource> tex[2];
  for (auto& x : tex)
    if (const HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&x)); FAILED(hr)) {
      log("D3D12Stage: SR 2x texture %ux%u failed 0x%08lx", 2 * t.w, 2 * t.h, (unsigned long)hr);
      return false;
    }
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = t.viewFmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  for (int i = 0; i < 3; i++) {
    auto h = t.heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T)(6 + i) * incr_;
    dev_->CreateShaderResourceView(tex[std::min(i, 1)].Get(), &sd, h);
  }
  for (int e = 0; e < 2; e++) t.sr2[e] = tex[e];
  return true;
}

namespace {

bool fileExists(const std::string& p) {
  return GetFileAttributesW(pathOf(p).c_str()) != INVALID_FILE_ATTRIBUTES;
}

std::string parentDir(const std::string& p) {
  size_t k = p.find_last_of("\\/");
  return k == std::string::npos ? std::string{} : p.substr(0, k);
}

void resolveModelAndRes(const std::string& capDir, std::string& outModelPath, int& outW, int& outH) {
  outW = 0;
  outH = 0;
  std::string s = capDir;
  while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();

  // Parse trailing _<W>x<H> (e.g. spire_1_3_1344x1344)
  size_t us = s.find_last_of('_');
  if (us != std::string::npos) {
    size_t xp = s.find('x', us + 1);
    if (xp != std::string::npos) {
      int w = atoi(s.substr(us + 1, xp - us - 1).c_str());
      int h = atoi(s.substr(xp + 1).c_str());
      if (w >= 64 && h >= 64 && (w % 64) == 0 && (h % 64) == 0) {
        outW = w;
        outH = h;
      }
    }
  }

  // The model name is the capture dir's name without _<W>x<H> (e.g. spire_1_6_1344x1344 -> spire_1_6)
  std::string name = "spire_1_7";
  {
    size_t sl = s.find_last_of("\\/");
    std::string leaf = sl == std::string::npos ? s : s.substr(sl + 1);
    size_t u = leaf.find_last_of('_');
    if (u != std::string::npos && u > 0 && leaf.find('x', u + 1) != std::string::npos) name = leaf.substr(0, u);
  }

  // Resolve model stem: direct stem/json -> <models>/fg/<name> -> module ancestors -> cwd default
  if (fileExists(s) && s.size() > 5 && s.compare(s.size() - 5, 5, ".json") == 0) {
    outModelPath = s;
    return;
  }
  if (fileExists(s + ".json")) {
    outModelPath = s;
    return;
  }
  std::string modelsDir = parentDir(parentDir(s));
  if (!modelsDir.empty()) {
    std::string cand = modelsDir + "\\fg\\" + name;
    if (fileExists(cand + ".json")) {
      outModelPath = cand;
      return;
    }
  }
  std::string mdir = narrow(Dxc::moduleDir());
  while (!mdir.empty() && (mdir.back() == '\\' || mdir.back() == '/')) mdir.pop_back();
  for (int i = 0; i < 6 && !mdir.empty(); i++) {
    std::string cand = mdir + "\\models\\fg\\" + name;
    if (fileExists(cand + ".json")) {
      outModelPath = cand;
      return;
    }
    mdir = parentDir(mdir);
  }
  outModelPath = "models\\fg\\" + name;
}

void resolveSrDir(const std::string& srSpec, std::string& outDir) {
  std::string s = srSpec;
  while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();
  if (!s.empty() && fileExists(s + "\\meta.json")) {
    outDir = s;
    return;
  }
  const std::string leaf = [&] {
    size_t sl = s.find_last_of("\\/");
    return sl == std::string::npos ? s : s.substr(sl + 1);
  }();
  std::string mdir = narrow(Dxc::moduleDir());
  while (!mdir.empty() && (mdir.back() == '\\' || mdir.back() == '/')) mdir.pop_back();
  for (int i = 0; i < 6 && !mdir.empty(); i++) {
    for (const char* sub : {"\\models\\sr\\", "\\outputs\\sr_native\\"}) {
      std::string cand = mdir + sub + leaf;
      if (fileExists(cand + "\\meta.json")) {
        outDir = cand;
        return;
      }
    }
    mdir = parentDir(mdir);
  }
  outDir = "outputs\\sr_native\\" + (leaf.empty() ? std::string("s16x6_n1aa") : leaf);
}

}  // namespace

VkSr* D3D12Stage::ensureVk() {
  std::lock_guard<std::mutex> lk(vkMtx_);
  if (!vk_) {
    auto v = std::make_unique<VkSr>();
    const char* envPath = std::getenv("AF_SR_PATH");  // the benches: matrix | compat
    v->setSrPath(envPath && envPath[0] ? "force-" + std::string(envPath) : srPath_, narrow(Dxc::moduleDir()) + "\\kern_vk_spv");
    v->init(dev_->GetAdapterLuid(), fenceHandle_, "", "", [this](const char* m) { log("%s", m); }, vkFgFenceHandle_,
            vkQueueMode_);
    vk_ = std::move(v);
    vkGen_++;
  }
  return vk_.get();
}

void D3D12Stage::dropFgLocked() {
  if (fgThread_.joinable()) fgThread_.join();
  if (fgIsVk_ && vk_) {
    vk_->unloadFg();
  } else if (fg_) {
    waitIdle();
    fg_.reset();
  }
  fgIsVk_ = false;
  fgSlotValue_[0] = fgSlotValue_[1] = 0;
  fgSlot_ = 0;
  lastNetSlot_ = -1;
  lastNetValue_ = 0;
  fgGen_++;
  fgState_ = 0;
}

void D3D12Stage::startFg(const std::string& capDir, float staticRule, const std::string& backend) {
  if (!ready_ || capDir.empty()) return;
  const char* envBackend = std::getenv("AF_FG_BACKEND");
  const std::string req = (!backend.empty()) ? backend
                          : (envBackend && envBackend[0]) ? std::string(envBackend)
                          : std::string("auto");
  std::string fgSpv = narrow(Dxc::moduleDir());
  while (!fgSpv.empty() && (fgSpv.back() == '\\' || fgSpv.back() == '/')) fgSpv.pop_back();
  fgSpv += "\\fg_vk_spv";
  const bool haveFgSpv = fileExists(fgSpv + "\\NativeComposite.spv");
  const bool srIsD3d12 = srState_ != 0 && !srIsVk_;
  const bool wantVk = !fgForceD3d12_ && !srIsD3d12 && (req == "vulkan" || (req == "auto" && haveFgSpv));

  if (fgState_ != 0) {
    const bool backendChanged = (!fgBackend_.empty() && req != fgBackend_) || (wantVk != fgIsVk_ && fgState_ == 2);
    if (!backendChanged && (capDir == fgCap_ || fgState_ == 1)) {
      fgPendCount_ = 0;
      return;
    }
    if (fgState_ == 1) return;  // wait for in-progress load to finish
    if (!backendChanged) {
      if (capDir != fgPendCap_) {
        fgPendCap_ = capDir;
        fgPendCount_ = 0;
      }
      if (++fgPendCount_ < kFgReloadFrames) return;
    }
    log("D3D12Stage: FG engine reload for %s [%s] (was %s [%s])", capDir.c_str(), wantVk ? "vulkan" : "d3d12",
        fgCap_.c_str(), fgIsVk_ ? "vulkan" : "d3d12");
    dropFgLocked();
  }
  fgPendCap_.clear();
  fgPendCount_ = 0;
  fgCap_ = capDir;
  fgBackend_ = req;
  if (fgThread_.joinable()) fgThread_.join();
  fgState_ = 1;
  fgIsVk_ = wantVk;
  if (wantVk) {
    fgThread_ = std::thread([this, capDir, staticRule, fgSpv] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        std::string modelPath;
        int nw = 0, nh = 0;
        resolveModelAndRes(capDir, modelPath, nw, nh);
        VkSr* v = ensureVk();
        if (!v->hasIntDot()) {
          log("D3D12Stage: Vulkan device lacks shaderIntegerDotProduct; falling back to D3D12 FG");
          fgForceD3d12_ = true;
          fgIsVk_ = false;
          fgState_ = 0;
          return;
        }
        v->initFg(modelPath, nw, nh, staticRule, fgSpv);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        log("D3D12Stage: Vulkan FG engine ready in %.2f s: %s (from %s), %s",
            s, modelPath.c_str(), capDir.c_str(), v->describeFg().c_str());
        fgState_ = 2;
      } catch (std::exception& e) {
        log("D3D12Stage: Vulkan FG engine load failed (%s): %s (falling back to D3D12)", capDir.c_str(), e.what());
        fgForceD3d12_ = true;
        fgIsVk_ = false;
        fgState_ = 0;
      }
    });
    return;
  }
  fg_ = std::make_unique<NativeFgEngine>();
  fgThread_ = std::thread([this, capDir, staticRule] {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      NativeFgEngine& g = *fg_;
      resolveModelAndRes(capDir, g.cfg.modelPath, g.cfg.W, g.cfg.H);
      g.cfg.eyes = 2;
      // frames are interpolated only when the app runs at half rate, so consecutive pairs need not share a frame
      g.cfg.featCache = false;
      if (staticRule >= 0.0f) g.cfg.rule = staticRule;
      g.load();
      g.adoptDevice(dev_.Get(), q_.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
      g.createResources();
      g.createPipelines();
      g.createFrameObjects();
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      log("D3D12Stage: Native FG engine ready in %.2f s: %s (from %s), network %dx%d, %.1f MB GPU, rule %.3f",
          s, g.cfg.modelPath.c_str(), capDir.c_str(), g.W, g.H, (double)g.totalGpuBytes / (1024.0 * 1024.0), g.rule);
      fgState_ = 2;
    } catch (std::exception& e) {
      log("D3D12Stage: Native FG engine load failed (%s): %s", capDir.c_str(), e.what());
      fgState_ = 3;
    }
  });
}

bool D3D12Stage::ensureVkSet(Target& t) {
  if (!vk_) return false;
  if (t.vkSet >= 0 && t.vkGen == vkGen_) return true;
  if (t.vkGen == vkGen_ && t.vkSet == -2) return false;
  const auto t0 = std::chrono::steady_clock::now();
  t.vkSet = vk_->addSet(t.ringNt, t.outNt, t.w, t.h, t.outW, t.outH, t.viewFmt, t.midNt[0] ? t.midNt : nullptr,
                        t.once() ? t.realNt : nullptr);
  t.vkGen = vkGen_;
  if (t.vkSet < 0) {
    t.vkSet = -2;
    return false;
  }
  log("D3D12Stage: Vulkan set %d for %ux%u -> %ux%u%s in %.2f s", t.vkSet, t.w, t.h, t.outW, t.outH,
      t.once() ? " (SR once)" : t.midNt[0] ? " (+mid)" : "",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return true;
}

bool D3D12Stage::interpolateVk(Target& t, int parity, float alpha, uint64_t waitValue, uint64_t signalValue, bool thenSr) {
  if (thenSr && !srIsVk_) return false;
  try {
    if (!ensureVkSet(t)) {
      log("D3D12Stage: Vulkan FG format %u unsupported; falling back to D3D12 FG", (unsigned)t.viewFmt);
      fgForceD3d12_ = true;
      dropFgLocked();
      return false;
    }
    VkSr::Once once;
    memcpy(once.prevUv, oncePrevUv_, sizeof once.prevUv);
    once.turned = onceTurned_;
    const bool ok = vk_->submitFg(t.vkSet, parity, alpha, waitValue, signalValue, thenSr, srM_, srReset_, srJx_, srJy_, srRcas_,
                                  t.once() ? &once : nullptr);
    lastSubmittedSr_ = ok && thenSr;
    if (ok && thenSr) srReset_ = false;
    static thread_local unsigned n = 0;
    if (ok && ++n % 450 == 0) {
      if (thenSr) log("D3D12Stage: Vulkan FG+SR GPU %.3f ms (single submit, last frame)", vk_->lastFgSrGpuMs());
      else log("D3D12Stage: Vulkan FG GPU %.3f ms (last frame)", vk_->lastFgGpuMs());
    }
    return ok;
  } catch (std::exception& e) {
    log("D3D12Stage: Vulkan FG frame failed, falling back to D3D12: %s", e.what());
    fgForceD3d12_ = true;
    dropFgLocked();
    return false;
  }
}

bool D3D12Stage::interpolate(Target& t, int parity, float alpha, uint64_t waitValue, uint64_t signalValue) {
  lastSubmittedSr_ = false;
  if (!ready_ || fgState_ != 2) return false;
  const bool thenSr = t.mid[0] != nullptr || t.once();
  if (thenSr && srState_ != 2) return false;
  if (t.once() && !(fgIsVk_ && srIsVk_)) return false;  // the bridge makes a target without it (ensureOutputSize)
  if (fgIsVk_) {
    if (thenSr && !srIsVk_) {
      log("D3D12Stage: D3D12 SR paired with Vulkan FG; reloading FG on D3D12");
      dropFgLocked();
      return false;
    }
    return interpolateVk(t, parity, alpha, waitValue, signalValue, thenSr);
  }
  try {
    NativeFgEngine& g = *fg_;
    if (t.fgSet < 0 || t.fgGen != fgGen_) {
      ID3D12Resource* ring[2][2] = {{t.ring[0][0].Get(), t.ring[0][1].Get()}, {t.ring[1][0].Get(), t.ring[1][1].Get()}};
      ID3D12Resource* out[2] = {thenSr ? t.mid[0].Get() : t.out[0].Get(), thenSr ? t.mid[1].Get() : t.out[1].Get()};
      t.fgSet = g.addExternalSet(ring, out, (int)t.w, (int)t.h, t.viewFmt);
      t.fgGen = fgGen_;
      log("D3D12Stage: FG texture set %d for %ux%u", t.fgSet, t.w, t.h);
    }
    const int s = fgSlot_;
    if (fgSlotValue_[s] && !g.fence->done(fgSlotValue_[s])) {
      // the frame recorded with this slot two interpolations ago is still queued: wait for it, bounded
      if (FAILED(g.fence->f->SetEventOnCompletion(fgSlotValue_[s], ev_)) || WaitForSingleObject(ev_, 100) != WAIT_OBJECT_0) {
        log("D3D12Stage: FG slot %d still in flight after 100 ms", s);
        return false;
      }
    }
    fgSlot_ ^= 1;
    g.selectSet(t.fgSet);
    if (FAILED(q_->Wait(fence12_.Get(), waitValue))) return false;
    fgSlotValue_[s] = g.submitFrame(s, parity, true, alpha, true);
    lastNetSlot_ = s;
    lastNetValue_ = fgSlotValue_[s];
    // fg + sr: upscale mid into out; for Vulkan SR, hand off via vkFgFence_ so fence12_ signalValue completes only
    // after Vulkan finishes writing out (if SR cannot be queued, still signal fence12_ so D3D11 never hangs).
    if (thenSr && srIsVk_) {
      const uint64_t midVal = ++vkFgVal_;
      if (FAILED(q_->Signal(vkFgFence_.Get(), midVal))) return false;
      if (upscaleVk(t, 2, 0, signalValue, midVal)) {
        lastSubmittedSr_ = true;
      } else {
        log("D3D12Stage: Vulkan SR after FG not queued");
        if (FAILED(q_->Signal(fence12_.Get(), signalValue))) return false;
      }
      return true;
    }
    if (thenSr) {
      lastSubmittedSr_ = submitSr(t, 2, signalValue);
      if (!lastSubmittedSr_) log("D3D12Stage: SR after FG not queued");
    }
    if (FAILED(q_->Signal(fence12_.Get(), signalValue))) return false;
    return true;
  } catch (std::exception& e) {
    // no Signal here: the D3D11 side does not wait when this returns false, and signalling v2 before the D3D11
    // Signal(v1) has run could move the fence backwards
    log("D3D12Stage: FG frame failed, FG disabled: %s", e.what());
    fgState_ = 3;
    return false;
  }
}

bool D3D12Stage::blend(Target& t, uint64_t waitValue, uint64_t signalValue) {
  if (!ready_ || t.sr || t.outW != t.w || t.outH != t.h) return false;
  auto c = beginList(signalValue);
  if (!c) return false;
  c->SetPipelineState(pso_.Get());
  ID3D12DescriptorHeap* hs[] = {t.heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  D3D12_RESOURCE_BARRIER in[6], outB[6];
  int n = 0;
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++) {
      in[n] = transition(t.ring[e][p].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      outB[n++] = transition(t.ring[e][p].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    }
    in[n] = transition(t.out[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    outB[n++] = transition(t.out[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  }
  c->ResourceBarrier(n, in);
  c->SetComputeRootSignature(rs_.Get());
  UINT k[4] = {t.w, t.h, 0, 0};
  c->SetComputeRoot32BitConstants(0, 4, k, 0);
  auto gbase = t.heap->GetGPUDescriptorHandleForHeapStart();
  for (int e = 0; e < 2; e++) {
    auto srv = gbase, uav = gbase;
    srv.ptr += (UINT64)(e * 3) * incr_;
    uav.ptr += (UINT64)(e * 3 + 2) * incr_;
    c->SetComputeRootDescriptorTable(1, srv);
    c->SetComputeRootDescriptorTable(2, uav);
    c->Dispatch((t.w + 7) / 8, (t.h + 7) / 8, 1);
  }
  c->ResourceBarrier(n, outB);
  if (FAILED(c->Close())) return false;
  if (FAILED(q_->Wait(fence12_.Get(), waitValue))) return false;
  ID3D12CommandList* l[] = {c};
  q_->ExecuteCommandLists(1, l);
  if (FAILED(q_->Signal(fence12_.Get(), signalValue))) return false;
  return true;
}

ID3D12GraphicsCommandList* D3D12Stage::beginList(uint64_t signalValue) {
  const int ai = allocIdx_;
  allocIdx_ = (allocIdx_ + 1) % kAllocs;
  if (allocValue_[ai] && fence12_->GetCompletedValue() < allocValue_[ai]) {
    // the list recorded kAllocs lists ago has not run yet (the GPU is far behind): wait for it, bounded
    const auto w0 = std::chrono::steady_clock::now();
    const bool ok = SUCCEEDED(fence12_->SetEventOnCompletion(allocValue_[ai], ev_)) && WaitForSingleObject(ev_, 100) == WAIT_OBJECT_0;
    srCpuWaitMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (!ok) {
      log("D3D12Stage: command allocator still in flight after 100 ms");
      return nullptr;
    }
  }
  if (FAILED(alloc_[ai]->Reset()) || FAILED(cl_->Reset(alloc_[ai].Get(), nullptr))) return nullptr;
  allocValue_[ai] = signalValue;
  return cl_.Get();
}

bool D3D12Stage::submitDown(Target& t, uint64_t signalValue, int histParity) {
  auto c = beginList(signalValue);
  if (!c) return false;
  if (srDownQ_ >= 0) {
    c->EndQuery(srTsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)srDownQ_);
    srDownStamped_ = true;
  }
  c->SetPipelineState(psoDown_.Get());
  ID3D12DescriptorHeap* hs[] = {t.heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  D3D12_RESOURCE_BARRIER in[4], outB[4];
  int n = 0;
  for (int e = 0; e < 2; e++) {
    if (!t.downFromHist) {  // the engine's hist is already in NON_PIXEL_SHADER_RESOURCE
      in[n] = transition(t.sr2[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      outB[n++] = transition(t.sr2[e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    }
    in[n] = transition(t.out[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    outB[n++] = transition(t.out[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  }
  c->ResourceBarrier(n, in);
  c->SetComputeRootSignature(rs_.Get());
  const float sx = (float)(2 * t.w) / (float)t.outW, sy = (float)(2 * t.h) / (float)t.outH;
  const bool linear = t.viewFmt == DXGI_FORMAT_R16G16B16A16_FLOAT || t.viewFmt == DXGI_FORMAT_R32G32B32A32_FLOAT ||
                      t.viewFmt == DXGI_FORMAT_R11G11B10_FLOAT;
  UINT k[8] = {2 * t.w, 2 * t.h, t.outW, t.outH, 0, 0, linear ? 0u : 1u, t.downFromHist ? 1u : 0u};  // [7]: src already linear
  memcpy(&k[4], &sx, 4);
  memcpy(&k[5], &sy, 4);
  c->SetComputeRoot32BitConstants(0, 8, k, 0);
  auto gbase = t.heap->GetGPUDescriptorHandleForHeapStart();
  for (int e = 0; e < 2; e++) {
    auto srv = gbase, uav = gbase;
    srv.ptr += (UINT64)(t.downFromHist ? 9 + histParity * 2 + e : 6 + e) * incr_;
    uav.ptr += (UINT64)(e * 3 + 2) * incr_;
    c->SetComputeRootDescriptorTable(1, srv);
    c->SetComputeRootDescriptorTable(2, uav);
    c->Dispatch((t.outW + 7) / 8, (t.outH + 7) / 8, 1);  // kDown12: 8 x 8 groups
  }
  c->ResourceBarrier(n, outB);
  if (FAILED(c->Close())) return false;
  ID3D12CommandList* l[] = {c};
  q_->ExecuteCommandLists(1, l);
  return true;
}

void D3D12Stage::setSrMotion(const float m[2][9], bool reset, float jx, float jy, float rcas) {
  memcpy(srM_, m, sizeof srM_);
  srReset_ = reset;
  srJx_ = jx;
  srJy_ = jy;
  srRcas_ = rcas;
}

void D3D12Stage::setOncePrev(const float prevUv[2][8], bool turned) {
  memcpy(oncePrevUv_, prevUv, sizeof oncePrevUv_);
  onceTurned_ = turned;
}

void D3D12Stage::startSr(const std::string& srDir) {
  if (!ready_ || srDir.empty()) return;
  if (srState_ != 0) {
    if (srDir == srSpec_ || srState_ == 1) return;
    log("D3D12Stage: SR engine reload for %s (was %s)", srDir.c_str(), srSpec_.c_str());
    if (srThread_.joinable()) srThread_.join();
    waitIdle();
    sr_.reset();
    srUnet_.reset();
    srIsUnet_ = false;
    srDisp_.reset();
    srIsDisp_ = false;
    if (srIsVk_ && vk_) vk_->unloadSr();
    srIsVk_ = false;
    srSlotValue_[0] = srSlotValue_[1] = 0;
    srSlot_ = 0;
    lastSrSlot_ = -1;
    lastSrValue_ = 0;
    srGen_++;
    srState_ = 0;
  }
  srSpec_ = srDir;
  srState_ = 1;
  srReset_ = true;
  srThread_ = std::thread([this, srDir] {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      std::string resolved;
      resolveSrDir(srDir, resolved);
      std::ifstream mf(pathOf(resolved + "\\meta.json"), std::ios::binary);
      std::string mtxt((std::istreambuf_iterator<char>(mf)), {});
      const std::string arch = mtxt.empty() ? std::string{} : Json::parse(mtxt)["arch"].str();
      const bool isUnet = arch == "rec_unet";
      srIsUnet_ = isUnet;
      srIsDisp_ = arch == "disp_unet";
      srIsVk_ = arch == "kern_vk";
      if (srIsVk_) {
        // 12/19 the Vulkan kern engine (sr/vulkan) on the shared Vulkan backend (also hosts fg_vk when enabled)
        std::string spv = narrow(Dxc::moduleDir());
        while (!spv.empty() && (spv.back() == '\\' || spv.back() == '/')) spv.pop_back();
        spv += "\\kern_vk_spv";
        if (!fileExists(spv + "\\f16\\load.spv")) spv = resolved + "\\spv";
        VkSr* v = ensureVk();
        v->initSr(resolved, spv);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        log("D3D12Stage: Vulkan kern SR engine ready in %.2f s: %s (%s), shaders %s", s, resolved.c_str(),
            v->describe().c_str(), spv.c_str());
      } else if (srIsDisp_) {
        // 12/12 DispUNetSR (t3_luma family): any scale straight to out; the pipelines are built per texture set
        srDisp_ = std::make_unique<NativeDispUnetEngine>();
        NativeDispUnetEngine& g = *srDisp_;
        g.cfg.modelDir = resolved;
        g.cfg.eyes = 2;
        g.load();
        g.adoptDevice(dev_.Get(), q_.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        g.createResources();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        log("D3D12Stage: Native DispUNet SR engine ready in %.2f s: %s (f2=%d f4=%d enc=%d bot=%d%s%s)", s,
            g.cfg.modelDir.c_str(), g.f2, g.f4, g.nEnc, g.nBot, g.luma ? " luma" : " rgb", g.i8 ? " int8" : " fp16");
      } else if (isUnet) {
        srUnet_ = std::make_unique<NativeSrUnetEngine>();
        NativeSrUnetEngine& g = *srUnet_;
        g.cfg.modelDir = resolved;
        g.cfg.eyes = 2;
        g.load();
        g.adoptDevice(dev_.Get(), q_.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        g.createResources();
        g.createPipelines();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        log("D3D12Stage: Native UNet SR engine ready in %.2f s: %s (f2=%d f4=%d g=%d), %.1f MB GPU",
            s, g.cfg.modelDir.c_str(), g.f2, g.f4, g.headGroups, (double)g.totalGpuBytes / (1024.0 * 1024.0));
      } else {
        sr_ = std::make_unique<NativeSrEngine>();
        NativeSrEngine& g = *sr_;
        g.cfg.modelDir = resolved;
        g.cfg.eyes = 2;
        g.load();
        g.adoptDevice(dev_.Get(), q_.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        g.createResources();
        g.createPipelines();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        log("D3D12Stage: Native SR engine ready in %.2f s: %s (F=%d L=%d g=%d%s), %.1f MB GPU",
            s, g.cfg.modelDir.c_str(), g.F, g.L, g.headGroups, g.rec ? " rec" : "", (double)g.totalGpuBytes / (1024.0 * 1024.0));
      }
      srState_ = 2;
    } catch (std::exception& e) {
      log("D3D12Stage: Native SR engine load failed (%s): %s", srDir.c_str(), e.what());
      srState_ = 3;
    }
  });
}

template <class Engine>
bool D3D12Stage::submitSrEngine(Engine& g, Target& t, int inIdx, uint64_t signalValue) {
  if (t.srSet < 0 || t.srGen != srGen_) {
    ID3D12Resource* in0[2] = {t.ring[0][0].Get(), t.ring[1][0].Get()};
    ID3D12Resource* in1[2] = {t.ring[0][1].Get(), t.ring[1][1].Get()};
    ID3D12Resource* extra[2] = {t.mid[0].Get(), t.mid[1].Get()};
    ID3D12Resource* out[2] = {t.sr2[0] ? t.sr2[0].Get() : t.out[0].Get(), t.sr2[1] ? t.sr2[1].Get() : t.out[1].Get()};
    t.srSet = g.addExternalSet(in0, in1, t.mid[0] ? extra : nullptr, out, (int)t.w, (int)t.h, t.viewFmt);
    t.srGen = srGen_;
    t.downFromHist = false;
    if constexpr (std::is_same_v<Engine, NativeSrUnetEngine>) {
      // 2026-12-08: with the resample, the engine writes its result only once (into its kept output, 8 bit like sr2
      // for 8-bit formats) and the resample reads that through an _SRGB view: no 2x write of sr2, no pow per tap
      const bool rgba8 = t.viewFmt == DXGI_FORMAT_R8G8B8A8_UNORM || t.viewFmt == DXGI_FORMAT_B8G8R8A8_UNORM;
      if (t.sr2[0] && rgba8 && g.fuseHeadTaa) {
        auto base = t.heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D.MipLevels = 1;
        for (int i = 0; i < 5; i++) {
          const int p = std::min(i, 3) / 2, e = std::min(i, 3) % 2;
          auto h = base;
          h.ptr += (SIZE_T)(9 + i) * incr_;
          dev_->CreateShaderResourceView(g.histTex(t.srSet, p, e), &sd, h);
        }
        g.setHistOnly(t.srSet, true);
        t.downFromHist = true;
      }
    }
    log("D3D12Stage: SR texture set %d for %ux%u -> %ux%u%s (%.1f MB total GPU)",
        t.srSet, t.w, t.h, t.outW, t.outH, t.mid[0] ? " (+mid)" : "", (double)g.totalGpuBytes / (1024.0 * 1024.0));
  }
  const int s = srSlot_;
  if (srSlotValue_[s] && !g.fence->done(srSlotValue_[s])) {
    const auto w0 = std::chrono::steady_clock::now();
    const bool ok = SUCCEEDED(g.fence->f->SetEventOnCompletion(srSlotValue_[s], ev_)) && WaitForSingleObject(ev_, 100) == WAIT_OBJECT_0;
    srCpuWaitMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (!ok) {
      log("D3D12Stage: SR slot %d still in flight after 100 ms", s);
      return false;
    }
  }
  srSlot_ ^= 1;
  float mScaled[2][9];
  memcpy(mScaled, srM_, sizeof mScaled);
  if (t.sr2[0] && t.outW > 0 && t.outH > 0) {
    // caller passes homography in outW x outH px; 2x engines run internally at (2*w, 2*h)
    const float sx = (float)t.outW / (float)(2 * t.w), sy = (float)t.outH / (float)(2 * t.h);
    for (int e = 0; e < 2; e++) {
      float* h = mScaled[e];
      h[1] *= sy / sx; h[2] /= sx;
      h[3] *= sx / sy; h[5] /= sy;
      h[6] *= sx;      h[7] *= sy;
    }
  }
  g.setRecMotion(mScaled, srReset_);
  srSlotValue_[s] = g.submit(s, t.srSet, inIdx, true);
  srReset_ = false;
  lastSrSlot_ = s;
  lastSrValue_ = srSlotValue_[s];
  int histParity = 0;
  if constexpr (std::is_same_v<Engine, NativeSrUnetEngine>) histParity = g.lastHistParity(t.srSet);
  if (t.sr2[0] && !submitDown(t, signalValue, histParity)) {
    log("D3D12Stage: SR resample not queued");
    return false;
  }
  return true;
}

bool D3D12Stage::submitDisp(Target& t, int inIdx, uint64_t signalValue) {
  (void)signalValue;
  NativeDispUnetEngine& g = *srDisp_;
  if (t.srSet < 0 || t.srGen != srGen_) {
    ID3D12Resource* in0[2] = {t.ring[0][0].Get(), t.ring[1][0].Get()};
    ID3D12Resource* in1[2] = {t.ring[0][1].Get(), t.ring[1][1].Get()};
    ID3D12Resource* extra[2] = {t.mid[0].Get(), t.mid[1].Get()};
    ID3D12Resource* out[2] = {t.out[0].Get(), t.out[1].Get()};
    const auto t0 = std::chrono::steady_clock::now();
    t.srSet = g.addExternalSet(in0, in1, t.mid[0] ? extra : nullptr, out, (int)t.w, (int)t.h, (int)t.outW, (int)t.outH,
                               t.viewFmt);
    t.srGen = srGen_;
    t.downFromHist = false;
    log("D3D12Stage: DispUNet set %d for %ux%u -> %ux%u at r %.2f in %.2f s (%.1f MB total GPU)", t.srSet, t.w, t.h,
        t.outW, t.outH, g.setScale(t.srSet),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (double)g.totalGpuBytes / (1024.0 * 1024.0));
  }
  const int s = srSlot_;
  if (srSlotValue_[s] && !g.fence->done(srSlotValue_[s])) {
    const auto w0 = std::chrono::steady_clock::now();
    const bool ok = SUCCEEDED(g.fence->f->SetEventOnCompletion(srSlotValue_[s], ev_)) && WaitForSingleObject(ev_, 100) == WAIT_OBJECT_0;
    srCpuWaitMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (!ok) {
      log("D3D12Stage: SR slot %d still in flight after 100 ms", s);
      return false;
    }
  }
  srSlot_ ^= 1;
  g.setRecMotion(srM_, srReset_);
  g.setJitter(srJx_, srJy_);
  srSlotValue_[s] = g.submit(s, t.srSet, inIdx);
  srReset_ = false;
  lastSrSlot_ = s;
  lastSrValue_ = srSlotValue_[s];
  return true;
}

bool D3D12Stage::submitSr(Target& t, int inIdx, uint64_t signalValue) {
  try {
    if (srIsVk_) return false;  // Vulkan SR uses upscaleVk (via vkFgFence_ when called after FG)
    if (srIsDisp_) return submitDisp(t, inIdx, signalValue);
    if (!ensureSr2(t)) return false;
    return srIsUnet_ ? submitSrEngine(*srUnet_, t, inIdx, signalValue)
                     : submitSrEngine(*sr_, t, inIdx, signalValue);
  } catch (std::exception& e) {
    log("D3D12Stage: SR frame failed, SR disabled: %s", e.what());
    srState_ = 3;
    return false;
  }
}

bool D3D12Stage::upscaleVk(Target& t, int parity, uint64_t waitValue, uint64_t signalValue, uint64_t fgWaitValue) {
  try {
    if (!ensureVkSet(t)) return false;
    const bool ok = vk_->submit(t.vkSet, parity, waitValue, signalValue, srM_, srReset_, srJx_, srJy_, fgWaitValue, srRcas_);
    if (ok) srReset_ = false;
    static thread_local unsigned n = 0;
    if (ok && ++n % 450 == 0) log("D3D12Stage: Vulkan kern SR GPU %.3f ms (copy in + net + copy out, last frame)", vk_->lastGpuMs());
    return ok;
  } catch (std::exception& e) {
    log("D3D12Stage: Vulkan SR frame failed, SR disabled: %s", e.what());
    srState_ = 3;
    return false;
  }
}

bool D3D12Stage::upscaleRing(Target& t, int parity, uint64_t waitValue, uint64_t signalValue) {
  lastSubmittedSr_ = false;
  if (!ready_ || srState_ != 2) return false;
  if (!t.sr || t.outW < t.w || t.outH < t.h) return false;
  if (t.once() && !srIsVk_) return false;
  // 12/19 Vulkan kern SR: any scale, no D3D12 work (the Vulkan queue waits and signals the shared fence)
  if (srIsVk_) {
    const bool ok = upscaleVk(t, parity, waitValue, signalValue);  // straight to out at any scale (mid unused)
    lastSubmittedSr_ = ok;
    return ok;
  }
  const bool down = t.outW < t.w * 2 || t.outH < t.h * 2;
  if (!srIsDisp_ && !down && (t.outW != t.w * 2 || t.outH != t.h * 2)) return false;  // DispUNet: any scale
  if (FAILED(q_->Wait(fence12_.Get(), waitValue))) return false;
  // the queue now waits for waitValue: signal even when SR could not be queued (signalling never moves the fence
  // backwards here, it runs after the wait), so the D3D11 side never waits for nothing
  srCpuWaitMs_ = 0.0;
  const int pi = srProfIdx_;
  srProfIdx_ = (srProfIdx_ + 1) % kSrProf;
  srProf_[pi].value = 0;
  const bool prof = srTsHeap_ && stampSr((UINT)pi * 3, signalValue, false);
  srDownQ_ = prof ? pi * 3 + 1 : -1;  // submitDown stamps the start of the resample here
  srDownStamped_ = false;
  const bool ok = submitSr(t, parity & 1, signalValue);
  lastSubmittedSr_ = ok;
  srDownQ_ = -1;
  if (prof && ok && stampSr((UINT)pi * 3 + 2, signalValue, true)) {
    srProf_[pi].value = signalValue;
    srProf_[pi].cpuWaitMs = srCpuWaitMs_;
  }
  if (FAILED(q_->Signal(fence12_.Get(), signalValue))) return false;
  return ok;
}

bool D3D12Stage::stampSr(UINT q, uint64_t signalValue, bool resolve) {
  auto c = beginList(signalValue);
  if (!c) return false;
  // resolve (the end stamp q of an entry q-2..q): without a resample its start stamp is the end too
  if (resolve && !srDownStamped_) c->EndQuery(srTsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q - 1);
  c->EndQuery(srTsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q);
  if (resolve) c->ResolveQueryData(srTsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q - 2, 3, srTsRb_.Get(), (UINT64)(q - 2) * sizeof(uint64_t));
  if (FAILED(c->Close())) return false;
  ID3D12CommandList* l[] = {c};
  q_->ExecuteCommandLists(1, l);
  return true;
}

int D3D12Stage::srPassTimes(uint64_t signalValue, double& gpuMs, double& cpuWaitMs, double* downMs) {
  if (!ready_ || !srTsRb_ || srTsFreq_ <= 0.0 || !signalValue) return -1;
  for (int i = 0; i < kSrProf; i++) {
    if (srProf_[i].value != signalValue) continue;
    if (fence12_->GetCompletedValue() < signalValue) return 0;
    D3D12_RANGE rng{(SIZE_T)i * 3 * sizeof(uint64_t), (SIZE_T)(i * 3 + 3) * sizeof(uint64_t)};
    uint64_t* p = nullptr;
    if (FAILED(srTsRb_->Map(0, &rng, (void**)&p))) return -1;
    const uint64_t t0 = p[i * 3], td = p[i * 3 + 1], t1 = p[i * 3 + 2];
    D3D12_RANGE none{0, 0};
    srTsRb_->Unmap(0, &none);
    gpuMs = t1 >= t0 ? (double)(t1 - t0) * 1000.0 / srTsFreq_ : 0.0;
    if (downMs) *downMs = t1 >= td && td >= t0 ? (double)(t1 - td) * 1000.0 / srTsFreq_ : 0.0;
    cpuWaitMs = srProf_[i].cpuWaitMs;
    return 1;
  }
  return -1;
}

bool D3D12Stage::lastFgOnlyMs(double& ms) {
  if (!ready_ || fgState_ != 2) return false;
  if (fgIsVk_) {
    if (!vk_) return false;
    vk_->pollGpuTimes();
    const double m = vk_->lastFgPureGpuMs();
    if (m <= 0.0) return false;
    ms = m;
    return true;
  }
  double nt[6] = {};
  if (!lastNetTimes(nt)) return false;
  double end = nt[0];
  for (int i = 1; i < 6; i++) end = std::max(end, nt[i]);
  if (end <= nt[0]) return false;
  ms = end - nt[0];
  return true;
}

bool D3D12Stage::lastSrOnlyMs(double& ms) {
  if (!ready_ || srState_ != 2) return false;
  if (srIsVk_) {
    if (!vk_) return false;
    vk_->pollGpuTimes();
    const double m = vk_->lastSrPureGpuMs();
    if (m <= 0.0) return false;
    ms = m;
    return true;
  }
  double outMs[4] = {};
  if (!lastSrTimes(outMs) || outMs[3] <= 0.0) return false;
  ms = outMs[3];
  return true;
}

bool D3D12Stage::lastSrTimes(double outMs[4]) {
  if (!ready_ || srState_ != 2 || lastSrSlot_ < 0) return false;
  try {
    if (srIsDisp_) {
      if (!srDisp_ || !srDisp_->fence->done(lastSrValue_)) return false;
      return srDisp_->readTimesMs(lastSrSlot_, outMs);
    }
    if (srIsUnet_) {
      if (!srUnet_ || !srUnet_->fence->done(lastSrValue_)) return false;
      return srUnet_->readTimesMs(lastSrSlot_, outMs);
    }
    if (!sr_ || !sr_->fence->done(lastSrValue_)) return false;
    return sr_->readTimesMs(lastSrSlot_, outMs);
  } catch (std::exception&) {
    return false;
  }
}

bool D3D12Stage::lastNetTimes(double outMs[6]) {
  if (!ready_ || fgState_ != 2) return false;
  if (fgIsVk_) {
    if (!vk_) return false;
    double sMs = 0.0, eMs = 0.0;
    if (!vk_->lastFgTimes(sMs, eMs)) return false;
    outMs[0] = sMs;
    for (int i = 1; i < 6; i++) outMs[i] = eMs;
    return true;
  }
  if (!fg_ || lastNetSlot_ < 0) return false;
  try {
    NativeFgEngine& g = *fg_;
    if (!g.fence->done(lastNetValue_)) return false;
    uint64_t ts[6];
    g.readTimes(lastNetSlot_, ts);
    UINT64 gpuFreq = 0, gpuT = 0, cpuT = 0;
    LARGE_INTEGER qf;
    QueryPerformanceFrequency(&qf);
    if (FAILED(q_->GetTimestampFrequency(&gpuFreq)) || !gpuFreq || FAILED(q_->GetClockCalibration(&gpuT, &cpuT))) return false;
    for (int i = 0; i < 6; i++)
      outMs[i] = ((double)cpuT / (double)qf.QuadPart + ((double)ts[i] - (double)gpuT) / (double)gpuFreq) * 1000.0;
    return true;
  } catch (std::exception&) {
    return false;
  }
}

}  // namespace af
