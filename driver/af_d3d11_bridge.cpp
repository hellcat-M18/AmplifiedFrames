#include "af_d3d11_bridge.h"

#include "af_ipc.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace af {

namespace {

double qpcMs() {
  static const double freq = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return (double)f.QuadPart;
  }();
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (double)now.QuadPart * 1000.0 / freq;
}

const char* kBlendHLSL = R"(
cbuffer C : register(b0) { uint w; uint h; uint pad0; uint pad1; };
Texture2D<float4> prevT : register(t0);
Texture2D<float4> curT : register(t1);
RWTexture2D<unorm float4> outT : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= w || g.y >= h) return;
  float4 a = prevT.Load(int3(g.xy, 0));
  float4 b = curT.Load(int3(g.xy, 0));
  outT[g.xy] = float4(0.5 * (a.rgb + b.rgb), 1.0);
}
)";

const char* kUpscale2xHLSL = R"(
cbuffer C : register(b0) { uint outW; uint outH; uint pad0; uint pad1; };
Texture2D<float4> srcT : register(t0);
SamplerState samp : register(s0);
RWTexture2D<unorm float4> outT : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= outW || g.y >= outH) return;
  float2 uv = float2((g.x + 0.5) / outW, (g.y + 0.5) / outH);
  outT[g.xy] = float4(srcT.SampleLevel(samp, uv, 0).rgb, 1.0);
}
)";

// 2026-12-03: rotation-only reprojection (fg: the previous frame to the current frame's pose before generation):
// for each output pixel, the view ray in the target eye space (from the projection tangents l, r, t = upper, b = lower edge; OpenVR
// looks down -Z, y up, v down) is rotated by A = Rs^T * Rt into the source eye space and projected back. Translation is
// ignored. Sampling is bilinear on the UNORM view (sRGB values), edges clamp.
// 2026-12-16: where the previous frame has nothing for a pixel (its source is outside the texture, or inside the
// hidden area mesh, which the app does not draw: it holds whatever an old frame left there), the current frame's pixel
// is written instead (no motion for the generator there). Before, the clamped edge or the hidden area's stale content
// came in at the edge of the view on large rotations (heavy worlds, low frame rate).
const char* kWarpHLSL = R"(
cbuffer C : register(b0) { uint w; uint h; uint useMask; uint markCur; float4 proj; float4 a0; float4 a1; float4 a2; };
Texture2D<float4> srcT : register(t0);
Texture2D<float4> curT : register(t1);
Texture2D<float> hamT : register(t2);  // 1 = hidden area (quarter resolution)
SamplerState samp : register(s0);
RWTexture2D<unorm float4> outT : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= w || g.y >= h) return;
  float u = (g.x + 0.5) / w, v = (g.y + 0.5) / h;
  float3 d = float3(proj.x + u * (proj.y - proj.x), -(proj.z + v * (proj.w - proj.z)), -1.0);
  float3 s = float3(dot(a0.xyz, d), dot(a1.xyz, d), dot(a2.xyz, d));
  bool bad = s.z > -1e-4;
  float2 uv = 0;
  if (!bad) {
    float xs = s.x / -s.z, ys = -s.y / -s.z;
    uv = float2((xs - proj.x) / (proj.y - proj.x), (ys - proj.z) / (proj.w - proj.z));
    bad = any(uv < 0.0) || any(uv > 1.0);
    if (!bad && useMask) bad = hamT.SampleLevel(samp, uv, 0) > 0.0;  // bilinear: next to the hidden area counts too
  }
  outT[g.xy] = float4(bad ? curT[g.xy].rgb : srcT.SampleLevel(samp, uv, 0).rgb, bad && markCur ? 0.0 : 1.0);
}
)";

// 2027-01-02: the hidden area (the headset's stencil: the app draws nothing there) filled from the visible part's edge.
// The headset turns a frame to the head's newest direction; on a fast turn at a low frame rate the hidden area then comes
// into view, and its black flickers at the edge. All of it runs on the app's picture, before FG and SR:
//   strip   the colours just inside the edge, by the angle around the picture's middle (a 1D picture), and its mips
//   check   is the hidden area black at all? If not (the mesh does not fit, or the app draws there) nothing is filled
//   fill    a hidden pixel takes the strip's colour at its angle, blurred more the farther out it is
constexpr uint32_t kFillAngles = 2048, kFillMips = 7, kFillPoints = 128, kFillTile = 32, kFillBand = 64;
struct alignas(16) FillCB {
  float w, h, angles, points;
};
const char* kFillCommonHLSL = R"(
cbuffer C : register(b0) { float2 size; float angles; float points; };
static const float kTau = 6.2831853, kInset = 3.0;  // the last pixels before the edge can be half black
)";
const char* kFillStripHLSL = R"(
Texture2D<float4> ringT : register(t0);
Texture2D<float2> edgeT : register(t1);  // x: where the hidden area starts (px from the middle), y: that or the picture's rim
SamplerState samp : register(s0);
RWTexture2D<float4> outT[7] : register(u0);  // kFillMips: one group makes all levels of its 64 angles
groupshared float3 gs[64];
[numthreads(64, 1, 1)]
void main(uint3 g : SV_DispatchThreadID, uint i : SV_GroupIndex) {
  float r = edgeT[uint2(g.x, 0)].y - kInset;
  float3 sum = 0;
  for (int k = 0; k < 4; k++) {
    float a = (g.x + (k & 1 ? 0.75 : 0.25)) / angles * kTau;
    float2 p = 0.5 * size + float2(cos(a), sin(a)) * (r - (k & 2 ? 2.5 : 0.5));
    sum += ringT.SampleLevel(samp, p / size, 0).rgb;
  }
  gs[i] = 0.25 * sum;
  outT[0][uint2(g.x, 0)] = float4(gs[i], 1);
  [unroll] for (uint l = 1; l < 7; l++) {
    GroupMemoryBarrierWithGroupSync();
    if (i % (1u << l) == 0) {
      gs[i] = 0.5 * (gs[i] + gs[i + (1u << (l - 1))]);
      outT[l][uint2(g.x >> l, 0)] = float4(gs[i], 1);
    }
  }
}
)";
const char* kFillCheckHLSL = R"(
Texture2D<float4> ringT : register(t0);
Texture2D<float4> stripT : register(t1);
StructuredBuffer<float2> ptT : register(t2);  // places well inside the hidden area (uv)
SamplerState samp : register(s0);
RWStructuredBuffer<float4> state : register(u0);  // fill or not, the part that is black, brightness there, at the edge
[numthreads(1, 1, 1)]
void main() {
  const float3 luma = float3(0.299, 0.587, 0.114);
  float rim = 0;
  for (uint k = 0; k < 32; k++) rim += dot(stripT.Load(int3(k, 0, 6)).rgb, luma) / 32.0;
  float black = 0, mean = 0;
  for (uint i = 0; i < (uint)points; i++) {
    float y = dot(ringT.SampleLevel(samp, ptT[i], 0).rgb, luma);
    mean += y / points;
    black += y <= max(0.03, 0.25 * rim) ? 1.0 / points : 0.0;
  }
  state[0] = float4(black >= (state[0].x > 0.5 ? 0.8 : 0.9) ? 1 : 0, black, mean, rim);
}
)";
const char* kFillHLSL = R"(
Texture2D<float4> ringT : register(t0);
Texture2D<float2> edgeT : register(t1);
Texture2D<float4> stripT : register(t2);
Texture2D<float> hamT : register(t3);
StructuredBuffer<uint2> tileT : register(t4);
StructuredBuffer<float4> state : register(t5);
SamplerState samp : register(s0);
SamplerState around : register(s1);
RWTexture2D<unorm float4> outT : register(u0);
[numthreads(32, 32, 1)]
void main(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  uint2 q = tileT[gid.x] + lid.xy;
  if (any(q >= (uint2)size)) return;
  float3 col = ringT[q].rgb;
  float2 p = q + 0.5, d = p - 0.5 * size;
  float u = frac(atan2(d.y, d.x) / kTau), x = u * angles - 0.5;
  uint n = (uint)angles, i = (uint)(floor(x) + angles) % n;
  float edge = lerp(edgeT[uint2(i, 0)].x, edgeT[uint2((i + 1) % n, 0)].x, x - floor(x));
  float t = length(d) - (edge - kInset);
  // blurred over about half the distance to the edge, never finer than the angles
  float lod = log2(1.0 + t * angles / (kTau * min(size.x, size.y)));
  if (state[0].x > 0.5 && t > 0.0 && (t < 8.0 || hamT.SampleLevel(samp, p / size, 0) > 0.0))
    col = stripT.SampleLevel(around, float2(u, 0.5), lod).rgb;
  outT[q] = float4(col, 1);
}
)";

// 2027-01-02: overlays (SteamVR's layer 1) over our output. SteamVR clears that layer to transparent black and draws into
// an sRGB target, so its colours are premultiplied by alpha in linear light: out = overlay + (1 - a) * app, through sRGB
// views on both sides. The layer may have another size than the output (2912 against 2688 in the recordings):
// Catmull-Rom, which gives back the very texel where the sizes agree. Pixels without an overlay are not written.
const char* kOverlayHLSL = R"(
cbuffer C : register(b0) { float4 map; float2 size; float2 pad; };
Texture2D<float4> ovT : register(t0);
SamplerState samp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint id : SV_VertexID) {
  V o;
  o.uv = float2((id << 1) & 2, id & 2);
  o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
  return o;
}
float4 ps(V i) : SV_Target {
  float2 uv = i.uv * map.xy + map.zw;
  if (any(uv < 0.0) || any(uv > 1.0)) discard;
  float2 p = uv * size, c = floor(p - 0.5) + 0.5, f = p - c;
  float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
  float2 w12 = w1 + w2, t0 = (c - 1.0) / size, t3 = (c + 2.0) / size, t12 = (c + w2 / w12) / size;
  float4 s = ovT.SampleLevel(samp, t12, 0);
  [branch] if (all(s == 0.0)) { discard; return 0; }  // the four texels around it are empty: most of the view
  s *= w12.x * w12.y;
  s += ovT.SampleLevel(samp, float2(t12.x, t0.y), 0) * w12.x * w0.y + ovT.SampleLevel(samp, float2(t12.x, t3.y), 0) * w12.x * w3.y;
  s += ovT.SampleLevel(samp, float2(t0.x, t12.y), 0) * w0.x * w12.y + ovT.SampleLevel(samp, float2(t3.x, t12.y), 0) * w3.x * w12.y;
  s += ovT.SampleLevel(samp, float2(t0.x, t0.y), 0) * w0.x * w0.y + ovT.SampleLevel(samp, float2(t3.x, t0.y), 0) * w3.x * w0.y;
  s += ovT.SampleLevel(samp, float2(t0.x, t3.y), 0) * w0.x * w3.y + ovT.SampleLevel(samp, float2(t3.x, t3.y), 0) * w3.x * w3.y;
  s = saturate(s);
  if (all(s == 0.0)) discard;
  return s;
}
)";

struct alignas(16) OverlayCB {
  float map[4];
  float size[2];
  float pad[2];
};

struct alignas(16) WarpCB {
  uint32_t w, h, useMask, markCur;  // markCur (sr_once): alpha 0 where the current frame stands in
  float proj[4];
  float a[3][4];
};

struct alignas(16) BlendCB {
  uint32_t w, h, pad0, pad1;
};

DXGI_FORMAT typelessFor(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return DXGI_FORMAT_R8G8B8A8_TYPELESS;
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return DXGI_FORMAT_B8G8R8A8_TYPELESS;
    default:
      return fmt;
  }
}

DXGI_FORMAT unormViewFor(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
    default:
      return fmt;
  }
}

}  // namespace

bool D3D11Bridge::init() {
  if (ready_) return true;

  ComPtr<IDXGIFactory6> factory;
  HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr)) {
    IpcHub::instance().log("D3D11Bridge: CreateDXGIFactory2 failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  ComPtr<IDXGIAdapter1> adapter;
  hr = factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
  if (FAILED(hr)) {
    IpcHub::instance().log("D3D11Bridge: EnumAdapterByGpuPreference failed 0x%08lx", (unsigned long)hr);
    return false;
  }
  DXGI_ADAPTER_DESC1 desc{};
  adapter->GetDesc1(&desc);

  D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
  D3D_FEATURE_LEVEL flOut{};
  hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev_, &flOut, &ctx_);
  if (FAILED(hr)) {
    IpcHub::instance().log("D3D11Bridge: D3D11CreateDevice failed 0x%08lx", (unsigned long)hr);
    return false;
  }

  // Raise this device's GPU priority (7 = max) so our copies / warps stay responsive behind a GPU-bound game.
  {
    ComPtr<IDXGIDevice> dxgiDev;
    HRESULT hp = dev_.As(&dxgiDev);
    if (SUCCEEDED(hp)) hp = dxgiDev->SetGPUThreadPriority(7);
    INT prio = 0;
    if (dxgiDev) dxgiDev->GetGPUThreadPriority(&prio);
    IpcHub::instance().log("D3D11Bridge: SetGPUThreadPriority(7) -> 0x%08lx, now %d", (unsigned long)hp, (int)prio);
  }

  D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
  if (FAILED(dev_->CreateQuery(&qd, &qEvent_))) return false;
  if (!createBlendResources()) return false;
  {
    // SR I/O profile queries (optional)
    profOk_ = true;
    D3D11_QUERY_DESC dq{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, tq{D3D11_QUERY_TIMESTAMP, 0};
    for (auto& r : prof_) {
      if (FAILED(dev_->CreateQuery(&dq, &r.disj))) profOk_ = false;
      for (auto& t : r.ts)
        if (FAILED(dev_->CreateQuery(&tq, &t))) profOk_ = false;
    }
    if (!profOk_) IpcHub::instance().log("D3D11Bridge: SR profile queries unavailable");
  }

  char adName[256] = {};
  WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, adName, sizeof adName, nullptr, nullptr);
  IpcHub::instance().log("D3D11Bridge initialized on '%s'", adName);
  ready_ = true;
  return true;
}

void D3D11Bridge::shutdown() {
  if (stage12Thread_.joinable()) stage12Thread_.join();
  stage12_.shutdown();  // waits for the D3D12 queue before the shared textures go away
  ctx4_.Reset();
  stage12State_ = 0;
  cache_.clear();
  for (int i = 0; i < kOwnSyncCount; i++) {
    ownSyncKm_[i].Reset();
    ownSyncTex_[i].Reset();
    ownSyncHandle_[i] = 0;
  }
  ownSyncNext_ = 0;
  ownSyncFailures_ = 0;
  slots_.clear();
  retiredOuts_.clear();
  lastNewSlotSeq_ = 0;
  curSlot_ = nullptr;
  csBlend_.Reset();
  csUpscale2x_.Reset();
  cbBlend_.Reset();
  csWarp_.Reset();
  cbWarp_.Reset();
  sampLinear_.Reset();
  fillState_ = 0;
  csFillStrip_.Reset();
  csFillCheck_.Reset();
  csFill_.Reset();
  cbFill_.Reset();
  sampAround_.Reset();
  overlays_.clear();
  ovlState_ = 0;
  vsOverlay_.Reset();
  psOverlay_.Reset();
  cbOverlay_.Reset();
  bsOverlay_.Reset();
  rsOverlay_.Reset();
  for (auto& r : prof_) r = ProfRec{};
  profCur_ = nullptr;
  profOk_ = false;
  srIo_ = SrIoStats{};
  qEvent_.Reset();
  ctx_.Reset();
  dev_.Reset();
  ready_ = false;
}

bool compileComputeShader(ID3D11Device* dev, const char* src, const char* dbgName,
                          ComPtr<ID3D11ComputeShader>& outCs) {
  ComPtr<ID3DBlob> code, err;
  HRESULT hr = D3DCompile(src, strlen(src), dbgName, nullptr, nullptr, "main", "cs_5_0",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
  if (FAILED(hr)) {
    std::string msg = err ? std::string((const char*)err->GetBufferPointer(), err->GetBufferSize()) : "?";
    IpcHub::instance().log("D3D11Bridge: D3DCompile %s failed: %s", dbgName, msg.c_str());
    return false;
  }
  return SUCCEEDED(dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &outCs));
}

bool D3D11Bridge::createWarpResources(ID3D11Device* dev, ComPtr<ID3D11ComputeShader>& cs, ComPtr<ID3D11Buffer>& cb,
                                      ComPtr<ID3D11SamplerState>& samp) {
  if (!compileComputeShader(dev, kWarpHLSL, "af_warp.hlsl", cs)) return false;
  D3D11_BUFFER_DESC bd{};
  bd.ByteWidth = sizeof(WarpCB);
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;
  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  sd.MaxLOD = D3D11_FLOAT32_MAX;
  return SUCCEEDED(dev->CreateSamplerState(&sd, &samp));
}

bool D3D11Bridge::createBlendResources() {
  if (!compileComputeShader(dev_.Get(), kBlendHLSL, "af_blend.hlsl", csBlend_)) return false;
  if (!compileComputeShader(dev_.Get(), kUpscale2xHLSL, "af_upscale2x.hlsl", csUpscale2x_)) return false;

  D3D11_BUFFER_DESC bd{};
  bd.ByteWidth = sizeof(BlendCB);
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  HRESULT hr = dev_->CreateBuffer(&bd, nullptr, &cbBlend_);
  if (FAILED(hr)) return false;

  return createWarpResources(dev_.Get(), csWarp_, cbWarp_, sampLinear_);
}

D3D11Bridge::OpenedTex* D3D11Bridge::openSharedOn(ID3D11Device* dev,
                                                  std::unordered_map<vr::SharedTextureHandle_t, OpenedTex>& cache,
                                                  vr::SharedTextureHandle_t h, uint32_t flags) {
  if (!h || !dev) return nullptr;
  auto it = cache.find(h);
  if (it != cache.end()) return &it->second;

  OpenedTex ot;
  HRESULT hr = E_FAIL;
  if (flags & vr::VRSwapTextureFlag_Shared_NTHandle) {
    ComPtr<ID3D11Device1> dev1;
    if (SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&dev1)))) {
      hr = dev1->OpenSharedResource1((HANDLE)(uintptr_t)h, IID_PPV_ARGS(&ot.tex));
    }
  } else {
    hr = dev->OpenSharedResource((HANDLE)(uintptr_t)h, IID_PPV_ARGS(&ot.tex));
  }
  if (FAILED(hr) || !ot.tex) {
    IpcHub::instance().log("D3D11Bridge: OpenSharedResource(0x%llx, flags=0x%x) failed 0x%08lx",
                           (unsigned long long)h, flags, (unsigned long)hr);
    return nullptr;
  }
  ot.tex.As(&ot.km);
  {
    D3D11_TEXTURE2D_DESC td{};
    ot.tex->GetDesc(&td);
    IpcHub::instance().log("D3D11Bridge: Opened shared tex 0x%llx (%ux%u fmt=%u km=%d)",
                           (unsigned long long)h, td.Width, td.Height, (unsigned)td.Format, ot.km ? 1 : 0);
  }
  auto [insIt, ok] = cache.emplace(h, std::move(ot));
  return &insIt->second;
}

D3D11Bridge::OpenedTex* D3D11Bridge::getOrOpen(vr::SharedTextureHandle_t h, uint32_t flags) {
  if (!ready_) return nullptr;
  return openSharedOn(dev_.Get(), cache_, h, flags);
}

bool D3D11Bridge::createOverlayResources() {
  auto compile = [](const char* entry, const char* profile, ComPtr<ID3DBlob>& code) {
    ComPtr<ID3DBlob> err;
    if (SUCCEEDED(D3DCompile(kOverlayHLSL, strlen(kOverlayHLSL), "af_overlay.hlsl", nullptr, nullptr, entry, profile,
                             D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err)))
      return true;
    IpcHub::instance().log("D3D11Bridge: D3DCompile af_overlay.hlsl %s failed: %s", entry,
                           err ? (const char*)err->GetBufferPointer() : "?");
    return false;
  };
  ComPtr<ID3DBlob> vs, ps;
  if (!compile("vs", "vs_5_0", vs) || !compile("ps", "ps_5_0", ps)) return false;
  D3D11_BUFFER_DESC bd{};
  bd.ByteWidth = sizeof(OverlayCB);
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  D3D11_BLEND_DESC bl{};
  auto& t = bl.RenderTarget[0];
  t.BlendEnable = TRUE;
  t.SrcBlend = t.SrcBlendAlpha = D3D11_BLEND_ONE;
  t.DestBlend = t.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
  t.BlendOp = t.BlendOpAlpha = D3D11_BLEND_OP_ADD;
  t.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
  D3D11_RASTERIZER_DESC rd{};
  rd.FillMode = D3D11_FILL_SOLID;
  rd.CullMode = D3D11_CULL_NONE;
  rd.DepthClipEnable = TRUE;
  return SUCCEEDED(dev_->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vsOverlay_)) &&
         SUCCEEDED(dev_->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &psOverlay_)) &&
         SUCCEEDED(dev_->CreateBuffer(&bd, nullptr, &cbOverlay_)) && SUCCEEDED(dev_->CreateBlendState(&bl, &bsOverlay_)) &&
         SUCCEEDED(dev_->CreateRasterizerState(&rd, &rsOverlay_));
}

bool D3D11Bridge::setOverlays(const Overlay* o, size_t n, const char** why) {
  overlays_.clear();
  auto no = [&](const char* w) {
    overlays_.clear();
    if (why) *why = w;
    return false;
  };
  if (!n) return true;
  if (!ready_ || !curSlot_ || !curSlot_->hasOutSwap) return no("no output");
  if (!ovlState_) ovlState_ = createOverlayResources() ? 1 : -1;
  if (ovlState_ < 0) return no("no shader");
  auto srgb = [](uint32_t f) { return f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB; };
  if (!srgb(curSlot_->fmt)) return no("the app's format is not sRGB");
  for (auto& eye : curSlot_->outOpened)
    for (OpenedTex* t : eye) {
      if (!t) return no("no output texture");
      if (t->rtv) continue;
      D3D11_TEXTURE2D_DESC td{};
      t->tex->GetDesc(&td);
      if (!(td.BindFlags & D3D11_BIND_RENDER_TARGET) || td.SampleDesc.Count != 1) return no("the output cannot be drawn into");
      D3D11_RENDER_TARGET_VIEW_DESC vd{};
      vd.Format = (DXGI_FORMAT)curSlot_->fmt;
      vd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
      if (FAILED(dev_->CreateRenderTargetView(t->tex.Get(), &vd, &t->rtv))) return no("no view of the output");
    }
  for (size_t i = 0; i < n; i++) {
    OverlayDraw d{};
    if (!srgb(o[i].fmt)) return no("the overlays' format is not sRGB");
    for (int e = 0; e < 2; e++) {
      OpenedTex* t = getOrOpen(o[i].h[e], o[i].flags);
      if (!t) return no("the overlays' texture cannot be opened");
      if (!t->srv) {
        D3D11_TEXTURE2D_DESC td{};
        t->tex->GetDesc(&td);
        if (!(td.BindFlags & D3D11_BIND_SHADER_RESOURCE) || td.SampleDesc.Count != 1) return no("the overlays' texture cannot be read");
        D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
        vd.Format = (DXGI_FORMAT)o[i].fmt;
        vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        vd.Texture2D.MipLevels = 1;
        if (FAILED(dev_->CreateShaderResourceView(t->tex.Get(), &vd, &t->srv))) return no("no view of the overlays");
      }
      d.tex[e] = t;
      std::copy(std::begin(o[i].map[e]), std::end(o[i].map[e]), d.map[e]);
    }
    overlays_.push_back(d);
  }
  return true;
}

// The caller has copied the eye's picture into dst. False: an overlay's own mutex could not be taken.
bool D3D11Bridge::drawOverlays(int eye, OpenedTex* dst) {
  ctx_->IASetInputLayout(nullptr);
  ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  ctx_->VSSetShader(vsOverlay_.Get(), nullptr, 0);
  ctx_->PSSetShader(psOverlay_.Get(), nullptr, 0);
  ID3D11Buffer* cbs[1] = {cbOverlay_.Get()};
  ctx_->PSSetConstantBuffers(0, 1, cbs);
  ID3D11SamplerState* ss[1] = {sampLinear_.Get()};
  ctx_->PSSetSamplers(0, 1, ss);
  ctx_->RSSetState(rsOverlay_.Get());
  ctx_->OMSetBlendState(bsOverlay_.Get(), nullptr, 0xffffffffu);
  const D3D11_VIEWPORT vp{0.0f, 0.0f, (float)curSlot_->outW, (float)curSlot_->outH, 0.0f, 1.0f};
  ctx_->RSSetViewports(1, &vp);
  ID3D11RenderTargetView* rtv[1] = {dst->rtv.Get()};
  ctx_->OMSetRenderTargets(1, rtv, nullptr);
  bool ok = true;
  for (const OverlayDraw& o : overlays_) {
    OpenedTex* t = o.tex[eye];
    if (t->km && t->km->AcquireSync(0, kSyncWaitMs) != S_OK) {
      ok = false;
      break;
    }
    D3D11_TEXTURE2D_DESC td{};
    t->tex->GetDesc(&td);
    OverlayCB cb{{}, {(float)td.Width, (float)td.Height}, {}};
    std::copy(std::begin(o.map[eye]), std::end(o.map[eye]), cb.map);
    ctx_->UpdateSubresource(cbOverlay_.Get(), 0, nullptr, &cb, 0, 0);
    ID3D11ShaderResourceView* srv[1] = {t->srv.Get()};
    ctx_->PSSetShaderResources(0, 1, srv);
    ctx_->Draw(3, 0);
    ID3D11ShaderResourceView* none[1] = {nullptr};
    ctx_->PSSetShaderResources(0, 1, none);
    if (t->km) t->km->ReleaseSync(0);
  }
  ctx_->OMSetRenderTargets(0, nullptr, nullptr);
  return ok;
}

void D3D11Bridge::forgetSharedHandle(vr::SharedTextureHandle_t h) {
  overlays_.clear();  // they point into the cache
  cache_.erase(h);
}

void D3D11Bridge::saveSnapshotPair(ID3D11Texture2D* inTex, ID3D11Texture2D* outTex, const char* tag) {
  if (!snapshotPending_ || !dev_ || !ctx_ || !inTex) return;
  snapshotPending_ = false;
  waitGpu();

  struct SnapImg {
    uint32_t w = 0, h = 0;
    bool isBgra = false;
    std::vector<uint8_t> px;
  };
  auto readTex = [&](ID3D11Texture2D* tex, SnapImg& dst) -> bool {
    if (!tex) return false;
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    if (!td.Width || !td.Height) return false;
    D3D11_TEXTURE2D_DESC sd = td;
    sd.MipLevels = 1;
    sd.ArraySize = 1;
    sd.SampleDesc = {1, 0};
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    sd.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> stg;
    if (FAILED(dev_->CreateTexture2D(&sd, nullptr, &stg))) return false;
    ctx_->CopySubresourceRegion(stg.Get(), 0, 0, 0, 0, tex, 0, nullptr);
    ctx_->Flush();
    D3D11_MAPPED_SUBRESOURCE mr{};
    if (FAILED(ctx_->Map(stg.Get(), 0, D3D11_MAP_READ, 0, &mr))) return false;
    dst.w = td.Width;
    dst.h = td.Height;
    dst.isBgra = (td.Format == DXGI_FORMAT_B8G8R8A8_UNORM || td.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
                  td.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS);
    dst.px.resize((size_t)dst.w * dst.h * 4);
    const uint8_t* src = (const uint8_t*)mr.pData;
    const size_t rowBytes = (size_t)dst.w * 4;
    for (uint32_t y = 0; y < dst.h; y++) {
      memcpy(dst.px.data() + (size_t)y * rowBytes, src + (size_t)y * mr.RowPitch, rowBytes);
    }
    ctx_->Unmap(stg.Get(), 0);
    return true;
  };

  SnapImg inImg, outImg;
  const bool okIn = readTex(inTex, inImg);
  const bool diffOut = outTex && outTex != inTex;
  const bool okOut = diffOut ? readTex(outTex, outImg) : false;
  if (!okIn && !okOut) {
    IpcHub::instance().log("Snapshot: failed to read textures");
    return;
  }

  SYSTEMTIME st{};
  GetLocalTime(&st);
  char stamp[64];
  snprintf(stamp, sizeof stamp, "%04u%02u%02u_%02u%02u%02u_%03u_%s", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
           st.wSecond, st.wMilliseconds, tag ? tag : "snap");
  std::string dir = IpcHub::instance().appDataDir();
  if (dir.empty()) dir = ".";
  dir += "\\snapshots";

  std::thread([dir, stampStr = std::string(stamp), inImg = std::move(inImg), outImg = std::move(outImg), okIn, okOut]() {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    auto writeBmp = [](const std::string& path, const SnapImg& im) -> bool {
      const uint32_t stride = (im.w * 3 + 3) & ~3u;
      const uint32_t imgBytes = stride * im.h;
      const uint32_t fileBytes = 54 + imgBytes;
      uint8_t hdr[54] = {};
      hdr[0] = 'B'; hdr[1] = 'M';
      memcpy(hdr + 2, &fileBytes, 4);
      uint32_t off = 54;
      memcpy(hdr + 10, &off, 4);
      uint32_t biSize = 40;
      int32_t w = (int32_t)im.w, h = -(int32_t)im.h;  // top-down
      uint16_t planes = 1, bpp = 24;
      memcpy(hdr + 14, &biSize, 4);
      memcpy(hdr + 18, &w, 4);
      memcpy(hdr + 22, &h, 4);
      memcpy(hdr + 26, &planes, 2);
      memcpy(hdr + 28, &bpp, 2);
      memcpy(hdr + 34, &imgBytes, 4);
      std::ofstream f(path, std::ios::binary);
      if (!f) return false;
      f.write((const char*)hdr, 54);
      std::vector<uint8_t> row(stride, 0);
      for (uint32_t y = 0; y < im.h; y++) {
        const uint8_t* p = im.px.data() + (size_t)y * im.w * 4;
        uint8_t* d = row.data();
        if (im.isBgra) {
          for (uint32_t x = 0; x < im.w; x++, p += 4, d += 3) {
            d[0] = p[0]; d[1] = p[1]; d[2] = p[2];
          }
        } else {
          for (uint32_t x = 0; x < im.w; x++, p += 4, d += 3) {
            d[0] = p[2]; d[1] = p[1]; d[2] = p[0];
          }
        }
        f.write((const char*)row.data(), stride);
      }
      return (bool)f;
    };
    if (okIn) {
      std::string p = dir + "\\snap_" + stampStr + "_in_" + std::to_string(inImg.w) + "x" + std::to_string(inImg.h) + ".bmp";
      if (writeBmp(p, inImg)) IpcHub::instance().log("Snapshot saved: %s", p.c_str());
    }
    if (okOut) {
      std::string p = dir + "\\snap_" + stampStr + "_out_" + std::to_string(outImg.w) + "x" + std::to_string(outImg.h) + ".bmp";
      if (writeBmp(p, outImg)) IpcHub::instance().log("Snapshot saved: %s", p.c_str());
    }
  }).detach();
}

void D3D11Bridge::waitGpu() {
  if (!qEvent_ || !ctx_) return;
  ctx_->End(qEvent_.Get());
  ctx_->Flush();
  while (ctx_->GetData(qEvent_.Get(), nullptr, 0, 0) == S_FALSE) {
    YieldProcessor();
  }
}

void D3D11Bridge::releaseLocalSwapReferences() {
  for (auto& r : retiredOuts_)
    for (auto h : r.h)
      if (h) cache_.erase(h);
  retiredOuts_.clear();
  for (auto& s : slots_) {
    if (!s->hasOutSwap) continue;
    for (int e = 0; e < 2; e++) {
      for (int i = 0; i < 3; i++) {
        if (s->outSwap[e].rSharedTextureHandles[i]) cache_.erase(s->outSwap[e].rSharedTextureHandles[i]);
        s->outOpened[e][i] = nullptr;
      }
      memset(&s->outSwap[e], 0, sizeof(s->outSwap[e]));
    }
    s->hasOutSwap = false;
  }
}

bool D3D11Bridge::hasPrevFrame() const {
  return curSlot_ && curSlot_->hasPrev;
}

uint32_t D3D11Bridge::width() const { return curSlot_ ? curSlot_->w : 0; }
uint32_t D3D11Bridge::height() const { return curSlot_ ? curSlot_->h : 0; }

// 2026-12-16: every slot that goes, goes here: its output swap sets (made for our own process, so no
// DestroyAllSwapTextureSets of an app frees them), the opened output textures, the engines' sets, then the slot.
std::vector<std::unique_ptr<D3D11Bridge::SizeSlot>>::iterator D3D11Bridge::dropSlot(
    vr::IVRDriverDirectModeComponent* real, std::vector<std::unique_ptr<SizeSlot>>::iterator it, const char* why) {
  SizeSlot* o = it->get();
  // 2026-12-30: a slot dropped right after its last frame leaves its output sets for a while (dropRetiredOuts)
  if (o->hasOutSwap)
    for (int e = 0; e < 2; e++) {
      const auto& h = o->outSwap[e].rSharedTextureHandles;
      if (h[0]) retiredOuts_.push_back({{h[0], h[1], h[2]}, o->lastUsedSeq});
    }
  if (curSlot_ == o) curSlot_ = nullptr;
  IpcHub::instance().log("D3D11Bridge: dropped slot#%llu %ux%u -> %ux%u app pid=%u (%s, unused for %llu frames)",
                         (unsigned long long)o->id, o->w, o->h, o->outW, o->outH, o->appPid, why,
                         (unsigned long long)(useSeq_ - o->lastUsedSeq));
  releaseSlot(o);
  auto nextIt = slots_.erase(it);
  dropRetiredOuts(real, kOutKeepUses);
  if (ctx_) ctx_->Flush();  // D3D11 frees released textures at the next flush: before a new slot takes the memory
  return nextIt;
}

// Destroys the output sets of dropped slots whose last frame is at least minAge calls old.
void D3D11Bridge::dropRetiredOuts(vr::IVRDriverDirectModeComponent* real, uint64_t minAge) {
  for (auto it = retiredOuts_.begin(); it != retiredOuts_.end();) {
    if (useSeq_ - it->seq < minAge) {
      ++it;
      continue;
    }
    if (real) real->DestroySwapTextureSet(it->h[0]);
    for (auto h : it->h)
      if (h) cache_.erase(h);
    it = retiredOuts_.erase(it);
  }
}

// 2026-12-30 (user report: with SR on, the FPS fell a lot after a Render Scale change and came back tens of seconds
// later): the slot of the app's old size stayed for kStaleUses calls beside the new one (0.6-1 GB each with SR, up to 3 of
// them). With the VRAM nearly full, making the new slot stopped every frame for seconds (Windows moves memory out), and
// the game had that much less until the old ones went. The app does not come back to an old size by itself, so its slot
// goes as soon as the app uses another one. Slots of vrcompositor's frames stay as they were (dropStaleSlots).
void D3D11Bridge::dropSuperseded(vr::IVRDriverDirectModeComponent* real, uint32_t appPid, uint64_t minUnused) {
  if (!appPid) return;
  for (auto it = slots_.begin(); it != slots_.end();) {
    SizeSlot* o = it->get();
    if (o->appPid == appPid && !o->compositor && !o->tookCompositor && o->lastUsedSeq != useSeq_ &&
        useSeq_ - o->lastUsedSeq > minUnused)
      it = dropSlot(real, it, "the app went to another size");
    else
      ++it;
  }
}

void D3D11Bridge::dropStaleSlots(vr::IVRDriverDirectModeComponent* real) {
  for (auto it = slots_.begin(); it != slots_.end();) {
    if (it->get() != curSlot_ && !(*it)->compositor && useSeq_ - (*it)->lastUsedSeq > kStaleUses)
      it = dropSlot(real, it, "stale");
    else
      ++it;
  }
}

void D3D11Bridge::dropSlotsForPid(vr::IVRDriverDirectModeComponent* real, uint32_t pid) {
  for (auto it = slots_.begin(); it != slots_.end();) {
    if ((*it)->appPid == pid || (*it)->pid == pid)
      it = dropSlot(real, it, "app's swap sets destroyed");
    else
      ++it;
  }
  dropRetiredOuts(real, 0);
}

bool D3D11Bridge::releaseIdle(vr::IVRDriverDirectModeComponent* real) {
  if (stage12State_ == 2 && stage12_.enginesLoading()) return false;  // joining a load would stall Present: later
  const bool any = !slots_.empty() || (stage12State_ == 2 && stage12_.enginesLoaded());
  for (auto it = slots_.begin(); it != slots_.end();) it = dropSlot(real, it, "bridge idle");
  dropRetiredOuts(real, 0);
  if (stage12State_ == 2) stage12_.unloadEngines();
  if (any) IpcHub::instance().log("D3D11Bridge: released all slots and engines (bridge unused)");
  return true;
}

bool D3D11Bridge::slotAlive(uint64_t id) const {
  for (auto& s : slots_)
    if (s->id == id) return true;
  return false;
}

bool D3D11Bridge::ensureOutputSize(vr::IVRDriverDirectModeComponent* real, uint32_t w, uint32_t h, uint32_t dxgiFmt, uint32_t samples,
                                   uint32_t ownerPid, uint32_t outW, uint32_t outH, int srFlag, uint32_t appPid) {
  if (!ready_ && !init()) return false;
  if (w == 0 || h == 0) return false;
  if (outW == 0 || outH == 0) {
    outW = w;
    outH = h;
  }
  uint32_t normSamples = samples ? samples : 1;
  const bool sr = srFlag < 0 ? (outW != w || outH != h) : srFlag != 0;
  if (outW < w || outH < h) return false;  // SR only enlarges (or keeps the size)
  if (srOnce_ && !onceRefused_ && stage12State_ == 2 &&
      ((stage12_.srReady() && !stage12_.srIsVulkan()) || (stage12_.fgReady() && !stage12_.fgIsVulkan()))) {
    onceRefused_ = true;
    IpcHub::instance().log("D3D11Bridge: sr_once needs FG and SR on Vulkan: off");
  }
  const bool once = sr && srOnce_ && !onceRefused_;
  useSeq_++;

  for (auto& s : slots_) {
    if (s->w == w && s->h == h && s->outW == outW && s->outH == outH && s->fmt == dxgiFmt &&
        s->samples == normSamples && s->pid == ownerPid && s->sr == sr && s->once == once && s->hasOutSwap) {
      s->lastUsedSeq = useSeq_;
      s->appPid = appPid;  // the app that used it last (not part of the key: the compositor's frames share it)
      curSlot_ = s.get();
      dropSuperseded(real, appPid, kSizeSettleUses);
      dropStaleSlots(real);
      dropRetiredOuts(real, kOutKeepUses);
      return true;
    }
  }

  // 2026-12-13: a slot not used for kStaleUses frames (an eye size from before a SteamVR resolution change) is dropped:
  // each holds its ring and output textures and the engines' sets for them (with SR, hundreds of MB), and up to 4 such
  // slots filled the VRAM (FPS fell and stayed low after a resolution change). 2026-12-16: checked on every call (above
  // too), not only when a new slot is made: after one change the old slot stayed until a third size came.
  dropStaleSlots(real);
  const bool settled = !lastNewSlotSeq_ || useSeq_ - lastNewSlotSeq_ > kSizeSettleUses;
  dropSuperseded(real, appPid, settled ? 0 : kSizeSettleUses);
  lastNewSlotSeq_ = useSeq_;
  // Cap cached slots at 4 (evict least-recently-used only if needed)
  if (slots_.size() >= 4) {
    auto lruIt = std::min_element(slots_.begin(), slots_.end(),
                                  [](const auto& a, const auto& b) { return a->lastUsedSeq < b->lastUsedSeq; });
    if (lruIt != slots_.end()) dropSlot(real, lruIt, "LRU");
  }

  auto s = std::make_unique<SizeSlot>();
  s->w = w;
  s->h = h;
  s->outW = outW;
  s->outH = outH;
  s->fmt = dxgiFmt;
  s->samples = normSamples;
  s->pid = ownerPid;
  s->appPid = appPid;
  s->id = ++slotIdSeq_;
  s->sr = sr;
  s->once = once;
  s->lastUsedSeq = useSeq_;

  DXGI_FORMAT tless = typelessFor((DXGI_FORMAT)dxgiFmt);
  DXGI_FORMAT viewFmt = unormViewFor((DXGI_FORMAT)dxgiFmt);
  // 2026-12-03: ring and blend textures are shared with an NT handle so the D3D12 stage can open them
  // (d3d12_blend); a texture that cannot be shared is created plain (the D3D12 path then falls back to D3D11)
  auto createShared = [&](D3D11_TEXTURE2D_DESC td, ComPtr<ID3D11Texture2D>& tex, HANDLE& nt) {
    td.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    ComPtr<IDXGIResource1> r1;
    if (SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &tex)) && SUCCEEDED(tex.As(&r1)) &&
        SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt)))
      return true;
    IpcHub::instance().log("D3D11Bridge: shared texture %ux%u fmt=%u failed, creating it unshared", td.Width, td.Height, (unsigned)td.Format);
    nt = nullptr;
    tex.Reset();
    td.MiscFlags = 0;
    return SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &tex));
  };

  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < SizeSlot::kRings; p++) {
      D3D11_TEXTURE2D_DESC td{};
      td.Width = w;
      td.Height = h;
      td.MipLevels = 1;
      td.ArraySize = 1;
      td.Format = tless;
      td.SampleDesc.Count = 1;
      td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      if (!createShared(td, s->ringTex[e][p], s->ringNt[e][p])) return false;

      D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
      sd.Format = viewFmt;
      sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
      sd.Texture2D.MipLevels = 1;
      if (FAILED(dev_->CreateShaderResourceView(s->ringTex[e][p].Get(), &sd, &s->ringSrv[e][p]))) return false;
    }

    D3D11_TEXTURE2D_DESC td{};
    td.Width = outW;
    td.Height = outH;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = tless;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    if (!createShared(td, s->blendTex[e], s->blendNt[e])) return false;

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = viewFmt;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    if (FAILED(dev_->CreateUnorderedAccessView(s->blendTex[e].Get(), &ud, &s->blendUav[e]))) return false;
    // warp target (fg: the previous frame rotated to the current pose; not shared, ring resolution)
    td.Width = w;
    td.Height = h;
    td.MiscFlags = 0;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &s->warpTex[e]))) return false;
    if (FAILED(dev_->CreateUnorderedAccessView(s->warpTex[e].Get(), &ud, &s->warpUav[e]))) return false;
    if (once) {
      td.Width = outW;
      td.Height = outH;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      for (int p = 0; p < SizeSlot::kRings; p++)
        if (!createShared(td, s->realTex[e][p], s->realNt[e][p])) return false;
    } else if (sr) {  // fg + sr: FG output at the ring's size, read by SR (only D3D12 touches it)
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      if (!createShared(td, s->midTex[e], s->midNt[e])) return false;
    }
  }

  vr::IVRDriverDirectModeComponent::SwapTextureSetDesc_t desc{};
  desc.nWidth = outW;
  desc.nHeight = outH;
  desc.nFormat = dxgiFmt;
  desc.nSampleCount = normSamples;

  for (int e = 0; e < 2; e++) {
    memset(&s->outSwap[e], 0, sizeof(s->outSwap[e]));
    real->CreateSwapTextureSet(ownerPid ? ownerPid : GetCurrentProcessId(), &desc, &s->outSwap[e]);
    IpcHub::instance().log("D3D11Bridge: Created cached SwapSet[%d] slot#%zu %ux%u (in %ux%u) fmt=%u owner=%u flags=0x%x handles=[0x%llx,0x%llx,0x%llx]",
                           e, slots_.size(), outW, outH, w, h, dxgiFmt, ownerPid ? ownerPid : (uint32_t)GetCurrentProcessId(),
                           s->outSwap[e].unTextureFlags,
                           (unsigned long long)s->outSwap[e].rSharedTextureHandles[0],
                           (unsigned long long)s->outSwap[e].rSharedTextureHandles[1],
                           (unsigned long long)s->outSwap[e].rSharedTextureHandles[2]);
    bool ok = s->outSwap[e].rSharedTextureHandles[0] != 0;
    for (int i = 0; ok && i < 3; i++) {
      s->outOpened[e][i] = getOrOpen(s->outSwap[e].rSharedTextureHandles[i], s->outSwap[e].unTextureFlags);
      ok = s->outOpened[e][i] != nullptr;
    }
    if (!ok) {
      // 2026-12-16: the sets made so far go back (they were left in the compositor, and the caller retries every
      // frame: one more output set per eye and frame for as long as the open failed)
      IpcHub::instance().log("D3D11Bridge: output swap set %d for %ux%u unusable, slot not made", e, outW, outH);
      for (int k = 0; k <= e; k++) {
        if (s->outSwap[k].rSharedTextureHandles[0]) real->DestroySwapTextureSet(s->outSwap[k].rSharedTextureHandles[0]);
        for (int i = 0; i < 3; i++)
          if (s->outSwap[k].rSharedTextureHandles[i]) cache_.erase(s->outSwap[k].rSharedTextureHandles[i]);
      }
      return false;
    }
  }
  s->hasOutSwap = true;
  curSlot_ = s.get();
  slots_.push_back(std::move(s));
  return true;
}

vr::SharedTextureHandle_t D3D11Bridge::prepareOwnSync() {
  if (!ready_) return 0;
  // Find an element of the ring that the real driver is not holding right now. A newly created keyed mutex starts
  // released at key 0; after the real driver's Present it is released at key 0 or key 1 depending on the driver,
  // so accept either and bring it back to key 0 (timeout 0: S_OK only, WAIT_TIMEOUT is a success code too).
  for (int pass = 0; pass < 2; pass++) {
    for (int n = 0; n < kOwnSyncCount; n++) {
      const int i = (ownSyncNext_ + n) % kOwnSyncCount;
      if (!ownSyncTex_[i]) {
        // Same shape as the compositor's syncTexture (1x1 R8G8B8A8_TYPELESS, keyed mutex, legacy shared handle)
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 1;
        td.Height = 1;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX;
        ComPtr<IDXGIResource> res;
        HANDLE h = nullptr;
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &ownSyncTex_[i])) ||
            FAILED(ownSyncTex_[i].As(&ownSyncKm_[i])) || FAILED(ownSyncTex_[i].As(&res)) ||
            FAILED(res->GetSharedHandle(&h)) || !h) {
          IpcHub::instance().log("D3D11Bridge: own sync texture creation failed (slot %d)", i);
          ownSyncKm_[i].Reset();
          ownSyncTex_[i].Reset();
          ownSyncHandle_[i] = 0;
          continue;
        }
        ownSyncHandle_[i] = (vr::SharedTextureHandle_t)h;
        if (i == 0) IpcHub::instance().log("D3D11Bridge: own sync ring %d x 1x1 created (first 0x%llx)", kOwnSyncCount, (unsigned long long)h);
      }
      for (UINT64 key : {0ull, 1ull}) {
        // pass 0 tries without waiting (never blocks the Present thread); pass 1 is a rare last resort before
        // the caller falls back to the compositor's syncTexture, so allow a short 5 ms wait per element.
        if (ownSyncKm_[i]->AcquireSync(key, pass == 0 ? 0u : 5u) == S_OK) {
          ownSyncKm_[i]->ReleaseSync(0);
          ctx_->Flush();
          ownSyncNext_ = (i + 1) % kOwnSyncCount;
          return ownSyncHandle_[i];
        }
      }
    }
  }
  ownSyncFailures_++;
  if (ownSyncFailures_ <= 5 || ownSyncFailures_ % 100 == 0)
    IpcHub::instance().log("D3D11Bridge: own sync ring exhausted (%llu times total)",
                           (unsigned long long)ownSyncFailures_);
  return 0;
}

bool D3D11Bridge::ingestEyePair(vr::SharedTextureHandle_t leftHandle, vr::SharedTextureHandle_t rightHandle, uint32_t flags,
                                vr::SharedTextureHandle_t syncTex) {
  if (!ready_ || !curSlot_ || !curSlot_->hasOutSwap) return false;
  curSlot_->realOk[curSlot_->parity] = false;
  const double cpu0 = qpcMs();
  profBegin();
  OpenedTex* syncObj = syncTex ? getOrOpen(syncTex, 0) : nullptr;
  bool syncLocked = false;
  if (syncObj && syncObj->km) {
    // 2026-12-07: only S_OK means acquired. WAIT_TIMEOUT (0x102) is a success code too, and it was taken for an
    // acquire: the eye textures were then read unsynchronized and, with holdSync, Present #1 was not gated by our GPU
    // work, so VD showed the old content of the output texture (a frame from the past). It happens under GPU load,
    // mostly while a 2nd (vrcompositor) layer is up (12/07 log: ReleaseSync 0x887a0001 bursts, pre = 5 ms). Now the
    // frame is not processed (the caller passes it through, the real driver waits for the sync itself) and the ring
    // no longer holds the previous frame.
    HRESULT hr = syncObj->km->AcquireSync(0, kSyncWaitMs);
    if (hr == S_OK) {
      syncLocked = true;
    } else {
      syncTimeouts_++;
      if (syncTimeouts_ <= 5) {
        IpcHub::instance().log("D3D11Bridge: ingestEyePair syncTex 0x%llx AcquireSync -> 0x%08lx, frame passed through",
                               (unsigned long long)syncTex, (unsigned long)hr);
      }
      curSlot_->hasPrev = false;
      return false;
    }
  }

  vr::SharedTextureHandle_t hs[2] = {leftHandle, rightHandle};
  if (profCur_) ctx_->End(profCur_->ts[0].Get());
  for (int e = 0; e < 2; e++) {
    OpenedTex* src = getOrOpen(hs[e], flags);
    if (!src) {
      if (syncLocked) {
        syncObj->km->ReleaseSync(0);
        ctx_->Flush();
      }
      return false;
    }
    bool locked = false;
    if (src->km) {
      if (src->km->AcquireSync(0, kSyncWaitMs) != S_OK) {  // WAIT_TIMEOUT is not an acquire
        if (syncLocked) {
          syncObj->km->ReleaseSync(0);
          ctx_->Flush();
        }
        curSlot_->hasPrev = false;  // the left eye may have been copied already
        return false;
      }
      locked = true;
    }
    if (cropOn_) {
      const D3D11_BOX box{cropX_[e], cropY_[e], 0, cropX_[e] + curSlot_->w, cropY_[e] + curSlot_->h, 1};
      ctx_->CopySubresourceRegion(curSlot_->ringTex[e][curSlot_->parity].Get(), 0, 0, 0, 0, src->tex.Get(), 0, &box);
    } else {
      ctx_->CopyResource(curSlot_->ringTex[e][curSlot_->parity].Get(), src->tex.Get());
    }
    if (locked) src->km->ReleaseSync(0);
  }
  if (profCur_) ctx_->End(profCur_->ts[1].Get());
  if (ingestNoWait_) ctx_->Flush();
  else waitGpu();
  if (syncLocked) {
    HRESULT hr = syncObj->km->ReleaseSync(0);
    if (FAILED(hr)) {
      syncKmFailures_++;
      if (syncKmFailures_ <= 5) {
        IpcHub::instance().log("D3D11Bridge: ingestEyePair syncTex 0x%llx ReleaseSync failed 0x%08lx",
                               (unsigned long long)syncTex, (unsigned long)hr);
      }
    }
    ctx_->Flush();
  }
  if (profCur_) profCur_->cpuIn = qpcMs() - cpu0;
  return true;
}

bool D3D11Bridge::copyRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]) {
  if (!ready_ || !curSlot_ || !curSlot_->hasOutSwap || !real) return false;
  if (curSlot_->sr) return upscaleRingToOutput(real, outHandles);
  lastWasSr_ = false;
  const int p = curSlot_->parity;
  ID3D11Texture2D* src[2] = {curSlot_->ringTex[0][p].Get(), curSlot_->ringTex[1][p].Get()};
  if (!copyToOutput(real, src, outHandles)) return false;
  if (snapshotPending_) saveSnapshotPair(src[0], src[0], "pass");
  curSlot_->hasPrev = true;
  return true;
}

bool D3D11Bridge::copyToOutput(vr::IVRDriverDirectModeComponent* real, ID3D11Texture2D* const src[2],
                               vr::SharedTextureHandle_t outHandles[2]) {
  vr::SharedTextureHandle_t baseHandles[2] = {
      curSlot_->outSwap[0].rSharedTextureHandles[0],
      curSlot_->outSwap[1].rSharedTextureHandles[0],
  };
  uint32_t idx[2] = {0, 0};
  real->GetNextSwapTextureSetIndex(baseHandles, &idx);
  for (int e = 0; e < 2; e++) {
    uint32_t slot = idx[e] % 3;
    OpenedTex* dst = curSlot_->outOpened[e][slot];
    if (!dst) return false;
    bool locked = false;
    if (dst->km) {
      if (dst->km->AcquireSync(0, kSyncWaitMs) != S_OK) return false;  // WAIT_TIMEOUT is not an acquire
      locked = true;
    }
    ctx_->CopyResource(dst->tex.Get(), src[e]);
    if (outputTap_ && e == 0) outputTap_(dst->tex.Get(), slot);  // the app's picture alone
    const bool drawn = overlays_.empty() || drawOverlays(e, dst);
    if (locked) dst->km->ReleaseSync(0);
    if (!drawn) return false;
    outHandles[e] = curSlot_->outSwap[e].rSharedTextureHandles[slot];
  }
  if (outputTap_) outputTap_(nullptr, 0);
  if (outputNoWait_) ctx_->Flush();
  else waitGpu();
  return true;
}

bool D3D11Bridge::blendRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]) {
  if (!ready_ || !curSlot_ || !curSlot_->hasOutSwap || !curSlot_->hasPrev || !real) return false;
  profAbort();  // doubled frames are not in the SR I/O profile
  lastWasFg_ = false;
  lastWasSr_ = false;  // 2026-12-26: reset here too; set below when FG+SR actually queued SR (was stale from prev frame)
  // fg + sr (2x slot): only FG -> SR on D3D12; no D3D11 stand-in (its blend has the ring's size). Checked before the
  // warp so that nothing is touched when the frame is not generated.
  const bool upscaled = curSlot_->sr;
  // fg (2026-12-06): no D3D11 50/50 blend in place of FG either (it is a double image). While the engine loads,
  // first or again after an eye size change, the frame is not doubled.
  const bool fg = gen_ == Gen::Fg;
  if (upscaled || fg) {
    if (!fg || !ensureD3D12Target() || !curSlot_->t12) return false;
    stage12_.startFg(fgCap_, fgRule_, fgBackend_);
    if (upscaled && !stage12_.srStarted() && !srDir_.empty()) stage12_.startSr(srDir_);
    if (!stage12_.fgReady() || (upscaled && !stage12_.srReady())) return false;
    if (curSlot_->once) {
      if (!curSlot_->realOk[curSlot_->parity ^ 1]) return false;  // the previous frame went out without SR
      stage12_.setOncePrev(warp_.prevUv, warp_.on);
    }
  }

  // fg (2026-12-03): the previous frame is rotated to the current frame's pose in place before generation, so the
  // generator sees no head rotation between its two inputs (ordered before the D3D12 work by the fence signal)
  if (warp_.on) {
    ID3D11ShaderResourceView* srvs[2] = {curSlot_->ringSrv[0][curSlot_->parity ^ 1].Get(), curSlot_->ringSrv[1][curSlot_->parity ^ 1].Get()};
    ID3D11ShaderResourceView* cur[2] = {curSlot_->ringSrv[0][curSlot_->parity].Get(), curSlot_->ringSrv[1][curSlot_->parity].Get()};
    runWarp(warp_, srvs, cur);
    for (int e = 0; e < 2; e++) ctx_->CopyResource(curSlot_->ringTex[e][curSlot_->parity ^ 1].Get(), curSlot_->warpTex[e].Get());
    warp_.on = false;  // prevent double-warping if blendRingToOutput is called multiple times (3x/4x) for the same frame
  }

  if (gen_ != Gen::D3D11Blend && blendOnD3D12()) {
    d3d12Blends_++;
    lastWasFg_ = gen_ == Gen::Fg;
    lastWasSr_ = stage12_.lastSubmittedSr();
  } else if (upscaled || gen_ == Gen::Fg) {
    d3d12Fallbacks_++;
    return false;
  } else {
    if (gen_ != Gen::D3D11Blend) d3d12Fallbacks_++;
    BlendCB cb{curSlot_->w, curSlot_->h, 0, 0};
    ctx_->UpdateSubresource(cbBlend_.Get(), 0, nullptr, &cb, 0, 0);
    ctx_->CSSetShader(csBlend_.Get(), nullptr, 0);
    ID3D11Buffer* cbs[1] = {cbBlend_.Get()};
    ctx_->CSSetConstantBuffers(0, 1, cbs);

    for (int e = 0; e < 2; e++) {
      ID3D11ShaderResourceView* srvs[2] = {curSlot_->ringSrv[e][0].Get(), curSlot_->ringSrv[e][1].Get()};
      ID3D11UnorderedAccessView* uavs[1] = {curSlot_->blendUav[e].Get()};
      ctx_->CSSetShaderResources(0, 2, srvs);
      ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
      ctx_->Dispatch((curSlot_->w + 7) / 8, (curSlot_->h + 7) / 8, 1);
    }
    ID3D11ShaderResourceView* nullSrv[2] = {nullptr, nullptr};
    ID3D11UnorderedAccessView* nullUav[1] = {nullptr};
    ctx_->CSSetShaderResources(0, 2, nullSrv);
    ctx_->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
  }

  if (!copyBlendToOutput(real, outHandles)) return false;
  if (snapshotPending_) {
    saveSnapshotPair(curSlot_->ringTex[0][curSlot_->parity].Get(), curSlot_->blendTex[0].Get(),
                     lastWasFg_ ? "fg" : "blend");
  }
  return true;
}

bool D3D11Bridge::upscaleRingToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]) {
  if (!ready_ || !curSlot_ || !curSlot_->hasOutSwap || !real) return false;
  lastWasSr_ = false;
  SizeSlot* s = curSlot_;
  bool& realOk = s->realOk[s->parity];  // sr_once: SR ran for this frame already, with the generated one
  bool ranD12 = realOk;
  lastWasSr_ = realOk;
  if (!ranD12 && ensureD3D12Target() && s->t12) {  // any scale (Disp), or 2x then resampled down
    if (!stage12_.srStarted() && !srDir_.empty()) stage12_.startSr(srDir_);
    if (stage12_.srReady()) {
      stage12_.setSrMotion(srMotion_.m, srMotion_.reset, srMotion_.jx, srMotion_.jy, srMotion_.rcas);
      const uint64_t v1 = stage12_.nextValue(), v2 = stage12_.nextValue();
      const double cpu1 = qpcMs();
      if (SUCCEEDED(ctx4_->Signal(stage12_.fence11(), v1))) {
        ctx_->Flush();
        if (stage12_.upscaleRing(*s->t12, s->parity, v1, v2) && SUCCEEDED(ctx4_->Wait(stage12_.fence11(), v2))) {
          d3d12Blends_++;
          lastWasSr_ = stage12_.lastSubmittedSr();
          ranD12 = true;
          realOk = s->once;
          if (profCur_) {
            ctx_->End(profCur_->ts[2].Get());
            profCur_->v2 = v2;
            profCur_->cpuSr = qpcMs() - cpu1;
          }
        }
      }
    }
  }
  if (!ranD12) {
    profAbort();
    d3d12Fallbacks_++;
    BlendCB cb{s->outW, s->outH, 0, 0};
    ctx_->UpdateSubresource(cbBlend_.Get(), 0, nullptr, &cb, 0, 0);
    ctx_->CSSetShader(csUpscale2x_.Get(), nullptr, 0);
    ID3D11Buffer* cbs[1] = {cbBlend_.Get()};
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ID3D11SamplerState* ss[1] = {sampLinear_.Get()};
    ctx_->CSSetSamplers(0, 1, ss);
    for (int e = 0; e < 2; e++) {
      ID3D11ShaderResourceView* srvs[1] = {s->ringSrv[e][s->parity].Get()};
      ID3D11UnorderedAccessView* uavs[1] = {s->blendUav[e].Get()};
      ctx_->CSSetShaderResources(0, 1, srvs);
      ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
      ctx_->Dispatch((s->outW + 7) / 8, (s->outH + 7) / 8, 1);
    }
    ID3D11ShaderResourceView* nullSrv[1] = {nullptr};
    ID3D11UnorderedAccessView* nullUav[1] = {nullptr};
    ctx_->CSSetShaderResources(0, 1, nullSrv);
    ctx_->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
  }
  const double cpu2 = qpcMs();
  ID3D11Texture2D* src[2];
  for (int e = 0; e < 2; e++) src[e] = realOk ? s->realTex[e][s->parity].Get() : s->blendTex[e].Get();
  if (!copyToOutput(real, src, outHandles)) {
    profAbort();
    return false;
  }
  if (snapshotPending_) {
    saveSnapshotPair(s->ringTex[0][s->parity].Get(), src[0], "sr");
  }
  if (profCur_) {
    ctx_->End(profCur_->ts[3].Get());
    ctx_->End(profCur_->disj.Get());
    profCur_->cpuOut = qpcMs() - cpu2;
    profCur_->state = 2;
    profCur_ = nullptr;
  }
  curSlot_->hasPrev = true;
  return true;
}

void D3D11Bridge::profBegin() {
  profAbort();
  if (!profOk_) return;
  profPoll();
  if (!curSlot_ || !curSlot_->sr) return;  // only SR slots
  ProfRec& r = prof_[profIdx_];
  profIdx_ = (profIdx_ + 1) % kProf;
  if (r.state == 2) srIo_.lost++;  // still not on the GPU kProf frames later
  r.state = 1;
  r.v2 = 0;
  r.cpuIn = r.cpuSr = r.cpuOut = 0.0;
  ctx_->Begin(r.disj.Get());
  profCur_ = &r;
}

void D3D11Bridge::profAbort() {
  if (!profCur_) return;
  ctx_->End(profCur_->disj.Get());  // a Begin needs its End; the results are never read
  profCur_->state = 0;
  profCur_ = nullptr;
}

void D3D11Bridge::profPoll() {
  if (!profOk_) return;
  // oldest first, so that a pending D3D12 result does not hold back the ones after it for long
  for (int k = 0; k < kProf; k++) {
    ProfRec& r = prof_[(profIdx_ + k) % kProf];
    if (r.state != 2) continue;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
    if (ctx_->GetData(r.disj.Get(), &dj, sizeof dj, D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
    UINT64 t[4] = {};
    bool all = true;
    for (int i = 0; i < 4 && all; i++)
      all = ctx_->GetData(r.ts[i].Get(), &t[i], sizeof t[i], D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK;
    if (!all) continue;
    double d12 = 0.0, wait12 = 0.0, down = 0.0;
    const int got = stage12State_ == 2 ? stage12_.srPassTimes(r.v2, d12, wait12, &down) : -1;
    if (got == 0) continue;  // D3D12 timestamps not resolved yet: next poll
    r.state = 0;
    if (dj.Disjoint || !dj.Frequency || t[1] < t[0] || t[2] < t[1] || t[3] < t[2]) {
      srIo_.lost++;
      continue;
    }
    const double f = 1000.0 / (double)dj.Frequency;
    const double xfer = (double)(t[2] - t[1]) * f;
    srIo_.frames++;
    srIo_.in.add((double)(t[1] - t[0]) * f);
    srIo_.xfer.add(xfer);
    srIo_.out.add((double)(t[3] - t[2]) * f);
    const double total = (double)(t[3] - t[0]) * f;
    srIo_.total.add(total);
    lastSrMs_ = (lastSrMs_ > 0.0) ? (lastSrMs_ * 0.8 + total * 0.2) : total;
    srIo_.cpuIn.add(r.cpuIn);
    srIo_.cpuSr.add(r.cpuSr);
    srIo_.cpuOut.add(r.cpuOut);
    if (got == 1) {
      srIo_.d12.add(d12);
      srIo_.down.add(down);
      srIo_.hand.add(xfer - d12);
      srIo_.wait12.add(wait12);
    }
  }
}

bool D3D11Bridge::copyBlendToOutput(vr::IVRDriverDirectModeComponent* real, vr::SharedTextureHandle_t outHandles[2]) {
  ID3D11Texture2D* src[2] = {curSlot_->blendTex[0].Get(), curSlot_->blendTex[1].Get()};
  return copyToOutput(real, src, outHandles);
}

// 2026-12-16: the hidden area mesh (triangles in the eye's 0..1 UV, v down) as a quarter-resolution R8 mask per eye of
// the slot. The UV is the viewport's, i.e. the ring's (with a crop the app draws the whole view into the bounds).
void D3D11Bridge::buildHamMask(SizeSlot* s) {
  s->hamBuilt = hamSeq_;
  const uint32_t mw = (s->w + 3) / 4, mh = (s->h + 3) / 4;
  for (int e = 0; e < 2; e++) {
    s->hamSrv[e].Reset();
    s->hamTex[e].Reset();
    s->fill[e] = SizeSlot::Fill{};
    const auto& t = ham_[e];
    if (t.size() < 3) continue;
    std::vector<uint8_t> m((size_t)mw * mh, 0);
    size_t hidden = 0;
    for (size_t i = 0; i + 2 < t.size(); i += 3) {
      const float ax = t[i].v[0] * mw, ay = t[i].v[1] * mh, bx = t[i + 1].v[0] * mw, by = t[i + 1].v[1] * mh;
      const float cx = t[i + 2].v[0] * mw, cy = t[i + 2].v[1] * mh;
      const int x0 = std::max(0, (int)std::floor(std::min({ax, bx, cx}))), x1 = std::min((int)mw - 1, (int)std::ceil(std::max({ax, bx, cx})));
      const int y0 = std::max(0, (int)std::floor(std::min({ay, by, cy}))), y1 = std::min((int)mh - 1, (int)std::ceil(std::max({ay, by, cy})));
      const float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      if (std::fabs(area) < 1e-9f) continue;
      for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++) {
          const float px = x + 0.5f, py = y + 0.5f;
          const float w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
          const float w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
          const float w2 = 1.0f - w0 - w1;
          if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f && !m[(size_t)y * mw + x]) {
            m[(size_t)y * mw + x] = 255;
            hidden++;
          }
        }
    }
    D3D11_TEXTURE2D_DESC td{};
    td.Width = mw;
    td.Height = mh;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA sd{m.data(), mw, 0};
    if (FAILED(dev_->CreateTexture2D(&td, &sd, &s->hamTex[e])) ||
        FAILED(dev_->CreateShaderResourceView(s->hamTex[e].Get(), nullptr, &s->hamSrv[e]))) {
      s->hamTex[e].Reset();
      s->hamSrv[e].Reset();
      continue;
    }
    IpcHub::instance().log("D3D11Bridge: hidden area mask eye %d for %ux%u: %zu triangles, %.1f%% hidden", e, s->w, s->h,
                           t.size() / 3, 100.0 * (double)hidden / ((double)mw * mh));
    if (hidden && edgeFill_) buildFill(s, e, m, mw, mh);
  }
}

bool D3D11Bridge::createFillResources() {
  if (fillState_) return fillState_ == 1;
  fillState_ = 2;
  const std::string c = kFillCommonHLSL;
  if (!compileComputeShader(dev_.Get(), (c + kFillStripHLSL).c_str(), "af_fill_strip.hlsl", csFillStrip_) ||
      !compileComputeShader(dev_.Get(), (c + kFillCheckHLSL).c_str(), "af_fill_check.hlsl", csFillCheck_) ||
      !compileComputeShader(dev_.Get(), (c + kFillHLSL).c_str(), "af_fill.hlsl", csFill_))
    return false;
  D3D11_BUFFER_DESC bd{sizeof(FillCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
  sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  sd.MaxLOD = D3D11_FLOAT32_MAX;
  if (FAILED(dev_->CreateBuffer(&bd, nullptr, &cbFill_)) || FAILED(dev_->CreateSamplerState(&sd, &sampAround_))) return false;
  fillState_ = 1;
  return true;
}

// What fillHidden needs for one eye of a slot, from the mesh and its mask m (mw x mh, a quarter of the size).
void D3D11Bridge::buildFill(SizeSlot* s, int e, const std::vector<uint8_t>& m, uint32_t mw, uint32_t mh) {
  if (!createFillResources()) return;
  const auto& t = ham_[e];
  const float w = (float)s->w, h = (float)s->h, cx = 0.5f * w, cy = 0.5f * h;
  if (m[(size_t)(mh / 2) * mw + mw / 2]) return;  // the middle hidden: not a mesh of the usual kind
  // from the middle outwards, where the first triangle starts
  std::vector<float> edge((size_t)kFillAngles * 2);
  for (uint32_t i = 0; i < kFillAngles; i++) {
    const float a = (i + 0.5f) / kFillAngles * 6.2831853f, dx = cosf(a), dy = sinf(a);
    const float rim = std::min(cx / std::max(std::fabs(dx), 1e-6f), cy / std::max(std::fabs(dy), 1e-6f));
    float r = 1e9f;
    for (size_t k = 0; k < t.size() / 3 * 3; k++) {
      const auto &p = t[k], &q = t[k % 3 == 2 ? k - 2 : k + 1];
      const float px = p.v[0] * w - cx, py = p.v[1] * h - cy, ex = (q.v[0] - p.v[0]) * w, ey = (q.v[1] - p.v[1]) * h;
      const float den = dx * ey - dy * ex;
      if (std::fabs(den) < 1e-9f) continue;
      const float d = (px * ey - py * ex) / den, along = (px * dy - py * dx) / den;
      if (d > 0.0f && along >= 0.0f && along <= 1.0f) r = std::min(r, d);
    }
    edge[2 * i] = r < rim ? r : 2.0f * rim;
    edge[2 * i + 1] = std::min(r, rim);
  }
  std::vector<vr::HmdVector2_t> in;  // hidden for sure
  for (uint32_t y = 0; y < mh; y++)
    for (uint32_t x = 0; x < mw; x++) {
      if (!m[(size_t)y * mw + x]) continue;
      const float px = (x + 0.5f) / mw * w - cx, py = (y + 0.5f) / mh * h - cy;
      float a = atan2f(py, px) / 6.2831853f;
      a -= std::floor(a);
      if (sqrtf(px * px + py * py) > edge[2 * std::min((uint32_t)(a * kFillAngles), kFillAngles - 1)] + 12.0f)
        in.push_back(vr::HmdVector2_t{{(x + 0.5f) / mw, (y + 0.5f) / mh}});
    }
  if (in.size() < kFillPoints) return;
  std::vector<vr::HmdVector2_t> pts(kFillPoints);
  for (uint32_t i = 0; i < kFillPoints; i++) pts[i] = in[in.size() * (2 * i + 1) / (2 * kFillPoints)];
  // the parts of the picture that are worked on: per band, from the left rim to the last hidden pixel, and from the right
  SizeSlot::Fill f;
  std::vector<uint32_t> tiles;
  for (uint32_t y = 0; y < s->h; y += kFillBand) {
    uint32_t left = 0, right = mw;
    const uint32_t y1 = std::min(y + kFillBand, s->h);
    // one row of the mask more on both sides, and 8 px more across: the pixels right before the edge are replaced too
    for (uint32_t my = y / 4 ? y / 4 - 1 : 0; my < std::min((y1 + 3) / 4 + 1, mh); my++)
      for (uint32_t x = 0; x < mw; x++) {
        if (!m[(size_t)my * mw + x]) continue;
        if (x < mw / 2) left = std::max(left, x + 1);
        else right = std::min(right, x);
      }
    auto add = [&](uint32_t x0, uint32_t x1) {
      x0 = x0 / kFillTile * kFillTile, x1 = std::min((x1 + kFillTile - 1) / kFillTile * kFillTile, s->w);
      if (x1 <= x0) return;
      f.boxes.push_back(D3D11_BOX{x0, y, 0, x1, y1, 1});
      for (uint32_t ty = y; ty < y1; ty += kFillTile)
        for (uint32_t tx = x0; tx < x1; tx += kFillTile) tiles.push_back(tx), tiles.push_back(ty);
    };
    const uint32_t xl = left ? left * 4 + 8 : 0, xr = right < mw ? right * 4 - 8 : s->w;
    if (xl + kFillTile * 2 >= xr) add(0, s->w);
    else add(0, xl), add(xr, s->w);
  }
  f.tiles = (uint32_t)(tiles.size() / 2);

  auto structured = [&](const void* data, uint32_t stride, uint32_t n, UINT bind, ComPtr<ID3D11Buffer>& b) {
    D3D11_BUFFER_DESC bd{stride * n, D3D11_USAGE_DEFAULT, bind, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, stride};
    D3D11_SUBRESOURCE_DATA sd{data, 0, 0};
    return SUCCEEDED(dev_->CreateBuffer(&bd, &sd, &b));
  };
  ComPtr<ID3D11Buffer> ptB, tileB;
  const float zero[4] = {};
  D3D11_TEXTURE2D_DESC td{kFillAngles, 1, 1, 1, DXGI_FORMAT_R32G32_FLOAT, {1, 0}, D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0};
  D3D11_SUBRESOURCE_DATA sd{edge.data(), kFillAngles * 8, 0};
  ComPtr<ID3D11Texture2D> edgeT, strip;
  D3D11_BUFFER_DESC rb{16, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
  f.ok = structured(pts.data(), 8, kFillPoints, D3D11_BIND_SHADER_RESOURCE, ptB) &&
         structured(tiles.data(), 8, f.tiles, D3D11_BIND_SHADER_RESOURCE, tileB) &&
         structured(zero, 16, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, f.state) &&
         SUCCEEDED(dev_->CreateShaderResourceView(ptB.Get(), nullptr, &f.ptSrv)) &&
         SUCCEEDED(dev_->CreateShaderResourceView(tileB.Get(), nullptr, &f.tileSrv)) &&
         SUCCEEDED(dev_->CreateShaderResourceView(f.state.Get(), nullptr, &f.stateSrv)) &&
         SUCCEEDED(dev_->CreateUnorderedAccessView(f.state.Get(), nullptr, &f.stateUav)) &&
         SUCCEEDED(dev_->CreateBuffer(&rb, nullptr, &f.readback)) && SUCCEEDED(dev_->CreateTexture2D(&td, &sd, &edgeT)) &&
         SUCCEEDED(dev_->CreateShaderResourceView(edgeT.Get(), nullptr, &f.edgeSrv));
  td.MipLevels = kFillMips;
  td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
  f.ok = f.ok && SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &strip)) &&
         SUCCEEDED(dev_->CreateShaderResourceView(strip.Get(), nullptr, &f.stripSrv));
  for (uint32_t l = 0; l < kFillMips && f.ok; l++) {
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = td.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    ud.Texture2D.MipSlice = l;
    f.ok = SUCCEEDED(dev_->CreateUnorderedAccessView(strip.Get(), &ud, &f.stripUav[l]));
  }
  if (!f.ok) IpcHub::instance().log("edge fill eye %d: no resources, off", e);
  s->fill[e] = std::move(f);
}

void D3D11Bridge::fillHidden() {
  if (!edgeFill_ || !ready_ || !curSlot_ || ham_[0].empty()) return;
  SizeSlot* s = curSlot_;
  if (s->hamBuilt != hamSeq_) buildHamMask(s);
  if (!s->fill[0].ok && !s->fill[1].ok) return;
  const FillCB cb{(float)s->w, (float)s->h, (float)kFillAngles, (float)kFillPoints};
  ctx_->UpdateSubresource(cbFill_.Get(), 0, nullptr, &cb, 0, 0);
  ID3D11Buffer* cbs[1] = {cbFill_.Get()};
  ctx_->CSSetConstantBuffers(0, 1, cbs);
  ID3D11SamplerState* ss[2] = {sampLinear_.Get(), sampAround_.Get()};
  ctx_->CSSetSamplers(0, 2, ss);
  // step by step for both eyes: each step waits for the one before it, the eyes do not wait for each other
  for (int step = 0; step < 3; step++) {
    ctx_->CSSetShader(step == 0 ? csFillStrip_.Get() : step == 1 ? csFillCheck_.Get() : csFill_.Get(), nullptr, 0);
    for (int e = 0; e < 2; e++) {
      SizeSlot::Fill& f = s->fill[e];
      if (!f.ok) continue;
      ID3D11ShaderResourceView* in[6] = {s->ringSrv[e][s->parity].Get()};
      ID3D11UnorderedAccessView* out[kFillMips] = {};
      UINT groups = 1;
      if (step == 0) {
        in[1] = f.edgeSrv.Get();
        for (uint32_t l = 0; l < kFillMips; l++) out[l] = f.stripUav[l].Get();
        groups = kFillAngles / 64;
      } else if (step == 1) {
        in[1] = f.stripSrv.Get(), in[2] = f.ptSrv.Get();
        out[0] = f.stateUav.Get();
      } else {  // by way of the warp's texture: the ring's are shared with D3D12 / Vulkan and keep their read-only binding
        in[1] = f.edgeSrv.Get(), in[2] = f.stripSrv.Get(), in[3] = s->hamSrv[e].Get(), in[4] = f.tileSrv.Get(), in[5] = f.stateSrv.Get();
        out[0] = s->warpUav[e].Get();
        groups = f.tiles;
      }
      ctx_->CSSetUnorderedAccessViews(0, kFillMips, out, nullptr);
      ctx_->CSSetShaderResources(0, 6, in);
      ctx_->Dispatch(groups, 1, 1);
      ID3D11ShaderResourceView* noSrv[6] = {};
      ID3D11UnorderedAccessView* noUav[kFillMips] = {};
      ctx_->CSSetShaderResources(0, 6, noSrv);
      ctx_->CSSetUnorderedAccessViews(0, kFillMips, noUav, nullptr);
    }
  }
  for (int e = 0; e < 2; e++) {
    SizeSlot::Fill& f = s->fill[e];
    if (!f.ok) continue;
    for (const D3D11_BOX& b : f.boxes)
      ctx_->CopySubresourceRegion(s->ringTex[e][s->parity].Get(), 0, b.left, b.top, 0, s->warpTex[e].Get(), 0, &b);

    // once a second: has the check changed its mind?
    const double now = qpcMs();
    if (f.reading) {
      D3D11_MAPPED_SUBRESOURCE mp{};
      if (ctx_->Map(f.readback.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mp) == S_OK) {
        float v[4];
        memcpy(v, mp.pData, sizeof v);
        ctx_->Unmap(f.readback.Get(), 0);
        f.reading = false;
        const int on = v[0] > 0.5f;
        if (on != f.shown && fillLogs_++ < 100)
          IpcHub::instance().log("edge fill eye %d %ux%u: %s (%.0f%% of the hidden area is black, brightness %.3f there, %.3f at the edge)",
                                 e, s->w, s->h, on ? "on" : "OFF", 100.0f * v[1], v[2], v[3]);
        f.shown = on;
      }
    } else if (now - f.readMs > 1000.0) {
      f.readMs = now;
      f.reading = true;
      ctx_->CopyResource(f.readback.Get(), f.state.Get());
    }
  }
}

// Rotation-only reprojection (kWarpHLSL) of src[e] into curSlot_->warpTex[e]; cur[e] fills what src has nothing for.
void D3D11Bridge::runWarp(const Warp& w, ID3D11ShaderResourceView* const src[2], ID3D11ShaderResourceView* const cur[2]) {
  if (curSlot_->hamBuilt != hamSeq_) buildHamMask(curSlot_);
  ctx_->CSSetShader(csWarp_.Get(), nullptr, 0);
  ID3D11Buffer* cbs[1] = {cbWarp_.Get()};
  ctx_->CSSetConstantBuffers(0, 1, cbs);
  ID3D11SamplerState* ss[1] = {sampLinear_.Get()};
  ctx_->CSSetSamplers(0, 1, ss);
  for (int e = 0; e < 2; e++) {
    WarpCB cb{curSlot_->w, curSlot_->h, curSlot_->hamSrv[e] ? 1u : 0u, curSlot_->once ? 1u : 0u, {}, {}};
    for (int i = 0; i < 4; i++) cb.proj[i] = w.proj[e][i];
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) cb.a[r][c] = w.rot[e][r * 3 + c];
    ctx_->UpdateSubresource(cbWarp_.Get(), 0, nullptr, &cb, 0, 0);
    ID3D11ShaderResourceView* srvs[3] = {src[e], cur[e], curSlot_->hamSrv[e].Get()};
    ID3D11UnorderedAccessView* uavs[1] = {curSlot_->warpUav[e].Get()};
    ctx_->CSSetShaderResources(0, 3, srvs);
    ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx_->Dispatch((curSlot_->w + 7) / 8, (curSlot_->h + 7) / 8, 1);
    ID3D11ShaderResourceView* nullSrv[3] = {nullptr, nullptr, nullptr};
    ID3D11UnorderedAccessView* nullUav[1] = {nullptr};
    ctx_->CSSetShaderResources(0, 3, nullSrv);
    ctx_->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
  }
}

void D3D11Bridge::releaseSlot(SizeSlot* s) {
  if (s && s->t12) {
    stage12_.waitIdle();
    stage12_.releaseTarget(*s->t12);
    s->t12.reset();
  }
}

bool D3D11Bridge::startStage12() {
  if (stage12State_ == 0) {
    if (FAILED(ctx_.As(&ctx4_))) {
      stage12State_ = 3;
      return false;
    }
    stage12State_ = 1;
    // ID3D11Device is free-threaded; the immediate context is not used by the init
    stage12Thread_ = std::thread([this] {
      const bool ok = stage12_.init(dev_.Get(), [](const char* m) { IpcHub::instance().log("%s", m); });
      if (!ok) IpcHub::instance().log("D3D11Bridge: D3D12 stage unavailable, the D3D11 blend stands in");
      stage12State_ = ok ? 2 : 3;
    });
  }
  return stage12State_ == 2;  // else starting (or failed): the D3D11 blend stands in
}

void D3D11Bridge::preloadSr() {
  if (!srDir_.empty() && startStage12() && !stage12_.srStarted()) stage12_.startSr(srDir_);
}

bool D3D11Bridge::ensureD3D12Target() {
  if (!startStage12()) return false;
  SizeSlot* s = curSlot_;
  if (!s->t12) {
    if (s->t12Failed) return false;
    if (!s->ringNt[0][0] || !s->ringNt[0][1] || !s->ringNt[1][0] || !s->ringNt[1][1] || !s->blendNt[0] || !s->blendNt[1]) {
      s->t12Failed = true;
      return false;
    }
    const bool upscaled = s->sr;
    const bool made = s->once ? s->realNt[0][0] && s->realNt[0][1] && s->realNt[1][0] && s->realNt[1][1] : s->midNt[0] && s->midNt[1];
    if (upscaled && !made) {
      s->t12Failed = true;
      return false;
    }
    HANDLE ring2[2][2] = {{s->ringNt[0][0], s->ringNt[0][1]}, {s->ringNt[1][0], s->ringNt[1][1]}};
    s->t12 = stage12_.open(ring2, s->blendNt, s->w, s->h, s->outW, s->outH, unormViewFor((DXGI_FORMAT)s->fmt),
                           upscaled && !s->once ? s->midNt : nullptr, upscaled ? 1 : 0, s->once ? s->realNt : nullptr);
    if (!s->t12) {
      s->t12Failed = true;
      return false;
    }
  }
  return true;
}

// D3D11 Signal(v1) after the ingest copies -> D3D12 Wait(v1), blend ring -> blendTex, Signal(v2) -> D3D11 Wait(v2)
// before the copy into the output swap set. Only GPU-side waits. The D3D11 Wait is issued only when the D3D12 work
// was queued (it would never complete otherwise).
bool D3D11Bridge::blendOnD3D12() {
  if (!ensureD3D12Target()) return false;
  SizeSlot* s = curSlot_;
  if (!s->t12) return false;
  const bool upscaled = curSlot_->sr;
  if (gen_ == Gen::Fg) {
    // startFg ran in blendRingToOutput (once per frame: it counts frames before a reload)
    if (!stage12_.fgReady()) return false;  // loading (or failed)
    if (upscaled) stage12_.setSrMotion(srMotion_.m, srMotion_.reset, srMotion_.jx, srMotion_.jy, srMotion_.rcas);
  }
  const uint64_t v1 = stage12_.nextValue(), v2 = stage12_.nextValue();
  if (FAILED(ctx4_->Signal(stage12_.fence11(), v1))) return false;
  ctx_->Flush();
  // the frame just ingested is ring[parity] (finishFrame flips parity after the Presents)
  const bool queued = gen_ == Gen::Fg ? stage12_.interpolate(*s->t12, s->parity, alpha_, v1, v2) : stage12_.blend(*s->t12, v1, v2);
  if (!queued) return false;
  // fg+sr generated frame was placed at frame n's pose; subsequent copyRingToOutput on real frame n uses identity
  if (s->once) s->realOk[s->parity] = true;  // SR ran on the real frame, and will not again
  else if (gen_ == Gen::Fg && upscaled)
    srMotion_ = SrMotion{false, {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}}, srMotion_.jx, srMotion_.jy, srMotion_.rcas};
  return SUCCEEDED(ctx4_->Wait(stage12_.fence11(), v2));
}

void D3D11Bridge::finishFrame() {
  if (curSlot_) curSlot_->parity ^= 1;
}

}  // namespace af
