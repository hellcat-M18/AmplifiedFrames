// SR I/O profile without a headset (2026-12-08): the driver's real D3D11Bridge + D3D12Stage SR path, driven by a
// stand-in for vrcompositor (eye textures without keyed mutex + 1x1 keyed-mutex syncTexture, legacy shared handles,
// as in the 12/07 VRChat logs) and for VD (output swap sets: legacy shared, no keyed mutex; after each frame it
// acquires the syncTexture and reads the output texture, as its encoder would).
// Per frame, as af_proxy_driver's Present does in sr mode: ensureOutputSize -> ingestEyePair (nowait) ->
// copyRingToOutput (SR) -> finishFrame. Prints the bridge's SRIO breakdown each second.
//
//   af_srio_bench [--sr <model>] [--in W H] [--out W H (0 0 = 2x)] [--hz 90 (0 = unpaced)] [--sec 10] [--novd] [--log]
//                 [--dump <file>] [--bgra] [--edge-load]
// For a GPU-bound game alongside, run gpuload in another process.

#include "../af_d3d11_bridge.h"
#include "../af_ipc.h"

#include <timeapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

double nowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

ComPtr<ID3D11Texture2D> makeShared(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, UINT bind, UINT misc, HANDLE& out) {
  D3D11_TEXTURE2D_DESC td{};
  td.Width = w;
  td.Height = h;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = fmt;
  td.SampleDesc.Count = 1;
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = bind;
  td.MiscFlags = misc;
  ComPtr<ID3D11Texture2D> t;
  ComPtr<IDXGIResource> r;
  out = nullptr;
  if (FAILED(dev->CreateTexture2D(&td, nullptr, &t)) || FAILED(t.As(&r)) || FAILED(r->GetSharedHandle(&out)) || !out) {
    fprintf(stderr, "shared texture %ux%u fmt=%u failed\n", w, h, (unsigned)fmt);
    exit(1);
  }
  return t;
}

// VD's side of the swap sets: 3 legacy-shared textures per set, no keyed mutex, made on the "compositor" device
struct FakeDirect : vr::IVRDriverDirectModeComponent {
  ID3D11Device* dev = nullptr;
  std::unordered_map<vr::SharedTextureHandle_t, ComPtr<ID3D11Texture2D>> tex;
  std::unordered_map<vr::SharedTextureHandle_t, std::vector<vr::SharedTextureHandle_t>> sets;  // any handle -> its set
  uint32_t next = 0, created = 0, destroyed = 0;
  bool bogus = false;  // --churn: hand out handles that cannot be opened
  void DestroySwapTextureSet(vr::SharedTextureHandle_t h) override {
    auto it = sets.find(h);
    if (it == sets.end()) return;
    const auto all = it->second;
    for (auto x : all) {
      tex.erase(x);
      sets.erase(x);
    }
    destroyed++;
  }
  void CreateSwapTextureSet(uint32_t, const SwapTextureSetDesc_t* d, SwapTextureSet_t* o) override {
    created++;
    std::vector<vr::SharedTextureHandle_t> set;
    if (bogus) {
      for (int i = 0; i < 3; i++) o->rSharedTextureHandles[i] = (vr::SharedTextureHandle_t)(0x7ff00000ull + 4 * (3 * created + i));
      for (int i = 0; i < 3; i++) set.push_back(o->rSharedTextureHandles[i]);
      for (auto x : set) sets[x] = set;
      o->unTextureFlags = 0;
      return;
    }
    for (int i = 0; i < 3; i++) {
      HANDLE h = nullptr;
      auto t = makeShared(dev, d->nWidth, d->nHeight, (DXGI_FORMAT)d->nFormat, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                          D3D11_RESOURCE_MISC_SHARED, h);
      o->rSharedTextureHandles[i] = (vr::SharedTextureHandle_t)h;
      tex[(vr::SharedTextureHandle_t)h] = t;
      set.push_back((vr::SharedTextureHandle_t)h);
    }
    for (auto x : set) sets[x] = set;
    o->unTextureFlags = 0;
  }
  void GetNextSwapTextureSetIndex(vr::SharedTextureHandle_t[2], uint32_t (*idx)[2]) override {
    (*idx)[0] = (*idx)[1] = next++ % 3;
  }
};

struct Sum {
  double sum = 0, max = 0;
  uint32_t n = 0;
  void add(const af::D3D11Bridge::Acc& a) {
    sum += a.sum;
    n += a.n;
    max = std::max(max, a.max);
  }
  void add(double v) {
    sum += v;
    n++;
    max = std::max(max, v);
  }
  double avg() const { return n ? sum / n : 0.0; }
};

// --churn (2026-12-16): the slot lifetime without a headset. Eye size A, then another app's B (A stays until it is stale,
// then goes), the app of B changes its size (2026-12-30: its old slot goes at once, sizes that alternate stay),
// releaseIdle (everything goes), A again (the engines load again), an output set that cannot be opened (no set left
// behind), dropSlotsForPid. Prints this process's VRAM use at each step.
int runChurn(ID3D11Device* dev, ID3D11DeviceContext* ctx, IDXGIAdapter1* ad, const std::string& model, UINT w, UINT h,
             double scale) {
  ComPtr<IDXGIAdapter3> ad3;
  ad->QueryInterface(IID_PPV_ARGS(&ad3));
  auto vram = [&] {
    Sleep(500);  // the drivers free released resources a little later
    DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
    if (ad3) ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi);
    return (double)mi.CurrentUsage / (1024.0 * 1024.0);
  };
  const DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  HANDLE hSync;
  auto sync = makeShared(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> syncKm;
  sync.As(&syncKm);
  struct Eyes {
    UINT w, h;
    HANDLE hd[2];
    ComPtr<ID3D11Texture2D> t[2];
  };
  auto makeEyes = [&](UINT ew, UINT eh) {
    Eyes e{ew, eh};
    for (int i = 0; i < 2; i++) e.t[i] = makeShared(dev, ew, eh, fmt, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, e.hd[i]);
    return e;
  };
  Eyes A = makeEyes(w, h), B = makeEyes(w - 128, h - 128);
  auto outOf = [&](UINT x) { return ((UINT)(x * scale) + 1u) & ~1u; };

  FakeDirect fake;
  fake.dev = dev;
  af::D3D11Bridge bridge;
  if (!bridge.init()) return 1;
  int bad = 0;
  auto check = [&](bool ok, const char* what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) bad++;
  };
  auto run = [&](const Eyes& e, int frames, uint32_t pid, bool comp = false) {
    uint64_t sr = 0;
    for (int f = 0; f < frames; f++) {
      syncKm->AcquireSync(0, 100);
      syncKm->ReleaseSync(0);
      ctx->Flush();
      if (!bridge.ensureOutputSize(&fake, e.w, e.h, (uint32_t)fmt, 1, 0, outOf(e.w), outOf(e.h), 1, pid)) continue;
      if (comp) bridge.markCurrentSlotCompositor();
      bridge.setSrSource(model);
      vr::SharedTextureHandle_t o[2];
      if (bridge.ingestEyePair((vr::SharedTextureHandle_t)e.hd[0], (vr::SharedTextureHandle_t)e.hd[1], 0, (vr::SharedTextureHandle_t)hSync)) {
        if (bridge.copyRingToOutput(&fake, o)) {
          bridge.finishFrame();
          if (bridge.lastWasSr()) sr++;
        }
      }
      if (f < 400 && !bridge.lastWasSr()) Sleep(5);  // the SR engine loads on a worker thread
    }
    return sr;
  };
  const double base = vram();
  printf("churn: A %ux%u, B %ux%u, out x%.2f, %s; VRAM at start %.1f MB\n", A.w, A.h, B.w, B.h, scale, model.c_str(), base);
  uint64_t sr = run(A, 600, 100);
  const double mA = vram();
  printf("A 600 frames (%llu SR): %.1f MB, sets live %zu\n", (unsigned long long)sr, mA, fake.sets.size() / 3);
  check(sr > 0, "SR ran on A");
  sr = run(B, 300, 101);
  const double mAB = vram();
  printf("B 300 frames (%llu SR): %.1f MB, sets live %zu\n", (unsigned long long)sr, mAB, fake.sets.size() / 3);
  check(fake.sets.size() / 3 == 4, "A's slot still there (both slots' 2 sets each)");
  run(B, 1600, 101);
  const double mB = vram();
  printf("B 1600 frames more: %.1f MB, sets live %zu\n", mB, fake.sets.size() / 3);
  check(fake.sets.size() / 3 == 2, "A's slot dropped as stale while B ran on (no new size needed)");
  check(mB < mAB - 20.0, "VRAM went down with it");
  // the app of B goes to A: B's slot goes before A's is made, B's output sets (VD may still read them) a little later
  run(A, 1, 101);
  check(fake.sets.size() / 3 == 4, "size change: the old slot's output sets still there on the next frame");
  run(A, 60, 101);
  const double mC = vram();
  printf("the app went from B to A, 61 frames: %.1f MB, sets live %zu\n", mC, fake.sets.size() / 3);
  check(fake.sets.size() / 3 == 2, "size change: the old slot and its output sets gone within a second");
  check(mC < mAB - 20.0, "size change: VRAM not above one slot's");
  {
    const uint32_t made = fake.created;
    for (int i = 0; i < 200; i++) run(i & 1 ? A : B, 1, 101);
    printf("sizes alternating every frame, 200 frames: %u sets created, live %zu\n", fake.created - made, fake.sets.size() / 3);
    check(fake.created - made <= 6 && fake.sets.size() / 3 == 4, "alternating sizes keep both slots (not made again and again)");
    run(A, 150, 101);
    check(fake.sets.size() / 3 == 2, "alternating over: one slot left after 150 frames");
  }
  run(B, 10, 50, true);  // B now takes vrcompositor's frames (the dashboard), then the game goes back to A
  run(A, 1900, 100);
  printf("B marked compositor, A 1900 frames: %.1f MB, sets live %zu\n", vram(), fake.sets.size() / 3);
  check(fake.sets.size() / 3 == 4, "the compositor's slot B kept although stale");
  bridge.releaseIdle(&fake);
  const double mI = vram();
  printf("releaseIdle: %.1f MB, sets live %zu, slots %d\n", mI, fake.sets.size() / 3, bridge.hasSlots() ? 1 : 0);
  check(!bridge.hasSlots() && fake.sets.empty(), "no slot and no output set left");
  check(mI < mB - 20.0, "VRAM went down (slots and engines)");
  sr = run(A, 600, 200);
  printf("A again 600 frames (%llu SR): %.1f MB\n", (unsigned long long)sr, vram());
  check(sr > 0, "SR ran again after the engines were unloaded");
  bridge.dropSlotsForPid(&fake, 200);
  printf("dropSlotsForPid(200): %.1f MB, sets live %zu\n", vram(), fake.sets.size() / 3);
  check(!bridge.hasSlots() && fake.sets.empty(), "the app's slot and its output sets went with it");
  // repeated A -> B (compositor) -> releaseIdle: what stays after each release must not grow
  double firstRel = 0.0, lastRel = 0.0;
  for (int c = 0; c < 5; c++) {
    run(A, 200, 400);
    run(B, 200, 50, true);
    bridge.releaseIdle(&fake);
    lastRel = vram();
    if (c == 0) firstRel = lastRel;
    printf("cycle %d: after releaseIdle %.1f MB, sets live %zu\n", c, lastRel, fake.sets.size() / 3);
  }
  check(fake.sets.empty() && lastRel < firstRel + 50.0, "no growth over 5 cycles");
  fake.bogus = true;
  const uint32_t c0 = fake.created, d0 = fake.destroyed;
  int okN = 0;
  for (int i = 0; i < 20; i++) okN += bridge.ensureOutputSize(&fake, B.w, B.h, (uint32_t)fmt, 1, 0, outOf(B.w), outOf(B.h), 1, 300) ? 1 : 0;
  printf("unopenable output sets, 20 tries: %d made, %u sets created, %u destroyed, live %zu\n", okN, fake.created - c0,
         fake.destroyed - d0, fake.sets.size() / 3);
  check(okN == 0 && fake.created - c0 == fake.destroyed - d0 && fake.sets.empty(), "no set left behind by the failure");
  fake.bogus = false;
  bridge.shutdown();
  printf("%s\n", bad ? "CHURN FAILED" : "CHURN OK");
  return bad ? 1 : 0;
}

// --warptest (2026-12-16): the FG warp must take nothing from outside the previous frame or from its hidden area.
// Previous frame: grey P, with a stale marker colour G in a hidden-area strip at the left edge; current frame: C.
// D3D11 blend (0.5 warped prev + 0.5 cur) with a 15 deg yaw: no output pixel may carry G.
int runWarpTest(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
  const UINT w = 1024, h = 1024;
  const DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
  HANDLE hSync, hPrev[2], hCur[2];
  auto sync = makeShared(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<ID3D11Texture2D> prev[2], cur[2];
  std::vector<uint32_t> img((size_t)w * h);
  const UINT strip = w / 10;
  for (UINT y = 0; y < h; y++)
    for (UINT x = 0; x < w; x++) img[(size_t)y * w + x] = x < strip ? 0xff00ff00u : 0xff808080u;  // G green, P grey
  for (int e = 0; e < 2; e++) {
    prev[e] = makeShared(dev, w, h, fmt, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, hPrev[e]);
    cur[e] = makeShared(dev, w, h, fmt, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, hCur[e]);
    ctx->UpdateSubresource(prev[e].Get(), 0, nullptr, img.data(), w * 4, 0);
    ComPtr<ID3D11RenderTargetView> rtv;
    dev->CreateRenderTargetView(cur[e].Get(), nullptr, &rtv);
    const float c[4] = {0.0f, 0.0f, 1.0f, 1.0f};  // C blue
    ctx->ClearRenderTargetView(rtv.Get(), c);
  }
  ctx->Flush();
  FakeDirect fake;
  fake.dev = dev;
  af::D3D11Bridge bridge;
  if (!bridge.init()) return 1;
  // hidden area: the left strip (two triangles, UV)
  const float su = (float)strip / w;
  vr::HmdVector2_t tri[6] = {{0, 0}, {su, 0}, {0, 1}, {su, 0}, {su, 1}, {0, 1}};
  int bad = 0;
  for (int withMask = 0; withMask < 2; withMask++) {
    if (withMask)
      for (int e = 0; e < 2; e++) bridge.setHiddenArea(e, tri, 6);
    if (!bridge.ensureOutputSize(&fake, w, h, (uint32_t)fmt, 1, 0, w, h, 0, 1)) return 1;
    bridge.setGen(af::D3D11Bridge::Gen::D3D11Blend);
    auto ingest = [&](HANDLE* hd) {
      return bridge.ingestEyePair((vr::SharedTextureHandle_t)hd[0], (vr::SharedTextureHandle_t)hd[1], 0, (vr::SharedTextureHandle_t)hSync);
    };
    vr::SharedTextureHandle_t o[2];
    if (!ingest(hPrev) || !bridge.copyRingToOutput(&fake, o)) return 1;
    bridge.finishFrame();
    if (!ingest(hCur)) return 1;
    af::D3D11Bridge::Warp wp;
    wp.on = true;
    const float a = 15.0f * 3.14159265f / 180.0f, cs = std::cos(a), sn = std::sin(a);
    for (int e = 0; e < 2; e++) {
      const float r[9] = {cs, 0, sn, 0, 1, 0, -sn, 0, cs};
      std::memcpy(wp.rot[e], r, sizeof r);
      wp.proj[e][0] = -1.0f, wp.proj[e][1] = 1.0f, wp.proj[e][2] = -1.0f, wp.proj[e][3] = 1.0f;
    }
    bridge.setWarp(wp);
    if (!bridge.blendRingToOutput(&fake, o)) return 1;
    bridge.finishFrame();
    // read eye 0
    auto it = fake.tex.find(o[0]);
    if (it == fake.tex.end()) return 1;
    D3D11_TEXTURE2D_DESC td{};
    it->second->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.MiscFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> st;
    dev->CreateTexture2D(&td, nullptr, &st);
    Sleep(200);
    ctx->CopyResource(st.Get(), it->second.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) return 1;
    size_t green = 0, curOnly = 0, mixed = 0;
    for (UINT y = 0; y < h; y++)
      for (UINT x = 0; x < w; x++) {
        const uint32_t p = ((const uint32_t*)((const uint8_t*)m.pData + (size_t)y * m.RowPitch))[x];
        const int g = (p >> 8) & 255, b = (p >> 16) & 255;
        (void)b;
        if (g > 100) green++;        // (G + C) / 2: g 127
        else if (g < 20) curOnly++;  // C: g 0
        else mixed++;                // (P + C) / 2: g 64
      }
    ctx->Unmap(st.Get(), 0);
    printf("%s: pixels with the stale colour %zu, current only %zu, prev+cur %zu\n",
           withMask ? "hidden area given" : "no hidden area", green, curOnly, mixed);
    if (withMask && green != 0) bad++;
    if (curOnly == 0 || mixed == 0) bad++;
    bridge.dropSlotsForPid(&fake, 1);
  }
  bridge.shutdown();
  printf("%s\n", bad ? "WARPTEST FAILED" : "WARPTEST OK");
  return bad ? 1 : 0;
}

}  // namespace

// --fill <MB> (2026-12-30): a stand-in for a game that keeps the VRAM full: textures of 64 MB up to <MB>, a part of every
// one read in each frame (45 fps), so all of them have to be resident. Prints once a second how long a frame's GPU work
// took and where the memory is. Run next to --resize in another process.
int runFill(ID3D11Device* dev, ID3D11DeviceContext* ctx, IDXGIAdapter1* ad, int mb, int sec) {
  ComPtr<IDXGIAdapter3> ad3;
  ad->QueryInterface(IID_PPV_ARGS(&ad3));
  D3D11_TEXTURE2D_DESC td{};
  td.Width = td.Height = 4096;
  td.MipLevels = td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc.Count = 1;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
  std::vector<ComPtr<ID3D11Texture2D>> t(std::max(1, mb / 64));
  for (auto& x : t) {
    ComPtr<ID3D11RenderTargetView> rv;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &x)) || FAILED(dev->CreateRenderTargetView(x.Get(), nullptr, &rv))) return 1;
    const float c[4] = {0.3f, 0.5f, 0.7f, 1.0f};
    ctx->ClearRenderTargetView(rv.Get(), c);
  }
  ComPtr<ID3D11Texture2D> dst;
  td.Width = td.Height = 1024;
  ComPtr<ID3D11Query> q;
  D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
  if (FAILED(dev->CreateTexture2D(&td, nullptr, &dst)) || FAILED(dev->CreateQuery(&qd, &q))) return 1;
  const double t0 = nowMs();
  double last = t0, next = t0;
  Sum ms;
  for (uint32_t f = 0; nowMs() - t0 < sec * 1000.0; f++) {
    const double a = nowMs();
    for (auto& x : t) {
      const UINT o = (f % 4) * 1024;
      const D3D11_BOX b{o, 0, 0, o + 1024, 512, 1};
      ctx->CopySubresourceRegion(dst.Get(), 0, 0, 0, 0, x.Get(), 0, &b);
    }
    ctx->End(q.Get());
    ctx->Flush();
    while (ctx->GetData(q.Get(), nullptr, 0, 0) == S_FALSE) Sleep(0);
    ms.add(nowMs() - a);
    if (nowMs() - last >= 1000.0) {
      last = nowMs();
      DXGI_QUERY_VIDEO_MEMORY_INFO l{}, n{};
      if (ad3) ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l), ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &n);
      printf("fill   t=%5.1f frames=%2u gpu=%6.2f ms (max %6.2f) local=%5.0f MB budget=%5.0f nonlocal=%4.0f\n", (last - t0) / 1000.0,
             ms.n, ms.sum / ms.n, ms.max, l.CurrentUsage / 1048576.0, l.Budget / 1048576.0, n.CurrentUsage / 1048576.0);
      ms = {};
    }
    next += 1000.0 / 45.0;
    if (nowMs() > next) next = nowMs();
    while (nowMs() < next) Sleep(1);
  }
  return 0;
}

// --resize (2026-12-30): SR on while the game's eye size changes (a user report: the fps falls after a Render Scale change
// and comes back tens of seconds later). Eye sizes 1.0, 0.71, 0.85, 0.6 of --in, 3 s each, the last one to --sec; output
// size fixed; 90 Hz. Prints once a second: the frames, the slots alive, the VRAM, the SR time, the longest frame.
int runResize(ID3D11Device* dev, ID3D11DeviceContext* ctx, IDXGIAdapter1* ad, const std::string& model, UINT w, UINT outW, int sec) {
  ComPtr<IDXGIAdapter3> ad3;
  ad->QueryInterface(IID_PPV_ARGS(&ad3));
  const DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  HANDLE hSync;
  auto sync = makeShared(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> syncKm;
  sync.As(&syncKm);
  const double part[4] = {1.0, 0.71, 0.85, 0.6};
  ComPtr<ID3D11Texture2D> eye[4][2];
  HANDLE hd[4][2];
  UINT sz[4];
  for (int k = 0; k < 4; k++) {
    sz[k] = (UINT)(w * part[k]) & ~3u;
    for (int e = 0; e < 2; e++) eye[k][e] = makeShared(dev, sz[k], sz[k], fmt, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, hd[k][e]);
  }
  FakeDirect fake;
  fake.dev = dev;
  af::D3D11Bridge bridge;
  if (!bridge.init()) return 1;
  double t0 = 0.0, last = 0.0, next = nowMs();
  const double begin = next;
  Sum cpu, sr;
  int step = 0;
  while (!t0 || nowMs() - t0 < sec * 1000.0) {
    if (!t0 && nowMs() - begin > 30000.0) return 1;
    const int want = t0 ? std::min(3, (int)((nowMs() - t0) / 3000.0)) : 0;
    if (want != step) {
      step = want;
      printf("resize t=%5.1f eye size -> %u\n", (nowMs() - t0) / 1000.0, sz[step]);
    }
    syncKm->AcquireSync(0, 100);
    syncKm->ReleaseSync(0);
    ctx->Flush();
    const double a = nowMs();
    vr::SharedTextureHandle_t o[2];
    if (bridge.ensureOutputSize(&fake, sz[step], sz[step], (uint32_t)fmt, 1, 0, outW, outW, 1, 100)) {
      bridge.setSrSource(model);
      if (bridge.ingestEyePair((vr::SharedTextureHandle_t)hd[step][0], (vr::SharedTextureHandle_t)hd[step][1], 0, (vr::SharedTextureHandle_t)hSync) &&
          bridge.copyRingToOutput(&fake, o))
        bridge.finishFrame();
    }
    cpu.add(nowMs() - a);
    double et = 0.0;
    if (bridge.lastSrOnlyMs(et)) sr.add(et);
    if (!t0 && bridge.lastWasSr()) t0 = last = nowMs(), cpu = {}, sr = {};
    if (t0 && nowMs() - last >= 1000.0) {
      last = nowMs();
      DXGI_QUERY_VIDEO_MEMORY_INFO l{}, n{};
      if (ad3) ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l), ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &n);
      printf("resize t=%5.1f frames=%2u slots=%zu local=%5.0f MB nonlocal=%4.0f sr gpu=%5.2f ms (max %6.2f) longest call=%6.1f ms\n",
             (last - t0) / 1000.0, cpu.n, fake.sets.size() / 6, l.CurrentUsage / 1048576.0, n.CurrentUsage / 1048576.0,
             sr.n ? sr.sum / sr.n : 0.0, sr.max, cpu.max);
      cpu = {}, sr = {};
    }
    next += 1000.0 / 90.0;
    if (nowMs() > next) next = nowMs();
    while (nowMs() < next) Sleep(1);
  }
  bridge.shutdown();
  return 0;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);  // the log lines survive a crash
  std::string model = "rec_unet_t4";
  UINT w = 1920, h = 1920, outW = 2712, outH = 2712;
  int hz = 90, sec = 10;
  bool vd = true, log = false;
  bool churn = false, warpTest = false, resize = false;
  int fillMb = 0;
  bool bgra = false;  // --bgra: B8G8R8A8_UNORM_SRGB eye / output textures (the test pattern's bytes are then B, G, R)
  std::string dumpPath;  // --dump <file>: eye 0's final output after the run (RGBA8, outW x outH), still input
  bool edgeLoad = false;  // --edge-load: static edge-rich input (20-35% pixels over luma threshold) so IN_AA cost is visible
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--sr" && i + 1 < argc) model = argv[++i];
    else if (a == "--in" && i + 2 < argc) w = atoi(argv[++i]), h = atoi(argv[++i]);
    else if (a == "--out" && i + 2 < argc) outW = atoi(argv[++i]), outH = atoi(argv[++i]);
    else if (a == "--hz" && i + 1 < argc) hz = atoi(argv[++i]);
    else if (a == "--sec" && i + 1 < argc) sec = atoi(argv[++i]);
    else if (a == "--churn") churn = true;
    else if (a == "--warptest") warpTest = true;
    else if (a == "--resize") resize = true;
    else if (a == "--fill" && i + 1 < argc) fillMb = atoi(argv[++i]);
    else if (a == "--novd") vd = false;
    else if (a == "--log") log = true;
    else if (a == "--dump" && i + 1 < argc) dumpPath = argv[++i];
    else if (a == "--bgra") bgra = true;
    else if (a == "--edge-load") edgeLoad = true;
    else {
      fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (!outW || !outH) outW = 2 * w, outH = 2 * h;
  printf("af_srio_bench: %s, %ux%u -> %ux%u, %d Hz, %d s%s\n", model.c_str(), w, h, outW, outH, hz, sec, vd ? ", VD read" : "");
  af::IpcHub::instance().setEcho(log);
  timeBeginPeriod(1);

  // the compositor / VD stand-in: its own device on the high-performance adapter (as D3D11Bridge::init picks)
  ComPtr<IDXGIFactory6> fac;
  ComPtr<IDXGIAdapter1> ad;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))) ||
      FAILED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)))) return 1;
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
  if (FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) return 1;

  const DXGI_FORMAT fmt = bgra ? DXGI_FORMAT_B8G8R8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;  // 29: VRChat / vrcompositor
  HANDLE hEye[2], hSync;
  ComPtr<ID3D11Texture2D> eye[2];
  ComPtr<ID3D11RenderTargetView> rtv[2];
  for (int e = 0; e < 2; e++) {
    eye[e] = makeShared(dev.Get(), w, h, fmt, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, hEye[e]);
    dev->CreateRenderTargetView(eye[e].Get(), nullptr, &rtv[e]);
  }
  auto sync = makeShared(dev.Get(), 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D11_BIND_SHADER_RESOURCE,
                         D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> syncKm;
  sync.As(&syncKm);
  ComPtr<ID3D11Texture2D> vdDst;  // what VD's read lands in
  {
    HANDLE dummy;
    vdDst = makeShared(dev.Get(), outW, outH, fmt, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED, dummy);
  }

  if (warpTest) return runWarpTest(dev.Get(), ctx.Get());
  if (fillMb) return runFill(dev.Get(), ctx.Get(), ad.Get(), fillMb, sec);
  if (resize) return runResize(dev.Get(), ctx.Get(), ad.Get(), model, w, outW, sec);
  if (churn) return runChurn(dev.Get(), ctx.Get(), ad.Get(), model, w, h, outW / (double)w);

  FakeDirect fake;
  fake.dev = dev.Get();
  af::D3D11Bridge bridge;
  if (!bridge.init()) {
    fprintf(stderr, "bridge init failed\n");
    return 1;
  }

  if (edgeLoad) {
    // --edge-load: static edge-rich input so input-side AA (IN_AA in the Vulkan load pass, which early-returns on
    // flat pixels) has realistic edge load. Takes precedence over --dump's test pattern for input content.
    // Layout by row (% of h): 0-46 smooth gradient, 46-58 diagonal stripes slope -1/17, 58-70 slope +1/33,
    // 70-78 thin bright lines slopes +1/20 and -1/28, 78-100 fine detail (1px checkerboard, then hash texture).
    std::vector<uint32_t> img((size_t)w * h);
    for (UINT y = 0; y < h; y++) {
      const UINT pY = (UINT)(((uint64_t)y * 100u) / h);
      for (UINT x = 0; x < w; x++) {
        uint32_t r = 0, g = 0, b = 0;
        if (pY < 46) {
          r = 70u + (x * 40u) / w + (y * 30u) / h;
          g = 110u + (y * 60u) / h;
          b = 165u - (y * 50u) / h;
        } else if (pY < 58) {
          const uint32_t v = x + 17u * y;  // lines x+17y=const: slope -1/17
          if ((v % 272u) < 136u) { r = 168u; g = 185u; b = 191u; } else { r = 56u; g = 68u; b = 76u; }
        } else if (pY < 70) {
          int64_t v = -(int64_t)x + 33 * (int64_t)y;  // lines -x+33y=const: slope +1/33
          v %= 594; if (v < 0) v += 594;
          if (v < 297) { r = 180u; g = 168u; b = 150u; } else { r = 70u; g = 56u; b = 48u; }
        } else if (pY < 78) {
          int64_t v1 = -(int64_t)x + 20 * (int64_t)y;  // slope +1/20
          v1 %= 480; if (v1 < 0) v1 += 480;
          const uint32_t v2 = (x + 28u * y) % 672u;  // slope -1/28
          if (v1 < 40 || v2 < 56) { r = 240u; g = 235u; b = 220u; } else { r = 48u; g = 52u; b = 64u; }
        } else if (pY < 89) {
          const uint32_t c = ((x + y) & 1u) ? 192u : 64u;  // 1px checkerboard, contrast ~0.5 around mid-grey
          r = c; g = c; b = c > 64u ? c - 8u : c + 8u;
        } else {
          uint32_t hh = x * 374761393u + y * 668265263u;
          hh = (hh ^ (hh >> 13)) * 1274126177u;
          const uint32_t c = 96u + ((hh >> 8) % 64u);  // hash texture around mid-grey, contrast ~0.25
          r = c; g = c + 5u; b = c;
        }
        img[(size_t)y * w + x] = bgra ? (b | (g << 8) | (r << 16) | 0xff000000u)
                                      : (r | (g << 8) | (b << 16) | 0xff000000u);
      }
    }
    size_t edgePx = 0;
    for (UINT y = 0; y < h; y++)
      for (UINT x = 0; x < w; x++) {
        const uint32_t p = img[(size_t)y * w + x];
        bool edge = false;
        if (x + 1 < w) {
          const uint32_t q = img[(size_t)y * w + x + 1];
          for (int ch = 0; ch < 3 && !edge; ch++) {
            const int d = (int)((p >> (8 * ch)) & 255u) - (int)((q >> (8 * ch)) & 255u);
            if (d > 16 || d < -16) edge = true;
          }
        }
        if (!edge && y + 1 < h) {
          const uint32_t q = img[(size_t)(y + 1) * w + x];
          for (int ch = 0; ch < 3 && !edge; ch++) {
            const int d = (int)((p >> (8 * ch)) & 255u) - (int)((q >> (8 * ch)) & 255u);
            if (d > 16 || d < -16) edge = true;
          }
        }
        if (edge) edgePx++;
      }
    for (int e = 0; e < 2; e++) ctx->UpdateSubresource(eye[e].Get(), 0, nullptr, img.data(), w * 4, 0);
    printf("--edge-load: static edge-rich pattern %ux%u, edge density %.2f%% (max-channel neighbor diff > 16/255)\n", w, h,
           100.0 * (double)edgePx / ((double)w * (double)h));
  }

  const double period = hz > 0 ? 1000.0 / hz : 0.0;  // --hz 0: no pacing (GPU kept busy, full clocks)
  const double start = nowMs();
  double next = start, warmEnd = 0.0, lastPrint = 0.0, measureStart = 0.0;
  uint64_t frame = 0, srFrames = 0, fails = 0;
  bool measuring = false;
  Sum dDown, eEntry, eBody, eOut, eTot, cpuFrame, in, xfer, d12, hand, out, total, cIn, cSr, w12, cOut, cpuFrameAll;
  uint32_t nAll = 0, lostAll = 0;
  af::D3D11Bridge::SrMotion mot;

  for (;;) {
    const double t = nowMs();
    if (!measuring && t - start > 30000.0) {
      fprintf(stderr, "SR did not start within 30 s\n");
      return 1;
    }
    if (measuring && t - measureStart > sec * 1000.0) break;

    // compositor: the eye textures (content changes every frame), then the syncTexture released at key 0
    if (syncKm->AcquireSync(0, 100) != S_OK) {
      fprintf(stderr, "compositor: syncTexture not acquired\n");
      return 1;
    }
    if (edgeLoad) {
      // static edge-load pattern already uploaded once above; keep sync acquire/release below unchanged
    } else if (dumpPath.empty()) {
      for (int e = 0; e < 2; e++) {
        const float c = (float)((frame * 7 + e * 3) % 64) / 64.0f;
        const float col[4] = {c, 1.0f - c, 0.5f, 1.0f};
        ctx->ClearRenderTargetView(rtv[e].Get(), col);
      }
    } else if (frame == 0) {
      // a still test pattern (edges, thin lines, gradients) so that the dump compares real filtering
      std::vector<uint32_t> img((size_t)w * h);
      for (UINT y = 0; y < h; y++)
        for (UINT x = 0; x < w; x++) {
          const uint32_t r = (x * 255u) / w, g = (y * 255u) / h;
          const uint32_t b = (((x / 37u) + (y / 23u)) & 1u) ? 230u : 20u;
          const bool line = (x + 2 * y) % 97u < 2u;
          img[(size_t)y * w + x] = line ? 0xffffffffu : (r | (g << 8) | (b << 16) | 0xff000000u);
        }
      for (int e = 0; e < 2; e++) ctx->UpdateSubresource(eye[e].Get(), 0, nullptr, img.data(), w * 4, 0);
    }
    syncKm->ReleaseSync(0);
    ctx->Flush();

    // the previous frame's SR pass (done by now, one period later)
    if (measuring) {
      double et[4];
      if (bridge.srTimes(et)) eEntry.add(et[0]), eBody.add(et[1]), eOut.add(et[2]), eTot.add(et[3]);
    }

    // the driver's Present in sr mode
    const double c0 = nowMs();
    bool ok = bridge.ensureOutputSize(&fake, w, h, (uint32_t)fmt, 1, 0, outW, outH, 1);  // SR also at 1x
    vr::SharedTextureHandle_t outH2[2] = {0, 0};
    if (ok) {
      bridge.setNoWait(true);
      bridge.setSrSource(model);
      bridge.setSrMotion(mot);
      mot.reset = false;
      ok = bridge.ingestEyePair((vr::SharedTextureHandle_t)hEye[0], (vr::SharedTextureHandle_t)hEye[1], 0,
                                (vr::SharedTextureHandle_t)hSync);
      if (ok) {
        ok = bridge.copyRingToOutput(&fake, outH2);
        if (ok) bridge.finishFrame();
      }
      bridge.setNoWait(false);
    }
    const double cpu = nowMs() - c0;
    if (!ok) fails++;
    const bool sr = ok && bridge.lastWasSr();
    if (sr) srFrames++;

    // VD: Present acquires the syncTexture, then its encoder reads the output texture
    if (vd && ok) {
      if (syncKm->AcquireSync(0, 100) == S_OK) {
        auto it = fake.tex.find(outH2[0]);
        if (it != fake.tex.end()) ctx->CopyResource(vdDst.Get(), it->second.Get());
        syncKm->ReleaseSync(0);
        ctx->Flush();
      }
    }

    if (!measuring) {
      if (sr && !warmEnd) warmEnd = t + 2000.0;  // SR running: 2 s more before measuring
      if (warmEnd && t >= warmEnd) {
        bridge.takeSrIoStats();
        measuring = true;
        measureStart = lastPrint = t;
        fails = 0;
        srFrames = 0;
        printf("measuring (%llu frames of warm-up)\n", (unsigned long long)frame);
      }
    } else {
      cpuFrameAll.add(cpu);
      if (t - lastPrint >= 1000.0) {
        lastPrint = t;
        const auto io = bridge.takeSrIoStats();
        nAll += io.frames;
        lostAll += io.lost;
        in.add(io.in), xfer.add(io.xfer), d12.add(io.d12), dDown.add(io.down), hand.add(io.hand), out.add(io.out), total.add(io.total);
        cIn.add(io.cpuIn), cSr.add(io.cpuSr), w12.add(io.wait12), cOut.add(io.cpuOut);
        printf("SRIO n=%u lost=%u | gpu in=%.3f xfer=%.3f [d12=%.3f hand=%.3f] out=%.3f total=%.3f(max %.3f) | cpu in=%.3f sr=%.3f wait12=%.3f out=%.3f\n",
               io.frames, io.lost, io.in.avg(), io.xfer.avg(), io.d12.avg(), io.hand.avg(), io.out.avg(), io.total.avg(),
               io.total.max, io.cpuIn.avg(), io.cpuSr.avg(), io.wait12.avg(), io.cpuOut.avg());
      }
    }
    frame++;

    if (period > 0.0) {
      next += period;
      const double wait = next - nowMs();
      if (wait > 1.5) Sleep((DWORD)(wait - 1.0));
      while (nowMs() < next) YieldProcessor();
      if (nowMs() - next > period) next = nowMs();  // fell behind: do not catch up
    }
  }

  if (!dumpPath.empty()) {
    D3D11_TEXTURE2D_DESC td{};
    vdDst->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.MiscFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> st;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &st))) {
      ctx->CopyResource(st.Get(), vdDst.Get());
      if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        FILE* f = fopen(dumpPath.c_str(), "wb");
        for (UINT y = 0; f && y < outH; y++) fwrite((const uint8_t*)m.pData + (size_t)y * m.RowPitch, 4, outW, f);
        if (f) fclose(f);
        ctx->Unmap(st.Get(), 0);
        printf("dumped eye 0 output %ux%u to %s\n", outW, outH, dumpPath.c_str());
      }
    }
  }
  printf("\n== %d s, %u SR frames profiled, %u lost, %llu frames not processed, %llu SR frames ==\n", sec, nAll, lostAll,
         (unsigned long long)fails, (unsigned long long)srFrames);
  printf("GPU (ms, avg / max)\n");
  printf("  in    (ingest copies)            %7.3f / %7.3f\n", in.avg(), in.max);
  printf("  xfer  (after ingest .. SR done)  %7.3f / %7.3f\n", xfer.avg(), xfer.max);
  printf("    d12   (D3D12 SR + resample)    %7.3f / %7.3f\n", d12.avg(), d12.max);
  printf("      down  (resample, kDown12)  %7.3f / %7.3f\n", dDown.avg(), dDown.max);
  printf("    hand  (fence hand-offs)        %7.3f / %7.3f\n", hand.avg(), hand.max);
  printf("  out   (output copies)            %7.3f / %7.3f\n", out.avg(), out.max);
  printf("  total                            %7.3f / %7.3f\n", total.avg(), total.max);
  printf("SR engine passes (engine timestamps, the previous frame's pass)\n");
  if (eTot.n == 0)  // unpaced (--hz 0): the previous pass is still running when the next frame starts
    printf("  (not read: no previous pass had finished at the next frame; pace with --hz, or use sr_rec_test bench)\n");
  else {
    printf("  entry (warp hist + input -> feat) %7.3f / %7.3f\n", eEntry.avg(), eEntry.max);
    printf("  body  (enc / down / bot / dec)    %7.3f / %7.3f\n", eBody.avg(), eBody.max);
    printf("  head + taa (-> 2x out, hist)      %7.3f / %7.3f\n", eOut.avg(), eOut.max);
    printf("  engine total                      %7.3f / %7.3f\n", eTot.avg(), eTot.max);
    printf("  d12 - engine (resample + stamps)  %7.3f\n", d12.avg() - eTot.avg());
  }
  printf("CPU (ms, avg / max)\n");
  printf("  in    (ingestEyePair)            %7.3f / %7.3f\n", cIn.avg(), cIn.max);
  printf("  sr    (Signal .. Wait)           %7.3f / %7.3f\n", cSr.avg(), cSr.max);
  printf("    wait12                         %7.3f / %7.3f\n", w12.avg(), w12.max);
  printf("  out   (output copy)              %7.3f / %7.3f\n", cOut.avg(), cOut.max);
  printf("  whole Present-side work          %7.3f / %7.3f\n", cpuFrameAll.avg(), cpuFrameAll.max);
  bridge.shutdown();
  timeEndPeriod(1);
  return 0;
}
