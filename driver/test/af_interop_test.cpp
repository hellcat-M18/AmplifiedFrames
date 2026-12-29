// Stand-alone check of the D3D11 <-> D3D12 hand-over used by d3d12_blend (driver/af_d3d12_stage): D3D11 creates
// the shared ring / blend textures as the bridge does, writes the ring with UpdateSubresource, signals the shared
// fence; D3D12 waits, blends, signals; D3D11 waits and reads the blend texture back.
//
//   af_interop_test [frames]   exit code 0 = every checked pixel matched
#include "../af_d3d12_stage.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <thread>
#include <vector>

using namespace af;

static bool runCase(ID3D11Device* dev, ID3D11DeviceContext* ctx, DXGI_FORMAT tless, DXGI_FORMAT view, UINT w, UINT h, int frames, bool pace) {
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  if (FAILED(ctx->QueryInterface(IID_PPV_ARGS(&ctx4)))) return false;

  ComPtr<ID3D11Texture2D> ring[2][2], blend[2], staging;
  HANDLE ringNt[2][2] = {}, blendNt[2] = {};
  auto make = [&](UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt) {
    D3D11_TEXTURE2D_DESC td{w, h, 1, 1, tless, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    ComPtr<IDXGIResource1> r1;
    return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
           SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
  };
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (!make(D3D11_BIND_SHADER_RESOURCE, ring[e][p], ringNt[e][p])) { printf("  ring create failed\n"); return false; }
    if (!make(D3D11_BIND_UNORDERED_ACCESS, blend[e], blendNt[e])) { printf("  blend create failed\n"); return false; }
  }
  D3D11_TEXTURE2D_DESC sd{w, h, 1, 1, tless, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) return false;
  auto target = st.open(ringNt, blendNt, w, h, view);
  if (!target) return false;

  std::vector<uint32_t> img((size_t)w * h);
  auto fill = [&](ID3D11Texture2D* t, uint32_t px) {
    std::fill(img.begin(), img.end(), px);
    ctx->UpdateSubresource(t, 0, nullptr, img.data(), w * 4, 0);
  };
  int bad = 0;
  double cpuMs = 0, maxCpuMs = 0, part[3] = {0, 0, 0};
  for (int f = 0; f < frames; f++) {
    const int parity = f & 1;
    // the ingest: this frame's value into ring[e][parity] (the other parity keeps the previous frame)
    const uint32_t v = (uint32_t)((f * 37) & 0xff);
    for (int e = 0; e < 2; e++) fill(ring[e][parity].Get(), 0xff000000u | (v << 16) | ((v ^ 0x55) << 8) | (uint32_t)(e * 100));
    ctx->Flush();  // the ingest is submitted before the hand-over, as in the bridge (ingestEyePair flushes)
    auto t0 = std::chrono::steady_clock::now();
    const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
    ctx4->Signal(st.fence11(), v1);
    ctx->Flush();
    auto t1 = std::chrono::steady_clock::now();
    if (!st.blend(*target, v1, v2)) { printf("  blend failed at frame %d\n", f); return false; }
    auto t2 = std::chrono::steady_clock::now();
    ctx4->Wait(st.fence11(), v2);
    ctx->Flush();
    auto t3 = std::chrono::steady_clock::now();
    auto msOf = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    double ms = msOf(t0, t3);
    part[0] += msOf(t0, t1);
    part[1] += msOf(t1, t2);
    part[2] += msOf(t2, t3);
    if (pace) Sleep(11);  // as the driver: one app frame at most every ~11 ms
    cpuMs += ms;
    if (ms > maxCpuMs) maxCpuMs = ms;
    // check the first and every 50th frame (reading back makes the CPU wait, the others run free)
    if (f >= 1 && (f == 1 || f % 50 == 0 || f == frames - 1)) {
      for (int e = 0; e < 2; e++) {
        ctx->CopyResource(staging.Get(), blend[e].Get());
        D3D11_MAPPED_SUBRESOURCE m;
        if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
        const uint32_t vp = (uint32_t)(((f - 1) * 37) & 0xff);
        const uint8_t* px = (const uint8_t*)m.pData + (size_t)(h / 2) * m.RowPitch + (w / 3) * 4;
        int exp[3] = {(int)(e * 100), (int)(((v ^ 0x55) + (vp ^ 0x55)) / 2.0 + 0.5), (int)((v + vp) / 2.0 + 0.5)};
        for (int c = 0; c < 3; c++)
          if (abs(px[c] - exp[c]) > 1) {
            if (bad < 8) printf("  frame %d eye %d byte %d: got %d expected %d\n", f, e, c, px[c], exp[c]);
            bad++;
          }
        if (px[3] != 255) bad++;
        ctx->Unmap(staging.Get(), 0);
      }
    }
  }
  printf("  %ux%u fmt %u%s: %d frames, CPU per hand-over avg %.3f ms max %.3f ms (signal %.3f, blend %.3f, wait %.3f), mismatches %d\n",
         w, h, (unsigned)view, pace ? " paced 11 ms" : " back to back", frames, cpuMs / frames, maxCpuMs, part[0] / frames,
         part[1] / frames, part[2] / frames, bad);
  st.shutdown();
  for (auto& r : ringNt) for (HANDLE x : r) CloseHandle(x);
  for (HANDLE x : blendNt) CloseHandle(x);
  return bad == 0;
}

static std::vector<uint8_t> readFile(const std::string& p) {
  std::vector<uint8_t> v;
  if (FILE* f = fopen(p.c_str(), "rb")) {
    fseek(f, 0, SEEK_END);
    v.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    v.resize(fread(v.data(), 1, v.size(), f));
    fclose(f);
  }
  return v;
}

// fg: the driver's path end to end (shared textures, shared fence, the engine loaded on the worker thread) on the
// verification pair of a capture, against `vrfgbench --cap <cap> --verify --dump <ref>` (prev.rgba, cur.rgba,
// out_e0.rgba). The engine here ingests the 8-bit textures while --verify feeds the float inputs, so the outputs
// differ by the input quantisation only: a small mean difference is the pass.
// fg + sr (--fgsr, 2026-12-05): the same with the 2x target: FG writes mid (checked as above), SR upscales it into
// out (checked against mid: the 2x2 means of out stay near mid), and real frames are upscaled in between.
static bool runFg(ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::string& cap, const std::string& ref, UINT w, UINT h,
                  const std::string& srDir = {}) {
  const bool sr = !srDir.empty();
  const UINT ow = sr ? w * 2 : w, oh = sr ? h * 2 : h;
  auto prev = readFile(ref + "/prev.rgba"), cur = readFile(ref + "/cur.rgba"), want = readFile(ref + "/out_e0.rgba");
  if (prev.size() != (size_t)w * h * 4 || cur.size() != prev.size() || want.size() != prev.size()) {
    printf("  reference images missing or not %ux%u\n", w, h);
    return false;
  }
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  ctx->QueryInterface(IID_PPV_ARGS(&ctx4));
  ComPtr<ID3D11Texture2D> ring[2][2], blend[2], mid[2], staging, stagingOut;
  HANDLE ringNt[2][2] = {}, blendNt[2] = {}, midNt[2] = {};
  auto make = [&](UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt, UINT tw, UINT th) {
    D3D11_TEXTURE2D_DESC td{tw, th, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    ComPtr<IDXGIResource1> r1;
    return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
           SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
  };
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (!make(D3D11_BIND_SHADER_RESOURCE, ring[e][p], ringNt[e][p], w, h)) return false;
    if (!make(D3D11_BIND_UNORDERED_ACCESS, blend[e], blendNt[e], ow, oh)) return false;
    if (sr && !make(D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, mid[e], midNt[e], w, h)) return false;
    ctx->UpdateSubresource(ring[e][0].Get(), 0, nullptr, prev.data(), w * 4, 0);
    ctx->UpdateSubresource(ring[e][1].Get(), 0, nullptr, cur.data(), w * 4, 0);
  }
  D3D11_TEXTURE2D_DESC sd{w, h, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) return false;
  sd.Width = ow;
  sd.Height = oh;
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &stagingOut))) return false;
  auto target = st.open(ringNt, blendNt, w, h, ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM, sr ? midNt : nullptr);
  if (!target) return false;
  auto t0 = std::chrono::steady_clock::now();
  st.startFg(cap, -1.0f);
  if (sr) st.startSr(srDir);
  while (!st.fgReady() && !st.fgFailed()) Sleep(10);
  while (sr && !st.srReady() && !st.srFailed()) Sleep(10);
  if (sr && !st.srReady()) return false;
  printf("  engine load on the worker thread: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (!st.fgReady()) return false;
  // three frames as --verify runs (SPIRE carries the previous flow), cur = ring[1]
  double cpuMax = 0;
  for (int k = 0; k < 3; k++) {
    ctx->Flush();
    auto a = std::chrono::steady_clock::now();
    const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
    ctx4->Signal(st.fence11(), v1);
    ctx->Flush();
    if (!st.interpolate(*target, 1, 0.5f, v1, v2)) { printf("  interpolate failed\n"); return false; }
    ctx4->Wait(st.fence11(), v2);
    ctx->Flush();
    cpuMax = std::max(cpuMax, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
  }
  int bad = 0;
  std::vector<uint8_t> midPx((size_t)w * h * 4);
  for (int e = 0; e < 2; e++) {
    ctx->CopyResource(staging.Get(), sr ? mid[e].Get() : blend[e].Get());
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    for (UINT y = 0; y < h; y++) memcpy(midPx.data() + (size_t)y * w * 4, (const uint8_t*)m.pData + (size_t)y * m.RowPitch, w * 4);
    double sum = 0;
    int mx = 0;
    size_t over8 = 0;
    for (UINT y = 0; y < h; y++) {
      const uint8_t* g = (const uint8_t*)m.pData + (size_t)y * m.RowPitch;
      const uint8_t* r = want.data() + (size_t)y * w * 4;
      for (UINT i = 0; i < w * 4; i++) {
        if ((i & 3) == 3) continue;
        int d = abs((int)g[i] - (int)r[i]);
        sum += d;
        mx = std::max(mx, d);
        over8 += d > 8;
      }
    }
    ctx->Unmap(staging.Get(), 0);
    const double mean = sum / ((double)w * h * 3);
    printf("  fg eye %d vs --verify output: mean |diff| %.3f / 255, max %d, >8: %zu of %zu (CPU per hand-over max %.3f ms)\n", e,
           mean, mx, over8, (size_t)w * h * 3, cpuMax);
    if (mean > 1.0) bad++;
    if (sr) {  // out (2w x 2h) against mid: 2x2 means
      ctx->CopyResource(stagingOut.Get(), blend[e].Get());
      if (FAILED(ctx->Map(stagingOut.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
      double s2 = 0;
      for (UINT y = 0; y < h; y++)
        for (UINT x = 0; x < w; x++)
          for (int c = 0; c < 3; c++) {
            const uint8_t* o = (const uint8_t*)m.pData;
            const size_t rp = m.RowPitch;
            const double avg = (o[(2 * y) * rp + (2 * x) * 4 + c] + o[(2 * y) * rp + (2 * x + 1) * 4 + c] +
                                o[(2 * y + 1) * rp + (2 * x) * 4 + c] + o[(2 * y + 1) * rp + (2 * x + 1) * 4 + c]) / 4.0;
            s2 += std::fabs(avg - midPx[((size_t)y * w + x) * 4 + c]);
          }
      ctx->Unmap(stagingOut.Get(), 0);
      const double m2 = s2 / ((double)w * h * 3);
      printf("  sr eye %d: 2x2 means of out vs mid: mean |diff| %.3f / 255\n", e, m2);
      if (m2 > 3.0) bad++;
    }
  }
  // steady state: 200 more hand-overs paced at 11 ms, alternating parity as the bridge does
  double sum = 0, mx = 0;
  for (int k = 0; k < 200; k++) {
    ctx->Flush();
    auto a = std::chrono::steady_clock::now();
    const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
    ctx4->Signal(st.fence11(), v1);
    ctx->Flush();
    if (!st.interpolate(*target, k & 1, 0.5f, v1, v2)) { printf("  interpolate failed\n"); return false; }
    ctx4->Wait(st.fence11(), v2);
    ctx->Flush();
    if (sr) {  // the real frame, upscaled, as the bridge's second Present
      const uint64_t v3 = st.nextValue(), v4 = st.nextValue();
      ctx4->Signal(st.fence11(), v3);
      ctx->Flush();
      if (!st.upscaleRing(*target, k & 1, v3, v4)) { printf("  upscaleRing failed\n"); return false; }
      ctx4->Wait(st.fence11(), v4);
      ctx->Flush();
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    sum += ms;
    mx = std::max(mx, ms);
    Sleep(11);
  }
  printf("  fg%s steady state: CPU per hand-over avg %.3f ms max %.3f ms (200 frames, paced 11 ms)\n", sr ? "+sr" : "", sum / 200, mx);
  double fgOnly = 0.0, srOnly = 0.0;
  const bool hasFg = st.lastFgOnlyMs(fgOnly);
  const bool hasSr = sr ? st.lastSrOnlyMs(srOnly) : false;
  printf("  pure engine-only GPU times: fg lastFgOnlyMs=%s (%.3f ms), sr lastSrOnlyMs=%s (%.3f ms)\n",
         hasFg ? "ok" : "false", fgOnly, hasSr ? "ok" : "false", srOnly);
  st.shutdown();
  for (auto& r : ringNt) for (HANDLE x : r) CloseHandle(x);
  for (HANDLE x : blendNt) CloseHandle(x);
  for (HANDLE x : midNt)
    if (x) CloseHandle(x);
  return bad == 0;
}

// FG and SR together on a moving picture (--fgsrlive, 2026-12-29), no reference files: every frame is interpolated and
// upscaled in one submit, then the real frame is upscaled, as the bridge does. Both outputs are compared with the same
// picture drawn at the output size (the generated one at the half way position); the still frame is the baseline. Run it
// with AF_SR_PATH=matrix and =compat, and compare the two dumps.
static bool runFgSrLive(ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::string& fgModel, const std::string& srDir,
                        UINT w, UINT h, UINT ow, UINT oh, bool bgra, const std::string& dump) {
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  ctx->QueryInterface(IID_PPV_ARGS(&ctx4));
  const DXGI_FORMAT tless = bgra ? DXGI_FORMAT_B8G8R8A8_TYPELESS : DXGI_FORMAT_R8G8B8A8_TYPELESS;
  ComPtr<ID3D11Texture2D> ring[2][2], outTex[2], mid[2], staging;
  HANDLE ringNt[2][2] = {}, outNt[2] = {}, midNt[2] = {};
  auto make = [&](UINT tw, UINT th, UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt) {
    D3D11_TEXTURE2D_DESC td{tw, th, 1, 1, tless, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    ComPtr<IDXGIResource1> r1;
    return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
           SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
  };
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (!make(w, h, D3D11_BIND_SHADER_RESOURCE, ring[e][p], ringNt[e][p])) return false;
    if (!make(ow, oh, D3D11_BIND_UNORDERED_ACCESS, outTex[e], outNt[e]) ||
        !make(w, h, D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE, mid[e], midNt[e])) return false;
  }
  D3D11_TEXTURE2D_DESC sd{ow, oh, 1, 1, tless, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) return false;
  auto target = st.open(ringNt, outNt, w, h, ow, oh, bgra ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM, midNt, 1);
  if (!target) return false;
  st.startFg(fgModel, -1.0f, "vulkan");
  st.startSr(srDir);
  const auto t0 = std::chrono::steady_clock::now();
  while ((!st.srReady() || !st.fgReady()) && !st.srFailed() && !st.fgFailed()) {
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) { printf("  loading timed out\n"); return false; }
    Sleep(10);
  }
  if (!st.srReady() || !st.fgReady()) { printf("  not ready: sr %d fg %d\n", st.srReady(), st.fgReady()); return false; }

  const double stepX = 6.0, stepY = 2.0;  // input px per frame
  // smooth waves and slanted stripes with soft edges; s = samples per input px
  auto draw = [&](std::vector<uint32_t>& img, UINT iw, UINT ih, double frameNo) {
    img.resize((size_t)iw * ih);
    for (UINT y = 0; y < ih; y++)
      for (UINT x = 0; x < iw; x++) {
        const double u = (x + 0.5) * w / iw + stepX * frameNo, v = (y + 0.5) * h / ih + stepY * frameNo;
        const double a = 0.5 + 0.35 * std::sin(u * 0.021 + 0.5 * std::sin(v * 0.013)), c = 0.5 + 0.35 * std::sin(v * 0.017 + u * 0.005);
        const double s = 0.5 + 0.5 * std::tanh(std::sin(u * 0.05 + v * 0.02) * 10.0);
        const uint32_t p0 = (uint32_t)(255 * (0.25 + 0.6 * a * s)), p1 = (uint32_t)(255 * (0.2 + 0.7 * c)), p2 = (uint32_t)(255 * (0.8 - 0.5 * a));
        img[(size_t)y * iw + x] = p0 | (p1 << 8) | (p2 << 16) | 0xff000000u;
      }
  };
  std::vector<uint32_t> img, got[2], want[2];
  const float toPrev[2][9] = {{1, 0, (float)(stepX * ow / w), 0, 1, (float)(stepY * oh / h), 0, 0, 1},
                              {1, 0, (float)(stepX * ow / w), 0, 1, (float)(stepY * oh / h), 0, 0, 1}};
  auto read = [&](std::vector<uint32_t>& o) {
    ctx->CopyResource(staging.Get(), outTex[1].Get());
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    o.resize((size_t)ow * oh);
    for (UINT y = 0; y < oh; y++) memcpy(&o[(size_t)y * ow], (const uint8_t*)m.pData + (size_t)y * m.RowPitch, ow * 4);
    ctx->Unmap(staging.Get(), 0);
    return true;
  };
  const int frames = 12;
  for (int k = 0; k < frames; k++) {
    draw(img, w, h, k);
    for (int e = 0; e < 2; e++) ctx->UpdateSubresource(ring[e][k & 1].Get(), 0, nullptr, img.data(), w * 4, 0);
    for (int pass = k ? 0 : 1; pass < 2; pass++) {  // generated (from the second frame on), then real
      st.setSrMotion(toPrev, k == 0);
      const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
      ctx4->Signal(st.fence11(), v1);
      ctx->Flush();
      const bool ok = pass == 0 ? st.interpolate(*target, k & 1, 0.5f, v1, v2) : st.upscaleRing(*target, k & 1, v1, v2);
      if (!ok || !st.lastSubmittedSr()) { printf("  frame %d pass %d failed\n", k, pass); return false; }
      ctx4->Wait(st.fence11(), v2);
      ctx->Flush();
      if (k == frames - 1 && !read(got[pass])) return false;
    }
  }
  draw(want[0], ow, oh, frames - 1.5);
  draw(want[1], ow, oh, frames - 1);
  double mean[2] = {};
  for (int p = 0; p < 2; p++) {
    double s = 0, n = 0;
    for (UINT y = oh / 16; y < oh - oh / 16; y++)
      for (UINT x = ow / 16; x < ow - ow / 16; x++)
        for (int c = 0; c < 3; c++, n++)
          s += std::abs((int)((got[p][(size_t)y * ow + x] >> (8 * c)) & 255) - (int)((want[p][(size_t)y * ow + x] >> (8 * c)) & 255));
    mean[p] = s / n;
  }
  double noFg = 0, cnt = 0;  // the real frame against the generated one's target: what no interpolation would give
  for (size_t i = 0; i < got[1].size(); i++)
    for (int c = 0; c < 3; c++, cnt++) noFg += std::abs((int)((got[1][i] >> (8 * c)) & 255) - (int)((want[0][i] >> (8 * c)) & 255));
  noFg /= cnt;
  printf("  %ux%u -> %ux%u%s: generated mean |err| %.3f/255 (the real frame there: %.3f), real %.3f/255\n", w, h, ow, oh,
         bgra ? " BGRA" : "", mean[0], noFg, mean[1]);
  double fgMs = 0, srMs = 0;
  st.lastFgOnlyMs(fgMs);
  st.lastSrOnlyMs(srMs);
  printf("  GPU, last frame: fg %.3f ms, sr %.3f ms (unpaced clocks)\n", fgMs, srMs);
  if (!dump.empty())
    if (FILE* f = fopen(dump.c_str(), "wb")) {
      for (auto& g : got) fwrite(g.data(), 4, g.size(), f);
      fclose(f);
    }
  st.shutdown();
  for (auto& r2 : ringNt) for (HANDLE x : r2) CloseHandle(x);
  for (int e = 0; e < 2; e++) { CloseHandle(outNt[e]); CloseHandle(midNt[e]); }
  return mean[0] < 3.0 && mean[1] < 3.0 && mean[0] < noFg * 0.6;
}

// fg reload (--fgreload, 2026-12-06): the eye size changes in SteamVR, the bridge's new size slot asks for another
// capture name (another network size) every frame, and the stage drops the engine and loads it again for that size
// after kFgReloadFrames frames. Then back to the first size: the first slot's Target adds its texture set again.
static bool runFgReload(ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::string& cap1, UINT w1, UINT h1,
                        const std::string& cap2, UINT w2, UINT h2) {
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  ctx->QueryInterface(IID_PPV_ARGS(&ctx4));
  struct Slot {
    UINT w, h;
    ComPtr<ID3D11Texture2D> ring[2][2], out[2];
    HANDLE ringNt[2][2] = {}, outNt[2] = {};
    std::shared_ptr<D3D12Stage::Target> t;
  } slots[2];
  slots[0].w = w1; slots[0].h = h1; slots[1].w = w2; slots[1].h = h2;
  for (auto& sl : slots) {
    auto make = [&](UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt) {
      D3D11_TEXTURE2D_DESC td{sl.w, sl.h, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                              D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
      ComPtr<IDXGIResource1> r1;
      return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
             SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
    };
    std::vector<uint32_t> img((size_t)sl.w * sl.h);
    for (int e = 0; e < 2; e++) {
      for (int p = 0; p < 2; p++) {
        if (!make(D3D11_BIND_SHADER_RESOURCE, sl.ring[e][p], sl.ringNt[e][p])) return false;
        for (UINT y = 0; y < sl.h; y++)
          for (UINT x = 0; x < sl.w; x++) img[(size_t)y * sl.w + x] = 0xff000000u | (((x + 8 * p) * 255 / sl.w) << 8) | (y * 255 / sl.h);
        ctx->UpdateSubresource(sl.ring[e][p].Get(), 0, nullptr, img.data(), sl.w * 4, 0);
      }
      if (!make(D3D11_BIND_UNORDERED_ACCESS, sl.out[e], sl.outNt[e])) return false;
    }
    sl.t = st.open(sl.ringNt, sl.outNt, sl.w, sl.h, DXGI_FORMAT_R8G8B8A8_UNORM);
    if (!sl.t) return false;
  }
  // one bridge frame: startFg with the slot's capture, then interpolate when the engine is ready
  auto frame = [&](Slot& sl, const std::string& cap, int k) -> int {  // 1 generated, 0 not (loading), -1 error
    st.startFg(cap, -1.0f);
    if (st.fgFailed()) return -1;
    if (!st.fgReady()) return 0;
    ctx->Flush();
    const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
    ctx4->Signal(st.fence11(), v1);
    ctx->Flush();
    if (!st.interpolate(*sl.t, k & 1, 0.5f, v1, v2)) return -1;
    ctx4->Wait(st.fence11(), v2);
    ctx->Flush();
    return 1;
  };
  struct Phase { int slot; const std::string* cap; };
  const Phase phases[3] = {{0, &cap1}, {1, &cap2}, {0, &cap1}};
  for (const Phase& ph : phases) {
    Slot& sl = slots[ph.slot];
    int k = 0, gen = 0, notGen = 0, pre = 0;  // pre: generated by the engine of the last phase, before the reload
    auto t0 = std::chrono::steady_clock::now();
    // until 30 frames were generated (loading takes a few seconds: frames go out without FG meanwhile)
    while (gen < 30) {
      const int r = frame(sl, *ph.cap, k++);
      if (r < 0) { printf("  fg failed (%ux%u, %s)\n", sl.w, sl.h, ph.cap->c_str()); return false; }
      if (r) (notGen ? gen : pre)++; else notGen++;
      Sleep(11);
      if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) { printf("  timed out\n"); return false; }
    }
    printf("  %ux%u with %s: %d frames by the previous engine, %d not generated (loading), then 30 generated; fgSet %d gen %u\n",
           sl.w, sl.h, ph.cap->c_str(), pre, notGen, sl.t->fgSet, sl.t->fgGen);
  }
  st.shutdown();
  for (auto& sl : slots) {
    for (auto& r : sl.ringNt) for (HANDLE x : r) CloseHandle(x);
    for (HANDLE x : sl.outNt) CloseHandle(x);
  }
  return true;
}

static bool runSr(ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::string& srDir, const std::string& vecIn,
                  const std::string& vecOut, UINT w, UINT h, UINT dw = 0, UINT dh = 0) {
  auto inBytes = readFile(vecIn), wantBytes = readFile(vecOut);
  if (inBytes.size() != (size_t)w * h * 4 || wantBytes.size() != (size_t)(w * 2) * (h * 2) * 3 * sizeof(float)) {
    printf("  SR vector files missing or unexpected size (in=%zu out=%zu)\n", inBytes.size(), wantBytes.size());
    return false;
  }
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  ctx->QueryInterface(IID_PPV_ARGS(&ctx4));

  // dw x dh (2026-12-06): SR at 2x, then resampled down to it on D3D12; checked against the same resample of the
  // reference 2x output on the CPU
  const bool down = dw && dh;
  const UINT ow = down ? dw : w * 2, oh = down ? dh : h * 2;
  ComPtr<ID3D11Texture2D> ring[2][2], outTex[2], staging;
  HANDLE ringNt[2][2] = {}, outNt[2] = {};
  auto make = [&](UINT tw, UINT th, UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt) {
    D3D11_TEXTURE2D_DESC td{tw, th, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    ComPtr<IDXGIResource1> r1;
    return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
           SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
  };
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (!make(w, h, D3D11_BIND_SHADER_RESOURCE, ring[e][p], ringNt[e][p])) return false;
    if (!make(ow, oh, D3D11_BIND_UNORDERED_ACCESS, outTex[e], outNt[e])) return false;
    ctx->UpdateSubresource(ring[e][0].Get(), 0, nullptr, inBytes.data(), w * 4, 0);
    ctx->UpdateSubresource(ring[e][1].Get(), 0, nullptr, inBytes.data(), w * 4, 0);
  }
  D3D11_TEXTURE2D_DESC sd{ow, oh, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) return false;
  auto target = st.open(ringNt, outNt, w, h, ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 1);
  if (!target) return false;
  auto t0 = std::chrono::steady_clock::now();
  st.startSr(srDir);
  while (!st.srReady() && !st.srFailed()) Sleep(10);
  printf("  SR engine load on worker thread: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (!st.srReady()) return false;

  ctx->Flush();
  const uint64_t v1 = st.nextValue(), v2 = st.nextValue();
  ctx4->Signal(st.fence11(), v1);
  ctx->Flush();
  if (!st.upscaleRing(*target, 0, v1, v2)) { printf("  upscaleRing failed\n"); return false; }
  ctx4->Wait(st.fence11(), v2);
  ctx->Flush();

  int bad = 0;
  const float* want = (const float*)wantBytes.data();
  std::vector<float> wantDown;
  if (down) {  // kDown12 on the CPU: tent of half-width = scale, linear light
    const UINT sw = 2 * w, sh = 2 * h;
    const double sx = (double)sw / ow, sy = (double)sh / oh, rx = std::max(sx, 1.0), ry = std::max(sy, 1.0);
    auto lin = [](double c) { c = std::clamp(c, 0.0, 1.0); return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
    auto enc = [](double c) { c = std::clamp(c, 0.0, 1.0); return c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; };
    // the GPU reads the 8-bit 2x texture: quantize first
    std::vector<double> l((size_t)sw * sh * 3);
    for (size_t i = 0; i < l.size(); i++) l[i] = lin(std::round(std::clamp(want[i], 0.0f, 1.0f) * 255.0) / 255.0);
    wantDown.resize((size_t)ow * oh * 3);
    for (UINT y = 0; y < oh; y++)
      for (UINT x = 0; x < ow; x++) {
        const double cx = (x + 0.5) * sx, cy = (y + 0.5) * sy;
        double acc[3] = {0, 0, 0}, ws = 0;
        for (int yy = (int)std::floor(cy - ry); yy <= (int)std::ceil(cy + ry); yy++) {
          const double wy = std::max(0.0, 1.0 - std::fabs(yy + 0.5 - cy) / ry);
          if (wy <= 0) continue;
          const int py = std::clamp(yy, 0, (int)sh - 1);
          for (int xx = (int)std::floor(cx - rx); xx <= (int)std::ceil(cx + rx); xx++) {
            const double wx = std::max(0.0, 1.0 - std::fabs(xx + 0.5 - cx) / rx);
            if (wx <= 0) continue;
            const int px = std::clamp(xx, 0, (int)sw - 1);
            for (int c = 0; c < 3; c++) acc[c] += wx * wy * l[((size_t)py * sw + px) * 3 + c];
            ws += wx * wy;
          }
        }
        for (int c = 0; c < 3; c++) wantDown[((size_t)y * ow + x) * 3 + c] = (float)enc(acc[c] / ws);
      }
    want = wantDown.data();
  }
  for (int e = 0; e < 2; e++) {
    ctx->CopyResource(staging.Get(), outTex[e].Get());
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    double sum = 0.0, mx = 0.0;
    size_t over2 = 0;
    for (UINT y = 0; y < oh; y++) {
      const uint8_t* g = (const uint8_t*)m.pData + (size_t)y * m.RowPitch;
      for (UINT x = 0; x < ow; x++) {
        size_t pIdx = (size_t)y * ow + x;
        for (int c = 0; c < 3; c++) {
          double wv = std::clamp(want[pIdx * 3 + c], 0.0f, 1.0f) * 255.0;
          double d = std::fabs((double)g[x * 4 + c] - wv);
          sum += d;
          mx = std::max(mx, d);
          over2 += d > 2.0;
        }
      }
    }
    ctx->Unmap(staging.Get(), 0);
    double mean = sum / ((double)ow * oh * 3);
    printf("  sr eye %d %ux%u -> %ux%u: mean |err| %.3f/255, max %.2f/255, >2/255: %zu of %zu\n",
           e, w, h, ow, oh, mean, mx, over2, (size_t)ow * oh * 3);
    if (mean >= (down ? 0.6 : 1.2)) bad++;
  }
  if (down) {  // steady state cost of SR + resample
    double sum = 0, mx = 0, d12Sum = 0, d12Max = 0;
    int d12N = 0;
    for (int k = 0; k < 100; k++) {
      ctx->Flush();
      auto a = std::chrono::steady_clock::now();
      const uint64_t a1 = st.nextValue(), a2 = st.nextValue();
      ctx4->Signal(st.fence11(), a1);
      ctx->Flush();
      if (!st.upscaleRing(*target, k & 1, a1, a2)) { printf("  upscaleRing failed\n"); return false; }
      ctx4->Wait(st.fence11(), a2);
      ctx->Flush();
      sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      Sleep(11);
      double g = 0, w = 0;
      if (st.srPassTimes(a2, g, w) == 1) {
        d12Sum += g;
        d12Max = std::max(d12Max, g);
        d12N++;
      }
    }
    if (d12N) printf("  srPassTimes (stage timestamps, SR + resample): avg %.3f ms, max %.3f ms (%d frames)\n", d12Sum / d12N, d12Max, d12N);
    double t[4];
    if (st.lastSrTimes(t)) printf("  last SR pass GPU total %.3f ms (engine timestamps)\n", t[3]);
    printf("  sr + resample: CPU per hand-over avg %.3f ms (100 frames)\n", sum / 100);
  }
  st.shutdown();
  for (auto& r : ringNt) for (HANDLE x : r) CloseHandle(x);
  for (HANDLE x : outNt) CloseHandle(x);
  return bad == 0;
}

// 12/12 DispUNetSR straight to out (any scale): vec_in (steps x W x H RGBA8), vec_ref OW x OH x 3 f32
// (sr/native/ref_disp_rect.py); then the steady-state cost over 200 frames
static bool runDisp(ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::string& srDir, const std::string& vecIn,
                    const std::string& vecRef, UINT w, UINT h, UINT ow, UINT oh, bool srgbView,
                    const float jit0[2], const float jit1[2], const float histM[9]) {
  auto inBytes = readFile(vecIn), wantBytes = readFile(vecRef);
  const size_t frameBytes = (size_t)w * h * 4;
  if (frameBytes == 0 || inBytes.size() % frameBytes != 0 || wantBytes.size() != (size_t)ow * oh * 3 * sizeof(float)) {
    printf("  vector files missing or unexpected size (in=%zu ref=%zu)\n", inBytes.size(), wantBytes.size());
    return false;
  }
  const int steps = (int)(inBytes.size() / frameBytes);
  D3D12Stage st;
  if (!st.init(dev, [](const char* m) { printf("  [stage] %s\n", m); })) return false;
  ComPtr<ID3D11DeviceContext4> ctx4;
  ctx->QueryInterface(IID_PPV_ARGS(&ctx4));
  ComPtr<ID3D11Texture2D> ring[2][2], outTex[2], staging;
  HANDLE ringNt[2][2] = {}, outNt[2] = {};
  auto make = [&](UINT tw, UINT th, UINT bind, ComPtr<ID3D11Texture2D>& t, HANDLE& nt) {
    D3D11_TEXTURE2D_DESC td{tw, th, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0,
                            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    ComPtr<IDXGIResource1> r1;
    return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &t)) && SUCCEEDED(t.As(&r1)) &&
           SUCCEEDED(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt));
  };
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      if (!make(w, h, D3D11_BIND_SHADER_RESOURCE, ring[e][p], ringNt[e][p])) return false;
    if (!make(ow, oh, D3D11_BIND_UNORDERED_ACCESS, outTex[e], outNt[e])) return false;
    ctx->UpdateSubresource(ring[e][0].Get(), 0, nullptr, inBytes.data(), w * 4, 0);
    ctx->UpdateSubresource(ring[e][1].Get(), 0, nullptr, inBytes.data() + (steps > 1 ? frameBytes : 0), w * 4, 0);
  }
  D3D11_TEXTURE2D_DESC sd{ow, oh, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
  if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) return false;
  auto target = st.open(ringNt, outNt, w, h, ow, oh, srgbView ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM,
                        nullptr, 1);  // sr (also at 1x: ow == w)
  if (!target) return false;
  st.startSr(srDir);
  while (!st.srReady() && !st.srFailed()) Sleep(10);
  if (!st.srReady()) return false;
  const float identM[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  float stepM[2][9];
  memcpy(stepM[0], histM, sizeof stepM[0]);
  memcpy(stepM[1], histM, sizeof stepM[1]);
  auto frame = [&](int k, bool reset, float jx, float jy, bool useM) {
    st.setSrMotion(useM ? stepM : identM, reset, jx, jy);
    ctx->Flush();
    const uint64_t a1 = st.nextValue(), a2 = st.nextValue();
    ctx4->Signal(st.fence11(), a1);
    ctx->Flush();
    const bool ok = st.upscaleRing(*target, k & 1, a1, a2);
    ctx4->Wait(st.fence11(), a2);
    ctx->Flush();
    return ok ? a2 : 0;
  };
  for (int s = 0; s < steps; s++) {
    if (!frame(s, s == 0, s == 0 ? jit0[0] : jit1[0], s == 0 ? jit0[1] : jit1[1], s > 0)) {
      printf("  upscaleRing failed at step %d\n", s);
      return false;
    }
  }
  int bad = 0;
  const float* want = (const float*)wantBytes.data();
  for (int e = 0; e < 2; e++) {
    ctx->CopyResource(staging.Get(), outTex[e].Get());
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    double sum = 0.0, mx = 0.0;
    size_t over2 = 0;
    for (UINT y = 0; y < oh; y++) {
      const uint8_t* g = (const uint8_t*)m.pData + (size_t)y * m.RowPitch;
      for (UINT x = 0; x < ow; x++)
        for (int c = 0; c < 3; c++) {
          const double d = std::fabs((double)g[x * 4 + c] - std::clamp(want[((size_t)y * ow + x) * 3 + c], 0.0f, 1.0f) * 255.0);
          sum += d;
          mx = std::max(mx, d);
          over2 += d > 2.0;
        }
    }
    ctx->Unmap(staging.Get(), 0);
    const double mean = sum / ((double)ow * oh * 3);
    printf("  disp eye %d %ux%u -> %ux%u: mean |err| %.3f/255, max %.2f/255, >2/255: %zu of %zu\n", e, w, h, ow, oh,
           mean, mx, over2, (size_t)ow * oh * 3);
    if (mean >= 0.8) bad++;
  }
  double g12 = 0, g12Max = 0, cpu = 0;
  int n = 0;
  std::vector<double> gs;
  for (int k = 0; k < 200; k++) {
    auto a = std::chrono::steady_clock::now();
    const uint64_t v = frame(k, false, jit1[0], jit1[1], true);
    if (!v) { printf("  upscaleRing failed\n"); return false; }
    cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    Sleep(11);
    double g = 0, wt = 0;
    if (st.srPassTimes(v, g, wt) == 1) { gs.push_back(g); g12 += g; g12Max = std::max(g12Max, g); n++; }
  }
  std::sort(gs.begin(), gs.end());
  if (n) printf("  srPassTimes (stage timestamps): avg %.3f ms, median %.3f, max %.3f (%d frames)\n", g12 / n, gs[gs.size() / 2], g12Max, n);
  double t[4];
  if (st.lastSrTimes(t)) printf("  engine timestamps: base %.3f, entry..bottom %.3f, decoder+head %.3f, total %.3f ms\n", t[0], t[1], t[2], t[3]);
  printf("  CPU per hand-over avg %.3f ms\n", cpu / 200);
  st.shutdown();
  for (auto& r : ringNt) for (HANDLE x : r) CloseHandle(x);
  for (HANDLE x : outNt) CloseHandle(x);
  return bad == 0;
}

int main(int argc, char** argv) {
  //   af_interop_test [frames]
  //   af_interop_test --fg <capture dir> <vrfgbench --verify --dump dir> <W> <H>
  //   af_interop_test --sr <sr dir> <vec_in> <vec_out_q8> <W> <H> [<out W> <out H>]  (out < 2x: SR then resampled)
  //   af_interop_test --disp <disp dir> <vec_in> <vec_ref> <W> <H> <OW> <OH> [srgb]  (12/12 DispUNetSR, any scale)
  if (argc >= 9 && std::string(argv[1]) == "--disp") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<IDXGIFactory6> f;
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
        FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) ||
        FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
      return 2;
    bool srgb = false;
    float jit0[2] = {0, 0}, jit1[2] = {0, 0}, histM[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 9; i < argc; i++) {
      std::string a = argv[i];
      if (a == "srgb") srgb = true;
      else if (a == "--jit0" && i + 2 < argc) { jit0[0] = (float)atof(argv[++i]); jit0[1] = (float)atof(argv[++i]); }
      else if (a == "--jit1" && i + 2 < argc) { jit1[0] = (float)atof(argv[++i]); jit1[1] = (float)atof(argv[++i]); }
      else if (a == "--m" && i + 9 < argc) { for (int j = 0; j < 9; j++) histM[j] = (float)atof(argv[++i]); }
    }
    const bool ok = runDisp(dev.Get(), ctx.Get(), argv[2], argv[3], argv[4], (UINT)atoi(argv[5]), (UINT)atoi(argv[6]),
                            (UINT)atoi(argv[7]), (UINT)atoi(argv[8]), srgb, jit0, jit1, histM);
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
  }
  if (argc >= 7 && std::string(argv[1]) == "--sr") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<IDXGIFactory6> f;
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
        FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) ||
        FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
      return 2;
    const bool ok = runSr(dev.Get(), ctx.Get(), argv[2], argv[3], argv[4], (UINT)atoi(argv[5]), (UINT)atoi(argv[6]),
                          argc >= 9 ? (UINT)atoi(argv[7]) : 0, argc >= 9 ? (UINT)atoi(argv[8]) : 0);
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
  }
  //   af_interop_test --fgreload <capture dir 1> <W1> <H1> <capture dir 2> <W2> <H2>   (dirs need not exist: name only)
  if (argc >= 8 && std::string(argv[1]) == "--fgreload") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<IDXGIFactory6> f;
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
        FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) ||
        FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
      return 2;
    const bool ok = runFgReload(dev.Get(), ctx.Get(), argv[2], (UINT)atoi(argv[3]), (UINT)atoi(argv[4]), argv[5],
                                (UINT)atoi(argv[6]), (UINT)atoi(argv[7]));
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
  }
  //   af_interop_test --fgsrlive <fg model> <sr dir> <W> <H> <OW> <OH> [bgra] [dump <file>]
  if (argc >= 8 && std::string(argv[1]) == "--fgsrlive") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<IDXGIFactory6> f;
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
        FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) ||
        FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
      return 2;
    bool bgra = false;
    std::string dump;
    for (int i = 8; i < argc; i++) {
      if (std::string(argv[i]) == "bgra") bgra = true;
      else if (std::string(argv[i]) == "dump" && i + 1 < argc) dump = argv[++i];
    }
    const bool ok = runFgSrLive(dev.Get(), ctx.Get(), argv[2], argv[3], (UINT)atoi(argv[4]), (UINT)atoi(argv[5]),
                                (UINT)atoi(argv[6]), (UINT)atoi(argv[7]), bgra, dump);
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
  }
  //   af_interop_test --fgsr <capture dir> <vrfgbench --verify --dump dir> <sr dir> <W> <H>
  if (argc >= 6 && (std::string(argv[1]) == "--fg" || (argc >= 7 && std::string(argv[1]) == "--fgsr"))) {
    const bool fgsr = std::string(argv[1]) == "--fgsr";
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<IDXGIFactory6> f;
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
        FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) ||
        FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
      return 2;
    const bool ok = fgsr ? runFg(dev.Get(), ctx.Get(), argv[2], argv[3], (UINT)atoi(argv[5]), (UINT)atoi(argv[6]), argv[4])
                         : runFg(dev.Get(), ctx.Get(), argv[2], argv[3], (UINT)atoi(argv[4]), (UINT)atoi(argv[5]));
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
  }
  const int frames = argc > 1 ? atoi(argv[1]) : 300;
  ComPtr<IDXGIFactory6> f;
  ComPtr<IDXGIAdapter1> ad;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) ||
      FAILED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))))
    return 2;
  // same device creation as D3D11Bridge::init
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
  if (FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fls, 2, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) return 2;
  bool ok = true;
  printf("R8G8B8A8 (bytes R,G,B):\n");
  ok &= runCase(dev.Get(), ctx.Get(), DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, 2688, 2688, frames, false);
  ok &= runCase(dev.Get(), ctx.Get(), DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, 2688, 2688, frames, true);
  printf("B8G8R8A8 (bytes B,G,R):\n");
  ok &= runCase(dev.Get(), ctx.Get(), DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM, 2688, 2688, frames, true);
  printf(ok ? "OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
