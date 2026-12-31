#include "native_disp_unet_engine.h"

#include "json.h"
#include "paths.h"
#include "native_disp_unet_shaders.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace af {

namespace {

std::vector<uint8_t> readBin(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("NativeDispUnetEngine: cannot open " + utf8Of(p.native()));
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

std::wstring defaultCacheDir() {
  wchar_t buf[MAX_PATH] = {};
  DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
  if (n > 0 && n < MAX_PATH) {
    std::wstring base = std::wstring(buf) + L"\\AmplifiedFrames";
    CreateDirectoryW(base.c_str(), nullptr);
    return base + L"\\dxil_cache";
  }
  return L"dxil_cache";
}

bool truthy(const Json& j) { return (j.t == Json::Bool && j.b) || (j.t == Json::Num && j.n != 0); }

/** The SRV / UAV format for a ring / output texture: the non-sRGB form (the net works on the sRGB-encoded values) */
DXGI_FORMAT plainFormat(DXGI_FORMAT f) {
  switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    default: return f;
  }
}

bool linearFormat(DXGI_FORMAT f) {
  return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT || f == DXGI_FORMAT_R11G11B10_FLOAT;
}

}  // namespace

void NativeDispUnetEngine::load() {
  const fs::path dir = pathOf(cfg.modelDir);
  {
    auto b = readBin(dir / "meta.json");
    metaText.assign(b.begin(), b.end());
  }
  auto meta = Json::parse(metaText);
  if (meta["arch"].str() != "disp_unet") throw std::runtime_error("NativeDispUnetEngine: expected arch disp_unet");
  const Json& c = meta["cfg"];
  const bool hasHist = truthy(meta["hist"]);
  const std::string histMode = meta["hist_mode"].str().empty()
                                   ? (c["hist_mode"].str().empty() ? "img" : c["hist_mode"].str())
                                   : meta["hist_mode"].str();
  histDiff = hasHist && histMode == "diff";
  if ((hasHist && !histDiff) || truthy(meta["raw_head"]) || truthy(c["lr_in"]) || meta["feat"].str() != "none")
    throw std::runtime_error("NativeDispUnetEngine: unsupported hist / raw_head / lr_in / feat");
  luma = truthy(meta["luma"]);
  if (histDiff && luma) throw std::runtime_error("NativeDispUnetEngine: hist_mode diff supports RGB only");
  f2 = (int)c["f2"].i64();
  f4 = (int)c["f4"].i64();
  nEnc = (int)c["n_enc"].i64();
  nBot = (int)c["n_bot"].i64();
  if (f2 % 4 || f4 % 4 || f2 > 32 || f4 > 32 || nBot < 1) throw std::runtime_error("NativeDispUnetEngine: unsupported shape");
  skip1 = c["skip_k"].i64(3) == 1;
  bilin = c["base"].str() == "bilinear";
  auto layerOf = [](const Json& j) {
    Layer l;
    l.w = (int)j["w"].i64(-1); l.b = (int)j["b"].i64(-1); l.a = (int)j["a"].i64(-1); l.t = (int)j["t"].i64(-1);
    l.q = (int)j["q"].i64(-1); l.s = (int)j["s"].i64(-1); l.o = (int)j["o"].i64(-1);
    return l;
  };
  layers.clear();
  for (auto& [k, v] : meta["layers"].o) layers[k] = layerOf(v);
  botR.clear();
  for (auto& e : meta["bot_r"].a) {
    std::map<std::string, Layer> m;
    for (int i = 0; i < nBot; i++) m["bot" + std::to_string(i)] = layerOf(e["bot" + std::to_string(i)]);
    botR.push_back({(float)e["r"].num(), m});
  }
  if (botR.empty()) throw std::runtime_error("NativeDispUnetEngine: meta has no bot_r (re-export with export_disp_unet.py)");
  weightsBin = readBin(dir / "weights.bin");
  if (const char* v = std::getenv("AF_DISP_I8")) i8 = v[0] == '1';
  decCur = !luma;
  if (const char* v = std::getenv("AF_DISP_DEC")) decCur = std::string(v) == "cur";
  if (cfg.cacheDir.empty()) cfg.cacheDir = defaultCacheDir();
}

void NativeDispUnetEngine::checkDeviceFeatures() {
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4));
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm));
  if (!o4.Native16BitShaderOpsSupported || sm.HighestShaderModel < D3D_SHADER_MODEL_6_6)
    throw std::runtime_error("NativeDispUnetEngine requires SM 6.6 and 16-bit shader ops");
}

void NativeDispUnetEngine::createDevice(const LUID* adapterLuid) {
  ComPtr<IDXGIAdapter1> ad;
  if (adapterLuid) {
    ComPtr<IDXGIFactory4> f;
    CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)));
    CK(f->EnumAdapterByLuid(*adapterLuid, IID_PPV_ARGS(&ad)));
  } else {
    ad = pickAdapter();
  }
  CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
  qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  D3D12_COMMAND_QUEUE_DESC qd{qtype, D3D12_COMMAND_QUEUE_PRIORITY_HIGH};
  CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
  fence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
  checkDeviceFeatures();
}

void NativeDispUnetEngine::adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type) {
  dev = d;
  q = queue;
  qtype = type;
  fence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
  checkDeviceFeatures();
}

void NativeDispUnetEngine::oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn) {
  ComPtr<ID3D12CommandAllocator> al;
  ComPtr<ID3D12GraphicsCommandList> c;
  CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&al)));
  CK(dev->CreateCommandList(0, qtype, al.Get(), nullptr, IID_PPV_ARGS(&c)));
  fn(c.Get());
  CK(c->Close());
  ID3D12CommandList* l[] = {c.Get()};
  q->ExecuteCommandLists(1, l);
  fence->wait(fence->signal(q.Get()));
}

void NativeDispUnetEngine::createResources() {
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  for (int i = 0; i < 2; i++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&alloc[i])));
  CK(dev->CreateCommandList(0, qtype, alloc[0].Get(), nullptr, IID_PPV_ARGS(&cl)));
  CK(cl->Close());
  uint64_t fq = 0;
  if (SUCCEEDED(q->GetTimestampFrequency(&fq)) && fq > 0) {
    gpuFreq = (double)fq;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * kTs};
    if (SUCCEEDED(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh))))
      tsRb = makeBuffer(dev.Get(), 2 * kTs * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
  }
  wBuf = makeBuffer(dev.Get(), weightsBin.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST);
  dummyR = makeBuffer(dev.Get(), 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
  dummyW = makeBuffer(dev.Get(), 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  totalGpuBytes += weightsBin.size();
  auto up = makeBuffer(dev.Get(), weightsBin.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* mp = nullptr;
  CK(up->Map(0, nullptr, &mp));
  memcpy(mp, weightsBin.data(), weightsBin.size());
  up->Unmap(0, nullptr);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    c->CopyBufferRegion(wBuf.Get(), 0, up.Get(), 0, weightsBin.size());
    D3D12_RESOURCE_BARRIER b[2] = {
        transition(wBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        transition(dummyR.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
    c->ResourceBarrier(2, b);
  });
  hlsl = native_disp_unet_shaders::dispUnetShadersHlsl();
}

ID3D12PipelineState* NativeDispUnetEngine::pso(std::vector<std::string> defs) {
  // luma (fuse): the decoder computes the output's Catmull-Rom itself from the input, as disp_unet_bench --dec fuse
  // --cell2 --fs8. cur (RGB by default): the base pass writes the RGB planes in fp16, the entry and the decoder read
  // them (--fs8 clamps the base's overshoot to [0, 1], max 25/255 off, and is no faster). 12/12: RGB fuse was slower
  // in the engine (decoder 0.74 -> 0.95 ms) though the bench's default build showed it -0.28 ms faster
  if (luma && !decCur) defs.insert(defs.end(), {"LUMA=1", "FS_U8=1", "BASE_RGB=0"});
  else defs.insert(defs.end(), {luma ? "LUMA=1" : "LUMA=0", "BASE_RGB=1"});
  defs.insert(defs.end(), {"ACC16=1", "NO_HEAD3", "PACK_R=0.25f", "SEP_IO=1"});
  if (skip1) defs.push_back("SKIP1=1");
  if (bilin) defs.push_back("BILIN=1");
  std::string key;
  for (auto& d : defs) key += d + ";";
  auto it = psos.find(key);
  if (it != psos.end()) return it->second.Get();
  std::vector<std::wstring> wd;
  wd.reserve(defs.size());
  for (auto& d : defs) wd.emplace_back(d.begin(), d.end());
  std::vector<const wchar_t*> args = {L"-O3", L"-enable-16bit-types", L"-HV", L"2021"};
  for (auto& d : wd) { args.push_back(L"-D"); args.push_back(d.c_str()); }
  auto dxil = dxc->compileCached(cfg.cacheDir, "disp_unet", hlsl, L"main", L"cs_6_6", args);
  if (!rs) CK(dev->CreateRootSignature(0, dxil.data(), dxil.size(), IID_PPV_ARGS(&rs)));
  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{rs.Get(), {dxil.data(), dxil.size()}};
  ComPtr<ID3D12PipelineState> p;
  CK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p)));
  psos[key] = p;
  return p.Get();
}

int NativeDispUnetEngine::addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2],
                                         ID3D12Resource* const extra[2], ID3D12Resource* const out[2], int w, int h,
                                         int outW, int outH, DXGI_FORMAT viewFmt) {
  if (w < 8 || h < 8 || outW < w || outH < h) throw std::runtime_error("NativeDispUnetEngine: needs out >= in");
  TexSet ts{};
  ts.w = w; ts.h = h; ts.outW = outW; ts.outH = outH;
  // the scale: the mean of the two axes (the HMD's recommended size keeps the ring's aspect up to rounding)
  const float r = 0.5f * ((float)outW / (float)w + (float)outH / (float)h);
  size_t bi = 0;
  for (size_t i = 1; i < botR.size(); i++)
    if (std::fabs(botR[i].first - r) < std::fabs(botR[bi].first - r)) bi = i;
  ts.r = botR[bi].first;
  const auto& bots = botR[bi].second;

  const uint32_t padW = (4 - outW % 4) % 4, padH = (4 - outH % 4) % 4;
  const uint32_t hw = (outW + padW) / 2, hh = (outH + padH) / 2, qw = hw / 2, qh = hh / 2;
  const uint32_t hplane = (hw + 2) * (hh + 2), qplane = (qw + 2) * (qh + 2);
  const uint32_t cs[12] = {(uint32_t)w, (uint32_t)h, (uint32_t)outW, (uint32_t)outH, hw, hh, hw + 2, hplane,
                           qw, qh, qw + 2, qplane};
  memcpy(ts.consts, cs, sizeof cs);
  const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  memcpy(ts.consts + 12, ident, sizeof ident);
  memcpy(ts.consts + 21, ident, sizeof ident);
  ts.consts[30] = ts.consts[31] = ts.consts[32] = 0;

  const DXGI_FORMAT vf = plainFormat(viewFmt);
  if (histDiff) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)outW, (UINT)outH, 1, 1, DXGI_FORMAT_R8_UNORM,
                           {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    for (int e = 0; e < 2; e++) {
      CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&ts.histRes[e])));
      totalGpuBytes += (size_t)outW * outH;
    }
  }

  // buffers (zeroed: the feature planes' borders stay zero): fs (4 planes: luma path; RGB uses 3), g0, g1 (f2), q0, q1 (f4)
  const uint64_t hb = (uint64_t)hplane * 8 * 2, qb = (uint64_t)qplane * 8 * 2;
  const uint64_t sizes[5] = {hb * 4, hb * (f2 / 4), hb * (f2 / 4), qb * (f4 / 4), qb * (f4 / 4)};
  const uint64_t chunk = 4ull << 20;
  auto zeroUp = makeBuffer(dev.Get(), chunk, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* zp = nullptr;
  CK(zeroUp->Map(0, nullptr, &zp));
  memset(zp, 0, (size_t)chunk);
  zeroUp->Unmap(0, nullptr);
  for (uint64_t sz : sizes) {
    ts.bufs.push_back(makeBuffer(dev.Get(), sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                 D3D12_RESOURCE_STATE_COPY_DEST));
    ts.state.push_back(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    totalGpuBytes += sz;
  }
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (size_t i = 0; i < ts.bufs.size(); i++) {
      for (uint64_t off = 0; off < sizes[i]; off += chunk)
        c->CopyBufferRegion(ts.bufs[i].Get(), off, zeroUp.Get(), 0, std::min(chunk, sizes[i] - off));
      bs.push_back(transition(ts.bufs[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  });

  for (int e = 0; e < 2; e++) {
    ts.inRes[0][e] = in0[e];
    ts.inRes[1][e] = (in1 && in1[e]) ? in1[e] : in0[e];
    ts.inRes[2][e] = (extra && extra[e]) ? extra[e] : in0[e];
    ts.outRes[e] = out[e];
  }
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 24, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  for (int b = 0; b < 3; b++)
    for (int e = 0; e < 2; e++) {
      auto h0 = ts.heap->GetCPUDescriptorHandleForHeapStart();
      D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
      sd.Format = vf;
      sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Texture2D.MipLevels = 1;
      auto hs = h0;
      hs.ptr += (SIZE_T)(b * 8 + e) * incr;
      dev->CreateShaderResourceView(ts.inRes[b][e].Get(), &sd, hs);
      D3D12_SHADER_RESOURCE_VIEW_DESC sdH = sd;
      if (histDiff) sdH.Format = DXGI_FORMAT_R8_UNORM;
      auto hhs = h0;
      hhs.ptr += (SIZE_T)(b * 8 + 2 + e) * incr;
      dev->CreateShaderResourceView((histDiff ? ts.histRes[e] : ts.inRes[b][e]).Get(), &sdH, hhs);
      D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
      ud.Format = vf;
      ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
      auto hu = h0;
      hu.ptr += (SIZE_T)(b * 8 + 4 + e) * incr;
      dev->CreateUnorderedAccessView(ts.outRes[e].Get(), nullptr, &ud, hu);
      D3D12_UNORDERED_ACCESS_VIEW_DESC udH = ud;
      if (histDiff) udH.Format = DXGI_FORMAT_R8_UNORM;
      auto hhu = h0;
      hhu.ptr += (SIZE_T)(b * 8 + 6 + e) * incr;
      dev->CreateUnorderedAccessView((histDiff ? ts.histRes[e] : ts.outRes[e]).Get(), nullptr, &udH, hhu);
    }

  // passes: luma as disp_unet_bench --dec fuse --cell2 --fs8, RGB as --dec cur (AF_DISP_DEC=cur/fuse to switch; --i8 with AF_DISP_I8=1)
  const std::string lin = linearFormat(vf) ? "LIN_IO=1" : "LIN_IO=0";
  auto I = [](const char* k, int v) { return std::string(k) + "=" + std::to_string(v); };
  auto L = [&](const std::string& n) -> const Layer& {
    auto b2 = bots.find(n);
    if (b2 != bots.end()) return b2->second;
    auto it = layers.find(n);
    if (it == layers.end()) throw std::runtime_error("NativeDispUnetEngine: missing layer " + n);
    return it->second;
  };
  auto cobOf = [](int co) { int b = std::min(co, 32) / 4 * 4; while (co % b) b -= 4; return b; };
  auto qdefs = [&](const Layer& l) {
    std::vector<std::string> d;
    if (i8 && l.q >= 0) d.insert(d.end(), {"IN_I8=1", I("QOFF", l.q), I("SOFF", l.s)});
    if (i8 && l.o >= 0) d.insert(d.end(), {"OUT_I8=1", I("OOFF", l.o)});
    return d;
  };
  enum { FS = 0, G0 = 1, G1 = 2, Q0 = 3, Q1 = 4 };
  const uint32_t hgx = (hw + 7) / 8, hgy = (hh + 7) / 8, qgx = (qw + 7) / 8, qgy = (qh + 7) / 8;
  // 12/12 sample: an RGB bilinear-base model reads its base straight from the input with the texture unit's filtering
  // (the entry samples its 3x3 cells' 2x2 pixels, the decoder its own 4): no base pass, no base planes. Not with a
  // float (linear) input, which the hardware would blend in linear light
  const bool sample = !luma && bilin && !linearFormat(vf) && !std::getenv("AF_DISP_NOSAMPLE");
  ts.sampleMode = sample;
  tsGroup.clear();
  if (sample) {
  } else if (luma) {
    ts.passes.push_back({"base", pso({"PASS_BASE", "CELL2=1", lin}), -1, -1, -1, FS, (hw / 2 + 1 + 7) / 8, (hh / 2 + 1 + 7) / 8});
    tsGroup.push_back(0);
  } else {  // (RGB: one thread per cell measured a little faster than CELL2 on the bench, 3.88 vs 3.93 ms)
    ts.passes.push_back({"base", pso({"PASS_BASE", lin}), -1, -1, -1, FS, (hw + 7) / 8, (hh + 7) / 8});
    tsGroup.push_back(0);
  }
  if (histDiff) {
    ts.passes.push_back({"diff",
                         pso({"PASS_DIFF", "HIST_DIFF=1", I("DIFF_P4", f2 / 4),
                              sample ? "IN_SAMPLE=1" : "IN_SAMPLE=0", lin}),
                         -1, -1, sample ? -1 : FS, G1, hgx, hgy});
    tsGroup.push_back(0);
  }
  auto conv = [&](const std::string& n, int ci, int co, int stride, bool inQ, bool outQ, int a, int b, int o) {
    const Layer& l = L(n);
    const int cob = cobOf(co);
    std::vector<std::string> d = {"PASS_CONV", "PIX=1", I("CI", ci), I("CO", co), I("COB", cob), "STRIDE=" + std::to_string(stride),
                                  I("IN_Q", inQ), I("OUT_Q", outQ), I("WOFF", l.w), I("BOFF", l.b), I("AOFF", l.a),
                                  I("TOFF", l.t), I("IN_FS", n == "entry" && !sample), I("IN_SAMPLE", n == "entry" && sample),
                                  I("HIST_DIFF", histDiff && n == "entry"), I("DIFF_P4", f2 / 4)};
    for (auto& x : qdefs(l)) d.push_back(x);
    ts.passes.push_back({n, pso(d), a, b, -1, o, outQ ? qgx : hgx, outQ ? qgy : hgy, (uint32_t)(2 * co / cob)});
    tsGroup.push_back(1);
  };
  conv("entry", (luma ? 4 : 12) + (histDiff ? 4 : 0), f2, 1, false, false,
       sample ? (histDiff ? G1 : -1) : FS, (!sample && histDiff) ? G1 : -1, G0);
  int gc = G0, gn = G1;
  for (int i = 0; i < nEnc; i++) { conv("enc" + std::to_string(i), f2, f2, 1, false, false, gc, -1, gn); std::swap(gc, gn); }
  conv("down", f2, f4, 2, false, true, gc, -1, Q0);
  int qc = Q0, qn = Q1;
  if (cobOf(f4) != f4) throw std::runtime_error("NativeDispUnetEngine: f4 > 32");
  for (int i = 0; i < nBot; i++) {
    const bool last = i == nBot - 1;
    const Layer& l = L("bot" + std::to_string(i));
    const Layer& u = L("dec_up");
    std::vector<std::string> d = {"PASS_CONV", "PIX=1", I("CI", f4), I("CO", f4), I("COB", f4), "STRIDE=1", "IN_Q=1",
                                  "OUT_Q=1", I("WOFF", l.w), I("BOFF", l.b), I("AOFF", l.a), I("TOFF", l.t)};
    for (auto& x : qdefs(l)) d.push_back(x);
    if (last) d.insert(d.end(), {"UP_FUSE", I("F2", f2), I("W_UP", u.w), I("B_UP", u.b)});
    ts.passes.push_back({last ? "bot+up" : "bot", pso(d), qc, -1, -1, last ? gn : qn, qgx, qgy, 2});
    tsGroup.push_back(1);
    std::swap(qc, qn);
  }
  {
    const Layer &s = L("dec_skip"), &hf = L("head_f"), &h = L("head");
    std::vector<std::string> d = {"PASS_DEC", I("F2", f2), I("W_SKIP", s.w), I("B_SKIP", s.b), I("A_SKIP", s.a),
                                  I("W_HF", hf.w), I("B_HF", hf.b), I("W_HEAD", h.w), I("T_SKIP", s.t), I("T_HEAD", h.t),
                                  lin};
    if (!decCur || sample) d.push_back("DEC_CATROM=1");
    if (sample) d.push_back("DEC_SAMPLE=1");
    if (i8 && s.q >= 0) d.insert(d.end(), {"SKIP_I8=1", I("Q_SKIP", s.q), I("S_SKIP", s.s)});
    if (histDiff) d.push_back("OUT_HIST=1");
    ts.passes.push_back({"dec+head", pso(d), gc, gn, FS, -1, hgx, hgy});
    tsGroup.push_back(2);
  }
  if ((int)ts.passes.size() + 1 > kTs) throw std::runtime_error("NativeDispUnetEngine: too many passes");
  texSets.push_back(std::move(ts));
  return (int)texSets.size() - 1;
}

void NativeDispUnetEngine::setRecMotion(const float m[2][9], bool reset) {
  memcpy(recM, m, sizeof recM);
  if (reset) recReset = true;
}

void NativeDispUnetEngine::setJitter(float jx, float jy) {
  jitX = jx;
  jitY = jy;
}

uint64_t NativeDispUnetEngine::submit(int slot, int setIdx, int inIdx) {
  TexSet& ts = texSets.at(setIdx);
  const int b = (inIdx >= 0 && inIdx < 3) ? inIdx : 0;
  memcpy(ts.consts + 12, recM[0], 9 * sizeof(float));
  memcpy(ts.consts + 21, recM[1], 9 * sizeof(float));
  memcpy(ts.consts + 30, &jitX, sizeof(float));
  memcpy(ts.consts + 31, &jitY, sizeof(float));
  ts.consts[32] = (histDiff && ts.histValid && !recReset) ? 1u : 0u;
  CK(alloc[slot]->Reset());
  CK(cl->Reset(alloc[slot].Get(), nullptr));
  auto c = cl.Get();
  ID3D12DescriptorHeap* hs[] = {ts.heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  c->SetComputeRootSignature(rs.Get());
  c->SetComputeRoot32BitConstants(0, 33, ts.consts, 0);
  c->SetComputeRootShaderResourceView(3, wBuf->GetGPUVirtualAddress());
  auto table = ts.heap->GetGPUDescriptorHandleForHeapStart();
  table.ptr += (UINT64)(b * 8) * incr;
  c->SetComputeRootDescriptorTable(6, table);
  {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (int e = 0; e < 2; e++) {
      if (e == 0 || ts.inRes[b][1].Get() != ts.inRes[b][0].Get())
        bs.push_back(transition(ts.inRes[b][e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
      bs.push_back(transition(ts.outRes[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  }
  const UINT q0 = (UINT)slot * kTs;
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0);
  auto need = [&](std::vector<D3D12_RESOURCE_BARRIER>& bs, int i, D3D12_RESOURCE_STATES s) {
    if (i < 0) return;
    if (ts.state[i] != s) {
      bs.push_back(transition(ts.bufs[i].Get(), ts.state[i], s));
      ts.state[i] = s;
    } else if (s == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
      bs.push_back(uavBarrier(ts.bufs[i].Get()));
    }
  };
  auto addr = [&](int i, bool w) { return (i < 0 ? (w ? dummyW : dummyR) : ts.bufs[i])->GetGPUVirtualAddress(); };
  for (size_t i = 0; i < ts.passes.size(); i++) {
    const Pass& p = ts.passes[i];
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (int r : {p.a, p.b, p.fs}) need(bs, r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    need(bs, p.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (histDiff && i + 1 == ts.passes.size()) {
      for (int e = 0; e < 2; e++)
        bs.push_back(transition(ts.histRes[e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
    if (!bs.empty()) c->ResourceBarrier((UINT)bs.size(), bs.data());
    c->SetPipelineState(p.pso);
    c->SetComputeRootShaderResourceView(1, addr(p.a, false));
    c->SetComputeRootShaderResourceView(2, addr(p.b, false));
    c->SetComputeRootShaderResourceView(4, addr(p.fs, false));
    c->SetComputeRootUnorderedAccessView(5, addr(p.out, true));
    c->SetComputeRootUnorderedAccessView(7, dummyW->GetGPUVirtualAddress());
    c->Dispatch(p.gx, p.gy, p.gz);
    if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + (UINT)i + 1);
  }
  const UINT n = (UINT)ts.passes.size() + 1;
  if (qh) c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0, n, tsRb.Get(), (UINT64)q0 * sizeof(uint64_t));
  nTs[slot] = (int)n;
  {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (int e = 0; e < 2; e++) {
      if (e == 0 || ts.inRes[b][1].Get() != ts.inRes[b][0].Get())
        bs.push_back(transition(ts.inRes[b][e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON));
      bs.push_back(transition(ts.outRes[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON));
      if (histDiff)
        bs.push_back(transition(ts.histRes[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  }
  if (histDiff) {
    ts.histValid = true;
    recReset = false;
  }
  CK(c->Close());
  ID3D12CommandList* ls[] = {c};
  q->ExecuteCommandLists(1, ls);
  return fence->signal(q.Get());
}

bool NativeDispUnetEngine::readTimesMs(int slot, double outMs[4]) const {
  if (!qh || !tsRb || gpuFreq <= 0.0 || nTs[slot] < 2 || tsGroup.size() + 1 != (size_t)nTs[slot]) return false;
  D3D12_RANGE rng{(SIZE_T)(slot * kTs) * sizeof(uint64_t), (SIZE_T)(slot * kTs + kTs) * sizeof(uint64_t)};
  uint64_t* p = nullptr;
  if (FAILED(tsRb->Map(0, &rng, (void**)&p))) return false;
  const uint64_t* t = p + slot * kTs;
  outMs[0] = outMs[1] = outMs[2] = 0;
  for (size_t i = 0; i < tsGroup.size(); i++) outMs[tsGroup[i]] += (double)(t[i + 1] - t[i]) * 1e3 / gpuFreq;
  outMs[3] = (double)(t[nTs[slot] - 1] - t[0]) * 1e3 / gpuFreq;
  D3D12_RANGE empty{0, 0};
  tsRb->Unmap(0, &empty);
  return true;
}

}  // namespace af
