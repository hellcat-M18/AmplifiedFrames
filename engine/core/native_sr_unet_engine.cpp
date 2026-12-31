#include "native_sr_unet_engine.h"

#include "json.h"
#include "paths.h"
#include "native_sr_unet_shaders.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace af {

namespace {

std::wstring defaultUnetCacheDir() {
  wchar_t buf[MAX_PATH] = {};
  DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
  if (n > 0 && n < MAX_PATH) {
    std::wstring base = std::wstring(buf) + L"\\AmplifiedFrames";
    CreateDirectoryW(base.c_str(), nullptr);
    return base + L"\\dxil_cache";
  }
  return L"dxil_cache";
}

uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

std::vector<uint8_t> readBinFile(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("NativeSrUnetEngine: cannot open " + utf8Of(p.native()));
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

std::string readTextFile(const fs::path& p) {
  auto b = readBinFile(p);
  return std::string(b.begin(), b.end());
}

ComPtr<ID3D12Resource> makeTex2D(ID3D12Device* dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                                 D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w;
  d.Height = h;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = fmt;
  d.SampleDesc.Count = 1;
  d.Flags = flags;
  auto hp = heapProps(D3D12_HEAP_TYPE_DEFAULT);
  ComPtr<ID3D12Resource> r;
  CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, initState, nullptr, IID_PPV_ARGS(&r)));
  return r;
}

void writeMotionRows(uint8_t* dst, const float m[2][9]) {
  float rows[24] = {};
  for (int e = 0; e < 2; e++)
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) rows[e * 12 + r * 4 + c] = m[e][r * 3 + c];
  memcpy(dst, rows, sizeof rows);
}

}  // namespace

void NativeSrUnetEngine::load() {
  const fs::path dir = pathOf(cfg.modelDir);
  auto meta = Json::parse(readTextFile(dir / "meta.json"));
  if (meta["arch"].str() != "rec_unet") throw std::runtime_error("NativeSrUnetEngine: expected arch rec_unet");
  if (meta["mode"].str() != "taa") throw std::runtime_error("NativeSrUnetEngine: only mode taa is supported");
  f2 = (int)meta["f2"].i64();
  f4 = (int)meta["f4"].i64();
  nEnc = (int)meta["n_enc"].i64();
  nBot = (int)meta["n_bot"].i64();
  headGroups = (int)meta["head_groups"].i64();
  alphaMin = (float)meta["alpha_min"].num();
  if (nEnc != 2 || nBot != 2 || (f2 % 4) != 0 || (f4 % 4) != 0)
    throw std::runtime_error("NativeSrUnetEngine: unsupported UNet config");

  actScale.clear();
  for (auto& v : meta["act_scales"].a) actScale.push_back((float)v.num());
  if (actScale.size() < 7) throw std::runtime_error("NativeSrUnetEngine: missing act_scales");

  static const char* kSlotNames[8] = {"slot0_entry", "slot1_enc0", "slot2_enc1", "slot3_down",
                                      "slot4_bot0",  "slot5_bot1", "slot6_dec",  "slot7_head"};
  const auto& sl = meta["slots"];
  weightsBin = readBinFile(dir / "weights.bin");
  for (int i = 0; i < 8; i++) {
    const auto& j = sl[kSlotNames[i]];
    slotsMeta[i].offset = (uint64_t)j["offset"].i64();
    slotsMeta[i].size = (uint64_t)j["size"].i64();
    if (slotsMeta[i].offset + slotsMeta[i].size > weightsBin.size())
      throw std::runtime_error("NativeSrUnetEngine: weights.bin truncated");
  }
  if (cfg.cacheDir.empty()) cfg.cacheDir = defaultUnetCacheDir();
}

void NativeSrUnetEngine::checkDeviceFeatures() {
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4));
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm));
  if (!o4.Native16BitShaderOpsSupported || sm.HighestShaderModel < D3D_SHADER_MODEL_6_4) {
    throw std::runtime_error("NativeSrUnetEngine requires SM 6.4 (dot4add_i8packed) and 16-bit shader ops");
  }
}

void NativeSrUnetEngine::createDevice(const LUID* adapterLuid) {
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

void NativeSrUnetEngine::adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type) {
  dev = d;
  q = queue;
  qtype = type;
  fence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
  checkDeviceFeatures();
}

void NativeSrUnetEngine::oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn) {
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

void NativeSrUnetEngine::createResources() {
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  for (int i = 0; i < 2; i++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&alloc[i])));
  CK(dev->CreateCommandList(0, qtype, alloc[0].Get(), nullptr, IID_PPV_ARGS(&cl)));
  CK(cl->Close());

  uint64_t fq = 0;
  if (SUCCEEDED(q->GetTimestampFrequency(&fq)) && fq > 0) {
    gpuFreq = (double)fq;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * kTs};
    if (SUCCEEDED(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)))) {
      tsRb = makeBuffer(dev.Get(), 2 * kTs * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
    }
  }

  // Pack static CB slots 1..6 into default GPU buffer (slots 0 and 7 live in persistently-mapped dynCb per compute slot).
  std::vector<uint8_t> staticBlob;
  for (int i = 1; i <= 6; i++) {
    staticOff[i] = alignUp(staticBlob.size(), 256);
    staticBlob.resize((size_t)staticOff[i], 0);
    const auto& m = slotsMeta[i];
    staticBlob.insert(staticBlob.end(), weightsBin.begin() + m.offset, weightsBin.begin() + m.offset + m.size);
  }
  staticBlob.resize((size_t)alignUp(staticBlob.size(), 256), 0);
  staticCb = makeBuffer(dev.Get(), staticBlob.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                        D3D12_RESOURCE_STATE_COPY_DEST);
  totalGpuBytes += staticBlob.size();
  auto up = makeBuffer(dev.Get(), staticBlob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* mp = nullptr;
  CK(up->Map(0, nullptr, &mp));
  memcpy(mp, staticBlob.data(), staticBlob.size());
  up->Unmap(0, nullptr);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    c->CopyBufferRegion(staticCb.Get(), 0, up.Get(), 0, staticBlob.size());
    auto b = transition(staticCb.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    c->ResourceBarrier(1, &b);
  });

  // Dynamic CBs per slot: EntryHwCB (slot0), HeadPackCB (slot7), Taa1PxCB (96B -> 256B).
  offDynEntry = 0;
  offDynHead = alignUp(slotsMeta[0].size, 256);
  offDynTaa = offDynHead + alignUp(slotsMeta[7].size, 256);
  dynStride = offDynTaa + 256;
  dynCb = makeBuffer(dev.Get(), dynStride * 2, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  totalGpuBytes += dynStride * 2;
  CK(dynCb->Map(0, nullptr, (void**)&dynMap));
  memset(dynMap, 0, (size_t)(dynStride * 2));
  for (int s = 0; s < 2; s++) {
    uint8_t* base = dynMap + s * dynStride;
    memcpy(base + offDynEntry, weightsBin.data() + slotsMeta[0].offset, (size_t)slotsMeta[0].size);
    memcpy(base + offDynHead, weightsBin.data() + slotsMeta[7].offset, (size_t)slotsMeta[7].size);
  }
}

void NativeSrUnetEngine::createPipelines() {
  D3D12_DESCRIPTOR_RANGE srvR{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0, 0};  // t0..t3 (InTex[2], HistTex[2])
  D3D12_DESCRIPTOR_RANGE uavR{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, 1, 0, 0};  // u1..u4 (OutTex[2], HistOutTex[2])
  D3D12_ROOT_PARAMETER p[7]{};
  p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p[0].Constants = {0, 0, 16};
  p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  p[1].Descriptor = {1, 0};
  p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[2].DescriptorTable = {1, &srvR};
  p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  p[3].Descriptor = {4, 0};
  p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  p[4].Descriptor = {5, 0};
  p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  p[5].Descriptor = {0, 0};
  p[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[6].DescriptorTable = {1, &uavR};

  D3D12_STATIC_SAMPLER_DESC samp{};
  samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  samp.ShaderRegister = 0;

  D3D12_ROOT_SIGNATURE_DESC rd{7, p, 1, &samp, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> sig, err;
  CK(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err));
  CK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));

  const std::string hlsl = native_sr_unet_shaders::srUnetShadersHlsl();
  const std::wstring f2D = L"F2=" + std::to_wstring(f2);
  const std::wstring f4D = L"F4=" + std::to_wstring(f4);
  const std::wstring fEncD = L"F=" + std::to_wstring(f2);
  const std::wstring fBotD = L"F=" + std::to_wstring(f4);
  auto mk = [&](const char* name, std::vector<const wchar_t*> defs) {
    std::vector<const wchar_t*> args = {L"-enable-16bit-types", L"-HV", L"2021", L"-D", f2D.c_str(), L"-D", f4D.c_str()};
    for (auto d : defs) {
      args.push_back(L"-D");
      args.push_back(d);
    }
    auto dxil = dxc->compileCached(cfg.cacheDir, name, hlsl, L"main", L"cs_6_4", args);
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{rs.Get(), {dxil.data(), dxil.size()}};
    ComPtr<ID3D12PipelineState> pso;
    CK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));
    return pso;
  };

  pInitHist = mk("unet_init_hist", {L"PASS_INIT_HIST=1"});
  pEntry = mk("unet_entry_hw_i8", {L"PASS_ENTRY_HW_I8=1"});
  pBody = mk("unet_body_i8", {L"PASS_BODY_I8=1", L"USE_GRID4=0", fEncD.c_str()});
  pDown = mk("unet_down_i8", {L"PASS_DOWN_I8=1"});
  pBot = mk("unet_bot_i8", {L"PASS_BODY_I8=1", L"USE_GRID4=1", fBotD.c_str()});
  pDec = mk("unet_dec_fuse_i8", {L"PASS_DEC_FUSE_I8=1"});
  pHead = mk("unet_head_pack_i8", {L"PASS_HEAD_PACK_I8=1"});
  pTaa = mk("unet_taa_hw_1px", {L"PASS_TAA_HW_1PX=1", L"DUAL_OUT=1"});
  pHeadTaa = mk("unet_head_taa_fused", {L"PASS_HEAD_TAA_FUSED=1", L"DUAL_OUT=1"});
  pHeadTaaHist = mk("unet_head_taa_fused_hist", {L"PASS_HEAD_TAA_FUSED=1", L"DUAL_OUT=1", L"HIST_ONLY=1"});
  if (const char* v = std::getenv("AF_SR_NOFUSE")) fuseHeadTaa = !(v[0] == '1');
}

int NativeSrUnetEngine::addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2],
                                       ID3D12Resource* const extra[2], ID3D12Resource* const out[2],
                                       int w, int h, DXGI_FORMAT viewFmt) {
  if ((w & 1) || (h & 1)) throw std::runtime_error("NativeSrUnetEngine: input size must be even");
  TexSet ts{};
  ts.w = w;
  ts.h = h;
  ts.gw = (uint32_t)(w / 2);
  ts.gh = (uint32_t)(h / 2);
  ts.pw = ts.gw + 2;
  ts.ph = ts.gh + 2;
  ts.plane = ts.pw * ts.ph;
  ts.qw = (ts.gw + 1) / 2;
  ts.qh = (ts.gh + 1) / 2;
  ts.qpw = ts.qw + 2;
  ts.qph = ts.qh + 2;
  ts.qplane = ts.qpw * ts.qph;
  ts.feat2Bytes = (uint64_t)(f2 / 4) * ts.plane * 4ull;
  ts.feat4Bytes = (uint64_t)(f4 / 4) * ts.qplane * 4ull;

  const uint64_t tot2 = ts.feat2Bytes * (uint64_t)cfg.eyes;
  const uint64_t tot4 = ts.feat4Bytes * (uint64_t)cfg.eyes;
  if (tot2 > 0xFFFFFFFFull || tot4 > 0xFFFFFFFFull) throw std::runtime_error("NativeSrUnetEngine: feature buffer over 4 GB");

  const uint64_t maxBuf = std::max(tot2, tot4);
  const uint64_t chunk = std::min<uint64_t>(maxBuf, 4ull * 1024 * 1024);
  auto zeroUp = makeBuffer(dev.Get(), chunk, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* zp = nullptr;
  CK(zeroUp->Map(0, nullptr, &zp));
  memset(zp, 0, (size_t)chunk);
  zeroUp->Unmap(0, nullptr);

  for (int i = 0; i < 2; i++) {
    ts.feat2[i] = makeBuffer(dev.Get(), tot2, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COPY_DEST);
    ts.feat4[i] = makeBuffer(dev.Get(), tot4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COPY_DEST);
    totalGpuBytes += tot2 + tot4;
  }
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    D3D12_RESOURCE_BARRIER bs[4];
    for (int i = 0; i < 2; i++) {
      for (uint64_t off = 0; off < tot2; off += chunk)
        c->CopyBufferRegion(ts.feat2[i].Get(), off, zeroUp.Get(), 0, std::min(chunk, tot2 - off));
      for (uint64_t off = 0; off < tot4; off += chunk)
        c->CopyBufferRegion(ts.feat4[i].Get(), off, zeroUp.Get(), 0, std::min(chunk, tot4 - off));
      bs[i * 2 + 0] = transition(ts.feat2[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      bs[i * 2 + 1] = transition(ts.feat4[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    c->ResourceBarrier(4, bs);
  });

  const uint32_t W2 = (uint32_t)(w * 2), H2 = (uint32_t)(h * 2);
  for (int e = 0; e < 2; e++) {
    ts.sTex[e] = makeTex2D(dev.Get(), W2, H2, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    totalGpuBytes += (uint64_t)W2 * H2 * 4ull;
    for (int p = 0; p < 2; p++) {
      // typeless (2026-12-08): the driver's resample reads it through an _SRGB view (hardware decode)
      ts.hist[p][e] = makeTex2D(dev.Get(), W2, H2, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      totalGpuBytes += (uint64_t)W2 * H2 * 4ull;
    }
  }

  const int e1 = cfg.eyes > 1 ? 1 : 0;
  for (int e = 0; e < 2; e++) {
    int srcE = e <= e1 ? e : 0;
    ts.inRes[0][e] = in0[srcE];
    ts.inRes[1][e] = (in1 && in1[srcE]) ? in1[srcE] : in0[srcE];
    ts.inRes[2][e] = (extra && extra[srcE]) ? extra[srcE] : in0[srcE];
    ts.outRes[e] = out[srcE];
  }

  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 44, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  auto base = ts.heap->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) {
    auto x = base;
    x.ptr += (SIZE_T)i * incr;
    return x;
  };
  auto srv = [&](ID3D12Resource* r, DXGI_FORMAT fmt, int idx) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = fmt;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(r, &sd, at(idx));
  };
  auto uav = [&](ID3D12Resource* r, DXGI_FORMAT fmt, int idx) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev->CreateUnorderedAccessView(r, nullptr, &ud, at(idx));
  };

  for (int b = 0; b < 3; b++) {
    for (int hp = 0; hp < 2; hp++) {
      int o = (b * 2 + hp) * 4;
      srv(ts.inRes[b][0].Get(), viewFmt, o + 0);
      srv(ts.inRes[b][1].Get(), viewFmt, o + 1);
      srv(ts.hist[hp][0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 2);
      srv(ts.hist[hp][1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 3);
    }
  }
  for (int hp = 0; hp < 2; hp++) {
    int o = 24 + hp * 4;
    srv(ts.sTex[0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 0);
    srv(ts.sTex[1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 1);
    srv(ts.hist[hp][0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 2);
    srv(ts.hist[hp][1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 3);
  }
  uav(ts.sTex[0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 32);
  uav(ts.sTex[1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 33);
  uav(ts.sTex[0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 34);
  uav(ts.sTex[1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 35);
  for (int hc = 0; hc < 2; hc++) {
    int o = 36 + hc * 4;
    uav(ts.outRes[0].Get(), viewFmt, o + 0);
    uav(ts.outRes[1].Get(), viewFmt, o + 1);
    uav(ts.hist[hc][0].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 2);
    uav(ts.hist[hc][1].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, o + 3);
  }

  texSets.push_back(std::move(ts));
  return (int)texSets.size() - 1;
}

void NativeSrUnetEngine::setRecMotion(const float m[2][9], bool reset) {
  memcpy(recM, m, sizeof recM);
  recReset = reset;
}

void NativeSrUnetEngine::resetHistory(int setIdx) { texSets.at(setIdx).histValid = false; }

uint64_t NativeSrUnetEngine::submit(int slot, int setIdx, int inIdx, bool transitionIO) {
  TexSet& ts = texSets.at(setIdx);
  if (cfg.eyes > 2) throw std::runtime_error("NativeSrUnetEngine supports up to 2 eyes");
  const int bIdx = (inIdx >= 0 && inIdx < 3) ? inIdx : 0;
  const int cur = ts.histParity;
  const int prev = cur ^ 1;
  const bool needInit = !ts.histValid || recReset;

  const float ident[2][9] = {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
  const float (*mot)[9] = needInit ? ident : recM;
  uint8_t* dynPtr = dynMap + slot * dynStride;
  writeMotionRows(dynPtr + offDynEntry, mot);
  writeMotionRows(dynPtr + offDynHead, mot);
  writeMotionRows(dynPtr + offDynTaa, mot);

  CK(alloc[slot]->Reset());
  CK(cl->Reset(alloc[slot].Get(), nullptr));
  auto c = cl.Get();

  ID3D12DescriptorHeap* hs[] = {ts.heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  c->SetComputeRootSignature(rs.Get());

  auto gbase = ts.heap->GetGPUDescriptorHandleForHeapStart();
  auto descAt = [&](int i) {
    auto d = gbase;
    d.ptr += (UINT64)i * incr;
    return d;
  };
  auto pushUnique = [](std::vector<D3D12_RESOURCE_BARRIER>& bs, ID3D12Resource* r, D3D12_RESOURCE_STATES a,
                       D3D12_RESOURCE_STATES b) {
    for (const auto& existing : bs)
      if (existing.Transition.pResource == r) return;
    bs.push_back(transition(r, a, b));
  };

  if (transitionIO) {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (int e = 0; e < cfg.eyes; e++) {
      pushUnique(bs, ts.inRes[bIdx][e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      pushUnique(bs, ts.outRes[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if (!bs.empty()) c->ResourceBarrier((UINT)bs.size(), bs.data());
  }

  struct Consts {
    uint32_t gw, gh, pw, ph, plane, qw, qh, qpw, qph, qplane, eyeFeat2, eyeFeat4;
    float qScale;
    uint32_t pad0, pad1, pad2;
  } k{ts.gw, ts.gh, ts.pw, ts.ph, ts.plane, ts.qw, ts.qh, ts.qpw, ts.qph, ts.qplane,
      (uint32_t)ts.feat2Bytes, (uint32_t)ts.feat4Bytes, 1.0f, 0, 0, 0};

  const UINT q0 = (UINT)slot * kTs;
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

  c->SetComputeRoot32BitConstants(0, 16, &k, 0);
  const auto stBase = staticCb->GetGPUVirtualAddress();
  const auto dyBase = dynCb->GetGPUVirtualAddress() + (UINT64)slot * dynStride;
  const UINT eyes = (UINT)cfg.eyes;
  const UINT W2 = ts.gw * 4u, H2 = ts.gh * 4u;

  if (needInit) {
    D3D12_RESOURCE_BARRIER bs[2];
    for (UINT e = 0; e < eyes; e++)
      bs[e] = transition(ts.hist[prev][e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->ResourceBarrier(eyes, bs);
    c->SetPipelineState(pInitHist.Get());
    c->SetComputeRootDescriptorTable(2, descAt((bIdx * 2 + prev) * 4));
    c->SetComputeRootDescriptorTable(6, descAt(36 + prev * 4));  // u3..u4 = hist[prev]
    c->Dispatch((W2 + 15) / 16, (H2 + 7) / 8, eyes);
    for (UINT e = 0; e < eyes; e++) std::swap(bs[e].Transition.StateBefore, bs[e].Transition.StateAfter);
    c->ResourceBarrier(eyes, bs);
  }

  // 1. Entry: [x + warp_ds(hist[prev])] -> feat2[0]
  c->SetPipelineState(pEntry.Get());
  c->SetComputeRootConstantBufferView(1, dyBase + offDynEntry);
  c->SetComputeRootDescriptorTable(2, descAt((bIdx * 2 + prev) * 4));
  c->SetComputeRootUnorderedAccessView(5, ts.feat2[0]->GetGPUVirtualAddress());
  c->Dispatch((ts.gw + 15) / 16, (ts.gh + 7) / 8, eyes);
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);

  auto srvToUav = [](ID3D12Resource* r) { return transition(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); };
  auto uavToSrv = [](ID3D12Resource* r) { return transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); };

  // 2. enc0: feat2[0] -> feat2[1]
  {
    auto b = uavToSrv(ts.feat2[0].Get());
    c->ResourceBarrier(1, &b);
    c->SetPipelineState(pBody.Get());
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[1]);
    c->SetComputeRootShaderResourceView(3, ts.feat2[0]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat2[1]->GetGPUVirtualAddress());
    c->Dispatch((ts.gw + 15) / 16, (ts.gh + 7) / 8, eyes);
  }
  // 3. enc1: feat2[1] -> feat2[0] (skip)
  {
    D3D12_RESOURCE_BARRIER bs[2] = {uavToSrv(ts.feat2[1].Get()), srvToUav(ts.feat2[0].Get())};
    c->ResourceBarrier(2, bs);
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[2]);
    c->SetComputeRootShaderResourceView(3, ts.feat2[1]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat2[0]->GetGPUVirtualAddress());
    c->Dispatch((ts.gw + 15) / 16, (ts.gh + 7) / 8, eyes);
  }
  // 4. down: feat2[0] -> feat4[0]
  {
    D3D12_RESOURCE_BARRIER bs[2] = {uavToSrv(ts.feat2[0].Get()), srvToUav(ts.feat2[1].Get())};
    c->ResourceBarrier(2, bs);
    c->SetPipelineState(pDown.Get());
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[3]);
    c->SetComputeRootShaderResourceView(3, ts.feat2[0]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat4[0]->GetGPUVirtualAddress());
    c->Dispatch((ts.qw + 15) / 16, (ts.qh + 7) / 8, eyes);
  }
  // 5. bot0: feat4[0] -> feat4[1]
  {
    auto b = uavToSrv(ts.feat4[0].Get());
    c->ResourceBarrier(1, &b);
    c->SetPipelineState(pBot.Get());
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[4]);
    c->SetComputeRootShaderResourceView(3, ts.feat4[0]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat4[1]->GetGPUVirtualAddress());
    c->Dispatch((ts.qw + 15) / 16, (ts.qh + 7) / 8, eyes);
  }
  // 6. bot1: feat4[1] -> feat4[0]
  {
    D3D12_RESOURCE_BARRIER bs[2] = {uavToSrv(ts.feat4[1].Get()), srvToUav(ts.feat4[0].Get())};
    c->ResourceBarrier(2, bs);
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[5]);
    c->SetComputeRootShaderResourceView(3, ts.feat4[1]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat4[0]->GetGPUVirtualAddress());
    c->Dispatch((ts.qw + 15) / 16, (ts.qh + 7) / 8, eyes);
  }
  // 7. dec_fuse: (skip=feat2[0], bot1=feat4[0]) -> feat2[1]
  {
    D3D12_RESOURCE_BARRIER bs[2] = {uavToSrv(ts.feat4[0].Get()), srvToUav(ts.feat4[1].Get())};
    c->ResourceBarrier(2, bs);
    c->SetPipelineState(pDec.Get());
    c->SetComputeRootConstantBufferView(1, stBase + staticOff[6]);
    c->SetComputeRootShaderResourceView(3, ts.feat2[0]->GetGPUVirtualAddress());
    c->SetComputeRootShaderResourceView(4, ts.feat4[0]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(5, ts.feat2[1]->GetGPUVirtualAddress());
    c->Dispatch((ts.gw + 15) / 16, (ts.gh + 7) / 8, eyes);
  }
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);

  if (fuseHeadTaa) {
    // 8+9 fused (2026-12-08): (inRes, g=feat2[1], hist[prev]) -> (outRes, hist[cur]); sTex stays in LDS
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    bs.push_back(uavToSrv(ts.feat2[1].Get()));
    for (UINT e = 0; e < eyes; e++) bs.push_back(srvToUav(ts.hist[cur][e].Get()));
    c->ResourceBarrier((UINT)bs.size(), bs.data());
    c->SetPipelineState(ts.histOnly ? pHeadTaaHist.Get() : pHeadTaa.Get());
    c->SetComputeRootConstantBufferView(1, dyBase + offDynHead);
    c->SetComputeRootDescriptorTable(2, descAt((bIdx * 2 + prev) * 4));
    c->SetComputeRootShaderResourceView(3, ts.feat2[1]->GetGPUVirtualAddress());
    c->SetComputeRootDescriptorTable(6, descAt(36 + cur * 4));
    c->Dispatch((ts.gw + 13) / 14, (ts.gh + 13) / 14, eyes);
    if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);
  } else {
  // 8. head_pack: (inRes, g=feat2[1]) -> sTex
  {
    auto b = uavToSrv(ts.feat2[1].Get());
    c->ResourceBarrier(1, &b);
    c->SetPipelineState(pHead.Get());
    c->SetComputeRootConstantBufferView(1, dyBase + offDynHead);
    c->SetComputeRootDescriptorTable(2, descAt((bIdx * 2 + prev) * 4));
    c->SetComputeRootShaderResourceView(3, ts.feat2[1]->GetGPUVirtualAddress());
    c->SetComputeRootDescriptorTable(6, descAt(32));  // u1..u2 = sTex
    c->Dispatch((ts.gw + 31) / 32, (ts.gh + 7) / 8, eyes);
  }
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);

  // 9. taa_1px: (sTex, hist[prev]) -> (outRes, hist[cur])
  {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (UINT e = 0; e < eyes; e++) {
      bs.push_back(uavToSrv(ts.sTex[e].Get()));
      bs.push_back(srvToUav(ts.hist[cur][e].Get()));
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
    c->SetPipelineState(pTaa.Get());
    c->SetComputeRootConstantBufferView(1, dyBase + offDynTaa);
    c->SetComputeRootDescriptorTable(2, descAt(24 + prev * 4));
    c->SetComputeRootDescriptorTable(6, descAt(36 + cur * 4));
    c->Dispatch((W2 + 31) / 32, (H2 + 7) / 8, eyes);
  }
  }
  if (qh) {
    c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 4);
    c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0, kTs, tsRb.Get(), (UINT64)q0 * sizeof(uint64_t));
  }

  // Restore all internal/external resource states between frames.
  {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    bs.push_back(srvToUav(ts.feat2[0].Get()));
    bs.push_back(srvToUav(ts.feat2[1].Get()));
    bs.push_back(srvToUav(ts.feat4[0].Get()));
    for (UINT e = 0; e < eyes; e++) {
      if (!fuseHeadTaa) bs.push_back(srvToUav(ts.sTex[e].Get()));
      bs.push_back(uavToSrv(ts.hist[cur][e].Get()));
      if (transitionIO) {
        pushUnique(bs, ts.inRes[bIdx][e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        pushUnique(bs, ts.outRes[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
      }
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  }

  CK(c->Close());
  ID3D12CommandList* ls[] = {c};
  q->ExecuteCommandLists(1, ls);

  ts.histValid = true;
  ts.histParity ^= 1;
  recReset = false;
  return fence->signal(q.Get());
}

bool NativeSrUnetEngine::readTimesMs(int slot, double outMs[4]) const {
  if (!qh || !tsRb || gpuFreq <= 0.0) return false;
  D3D12_RANGE rng{(SIZE_T)(slot * kTs) * sizeof(uint64_t), (SIZE_T)(slot * kTs + kTs) * sizeof(uint64_t)};
  uint64_t* p = nullptr;
  if (FAILED(tsRb->Map(0, &rng, (void**)&p))) return false;
  const uint64_t* ts = p + slot * kTs;
  outMs[0] = (double)(ts[1] - ts[0]) * 1e3 / gpuFreq;
  outMs[1] = (double)(ts[2] - ts[1]) * 1e3 / gpuFreq;
  outMs[2] = (double)(ts[4] - ts[2]) * 1e3 / gpuFreq;
  outMs[3] = (double)(ts[4] - ts[0]) * 1e3 / gpuFreq;
  D3D12_RANGE empty{0, 0};
  tsRb->Unmap(0, &empty);
  return true;
}

bool NativeSrUnetEngine::readHeadTaaMs(int slot, double outMs[2]) const {
  if (!qh || !tsRb || gpuFreq <= 0.0) return false;
  D3D12_RANGE rng{(SIZE_T)(slot * kTs) * sizeof(uint64_t), (SIZE_T)(slot * kTs + kTs) * sizeof(uint64_t)};
  uint64_t* p = nullptr;
  if (FAILED(tsRb->Map(0, &rng, (void**)&p))) return false;
  const uint64_t* ts = p + slot * kTs;
  outMs[0] = (double)(ts[3] - ts[2]) * 1e3 / gpuFreq;
  outMs[1] = (double)(ts[4] - ts[3]) * 1e3 / gpuFreq;
  D3D12_RANGE empty{0, 0};
  tsRb->Unmap(0, &empty);
  return true;
}

void NativeSrUnetEngine::readRecDump(int setIdx, int eye, std::vector<float>& s, std::vector<float>& y) {
  TexSet& ts = texSets.at(setIdx);
  if (!ts.histValid) throw std::runtime_error("NativeSrUnetEngine::readRecDump: no submitted frame");
  const uint32_t W = ts.gw * 4u, H = ts.gh * 4u;
  const uint32_t pitch = (W * 4u + 255u) & ~255u;
  const uint64_t sz = (uint64_t)pitch * H;
  auto rbS = makeBuffer(dev.Get(), sz, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
  auto rbY = makeBuffer(dev.Get(), sz, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
  const int lastHist = ts.histParity ^ 1;
  fence->wait(fence->signal(q.Get()));
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    D3D12_RESOURCE_BARRIER bs[2] = {
        transition(ts.sTex[eye].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        transition(ts.hist[lastHist][eye].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE)};
    c->ResourceBarrier(2, bs);
    auto copyTex = [&](ID3D12Resource* srcTex, ID3D12Resource* dstBuf) {
      D3D12_TEXTURE_COPY_LOCATION src{srcTex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
      src.SubresourceIndex = 0;
      D3D12_TEXTURE_COPY_LOCATION dst{dstBuf, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
      dst.PlacedFootprint.Footprint = {srcTex->GetDesc().Format, W, H, 1, pitch};
      c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    };
    copyTex(ts.sTex[eye].Get(), rbS.Get());
    copyTex(ts.hist[lastHist][eye].Get(), rbY.Get());
    for (auto& b : bs) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    c->ResourceBarrier(2, bs);
  });
  auto unpackPlanar = [&](ID3D12Resource* rb, std::vector<float>& dst) {
    dst.assign((size_t)3 * W * H, 0.0f);
    uint8_t* p = nullptr;
    CK(rb->Map(0, nullptr, (void**)&p));
    for (uint32_t yy = 0; yy < H; yy++) {
      const uint8_t* row = p + (size_t)yy * pitch;
      for (uint32_t xx = 0; xx < W; xx++)
        for (uint32_t c = 0; c < 3; c++) dst[((size_t)c * H + yy) * W + xx] = (float)row[xx * 4u + c] / 255.0f;
    }
    rb->Unmap(0, nullptr);
  };
  unpackPlanar(rbS.Get(), s);
  unpackPlanar(rbY.Get(), y);
}

}  // namespace af
