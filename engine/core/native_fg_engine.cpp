#include "native_fg_engine.h"
#include "native_fg_shaders.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace af {

namespace {

uint32_t f2u(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
}

uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

int roundTo64(int v) { return std::max(64, ((v + 32) / 64) * 64); }

std::wstring defaultCacheDir() {
  wchar_t buf[MAX_PATH] = {};
  DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
  if (n > 0 && n < MAX_PATH - 40) {
    std::wstring base = std::wstring(buf) + L"\\AmplifiedFrames";
    CreateDirectoryW(base.c_str(), nullptr);
    return base + L"\\dxil_cache";
  }
  return L"dxil_cache";
}

ComPtr<ID3D12Resource> createTex2DArray(ID3D12Device* dev, UINT w, UINT h, UINT slices, UINT mips, DXGI_FORMAT fmt,
                                        D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState,
                                        size_t* accumBytes = nullptr) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w;
  d.Height = h;
  d.DepthOrArraySize = (UINT16)slices;
  d.MipLevels = (UINT16)mips;
  d.Format = fmt;
  d.SampleDesc.Count = 1;
  d.Flags = flags;
  if (accumBytes) {
    D3D12_RESOURCE_ALLOCATION_INFO ai = dev->GetResourceAllocationInfo(0, 1, &d);
    *accumBytes += (size_t)ai.SizeInBytes;
  }
  auto hp = heapProps(D3D12_HEAP_TYPE_DEFAULT);
  ComPtr<ID3D12Resource> r;
  CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, initState, nullptr, IID_PPV_ARGS(&r)));
  return r;
}

}  // namespace

void NativeFgEngine::load() {
  model = SpireModelData::load(cfg.modelPath);
  // SPIRE 1.7 の粗段 multi_corr（17ch の相関）は Vulkan（fg_vk）だけが対応（2026-12-27）
  if (model.gcMultiCorr) throw std::runtime_error("NativeFgEngine (D3D12): multi_corr models are Vulkan-only");
  rule = cfg.rule >= 0.0f ? cfg.rule : model.staticRule;
  OW = cfg.OW;
  OH = cfg.OH;
  if (cfg.W > 0 && cfg.H > 0) {
    W = cfg.W;
    H = cfg.H;
  } else if (OW > 0 && OH > 0) {
    W = roundTo64(OW / 2);
    H = roundTo64(OH / 2);
  } else {
    W = 1344;
    H = 1344;
  }
  if ((W % 64) != 0 || (H % 64) != 0) throw std::runtime_error("NativeFgEngine: network W,H must be multiples of 64");
  if (OW <= 0 || OH <= 0) {
    OW = W * 2;
    OH = H * 2;
  }
  if (cfg.cacheDir.empty()) cfg.cacheDir = defaultCacheDir();
}

void NativeFgEngine::createDevice(const LUID* adapterLuid) {
  std::wstring name;
  ComPtr<IDXGIAdapter1> ad;
  if (adapterLuid) {
    ComPtr<IDXGIFactory4> f;
    CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)));
    CK(f->EnumAdapterByLuid(*adapterLuid, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 d;
    ad->GetDesc1(&d);
    name = d.Description;
  } else {
    ad = pickAdapter(&name);
  }
  CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
  if (!dxc) dxc = std::make_unique<Dxc>();
  qtype = cfg.queue == "direct" ? D3D12_COMMAND_LIST_TYPE_DIRECT : D3D12_COMMAND_LIST_TYPE_COMPUTE;
  D3D12_COMMAND_QUEUE_DESC qd{qtype, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL};
  if (cfg.priority == "high") qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
  if (cfg.priority == "realtime") qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME;
  if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)))) {
    cfg.priority = "high(fallback)";
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
  }
  fence = std::make_unique<Fence>(dev.Get());
  checkDeviceFeatures();
  (void)name;
}

void NativeFgEngine::adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type,
                                 ID3D12CommandQueue* compQueue) {
  dev = d;
  q = queue;
  compQ = compQueue;
  qtype = type;
  fence = std::make_unique<Fence>(dev.Get());
  if (compQ) compFence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
  checkDeviceFeatures();
}

void NativeFgEngine::checkDeviceFeatures() {
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4));
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm));
  if (!o4.Native16BitShaderOpsSupported || sm.HighestShaderModel < D3D_SHADER_MODEL_6_4) {
    throw std::runtime_error("NativeFgEngine requires SM 6.4 (dot4add_i8packed) and 16-bit shader ops");
  }
  auto chk = [&](DXGI_FORMAT f, const char* name) {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{f};
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) ||
        !(fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE)) {
      throw std::runtime_error(std::string("NativeFgEngine: format lacks SHADER_SAMPLE: ") + name);
    }
  };
  chk(DXGI_FORMAT_R32G32_FLOAT, "R32G32_FLOAT");
  chk(DXGI_FORMAT_R16_FLOAT, "R16_FLOAT");
  chk(DXGI_FORMAT_R16G16B16A16_FLOAT, "R16G16B16A16_FLOAT");
  chk(DXGI_FORMAT_R8G8B8A8_SNORM, "R8G8B8A8_SNORM");
}

void NativeFgEngine::oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn) {
  ComPtr<ID3D12CommandAllocator> a;
  ComPtr<ID3D12GraphicsCommandList> c;
  CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&a)));
  CK(dev->CreateCommandList(0, qtype, a.Get(), nullptr, IID_PPV_ARGS(&c)));
  fn(c.Get());
  CK(c->Close());
  ID3D12CommandList* l[] = {c.Get()};
  q->ExecuteCommandLists(1, l);
  fence->wait(fence->signal(q.Get()));
}

void NativeFgEngine::createResources() {
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  totalGpuBytes = 0;

  // 1. Pack all model weights, biases (padded to vec4), and totScale into one small constant buffer.
  std::vector<uint8_t> cbuf;
  auto appendBytes = [&](const void* data, size_t bytes) -> uint32_t {
    uint32_t off = (uint32_t)alignUp(cbuf.size(), 16);
    cbuf.resize(off + alignUp(bytes, 16), 0);
    if (bytes > 0) memcpy(cbuf.data() + off, data, bytes);
    return off;
  };
  auto packLayer = [&](const ConvLayerSpec& sp, const ConvLayerSpec* nextQ) -> LayerOff {
    LayerOff lo;
    if (sp.quantized) {
      lo.w = appendBytes(sp.wPackedI8.data(), sp.wPackedI8.size() * 4);
      lo.s = appendBytes(sp.totScale.data(), sp.totScale.size() * 4);
    } else {
      lo.w = appendBytes(sp.wFloat.data(), sp.wFloat.size() * 4);
    }
    int cout4 = (sp.cout + 3) / 4;
    std::vector<float> bPad((size_t)cout4 * 4, 0.0f);
    for (int i = 0; i < sp.cout; i++) bPad[i] = sp.bias[i];
    lo.b = appendBytes(bPad.data(), bPad.size() * 4);
    lo.invQ = (nextQ && nextQ->quantized && nextQ->qin > 0.0f) ? (1.0f / nextQ->qin) : 0.0f;
    return lo;
  };

  for (int i = 0; i < 4; i++) offAlpha[i] = packLayer(model.alpha[i], i < 3 ? &model.alpha[i + 1] : nullptr);
  for (int i = 0; i < 4; i++) offGammaC[i] = packLayer(model.gammaC[i], i < 2 ? &model.gammaC[i + 1] : nullptr);
  for (int i = 0; i < 3; i++)
    offGamma[i] = packLayer(model.gamma[i], (i == 0 && !model.hasGammaCtx) ? &model.gamma[1] : nullptr);
  if (model.hasGammaCtx) {
    for (int i = 0; i < 6; i++)
      offGammaCtx[i] = packLayer(model.gammaCtx[i], i < 3 ? &model.gammaCtx[i + 1] : nullptr);
  }
  offRefStem = packLayer(model.refineStem, &model.refineBody[0]);
  if (model.refineTIn) {
    offRefTWeight = appendBytes(model.refineTWeight, 16 * sizeof(float));
  }
  offRefBody[0] = packLayer(model.refineBody[0], model.hasRefineCtx ? nullptr : &model.refineBody[1]);
  if (model.hasRefineCtx) {
    for (int i = 0; i < 6; i++)
      offRefCtx[i] = packLayer(model.refineCtx[i], i < 3 ? &model.refineCtx[i + 1] : nullptr);
  }
  offRefBody[1] = packLayer(model.refineBody[1], nullptr);
  offRefOut = packLayer(model.refineOut, nullptr);

  const uint64_t cSize = alignUp(std::max<size_t>(cbuf.size(), 256), 256);
  constRes = makeBuffer(dev.Get(), cSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE);
  totalGpuBytes += (size_t)cSize;
  {
    auto up = makeBuffer(dev.Get(), cSize, D3D12_HEAP_TYPE_UPLOAD);
    void* p = nullptr;
    CK(up->Map(0, nullptr, &p));
    memcpy(p, cbuf.data(), cbuf.size());
    up->Unmap(0, nullptr);
    oneShotWait([&](ID3D12GraphicsCommandList* c) { c->CopyBufferRegion(constRes.Get(), 0, up.Get(), 0, cSize); });
  }

  // 2. Texture2DArray resources across eyes & slices
  const UINT E = (UINT)cfg.eyes;
  const UINT nPairs = (UINT)std::max(1, cfg.pairSlots);
  pyrTex = createTex2DArray(dev.Get(), W, H, 2 * E, 5, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &totalGpuBytes);
  for (int l = 0; l < 5; l++) {
    UINT lw = (UINT)(W >> (l + 2)), lh = (UINT)(H >> (l + 2));
    featTex[l] = createTex2DArray(dev.Get(), lw, lh, 3 * 2 * E, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                  &totalGpuBytes);
  }
  dInitTex = createTex2DArray(dev.Get(), W / 64, H / 64, E, 1, DXGI_FORMAT_R32G32_FLOAT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              &totalGpuBytes);
  for (int l = 1; l <= 4; l++) {
    UINT lw = (UINT)(W >> (l + 2)), lh = (UINT)(H >> (l + 2));
    dLvlTex[l] = createTex2DArray(dev.Get(), lw, lh, E, 1, DXGI_FORMAT_R32G32_FLOAT,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  &totalGpuBytes);
    if (l <= 3) {
      dGatedTex[l] = createTex2DArray(dev.Get(), lw, lh, E, 1, DXGI_FORMAT_R32G32_FLOAT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                      &totalGpuBytes);
    }
  }
  dpTex = createTex2DArray(dev.Get(), W / 4, H / 4, E, 4, DXGI_FORMAT_R32G32_FLOAT,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &totalGpuBytes);
  pfTex = createTex2DArray(dev.Get(), W / 8, H / 8, E, 1, DXGI_FORMAT_R16G16B16A16_FLOAT,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           &totalGpuBytes);
  for (int i = 0; i <= kVsPairs; i++) {
    flowGridTex[i] = createTex2DArray(dev.Get(), W / 4, H / 4, E, 1, DXGI_FORMAT_R32G32_FLOAT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &totalGpuBytes);
  }
  for (UINT p = 0; p < nPairs; p++) {
    flowDeltaS2[p] = createTex2DArray(dev.Get(), W / 2, H / 2, E, 1, DXGI_FORMAT_R16G16B16A16_FLOAT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &totalGpuBytes);
    maskDeltaS2[p] = createTex2DArray(dev.Get(), W / 2, H / 2, E, 1, DXGI_FORMAT_R16_FLOAT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &totalGpuBytes);
  }

  // Clear flowGridTex[0..kVsPairs] to zero on creation
  {
    const UINT gw = (UINT)(W / 4), gh = (UINT)(H / 4);
    const UINT pitch = (UINT)alignUp((UINT64)gw * 8, 256);
    const uint64_t eyeBytes = (uint64_t)pitch * gh;
    const uint64_t totalZero = eyeBytes * E;
    auto zup = makeBuffer(dev.Get(), alignUp(totalZero, 512), D3D12_HEAP_TYPE_UPLOAD);
    void* p = nullptr;
    CK(zup->Map(0, nullptr, &p));
    memset(p, 0, (size_t)totalZero);
    zup->Unmap(0, nullptr);
    oneShotWait([&](ID3D12GraphicsCommandList* c) {
      for (int i = 0; i <= kVsPairs; i++) {
        auto b0 = transition(flowGridTex[i].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        c->ResourceBarrier(1, &b0);
        for (UINT e = 0; e < E; e++) {
          D3D12_TEXTURE_COPY_LOCATION dst{flowGridTex[i].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
          dst.SubresourceIndex = e;
          D3D12_TEXTURE_COPY_LOCATION src{zup.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
          src.PlacedFootprint.Offset = (UINT64)e * eyeBytes;
          src.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32_FLOAT, gw, gh, 1, pitch};
          c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        auto b1 = transition(flowGridTex[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        c->ResourceBarrier(1, &b1);
      }
    });
  }

  // 3. Aliased scratch buffer across non-overlapping phases (Alpha, GammaC/Gamma, RefineUp)
  // Alpha: all 5 levels summed = ~1.333 * L0 size
  auto sumPyrBytes = [&](uint64_t l0PerSlice) {
    uint64_t s = 0;
    for (int l = 0; l < 5; l++) s += alignUp(l0PerSlice >> (2 * l), 256);
    return s;
  };
  uint64_t maxSlices = 2 * E;
  strideA0 = sumPyrBytes((uint64_t)(W / 2) * (H / 2) * 4);
  strideA1 = sumPyrBytes((uint64_t)(W / 2) * (H / 2) * 4);
  strideA2 = sumPyrBytes((uint64_t)(W / 4) * (H / 4) * 12);
  offA0 = 0;
  offA1 = alignUp(offA0 + strideA0 * maxSlices, 256);
  offA2 = 0;  // reuses offA0 after c1 completes
  uint64_t peakAlpha = std::max(offA1 + strideA1 * maxSlices, offA2 + strideA2 * maxSlices);

  // GammaC / Gamma peak (at L0: W/4 x H/4):
  uint64_t nL0 = (uint64_t)(W / 4) * (H / 4);
  strideGc = alignUp(nL0 * 16 * 2, 256);  // up to 16ch f16 (32 B/px)
  offGc0 = 0;
  offGc1 = alignUp(offGc0 + strideGc * E, 256);
  offGc2 = 0;
  uint64_t peakGc = offGc1 + strideGc * E;

  strideCtx1 = alignUp(nL0 * 16, 256);
  strideCtx2 = alignUp(std::max<uint64_t>(nL0 / 4, 1) * 16, 256);
  strideCtx4A = alignUp(std::max<uint64_t>(nL0 / 16, 1) * 16, 256);
  strideCtx4B = alignUp(std::max<uint64_t>(nL0 / 16, 1) * 32, 256);

  strideGIn = alignUp(nL0 * (model.hasTFlow ? 44 : 40), 256);
  strideGCtxIn = model.hasGammaCtx ? alignUp(nL0 * 20, 256) : 0;
  strideG0 = alignUp(nL0 * (model.gammaCh == 16 ? (model.hasGammaCtx ? 32 : 16) : 8), 256);
  strideG1 = alignUp(nL0 * (uint64_t)(model.gammaCh * 2), 256);
  offGIn = 0;
  offGCtxIn = alignUp(offGIn + strideGIn * E, 256);
  offG0 = alignUp(offGCtxIn + strideGCtxIn * E, 256);
  uint64_t peakGamma = 0;
  if (model.hasGammaCtx) {
    offG1 = offG0;
    offGCtx1 = alignUp(offG0 + strideG0 * E, 256);
    offGCtx2 = alignUp(offGCtx1 + strideCtx1 * E, 256);
    offGCtx4A = alignUp(offGCtx2 + strideCtx2 * E, 256);
    offGCtx4B = alignUp(offGCtx4A + strideCtx4A * E, 256);
    peakGamma = offGCtx4B + strideCtx4B * E;
  } else {
    offG1 = 0;
    peakGamma = std::max(offG0 + strideG0 * E, offG1 + strideG1 * E);
  }

  // RefineUp (W/4 x H/4, 16ch int8 = 16 B/px, or 16ch f16 = 32 B/px when hasRefineCtx):
  strideRef = alignUp(nL0 * 16, 256);
  strideRefB0 = alignUp(nL0 * (model.hasRefineCtx ? 32 : 16), 256);
  offRStem = 0;
  offRB0 = alignUp(offRStem + strideRef * E, 256);
  uint64_t peakRef = offRB0 + strideRefB0 * E;
  if (model.hasRefineCtx) {
    offRCtx1 = peakRef;
    offRCtx2 = alignUp(offRCtx1 + strideCtx1 * E, 256);
    offRCtx4A = alignUp(offRCtx2 + strideCtx2 * E, 256);
    offRCtx4B = alignUp(offRCtx4A + strideCtx4A * E, 256);
    peakRef = offRCtx4B + strideCtx4B * E;
  }

  uint64_t scratchBytes = std::max({peakAlpha, peakGc, peakGamma, peakRef, (uint64_t)256});
  scratchBuf = makeBuffer(dev.Get(), scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  totalGpuBytes += (size_t)scratchBytes;

  if (cfg.verify) {
    uint64_t inBytes = alignUp((uint64_t)3 * W * H * 4, 256);
    for (UINT e = 0; e < E; e++) {
      for (int f = 0; f < 2; f++) {
        verifyInBuf[e][f] = makeBuffer(dev.Get(), inBytes, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
    }
    verifyFlowEyeStride = alignUp((uint64_t)4 * W * H * 4, 256);
    verifyMaskOff = verifyFlowEyeStride * E;
    verifyMaskEyeStride = alignUp((uint64_t)W * H * 4, 256);
    verifyOutBuf = makeBuffer(dev.Get(), verifyMaskOff + verifyMaskEyeStride * E, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  }
}

void NativeFgEngine::createPipelines() {
  // Unified Root Signature:
  //   0: RootConstants (b0, 16 DWORDs)
  //   1: RootSRV (t0, constRes)
  //   2: RootSRV (t1, srcA)
  //   3: RootSRV (t2, srcB)
  //   4: RootUAV (u0, dstA)
  //   5: DescriptorTable SRV (t10..t16, 7)
  //   6: DescriptorTable UAV (u10..u14, 5)
  D3D12_DESCRIPTOR_RANGE srvR{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 7, 10, 0, 0};
  D3D12_DESCRIPTOR_RANGE uavR{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 5, 10, 0, 0};
  D3D12_ROOT_PARAMETER ps[7]{};
  ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  ps[0].Constants = {0, 0, 16};
  ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  ps[1].Descriptor = {0, 0};
  ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  ps[2].Descriptor = {1, 0};
  ps[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  ps[3].Descriptor = {2, 0};
  ps[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  ps[4].Descriptor = {0, 0};
  ps[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  ps[5].DescriptorTable = {1, &srvR};
  ps[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  ps[6].DescriptorTable = {1, &uavR};

  D3D12_STATIC_SAMPLER_DESC ss[2]{};
  ss[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  ss[0].AddressU = ss[0].AddressV = ss[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  ss[0].ShaderRegister = 0;
  ss[0].MaxLOD = D3D12_FLOAT32_MAX;
  ss[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
  ss[1].AddressU = ss[1].AddressV = ss[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  ss[1].ShaderRegister = 1;
  ss[1].MaxLOD = D3D12_FLOAT32_MAX;

  D3D12_ROOT_SIGNATURE_DESC rsd{7, ps, 2, ss, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsb, err;
  if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err)))
    throw std::runtime_error(std::string("NativeFgEngine rootSig: ") + (err ? (const char*)err->GetBufferPointer() : "?"));
  CK(dev->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs)));

  auto makePso = [&](const char* name, const char* body) {
    std::string src = std::string(native_shaders::kCommonHeader) + body;
    auto dxil = dxc->compileCached(cfg.cacheDir, name, src, L"main", L"cs_6_4", {L"-O3", L"-enable-16bit-types"});
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = rs.Get();
    d.CS = {dxil.data(), dxil.size()};
    ComPtr<ID3D12PipelineState> p;
    CK(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p)));
    return p;
  };

  psoIngestPyr = makePso("ingest_pyr", native_shaders::kIngestLumaPyrHLSL);
  psoIngestPyr2x = makePso("ingest_pyr2x", native_shaders::kIngestLumaPyr2xHLSL);
  if (cfg.verify) {
    psoIngestPlanar = makePso("ingest_planar", native_shaders::kIngestFromPlanarHLSL);
    psoVerifyOut = makePso("verify_out", native_shaders::kVerifyFlowMaskHLSL);
  }
  psoAlphaC0 = makePso("alpha_c0", native_shaders::kAlphaC0HLSL);
  psoAlphaC1 = makePso("alpha_c1", native_shaders::kAlphaC1I8HLSL);
  psoAlphaC2 = makePso("alpha_c2", native_shaders::kAlphaC2I8HLSL);
  psoAlphaC3 = makePso("alpha_c3", native_shaders::kAlphaC3I8HLSL);
  psoTinit = makePso("tinit", native_shaders::kTinitHLSL);
  psoPrepareDp0 = makePso("prepare_dp0", native_shaders::kPrepareDp0HLSL);
  psoTemporalGate = makePso("temporal_gate", native_shaders::kTemporalGateHLSL);
  psoWarpBicorr = makePso("warp_bicorr", native_shaders::kWarpBicorrHLSL);
  psoConvI8_16 = makePso("conv_i8_16", native_shaders::kConvI8_16OutHLSL);
  psoConvI8_16S2 = makePso("conv_i8_16_s2", native_shaders::kConvI8_16_S2HLSL);
  psoGammaCOut = makePso("gamma_c_out", native_shaders::kGammaCOutHLSL);
  psoWarpBicorrPack = makePso("warp_bicorr_pack", native_shaders::kWarpBicorrPackHLSL);
  psoGamma0 = makePso("gamma0", native_shaders::kGamma0I8HLSL);
  psoGamma0_16 = makePso("gamma0_16", native_shaders::kGamma0_16HLSL);
  psoGamma1 = makePso("gamma1", native_shaders::kGamma1I8HLSL);
  psoGammaOut = makePso("gamma_out", native_shaders::kGammaOutHLSL);
  psoGammaOut16 = makePso("gamma_out_16", native_shaders::kGammaOut16HLSL);
  psoCtxUp1 = makePso("ctx_up1", native_shaders::kCtxUp1HLSL);
  psoCtxOutAdd = makePso("ctx_out_add", native_shaders::kCtxOutAddHLSL);
  psoRefineStem = makePso("refine_stem", native_shaders::kRefineUpStemHLSL);
  psoRefineTail = makePso("refine_tail", native_shaders::kRefineBody1OutTailHLSL);
  psoComposite = makePso("composite", native_shaders::kNativeCompositeHLSL);
}

void NativeFgEngine::populateInternalDescriptors(ID3D12DescriptorHeap* h) {
  auto base = h->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) {
    auto x = base;
    x.ptr += (SIZE_T)i * incr;
    return x;
  };
  auto srvArr = [&](ID3D12Resource* r, DXGI_FORMAT fmt, UINT slices, UINT mips, int slot) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = fmt;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2DArray = {0, mips, 0, slices, 0, 0.0f};
    dev->CreateShaderResourceView(r, &d, at(slot));
  };
  auto uavArr = [&](ID3D12Resource* r, DXGI_FORMAT fmt, UINT slices, UINT mip, int slot) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = fmt;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    d.Texture2DArray = {mip, 0, slices, 0};
    dev->CreateUnorderedAccessView(r, nullptr, &d, at(slot));
  };

  const UINT E = (UINT)cfg.eyes;
  const int nPairs = std::max(1, cfg.pairSlots);

  for (UINT m = 0; m < 5; m++) uavArr(pyrTex.Get(), DXGI_FORMAT_R16_FLOAT, 2 * E, m, kBlkPyrUav + (int)m);
  srvArr(pyrTex.Get(), DXGI_FORMAT_R16_FLOAT, 2 * E, 5, kBlkPyrSrv);

  for (int l = 0; l < 5; l++) uavArr(featTex[l].Get(), DXGI_FORMAT_R8G8B8A8_SINT, 3 * 2 * E, 0, kBlkFeatUav + l);

  for (int idx = 0; idx <= kVsPairs; idx++) {
    srvArr(flowGridTex[idx].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkTinitSrv + idx * 2 + 0);
    srvArr(featTex[4].Get(), DXGI_FORMAT_R8G8B8A8_SNORM, 3 * 2 * E, 1, kBlkTinitSrv + idx * 2 + 1);
  }
  uavArr(dInitTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 0, kBlkDOutUav + 0);
  for (int l = 1; l <= 4; l++) uavArr(dLvlTex[l].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 0, kBlkDOutUav + l);

  // Level l reads d from dIn = (l == 4) ? dInitTex : dLvlTex[l + 1]
  for (int l = 0; l < 5; l++) {
    ID3D12Resource* dIn = (l == 4) ? dInitTex.Get() : dLvlTex[l + 1].Get();
    int b = kBlkWbSrv + l * 4;
    srvArr(featTex[l].Get(), DXGI_FORMAT_R8G8B8A8_SNORM, 3 * 2 * E, 1, b + 0);
    srvArr(dIn, DXGI_FORMAT_R32G32_FLOAT, E, 1, b + 1);
    srvArr(pfTex.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 1, b + 2);
    srvArr(dpTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 4, b + 3);
  }
  for (int l = 1; l <= 3; l++) {
    int b = kBlkWbGatedSrv + (l - 1) * 4;
    srvArr(featTex[l].Get(), DXGI_FORMAT_R8G8B8A8_SNORM, 3 * 2 * E, 1, b + 0);
    srvArr(dGatedTex[l].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, b + 1);
    srvArr(pfTex.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 1, b + 2);
    srvArr(dpTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 4, b + 3);
  }
  srvArr(dInitTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkDInSrv + 0);
  for (int l = 1; l <= 4; l++) srvArr(dLvlTex[l].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkDInSrv + l);
  for (int l = 1; l <= 3; l++) srvArr(dGatedTex[l].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkDInGatedSrv + (l - 1));
  for (UINT m = 0; m < 4; m++) uavArr(dpTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, m, kBlkDpUav + (int)m);
  srvArr(dpTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 4, kBlkDpSrv);
  for (int l = 1; l <= 3; l++) {
    int b = kBlkTgateSrv + (l - 1) * 3;
    srvArr(featTex[l].Get(), DXGI_FORMAT_R8G8B8A8_SNORM, 3 * 2 * E, 1, b + 0);
    srvArr(dLvlTex[l + 1].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, b + 1);
    srvArr(dpTex.Get(), DXGI_FORMAT_R32G32_FLOAT, E, 4, b + 2);
    uavArr(dGatedTex[l].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 0, kBlkGateUav + (l - 1));
  }

  uavArr(dLvlTex[1].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 0, kBlkGammaOutUav + 0);
  uavArr(pfTex.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 0, kBlkGammaOutUav + 1);
  for (int p = 0; p < nPairs; p++) {
    uavArr(flowGridTex[p].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 0, kBlkFlowOutUav + p * 2 + 0);
    uavArr(pfTex.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 0, kBlkFlowOutUav + p * 2 + 1);

    srvArr(pyrTex.Get(), DXGI_FORMAT_R16_FLOAT, 2 * E, 5, kBlkRefStemSrv + p * 2 + 0);
    srvArr(flowGridTex[p].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkRefStemSrv + p * 2 + 1);

    uavArr(flowDeltaS2[p].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 0, kBlkRefTailUav + p * 2 + 0);
    uavArr(maskDeltaS2[p].Get(), DXGI_FORMAT_R16_FLOAT, E, 0, kBlkRefTailUav + p * 2 + 1);

    srvArr(flowGridTex[p].Get(), DXGI_FORMAT_R32G32_FLOAT, E, 1, kBlkVerifySrv + p * 3 + 0);
    srvArr(flowDeltaS2[p].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, E, 1, kBlkVerifySrv + p * 3 + 1);
    srvArr(maskDeltaS2[p].Get(), DXGI_FORMAT_R16_FLOAT, E, 1, kBlkVerifySrv + p * 3 + 2);
  }
}

void NativeFgEngine::createTextures(const std::vector<uint8_t>* prevImg, const std::vector<uint8_t>* curImg) {
  TexSet ts;
  ts.OW = OW;
  ts.OH = OH;
  ts.external = false;
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapTotal, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  populateInternalDescriptors(ts.heap.Get());

  auto defImg = [&]() {
    std::vector<uint8_t> img((size_t)OW * OH * 4);
    for (size_t i = 0; i < img.size(); i++) img[i] = (uint8_t)((i * 2654435761u) >> 24);
    return img;
  };
  auto uploadT = [&](ID3D12Resource* t, const std::vector<uint8_t>& rgba) {
    UINT pitch = (UINT)alignUp((UINT)OW * 4, 256);
    auto up = makeBuffer(dev.Get(), (uint64_t)pitch * OH, D3D12_HEAP_TYPE_UPLOAD);
    uint8_t* p = nullptr;
    CK(up->Map(0, nullptr, (void**)&p));
    for (int y = 0; y < OH; y++) memcpy(p + (size_t)y * pitch, rgba.data() + (size_t)y * OW * 4, (size_t)OW * 4);
    up->Unmap(0, nullptr);
    oneShotWait([&](ID3D12GraphicsCommandList* c) {
      D3D12_TEXTURE_COPY_LOCATION dst{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
      D3D12_TEXTURE_COPY_LOCATION src{up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
      src.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, (UINT)OW, (UINT)OH, 1, pitch};
      c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
      auto b = transition(t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      c->ResourceBarrier(1, &b);
    });
  };

  std::vector<uint8_t> dImg = curImg ? *curImg : defImg();
  for (int e = 0; e < cfg.eyes; e++) {
    for (int p = 0; p < 2; p++) {
      ts.ring[e][p] = createTex2DArray(dev.Get(), OW, OH, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATE_COPY_DEST);
      uploadT(ts.ring[e][p].Get(), (p == 0 && prevImg) ? *prevImg : dImg);
    }
    ts.outTex[e] = createTex2DArray(dev.Get(), OW, OH, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  }

  auto base = ts.heap->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) {
    auto x = base;
    x.ptr += (SIZE_T)i * incr;
    return x;
  };
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_SHADER_RESOURCE_VIEW_DESC sdArr{};
  sdArr.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  sdArr.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sdArr.Texture2DArray = {0, 1, 0, (UINT)cfg.eyes, 0, 0.0f};
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;

  for (int par = 0; par < 2; par++) {
    int prevIdx = par ^ 1, curIdx = par;
    int blk = kBlkExtBase + par * 7;
    dev->CreateShaderResourceView(ts.ring[0][prevIdx].Get(), &sd, at(blk + 0));
    dev->CreateShaderResourceView(ts.ring[0][curIdx].Get(), &sd, at(blk + 1));
    int e1 = cfg.eyes > 1 ? 1 : 0;
    dev->CreateShaderResourceView(ts.ring[e1][prevIdx].Get(), &sd, at(blk + 2));
    dev->CreateShaderResourceView(ts.ring[e1][curIdx].Get(), &sd, at(blk + 3));
    sdArr.Format = DXGI_FORMAT_R32G32_FLOAT;
    dev->CreateShaderResourceView(flowGridTex[0].Get(), &sdArr, at(blk + 4));
    sdArr.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    dev->CreateShaderResourceView(flowDeltaS2[0].Get(), &sdArr, at(blk + 5));
    sdArr.Format = DXGI_FORMAT_R16_FLOAT;
    dev->CreateShaderResourceView(maskDeltaS2[0].Get(), &sdArr, at(blk + 6));
  }
  int outBlk = kBlkExtOut;
  dev->CreateUnorderedAccessView(ts.outTex[0].Get(), nullptr, &ud, at(outBlk + 0));
  dev->CreateUnorderedAccessView(ts.outTex[cfg.eyes > 1 ? 1 : 0].Get(), nullptr, &ud, at(outBlk + 1));

  texSets.push_back(std::move(ts));
  selectSet((int)texSets.size() - 1);
}

int NativeFgEngine::addExternalSet(ID3D12Resource* const ringIn[2][2], ID3D12Resource* const out[2], int w, int h,
                                   DXGI_FORMAT viewFmt) {
  TexSet ts;
  ts.OW = w;
  ts.OH = h;
  ts.external = true;
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapTotal, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  populateInternalDescriptors(ts.heap.Get());

  for (int e = 0; e < cfg.eyes; e++) {
    for (int p = 0; p < 2; p++) ts.ring[e][p] = ringIn[e][p];
    ts.outTex[e] = out[e];
  }
  auto base = ts.heap->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) {
    auto x = base;
    x.ptr += (SIZE_T)i * incr;
    return x;
  };
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = viewFmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_SHADER_RESOURCE_VIEW_DESC sdArr{};
  sdArr.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  sdArr.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sdArr.Texture2DArray = {0, 1, 0, (UINT)cfg.eyes, 0, 0.0f};
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;

  const int e1 = cfg.eyes > 1 ? 1 : 0;
  for (int par = 0; par < 2; par++) {
    int prevIdx = par ^ 1, curIdx = par;
    int blk = kBlkExtBase + par * 7;
    dev->CreateShaderResourceView(ringIn[0][prevIdx], &sd, at(blk + 0));
    dev->CreateShaderResourceView(ringIn[0][curIdx], &sd, at(blk + 1));
    dev->CreateShaderResourceView(ringIn[e1][prevIdx], &sd, at(blk + 2));
    dev->CreateShaderResourceView(ringIn[e1][curIdx], &sd, at(blk + 3));
    sdArr.Format = DXGI_FORMAT_R32G32_FLOAT;
    dev->CreateShaderResourceView(flowGridTex[0].Get(), &sdArr, at(blk + 4));
    sdArr.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    dev->CreateShaderResourceView(flowDeltaS2[0].Get(), &sdArr, at(blk + 5));
    sdArr.Format = DXGI_FORMAT_R16_FLOAT;
    dev->CreateShaderResourceView(maskDeltaS2[0].Get(), &sdArr, at(blk + 6));
  }
  int outBlk = kBlkExtOut;
  dev->CreateUnorderedAccessView(out[0], nullptr, &ud, at(outBlk + 0));
  dev->CreateUnorderedAccessView(out[e1], nullptr, &ud, at(outBlk + 1));

  texSets.push_back(std::move(ts));
  return (int)texSets.size() - 1;
}

int NativeFgEngine::addExternalVsyncSet(ID3D12Resource* const ringIn[2][kVsRings], ID3D12Resource* const pairPrevIn[kVsPairs][2],
                                        ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt) {
  TexSet ts;
  ts.OW = w;
  ts.OH = h;
  ts.external = true;
  ts.vsync = true;
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapTotal, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  populateInternalDescriptors(ts.heap.Get());

  for (int e = 0; e < cfg.eyes; e++) {
    for (int r = 0; r < kVsRings; r++) ts.vsRing[e][r] = ringIn[e][r];
    for (int p = 0; p < kVsPairs; p++) ts.vsPrev[p][e] = pairPrevIn[p][e];
    ts.outTex[e] = out[e];
  }
  auto base = ts.heap->GetCPUDescriptorHandleForHeapStart();
  auto at = [&](int i) {
    auto x = base;
    x.ptr += (SIZE_T)i * incr;
    return x;
  };
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = viewFmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_SHADER_RESOURCE_VIEW_DESC sdArr{};
  sdArr.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  sdArr.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sdArr.Texture2DArray = {0, 1, 0, (UINT)cfg.eyes, 0, 0.0f};
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;

  const int e1 = cfg.eyes > 1 ? 1 : 0;
  for (int p = 0; p < kVsPairs; p++) {
    for (int r = 0; r < kVsRings; r++) {
      int blk = kBlkExtBase + (p * kVsRings + r) * 7;
      dev->CreateShaderResourceView(pairPrevIn[p][0], &sd, at(blk + 0));
      dev->CreateShaderResourceView(ringIn[0][r], &sd, at(blk + 1));
      dev->CreateShaderResourceView(pairPrevIn[p][e1], &sd, at(blk + 2));
      dev->CreateShaderResourceView(ringIn[e1][r], &sd, at(blk + 3));
      sdArr.Format = DXGI_FORMAT_R32G32_FLOAT;
      dev->CreateShaderResourceView(flowGridTex[p].Get(), &sdArr, at(blk + 4));
      sdArr.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
      dev->CreateShaderResourceView(flowDeltaS2[p].Get(), &sdArr, at(blk + 5));
      sdArr.Format = DXGI_FORMAT_R16_FLOAT;
      dev->CreateShaderResourceView(maskDeltaS2[p].Get(), &sdArr, at(blk + 6));
    }
  }
  int outBlk = kBlkExtOut;
  dev->CreateUnorderedAccessView(out[0], nullptr, &ud, at(outBlk + 0));
  dev->CreateUnorderedAccessView(out[e1], nullptr, &ud, at(outBlk + 1));

  texSets.push_back(std::move(ts));
  return (int)texSets.size() - 1;
}

void NativeFgEngine::selectSet(int i) {
  auto& ts = texSets.at(i);
  OW = ts.OW;
  OH = ts.OH;
  curSet = i;
}

void NativeFgEngine::createFrameObjects() {
  for (int s = 0; s < 2; s++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&alloc[s])));
  CK(dev->CreateCommandList(0, qtype, alloc[0].Get(), nullptr, IID_PPV_ARGS(&cl)));
  CK(cl->Close());
  for (int k = 0; k < 4; k++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&compAlloc[k])));
  CK(dev->CreateCommandList(0, qtype, compAlloc[0].Get(), nullptr, IID_PPV_ARGS(&compCl)));
  CK(compCl->Close());
  D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16};
  CK(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)));
  tsRb = makeBuffer(dev.Get(), 16 * 8, D3D12_HEAP_TYPE_READBACK);
}

D3D12_GPU_DESCRIPTOR_HANDLE NativeFgEngine::descAt(const TexSet& ts, int i) const {
  auto h = ts.heap->GetGPUDescriptorHandleForHeapStart();
  h.ptr += (UINT64)i * incr;
  return h;
}

void NativeFgEngine::uavBarriers(ID3D12GraphicsCommandList* c, ID3D12Resource* const* res, int n) {
  D3D12_RESOURCE_BARRIER bs[8];
  for (int i = 0; i < n; i++) bs[i] = uavBarrier(res[i]);
  c->ResourceBarrier((UINT)n, bs);
  lastBarriers += n;
}

void NativeFgEngine::externalBarriers(ID3D12GraphicsCommandList* c, bool in, int pair, int ringIdx, bool needOut,
                                      int setIdx) {
  const TexSet& ts = (setIdx >= 0) ? texSets.at(setIdx) : texSets.at(curSet);
  if (!ts.external) return;
  std::vector<D3D12_RESOURCE_BARRIER> bs;
  for (int e = 0; e < cfg.eyes; e++) {
    if (ts.vsync && ringIdx >= 0) {
      bs.push_back(transition(ts.vsPrev[pair][e].Get(), D3D12_RESOURCE_STATE_COMMON,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
      bs.push_back(transition(ts.vsRing[e][ringIdx].Get(), D3D12_RESOURCE_STATE_COMMON,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    } else {
      for (int p = 0; p < 2; p++)
        bs.push_back(transition(ts.ring[e][p].Get(), D3D12_RESOURCE_STATE_COMMON,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    }
    if (needOut)
      bs.push_back(transition(ts.outTex[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
  }
  if (!in)
    for (auto& b : bs) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
  if (!bs.empty()) c->ResourceBarrier((UINT)bs.size(), bs.data());
}

void NativeFgEngine::recordComposite(ID3D12GraphicsCommandList* c, int parity, float alpha, int pair, int ringIdx,
                                     int setIdx) {
  const TexSet& ts = (setIdx >= 0) ? texSets.at(setIdx) : texSets.at(curSet);
  const int slotIdx = (ts.vsync && ringIdx >= 0) ? (pair * kVsRings + ringIdx) : (parity & 1);
  c->SetPipelineState(psoComposite.Get());
  UINT k[16] = {(UINT)W, (UINT)H, (UINT)ts.OW, (UINT)ts.OH, f2u(rule), f2u(alpha), f2u(model.upMaskBias), 0};
  c->SetComputeRoot32BitConstants(0, 16, k, 0);
  c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkExtBase + slotIdx * 7));
  c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkExtOut));
  c->Dispatch((UINT)(ts.OW + 7) / 8, (UINT)(ts.OH + 7) / 8, (UINT)cfg.eyes);
}

uint64_t NativeFgEngine::submitCompositeOnly(int slot, int parity, float alpha, int pair, int ringIdx, int setIdx) {
  int aIdx = slot & 3;
  ID3D12CommandQueue* cq = compQ ? compQ.Get() : q.Get();
  Fence* cf = compFence ? compFence.get() : fence.get();
  if (compFenceVal[aIdx] > 0 && !cf->done(compFenceVal[aIdx])) cf->wait(compFenceVal[aIdx]);
  CK(compAlloc[aIdx]->Reset());
  CK(compCl->Reset(compAlloc[aIdx].Get(), nullptr));
  const int effSet = (setIdx >= 0) ? setIdx : curSet;
  const TexSet& ts = texSets.at(effSet);
  ID3D12DescriptorHeap* hs[] = {ts.heap.Get()};
  compCl->SetDescriptorHeaps(1, hs);
  compCl->SetComputeRootSignature(rs.Get());
  compCl->SetComputeRootShaderResourceView(1, constRes->GetGPUVirtualAddress());
  externalBarriers(compCl.Get(), true, pair, ringIdx, true, effSet);
  recordComposite(compCl.Get(), parity, alpha, pair, ringIdx, effSet);
  externalBarriers(compCl.Get(), false, pair, ringIdx, true, effSet);
  CK(compCl->Close());
  ID3D12CommandList* l[] = {compCl.Get()};
  cq->ExecuteCommandLists(1, l);
  uint64_t v = cf->signal(cq);
  compFenceVal[aIdx] = v;
  return v;
}

void NativeFgEngine::recordContextBranch(ID3D12GraphicsCommandList* c, UINT w1, UINT h1, const LayerOff ctxOff[6],
                                         const ConvLayerSpec ctxSpec[6], uint64_t inOff, uint64_t inStride,
                                         uint64_t hOff, uint64_t hStride, uint64_t outOff, uint64_t outStride,
                                         uint64_t c1Off, uint64_t c2Off, uint64_t c4aOff, uint64_t c4bOff,
                                         float invQNext) {
  UINT w2 = w1 >> 1, h2 = h1 >> 1;
  UINT w4 = w1 >> 2, h4 = h1 >> 2;
  ID3D12Resource* r = scratchBuf.Get();

  // 0: ctx.in1 (cin4 in {4,5} -> 16 i8 @ w1,h1)
  c->SetPipelineState(psoConvI8_16.Get());
  {
    UINT cin4 = (UINT)((ctxSpec[0].cin + 3) / 4);
    UINT k[16] = {w1, h1, cin4, 0u,
                  ctxOff[0].w, ctxOff[0].b, ctxOff[0].s, f2u(ctxOff[0].invQ),
                  (UINT)inOff, (UINT)c1Off, (UINT)inStride, (UINT)strideCtx1,
                  f2u(ctxSpec[0].slope), 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w1 + 7) / 8, (h1 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);

  // 1: ctx.down1 (16->16 s=2 i8 @ w2,h2)
  c->SetPipelineState(psoConvI8_16S2.Get());
  {
    UINT k[16] = {w1, h1, w2, h2,
                  ctxOff[1].w, ctxOff[1].b, ctxOff[1].s, f2u(ctxOff[1].invQ),
                  (UINT)c1Off, (UINT)c2Off, (UINT)strideCtx1, (UINT)strideCtx2,
                  f2u(ctxSpec[1].slope), 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w2 + 7) / 8, (h2 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);

  // 2: ctx.down2 (16->16 s=2 i8 @ w4,h4)
  {
    UINT k[16] = {w2, h2, w4, h4,
                  ctxOff[2].w, ctxOff[2].b, ctxOff[2].s, f2u(ctxOff[2].invQ),
                  (UINT)c2Off, (UINT)c4aOff, (UINT)strideCtx2, (UINT)strideCtx4A,
                  f2u(ctxSpec[2].slope), 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w4 + 7) / 8, (h4 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);

  // 3: ctx.bot (16->16 s=1 f16 @ w4,h4)
  c->SetPipelineState(psoConvI8_16.Get());
  {
    UINT k[16] = {w4, h4, 4u, 1u,
                  ctxOff[3].w, ctxOff[3].b, ctxOff[3].s, 0u,
                  (UINT)c4aOff, (UINT)c4bOff, (UINT)strideCtx4A, (UINT)strideCtx4B,
                  f2u(ctxSpec[3].slope), 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w4 + 7) / 8, (h4 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);

  // 4: ctx.up1 (bilinear(x4_bot) + x2 -> 32->16 s=1 f16 @ w2,h2 -> writes c1Off)
  c->SetPipelineState(psoCtxUp1.Get());
  {
    float invQUp1 = (ctxSpec[4].qin > 0.0f) ? (1.0f / ctxSpec[4].qin) : 0.0f;
    float x2Ratio = (ctxSpec[2].qin > 0.0f && ctxSpec[4].qin > 0.0f && fabsf(ctxSpec[2].qin - ctxSpec[4].qin) > 1e-7f)
                      ? (ctxSpec[2].qin / ctxSpec[4].qin)
                      : 1.0f;
    UINT k[16] = {w2, h2, w4, h4,
                  ctxOff[4].w, ctxOff[4].b, ctxOff[4].s, f2u(invQUp1),
                  (UINT)c4bOff, (UINT)c2Off, (UINT)c1Off, (UINT)strideCtx4B,
                  (UINT)strideCtx2, (UINT)strideCtx1, f2u(ctxSpec[4].slope), f2u(x2Ratio)};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w2 + 7) / 8, (h2 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);

  // 5: ctx.out (bilinear(u1) -> 1x1 i8) + residual h -> quantPackI8(invQNext) @ w1,h1
  c->SetPipelineState(psoCtxOutAdd.Get());
  {
    float invQOut = (ctxSpec[5].qin > 0.0f) ? (1.0f / ctxSpec[5].qin) : 0.0f;
    UINT k[16] = {w1, h1, w2, h2,
                  ctxOff[5].w, ctxOff[5].b, ctxOff[5].s, f2u(invQOut),
                  (UINT)c1Off, (UINT)hOff, (UINT)outOff, (UINT)strideCtx1,
                  (UINT)hStride, (UINT)outStride, f2u(invQNext), 0u};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
  }
  c->Dispatch((w1 + 7) / 8, (h1 + 7) / 8, (UINT)cfg.eyes);
  uavBarriers(c, &r, 1);
}

uint64_t NativeFgEngine::submitFrame(int slot, int parity, bool ingest, float alpha, bool doComposite, int pair,
                                     int ringIdx) {
  lastBarriers = 0;
  CK(alloc[slot]->Reset());
  CK(cl->Reset(alloc[slot].Get(), nullptr));
  auto c = cl.Get();
  const TexSet& ts = texSets.at(curSet);
  ID3D12DescriptorHeap* hs[] = {ts.heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  c->SetComputeRootSignature(rs.Get());
  c->SetComputeRootShaderResourceView(1, constRes->GetGPUVirtualAddress());

  const D3D12_GPU_VIRTUAL_ADDRESS scratchVa = scratchBuf->GetGPUVirtualAddress();
  c->SetComputeRootShaderResourceView(2, scratchVa);
  c->SetComputeRootShaderResourceView(3, scratchVa);
  c->SetComputeRootUnorderedAccessView(4, scratchVa);

  auto tr = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    auto x = transition(r, a, b);
    c->ResourceBarrier(1, &x);
    lastBarriers++;
  };

  UINT q0 = (UINT)slot * 8;
  externalBarriers(c, true, pair, ringIdx, doComposite, curSet);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

  // ---- Stage 1: Ingest + Front (luma pyramid mip0..4)
  if (ingest) {
    const int extSlot = (ts.vsync && ringIdx >= 0) ? (pair * kVsRings + ringIdx) : (parity & 1);
    const bool exact2x = (ts.OW == 2 * W && ts.OH == 2 * H);
    c->SetPipelineState(exact2x ? psoIngestPyr2x.Get() : psoIngestPyr.Get());
    UINT k[16] = {(UINT)W, (UINT)H, (UINT)ts.OW, (UINT)ts.OH,
                  (UINT)cfg.eyes, f2u(model.lumaW[0]), f2u(model.lumaW[1]), f2u(model.lumaW[2]),
                  f2u(model.lumaB), 0, 0, 0, 0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkExtBase + extSlot * 7));
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkPyrUav));
    c->Dispatch((UINT)(W + 31) / 32, (UINT)(H + 31) / 32, (UINT)(2 * cfg.eyes));
  } else {
    // Verification mode: ingest planar fp32 in0/in1 buffers
    c->SetPipelineState(psoIngestPlanar.Get());
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkPyrUav));
    for (int e = 0; e < cfg.eyes; e++) {
      for (int f = 0; f < 2; f++) {
        UINT slice = (UINT)(e * 2 + f);
        c->SetComputeRootShaderResourceView(2, verifyInBuf[e][f]->GetGPUVirtualAddress());
        UINT k[16] = {(UINT)W, (UINT)H, (UINT)e, (UINT)f,
                      slice, f2u(model.lumaW[0]), f2u(model.lumaW[1]), f2u(model.lumaW[2]),
                      f2u(model.lumaB), 0, 0, 0, 0, 0, 0, 0};
        c->SetComputeRoot32BitConstants(0, 16, k, 0);
        c->Dispatch((UINT)(W + 31) / 32, (UINT)(H + 31) / 32, 1);
      }
    }
    c->SetComputeRootShaderResourceView(2, scratchVa);
  }
  tr(pyrTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);

  // ---- Stage 2: Alpha Feature Pyramid (L0..L4 batched across slices)
  const bool useCache = cfg.featCache && !cfg.verify && hasPrevFlow;
  const UINT nSlices = useCache ? (UINT)cfg.eyes : (UINT)(2 * cfg.eyes);
  const UINT pyrBase = useCache ? 1u : 0u;
  const UINT pyrStep = useCache ? 2u : 1u;
  const UINT prevFeatSlot = useCache ? (UINT)lastCurFeatSlot : 0u;
  const UINT curFeatSlot = useCache ? (UINT)(lastCurFeatSlot ^ 1) : 1u;
  const UINT featBase = useCache ? curFeatSlot : 0u;
  const UINT featStep = useCache ? 2u : 1u;

  {
    std::vector<D3D12_RESOURCE_BARRIER> fbs;
    for (int l = 0; l < 5; l++)
      fbs.push_back(transition(featTex[l].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    c->ResourceBarrier((UINT)fbs.size(), fbs.data());
    lastBarriers += (int)fbs.size();
  }

  auto lvlOff = [&](int l, uint64_t l0PerSlice) -> uint64_t {
    uint64_t o = 0;
    for (int i = 0; i < l; i++) o += alignUp(l0PerSlice >> (2 * i), 256);
    return o;
  };

  // Wave 1: c0 for all 5 levels
  c->SetPipelineState(psoAlphaC0.Get());
  c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkPyrSrv));
  for (int l = 0; l < 5; l++) {
    UINT inW = (UINT)(W >> l), inH = (UINT)(H >> l);
    UINT outW = inW >> 1, outH = inH >> 1;
    uint64_t dOff = offA0 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
    UINT k[16] = {inW, inH, outW, outH,
                  offAlpha[0].w, offAlpha[0].b, f2u(offAlpha[0].invQ), f2u(model.alpha[0].slope),
                  pyrBase, pyrStep, (UINT)dOff, (UINT)l,
                  (UINT)strideA0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((outW + 7) / 8, (outH + 7) / 8, nSlices);
  }
  { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

  // Wave 2: c1 for all 5 levels
  c->SetPipelineState(psoAlphaC1.Get());
  for (int l = 0; l < 5; l++) {
    UINT lw = (UINT)(W >> (l + 1)), lh = (UINT)(H >> (l + 1));
    uint64_t sOff = offA0 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
    uint64_t dOff = offA1 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
    UINT k[16] = {lw, lh, (UINT)strideA0, (UINT)strideA1,
                  offAlpha[1].w, offAlpha[1].b, offAlpha[1].s, f2u(offAlpha[1].invQ),
                  0, (UINT)sOff, (UINT)dOff, f2u(model.alpha[1].slope),
                  0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, nSlices);
  }
  { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

  // Wave 3: c2 for all 5 levels
  c->SetPipelineState(psoAlphaC2.Get());
  for (int l = 0; l < 5; l++) {
    UINT inW = (UINT)(W >> (l + 1)), inH = (UINT)(H >> (l + 1));
    UINT outW = inW >> 1, outH = inH >> 1;
    uint64_t sOff = offA1 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
    uint64_t dOff = offA2 + lvlOff(l, (uint64_t)(W / 4) * (H / 4) * 12);
    UINT k[16] = {inW, inH, outW, outH,
                  offAlpha[2].w, offAlpha[2].b, offAlpha[2].s, f2u(offAlpha[2].invQ),
                  (UINT)sOff, (UINT)dOff, (UINT)strideA1, (UINT)strideA2,
                  f2u(model.alpha[2].slope), 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((outW + 7) / 8, (outH + 7) / 8, nSlices);
  }
  { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

  // Wave 4: c3 for all 5 levels -> featTex[0..4]
  c->SetPipelineState(psoAlphaC3.Get());
  for (int l = 0; l < 5; l++) {
    UINT lw = (UINT)(W >> (l + 2)), lh = (UINT)(H >> (l + 2));
    uint64_t sOff = offA2 + lvlOff(l, (uint64_t)(W / 4) * (H / 4) * 12);
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkFeatUav + l));
    UINT k[16] = {lw, lh, (UINT)sOff, (UINT)strideA2,
                  offAlpha[3].w, offAlpha[3].b, offAlpha[3].s, featBase,
                  featStep, 0, 0, 0, 0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, nSlices);
  }
  {
    std::vector<D3D12_RESOURCE_BARRIER> fbs;
    for (int l = 0; l < 5; l++)
      fbs.push_back(transition(featTex[l].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    c->ResourceBarrier((UINT)fbs.size(), fbs.data());
    lastBarriers += (int)fbs.size();
  }
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);

  // ---- Stage 3: Tinit + Pyramid L4..L0 (flow_grid)
  if (hasPrevFlow && (model.temporalAllLevels || model.gateLevelMask != 0)) {
    UINT w0 = (UINT)(W >> 2), h0 = (UINT)(H >> 2);
    UINT w1 = w0 >> 1, h1 = h0 >> 1, w2 = w0 >> 2, h2 = h0 >> 2, w3 = w0 >> 3, h3 = h0 >> 3;
    tr(dpTex.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->SetPipelineState(psoPrepareDp0.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkTinitSrv + prevFlowIdx * 2));
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkDpUav));
    UINT k[16] = {w0, h0, w1, h1, w2, h2, w3, h3, 0, 0, 0, 0, 0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((w0 + 15) / 16, (h0 + 15) / 16, (UINT)cfg.eyes);
    tr(dpTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  }
  {
    UINT gW = (UINT)(W >> 6), gH = (UINT)(H >> 6);
    c->SetPipelineState(psoTinit.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkTinitSrv + prevFlowIdx * 2));
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkDOutUav + 0));
    UINT k[16] = {(UINT)(W / 4), (UINT)(H / 4), gW, gH, prevFeatSlot, curFeatSlot, 1u, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch(gW, gH, (UINT)cfg.eyes);
    tr(dInitTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  }

  // Coarse levels L4, L3, L2 (l = 4, 3, 2)
  for (int l = 4; l >= 2; l--) {
    UINT lw = (UINT)(W >> (l + 2)), lh = (UINT)(H >> (l + 2));
    int dInSlot = (l == 4) ? 0 : (l + 1);
    ID3D12Resource* dInRes = (l == 4) ? dInitTex.Get() : dLvlTex[l + 1].Get();
    ID3D12Resource* dOutRes = dLvlTex[l].Get();
    const bool doGate = (l <= 3) && hasPrevFlow &&
                        (model.temporalAllLevels || ((model.gateLevelMask & (1u << l)) != 0));
    float dMul = doGate ? 1.0f : ((l == 4) ? 1.0f : 2.0f);

    if (doGate) {
      c->SetPipelineState(psoTemporalGate.Get());
      c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkTgateSrv + (l - 1) * 3));
      c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkGateUav + (l - 1)));
      UINT k[16] = {lw, lh, prevFeatSlot, curFeatSlot, (UINT)l, f2u(model.temporalGateMargin),
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      tr(dGatedTex[l].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    // Fused Warp + Bicorr -> offGc0 (3 uints/px)
    c->SetPipelineState(psoWarpBicorr.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, doGate ? (kBlkWbGatedSrv + (l - 1) * 4) : (kBlkWbSrv + l * 4)));
    {
      UINT k[16] = {lw, lh, prevFeatSlot, curFeatSlot,
                    f2u(dMul), (UINT)offGc0, (UINT)strideGc, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    // gc0: 9(12)->16 -> offGc1
    c->SetPipelineState(psoConvI8_16.Get());
    {
      UINT k[16] = {lw, lh, 3u, 0u,
                    offGammaC[0].w, offGammaC[0].b, offGammaC[0].s, f2u(offGammaC[0].invQ),
                    (UINT)offGc0, (UINT)offGc1, (UINT)strideGc, (UINT)strideGc,
                    f2u(model.gammaC[0].slope), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    // gc1: 16->16 -> offGc0
    {
      UINT k[16] = {lw, lh, 4u, 0u,
                    offGammaC[1].w, offGammaC[1].b, offGammaC[1].s, f2u(offGammaC[1].invQ),
                    (UINT)offGc1, (UINT)offGc0, (UINT)strideGc, (UINT)strideGc,
                    f2u(model.gammaC[1].slope), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    // gc2: 16->16 f16 -> offGc1
    {
      UINT k[16] = {lw, lh, 4u, 1u,
                    offGammaC[2].w, offGammaC[2].b, offGammaC[2].s, 0,
                    (UINT)offGc0, (UINT)offGc1, (UINT)strideGc, (UINT)strideGc,
                    f2u(model.gammaC[2].slope), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    // gc3: 16->2 + d -> dLvlTex[l]
    c->SetPipelineState(psoGammaCOut.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, doGate ? (kBlkDInGatedSrv + (l - 1)) : (kBlkDInSrv + dInSlot)));
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkDOutUav + l));
    {
      UINT k[16] = {lw, lh, (UINT)offGc1, (UINT)strideGc,
                    offGammaC[3].w, offGammaC[3].b, f2u(dMul), 0, 0, 0, 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);

    D3D12_RESOURCE_BARRIER b3[3] = {
        transition(dInRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        transition(dOutRes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        doGate ? transition(dGatedTex[l].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
               : D3D12_RESOURCE_BARRIER{}};
    c->ResourceBarrier(doGate ? 3u : 2u, b3);
    lastBarriers += doGate ? 3 : 2;
  }

  // Fine levels L1 (l=1, s=8) and L0 (l=0, s=4)
  for (int l = 1; l >= 0; l--) {
    UINT lw = (UINT)(W >> (l + 2)), lh = (UINT)(H >> (l + 2));
    int dInSlot = l + 1;
    ID3D12Resource* dInRes = dLvlTex[l + 1].Get();
    bool writePf = (l == 1);
    UINT hasPf = (l == 0) ? 1u : 0u;
    const bool doGate = (l == 1) && hasPrevFlow && ((model.gateLevelMask & (1u << 1)) != 0);
    float dMul = doGate ? 1.0f : 2.0f;

    if (doGate) {
      c->SetPipelineState(psoTemporalGate.Get());
      c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkTgateSrv + 0));
      c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkGateUav + 0));
      UINT k[16] = {lw, lh, prevFeatSlot, curFeatSlot, 1u, f2u(model.temporalGateMargin),
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      tr(dGatedTex[1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    // Fused Warp + Bicorr + Quantize-Pack -> offGIn (10 or 11 uints/px) + opt offGCtxIn
    c->SetPipelineState(psoWarpBicorrPack.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, doGate ? (kBlkWbGatedSrv + 0) : (kBlkWbSrv + l * 4)));
    {
      float invQCtx = (model.hasGammaCtx && model.gammaCtx[0].qin > 0.0f) ? (1.0f / model.gammaCtx[0].qin) : 0.0f;
      UINT k[16] = {lw, lh, prevFeatSlot, curFeatSlot,
                    f2u(dMul), (UINT)offGIn, (UINT)strideGIn, hasPf,
                    f2u(1.0f / model.gamma[0].qin), model.hasTFlow ? 1u : 0u, hasPrevFlow ? 1u : 0u, (UINT)l,
                    (UINT)offGCtxIn, (UINT)strideGCtxIn, f2u(invQCtx), model.hasGammaCtx ? 1u : 0u};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
    if (l == 0) {
      tr(pfTex.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    const UINT gCin4 = (UINT)((model.gamma[0].cin + 3) / 4);
    if (model.gammaCh == 8 && !model.hasGammaCtx) {
      // Legacy fast 8ch path: gamma0: 39(40)->8 -> offG0 (2 uints/px)
      c->SetPipelineState(psoGamma0.Get());
      {
        UINT k[16] = {lw, lh, gCin4, 0,
                      offGamma[0].w, offGamma[0].b, offGamma[0].s, f2u(offGamma[0].invQ),
                      (UINT)offGIn, (UINT)offG0, (UINT)strideGIn, (UINT)strideG0,
                      f2u(model.gamma[0].slope), 0, 0, 0};
        c->SetComputeRoot32BitConstants(0, 16, k, 0);
      }
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

      // gamma1: 8->8 -> offG1 (f16)
      c->SetPipelineState(psoGamma1.Get());
      {
        UINT k[16] = {lw, lh, 0, 0,
                      offGamma[1].w, offGamma[1].b, offGamma[1].s, 0,
                      (UINT)offG0, (UINT)offG1, (UINT)strideG0, (UINT)strideG1,
                      f2u(model.gamma[1].slope), 0, 0, 0};
        c->SetComputeRoot32BitConstants(0, 16, k, 0);
      }
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }
    } else {
      // 16ch (+ optional ContextBranch) path:
      // gamma0: 39/42->16 -> offG0 (f16 if hasGammaCtx, else i8)
      c->SetPipelineState(psoGamma0_16.Get());
      {
        UINT k[16] = {lw, lh, gCin4, model.hasGammaCtx ? 1u : 0u,
                      offGamma[0].w, offGamma[0].b, offGamma[0].s, f2u(offGamma[0].invQ),
                      (UINT)offGIn, (UINT)offG0, (UINT)strideGIn, (UINT)strideG0,
                      f2u(model.gamma[0].slope), 0, 0, 0};
        c->SetComputeRoot32BitConstants(0, 16, k, 0);
      }
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

      uint64_t g1InOff = offG0;
      uint64_t g1InStride = strideG0;
      if (model.hasGammaCtx) {
        // Run ContextBranch on offGCtxIn, add to h at offG0, write quantized i8 at offGIn (now dead)
        float invQG1 = (model.gamma[1].qin > 0.0f) ? (1.0f / model.gamma[1].qin) : 0.0f;
        recordContextBranch(c, lw, lh, offGammaCtx, model.gammaCtx, offGCtxIn, strideGCtxIn,
                            offG0, strideG0, offGIn, strideGIn,
                            offGCtx1, offGCtx2, offGCtx4A, offGCtx4B, invQG1);
        g1InOff = offGIn;
        g1InStride = strideGIn;
      }

      // gamma1: 16->16 -> offG1 (f16)
      c->SetPipelineState(psoConvI8_16.Get());
      {
        UINT k[16] = {lw, lh, 4u, 1u,
                      offGamma[1].w, offGamma[1].b, offGamma[1].s, 0u,
                      (UINT)g1InOff, (UINT)offG1, (UINT)g1InStride, (UINT)strideG1,
                      f2u(model.gamma[1].slope), 0, 0, 0};
        c->SetComputeRoot32BitConstants(0, 16, k, 0);
      }
      c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);
      { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }
    }

    // gamma2: gammaCh->6 (or ->2 at L0) + d -> dLvlTex[1] (L1) or flowGridTex[pair] (L0)
    if (l == 0) {
      tr(flowGridTex[pair].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    c->SetPipelineState((model.gammaCh == 16) ? psoGammaOut16.Get() : psoGammaOut.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, doGate ? (kBlkDInGatedSrv + 0) : (kBlkDInSrv + dInSlot)));
    c->SetComputeRootDescriptorTable(6, descAt(ts, writePf ? kBlkGammaOutUav : (kBlkFlowOutUav + pair * 2)));
    {
      UINT k[16] = {lw, lh, (UINT)offG1, (UINT)strideG1,
                    offGamma[2].w, offGamma[2].b, f2u(dMul), writePf ? 1u : 0u,
                    0, 0, 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((lw + 7) / 8, (lh + 7) / 8, (UINT)cfg.eyes);

    if (writePf) {
      D3D12_RESOURCE_BARRIER bs[4] = {
          transition(dInRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
          transition(dLvlTex[1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
          transition(pfTex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
          doGate ? transition(dGatedTex[1].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
                 : D3D12_RESOURCE_BARRIER{}};
      c->ResourceBarrier(doGate ? 4u : 3u, bs);
      lastBarriers += doGate ? 4 : 3;
    } else {
      D3D12_RESOURCE_BARRIER bs[2] = {
          transition(dInRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
          transition(flowGridTex[pair].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
      c->ResourceBarrier(2, bs);
      lastBarriers += 2;
    }
  }
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);

  // ---- Stage 4: RefineUp (fused stem -> body0 (+ opt ContextBranch) -> fused body1+out+up_tail)
  {
    UINT w4 = (UINT)(W / 4), h4 = (UINT)(H / 4);
    // RefineUpStem: 4 cells per 64-thread workgroup
    c->SetPipelineState(psoRefineStem.Get());
    c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkRefStemSrv + pair * 2));
    {
      UINT k[16] = {w4, h4, 0u, 1u,
                    offRefStem.w, offRefStem.b, f2u(offRefStem.invQ), f2u(model.refineStem.slope),
                    (UINT)offRStem, (UINT)strideRef, model.refineTIn ? 1u : 0u, offRefTWeight,
                    f2u(2.0f * alpha - 1.0f), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((w4 + 3) / 4, h4, (UINT)cfg.eyes);
    tr(pyrTex.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    // refineBody[0]: 16->16 -> offRB0 (f16 if hasRefineCtx else i8)
    c->SetPipelineState(psoConvI8_16.Get());
    {
      UINT k[16] = {w4, h4, 4u, model.hasRefineCtx ? 1u : 0u,
                    offRefBody[0].w, offRefBody[0].b, offRefBody[0].s, f2u(offRefBody[0].invQ),
                    (UINT)offRStem, (UINT)offRB0, (UINT)strideRef, (UINT)strideRefB0,
                    f2u(model.refineBody[0].slope), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((w4 + 7) / 8, (h4 + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = scratchBuf.Get(); uavBarriers(c, &r, 1); }

    uint64_t tailInOff = offRB0;
    uint64_t tailInStride = strideRefB0;
    if (model.hasRefineCtx) {
      float invQB1 = (model.refineBody[1].qin > 0.0f) ? (1.0f / model.refineBody[1].qin) : 0.0f;
      recordContextBranch(c, w4, h4, offRefCtx, model.refineCtx, offRStem, strideRef,
                          offRB0, strideRefB0, offRStem, strideRef,
                          offRCtx1, offRCtx2, offRCtx4A, offRCtx4B, invQB1);
      tailInOff = offRStem;
      tailInStride = strideRef;
    }

    // Fused refineBody[1] + refineOut + up_tail -> flowDeltaS2[pair], maskDeltaS2[pair]
    D3D12_RESOURCE_BARRIER rbs[2] = {
        transition(flowDeltaS2[pair].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        transition(maskDeltaS2[pair].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
    c->ResourceBarrier(2, rbs);
    lastBarriers += 2;

    c->SetPipelineState(psoRefineTail.Get());
    c->SetComputeRootDescriptorTable(6, descAt(ts, kBlkRefTailUav + pair * 2));
    {
      UINT k[16] = {w4, h4, (UINT)tailInOff, (UINT)tailInStride,
                    offRefBody[1].w, offRefBody[1].b, offRefBody[1].s, offRefOut.w,
                    offRefOut.b, f2u(model.refineBody[1].slope), 0, 0, 0, 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 16, k, 0);
    }
    c->Dispatch((w4 + 7) / 8, (h4 + 7) / 8, (UINT)cfg.eyes);

    D3D12_RESOURCE_BARRIER rbs2[2] = {
        transition(flowDeltaS2[pair].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        transition(maskDeltaS2[pair].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
    c->ResourceBarrier(2, rbs2);
    lastBarriers += 2;
  }
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 4);

  if (cfg.verify) {
    c->SetPipelineState(psoVerifyOut.Get());
    c->SetComputeRootUnorderedAccessView(4, verifyOutBuf->GetGPUVirtualAddress());
    c->SetComputeRootDescriptorTable(5, descAt(ts, kBlkVerifySrv + pair * 3));
    UINT k[16] = {(UINT)W, (UINT)H, (UINT)verifyMaskOff, (UINT)verifyFlowEyeStride,
                  (UINT)verifyMaskEyeStride, f2u(model.upMaskBias), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    c->SetComputeRoot32BitConstants(0, 16, k, 0);
    c->Dispatch((UINT)(W + 7) / 8, (UINT)(H + 7) / 8, (UINT)cfg.eyes);
    { ID3D12Resource* r = verifyOutBuf.Get(); uavBarriers(c, &r, 1); }
  }

  // ---- Stage 5: Composite
  if (doComposite) recordComposite(c, parity, alpha, pair, ringIdx, curSet);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 5);

  externalBarriers(c, false, pair, ringIdx, doComposite, curSet);
  c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0, 6, tsRb.Get(), (UINT64)slot * 64);
  CK(c->Close());
  ID3D12CommandList* l[] = {c};
  q->ExecuteCommandLists(1, l);

  if (!cfg.verify) prevFlowIdx = pair;
  hasPrevFlow = true;
  lastCurFeatSlot = (int)curFeatSlot;
  return fence->signal(q.Get());
}

void NativeFgEngine::readTimes(int slot, uint64_t ts[6]) {
  D3D12_RANGE r{(SIZE_T)slot * 64, (SIZE_T)slot * 64 + 48};
  uint8_t* p = nullptr;
  CK(tsRb->Map(0, &r, (void**)&p));
  memcpy(ts, p + slot * 64, 48);
  D3D12_RANGE w{0, 0};
  tsRb->Unmap(0, &w);
}

void NativeFgEngine::uploadPlanarInput(int eye, const std::vector<uint8_t>& in0Bytes,
                                       const std::vector<uint8_t>& in1Bytes) {
  auto upOne = [&](ID3D12Resource* dst, const std::vector<uint8_t>& bytes) {
    auto up = makeBuffer(dev.Get(), bytes.size(), D3D12_HEAP_TYPE_UPLOAD);
    void* p = nullptr;
    CK(up->Map(0, nullptr, &p));
    memcpy(p, bytes.data(), bytes.size());
    up->Unmap(0, nullptr);
    oneShotWait([&](ID3D12GraphicsCommandList* c) {
      auto b0 = transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
      c->ResourceBarrier(1, &b0);
      c->CopyBufferRegion(dst, 0, up.Get(), 0, bytes.size());
      auto b1 = transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      c->ResourceBarrier(1, &b1);
    });
  };
  upOne(verifyInBuf[eye][0].Get(), in0Bytes);
  upOne(verifyInBuf[eye][1].Get(), in1Bytes);
}

void NativeFgEngine::advanceVerifyFlow(int pair) {
  prevFlowIdx = pair;
  hasPrevFlow = true;
}

void NativeFgEngine::resetVerifyHistory() {
  prevFlowIdx = kVsPairs;
  hasPrevFlow = false;
}

std::vector<float> NativeFgEngine::readVerifyFlow(int eye) {
  size_t bytes = (size_t)4 * W * H * 4;
  auto rb = makeBuffer(dev.Get(), bytes, D3D12_HEAP_TYPE_READBACK);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    auto b0 = transition(verifyOutBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->ResourceBarrier(1, &b0);
    c->CopyBufferRegion(rb.Get(), 0, verifyOutBuf.Get(), (uint64_t)eye * verifyFlowEyeStride, bytes);
    auto b1 = transition(verifyOutBuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->ResourceBarrier(1, &b1);
  });
  std::vector<float> out((size_t)4 * W * H);
  void* p = nullptr;
  CK(rb->Map(0, nullptr, &p));
  memcpy(out.data(), p, bytes);
  rb->Unmap(0, nullptr);
  return out;
}

std::vector<float> NativeFgEngine::readVerifyMask(int eye) {
  size_t bytes = (size_t)W * H * 4;
  auto rb = makeBuffer(dev.Get(), bytes, D3D12_HEAP_TYPE_READBACK);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    auto b0 = transition(verifyOutBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->ResourceBarrier(1, &b0);
    c->CopyBufferRegion(rb.Get(), 0, verifyOutBuf.Get(), verifyMaskOff + (uint64_t)eye * verifyMaskEyeStride, bytes);
    auto b1 = transition(verifyOutBuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->ResourceBarrier(1, &b1);
  });
  std::vector<float> out((size_t)W * H);
  void* p = nullptr;
  CK(rb->Map(0, nullptr, &p));
  memcpy(out.data(), p, bytes);
  rb->Unmap(0, nullptr);
  return out;
}

std::vector<float> NativeFgEngine::readFlowGrid(int eye) {
  UINT gw = (UINT)(W / 4), gh = (UINT)(H / 4);
  UINT pitch = (UINT)alignUp((UINT64)gw * 8, 256);
  auto rb = makeBuffer(dev.Get(), (uint64_t)pitch * gh, D3D12_HEAP_TYPE_READBACK);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    auto b0 = transition(flowGridTex[0].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->ResourceBarrier(1, &b0);
    D3D12_TEXTURE_COPY_LOCATION src{flowGridTex[0].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    src.SubresourceIndex = (UINT)eye;
    D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32_FLOAT, gw, gh, 1, pitch};
    c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    auto b1 = transition(flowGridTex[0].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    c->ResourceBarrier(1, &b1);
  });
  std::vector<float> out((size_t)gw * gh * 2);
  uint8_t* p = nullptr;
  CK(rb->Map(0, nullptr, reinterpret_cast<void**>(&p)));
  for (UINT y = 0; y < gh; y++) memcpy(out.data() + (size_t)y * gw * 2, p + (size_t)y * pitch, (size_t)gw * 8);
  rb->Unmap(0, nullptr);
  return out;
}

std::vector<uint8_t> NativeFgEngine::readOutTex(int eye) {
  const TexSet& ts = texSets.at(curSet);
  UINT pitch = (UINT)alignUp((UINT)OW * 4, 256);
  auto rb = makeBuffer(dev.Get(), (uint64_t)pitch * OH, D3D12_HEAP_TYPE_READBACK);
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    auto b0 = transition(ts.outTex[eye].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->ResourceBarrier(1, &b0);
    D3D12_TEXTURE_COPY_LOCATION src{ts.outTex[eye].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, (UINT)OW, (UINT)OH, 1, pitch};
    c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    auto b1 = transition(ts.outTex[eye].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->ResourceBarrier(1, &b1);
  });
  std::vector<uint8_t> out((size_t)OW * OH * 4);
  uint8_t* p = nullptr;
  CK(rb->Map(0, nullptr, reinterpret_cast<void**>(&p)));
  for (int y = 0; y < OH; y++) memcpy(out.data() + (size_t)y * OW * 4, p + (size_t)y * pitch, (size_t)OW * 4);
  rb->Unmap(0, nullptr);
  return out;
}

}  // namespace af
