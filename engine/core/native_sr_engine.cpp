#include "native_sr_engine.h"

#include "json.h"
#include "paths.h"
#include "native_sr_shaders.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace af {

namespace {

std::wstring defaultSrCacheDir() {
  wchar_t buf[MAX_PATH] = {};
  DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
  if (n > 0 && n < MAX_PATH) {
    std::wstring base = std::wstring(buf) + L"\\AmplifiedFrames";
    CreateDirectoryW(base.c_str(), nullptr);
    return base + L"\\dxil_cache";
  }
  return L"dxil_cache";
}

uint64_t alignUp64(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

uint16_t f32ToF16(float f) {
  uint32_t x = 0;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = int((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return uint16_t(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t round = mant + 0x1000u + ((mant >> 13) & 1u);
  if (round & 0x800000u) {
    round = 0;
    exp++;
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (round >> 13));
}

float f16ToF32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t x = 0;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x3FFu;
      x = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f = 0.0f;
  memcpy(&f, &x, 4);
  return f;
}

std::vector<uint8_t> readBinFile(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("NativeSrEngine: cannot open " + utf8Of(p.native()));
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

std::string readTextFile(const fs::path& p) {
  auto b = readBinFile(p);
  return std::string(b.begin(), b.end());
}

/** (taps, ic, oc) f32 -> f16 [tap][ic/4][oc/4][lane][ol] (the uint4 pairs the shaders read with unpackF16_lo) */
std::vector<uint16_t> packConvF16(const float* W, int taps, int ic, int oc) {
  int ic4 = ic / 4, oc4 = oc / 4;
  std::vector<uint16_t> out((size_t)taps * ic4 * oc4 * 16, 0);
  for (int t = 0; t < taps; t++)
    for (int ci = 0; ci < ic4; ci++)
      for (int co = 0; co < oc4; co++)
        for (int lane = 0; lane < 4; lane++)
          for (int ol = 0; ol < 4; ol++) {
            float val = W[(t * ic + ci * 4 + lane) * oc + co * 4 + ol];
            size_t idx = (((size_t)(t * ic4 + ci) * oc4 + co) * 4 + lane) * 4 + ol;
            out[idx] = f32ToF16(val);
          }
  return out;
}

std::vector<uint16_t> packVecF16(const float* v, int n, int padToMult8) {
  std::vector<uint16_t> out((size_t)alignUp64((uint64_t)n, (uint64_t)padToMult8), 0);
  for (int i = 0; i < n; i++) out[i] = f32ToF16(v[i]);
  return out;
}

}  // namespace

void NativeSrEngine::loadRec(const Json& meta, const uint8_t* wb) {
  const Json& r = meta["rec"];
  if (r["type"].str() != "taa") throw std::runtime_error("NativeSrEngine: rec type must be taa");
  blendFeat = (int)r["blend_feat"].i64();
  blendConv = (int)r["blend_conv"].i64();
  recAlphaMin = (float)r["alpha_min"].num();
  recMargin = (float)r["margin"].num();
  recCorr = (float)r["corr"].num();
  if (blendFeat != 16 || blendConv < 1 || r["r"].i64() != 4) {
    throw std::runtime_error("NativeSrEngine: rec needs blend_feat 16 and r 4");
  }
  const Json& offsets = meta["offsets"];
  auto f32Ptr = [&](const std::string& k) {
    if (!offsets.has(k)) throw std::runtime_error("NativeSrEngine: missing " + k);
    return (const float*)(wb + (size_t)offsets[k].i64());
  };
  auto append = [&](const void* p, size_t n) {
    size_t cur = cbBlob.size();
    cbBlob.resize(cur + n);
    memcpy(cbBlob.data() + cur, p, n);
  };
  auto appendF16 = [&](const std::vector<uint16_t>& v) { append(v.data(), v.size() * 2); };
  auto pad256 = [&]() {
    cbBlob.resize((size_t)alignUp64(cbBlob.size(), 256), 0);
    return (uint64_t)cbBlob.size();
  };
  offBlend.resize(blendConv);
  for (int i = 0; i < blendConv; i++) {
    std::string p = "blend" + std::to_string(i);
    offBlend[i] = pad256();
    appendF16(packConvF16(f32Ptr(p + "_w"), 9, i == 0 ? 108 : blendFeat, blendFeat));  // BConv0CB / BConvCB
    appendF16(packVecF16(f32Ptr(p + "_b"), blendFeat, 8));
    appendF16(packVecF16(f32Ptr(p + "_a"), blendFeat, 8));
  }
  offTaa = pad256();  // TaaCB
  appendF16(packConvF16(f32Ptr("out_w"), 9, blendFeat, 80));
  appendF16(packVecF16(f32Ptr("out_b"), 80, 8));
  float prm[4] = {recAlphaMin, recMargin, recCorr, 0.0f};
  append(prm, sizeof prm);
  pad256();
}

void NativeSrEngine::load() {
  const fs::path dir = pathOf(cfg.modelDir);
  Json meta = Json::parse(readTextFile(dir / "meta.json"));
  Json quant = Json::parse(readTextFile(dir / "quant.json"));
  auto wb = readBinFile(dir / "weights.bin");

  F = (int)meta["F"].i64();
  if (F <= 0 || (F % 4) != 0) throw std::runtime_error("NativeSrEngine: F must be a positive multiple of 4");
  C4 = F / 4;
  L = (int)meta["layers"].i64();
  headGroups = meta.has("head_groups") ? (int)meta["head_groups"].i64() : 1;
  if (headGroups != 1 && headGroups != 3) throw std::runtime_error("NativeSrEngine: head_groups must be 1 or 3");

  const Json& offsets = meta["offsets"];
  auto f32Ptr = [&](const std::string& k) { return (const float*)(wb.data() + (size_t)offsets[k].i64()); };
  auto f16Ptr = [&](const std::string& k) { return (const uint16_t*)(wb.data() + (size_t)offsets[k].i64()); };

  actScale.resize((size_t)L + 1);
  for (int i = 0; i <= L; i++) {
    std::string k = "act" + std::to_string(i);
    if (!quant.has(k)) throw std::runtime_error("NativeSrEngine: missing quant scale " + k);
    actScale[i] = (float)quant[k].num();
  }

  cbBlob.clear();
  auto pushPad = [&]() -> uint64_t {
    cbBlob.resize((size_t)alignUp64(cbBlob.size(), 256), 0);
    return (uint64_t)cbBlob.size();
  };
  auto appendBytes = [&](const void* p, size_t n) {
    size_t cur = cbBlob.size();
    cbBlob.resize(cur + n);
    memcpy(cbBlob.data() + cur, p, n);
  };
  auto appendF16Vec = [&](const std::vector<uint16_t>& v) { appendBytes(v.data(), v.size() * 2); };


  // 1. EntryCB (INT8 dot4add_i8packed)
  offEntry = pushPad();
  {
    const float* ew = f32Ptr("entry_w");
    const float* eb = f32Ptr("entry_b");
    const float* ea = f32Ptr("entry_a");
    std::vector<float> wScale(F, 1e-12f);
    for (int oc = 0; oc < F; oc++) {
      float mx = 1e-12f;
      for (int t = 0; t < 9; t++)
        for (int ic = 0; ic < 12; ic++)
          mx = std::max(mx, std::fabs(ew[(t * 12 + ic) * F + oc]));
      wScale[oc] = mx / 127.0f;
    }
    std::vector<uint32_t> wpack((size_t)9 * 4 * C4 * 4, 0);
    std::vector<double> wSum(F, 0.0);
    for (int t = 0; t < 9; t++)
      for (int px = 0; px < 4; px++)
        for (int co = 0; co < C4; co++)
          for (int ol = 0; ol < 4; ol++) {
            int oc = co * 4 + ol;
            uint32_t pk = 0;
            for (int c = 0; c < 3; c++) {
              float val = ew[(t * 12 + c * 4 + px) * F + oc] / wScale[oc];
              int q = std::clamp((int)std::lround(val), -127, 127);
              wSum[oc] += double(q) * wScale[oc];
              pk |= uint32_t(q & 0xFF) << (c * 8);
            }
            wpack[((size_t)(t * 4 + px) * C4 + co) * 4 + ol] = pk;
          }
    float invQ0 = 1.0f / actScale[0];
    std::vector<float> totScale(F), totBias(F);
    for (int oc = 0; oc < F; oc++) {
      totScale[oc] = (wScale[oc] / 255.0f) * invQ0;
      totBias[oc] = float((eb[oc] + (128.0 / 255.0) * wSum[oc]) * invQ0);
    }
    appendBytes(wpack.data(), wpack.size() * 4);
    appendBytes(totScale.data(), F * 4);
    appendBytes(totBias.data(), F * 4);
    appendBytes(ea, F * 4);
  }

  // 2. BodyCBs (INT8 dot4add_i8packed, pre-scaled by invQNext)
  offBody.resize(L);
  for (int l = 0; l < L; l++) {
    offBody[l] = pushPad();
    const uint16_t* w16 = f16Ptr("body" + std::to_string(l) + "_w");
    const uint16_t* b16 = f16Ptr("body" + std::to_string(l) + "_b");
    const uint16_t* a16 = f16Ptr("body" + std::to_string(l) + "_a");
    std::vector<float> wf(9 * F * F), bf(F), af(F);
    for (int i = 0; i < 9 * F * F; i++) wf[i] = f16ToF32(w16[i]);
    for (int i = 0; i < F; i++) {
      bf[i] = f16ToF32(b16[i]);
      af[i] = f16ToF32(a16[i]);
    }
    std::vector<float> wScale(F, 1e-12f);
    for (int oc = 0; oc < F; oc++) {
      float mx = 1e-12f;
      for (int t = 0; t < 9; t++)
        for (int ic = 0; ic < F; ic++)
          mx = std::max(mx, std::fabs(wf[(t * F + ic) * F + oc]));
      wScale[oc] = mx / 127.0f;
    }
    std::vector<uint32_t> wpack((size_t)C4 * 9 * C4 * 4, 0);
    for (int ci = 0; ci < C4; ci++)
      for (int t = 0; t < 9; t++)
        for (int co = 0; co < C4; co++)
          for (int ol = 0; ol < 4; ol++) {
            int oc = co * 4 + ol;
            uint32_t pk = 0;
            for (int lane = 0; lane < 4; lane++) {
              int ic = ci * 4 + lane;
              int q = std::clamp((int)std::lround(wf[(t * F + ic) * F + oc] / wScale[oc]), -127, 127);
              pk |= uint32_t(q & 0xFF) << (lane * 8);
            }
            wpack[((size_t)(ci * 9 + t) * C4 + co) * 4 + ol] = pk;
          }
    std::vector<float> totScale(F), totBias(F);
    float invQNext = 1.0f / actScale[l + 1];
    for (int oc = 0; oc < F; oc++) {
      totScale[oc] = actScale[l] * wScale[oc] * invQNext;
      totBias[oc] = bf[oc] * invQNext;
    }
    appendBytes(wpack.data(), wpack.size() * 4);
    appendBytes(totScale.data(), F * 4);
    appendBytes(totBias.data(), F * 4);
    appendBytes(af.data(), F * 4);
  }

  // 3. HeadCB
  offHead = pushPad();
  if (headGroups == 3) {
    const float* lw = f32Ptr("lin_w");
    std::vector<uint16_t> lpack((size_t)9 * 3 * 4 * 16, 0);
    for (int t = 0; t < 9; t++)
      for (int ch = 0; ch < 3; ch++)
        for (int co = 0; co < 4; co++)
          for (int lane = 0; lane < 4; lane++)
            for (int ol = 0; ol < 4; ol++) {
              float val = lw[(t * 4 + lane) * 48 + (ch * 4 + co) * 4 + ol];
              size_t idx = ((((size_t)(t * 3 + ch) * 4 + co) * 4 + lane) * 4 + ol);
              lpack[idx] = f32ToF16(val);
            }
    appendF16Vec(lpack);
  } else {
    appendF16Vec(packConvF16(f32Ptr("lin_w"), 9, 12, 48));
  }
  {
    const float* nw = f32Ptr("nl_w");
    std::vector<float> wScale(48, 1e-12f);
    for (int oc = 0; oc < 48; oc++) {
      float mx = 1e-12f;
      for (int ic = 0; ic < F; ic++) mx = std::max(mx, std::fabs(nw[ic * 48 + oc]));
      wScale[oc] = mx / 127.0f;
    }
    std::vector<uint32_t> npack((size_t)C4 * 12 * 4, 0);
    for (int ci = 0; ci < C4; ci++)
      for (int co = 0; co < 12; co++)
        for (int ol = 0; ol < 4; ol++) {
          int oc = co * 4 + ol;
          uint32_t pk = 0;
          for (int lane = 0; lane < 4; lane++) {
            int ic = ci * 4 + lane;
            int q = std::clamp((int)std::lround(nw[ic * 48 + oc] / wScale[oc]), -127, 127);
            pk |= uint32_t(q & 0xFF) << (lane * 8);
          }
          npack[(size_t)(ci * 12 + co) * 4 + ol] = pk;
        }
    std::vector<float> totScale(48);
    for (int oc = 0; oc < 48; oc++) totScale[oc] = actScale[L] * wScale[oc];
    appendBytes(npack.data(), npack.size() * 4);
    appendBytes(totScale.data(), 48 * 4);
  }
  appendF16Vec(packVecF16(f32Ptr("lin_b"), 48, 8));
  cbBlob.resize((size_t)alignUp64(cbBlob.size(), 256), 0);
  rec = meta.has("rec");
  if (rec) loadRec(meta, wb.data());

  bodyPx = 1;
  bodyUnroll = (F > 16) ? 1 : 0;
  if (cfg.cacheDir.empty()) cfg.cacheDir = defaultSrCacheDir();
}

void NativeSrEngine::checkDeviceFeatures() {
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4));
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm));
  if (!o4.Native16BitShaderOpsSupported || sm.HighestShaderModel < D3D_SHADER_MODEL_6_4) {
    throw std::runtime_error("NativeSrEngine requires SM 6.4 (dot4add_i8packed) and 16-bit shader ops");
  }
}

void NativeSrEngine::createDevice(const LUID* adapterLuid) {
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

void NativeSrEngine::adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type) {
  dev = d;
  q = queue;
  qtype = type;
  fence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
  checkDeviceFeatures();
}

void NativeSrEngine::oneShotWait(std::function<void(ID3D12GraphicsCommandList*)> fn) {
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

void NativeSrEngine::createResources() {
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
  if (rec) {
    warpUp = makeBuffer(dev.Get(), 512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
    CK(warpUp->Map(0, nullptr, (void**)&warpMap));
  }

  auto up = makeBuffer(dev.Get(), cbBlob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* mp = nullptr;
  CK(up->Map(0, nullptr, &mp));
  memcpy(mp, cbBlob.data(), cbBlob.size());
  up->Unmap(0, nullptr);

  cbuf = makeBuffer(dev.Get(), cbBlob.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  totalGpuBytes += cbBlob.size();
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    c->CopyBufferRegion(cbuf.Get(), 0, up.Get(), 0, cbBlob.size());
    D3D12_RESOURCE_BARRIER b = transition(cbuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    c->ResourceBarrier(1, &b);
  });
}

void NativeSrEngine::createPipelines() {
  // Root signature:
  //   0: b0 = 12 32-bit constants
  //   1: t1 = Fin (root SRV)
  //   2: u0 = FeatOut (root UAV)
  //   3: b1 = CB (root CBV)
  //   4: t2..t3 = InTex[2] (descriptor table)
  //   5: u2..u3 = OutTex[2] (descriptor table)
  //   6..8: u4..u6 = Zb, Hb, Bin (root UAVs, recurrent mode)
  D3D12_DESCRIPTOR_RANGE rSrv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 2, 0, 0};
  D3D12_DESCRIPTOR_RANGE rUav{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 2, 0, 0};
  D3D12_ROOT_PARAMETER p[9]{};
  p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p[0].Constants = {0, 0, 12};
  p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  p[1].Descriptor = {1, 0};
  p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  p[2].Descriptor = {0, 0};
  p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  p[3].Descriptor = {1, 0};
  p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[4].DescriptorTable = {1, &rSrv};
  p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[5].DescriptorTable = {1, &rUav};
  for (int i = 0; i < 3; i++) {
    p[6 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[6 + i].Descriptor = {(UINT)(4 + i), 0};
  }
  D3D12_ROOT_SIGNATURE_DESC rd{9, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> sig, err;
  CK(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err));
  CK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));

  std::wstring dF = L"F=" + std::to_wstring(F);
  std::wstring dPx = L"BODY_PX=" + std::to_wstring(bodyPx);
  std::wstring dUn = L"BODY_UNROLL=" + std::to_wstring(bodyUnroll);
  std::wstring dWx = L"BODY_WG_X=" + std::to_wstring(bodyWgX);
  std::wstring dWy = L"BODY_WG_Y=" + std::to_wstring(bodyWgY);
  std::wstring dED = L"ENTRY_I8_DOT4=" + std::to_wstring(entryI8Dot4);
  std::wstring dEP = L"ENTRY_PX=" + std::to_wstring(entryPx);
  std::wstring dHN = L"HEAD_NL_I8=" + std::to_wstring(headNlI8);
  std::wstring dHU = L"HEAD_UNROLL=" + std::to_wstring(headUnroll);
  std::wstring dHX = L"HEAD_WG_X=" + std::to_wstring(headWgX);
  std::wstring dHY = L"HEAD_WG_Y=" + std::to_wstring(headWgY);
  std::wstring dHG = L"HEAD_GROUPS=" + std::to_wstring(headGroups);

  const std::string src = native_sr_shaders::srShadersHlsl();
  std::wstring dBC = L"BLEND_C4=" + std::to_wstring(std::max(blendFeat / 4, 4));
  auto mk = [&](const std::string& name, const wchar_t* pass, const wchar_t* extra = nullptr) {
    std::vector<const wchar_t*> args = {
        L"-O3", L"-enable-16bit-types", L"-HV", L"2021",
        L"-D", L"TEX_IO=1",
        L"-D", dF.c_str(), L"-D", dPx.c_str(), L"-D", dUn.c_str(),
        L"-D", dWx.c_str(), L"-D", dWy.c_str(),
        L"-D", dED.c_str(), L"-D", dEP.c_str(),
        L"-D", dHN.c_str(), L"-D", dHU.c_str(), L"-D", dHX.c_str(), L"-D", dHY.c_str(), L"-D", dHG.c_str(),
        L"-D", dBC.c_str(), L"-D", pass,
    };
    if (extra) {
      args.push_back(L"-D");
      args.push_back(extra);
    }
    auto bc = dxc->compileCached(cfg.cacheDir, name, src, L"main", L"cs_6_4", std::move(args));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{rs.Get(), {bc.data(), bc.size()}};
    ComPtr<ID3D12PipelineState> pso;
    CK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));
    return pso;
  };
  pEntry = mk("sr_entry_i8", L"PASS_ENTRY_I8");
  pBody = mk("sr_body_i8", L"PASS_BODY_I8");
  pHead = mk("sr_head_i8", L"PASS_HEAD_I8");
  if (rec) {
    pHeadRec = mk("sr_head_i8_rec", L"PASS_HEAD_I8", L"HEAD_REC=1");
    pWarp = mk("sr_rec_warp", L"PASS_REC_WARP");
    pBconv0 = mk("sr_rec_bconv0", L"PASS_REC_BCONV0");
    pBconv = mk("sr_rec_bconv", L"PASS_REC_BCONV");
    pTaa = mk("sr_rec_taa", L"PASS_REC_TAA");
  }
}

int NativeSrEngine::addExternalSet(ID3D12Resource* const in0[2], ID3D12Resource* const in1[2],
                                   ID3D12Resource* const extra[2], ID3D12Resource* const out[2], int w, int h,
                                   DXGI_FORMAT viewFmt) {
  if (w < 2 || h < 2 || (w % 2) != 0 || (h % 2) != 0) {
    throw std::runtime_error("NativeSrEngine: input dimensions must be even and >= 2");
  }
  TexSet ts;
  ts.w = w;
  ts.h = h;
  ts.gw = (uint32_t)(w / 2);
  ts.gh = (uint32_t)(h / 2);
  ts.pw = ((ts.gw + 1u) & ~1u) + 2u;
  ts.ph = ((ts.gh + 1u) & ~1u) + 2u;
  ts.featBytes = (uint64_t)C4 * ts.pw * ts.ph * 4ull;

  const uint64_t totalFeatBytes = ts.featBytes * (uint64_t)cfg.eyes;
  const uint64_t chunkSize = std::min<uint64_t>(totalFeatBytes, 4ull * 1024 * 1024);
  auto zeroUp = makeBuffer(dev.Get(), chunkSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
  void* zp = nullptr;
  CK(zeroUp->Map(0, nullptr, &zp));
  memset(zp, 0, (size_t)chunkSize);
  zeroUp->Unmap(0, nullptr);

  for (int i = 0; i < 2; i++) {
    ts.feat[i] = makeBuffer(dev.Get(), totalFeatBytes, D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    totalGpuBytes += totalFeatBytes;
  }
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    D3D12_RESOURCE_BARRIER bs[2];
    for (int i = 0; i < 2; i++) {
      for (uint64_t off = 0; off < totalFeatBytes; off += chunkSize) {
        uint64_t n = std::min(chunkSize, totalFeatBytes - off);
        c->CopyBufferRegion(ts.feat[i].Get(), off, zeroUp.Get(), 0, n);
      }
      bs[i] = transition(ts.feat[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    c->ResourceBarrier(2, bs);
  });

  if (rec) {
    const uint64_t plane = (uint64_t)ts.pw * ts.ph;
    ts.zBytes = 24ull * plane * 8ull;
    ts.hBytes = 16ull * ts.gw * ts.gh * 8ull;
    ts.bBytes = (uint64_t)(blendFeat / 4) * plane * 8ull;
    if (ts.zBytes * cfg.eyes > 0xFFFFFFFFull || ts.hBytes * cfg.eyes > 0xFFFFFFFFull) {
      throw std::runtime_error("NativeSrEngine: recurrent buffers over 4 GB");
    }
    // Z and the blend features need a zero border (zero padding of the convs); H is written before it is read
    std::vector<ComPtr<ID3D12Resource>*> zeroed = {&ts.z, &ts.bfeat[0], &ts.bfeat[1]};
    std::vector<uint64_t> sizes = {ts.zBytes * cfg.eyes, ts.bBytes * cfg.eyes, ts.bBytes * cfg.eyes};
    uint64_t maxSize = 0;
    for (size_t i = 0; i < zeroed.size(); i++) {
      *zeroed[i] = makeBuffer(dev.Get(), sizes[i], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COPY_DEST);
      totalGpuBytes += sizes[i];
      maxSize = std::max(maxSize, sizes[i]);
    }
    ts.hist = makeBuffer(dev.Get(), ts.hBytes * cfg.eyes, D3D12_HEAP_TYPE_DEFAULT,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    totalGpuBytes += ts.hBytes * cfg.eyes;
    const uint64_t chunk = std::min<uint64_t>(maxSize, 4ull * 1024 * 1024);
    auto zup = makeBuffer(dev.Get(), chunk, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
    void* zmp = nullptr;
    CK(zup->Map(0, nullptr, &zmp));
    memset(zmp, 0, (size_t)chunk);
    zup->Unmap(0, nullptr);
    oneShotWait([&](ID3D12GraphicsCommandList* c) {
      std::vector<D3D12_RESOURCE_BARRIER> bs;
      for (size_t i = 0; i < zeroed.size(); i++) {
        for (uint64_t off = 0; off < sizes[i]; off += chunk) {
          c->CopyBufferRegion(zeroed[i]->Get(), off, zup.Get(), 0, std::min(chunk, sizes[i] - off));
        }
        bs.push_back(transition(zeroed[i]->Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
      }
      c->ResourceBarrier((UINT)bs.size(), bs.data());
    });
  }

  const int e1 = cfg.eyes > 1 ? 1 : 0;
  for (int e = 0; e < 2; e++) {
    int srcE = e <= e1 ? e : 0;
    ts.inRes[0][e] = in0[srcE];
    ts.inRes[1][e] = (in1 && in1[srcE]) ? in1[srcE] : in0[srcE];
    ts.inRes[2][e] = (extra && extra[srcE]) ? extra[srcE] : in0[srcE];
    ts.outRes[e] = out[srcE];
  }

  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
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
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;

  for (int b = 0; b < 3; b++) {
    for (int e = 0; e < 2; e++) {
      dev->CreateShaderResourceView(ts.inRes[b][e].Get(), &sd, at(b * 2 + e));
    }
  }
  for (int e = 0; e < 2; e++) {
    dev->CreateUnorderedAccessView(ts.outRes[e].Get(), nullptr, &ud, at(6 + e));
  }

  texSets.push_back(std::move(ts));
  return (int)texSets.size() - 1;
}

uint64_t NativeSrEngine::submit(int slot, int setIdx, int inIdx, bool transitionIO) {
  const TexSet& ts = texSets.at(setIdx);
  if (rec && cfg.eyes > 2) throw std::runtime_error("NativeSrEngine: rec supports up to 2 eyes");
  const int bIdx = (inIdx >= 0 && inIdx < 3) ? inIdx : 0;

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
    for (const auto& existing : bs) {
      if (existing.Transition.pResource == r) return;
    }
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

  const UINT q0 = (UINT)slot * kTs;
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

  struct Consts {
    uint32_t gw, gh, pw, ph, plane, eyeIn, eyeFeat, eyeOut;
    float qScale;
    uint32_t pad0, pad1, pad2;
  } k{ts.gw, ts.gh, ts.pw, ts.ph, ts.pw * ts.ph, 0u, (uint32_t)ts.featBytes, 0u, 0.0f, 0, 0, 0};

  auto cbBase = cbuf->GetGPUVirtualAddress();
  c->SetComputeRootDescriptorTable(4, descAt(bIdx * 2));
  c->SetComputeRootDescriptorTable(5, descAt(6));

  // Entry -> feat[0]
  k.qScale = 1.0f / actScale[0];
  c->SetPipelineState(pEntry.Get());
  c->SetComputeRoot32BitConstants(0, 12, &k, 0);
  c->SetComputeRootConstantBufferView(3, cbBase + offEntry);
  c->SetComputeRootUnorderedAccessView(2, ts.feat[0]->GetGPUVirtualAddress());
  const UINT ex = (UINT)(16 * entryPx);
  c->Dispatch((ts.gw + ex - 1) / ex, (ts.gh + 7) / 8, (UINT)cfg.eyes);
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);

  // Body layers
  int cur = 0;
  c->SetPipelineState(pBody.Get());
  for (int i = 0; i < L; i++) {
    int nxt = cur ^ 1;
    D3D12_RESOURCE_BARRIER bs[2];
    int nb = 0;
    bs[nb++] = transition(ts.feat[cur].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (i > 0) {
      bs[nb++] = transition(ts.feat[nxt].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    c->ResourceBarrier((UINT)nb, bs);

    k.qScale = 1.0f / actScale[i + 1];
    c->SetComputeRoot32BitConstants(0, 12, &k, 0);
    c->SetComputeRootConstantBufferView(3, cbBase + offBody[i]);
    c->SetComputeRootShaderResourceView(1, ts.feat[cur]->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(2, ts.feat[nxt]->GetGPUVirtualAddress());
    c->Dispatch((ts.gw + (UINT)(bodyWgX * bodyPx) - 1) / (UINT)(bodyWgX * bodyPx),
                (ts.gh + (UINT)bodyWgY - 1) / (UINT)bodyWgY, (UINT)cfg.eyes);
    cur = nxt;
  }
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);

  // Head
  {
    D3D12_RESOURCE_BARRIER bs[2];
    int nb = 0;
    bs[nb++] = transition(ts.feat[cur].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (L > 0) {
      bs[nb++] = transition(ts.feat[cur ^ 1].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    c->ResourceBarrier((UINT)nb, bs);
  }
  k.qScale = actScale[L];
  c->SetPipelineState(rec ? pHeadRec.Get() : pHead.Get());
  c->SetComputeRoot32BitConstants(0, 12, &k, 0);
  c->SetComputeRootConstantBufferView(3, cbBase + offHead);
  c->SetComputeRootShaderResourceView(1, ts.feat[cur]->GetGPUVirtualAddress());
  if (rec) {
    c->SetComputeRootUnorderedAccessView(6, ts.z->GetGPUVirtualAddress());
    c->SetComputeRootUnorderedAccessView(7, ts.hist->GetGPUVirtualAddress());
  }
  c->Dispatch((ts.gw + (UINT)headWgX - 1) / (UINT)headWgX, (ts.gh + (UINT)headWgY - 1) / (UINT)headWgY, (UINT)cfg.eyes);
  if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);

  if (rec) {
    // warp the kept output (or upscale the input) into Z, blend net, TAA (sr_shaders.hlsl section 6)
    const UINT gx = (ts.gw + 15) / 16, gy = (ts.gh + 7) / 8, gz = (UINT)cfg.eyes;
    const bool reset = recReset || !ts.histValid;
    float* wm = (float*)(warpMap + slot * 256);
    for (int e = 0; e < 2; e++)
      for (int r = 0; r < 3; r++) {
        for (int cc = 0; cc < 3; cc++) wm[(e * 3 + r) * 4 + cc] = recM[e][r * 3 + cc];
        wm[(e * 3 + r) * 4 + 3] = 0.0f;
      }
    k.pad0 = reset ? 1u : 0u;
    c->SetPipelineState(pWarp.Get());
    c->SetComputeRoot32BitConstants(0, 12, &k, 0);
    c->SetComputeRootConstantBufferView(3, warpUp->GetGPUVirtualAddress() + (UINT64)slot * 256);
    c->Dispatch(gx, gy, gz);
    k.pad0 = 0;
    D3D12_RESOURCE_BARRIER ub = uavBarrier(nullptr);
    c->ResourceBarrier(1, &ub);
    if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 5);

    c->SetPipelineState(pBconv0.Get());
    c->SetComputeRoot32BitConstants(0, 12, &k, 0);
    c->SetComputeRootConstantBufferView(3, cbBase + offBlend[0]);
    c->SetComputeRootUnorderedAccessView(2, ts.bfeat[0]->GetGPUVirtualAddress());
    c->Dispatch(gx, gy, gz);
    c->ResourceBarrier(1, &ub);
    if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 6);
    int bc = 0;
    if (blendConv > 1) c->SetPipelineState(pBconv.Get());
    for (int i = 1; i < blendConv; i++) {
      c->SetComputeRootConstantBufferView(3, cbBase + offBlend[i]);
      c->SetComputeRootUnorderedAccessView(8, ts.bfeat[bc]->GetGPUVirtualAddress());
      c->SetComputeRootUnorderedAccessView(2, ts.bfeat[bc ^ 1]->GetGPUVirtualAddress());
      c->Dispatch(gx, gy, gz);
      c->ResourceBarrier(1, &ub);
      bc ^= 1;
    }
    if (qh) c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 7);
    c->SetPipelineState(pTaa.Get());
    c->SetComputeRootConstantBufferView(3, cbBase + offTaa);
    c->SetComputeRootUnorderedAccessView(8, ts.bfeat[bc]->GetGPUVirtualAddress());
    c->Dispatch(gx, gy, gz);
    c->ResourceBarrier(1, &ub);
    texSets[setIdx].histValid = true;
    recReset = false;
  }
  if (qh) {
    c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 4);
    c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0, rec ? kTs : 5, tsRb.Get(), (UINT64)q0 * sizeof(uint64_t));
  }

  // Return feat[cur] to UNORDERED_ACCESS so both feat buffers remain in UNORDERED_ACCESS across frames.
  {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    bs.push_back(transition(ts.feat[cur].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    if (transitionIO) {
      for (int e = 0; e < cfg.eyes; e++) {
        pushUnique(bs, ts.inRes[bIdx][e].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        pushUnique(bs, ts.outRes[e].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
      }
    }
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  }

  CK(c->Close());
  ID3D12CommandList* ls[] = {c};
  q->ExecuteCommandLists(1, ls);
  return fence->signal(q.Get());
}

bool NativeSrEngine::readTimesMs(int slot, double outMs[4]) const {
  if (!qh || !tsRb || gpuFreq <= 0.0) return false;
  D3D12_RANGE rng{(SIZE_T)(slot * kTs) * sizeof(uint64_t), (SIZE_T)(slot * kTs + 5) * sizeof(uint64_t)};
  uint64_t* p = nullptr;
  if (FAILED(tsRb->Map(0, &rng, (void**)&p))) return false;
  const uint64_t* ts = p + slot * kTs;
  outMs[0] = (double)(ts[1] - ts[0]) * 1e3 / gpuFreq;
  outMs[1] = (double)(ts[2] - ts[1]) * 1e3 / gpuFreq;
  outMs[2] = (double)(ts[3] - ts[2]) * 1e3 / gpuFreq;
  outMs[3] = (double)(ts[4] - ts[0]) * 1e3 / gpuFreq;
  D3D12_RANGE empty{0, 0};
  tsRb->Unmap(0, &empty);
  return true;
}

bool NativeSrEngine::readRecMs(int slot, double& ms, double passMs[4]) const {
  if (!rec || !qh || !tsRb || gpuFreq <= 0.0) return false;
  D3D12_RANGE rng{(SIZE_T)(slot * kTs) * sizeof(uint64_t), (SIZE_T)(slot * kTs + kTs) * sizeof(uint64_t)};
  uint64_t* p = nullptr;
  if (FAILED(tsRb->Map(0, &rng, (void**)&p))) return false;
  const uint64_t* ts = p + slot * kTs;
  ms = (double)(ts[4] - ts[3]) * 1e3 / gpuFreq;
  if (passMs) {
    passMs[0] = (double)(ts[5] - ts[3]) * 1e3 / gpuFreq;  // warp
    passMs[1] = (double)(ts[6] - ts[5]) * 1e3 / gpuFreq;  // first blend conv
    passMs[2] = (double)(ts[7] - ts[6]) * 1e3 / gpuFreq;  // other blend convs
    passMs[3] = (double)(ts[4] - ts[7]) * 1e3 / gpuFreq;  // output conv + TAA
  }
  D3D12_RANGE empty{0, 0};
  tsRb->Unmap(0, &empty);
  return true;
}

void NativeSrEngine::setRecMotion(const float m[2][9], bool reset) {
  memcpy(recM, m, sizeof recM);
  recReset = reset;
}

void NativeSrEngine::resetHistory(int setIdx) { texSets.at(setIdx).histValid = false; }

void NativeSrEngine::readRecDump(int setIdx, int eye, std::vector<float>& s, std::vector<float>& y) {
  if (!rec) throw std::runtime_error("NativeSrEngine: readRecDump needs the recurrent mode");
  TexSet& ts = texSets.at(setIdx);
  const uint64_t zs = 12ull * ts.pw * ts.ph * 8ull;  // the s planes
  auto rbZ = makeBuffer(dev.Get(), zs, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
  auto rbH = makeBuffer(dev.Get(), ts.hBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
  fence->wait(fence->signal(q.Get()));
  oneShotWait([&](ID3D12GraphicsCommandList* c) {
    D3D12_RESOURCE_BARRIER bs[2] = {
        transition(ts.z.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        transition(ts.hist.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
    c->ResourceBarrier(2, bs);
    c->CopyBufferRegion(rbZ.Get(), 0, ts.z.Get(), (UINT64)eye * ts.zBytes, zs);
    c->CopyBufferRegion(rbH.Get(), 0, ts.hist.Get(), (UINT64)eye * ts.hBytes, ts.hBytes);
    for (auto& b : bs) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    c->ResourceBarrier(2, bs);
  });
  const uint32_t W = 4 * ts.gw, H = 4 * ts.gh;
  s.assign((size_t)3 * W * H, 0.0f);
  y.assign((size_t)3 * W * H, 0.0f);
  uint16_t* zp = nullptr;
  CK(rbZ->Map(0, nullptr, (void**)&zp));
  for (uint32_t c = 0; c < 3; c++)
    for (uint32_t cy = 0; cy < ts.gh; cy++)
      for (uint32_t cx = 0; cx < ts.gw; cx++)
        for (uint32_t dy = 0; dy < 4; dy++) {
          const uint16_t* q = zp + ((size_t)(c * 4 + dy) * ts.pw * ts.ph + (size_t)(cy + 1) * ts.pw + cx + 1) * 4;
          for (uint32_t dx = 0; dx < 4; dx++) s[((size_t)c * H + 4 * cy + dy) * W + 4 * cx + dx] = f16ToF32(q[dx]);
        }
  rbZ->Unmap(0, nullptr);
  uint16_t* hp = nullptr;
  CK(rbH->Map(0, nullptr, (void**)&hp));
  for (uint32_t yy = 0; yy < H; yy++)
    for (uint32_t x = 0; x < W; x++)
      for (uint32_t c = 0; c < 3; c++) y[((size_t)c * H + yy) * W + x] = f16ToF32(hp[((size_t)yy * W + x) * 4 + c]);
  rbH->Unmap(0, nullptr);
}

}  // namespace af
