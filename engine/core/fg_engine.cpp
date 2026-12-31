// D3D12 frame-interpolation engine (see fg_engine.h).
#include "fg_engine.h"

#include <algorithm>
#include <fstream>
#include <regex>
#include <sstream>

namespace af {

std::string readText(const std::string& p) {
  std::ifstream f(pathOf(p), std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
std::vector<uint8_t> readBin(const std::string& p) {
  std::ifstream f(pathOf(p), std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return {std::istreambuf_iterator<char>(f), {}};
}

namespace {
// ---------------------------------------------------------------------------------------------- hand-written HLSL
// feature cache (2026-11-29): copies the img1 features of the previous pair into the img0 buffers, 4 bytes a thread
static const char* kCopy = R"(
cbuffer C : register(b0) { uint n; uint p0; uint p1; uint p2; };
RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);
[numthreads(256, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  if (id.x < n) dst.Store(id.x * 4, src.Load(id.x * 4));
}
)";
static const char* kIngest = R"(
cbuffer C : register(b0) { uint w; uint h; uint tw; uint th; };
Texture2D<float4> prevT : register(t0);
Texture2D<float4> curT : register(t1);
RWByteAddressBuffer img0 : register(u0);
RWByteAddressBuffer img1 : register(u1);
// area average over the texture region a network pixel covers (tw / w by th / h texels; an integer ratio s gives
// the plain s x s box with weight 1 per texel)
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= w || g.y >= h) return;
  uint n = w * h, i = g.y * w + g.x;
  float sx = (float)tw / (float)w, sy = (float)th / (float)h;
  float x0 = g.x * sx, x1 = x0 + sx, y0 = g.y * sy, y1 = y0 + sy;
  int ix0 = (int)floor(x0), ix1 = min((int)ceil(x1), (int)tw), iy0 = (int)floor(y0), iy1 = min((int)ceil(y1), (int)th);
  float3 a = 0, b = 0;
  float ws = 0;
  for (int py = iy0; py < iy1; py++) {
    float wy = min(y1, (float)(py + 1)) - max(y0, (float)py);
    for (int px = ix0; px < ix1; px++) {
      float wt = wy * (min(x1, (float)(px + 1)) - max(x0, (float)px));
      int3 p = int3(px, py, 0);
      a += prevT.Load(p).rgb * wt;
      b += curT.Load(p).rgb * wt;
      ws += wt;
    }
  }
  a /= ws;
  b /= ws;
  img0.Store(i * 4, asuint(a.r)); img0.Store((n + i) * 4, asuint(a.g)); img0.Store((2 * n + i) * 4, asuint(a.b));
  img1.Store(i * 4, asuint(b.r)); img1.Store((n + i) * 4, asuint(b.g)); img1.Store((2 * n + i) * 4, asuint(b.b));
}
)";

// Port of DISPLAY_FS (Youtube_MLSR src/fg/interp.ts), generated frame, 1-channel mask (optional), 2px OOB blend, VRFG static rule
static const char* kComposite = R"(
cbuffer C : register(b0) { uint pw; uint ph; uint ow; uint oh; float rule; uint hasMask; float alpha; float p2; };
Texture2D<float4> prevT : register(t0);
Texture2D<float4> curT : register(t1);
ByteAddressBuffer flow : register(t2);
ByteAddressBuffer mask : register(t3);
RWTexture2D<unorm float4> outT : register(u0);
SamplerState samp : register(s0);
float at(uint c, int x, int y) {
  uint i = (uint)clamp(y, 0, (int)ph - 1) * pw + (uint)clamp(x, 0, (int)pw - 1);
  if (c < 4) return asfloat(flow.Load((c * pw * ph + i) * 4));
  return hasMask ? asfloat(mask.Load(i * 4)) : 0.5;
}
float bil(uint c, float2 q) {
  float2 g = floor(q); float2 t = q - g; int x = (int)g.x; int y = (int)g.y;
  return lerp(lerp(at(c, x, y), at(c, x + 1, y), t.x), lerp(at(c, x, y + 1), at(c, x + 1, y + 1), t.x), t.y);
}
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= ow || g.y >= oh) return;
  float2 uv = (float2(g.xy) + 0.5) / float2(ow, oh);
  float2 size = float2(pw, ph);
  float2 q = uv * size - 0.5;
  float2 f0 = float2(bil(0, q), bil(1, q)) * (2.0 * alpha);
  float2 f1 = float2(bil(2, q), bil(3, q)) * (2.0 * (1.0 - alpha));
  float m0 = bil(4, q);
  float w0 = (1.0 - alpha) * m0;
  float w1 = alpha * (1.0 - m0);
  float m0_t = w0 / max(w0 + w1, 1e-6);
  float2 p0 = q + f0;
  float2 p1 = q + f1;
  float3 a = prevT.SampleLevel(samp, (p0 + 0.5) / size, 0).rgb;
  float3 b = curT.SampleLevel(samp, (p1 + 0.5) / size, 0).rgb;
  float2 d0 = max(float2(0.0, 0.0), max(-p0, p0 - (size - 1.0)));
  float2 d1 = max(float2(0.0, 0.0), max(-p1, p1 - (size - 1.0)));
  float v0 = clamp(1.0 - max(d0.x, d0.y) * 0.5, 0.0, 1.0);
  float v1 = clamp(1.0 - max(d1.x, d1.y) * 0.5, 0.0, 1.0);
  float m = clamp(m0_t + 0.5 * (v0 - v1), 0.0, 1.0);
  float3 c = a * m + b * (1.0 - m);
  if (rule > 0) {
    float3 pa = prevT.SampleLevel(samp, uv, 0).rgb;
    float3 pb = curT.SampleLevel(samp, uv, 0).rgb;
    float3 d = abs(pb - pa);
    float s = max(0.0, 1.0 - (d.x + d.y + d.z) / (3.0 * rule));
    c = lerp(c, lerp(pa, pb, alpha), s);
  }
  outT[g.xy] = float4(c, 1.0);
}
)";

static const char* kCompositeRegion = R"(
cbuffer C : register(b0) { uint pw; uint ph; uint ow; uint oh; float rule; uint hasMask; float alpha; float p2; };
Texture2D<float4> prevT : register(t0);
Texture2D<float4> curT : register(t1);
ByteAddressBuffer rflows : register(t2);
ByteAddressBuffer rlogits : register(t3);
ByteAddressBuffer rref : register(t4);
RWTexture2D<unorm float4> outT : register(u0);
SamplerState samp : register(s0);
float logitAt(uint c, int x, int y) {
  uint i = (uint)clamp(y, 0, (int)ph - 1) * pw + (uint)clamp(x, 0, (int)pw - 1);
  return asfloat(rlogits.Load((c * pw * ph + i) * 4));
}
float logitBil(uint c, float2 q) {
  float2 g = floor(q); float2 t = q - g; int x = (int)g.x; int y = (int)g.y;
  return lerp(lerp(logitAt(c, x, y), logitAt(c, x + 1, y), t.x), lerp(logitAt(c, x, y + 1), logitAt(c, x + 1, y + 1), t.x), t.y);
}
float refAt(uint c, int x, int y) {
  uint i = (uint)clamp(y, 0, (int)ph - 1) * pw + (uint)clamp(x, 0, (int)pw - 1);
  return asfloat(rref.Load((c * pw * ph + i) * 4));
}
float refBil(uint c, float2 q) {
  float2 g = floor(q); float2 t = q - g; int x = (int)g.x; int y = (int)g.y;
  return lerp(lerp(refAt(c, x, y), refAt(c, x + 1, y), t.x), lerp(refAt(c, x, y + 1), refAt(c, x + 1, y + 1), t.x), t.y);
}
[numthreads(8, 8, 1)]
void main(uint3 g : SV_DispatchThreadID) {
  if (g.x >= ow || g.y >= oh) return;
  float2 uv = (float2(g.xy) + 0.5) / float2(ow, oh);
  float2 size = float2(pw, ph);
  float2 q = uv * size - 0.5;
  uint gw = pw / 4; uint gh = ph / 4; uint ng = gw * gh;
  uint gx = (uint)clamp(floor(uv.x * (float)gw), 0.0, (float)(gw - 1));
  uint gy = (uint)clamp(floor(uv.y * (float)gh), 0.0, (float)(gh - 1));
  uint gi = gy * gw + gx;
  float lg[10];
  float mx = -1e30;
  [unroll] for (uint j = 0; j < 10; j++) { lg[j] = logitBil(j, q); mx = max(mx, lg[j]); }
  float se = 0;
  [unroll] for (uint j = 0; j < 10; j++) se += exp(lg[j] - mx);
  float inv = 1.0 / max(se, 1e-12);
  float3 mid = 0; float mk = 0; float2 fp = 0; float2 fnv = 0;
  float s0 = 2.0 * alpha; float s1 = 2.0 - 2.0 * alpha;
  [unroll] for (uint k = 0; k < 4; k++) {
    float w0 = exp(lg[k * 2] - mx) * inv;
    float w1 = exp(lg[k * 2 + 1] - mx) * inv;
    float wc = w0 + w1;
    float2 fk = float2(asfloat(rflows.Load(((k * 4) * ng + gi) * 4)), asfloat(rflows.Load(((k * 4 + 1) * ng + gi) * 4)));
    float2 nk = float2(asfloat(rflows.Load(((k * 4 + 2) * ng + gi) * 4)), asfloat(rflows.Load(((k * 4 + 3) * ng + gi) * 4)));
    float3 a = prevT.SampleLevel(samp, (q + fk * s0 + 0.5) / size, 0).rgb;
    float3 b = curT.SampleLevel(samp, (q + nk * s1 + 0.5) / size, 0).rgb;
    mid += w0 * a + w1 * b;
    mk += w0; fp += wc * fk; fnv += wc * nk;
  }
  float ws0 = exp(lg[8] - mx) * inv;
  float ws1 = exp(lg[9] - mx) * inv;
  float3 pa0 = prevT.SampleLevel(samp, uv, 0).rgb;
  float3 pb0 = curT.SampleLevel(samp, uv, 0).rgb;
  mid += ws0 * pa0 + ws1 * pb0;
  mk += ws0;
  float2 fp_r = fp + float2(refBil(0, q), refBil(1, q));
  float2 fn_r = fnv + float2(refBil(2, q), refBil(3, q));
  float mk_r = saturate(mk + refBil(4, q));
  float gate = 1.0 / (1.0 + exp(-refBil(5, q)));
  float3 a_r = prevT.SampleLevel(samp, (q + fp_r * s0 + 0.5) / size, 0).rgb;
  float3 b_r = curT.SampleLevel(samp, (q + fn_r * s1 + 0.5) / size, 0).rgb;
  float3 mid_r = mk_r * a_r + (1.0 - mk_r) * b_r;
  float3 rgb = (1.0 - abs(2.0 * alpha - 1.0)) * float3(refBil(6, q), refBil(7, q), refBil(8, q));
  float3 c = saturate(lerp(mid, mid_r, gate) + rgb);
  if (rule > 0) {
    float3 d = abs(pb0 - pa0);
    float s = max(0.0, 1.0 - (d.x + d.y + d.z) / (3.0 * rule));
    c = lerp(c, lerp(pa0, pb0, alpha), s);
  }
  outT[g.xy] = float4(c, 1.0);
}
)";
}  // namespace

void FgEngine::load() {
  cap = Json::parse(readText(cfg.cap + "/capture.json"));
  blob = readBin(cfg.cap + "/init.bin");
  W = (int)cap["w"].i64();
  H = (int)cap["h"].i64();
  OW = cfg.texW > 0 ? cfg.texW : W * cfg.texScale;
  OH = cfg.texH > 0 ? cfg.texH : H * cfg.texScale;
  rule = (float)cap["staticRule"].num();
  for (auto& b : cap["buffers"].a) {
    BufInfo i;
    i.size = b["size"].i64();
    i.label = b["label"].str();
    if (b["init"].t == Json::Arr) { i.initOff = b["init"][0].i64(); i.initLen = b["init"][1].i64(); }
    bufs.push_back(i);
  }
  for (auto& g : cap["groups"].a) {
    std::vector<Entry> es;
    for (auto& e : g.a) es.push_back({(int)e["binding"].i64(), (int)e["buf"].i64(), (uint64_t)e["offset"].i64(), (uint64_t)e["size"].i64()});
    groups.push_back(es);
  }
  for (auto& s : cap["steps"].a) {
    steps.push_back({(int)s["pipe"].i64(), (int)s["group"].i64(), (int)s["op"].i64(), {(UINT)s["wg"][0].i64(), (UINT)s["wg"][1].i64(), (UINT)s["wg"][2].i64()},
                     s["img0Only"].t == Json::Bool && s["img0Only"].b});
    if (s["label"].t == Json::Str) opLabel[steps.back().op] = s["label"].str();
  }
  if (cap["cachePairs"].t == Json::Arr)
    for (auto& pr : cap["cachePairs"].a) cachePairs.push_back({(int)pr[0].i64(), (int)pr[1].i64()});
  // Linear 2x/3x/4x only ingest source frames into ring[], so consecutive pairs share the latest input frame
  cacheOn = cfg.featCache && !cfg.verify && !cachePairs.empty();
  auto& ops = cap["ops"].a;
  int tinitIdx = -1, gridIdx = -1;
  for (size_t i = 0; i < ops.size(); i++) {
    if (ops[i]["op"].str() == "tinit" && tinitIdx < 0) tinitIdx = (int)i;
    if (ops[i]["out"].str() == "flow_grid") gridIdx = (int)i;
  }
  auto labelPresent = [&](const char* l) {
    for (auto& b : bufs)
      if (b.label == l) return true;
    return false;
  };
  bool regionOps = false;
  for (auto& op : ops) {
    std::string n = op["op"].str();
    if (n == "region_head_blend" || n == "region_refine_apply") regionOps = true;
  }
  isRegion = (labelPresent("region-flows") && labelPresent("region-logits") && labelPresent("region-ref")) || regionOps;
  if (isRegion) {
    int last = (int)ops.size() - 1;
    for (size_t i = 0; i < ops.size(); i++)
      if (ops[i]["op"].str() == "region_refine_apply") last = (int)i;
    nnA = 0;
    nnB = last;
  } else if (tinitIdx >= 0 && gridIdx >= tinitIdx) {
    // SPIRE: pre = alpha feature extraction, nn = tinit..flow_grid pyramid, post = Refine + upscale
    isSpire = true;
    nnA = tinitIdx;
    nnB = gridIdx;
  } else {
    for (size_t i = 0; i < ops.size(); i++) {
      if (ops[i]["out"].str() == cfg.nnFrom) nnA = (int)i;
      if (ops[i]["out"].str() == cfg.nnTo) nnB = (int)i;
    }
    if ((nnA < 0 || nnB < nnA) && cfg.nn == "wgsl") {  // no U-Net range (e.g. RIFE): the whole model counts as "nn"
      nnA = 0;
      nnB = (int)ops.size() - 1;
    }
  }
  if (nnA < 0 || nnB < nnA) throw std::runtime_error("U-Net op range not found");
  // bind slots from the HLSL register declarations (Dawn puts binding N in register N)
  std::regex reCb(R"(cbuffer\s+\w+\s*:\s*register\(b(\d+)\))"), reBuf(R"((RW)?ByteAddressBuffer\s+\w+\s*:\s*register\(([tu])(\d+)\))");
  for (auto& s : steps) {
    if (pipes.count(s.pipe)) continue;
    std::string src = readText(cfg.cap + "/shaders/" + std::to_string(s.pipe) + ".hlsl");
    Pipe p;
    for (std::sregex_iterator it(src.begin(), src.end(), reCb), e; it != e; ++it) p.slots.push_back({std::stoi((*it)[1]), 'b'});
    for (std::sregex_iterator it(src.begin(), src.end(), reBuf), e; it != e; ++it) p.slots.push_back({std::stoi((*it)[3]), (*it)[2].str()[0]});
    if (src.find("Texture") != std::string::npos || src.find("GetDimensions") != std::string::npos)
      throw std::runtime_error("shader " + std::to_string(s.pipe) + " uses textures or GetDimensions (unsupported)");
    std::sort(p.slots.begin(), p.slots.end(), [](auto& a, auto& b) { return a.binding < b.binding; });
    pipes[s.pipe] = p;
  }
  for (auto& s : steps)
    for (auto& sl : pipes[s.pipe].slots)
      for (auto& e : groups[s.group])
        if (e.binding == sl.binding) {
          auto& b = bufs[e.buf];
          (sl.kind == 'u' ? b.uav : sl.kind == 't' ? b.srv : b.cbv) = true;
        }
}

int FgEngine::bufByLabelOpt(const std::string& l) {
  for (size_t i = 0; i < bufs.size(); i++)
    if (bufs[i].label == l) return (int)i;
  return -1;
}

int FgEngine::bufByLabel(const std::string& l) {
  int i = bufByLabelOpt(l);
  if (i >= 0) return i;
  throw std::runtime_error("no buffer " + l);
}

void FgEngine::createDevice(const LUID* adapterLuid) {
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
    fprintf(stderr, "queue priority %s refused, using high\n", cfg.priority.c_str());
    cfg.priority = "high(fallback)";
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
  }
  fence = std::make_unique<Fence>(dev.Get());
  fprintf(stderr, "adapter: %s, queue %s priority %s\n", narrow(name).c_str(), cfg.queue.c_str(), cfg.priority.c_str());
}

void FgEngine::adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type,
                           ID3D12CommandQueue* compQueue) {
  dev = d;
  q = queue;
  compQ = compQueue;
  qtype = type;
  fence = std::make_unique<Fence>(dev.Get());
  if (compQ) compFence = std::make_unique<Fence>(dev.Get());
  if (!dxc) dxc = std::make_unique<Dxc>();
}

ComPtr<ID3D12GraphicsCommandList> FgEngine::oneShot(ComPtr<ID3D12CommandAllocator>& a) {
  CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&a)));
  ComPtr<ID3D12GraphicsCommandList> c;
  CK(dev->CreateCommandList(0, qtype, a.Get(), nullptr, IID_PPV_ARGS(&c)));
  return c;
}
void FgEngine::submitWait(ID3D12GraphicsCommandList* c, int caller) {
  HRESULT hr = c->Close();
  if (FAILED(hr)) {
    char buf[128];
    snprintf(buf, sizeof(buf), "c->Close() failed at caller line %d: 0x%08X", caller, (unsigned)hr);
    throw std::runtime_error(buf);
  }
  ID3D12CommandList* l[] = {c};
  q->ExecuteCommandLists(1, l);
  fence->wait(fence->signal(q.Get()));
}

ComPtr<ID3D12Resource> FgEngine::tex2d(UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, D3D12_HEAP_FLAGS hf) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; d.Flags = fl;
  auto hp = heapProps(D3D12_HEAP_TYPE_DEFAULT);
  ComPtr<ID3D12Resource> r;
  CK(dev->CreateCommittedResource(&hp, hf, &d, st, nullptr, IID_PPV_ARGS(&r)));
  return r;
}

/** RGBA8 upload into a texture in COPY_DEST state */
void FgEngine::uploadTex(ID3D12Resource* t, const std::vector<uint8_t>& rgba, UINT w, UINT h) {
  UINT pitch = (w * 4 + 255) & ~255u;
  auto up = makeBuffer(dev.Get(), (uint64_t)pitch * h, D3D12_HEAP_TYPE_UPLOAD);
  uint8_t* p;
  CK(up->Map(0, nullptr, (void**)&p));
  for (UINT y = 0; y < h; y++) memcpy(p + (size_t)y * pitch, rgba.data() + (size_t)y * w * 4, w * 4);
  up->Unmap(0, nullptr);
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  D3D12_TEXTURE_COPY_LOCATION dst{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
  D3D12_TEXTURE_COPY_LOCATION src{up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
  src.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, w, h, 1, pitch};
  c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  submitWait(c.Get());
}

std::vector<uint8_t> FgEngine::readTex(ID3D12Resource* t, UINT w, UINT h, D3D12_RESOURCE_STATES st) {
  UINT pitch = (w * 4 + 255) & ~255u;
  auto rb = makeBuffer(dev.Get(), (uint64_t)pitch * h, D3D12_HEAP_TYPE_READBACK);
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  auto b0 = transition(t, st, D3D12_RESOURCE_STATE_COPY_SOURCE);
  c->ResourceBarrier(1, &b0);
  D3D12_TEXTURE_COPY_LOCATION src{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
  D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
  dst.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, w, h, 1, pitch};
  c->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  auto b1 = transition(t, D3D12_RESOURCE_STATE_COPY_SOURCE, st);
  c->ResourceBarrier(1, &b1);
  submitWait(c.Get());
  std::vector<uint8_t> out((size_t)w * h * 4);
  uint8_t* p;
  CK(rb->Map(0, nullptr, (void**)&p));
  for (UINT y = 0; y < h; y++) memcpy(out.data() + (size_t)y * w * 4, p + (size_t)y * pitch, w * 4);
  rb->Unmap(0, nullptr);
  return out;
}

void FgEngine::uploadBuf(const Place& pl, const void* d, size_t n) {
  auto up = makeBuffer(dev.Get(), n, D3D12_HEAP_TYPE_UPLOAD);
  void* p;
  CK(up->Map(0, nullptr, &p));
  memcpy(p, d, n);
  up->Unmap(0, nullptr);
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  // per-eye buffers stay in UNORDERED_ACCESS: go through COPY_DEST and back
  auto b0 = transition(pl.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  c->ResourceBarrier(1, &b0);
  c->CopyBufferRegion(pl.res, pl.off, up.Get(), 0, n);
  auto b1 = transition(pl.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  c->ResourceBarrier(1, &b1);
  submitWait(c.Get());
}
std::vector<float> FgEngine::readBuf(const Place& pl, size_t n, D3D12_RESOURCE_STATES st) {
  auto rb = makeBuffer(dev.Get(), n, D3D12_HEAP_TYPE_READBACK);
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  if (st != D3D12_RESOURCE_STATE_COMMON) {
    auto b0 = transition(pl.res, st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->ResourceBarrier(1, &b0);
  }
  c->CopyBufferRegion(rb.Get(), 0, pl.res, pl.off, n);
  if (st != D3D12_RESOURCE_STATE_COMMON) {
    auto b1 = transition(pl.res, D3D12_RESOURCE_STATE_COPY_SOURCE, st);
    c->ResourceBarrier(1, &b1);
  }
  submitWait(c.Get());
  std::vector<float> out(n / 4);
  void* p;
  CK(rb->Map(0, nullptr, &p));
  memcpy(out.data(), p, n);
  rb->Unmap(0, nullptr);
  return out;
}

void FgEngine::createBuffers() {
  // shared, read-only buffers (weights, uniforms) in one resource, 256-byte aligned
  uint64_t total = 0;
  std::vector<uint64_t> coff(bufs.size(), 0);
  for (size_t i = 0; i < bufs.size(); i++)
    if (bufs[i].shared()) { coff[i] = total; total += (bufs[i].size + 255) & ~255ull; }
  constRes = makeBuffer(dev.Get(), std::max<uint64_t>(total, 256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE);
  {
    auto up = makeBuffer(dev.Get(), std::max<uint64_t>(total, 256), D3D12_HEAP_TYPE_UPLOAD);
    uint8_t* p;
    CK(up->Map(0, nullptr, (void**)&p));
    memset(p, 0, total);
    for (size_t i = 0; i < bufs.size(); i++)
      if (bufs[i].shared() && bufs[i].initOff >= 0) memcpy(p + coff[i], blob.data() + bufs[i].initOff, bufs[i].initLen);
    up->Unmap(0, nullptr);
    ComPtr<ID3D12CommandAllocator> a;
    auto c = oneShot(a);
    c->CopyBufferRegion(constRes.Get(), 0, up.Get(), 0, std::max<uint64_t>(total, 256));
    submitWait(c.Get());  // decays to COMMON; promoted to the read states on use
  }
  // groups handed to ORT: per eye contiguous [t3,t4,t40,t41] etc., eyes one after another
  std::map<int, std::pair<int, uint64_t>> inGroup;  // buf -> (group, offset within eye)
  if (externalNN) {
    std::vector<std::string> names[3] = {cfg.detail, cfg.coarse, {cfg.head}};
    for (int g = 0; g < 3; g++) {
      uint64_t off = 0;
      for (auto& n : names[g]) {
        int b = bufByLabel(n);
        inGroup[b] = {g, off};
        off += bufs[b].size;
      }
      grpEye[g] = off;
      grp[g] = makeBuffer(dev.Get(), off * cfg.eyes);
    }
  }
  place.assign(cfg.eyes, std::vector<Place>(bufs.size()));
  for (size_t i = 0; i < bufs.size(); i++) {
    if (bufs[i].shared()) {
      for (int e = 0; e < cfg.eyes; e++) place[e][i] = {constRes.Get(), coff[i]};
    } else if (inGroup.count((int)i)) {
      auto [g, off] = inGroup[(int)i];
      for (int e = 0; e < cfg.eyes; e++) place[e][i] = {grp[g].Get(), e * grpEye[g] + off};
    } else {
      for (int e = 0; e < cfg.eyes; e++) {
        owned.push_back(makeBuffer(dev.Get(), (bufs[i].size + 255) & ~255ull));
        place[e][i] = {owned.back().Get(), 0};
      }
    }
  }
  // every per-eye buffer lives in UNORDERED_ACCESS (DirectML wants that too); see the note at touch()
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  std::vector<D3D12_RESOURCE_BARRIER> bs;
  for (auto& r : owned) bs.push_back(transition(r.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
  if (externalNN)
    for (auto& r : grp) bs.push_back(transition(r.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
  c->ResourceBarrier((UINT)bs.size(), bs.data());
  submitWait(c.Get());
  // per-eye buffers that the engine initialised (none expected, but keep the bytes if any)
  for (size_t i = 0; i < bufs.size(); i++)
    if (!bufs[i].shared() && bufs[i].initOff >= 0)
      for (int e = 0; e < cfg.eyes; e++) uploadBuf(place[e][i], blob.data() + bufs[i].initOff, bufs[i].initLen);

  // Additional per-pair output buffers (flow/mask or region outputs) so the composite queue can read a completed
  // pair while the network queue computes the next pair.
  pairPlace.clear();
  if (cfg.pairSlots > 1) {
    pairPlace.resize(cfg.pairSlots, std::vector<std::vector<Place>>(cfg.eyes, std::vector<Place>(bufs.size())));
    pairPlace[0] = place;
    std::vector<int> dupBufs;
    for (const char* name : {"rife-flow", "rife-mask", "region-flows", "region-logits", "region-ref"}) {
      int b = bufByLabelOpt(name);
      if (b >= 0) dupBufs.push_back(b);
    }
    ComPtr<ID3D12CommandAllocator> pa;
    auto pc = oneShot(pa);
    std::vector<D3D12_RESOURCE_BARRIER> pbs;
    for (int p = 1; p < cfg.pairSlots; p++) {
      for (int b : dupBufs) {
        for (int e = 0; e < cfg.eyes; e++) {
          owned.push_back(makeBuffer(dev.Get(), (bufs[b].size + 255) & ~255ull));
          pairPlace[p][e][b] = {owned.back().Get(), 0};
          pbs.push_back(transition(owned.back().Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
      }
    }
    if (!pbs.empty()) {
      pc->ResourceBarrier((UINT)pbs.size(), pbs.data());
      submitWait(pc.Get());
    }
  }
}

ComPtr<ID3D12RootSignature> FgEngine::rootSig(const std::vector<D3D12_ROOT_PARAMETER>& ps, const D3D12_STATIC_SAMPLER_DESC* ss) {
  D3D12_ROOT_SIGNATURE_DESC d{(UINT)ps.size(), ps.data(), ss ? 1u : 0u, ss, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> b, err;
  if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &err)))
    throw std::runtime_error(std::string("root signature: ") + (err ? (const char*)err->GetBufferPointer() : "?"));
  ComPtr<ID3D12RootSignature> rs;
  CK(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rs)));
  return rs;
}
ComPtr<ID3D12PipelineState> FgEngine::computePso(ID3D12RootSignature* rs, const std::string& src) {
  bool f16 = src.find("float16_t") != std::string::npos;
  bool dot4 = src.find("dot4add_") != std::string::npos;
  std::vector<const wchar_t*> args = {L"-O3"};
  if (cfg.gis) args.push_back(L"-Gis");
  if (f16) args.push_back(L"-enable-16bit-types");
  auto dxil = dxc->compile(src, L"main", dot4 ? L"cs_6_4" : (f16 ? L"cs_6_2" : L"cs_6_0"), args);
  D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
  d.pRootSignature = rs;
  d.CS = {dxil.data(), dxil.size()};
  ComPtr<ID3D12PipelineState> p;
  CK(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p)));
  return p;
}

void FgEngine::checkF16Device() {
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4));
  D3D12_FEATURE_DATA_SHADER_MODEL sm{};
  sm.HighestShaderModel = D3D_SHADER_MODEL_6_2;
  CK(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm));
  if (!o4.Native16BitShaderOpsSupported || sm.HighestShaderModel < D3D_SHADER_MODEL_6_2) {
    char m[256];
    snprintf(m, sizeof m,
             "capture has float16_t shaders but this device cannot run them: Native16BitShaderOpsSupported=%d, "
             "HighestShaderModel=0x%x (need 1 and >= 0x%x)",
             o4.Native16BitShaderOpsSupported ? 1 : 0, (unsigned)sm.HighestShaderModel, (unsigned)D3D_SHADER_MODEL_6_2);
    throw std::runtime_error(m);
  }
}

void FgEngine::createPipelines() {
  bool f16 = false;
  for (auto& kv : pipes)
    if (readText(cfg.cap + "/shaders/" + std::to_string(kv.first) + ".hlsl").find("float16_t") != std::string::npos) f16 = true;
  if (f16) checkF16Device();
  for (auto& [id, p] : pipes) {
    std::vector<D3D12_ROOT_PARAMETER> ps;
    for (auto& s : p.slots) {
      D3D12_ROOT_PARAMETER r{};
      r.ParameterType = s.kind == 'b' ? D3D12_ROOT_PARAMETER_TYPE_CBV : s.kind == 't' ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
      r.Descriptor = {(UINT)s.binding, 0};
      ps.push_back(r);
    }
    p.rs = rootSig(ps);
    p.pso = computePso(p.rs.Get(), readText(cfg.cap + "/shaders/" + std::to_string(id) + ".hlsl"));
  }
  {  // feature cache copy: constants, uav src, uav dst
    std::vector<D3D12_ROOT_PARAMETER> ps(3);
    ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    ps[0].Constants = {0, 0, 4};
    ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    ps[1].Descriptor = {0, 0};
    ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    ps[2].Descriptor = {1, 0};
    rsCopy = rootSig(ps);
    psoCopy = computePso(rsCopy.Get(), kCopy);
  }
  // ingest: constants, table (prev, cur), uav img0, uav img1
  D3D12_DESCRIPTOR_RANGE srv2{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
  D3D12_DESCRIPTOR_RANGE uav1{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
  {
    std::vector<D3D12_ROOT_PARAMETER> ps(4);
    ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    ps[0].Constants = {0, 0, 4};
    ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ps[1].DescriptorTable = {1, &srv2};
    ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    ps[2].Descriptor = {0, 0};
    ps[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    ps[3].Descriptor = {1, 0};
    rsIngest = rootSig(ps);
    psoIngest = computePso(rsIngest.Get(), kIngest);
  }
  {
    std::vector<D3D12_ROOT_PARAMETER> ps(5);
    ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    ps[0].Constants = {0, 0, 8};
    ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ps[1].DescriptorTable = {1, &srv2};
    ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    ps[2].Descriptor = {2, 0};
    ps[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    ps[3].Descriptor = {3, 0};
    ps[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ps[4].DescriptorTable = {1, &uav1};
    D3D12_STATIC_SAMPLER_DESC ss{};
    ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.MaxLOD = 0;
    rsComp = rootSig(ps, &ss);
    psoComp = computePso(rsComp.Get(), kComposite);
  }
  if (isRegion) {
    std::vector<D3D12_ROOT_PARAMETER> ps(6);
    ps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    ps[0].Constants = {0, 0, 8};
    ps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ps[1].DescriptorTable = {1, &srv2};
    ps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    ps[2].Descriptor = {2, 0};
    ps[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    ps[3].Descriptor = {3, 0};
    ps[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    ps[4].Descriptor = {4, 0};
    ps[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    ps[5].DescriptorTable = {1, &uav1};
    D3D12_STATIC_SAMPLER_DESC ss{};
    ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.MaxLOD = 0;
    rsCompRegion = rootSig(ps, &ss);
    psoCompRegion = computePso(rsCompRegion.Get(), kCompositeRegion);
  }
}

void FgEngine::createTextures(const std::vector<uint8_t>* prevImg, const std::vector<uint8_t>* curImg) {
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8u * cfg.eyes + extraDescriptors,
                                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  for (int e = 0; e < cfg.eyes; e++) {
    std::vector<uint8_t> img = curImg ? *curImg : defaultImage();
    for (int p = 0; p < 2; p++) {
      ring[e][p] = tex2d(OW, OH, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      uploadTex(ring[e][p].Get(), p == 0 && prevImg ? *prevImg : img, OW, OH);
    }
    outTex[e] = tex2d(OW, OH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;  // raw (gamma-encoded) values, as the network was trained on
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    auto h = heap->GetCPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { auto x = h; x.ptr += (SIZE_T)(e * 8 + i) * incr; return x; };
    dev->CreateShaderResourceView(ring[e][0].Get(), &sd, at(0));
    dev->CreateShaderResourceView(ring[e][1].Get(), &sd, at(1));
    dev->CreateShaderResourceView(ring[e][0].Get(), &sd, at(2));
    dev->CreateUnorderedAccessView(outTex[e].Get(), nullptr, nullptr, at(3));
  }
  ComPtr<ID3D12CommandAllocator> a;
  auto c = oneShot(a);
  std::vector<D3D12_RESOURCE_BARRIER> bs;
  for (int e = 0; e < cfg.eyes; e++) {
    for (int p = 0; p < 2; p++)
      bs.push_back(transition(ring[e][p].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
  }
  c->ResourceBarrier((UINT)bs.size(), bs.data());
  submitWait(c.Get());
  TexSet ts;
  ts.heap = heap;
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++) ts.ring[e][p] = ring[e][p];
    ts.outTex[e] = outTex[e];
  }
  ts.OW = OW;
  ts.OH = OH;
  texSets.push_back(ts);
  curSet = (int)texSets.size() - 1;
  externalTex = false;
}

int FgEngine::addExternalSet(ID3D12Resource* const ringIn[2][2], ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt) {
  TexSet ts;
  ts.OW = w;
  ts.OH = h;
  ts.external = true;
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8u * cfg.eyes, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = viewFmt;  // raw (gamma-encoded) values, as the network was trained on
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  for (int e = 0; e < cfg.eyes; e++) {
    for (int p = 0; p < 2; p++) ts.ring[e][p] = ringIn[e][p];
    ts.outTex[e] = out[e];
    auto h0 = ts.heap->GetCPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { auto x = h0; x.ptr += (SIZE_T)(e * 8 + i) * incr; return x; };
    dev->CreateShaderResourceView(ringIn[e][0], &sd, at(0));
    dev->CreateShaderResourceView(ringIn[e][1], &sd, at(1));
    dev->CreateShaderResourceView(ringIn[e][0], &sd, at(2));
    dev->CreateUnorderedAccessView(out[e], nullptr, &ud, at(3));
  }
  texSets.push_back(ts);
  return (int)texSets.size() - 1;
}

int FgEngine::addExternalVsyncSet(ID3D12Resource* const ringIn[2][3], ID3D12Resource* const pairPrevIn[2][2],
                                  ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt) {
  TexSet ts;
  ts.OW = w;
  ts.OH = h;
  ts.external = true;
  ts.vsync = true;
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16u * cfg.eyes, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&ts.heap)));
  incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = viewFmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Texture2D.MipLevels = 1;
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = viewFmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  for (int e = 0; e < cfg.eyes; e++) {
    for (int r = 0; r < 3; r++) ts.vsRing[e][r] = ringIn[e][r];
    for (int p = 0; p < 2; p++) ts.vsPrev[p][e] = pairPrevIn[p][e];
    ts.outTex[e] = out[e];
    auto h0 = ts.heap->GetCPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { auto x = h0; x.ptr += (SIZE_T)(e * 16 + i) * incr; return x; };
    for (int p = 0; p < 2; p++) {
      for (int r = 0; r < 3; r++) {
        const int base = (p * 3 + r) * 2;
        dev->CreateShaderResourceView(pairPrevIn[p][e], &sd, at(base + 0));
        dev->CreateShaderResourceView(ringIn[e][r], &sd, at(base + 1));
      }
    }
    dev->CreateUnorderedAccessView(out[e], nullptr, &ud, at(12));
  }
  texSets.push_back(ts);
  return (int)texSets.size() - 1;
}

void FgEngine::selectSet(int i) {
  auto& ts = texSets.at(i);
  heap = ts.heap;
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++) ring[e][p] = ts.ring[e][p];
    outTex[e] = ts.outTex[e];
  }
  OW = ts.OW;
  OH = ts.OH;
  externalTex = ts.external;
  curSet = i;
}

void FgEngine::externalBarriers(ID3D12GraphicsCommandList* c, bool in, int pair, int ringIdx, bool needOut, int setIdx) {
  const TexSet& ts = (setIdx >= 0) ? texSets.at(setIdx) : texSets.at(curSet);
  if (!ts.external) return;
  std::vector<D3D12_RESOURCE_BARRIER> bs;
  for (int e = 0; e < cfg.eyes; e++) {
    if (ts.vsync && ringIdx >= 0) {
      bs.push_back(transition(ts.vsPrev[pair][e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
      bs.push_back(transition(ts.vsRing[e][ringIdx].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    } else {
      for (int p = 0; p < 2; p++)
        bs.push_back(transition(ts.ring[e][p].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    }
    if (needOut)
      bs.push_back(transition(ts.outTex[e].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
  }
  if (!in)
    for (auto& b : bs) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
  if (!bs.empty()) c->ResourceBarrier((UINT)bs.size(), bs.data());
}

std::vector<uint8_t> FgEngine::defaultImage() const {
  std::vector<uint8_t> img((size_t)OW * OH * 4);
  for (size_t i = 0; i < img.size(); i++) img[i] = (uint8_t)((i * 2654435761u) >> 24);
  return img;
}
D3D12_GPU_DESCRIPTOR_HANDLE FgEngine::gpuDesc(int e, int i) {
  auto h = heap->GetGPUDescriptorHandleForHeapStart();
  h.ptr += (UINT64)(e * 8 + i) * incr;
  return h;
}

void FgEngine::createFrameObjects() {
  for (int s = 0; s < 2; s++)
    for (int k = 0; k < 2; k++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&alloc[s][k])));
  for (int k = 0; k < 2; k++) {
    CK(dev->CreateCommandList(0, qtype, alloc[0][k].Get(), nullptr, IID_PPV_ARGS(&cl[k])));
    CK(cl[k]->Close());
  }
  for (int k = 0; k < 4; k++) CK(dev->CreateCommandAllocator(qtype, IID_PPV_ARGS(&compAlloc[k])));
  CK(dev->CreateCommandList(0, qtype, compAlloc[0].Get(), nullptr, IID_PPV_ARGS(&compCl)));
  CK(compCl->Close());
  D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16};
  CK(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)));
  tsRb = makeBuffer(dev.Get(), 16 * 8, D3D12_HEAP_TYPE_READBACK);
}

// UAV hazard tracking: a global UAV barrier when a dispatch touches a region written since the last one.
// Every per-eye buffer stays in UNORDERED_ACCESS, also while a kernel reads it through a root SRV: no
// UAV<->SRV transitions (they would cost the same cache flush as the UAV barrier on current GPUs).
void FgEngine::touch(ID3D12GraphicsCommandList* c, const std::vector<Region>& rd, const std::vector<Region>& wr) {
  auto hit = [&](const Region& x) {
    for (auto& d : dirty)
      if (d.r == x.r && d.a < x.b && x.a < d.b) return true;
    return false;
  };
  bool need = false;
  for (auto& x : rd) need = need || hit(x);
  for (auto& x : wr) need = need || hit(x);
  if (cfg.barrierAll && !dirty.empty()) need = true;  // like Dawn: a barrier after every writing dispatch
  if (need) {
    auto b = uavBarrier();
    c->ResourceBarrier(1, &b);
    dirty.clear();
    barriers++;
  }
  for (auto& x : wr) dirty.push_back(x);
}
void FgEngine::fullBarrier(ID3D12GraphicsCommandList* c) {
  auto b = uavBarrier();
  c->ResourceBarrier(1, &b);
  dirty.clear();
  barriers++;
}

/** Feature cache: the img0 features of this pair are the img1 features of the previous one. */
void FgEngine::recordCacheCopy(ID3D12GraphicsCommandList* c) {
  c->SetComputeRootSignature(rsCopy.Get());
  c->SetPipelineState(psoCopy.Get());
  for (auto [b1, b0] : cachePairs)
    for (int e = 0; e < cfg.eyes; e++) {
      auto& ps = place[e][b1];
      auto& pd = place[e][b0];
      uint64_t n = std::min(bufs[b1].size, bufs[b0].size);
      touch(c, {{ps.res, ps.off, ps.off + n}}, {{pd.res, pd.off, pd.off + n}});
      UINT k[4] = {(UINT)(n / 4), 0, 0, 0};
      c->SetComputeRoot32BitConstants(0, 4, k, 0);
      c->SetComputeRootUnorderedAccessView(1, ps.va());
      c->SetComputeRootUnorderedAccessView(2, pd.va());
      c->Dispatch((UINT)((n / 4 + 255) / 256), 1, 1);
      if (prof) {
        fullBarrier(c);
        c->EndQuery(pqh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, profBase + (UINT)profOps.size() + 1);
        profOps.push_back(-4);
      }
    }
}

const Place& FgEngine::bufPlace(int pair, int e, int b) const {
  if (pair > 0 && pair < (int)pairPlace.size() && pairPlace[pair][e][b].res) return pairPlace[pair][e][b];
  return place[e][b];
}

void FgEngine::recordSteps(ID3D12GraphicsCommandList* c, int opLo, int opHi, int pair) {
  std::vector<int> idx;
  // the cached img0 features must be in place before any step reads them (and after the last pair's img1 ones)
  if (cacheOn && opLo == 0) recordCacheCopy(c);
  for (size_t i = 0; i < steps.size(); i++)
    if (steps[i].op >= opLo && steps[i].op <= opHi && !(cacheOn && steps[i].img0Only)) idx.push_back((int)i);
  ID3D12RootSignature* curRs = nullptr;
  auto one = [&](int si, int e) {
    auto& s = steps[si];
    auto& p = pipes[s.pipe];
    std::vector<Region> rd, wr;
    for (auto& sl : p.slots)
      for (auto& en : groups[s.group])
        if (en.binding == sl.binding && sl.kind != 'b') {
          auto& pl = bufPlace(pair, e, en.buf);
          Region r{pl.res, pl.off + en.offset, pl.off + en.offset + en.size};
          (sl.kind == 'u' ? wr : rd).push_back(r);
        }
    touch(c, rd, wr);
    if (curRs != p.rs.Get()) { c->SetComputeRootSignature(p.rs.Get()); curRs = p.rs.Get(); }
    c->SetPipelineState(p.pso.Get());
    for (UINT k = 0; k < p.slots.size(); k++) {
      auto& sl = p.slots[k];
      D3D12_GPU_VIRTUAL_ADDRESS va = 0;
      for (auto& en : groups[s.group])
        if (en.binding == sl.binding) va = bufPlace(pair, e, en.buf).va() + en.offset;
      if (!va) throw std::runtime_error("unbound slot");
      if (sl.kind == 'b') c->SetComputeRootConstantBufferView(k, va);
      else if (sl.kind == 't') c->SetComputeRootShaderResourceView(k, va);
      else c->SetComputeRootUnorderedAccessView(k, va);
    }
    c->Dispatch(s.wg[0], s.wg[1], s.wg[2]);
    if (prof) {  // serialise and stamp every dispatch
      fullBarrier(c);
      c->EndQuery(pqh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, profBase + (UINT)profOps.size() + 1);
      profOps.push_back(s.op);
    }
  };
  if (cfg.interleave) {
    for (int si : idx)
      for (int e = 0; e < cfg.eyes; e++) one(si, e);
  } else {
    for (int e = 0; e < cfg.eyes; e++)
      for (int si : idx) one(si, e);
  }
}

void FgEngine::recordIngest(ID3D12GraphicsCommandList* c, int parity, bool copyInput, int pair, int ringIdx) {
  if (copyInput && ingestSrc[0]) {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (int e = 0; e < cfg.eyes; e++) bs.push_back(transition(ring[e][parity].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST));
    c->ResourceBarrier((UINT)bs.size(), bs.data());
    for (int e = 0; e < cfg.eyes; e++) c->CopyResource(ring[e][parity].Get(), ingestSrc[e]);
    for (auto& b : bs) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    c->ResourceBarrier((UINT)bs.size(), bs.data());
  }
  const TexSet& ts = texSets.at(curSet);
  const int tblSlot = (ts.vsync && ringIdx >= 0) ? (pair * 3 + ringIdx) * 2 : (parity == 1 ? 0 : 1);
  const UINT stride = ts.vsync ? 16u : 8u;
  auto gpu = [&](int e, int i) {
    auto h = ts.heap->GetGPUDescriptorHandleForHeapStart();
    h.ptr += (UINT64)(e * stride + i) * incr;
    return h;
  };
  c->SetComputeRootSignature(rsIngest.Get());
  c->SetPipelineState(psoIngest.Get());
  UINT k[4] = {(UINT)W, (UINT)H, (UINT)ts.OW, (UINT)ts.OH};
  c->SetComputeRoot32BitConstants(0, 4, k, 0);
  int i0 = bufByLabel("rife-in0"), i1 = bufByLabel("rife-in1");
  for (int e = 0; e < cfg.eyes; e++) {
    c->SetComputeRootDescriptorTable(1, gpu(e, tblSlot));  // (prev, cur)
    c->SetComputeRootUnorderedAccessView(2, place[e][i0].va());
    c->SetComputeRootUnorderedAccessView(3, place[e][i1].va());
    c->Dispatch((W + 7) / 8, (H + 7) / 8, 1);
    dirty.push_back({place[e][i0].res, place[e][i0].off, place[e][i0].off + bufs[i0].size});
    dirty.push_back({place[e][i1].res, place[e][i1].off, place[e][i1].off + bufs[i1].size});
  }
}

void FgEngine::recordComposite(ID3D12GraphicsCommandList* c, int parity, float alpha, int pair, int ringIdx, int setIdx) {
  if (setIdx < 0) fullBarrier(c);  // submitCompositeOnly passes setIdx >= 0 on a fresh command list (avoid touching dirty)
  const TexSet& ts = (setIdx >= 0) ? texSets.at(setIdx) : texSets.at(curSet);
  const int tblSlot = (ts.vsync && ringIdx >= 0) ? (pair * 3 + ringIdx) * 2 : (parity == 1 ? 0 : 1);
  const int outSlot = ts.vsync ? 12 : 3;
  const UINT stride = ts.vsync ? 16u : 8u;
  auto gpu = [&](int e, int i) {
    auto h = ts.heap->GetGPUDescriptorHandleForHeapStart();
    h.ptr += (UINT64)(e * stride + i) * incr;
    return h;
  };
  float r = rule;
  UINT k[8] = {(UINT)W, (UINT)H, (UINT)ts.OW, (UINT)ts.OH, 0, 0, 0, 0};
  memcpy(&k[4], &r, 4);
  memcpy(&k[6], &alpha, 4);
  if (isRegion) {
    c->SetComputeRootSignature(rsCompRegion.Get());
    c->SetPipelineState(psoCompRegion.Get());
    int rf = bufByLabel("region-flows"), rl = bufByLabel("region-logits"), rr = bufByLabel("region-ref");
    c->SetComputeRoot32BitConstants(0, 8, k, 0);
    for (int e = 0; e < cfg.eyes; e++) {
      c->SetComputeRootDescriptorTable(1, gpu(e, tblSlot));
      c->SetComputeRootShaderResourceView(2, bufPlace(pair, e, rf).va());
      c->SetComputeRootShaderResourceView(3, bufPlace(pair, e, rl).va());
      c->SetComputeRootShaderResourceView(4, bufPlace(pair, e, rr).va());
      c->SetComputeRootDescriptorTable(5, gpu(e, outSlot));
      c->Dispatch((ts.OW + 7) / 8, (ts.OH + 7) / 8, 1);
    }
    return;
  }
  c->SetComputeRootSignature(rsComp.Get());
  c->SetPipelineState(psoComp.Get());
  int fl = bufByLabel("rife-flow"), mk = bufByLabelOpt("rife-mask");
  k[5] = mk >= 0 ? 1u : 0u;
  c->SetComputeRoot32BitConstants(0, 8, k, 0);
  for (int e = 0; e < cfg.eyes; e++) {
    c->SetComputeRootDescriptorTable(1, gpu(e, tblSlot));
    c->SetComputeRootShaderResourceView(2, bufPlace(pair, e, fl).va());
    c->SetComputeRootShaderResourceView(3, bufPlace(pair, e, mk >= 0 ? mk : fl).va());
    c->SetComputeRootDescriptorTable(4, gpu(e, outSlot));
    c->Dispatch((ts.OW + 7) / 8, (ts.OH + 7) / 8, 1);
  }
}

/** Re-runs only kComposite at a new interpolation time alpha (e.g. 0.50, 0.75 for 4x), reusing flow/mask. */
uint64_t FgEngine::submitCompositeOnly(int slot, int parity, float alpha, int pair, int ringIdx, int setIdx) {
  int aIdx = slot & 3;
  ID3D12CommandQueue* cq = compQ ? compQ.Get() : q.Get();
  Fence* cf = compFence ? compFence.get() : fence.get();
  if (compFenceVal[aIdx] > 0 && !cf->done(compFenceVal[aIdx])) cf->wait(compFenceVal[aIdx]);
  CK(compAlloc[aIdx]->Reset());
  CK(compCl->Reset(compAlloc[aIdx].Get(), nullptr));
  const int effSet = (setIdx >= 0) ? setIdx : curSet;
  ID3D12DescriptorHeap* hs[] = {texSets.at(effSet).heap.Get()};
  compCl->SetDescriptorHeaps(1, hs);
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

/** Records and submits one frame (slot s); ingest=false keeps img0/img1 as uploaded (verification). */
double FgEngine::submitFrame(int s, int parity, bool ingest, double* nnCpuMs, bool preIngest, float alpha,
                             bool doComposite, int pair, int ringIdx) {
  for (int k = 0; k < 2; k++) CK(alloc[s][k]->Reset());
  CK(cl[0]->Reset(alloc[s][0].Get(), nullptr));
  auto c = cl[0].Get();
  ID3D12DescriptorHeap* hs[] = {heap.Get()};
  c->SetDescriptorHeaps(1, hs);
  dirty.clear();
  UINT q0 = s * 8;
  externalBarriers(c, true, pair, ringIdx, doComposite);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);
  if (preIngest) recordPreIngest(c);  // counted as part of the ingest stage
  if (ingest) recordIngest(c, parity, true, pair, ringIdx);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
  recordSteps(c, 0, nnA - 1, pair);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);
  if (externalNN) {
    fullBarrier(c);
    CK(c->Close());
    ID3D12CommandList* l[] = {c};
    q->ExecuteCommandLists(1, l);
    int64_t t = qpcNow();
    runExternalNN();
    if (nnCpuMs) *nnCpuMs = (qpcNow() - t) * 1e3 / qpcFreq();
    CK(cl[1]->Reset(alloc[s][1].Get(), nullptr));
    c = cl[1].Get();
    c->SetDescriptorHeaps(1, hs);
    fullBarrier(c);
  } else {
    recordSteps(c, nnA, nnB, pair);
  }
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);
  recordSteps(c, nnB + 1, 1 << 30, pair);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 4);
  if (doComposite) recordComposite(c, parity, alpha, pair, ringIdx);
  c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0 + 5);
  externalBarriers(c, false, pair, ringIdx, doComposite);
  c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q0, 6, tsRb.Get(), (UINT64)s * 64);
  CK(c->Close());
  ID3D12CommandList* l[] = {c};
  q->ExecuteCommandLists(1, l);
  return (double)fence->signal(q.Get());
}
void FgEngine::readTimes(int s, uint64_t* ts) {
  D3D12_RANGE r{(SIZE_T)s * 64, (SIZE_T)s * 64 + 48};
  uint8_t* p;
  CK(tsRb->Map(0, &r, (void**)&p));
  memcpy(ts, p + s * 64, 48);
  D3D12_RANGE w{0, 0};
  tsRb->Unmap(0, &w);
}

}  // namespace af
