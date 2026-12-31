// The pose flight recorder (af_pose_trace.h) through the driver's real Present path, without a headset (2026-12-30).
// A stand-in for vrcompositor + the app shows a textured sphere while the head turns; a stand-in for VD paces the
// Presents. In the second half of the run the pictures are one frame older than the poses handed over with them. Then
// the dashboard "opens" and the recording is written to <dir>\pose_trace. tools/pose_trace.py must tell the halves apart.
//
//   af_pose_trace_test <dir> [--sec 12] [--fg] [--sr] [--good] [--off] [--opens N]   --fg: with the network, --sr: and SR (run from the
//   repository root), --good: no late pictures at all
//   --opens N: the dashboard opens N times during the run, pred is that of late frames before the second one; that
//   recording must survive the limit of files per start
// "python tools/pose_trace.py <file> --fault out1|out2|idx|late" breaks the output side of a recording the same way.
#include "../af_proxy_driver.cpp"

#include <timeapi.h>

#include <random>

using Microsoft::WRL::ComPtr;

namespace {
constexpr double kV = 1000.0 / 90.0;
constexpr UINT kSize = 512;
constexpr float kTan = 1.2f;

void hr(HRESULT r, const char* what) {
  if (FAILED(r)) {
    fprintf(stderr, "failed: %s 0x%08lx\n", what, (unsigned long)r);
    exit(2);
  }
}
void sleepUntil(double t) {
  while (t - qpcMsNow() > 1.5) Sleep(1);
  while (qpcMsNow() < t) YieldProcessor();
}
void makeDevice(ComPtr<ID3D11Device>& d, ComPtr<ID3D11DeviceContext>& c) {
  ComPtr<IDXGIFactory6> f;
  ComPtr<IDXGIAdapter1> a;
  hr(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "dxgi");
  hr(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)), "adapter");
  const D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
  hr(D3D11CreateDevice(a.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &d, nullptr, &c), "device");
}
ComPtr<ID3D11Texture2D> makeShared(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, UINT bind, UINT misc, HANDLE& out) {
  D3D11_TEXTURE2D_DESC td{w, h, 1, 1, fmt, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0, misc};
  ComPtr<ID3D11Texture2D> t;
  ComPtr<IDXGIResource> r;
  hr(dev->CreateTexture2D(&td, nullptr, &t), "shared texture");
  hr(t.As(&r), "resource");
  hr(r->GetSharedHandle(&out), "shared handle");
  return t;
}

struct FakeVd : IVRDriverDirectModeComponent {
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  std::unordered_map<SharedTextureHandle_t, ComPtr<ID3D11Texture2D>> tex;
  uint32_t next = 0;
  double base = qpcMsNow(), taken = 0.0;
  double vsyncAfter(double t) const { return base + (std::floor((t - base) / kV) + 1.0) * kV; }
  void CreateSwapTextureSet(uint32_t, const SwapTextureSetDesc_t* d, SwapTextureSet_t* o) override {
    for (int i = 0; i < 3; i++) {
      HANDLE h = nullptr;
      auto t = makeShared(dev.Get(), d->nWidth, d->nHeight, (DXGI_FORMAT)d->nFormat,
                          D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, D3D11_RESOURCE_MISC_SHARED, h);
      o->rSharedTextureHandles[i] = (SharedTextureHandle_t)h;
      tex[(SharedTextureHandle_t)h] = t;
    }
    o->unTextureFlags = 0;
  }
  void GetNextSwapTextureSetIndex(SharedTextureHandle_t[2], uint32_t (*idx)[2]) override { (*idx)[0] = (*idx)[1] = next++ % 3; }
  void Present(SharedTextureHandle_t) override {
    if (taken > qpcMsNow()) sleepUntil(taken);
    taken = vsyncAfter(qpcMsNow());
  }
  void PostPresent(const Throttling_t*) override { sleepUntil(vsyncAfter(qpcMsNow())); }
  void GetFrameTiming(DriverDirectMode_FrameTiming*) override {}
};
struct FakeDisplay : IVRDisplayComponent {
  void GetWindowBounds(int32_t*, int32_t*, uint32_t*, uint32_t*) override {}
  bool IsDisplayOnDesktop() override { return false; }
  bool IsDisplayRealDisplay() override { return false; }
  void GetRecommendedRenderTargetSize(uint32_t* w, uint32_t* h) override { *w = *h = kSize; }
  void GetEyeOutputViewport(EVREye, uint32_t*, uint32_t*, uint32_t*, uint32_t*) override {}
  void GetProjectionRaw(EVREye, float* l, float* r, float* t, float* b) override { *l = *t = -kTan, *r = *b = kTan; }
  DistortionCoordinates_t ComputeDistortion(EVREye, float, float) override { return {}; }
  bool ComputeInverseDistortion(HmdVector2_t*, EVREye, uint32_t, float, float) override { return false; }
};
struct M3 {
  float m[3][3];
};
M3 headAt(double tMs) {  // a turn that keeps changing its speed, as a head does
  const double s = tMs * 0.001;
  const float y = (float)(0.6 * std::sin(2.1 * s) + 0.12 * std::sin(7.0 * s)), p = (float)(0.2 * std::sin(3.3 * s));
  const float cy = cosf(y), sy = sinf(y), cp = cosf(p), sp = sinf(p);
  return {{{cy, sy * sp, sy * cp}, {0, cp, -sp}, {-sy, cy * sp, cy * cp}}};
}

double g_t0 = 0.0;
/** Only the tracked pose: the head now, while the layers carry the head kLead ms later. */
constexpr double kLead = 25.0;
struct FakeHost : IVRServerDriverHost {
  bool TrackedDeviceAdded(const char*, ETrackedDeviceClass, ITrackedDeviceServerDriver*) override { return true; }
  void TrackedDevicePoseUpdated(uint32_t, const DriverPose_t&, uint32_t) override {}
  void VsyncEvent(double) override {}
  void VendorSpecificEvent(uint32_t, EVREventType, const VREvent_Data_t&, double) override {}
  bool IsExiting() override { return false; }
  bool PollNextEvent(VREvent_t*, uint32_t) override { return false; }
  void GetRawTrackedDevicePoses(float, TrackedDevicePose_t* p, uint32_t) override {
    const M3 h = headAt(qpcMsNow() - g_t0);
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) p->mDeviceToAbsoluteTracking.m[i][j] = h.m[i][j];
    p->bPoseIsValid = true;
  }
  void RequestRestart(const char*, const char*, const char*, const char*) override {}
  uint32_t GetFrameTimings(Compositor_FrameTiming*, uint32_t) override { return 0; }
  void SetDisplayEyeToHead(uint32_t, const HmdMatrix34_t&, const HmdMatrix34_t&) override {}
  void SetDisplayProjectionRaw(uint32_t, const HmdRect2_t&, const HmdRect2_t&) override {}
  void SetRecommendedRenderTargetSize(uint32_t, uint32_t, uint32_t) override {}
};
/** Only the refresh rate. */
struct FakeProps : IVRProperties {
  ETrackedPropertyError ReadPropertyBatch(PropertyContainerHandle_t, PropertyRead_t* b, uint32_t n) override {
    for (uint32_t i = 0; i < n; i++) {
      b[i].unRequiredBufferSize = 0;
      b[i].eError = TrackedProp_UnknownProperty;
      if (b[i].prop == Prop_DisplayFrequency_Float && b[i].unBufferSize >= sizeof(float)) {
        *(float*)b[i].pvBuffer = 90.0f;
        b[i].unTag = k_unFloatPropertyTag;
        b[i].unRequiredBufferSize = sizeof(float);
        b[i].eError = TrackedProp_Success;
      }
    }
    return TrackedProp_Success;
  }
  ETrackedPropertyError WritePropertyBatch(PropertyContainerHandle_t, PropertyWrite_t*, uint32_t) override { return TrackedProp_Success; }
  const char* GetPropErrorNameFromEnum(ETrackedPropertyError) override { return ""; }
  PropertyContainerHandle_t TrackedDeviceToPropertyContainer(TrackedDeviceIndex_t) override { return 1; }
};
struct FakeContext : IVRDriverContext {
  FakeHost host;
  FakeProps props;
  void* GetGenericInterface(const char* v, EVRInitError* e) override {
    if (e) *e = VRInitError_None;
    if (std::strcmp(v, IVRServerDriverHost_Version) == 0) return &host;
    if (std::strcmp(v, IVRProperties_Version) == 0) return &props;
    if (e) *e = VRInitError_Init_InterfaceNotFound;
    return nullptr;
  }
  DriverHandle_t GetDriverHandle() override { return 1; }
};

struct World {
  static constexpr int W = 1024, H = 512;
  std::vector<uint8_t> px = std::vector<uint8_t>((size_t)W * H);
  World() {
    std::mt19937 g(5);
    std::vector<float> f((size_t)W * H, 0.0f);
    for (int cell : {64, 32, 16}) {
      const int cw = W / cell, ch = H / cell + 2;
      std::vector<float> n((size_t)cw * ch);
      for (auto& x : n) x = (float)(g() % 1000) / 1000.0f;
      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
          const float fx = (float)x / cell, fy = (float)y / cell;
          const int ix = (int)fx, iy = (int)fy;
          const float ax = fx - ix, ay = fy - iy;
          auto at = [&](int i, int j) { return n[(size_t)j * cw + i % cw]; };
          f[(size_t)y * W + x] += ((at(ix, iy) * (1 - ax) + at(ix + 1, iy) * ax) * (1 - ay) +
                                   (at(ix, iy + 1) * (1 - ax) + at(ix + 1, iy + 1) * ax) * ay) / 3.0f;
        }
    }
    for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t)(255.0f * f[i]);
  }
  void draw(const M3& r, std::vector<uint32_t>& out) const {
    for (UINT y = 0; y < kSize; y++)
      for (UINT x = 0; x < kSize; x++) {
        const float dx = -kTan + (x + 0.5f) / kSize * 2 * kTan, dy = kTan - (y + 0.5f) / kSize * 2 * kTan, dz = -1.0f;
        const float wx = r.m[0][0] * dx + r.m[0][1] * dy + r.m[0][2] * dz, wy = r.m[1][0] * dx + r.m[1][1] * dy + r.m[1][2] * dz,
                    wz = r.m[2][0] * dx + r.m[2][1] * dy + r.m[2][2] * dz;
        const int u = (int)((atan2f(wx, -wz) / 6.2831853f + 0.5f) * W) & (W - 1);
        const int v = std::clamp((int)((0.5f - atan2f(wy, sqrtf(wx * wx + wz * wz)) / 3.1415927f) * H), 0, H - 1);
        out[(size_t)y * kSize + x] = 0xff000000u | px[(size_t)v * W + u] * 0x010101u;
      }
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "af_pose_trace_test <dir> [--sec 12] [--fg] [--sr] [--good] [--off] [--opens N]\n");
    return 2;
  }
  double sec = 12.0;
  int opens = 1;
  bool fg = false, sr = false, good = false, off = false;
  for (int i = 2; i < argc; i++) {
    if (std::string(argv[i]) == "--sec" && i + 1 < argc) sec = atof(argv[++i]);
    else if (std::string(argv[i]) == "--opens" && i + 1 < argc) opens = atoi(argv[++i]);
    else if (std::string(argv[i]) == "--fg") fg = true;
    else if (std::string(argv[i]) == "--sr") sr = true;
    else if (std::string(argv[i]) == "--good") good = true;
    else if (std::string(argv[i]) == "--off") off = true;
  }
  timeBeginPeriod(1);
  auto& ipc = af::IpcHub::instance();
  ipc.setEcho(true);
  af::DriverConfig cfg;
  cfg.mode = fg ? "fg" : "double_blend";
  cfg.captureDir = "models\\captures";
  cfg.poseTrace = !off;
  cfg.srEnabled = sr;
  ipc.setConfigForTest(cfg, argv[1]);
  static FakeContext vrctx;
  VRDriverContext() = &vrctx;
  static FakeDisplay disp;
  g_realDisplay = &disp;

  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  const DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)fmt, 1};
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2];
  ComPtr<ID3D11Texture2D> eyeTex[2];
  for (int e = 0; e < 2; e++) {
    proxy->CreateSwapTextureSet(4242, &sd, &eye[e]);
    hr(dev->OpenSharedResource((HANDLE)(uintptr_t)eye[e].rSharedTextureHandles[0], IID_PPV_ARGS(&eyeTex[e])), "eye texture");
  }
  HANDLE hSync = nullptr;
  auto sync = makeShared(dev.Get(), 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> km;
  hr(sync.As(&km), "sync mutex");

  World world;
  std::vector<uint32_t> px((size_t)kSize * kSize);
  const double t0 = qpcMsNow();
  g_t0 = t0;
  double prevT = 0.0;
  int frames = 0;
  double drawMs = 0.0;
  int part = 0;
  for (;; frames++) {
    const double t = qpcMsNow() - t0 + drawMs + kLead;  // the head when the frame is handed over + kLead
    if (t > sec * 1000.0) break;
    if (const int p = (int)(t * opens / (sec * 1000.0)); p != part) {
      part = p;
      for (bool open : {true, false}) {
        cfg.dashboardVisible = open;
        ipc.setConfigForTest(cfg, argv[1]);
        proxy->Present((SharedTextureHandle_t)hSync);
        proxy->PostPresent(nullptr);
      }
    }
    const M3 head = headAt(t);
    const bool stale = !good && t > sec * 500.0;
    world.draw(headAt(stale ? prevT : t), px);
    prevT = t;
    drawMs = qpcMsNow() - t0 - (t - drawMs - kLead);
    hr(km->AcquireSync(0, 100), "sync");
    for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, px.data(), kSize * 4, 0);
    km->ReleaseSync(0);
    ctx->Flush();
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[i][j] = head.m[i][j];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = opens > 1 && part == 1 ? 0.006f : 0.025f;
    }
    proxy->SubmitLayer(l);
    proxy->Present((SharedTextureHandle_t)hSync);
    proxy->PostPresent(nullptr);
    Sleep(8);  // the app stays below the refresh rate: every Present is doubled
  }
  cfg.dashboardVisible = true;
  ipc.setConfigForTest(cfg, argv[1]);
  proxy->Present((SharedTextureHandle_t)hSync);
  proxy->PostPresent(nullptr);
  printf(good ? "%d frames, all good\n" : "%d frames, the pictures one frame late from %.1f s on\n", frames, sec / 2);
  proxy.reset();  // waits for the writer
  return 0;
}
