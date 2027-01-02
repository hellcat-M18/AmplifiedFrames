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
//
//   af_pose_trace_test <dir> --toggle [--sec 30] [--fg] [--size 1024] [--scale 1.0] [--load N] [--slow] [--matrix]
//   (2026-12-31, a user report: black squares when SR is turned on, often after on-off-on): SR goes on and off at changing
//   intervals; the stand-in for VD reads every picture it is handed, as VD does (behind the sync texture), and counts the
//   frames with pixels far darker than anything in the scene. --scale: the eye size with SR on (Render Scale),
//   --load N: another device keeps the GPU busy, --slow: seconds between the switches instead of fractions of one,
//   --matrix: as chosen in the GUI (used only if gpu_check.json has it verified; AF_SR_PATH forces a path)
//
//   af_pose_trace_test <dir> --queue [--sec 20] [--fg] [--sr] [--off]
//   (2026-12-31, the pose mismatch): SteamVR modelled as in the recording of it. The app draws every frame into one
//   texture; a stall (stall_test_s) leaves one frame waiting, whose picture is then the next frame's; a frame that costs no
//   time uses up the lead. Every stretch of wrong pairs must end after a few frames. --off: without the drain, to see that
//   the model does stay in that state. The rules of QueueDrain are checked first, on their own.
//
//   af_pose_trace_test <dir> --policy [times.txt]
//   (2027-01-02): when FG goes on and off and the refresh rate it goes by (af_fg_policy.h), on made-up sessions: hitches,
//   the headset dropping from 90 to 72 Hz on a low battery, slow apps. No GPU. With a file (seq, Present ms, flags, rdy ms
//   per line, from a recording): the rate found in it, and which of its switches to on the rule would still make.
//
//   af_pose_trace_test <dir> --timing: what SteamVR hears of VD's frame timing (the prediction must pass)
//   --opens N --extra 3: the same recordings with VD asking for 3 extra predicted frames
//   af_pose_trace_test <dir> --edge [--sec 8] [--fg] [--nosr] [--ham 0|1|2] [--size 1024] [--turn 1.0] [--walk 0] [--ms 22.2] [--busy] [--nofill] [--draws]
//   (2026-12-31, a user report: the edge of the view flickers, mixed with black, when the head is shaken): the app leaves
//   the hidden area black (an oval, off the middle, about a tenth of the picture). Every picture handed to VD is compared
//   with the scene at the pose it is handed over with, in the visible part. --ham: the mesh the headset offers (0 none,
//   1 as the app draws it, 2 upside down), --turn: how fast the head moves, --walk: m/s forwards and back, in a room
//   of 2 m radius, --ms: the time between the app's frames. The scene is never below 100: "black mixed in" is below 90 (160 with --busy).
//   --nofill: without the hidden area filled, --draws: an app that draws there too (nothing may be filled then)
//   af_pose_trace_test <dir> --fillbench [--size 2688]: the GPU time of filling it
//   --busy: a scene of sharp blocks, 180 .. 220. Without it FG's static rule takes most of the picture and hides what the NN does
//
//   af_pose_trace_test <dir> --home [--sec 16] [--fg] [--size 1024]
//   (2027-01-01, a user report: the dashboard stops working): SteamVR's own pictures (the dashboard, its home) come in turns
//   with the app's, SR on. They must reach VD as they are, without SR's GPU time, and SR must be there for the app at once.
//   --size: the recommended eye size; the app draws at 0.87 of it, SteamVR at 1.33 of it, as in the report
//
//   af_pose_trace_test <dir> --good --overlay [--fg] [--sec 24]
//   (2027-01-01, overlays shake with FG on even when nothing moves): SteamVR's layer 1 with windows that stand still in the
//   world, drawn at a head pose of its own (12 ms less ahead than the app's, +-0.05 deg of noise). The head is nearly still
//   in the first half. The dashboard opens and closes a third into the run, so the pose test runs too.
//   tools/pose_trace.py must find: content with its own pose, off by the noise against the app's
//
//   af_pose_trace_test <dir> --merge [--fg] [--sr] [--size 1024]
//   (2027-01-02, overlays shake along with the head): frames that go out twice must come with one layer and the overlays in
//   both pictures, the right colour (translucent ones too) and in the right place, for both eyes, with other sizes, flipped
//   and cropped bounds; frames that go out once keep the overlays as a layer
//   af_pose_trace_test <dir> --mergebench [--size 2688]: the GPU time of it
#include "../af_proxy_driver.cpp"

#include <timeapi.h>

#include <atomic>
#include <random>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace {
constexpr double kV = 1000.0 / 90.0;
UINT kSize = 512;
// the view: uneven like Quest 3's left eye (2026-12-31: on an even one mixed-up edges do not show)
constexpr float kLeft = 1.376f, kRight = 0.839f, kUp = 0.966f, kDown = 1.428f;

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
  // --toggle: what is handed over is read back and looked at a few frames later
  struct Shot {
    ComPtr<ID3D11Texture2D> tex;
    UINT w = 0, h = 0;
    double t = 0.0;
    bool used = false;
    HmdMatrix34_t pose{};
    VRTextureBounds_t bounds{};
    int eye = 0;
    size_t layers = 0;
    int out = 0;  // --edge: 1 = the app frame's first picture (generated with --fg), 2 = the second
  };
  int outOfFrame = 0;
  bool check = false;
  Shot shot[8];
  int shotIdx = 0;
  int onlyEye = 0;
  bool bothEyes = false;  // --merge: every other pair of pictures is the right eye's
  SharedTextureHandle_t layer = 0, layerEye[2] = {};
  VRTextureBounds_t layerBounds[2] = {};
  size_t layerCount = 0;
  std::unordered_map<SharedTextureHandle_t, ComPtr<ID3D11Texture2D>> syncs, eyes;
  std::function<void(const Shot&, const uint8_t*, UINT pitch)> onShot;
  uint32_t syncMissed = 0;
  HmdMatrix34_t layerPose{};
  std::vector<HmdMatrix34_t> layers;  // the poses of this Present's layers
  std::function<void(const std::vector<HmdMatrix34_t>&)> onLayers;
  void SubmitLayer(const SubmitLayerPerEye_t (&eye)[2]) override {
    if (layers.empty()) {
      layer = eye[0].hTexture, layerPose = eye[0].mHmdPose;
      for (int e = 0; e < 2; e++) layerEye[e] = eye[e].hTexture, layerBounds[e] = eye[e].bounds;
    }
    layers.push_back(eye[0].mHmdPose);
  }
  void look(Shot& s) {
    if (!s.used) return;
    s.used = false;
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(s.tex.Get(), 0, D3D11_MAP_READ, 0, &m))) return;
    onShot(s, (const uint8_t*)m.pData, m.RowPitch);
    ctx->Unmap(s.tex.Get(), 0);
  }
  void take(SharedTextureHandle_t sync) {
    auto open = [&](auto& map, SharedTextureHandle_t h) -> ID3D11Texture2D* {
      auto& t = map[h];
      if (!t && FAILED(dev->OpenSharedResource((HANDLE)(uintptr_t)h, IID_PPV_ARGS(&t)))) return nullptr;
      return t.Get();
    };
    const int eye = bothEyes ? shotIdx >> 1 & 1 : onlyEye;
    const SharedTextureHandle_t layer = layerEye[eye];
    auto it = tex.find(layer);
    ID3D11Texture2D* src = it != tex.end() ? it->second.Get() : layer ? open(eyes, layer) : nullptr;
    ID3D11Texture2D* st = sync ? open(syncs, sync) : nullptr;
    if (!src || !st) return;
    ComPtr<IDXGIKeyedMutex> km;
    hr(st->QueryInterface(IID_PPV_ARGS(&km)), "vd sync mutex");
    Shot& s = shot[shotIdx++ % 8];
    look(s);
    D3D11_TEXTURE2D_DESC td{};
    src->GetDesc(&td);
    if (!s.tex || s.w != td.Width || s.h != td.Height) {
      D3D11_TEXTURE2D_DESC sd{td.Width, td.Height, 1, 1, td.Format, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
      s.tex.Reset();
      hr(dev->CreateTexture2D(&sd, nullptr, &s.tex), "staging");
      s.w = td.Width, s.h = td.Height;
    }
    if (km->AcquireSync(0, 100) != S_OK) {
      syncMissed++;
      return;
    }
    ctx->CopyResource(s.tex.Get(), src);
    km->ReleaseSync(0);
    ctx->Flush();
    s.t = qpcMsNow();
    s.pose = layerPose;
    s.bounds = layerBounds[eye];
    s.eye = eye;
    s.layers = layerCount;
    s.out = outOfFrame;
    s.used = true;
  }
  void Present(SharedTextureHandle_t sync) override {
    outOfFrame++;
    if (onLayers) onLayers(layers);
    layerCount = layers.size();
    layers.clear();
    if (check) take(sync);
    if (taken > qpcMsNow()) sleepUntil(taken);
    taken = vsyncAfter(qpcMsNow());
  }
  void PostPresent(const Throttling_t*) override { sleepUntil(vsyncAfter(qpcMsNow())); }
  uint32_t extra = 0;  // frames to predict on top, as VD asks for them
  void GetFrameTiming(DriverDirectMode_FrameTiming* t) override {
    t->m_nNumFramePresents = 2, t->m_nNumMisPresented = 1, t->m_nNumDroppedFrames = 1;
    t->m_nReprojectionFlags = VRCompositor_ReprojectionAsync | VRCompositor_ReprojectionMotion | 0x100u | extra << 4;
  }
};
bool g_right = false;
struct FakeDisplay : IVRDisplayComponent {
  void GetWindowBounds(int32_t*, int32_t*, uint32_t*, uint32_t*) override {}
  bool IsDisplayOnDesktop() override { return false; }
  bool IsDisplayRealDisplay() override { return false; }
  void GetRecommendedRenderTargetSize(uint32_t* w, uint32_t* h) override { *w = *h = kSize; }
  void GetEyeOutputViewport(EVREye, uint32_t*, uint32_t*, uint32_t*, uint32_t*) override {}
  void GetProjectionRaw(EVREye eye, float* l, float* r, float* t, float* b) override {
    const bool other = g_right && eye == Eye_Left;  // --right: the eye not looked at sees more to the other side
    *l = other ? -0.7f * kRight : -kLeft, *r = other ? 1.3f * kLeft : kRight, *t = -kDown, *b = kUp;  // OpenVR's names are backwards: bottom is the upper edge
  }
  DistortionCoordinates_t ComputeDistortion(EVREye, float, float) override { return {}; }
  bool ComputeInverseDistortion(HmdVector2_t*, EVREye, uint32_t, float, float) override { return false; }
};
struct M3 {
  float m[3][3];
};
double g_headScale = 1.0;
M3 headAt(double tMs, double addYaw = 0.0, double addPitch = 0.0) {  // a turn that keeps changing its speed, as a head does
  const double s = tMs * 0.001;
  const float y = (float)(g_headScale * (0.6 * std::sin(2.1 * s) + 0.12 * std::sin(7.0 * s)) + addYaw),
              p = (float)(g_headScale * 0.2 * std::sin(3.3 * s) + addPitch);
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
// --edge: the hidden area, everything outside this oval (0..1, v down)
constexpr float kHamX = 0.5f, kHamY = 0.47f, kHamRx = 0.515f, kHamRy = 0.55f;
int g_ham = 0;
bool g_busy = false, g_draws = false;
bool hiddenAt(float u, float v) {
  const float a = (u - kHamX) / kHamRx, b = (v - kHamY) / kHamRy;
  return a * a + b * b > 1.0f;
}
std::vector<HmdVector2_t> hiddenMesh() {  // a ring of triangles from the oval outwards
  std::vector<HmdVector2_t> t;
  const int n = 96;
  for (int i = 0; i < n; i++) {
    auto at = [&](int k, float r) {
      const float a = 6.2831853f * (float)k / n;
      const float v = kHamY + kHamRy * r * sinf(a);
      return HmdVector2_t{{kHamX + kHamRx * r * cosf(a), g_ham == 2 ? 1.0f - v : v}};
    };
    for (const auto& q : {at(i, 1.0f), at(i, 2.0f), at(i + 1, 1.0f), at(i + 1, 1.0f), at(i, 2.0f), at(i + 1, 2.0f)}) t.push_back(q);
  }
  return t;
}
/** The refresh rate, and with --ham the hidden area. */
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
      if (g_ham && (b[i].prop == Prop_DisplayHiddenArea_Binary_Start || b[i].prop == Prop_DisplayHiddenArea_Binary_Start + 1)) {
        static const auto mesh = hiddenMesh();
        const uint32_t bytes = (uint32_t)(mesh.size() * sizeof mesh[0]);
        b[i].unTag = k_unHiddenAreaPropertyTag;
        b[i].unRequiredBufferSize = bytes;
        b[i].eError = b[i].unBufferSize >= bytes ? TrackedProp_Success : TrackedProp_BufferTooSmall;
        if (b[i].unBufferSize >= bytes) std::memcpy(b[i].pvBuffer, mesh.data(), bytes);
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
  /** radius > 0: seen from z (m, along -Z) inside a sphere of that radius */
  void draw(const M3& r, std::vector<uint32_t>& out, float z = 0.0f, float radius = 0.0f) const {
    for (UINT y = 0; y < kSize; y++)
      for (UINT x = 0; x < kSize; x++) {
        const float dx = -kLeft + (x + 0.5f) / kSize * (kLeft + kRight), dy = kUp - (y + 0.5f) / kSize * (kUp + kDown), dz = -1.0f;
        float wx = r.m[0][0] * dx + r.m[0][1] * dy + r.m[0][2] * dz, wy = r.m[1][0] * dx + r.m[1][1] * dy + r.m[1][2] * dz,
                    wz = r.m[2][0] * dx + r.m[2][1] * dy + r.m[2][2] * dz;
        if (radius > 0.0f) {
          const float a = wx * wx + wy * wy + wz * wz, b = wz * z, k = (-b + sqrtf(b * b + a * (radius * radius - z * z))) / a;
          wx *= k, wy *= k, wz = z + wz * k;
        }
        const int u = (int)((atan2f(wx, -wz) / 6.2831853f + 0.5f) * W) & (W - 1);
        const int v = std::clamp((int)((0.5f - atan2f(wy, sqrtf(wx * wx + wz * wz)) / 3.1415927f) * H), 0, H - 1);
        out[(size_t)y * kSize + x] = 0xff000000u | px[(size_t)v * W + u] * 0x010101u;
      }
  }
};

/** --load: another device drawing over and over, so that our work has to share the GPU. */
struct Load {
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  explicit Load(int n) {
    for (int i = 0; i < n; i++)
      th.emplace_back([this] {
        ComPtr<ID3D11Device> d;
        ComPtr<ID3D11DeviceContext> c;
        makeDevice(d, c);
        D3D11_TEXTURE2D_DESC td{4096, 4096, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET, 0, 0};
        ComPtr<ID3D11Texture2D> a, b;
        ComPtr<ID3D11Query> q;
        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        hr(d->CreateTexture2D(&td, nullptr, &a), "load");
        hr(d->CreateTexture2D(&td, nullptr, &b), "load");
        hr(d->CreateQuery(&qd, &q), "load");
        while (!stop) {
          for (int k = 0; k < 12; k++) c->CopyResource(k & 1 ? a.Get() : b.Get(), k & 1 ? b.Get() : a.Get());
          c->End(q.Get());
          c->Flush();
          while (c->GetData(q.Get(), nullptr, 0, 0) == S_FALSE) Sleep(0);
        }
      });
  }
  ~Load() {
    stop = true;
    for (auto& t : th) t.join();
  }
};

/** 0 in the middle, 1 on the circle that touches the picture's edges. */
float fromCentre(UINT x, UINT y, UINT w, UINT h) {
  const float dx = (x + 0.5f) / w * 2.0f - 1.0f, dy = (y + 0.5f) / h * 2.0f - 1.0f;
  return sqrtf(dx * dx + dy * dy);
}

int runToggle(const char* dir, double sec, bool fg, float scale, int load, bool slow, af::DriverConfig cfg, bool flipOnce) {
  auto& ipc = af::IpcHub::instance();
  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  const UINT full = kSize, scaled = (UINT)(kSize * scale) & ~3u;
  // the scene: [0] at the full size, [1] at the size with SR on. 100 .. 220, nothing darker
  constexpr int kPics = 24;
  World world;
  for (auto& v : world.px) v = (uint8_t)(100 + v * 120 / 255);
  std::vector<uint32_t> pics[2][kPics];
  M3 heads[kPics];
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2][2];
  ComPtr<ID3D11Texture2D> eyeTex[2][2];
  for (int k = 0; k < (scale < 1.0f ? 2 : 1); k++) {
    kSize = k ? scaled : full;
    for (int i = 0; i < kPics; i++) {
      heads[i] = headAt(i * 22.0);
      pics[k][i].resize((size_t)kSize * kSize);
      world.draw(heads[i], pics[k][i]);
      // black outside the lens circle, as in a headset: a read at a broken coordinate often ends up in a corner
      for (UINT y = 0; y < kSize; y++)
        for (UINT x = 0; x < kSize; x++)
          if (fromCentre(x, y, kSize, kSize) > 1.0f) pics[k][i][(size_t)y * kSize + x] = 0xff000000u;
    }
    IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
    for (int e = 0; e < 2; e++) {
      proxy->CreateSwapTextureSet(4242, &sd, &eye[k][e]);
      hr(dev->OpenSharedResource((HANDLE)(uintptr_t)eye[k][e].rSharedTextureHandles[0], IID_PPV_ARGS(&eyeTex[k][e])), "eye texture");
    }
  }
  kSize = full;
  HANDLE hSync = nullptr;
  auto sync = makeShared(dev.Get(), 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> km;
  hr(sync.As(&km), "sync mutex");

  double lastSwitch = 0.0, badMsAfter = 0.0;
  uint32_t shots = 0, bad = 0, saved = 0, switches = 0, srShots = 0, srRan = 0;
  vd.check = true;
  vd.onShot = [&](const FakeVd::Shot& s, const uint8_t* px, UINT pitch) {
    shots++;
    uint32_t dark = 0;
    for (UINT y = 0; y < s.h; y++)
      for (UINT x = 0; x < s.w; x++) dark += px[(size_t)y * pitch + x * 4 + 1] < 60 && fromCentre(x, y, s.w, s.h) < 0.85f;
    if (!dark) return;
    bad++;
    badMsAfter = std::max(badMsAfter, s.t - lastSwitch);
    if (saved < 12) {
      char name[260];
      snprintf(name, sizeof name, "%s\\dark_%02u_%ux%u.pgm", dir, saved++, s.w, s.h);
      if (FILE* f = nullptr; fopen_s(&f, name, "wb") == 0 && f) {
        fprintf(f, "P5\n%u %u\n255\n", s.w, s.h);
        for (UINT y = 0; y < s.h; y++)
          for (UINT x = 0; x < s.w; x++) fputc(px[(size_t)y * pitch + x * 4 + 1], f);
        fclose(f);
      }
      printf("DARK %u px of %ux%u, %.0f ms after switch %u (%s)\n", dark, s.w, s.h, s.t - lastSwitch, switches, name);
    }
  };
  std::unique_ptr<Load> busy;
  if (load) busy = std::make_unique<Load>(load);
  std::mt19937 rnd(7);
  const double t0 = qpcMsNow();
  g_t0 = t0;
  double nextSwitch = t0 + 4000.0;  // the engines load first
  int frames = 0;
  for (; qpcMsNow() - t0 < sec * 1000.0; frames++) {
    if (qpcMsNow() >= nextSwitch) {
      if (flipOnce && rnd() % 2) cfg.srOnce = !cfg.srOnce;
      else cfg.srEnabled = !cfg.srEnabled;
      cfg.jitterPx = cfg.srEnabled ? 1.0f : 0.0f;
      ipc.setConfigForTest(cfg, dir);
      lastSwitch = qpcMsNow();
      switches++;
      nextSwitch = lastSwitch + (slow ? 1500.0 + rnd() % 3000 : 20.0 + (rnd() % 4 ? rnd() % 400 : rnd() % 2500));
    }
    const int k = cfg.srEnabled && scale < 1.0f ? 1 : 0;
    const UINT w = k ? scaled : full;
    const int c = frames % (2 * kPics - 2), i = c < kPics ? c : 2 * kPics - 2 - c;
    srShots += cfg.srEnabled;
    hr(km->AcquireSync(0, 1000), "sync");
    for (auto& x : eyeTex[k]) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[k][i].data(), w * 4, 0);
    km->ReleaseSync(0);
    ctx->Flush();
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[k][e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int r = 0; r < 3; r++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[r][j] = heads[i].m[r][j];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = 0.025f;
    }
    proxy->SubmitLayer(l);
    proxy->Present((SharedTextureHandle_t)hSync);
    proxy->PostPresent(nullptr);
    srRan += cfg.srEnabled && proxy->srRanForTest();
    if (fg) Sleep(8);
  }
  for (int i = 0; i < 8; i++) vd.look(vd.shot[vd.shotIdx++ % 8]);
  printf("toggle: %d app frames (%u with SR on, SR ran in %u), %u switches, %u pictures looked at, %u dark (up to %.0f ms after a switch), %u syncs missed\n",
         frames, srShots, srRan, switches, shots, bad, badMsAfter, vd.syncMissed);
  busy.reset();
  vd.check = false;
  proxy.reset();
  const bool ok = !bad && srRan * 2 > srShots;  // without SR (no model, no shaders) there was nothing to test
  printf(ok ? "TOGGLE OK\n" : "TOGGLE FAILED\n");
  return ok ? 0 : 1;
}

int runHome(const char* dir, double sec, bool fg, af::DriverConfig cfg) {
  auto& ipc = af::IpcHub::instance();
  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  constexpr int kPics = 6;
  constexpr uint32_t kPid[2] = {4242, 4343};  // the app, SteamVR
  g_compositorPids[kPid[1]] = true;
  const UINT rec = kSize, size[2] = {(UINT)(rec * 0.87f) & ~3u, (UINT)(rec * 1.33f) & ~3u};
  World world;
  for (auto& v : world.px) v = (uint8_t)(100 + v * 120 / 255);
  std::vector<uint32_t> pics[2][kPics];
  M3 heads[kPics];
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2][2];
  ComPtr<ID3D11Texture2D> eyeTex[2][2];
  for (int k = 0; k < 2; k++) {
    kSize = size[k];
    for (int i = 0; i < kPics; i++) {
      heads[i] = headAt(i * 22.0);
      pics[k][i].resize((size_t)kSize * kSize);
      world.draw(heads[i], pics[k][i]);
    }
    IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
    for (int e = 0; e < 2; e++) {
      proxy->CreateSwapTextureSet(kPid[k], &sd, &eye[k][e]);
      hr(dev->OpenSharedResource((HANDLE)(uintptr_t)eye[k][e].rSharedTextureHandles[0], IID_PPV_ARGS(&eyeTex[k][e])), "eye texture");
    }
  }
  kSize = rec;
  HANDLE hSync = nullptr;
  auto sync = makeShared(dev.Get(), 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> km;
  hr(sync.As(&km), "sync mutex");

  uint32_t shots[2] = {}, changed = 0, dark = 0, otherSize = 0;
  vd.check = true;
  vd.onShot = [&](const FakeVd::Shot& s, const uint8_t* px, UINT pitch) {
    const int k = s.w == size[1];
    shots[k]++;
    if (!k && s.w != rec) otherSize++;
    int pic = -1;
    for (int i = 0; i < kPics; i++)
      if (std::memcmp(&s.pose.m[0][0], &heads[i].m[0][0], 3 * sizeof(float)) == 0) pic = i;
    bool diff = pic < 0, black = false;
    for (UINT y = 0; y < s.h; y += 3)
      for (UINT x = 0; x < s.w; x++) {
        const uint8_t* p = px + (size_t)y * pitch + x * 4;
        black |= p[1] < 60;
        if (k && pic >= 0) diff |= (std::memcmp(p, &pics[1][pic][(size_t)y * s.w + x], 3) != 0);
      }
    changed += k && diff;
    dark += black;
  };
  const double t0 = qpcMsNow();
  g_t0 = t0;
  uint32_t n[2] = {}, srRan[2] = {}, noSrAtStart = 0;
  std::vector<double> ms[2];
  for (int f = 0; qpcMsNow() - t0 < sec * 1000.0; f++) {
    const double t = qpcMsNow() - t0;
    const int k = t < 4000.0 || (int)((t - 4000.0) / 1500.0) % 2;  // SteamVR's home first, then in turns
    if (cfg.dashboardVisible != (k && t >= 4000.0)) {
      cfg.dashboardVisible = !cfg.dashboardVisible;
      ipc.setConfigForTest(cfg, dir);
    }
    const int i = f % kPics;
    hr(km->AcquireSync(0, 1000), "sync");
    for (auto& x : eyeTex[k]) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[k][i].data(), size[k] * 4, 0);
    km->ReleaseSync(0);
    ctx->Flush();
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[k][e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int r = 0; r < 3; r++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[r][j] = heads[i].m[r][j];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = 0.025f;
    }
    proxy->SubmitLayer(l);
    const double p0 = qpcMsNow();
    proxy->Present((SharedTextureHandle_t)hSync);
    ms[k].push_back(qpcMsNow() - p0);
    proxy->PostPresent(nullptr);
    n[k]++;
    const bool ran = proxy->srRanForTest();
    srRan[k] += ran;
    noSrAtStart += !k && !ran && !srRan[0];
    if (fg && !k) Sleep(8);
  }
  for (int i = 0; i < 8; i++) vd.look(vd.shot[vd.shotIdx++ % 8]);
  vd.check = false;
  proxy.reset();
  for (auto& v : ms) std::sort(v.begin(), v.end());
  auto mid = [](const std::vector<double>& v) { return v.empty() ? 0.0 : v[v.size() / 2]; };
  printf("home: app %u frames, SR ran in %u (%u without it at the start), Present %.2f ms | SteamVR %u frames, SR ran in %u, Present %.2f ms\n",
         n[0], srRan[0], noSrAtStart, mid(ms[0]), n[1], srRan[1], mid(ms[1]));
  printf("home: pictures looked at: app %u (%u not at the recommended size), SteamVR %u (%u changed), %u dark, %u syncs missed\n",
         shots[0], otherSize, shots[1], changed, dark, vd.syncMissed);
  const bool ok = n[0] > 20 && n[1] > 20 && shots[1] && !srRan[1] && srRan[0] * 10 > n[0] * 9 && noSrAtStart < 10 && !changed && !dark && !otherSize;
  printf(ok ? "HOME OK\n" : "HOME FAILED\n");
  return ok ? 0 : 1;
}
}  // namespace

namespace {
int runEdge(const char* dir, double sec, bool fg, float turn, float walk, double ms, af::DriverConfig cfg) {
  FakeVd vd;
  vd.onlyEye = g_right;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  constexpr int kPics = 48;
  World world;
  for (auto& v : world.px) v = (uint8_t)(100 + v * 120 / 255);
  if (g_busy) {  // blocks of 2 degrees, 180 .. 220: the soft scene above falls under FG's static rule
    std::mt19937 g(7);
    std::vector<uint8_t> b((World::W / 6 + 1) * (World::H / 6 + 1));
    for (auto& v : b) v = (uint8_t)(180 + 20 * (g() % 3));
    for (int y = 0; y < World::H; y++)
      for (int x = 0; x < World::W; x++) world.px[(size_t)y * World::W + x] = b[(size_t)(y / 6) * (World::W / 6 + 1) + x / 6];
  }
  std::vector<uint32_t> pics[kPics], full[kPics];
  M3 heads[kPics];
  float posZ[kPics];
  std::vector<uint8_t> band((size_t)kSize * kSize);  // 0 hidden, 1 the outer tenth of the visible part, 2 the rest
  for (UINT y = 0; y < kSize; y++)
    for (UINT x = 0; x < kSize; x++) {
      const float u = (x + 0.5f) / kSize, v = (y + 0.5f) / kSize, a = (u - kHamX) / kHamRx, b = (v - kHamY) / kHamRy;
      band[(size_t)y * kSize + x] = hiddenAt(u, v) ? 0 : (a * a + b * b > 0.81f || std::min({u, v, 1 - u, 1 - v}) < 0.05f) ? 1 : 2;
    }
  for (int i = 0; i < kPics; i++) {
    heads[i] = headAt(i * ms * turn);
    posZ[i] = -0.8f * sinf((float)(walk / 0.8 * (i - kPics / 2) * ms * 0.001));
    full[i].resize((size_t)kSize * kSize);
    world.draw(heads[i], full[i], posZ[i], walk > 0.0f ? 2.0f : 0.0f);
    pics[i] = full[i];
    for (size_t k = 0; k < band.size(); k++)
      if (!band[k] && !g_draws) pics[i][k] = 0xff000000u;
  }
  IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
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
  struct Sum {
    double err[3] = {}, darker[3] = {};
    uint64_t n[3] = {}, bad[3] = {}, black[3] = {};
    uint32_t shots = 0;
  } sum[3];
  uint32_t saved = 0, samples = 0;
  vd.onShot = [&](const FakeVd::Shot& s, const uint8_t* px, UINT pitch) {
    int i = 0;
    while (i < kPics && (std::memcmp(heads[i].m[0], s.pose.m[0], 12) || posZ[i] != s.pose.m[2][3])) i++;
    if (i == kPics || s.w != kSize || s.out < 1 || s.out > 2) return;
    Sum& q = sum[s.out];
    q.shots++;
    uint64_t nowBad = 0;
    for (UINT y = 0; y < s.h; y++)
      for (UINT x = 0; x < s.w; x++) {
        const size_t k = (size_t)y * kSize + x;
        const int b = band[k], d = (int)px[(size_t)y * pitch + x * 4 + 1] - (int)(full[i][k] >> 8 & 255);
        q.n[b]++, q.err[b] += std::abs(d), q.darker[b] += std::max(0, -d), q.bad[b] += d < -30;
        const bool black = px[(size_t)y * pitch + x * 4 + 1] < (g_busy ? 160 : 90);
        q.black[b] += black;
        nowBad += b && (walk > 0.0f ? black : d < -30);
      }
    const bool sample = q.shots == 60 && samples++ < 2;  // one of each, to look at
    if (sample || (nowBad * 500 > band.size() && saved < 6)) {
      char name[260];
      if (sample) snprintf(name, sizeof name, "%s\\sample_out%d.pgm", dir, s.out);
      else snprintf(name, sizeof name, "%s\\edge_%u_out%d.pgm", dir, saved++, s.out);
      if (FILE* f = nullptr; fopen_s(&f, name, "wb") == 0 && f) {
        fprintf(f, "P5\n%u %u\n255\n", s.w, s.h);
        for (UINT y = 0; y < s.h; y++)
          for (UINT x = 0; x < s.w; x++) fputc(px[(size_t)y * pitch + x * 4 + 1], f);
        fclose(f);
      }
    }
  };
  const double t0 = qpcMsNow();
  g_t0 = t0;
  double degMax = 0.0;
  for (int i = 1; i < kPics; i++) {
    double tr = 0.0;
    for (int r = 0; r < 3; r++)
      for (int j = 0; j < 3; j++) tr += heads[i].m[r][j] * heads[i - 1].m[r][j];
    degMax = std::max(degMax, std::acos(std::min(1.0, (tr - 1.0) / 2.0)) * 57.29578);
  }
  for (int frames = 0; qpcMsNow() - t0 < sec * 1000.0; frames++) {
    vd.check = qpcMsNow() - t0 > 3000.0;  // the engines load first
    if (fg && !sum[2].shots && qpcMsNow() - t0 > 7000.0) {
      printf("EDGE FAILED: no generated frame after 7 s, FG was never on\n");
      return 1;
    }
    const int c = frames % (2 * kPics - 2), i = c < kPics ? c : 2 * kPics - 2 - c;
    hr(km->AcquireSync(0, 1000), "sync");
    for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[i].data(), kSize * 4, 0);
    km->ReleaseSync(0);
    ctx->Flush();
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int r = 0; r < 3; r++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[r][j] = heads[i].m[r][j];
      l[e].mHmdPose.m[2][3] = posZ[i];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = 0.025f;
    }
    vd.outOfFrame = 0;
    proxy->SubmitLayer(l);
    proxy->Present((SharedTextureHandle_t)hSync);
    proxy->PostPresent(nullptr);
    if (fg) Sleep(14);  // 45 fps: FG is on under 75 % of 90 Hz
  }
  for (int i = 0; i < 8; i++) vd.look(vd.shot[vd.shotIdx++ % 8]);
  printf("edge: fg %d sr %d ham %d, up to %.1f deg between frames, walk %.1f m/s, %.1f ms\n", fg, cfg.srEnabled, g_ham, degMax, walk, ms);
  for (int o = 1; o < 3; o++)
    if (const Sum& q = sum[o]; q.shots)
      printf("  picture %d of a frame (%u): outer part |err| %.2f, over 30 too dark %.3f %%, black mixed in %.3f %% | the rest %.2f, %.3f %%, %.3f %% | hidden area: |err| %.1f, black %.2f %%\n", o, q.shots,
             q.err[1] / q.n[1], 100.0 * q.bad[1] / q.n[1], 100.0 * q.black[1] / q.n[1], q.err[2] / q.n[2], 100.0 * q.bad[2] / q.n[2],
             100.0 * q.black[2] / q.n[2], q.err[0] / q.n[0], 100.0 * q.black[0] / q.n[0]);
  proxy.reset();
  if (fg && !sum[2].shots) {
    printf("EDGE FAILED: no generated frame, FG was never on\n");
    return 1;
  }
  return 0;
}

/** FgPolicy alone: a headset, an app and VD's pacing, all made up. */
struct PolicyRun {
  double sec = 60, hz = 90, hz2 = 0, hz2At = 0;  // hz2: the refresh rate from hz2At s on
  double costMs = 5;                             // the app's own frame time
  double compSec = 5;                            // SteamVR's own frames first
  double hitchEvery = 0;                         // s: one frame of 40..90 ms
  bool vsync = false;                            // the app's frames start on a vsync
  double loadAt = -1;                            // s: one interval of 400 ms
  af::FgPolicy::Mode mode = af::FgPolicy::Mode::Balanced;
  double reported = 0;                           // what SteamVR says, 0 = hz
  uint32_t seed = 7;
  // results
  int ons = 0, hzEnd = 0;
  double foundAt = -1, doubled = 0, doubledLate = 0;  // s the rate was right for good; share of app frames (all / last half)
  bool onAfterLoad = false;
  double debt_ = 0;

  PolicyRun& run() {
    af::FgPolicy p;
    p.setReported(reported > 0 ? reported : hz);
    std::mt19937 rng(seed);
    std::normal_distribution<double> jit(0.0, 0.13);  // of a vsync: 1.8 ms at 72 Hz, 1.4 at 90 (recordings: 1.8, 0.3-1.3)
    std::uniform_real_distribution<double> hitch(40.0, 90.0);
    using F = af::RefreshRate::Frame;
    double t = 0, shown = 0, nextHitch = compSec + hitchEvery;
    F last = F::Compositor;
    int64_t seq = 0, app = 0, dbl = 0, appLate = 0, dblLate = 0;
    bool loaded = false;
    while (t < sec * 1000.0) {
      const double hzNow = hz2 > 0 && t >= hz2At * 1000.0 ? hz2 : hz, V = 1000.0 / hzNow;
      const int want = last == F::Doubled ? 2 : 1;
      double next;
      if (last == F::Compositor) next = t + V;
      else if (vsync) next = (std::floor(t / V + 1e-6) + std::max<double>(want, std::ceil(costMs / V - 1e-6))) * V;
      else next = t + std::max(want * V, costMs);
      if (vsync && last == F::App && costMs > V) {  // a rate between two whole numbers of vsyncs: some frames take one more
        debt_ += costMs / V - std::floor(costMs / V);
        next = (std::floor(t / V + 1e-6) + std::floor(costMs / V) + (debt_ >= 1.0 ? 1 : 0)) * V;
        if (debt_ >= 1.0) debt_ -= 1.0;
      }
      if (hitchEvery > 0 && t > nextHitch * 1000.0) next = t + hitch(rng), nextHitch += hitchEvery;
      if (loadAt > 0 && !loaded && t > loadAt * 1000.0) next = t + 400.0, loaded = true;
      const bool justLoaded = next - t >= 400.0;
      t = next;
      const double at = t + (vsync ? 0.2 : 1.0) * jit(rng) * V, dt = at - shown;  // Present comes a little early or late
      shown = at;
      if (p.present(++seq, dt, seq > 1, last)) foundAt = -1;
      if (p.refresh().hz() == (int)hzNow) {
        if (foundAt < 0) foundAt = t / 1000.0;
      } else foundAt = -1;
      const bool comp = t < compSec * 1000.0;
      if (last == F::Doubled) p.ready(costMs);
      const bool was = p.on();
      if (!comp) p.step(true, mode, true);
      ons += p.on() && !was;
      if (justLoaded) onAfterLoad = p.on();
      last = comp ? F::Compositor : p.on() ? F::Doubled : F::App;
      if (!comp) {
        const bool late = t > sec * 500.0;
        app++, dbl += p.on(), appLate += late, dblLate += late && p.on();
      }
    }
    hzEnd = p.refresh().hz();
    doubled = app ? (double)dbl / app : 0;
    doubledLate = appLate ? (double)dblLate / appLate : 0;
    return *this;
  }
};

bool policyRules() {
  bool all = true;
  auto check = [&](const char* what, const PolicyRun& r, bool ok) {
    printf("  %-62s %3d Hz (right from %6.1f s), on %2d times, doubled %3.0f %% (2nd half %3.0f %%)  %s\n", what, r.hzEnd, r.foundAt,
           r.ons, 100 * r.doubled, 100 * r.doubledLate, ok ? "ok" : "WRONG");
    all &= ok;
  };
  PolicyRun r;
  using Mode = af::FgPolicy::Mode;
  for (const Mode mode : {Mode::Aggressive, Mode::Balanced}) {
    const char* name = mode == Mode::Aggressive ? "aggressive" : "balanced";
    for (const double hz : {72.0, 80.0, 90.0, 120.0}) {
      char s[80];
      snprintf(s, sizeof s, "%s, %.0f Hz, light app, a hitch every 3 s", name, hz);
      for (uint32_t seed = 1; seed <= 5; seed++) {
        r = PolicyRun{.sec = 600, .hz = hz, .hitchEvery = 3, .mode = mode, .seed = seed}.run();
        check(s, r, r.hzEnd == (int)hz && r.foundAt < 4 && r.doubled < (mode == Mode::Aggressive ? 0.05 : 1e-9));
      }
      const double stay = mode == Mode::Aggressive ? 0.97 : 0.84, on = mode == Mode::Aggressive ? 0.82 : 0.68;
      snprintf(s, sizeof s, "%s, %.0f Hz, app at %.0f %% of it", name, hz, 100 * stay);
      r = PolicyRun{.sec = 120, .hz = hz, .costMs = 1000 / hz / stay, .mode = mode}.run();
      check(s, r, r.hzEnd == (int)hz && r.doubled < 0.05);
      snprintf(s, sizeof s, "%s, %.0f Hz, app at %.0f %% of it", name, hz, 100 * on);
      r = PolicyRun{.sec = 120, .hz = hz, .costMs = 1000 / hz / on, .mode = mode}.run();
      check(s, r, r.hzEnd == (int)hz && r.ons == 1 && r.doubled > 0.98);
      snprintf(s, sizeof s, "%s, %.0f Hz, app at 60 %% of it, locked to the vsync", name, hz);
      r = PolicyRun{.sec = 120, .hz = hz, .costMs = 1000 / hz / 0.6, .vsync = true, .mode = mode}.run();
      check(s, r, r.hzEnd == (int)hz && r.ons == 1 && r.doubled > 0.98);
    }
  }
  // the headset at 72 Hz while SteamVR says 90 (PICO 4 on a low battery)
  for (uint32_t seed = 1; seed <= 5; seed++) {
    r = PolicyRun{.sec = 600, .hz = 72, .reported = 90, .seed = seed}.run();
    check("balanced, 72 Hz reported as 90, light app", r, r.hzEnd == 72 && r.doubled < 0.05);
  }
  r = PolicyRun{.sec = 120, .hz = 72, .costMs = 1000.0 / 58, .reported = 90}.run();
  check("balanced, 72 Hz reported as 90, app at 58 fps", r, r.hzEnd == 72 && r.ons == 1 && r.doubled > 0.98);
  r = PolicyRun{.sec = 600, .hz = 72, .mode = Mode::Aggressive, .reported = 90}.run();
  check("aggressive, 72 Hz reported as 90, light app: on nearly always", r, r.hzEnd == 72 && r.doubled > 0.9);
  // the rate found from the frames (for the time of the generated frame)
  r = PolicyRun{.sec = 300, .hz = 90, .hz2 = 72, .hz2At = 60, .mode = Mode::Aggressive}.run();
  check("90 -> 72 Hz while playing with FG, light app", r, r.hzEnd == 72 && r.foundAt < 90);
  r = PolicyRun{.sec = 300, .hz = 72, .hz2 = 90, .hz2At = 60, .reported = 90}.run();
  check("72 -> 90 Hz while playing", r, r.hzEnd == 90 && r.foundAt < 63);
  r = PolicyRun{.sec = 900, .hz = 90, .costMs = 1000.0 / 72}.run();
  check("90 Hz, app held to 72 fps: must not pass for 72 Hz", r, r.hzEnd == 90 && r.foundAt < 1 && !r.ons);
  r = PolicyRun{.sec = 900, .hz = 90, .costMs = 2000.0 / 72}.run();
  check("90 Hz, heavy app at 36 fps: must not pass for 72 Hz", r, r.hzEnd == 90 && r.foundAt < 1 && r.doubled > 0.98);
  r = PolicyRun{.sec = 60, .hz = 90, .costMs = 18, .loadAt = 30}.run();
  check("a load turns FG off", r, r.ons == 2 && !r.onAfterLoad);
  printf("policy: %s\n", all ? "OK" : "FAILED");
  return all;
}

/** The rate found in a recording; for its switches to on: would the rule have made them (with the next 3 intervals)? */
int policyReplay(const char* path) {
  FILE* f = nullptr;
  if (fopen_s(&f, path, "r") || !f) return printf("cannot read %s\n", path), 1;
  struct R {
    long long seq;
    double t;
    unsigned flags;
    double rdy;
  };
  std::vector<R> v;
  for (R r; fscanf_s(f, "%lld %lf %u %lf", &r.seq, &r.t, &r.flags, &r.rdy) == 4;) v.push_back(r);
  fclose(f);
  using T = af::PoseTrace;
  using F = af::RefreshRate::Frame;
  auto kind = [](const R& r) { return r.flags & T::kDoubled ? F::Doubled : r.flags & T::kCompositor ? F::Compositor : F::App; };
  af::FgPolicy p;
  int switches = 0, kept = 0, keptA = 0;
  std::vector<double> single;
  for (size_t i = 1; i < v.size(); i++) {
    const bool next = v[i].seq == v[i - 1].seq + 1;
    const double dt = v[i].t - v[i - 1].t;
    if (!next) single.clear();
    if (p.present(v[i].seq, next ? dt : 0.0, next, kind(v[i - 1])))
      printf("  %7.1f s: %d Hz\n", (v[i].t - v[0].t) / 1000, p.refresh().hz());
    if (next && v[i].rdy > 0) p.ready(v[i].rdy);
    if (next && kind(v[i - 1]) != F::Doubled && dt > 0 && dt <= 100) single.push_back(dt);
    if (next && (v[i].flags & T::kFgOn) && !(v[i - 1].flags & T::kFgOn)) {
      if (single.size() >= 8) {
        double sum = 0, worst = 0;
        for (size_t k = single.size() - 8; k < single.size(); k++) sum += single[k], worst = std::max(worst, single[k]);
        const double all = sum / 8, mean = (sum - worst) / 7, limit = p.onMs(af::FgPolicy::Mode::Balanced);
        switches++, kept += mean >= limit, keptA += mean >= p.onMs(af::FgPolicy::Mode::Aggressive);
        printf("  %7.1f s: FG on, mean of 8 %.1f ms, without the slowest %.1f, limit %.1f: %s\n", (v[i].t - v[0].t) / 1000, all, mean,
               limit, mean >= limit ? "on" : "stays off");
      }
      single.clear();
    }
    if (!(v[i].flags & T::kFgOn) && (v[i - 1].flags & T::kFgOn)) single.clear();
  }
  printf("%s: %zu frames, %d Hz at the end, of %d switches to on balanced keeps %d, aggressive %d\n", path, v.size(), p.refresh().hz(), switches, kept, keptA);
  return 0;
}

/** QueueDrain alone, over minutes of made-up time. */
bool drainRules() {
  using E = af::QueueDrain::Event;
  auto run = [](double sec, auto&& gapOf, double dt = 22.2) {  // gapOf(ms, drops so far); returns when the drops came
    af::QueueDrain d;
    std::vector<double> at;
    bool gaveUp = false;
    for (double t = 0; t < sec * 1000.0; t += dt) {
      const E e = d.step(t, gapOf(t, at.size()));
      if (e == E::Drop) at.push_back(t);
      gaveUp |= e == E::GaveUp;
    }
    return std::make_pair(at, gaveUp);
  };
  const auto normal = run(600, [](double, size_t) { return 1.7; });
  const auto odd = run(600, [k = 0](double, size_t) mutable { return ++k % 10 ? 0.0 : 2.0; });  // never 10 in a row
  const auto once = run(600, [](double t, size_t n) { return t > 5000.0 && n < 1 ? 0.0 : 1.7; });
  const auto hard = run(600, [](double t, size_t n) { return t > 5000.0 && n < 3 ? 0.0 : 1.7; });  // one drop is not enough
  const auto always = run(3600, [](double, size_t) { return 0.0; });
  // each drop helps for 5 frames only: the pauses must grow
  const auto relapse = run(600, [seen = (size_t)0, free = 0](double, size_t n) mutable {
    if (n != seen) seen = n, free = 5;
    return free-- > 0 ? 1.7 : 0.0;
  });
  const auto asleep = run(600, [](double, size_t) { return 0.0; }, 101.0);
  // gave up in the first 20 minutes, then a second without waiting: the next time counts again
  const auto again = run(1300, [](double t, size_t) { return t > 1200e3 && t < 1201e3 ? 1.7 : 0.0; });
  const bool ok = asleep.first.empty() && !asleep.second && again.second && again.first.back() > 1201e3 && relapse.first.size() >= 5 && relapse.first.size() < 20 && normal.first.empty() && odd.first.empty() && once.first.size() == 1 && once.first[0] < 5300.0 && hard.first.size() == 3 &&
                  hard.first[2] < 5800.0 && always.second && always.first.size() < 25;
  printf("rules: normal %zu drops, short runs %zu, one frame %zu, stubborn %zu, relapsing %zu, always waiting %zu then gave up %d, headset asleep %zu, after giving up again %d: %s\n",
         normal.first.size(), odd.first.size(), once.first.size(), hard.first.size(), relapse.first.size(), always.first.size(), always.second, asleep.first.size(), again.first.back() > 1201e3, ok ? "OK" : "FAILED");
  return ok;
}

/** What SteamVR hears of VD's timing: with fg one ordinary Present, but the prediction VD asks for; else all as it is. */
int runTiming(const char* dir, af::DriverConfig cfg) {
  FakeVd vd;
  ProxyDirectModeComponent proxy(&vd);
  bool ok = true;
  for (const char* mode : {"fg", "passthrough"})
    for (uint32_t extra : {0u, 2u, 3u}) {
      cfg.mode = mode;
      af::IpcHub::instance().setConfigForTest(cfg, dir);
      vd.extra = extra;
      DriverDirectMode_FrameTiming t{};
      t.m_nSize = sizeof t;
      proxy.GetFrameTiming(&t);
      const bool fg = cfg.mode == "fg";
      const bool good = t.m_nReprojectionFlags == ((fg ? 0x4u : 0x10cu) | extra << 4) && t.m_nNumFramePresents == (fg ? 1u : 2u) &&
                        t.m_nNumMisPresented == (fg ? 0u : 1u) && t.m_nNumDroppedFrames == (fg ? 0u : 1u);
      printf("timing: %s, VD asks for %u extra frames: flags 0x%x pres %u mis %u drop %u %s\n", mode, extra, t.m_nReprojectionFlags,
             t.m_nNumFramePresents, t.m_nNumMisPresented, t.m_nNumDroppedFrames, good ? "ok" : "WRONG");
      ok &= good;
    }
  printf(ok ? "TIMING OK\n" : "TIMING FAILED\n");
  return ok ? 0 : 1;
}

int runQueue(const char* dir, double sec, bool fg, af::DriverConfig cfg) {
  if (!drainRules()) return 1;
  auto& ipc = af::IpcHub::instance();
  struct CountingVd : FakeVd {
    uint32_t calls = 0;
    void Present(SharedTextureHandle_t s) override { calls++; FakeVd::Present(s); }
    void PostPresent(const Throttling_t* t) override { calls++; FakeVd::PostPresent(t); }
    void SubmitLayer(const SubmitLayerPerEye_t (&eye)[2]) override { calls++; FakeVd::SubmitLayer(eye); }
  } vd;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  constexpr int kPics = 64;
  World world;
  std::vector<uint32_t> pics[kPics];
  M3 heads[kPics];
  for (int i = 0; i < kPics; i++) {
    heads[i] = headAt(i * 22.2);
    pics[i].resize((size_t)kSize * kSize);
    world.draw(heads[i], pics[i]);
  }
  auto at = [&](int n) { const int k = n % (2 * kPics - 2); return k < kPics ? k : 2 * kPics - 2 - k; };
  IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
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
  const double t0 = qpcMsNow();
  g_t0 = t0;
  bool ahead = false;
  std::atomic<double> holdUntil{0.0};  // > 0: the sync texture is held until then; a thread of its own lets it go
  std::atomic<bool> done{false};
  std::thread holder([&] {
    while (!done) {
      if (const double u = holdUntil.load(); u > 0.0 && qpcMsNow() >= u) {
        km->ReleaseSync(0);
        holdUntil = 0.0;
      }
      YieldProcessor();
    }
  });
  int frames = 0, stalls = 0, drops = 0, untaken = 0, seen = 0, wrong = 0, run = 0, longest = 0;
  for (; qpcMsNow() - t0 < sec * 1000.0; frames++) {
    if (!ahead) Sleep(fg ? 10 : 2);  // the frame is not there yet; a frame that waits needs no time at all
    const int pic = at(frames + (ahead ? 1 : 0)), pose = at(frames);
    if (!ahead) {  // a waiting frame was drawn already, before our PostPresent returned
      hr(km->AcquireSync(0, 1000), "sync");
      for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[pic].data(), kSize * 4, 0);
      km->ReleaseSync(0);
      ctx->Flush();
    }
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int r = 0; r < 3; r++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[r][j] = heads[pose].m[r][j];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = ahead ? 0.003f : 0.025f;
    }
    const uint32_t before = vd.calls;
    // SteamVR waits (up to 100 ms) for the driver to take the sync texture, of a dropped frame too. Held here for the
    // first 2 ms of a waiting frame's Present: a Present that is back before did not take it.
    if (ahead) {
      hr(km->AcquireSync(0, 1000), "sync");
      holdUntil = qpcMsNow() + 2.0;
    }
    proxy->SubmitLayer(l);
    proxy->Present((SharedTextureHandle_t)hSync);
    const bool took = holdUntil.load() == 0.0;
    while (holdUntil.load() > 0.0) YieldProcessor();
    // the app goes on meanwhile: when it is ahead, the picture after the next one is drawn now
    const bool wasAhead = ahead;
    if (ahead) {
      hr(km->AcquireSync(0, 1000), "sync");
      for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[at(frames + 2)].data(), kSize * 4, 0);
      km->ReleaseSync(0);
      ctx->Flush();
    }
    const double c = qpcMsNow();
    proxy->PostPresent(nullptr);
    const double post = qpcMsNow() - c;
    if (vd.calls == before) {
      drops++;
      untaken += !took;
      ahead = false;  // the lead is used up; the picture drawn above is the next frame's
      continue;
    }
    seen++;
    wrong += wasAhead;
    run = wasAhead ? run + 1 : 0;
    longest = std::max(longest, run);
    if (!ahead && post > 80.0) {
      stalls++;
      ahead = true;
      hr(km->AcquireSync(0, 1000), "sync");
      for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, pics[at(frames + 2)].data(), kSize * 4, 0);
      km->ReleaseSync(0);
      ctx->Flush();
    }
  }
  done = true;
  holder.join();
  cfg.dashboardVisible = true;
  ipc.setConfigForTest(cfg, dir);
  proxy->Present((SharedTextureHandle_t)hSync);
  proxy->PostPresent(nullptr);
  proxy.reset();
  const bool ok = !untaken && stalls >= (cfg.queueDrain ? 3 : 1) && (cfg.queueDrain ? drops == stalls - (ahead ? 1 : 0) && longest <= (int)af::QueueDrain::kRun : drops == 0 && longest > 100);
  printf("queue: %d frames, %d stalls, %d dropped (%d without taking the sync texture), %d frames with a wrong pair (longest stretch %d)\nQUEUE %s\n", frames, stalls, drops, untaken, wrong,
         longest, ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
}  // namespace

namespace {
/** --merge: overlays drawn into our pictures (2027-01-02). The app's picture is one colour; the overlays are known boxes. */
struct MergeBox {
  float u0, v0, u1, v1;  // in the view as SteamVR means it, 0..1, v down
  float lin[3], a;       // premultiplied colour in linear light, alpha
};
float toLin(float s) { return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f); }
float toSrgb(float l) { return l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f; }
constexpr MergeBox kBoxes[3] = {{0.25f, 0.1875f, 0.4375f, 0.3125f, {0.55f, 0.02f, 0.10f}, 1.0f},
                                {0.5f, 0.5f, 0.75f, 0.6875f, {0.40f, 0.30f, 0.02f}, 0.5f},
                                {0.25f, 0.625f, 0.375f, 0.8125f, {0.0f, 0.0f, 0.0f}, 0.25f}};
constexpr float kBoxShift[2] = {0.0f, 0.0625f};  // the right eye sees them further right

void mergePicture(UINT size, int eye, bool flipV, std::vector<uint32_t>& px) {
  px.assign((size_t)size * size, 0u);
  for (const MergeBox& b : kBoxes) {
    uint32_t c = (uint32_t)std::lround(b.a * 255.0f) << 24;
    for (int k = 0; k < 3; k++) c |= (uint32_t)std::lround(toSrgb(b.lin[k]) * 255.0f) << (8 * k);
    for (UINT y = (UINT)(b.v0 * size); y < (UINT)(b.v1 * size); y++)
      for (UINT x = (UINT)((b.u0 + kBoxShift[eye]) * size); x < (UINT)((b.u1 + kBoxShift[eye]) * size); x++)
        px[(size_t)(flipV ? size - 1 - y : y) * size + x] = c;
  }
}

int runMerge(const char* dir, bool fg, af::DriverConfig cfg) {
  auto& ipc = af::IpcHub::instance();
  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  makeDevice(dev, ctx);
  auto proxy = std::make_unique<ProxyDirectModeComponent>(&vd);
  struct Phase {
    const char* name;
    double sec;
    int ov;  // 0 none, 1 the app's size, 2 another size
    bool ovFlip, crop, appFlip, merge, fgOff;
  };
  const Phase phases[] = {{"other size", 5.0, 2, false, false, false, true, false},
                          {"same size", 2.0, 1, false, false, false, true, false},
                          {"overlays upside down", 2.0, 1, true, false, false, true, false},
                          {"app upside down", 2.0, 2, false, false, true, true, false},
                          {"app cropped", 5.0, 2, false, true, false, true, false},
                          {"merge off", 2.0, 2, false, false, false, false, false},
                          {"FG off", 3.0, 2, false, false, false, true, true},
                          {"no overlay", 3.0, 0, false, false, false, true, false},
                          {"again", 2.0, 2, false, false, false, true, false}};
  constexpr int kPhases = 9;
  const UINT big = (kSize * 13 / 12 + 15) & ~15u, ovSize[2] = {kSize, big};
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2], ovSet[2][2];
  ComPtr<ID3D11Texture2D> eyeTex[2], ovTex[2][2][3];
  for (int e = 0; e < 2; e++) {
    IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
    proxy->CreateSwapTextureSet(4242, &sd, &eye[e]);
    hr(dev->OpenSharedResource((HANDLE)(uintptr_t)eye[e].rSharedTextureHandles[0], IID_PPV_ARGS(&eyeTex[e])), "eye texture");
    for (int k = 0; k < 2; k++) {
      sd.nWidth = sd.nHeight = ovSize[k];
      proxy->CreateSwapTextureSet(4343, &sd, &ovSet[k][e]);
      for (int i = 0; i < 3; i++)
        hr(dev->OpenSharedResource((HANDLE)(uintptr_t)ovSet[k][e].rSharedTextureHandles[i], IID_PPV_ARGS(&ovTex[k][e][i])), "overlay texture");
    }
  }
  HANDLE hSync = nullptr;
  auto sync = makeShared(dev.Get(), 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, hSync);
  ComPtr<IDXGIKeyedMutex> km;
  hr(sync.As(&km), "sync mutex");

  struct Res {
    uint32_t doubled = 0, single = 0, wrongLayers = 0, with = 0, without = 0, badColour = 0, badEdge = 0, stray = 0;
    int colErr = 0;
    float edgeErr = 0.0f;
  } res[kPhases];
  std::vector<size_t> counts;
  size_t lastLayers = 0;
  vd.onLayers = [&](const std::vector<HmdMatrix34_t>& l) { counts.push_back(lastLayers = l.size()); };
  vd.bothEyes = true;
  vd.onShot = [&](const FakeVd::Shot& s, const uint8_t* px, UINT pitch) {
    const int p = (int)std::lround(s.pose.m[0][3] * 1000.0f) - 1;
    if (p < 0 || p >= kPhases) return;
    Res& q = res[p];
    const bool want = phases[p].ov && s.layers == 1;  // one layer although there were overlays: they must be in the picture
    const float bw = s.bounds.uMax - s.bounds.uMin, bh = s.bounds.vMax - s.bounds.vMin;
    auto at = [&](float u, float v) {  // view -> texture, as whoever shows it does
      const int x = std::clamp((int)((s.bounds.uMin + u * bw) * s.w), 0, (int)s.w - 1), y = std::clamp((int)((s.bounds.vMin + v * bh) * s.h), 0, (int)s.h - 1);
      return px + (size_t)y * pitch + x * 4;
    };
    const uint8_t* bg = at(0.06f, 0.5f);
    (want ? q.with : q.without)++;
    const float shift = kBoxShift[s.eye];
    bool colour = false, stray = false;
    for (const MergeBox& b : kBoxes)
      for (float fu : {0.1f, 0.5f, 0.9f})
        for (float fv : {0.1f, 0.5f, 0.9f}) {
          const uint8_t* o = at(b.u0 + shift + fu * (b.u1 - b.u0), b.v0 + fv * (b.v1 - b.v0));
          for (int k = 0; k < 3; k++) {
            const float e = want ? 255.0f * toSrgb(b.lin[k] + (1.0f - b.a) * toLin(bg[k] / 255.0f)) : (float)bg[k];
            const int d = (int)std::lround(std::fabs(o[k] - e));
            q.colErr = std::max(q.colErr, d);
            colour |= d > 2;
          }
        }
    const float m = 4.0f / s.w;
    for (float v = 0.02f; v < 0.98f; v += 0.009f)
      for (float u = 0.02f; u < 0.98f; u += 0.009f) {
        bool in = false;
        for (const MergeBox& b : kBoxes) in |= u > b.u0 + shift - m && u < b.u1 + shift + m && v > b.v0 - m && v < b.v1 + m;
        if (!in)
          for (int k = 0; k < 3; k++) stray |= std::abs(at(u, v)[k] - bg[k]) > 3;
      }
    q.badColour += colour;
    q.stray += stray;
    if (want) {  // the first box's edges, to parts of a pixel: how much of the line it covers, and where its middle is
      const MergeBox& b = kBoxes[0];
      for (int dir : {0, 1}) {
        const float lo = dir ? b.v0 : b.u0 + shift, hi = dir ? b.v1 : b.u1 + shift, other = dir ? (b.u0 + b.u1) / 2 + shift : (b.v0 + b.v1) / 2;
        const float full = at((b.u0 + b.u1) / 2 + shift, (b.v0 + b.v1) / 2)[0], n = (float)(dir ? s.h * std::fabs(bh) : s.w * std::fabs(bw));
        double sum = 0.0, mid = 0.0;
        for (float i = std::floor((lo - 0.03f) * n) + 0.5f; i < (hi + 0.03f) * n; i += 1.0f) {
          const float c = i / n;
          const double lin = (toLin((dir ? at(other, c) : at(c, other))[0] / 255.0f) - toLin(bg[0] / 255.0f)) / (toLin(full / 255.0f) - toLin(bg[0] / 255.0f));
          sum += lin, mid += lin * i;
        }
        const float e = std::max(std::fabs((float)sum - (hi - lo) * n), std::fabs((float)(mid / sum) - (lo + hi) / 2 * n));
        q.edgeErr = std::max(q.edgeErr, e);
        q.badEdge += e > 0.25f;
      }
    }
  };

  std::vector<uint32_t> app((size_t)kSize * kSize, 0xff5a8c50u), ov;
  for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, app.data(), kSize * 4, 0);
  g_t0 = qpcMsNow();
  vd.check = true;
  const std::string mode = cfg.mode;
  int f = 0;
  for (int p = 0; p < kPhases; p++) {
    const Phase& ph = phases[p];
    cfg.overlayMerge = ph.merge;
    cfg.mode = !ph.fgOff ? mode : cfg.srEnabled ? "passthrough" : "copy_passthrough";  // not by a fast app: a busy GPU keeps FG on
    ipc.setConfigForTest(cfg, dir);
    if (ph.ov)
      for (int e = 0; e < 2; e++) {
        mergePicture(ovSize[ph.ov - 1], e, ph.ovFlip, ov);
        for (auto& x : ovTex[ph.ov - 1][e]) ctx->UpdateSubresource(x.Get(), 0, nullptr, ov.data(), ovSize[ph.ov - 1] * 4, 0);
      }
    const double t0 = qpcMsNow();
    for (; qpcMsNow() - t0 < ph.sec * 1000.0; f++) {
      hr(km->AcquireSync(0, 1000), "sync");
      km->ReleaseSync(0);
      ctx->Flush();
      const M3 head = headAt(qpcMsNow() - g_t0);
      IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
      for (int e = 0; e < 2; e++) {
        l[e].hTexture = eye[e].rSharedTextureHandles[0];
        l[e].bounds = {0.0f, 0.0f, ph.crop ? 0.75f : 1.0f, ph.crop ? 0.75f : 1.0f};
        if (ph.appFlip) std::swap(l[e].bounds.vMin, l[e].bounds.vMax);
        for (int r = 0; r < 3; r++)
          for (int j = 0; j < 3; j++) l[e].mHmdPose.m[r][j] = head.m[r][j];
        l[e].mHmdPose.m[0][3] = (p + 1) * 0.001f;
        l[e].flHmdPosePredictionTimeInSecondsFromNow = 0.025f;
      }
      proxy->SubmitLayer(l);
      if (ph.ov) {
        for (int e = 0; e < 2; e++) {
          l[e].hTexture = ovSet[ph.ov - 1][e].rSharedTextureHandles[f % 3];
          l[e].bounds = {0.0f, ph.ovFlip ? 1.0f : 0.0f, 1.0f, ph.ovFlip ? 0.0f : 1.0f};
        }
        proxy->SubmitLayer(l);
      }
      counts.clear();
      proxy->Present((SharedTextureHandle_t)hSync);
      proxy->PostPresent(nullptr);
      (counts.size() == 2 ? res[p].doubled : res[p].single)++;
      const size_t layers = !ph.ov || (counts.size() == 2 && ph.merge) ? 1 : 2;
      for (size_t n : counts) res[p].wrongLayers += n != layers;
      Sleep(15);  // slower than the refresh: FG stays on
    }
  }
  for (int i = 0; i < 8; i++) vd.look(vd.shot[vd.shotIdx++ % 8]);
  vd.check = false;
  proxy.reset();
  bool ok = true;
  for (int p = 0; p < kPhases; p++) {
    const Res& q = res[p];
    const bool merges = phases[p].ov && phases[p].merge && !phases[p].fgOff;
    const bool good = !q.wrongLayers && !q.badColour && !q.badEdge && !q.stray && (merges ? q.with > 40 : q.without > 40) &&
                      (phases[p].fgOff ? q.single > 40 && !q.doubled : q.doubled > 20);
    ok &= good;
    printf("merge: %-21s %s | frames twice %u once %u, wrong number of layers %u | pictures with overlays %u without %u, wrong colour %u (off by up to %d of 255), "
           "edge off %u (up to %.3f px), something elsewhere %u\n",
           phases[p].name, good ? "ok    " : "FAILED", q.doubled, q.single, q.wrongLayers, q.with, q.without, q.badColour, q.colErr, q.badEdge, q.edgeErr, q.stray);
  }
  printf("merge: fg %d sr %d, %u syncs missed\nMERGE %s\n", fg, cfg.srEnabled, vd.syncMissed, ok && !vd.syncMissed ? "OK" : "FAILED");
  return ok && !vd.syncMissed ? 0 : 1;
}

/** --mergebench: GPU time of the output copies with and without overlays, both eyes of one Present. */
int runFillBench() {
  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  af::D3D11Bridge br;
  IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2];
  std::vector<uint32_t> app((size_t)kSize * kSize);
  for (UINT y = 0; y < kSize; y++)
    for (UINT x = 0; x < kSize; x++)
      app[(size_t)y * kSize + x] = hiddenAt((x + 0.5f) / kSize, (y + 0.5f) / kSize) ? 0xff000000u : 0xff000000u | (x * 7 + y * 3) % 128 * 0x010101u + 0x404040u;
  for (auto& e : eye) {
    vd.CreateSwapTextureSet(1, &sd, &e);
    vd.ctx->UpdateSubresource(vd.tex[e.rSharedTextureHandles[0]].Get(), 0, nullptr, app.data(), kSize * 4, 0);
  }
  vd.ctx->Flush();
  if (!br.init() || !br.ensureOutputSize(&vd, kSize, kSize, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1)) return 1;
  br.setNoWait(true);
  g_ham = 1;
  const auto mesh = hiddenMesh();
  for (int e = 0; e < 2; e++) br.setHiddenArea(e, mesh.data(), (uint32_t)mesh.size());
  const double b0 = qpcMsNow();
  br.setEdgeFill(true);
  br.ingestEyePair(eye[0].rSharedTextureHandles[0], eye[1].rSharedTextureHandles[0], 0, 0);
  br.fillHidden();
  printf("fillbench: %u x %u, both eyes; the first time %.1f ms on the CPU\n", kSize, kSize, qpcMsNow() - b0);
  ComPtr<ID3D11Query> dj, ts[2];
  D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  hr(br.device()->CreateQuery(&qd, &dj), "query");
  qd.Query = D3D11_QUERY_TIMESTAMP;
  for (auto& t : ts) hr(br.device()->CreateQuery(&qd, &t), "query");
  std::vector<double> gpu, cpu;
  for (int i = 0; i < 400; i++) {
    if (!br.ingestEyePair(eye[0].rSharedTextureHandles[0], eye[1].rSharedTextureHandles[0], 0, 0)) return 1;
    br.context()->Begin(dj.Get());
    br.context()->End(ts[0].Get());
    const double c0 = qpcMsNow();
    br.fillHidden();
    const double c1 = qpcMsNow();
    br.context()->End(ts[1].Get());
    br.context()->End(dj.Get());
    br.finishFrame();
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT d{};
    UINT64 t[2] = {};
    while (br.context()->GetData(dj.Get(), &d, sizeof d, 0) == S_FALSE) Sleep(0);
    for (int k = 0; k < 2; k++)
      while (br.context()->GetData(ts[k].Get(), &t[k], sizeof t[k], 0) == S_FALSE) Sleep(0);
    if (!d.Disjoint && i >= 50) gpu.push_back(1000.0 * (double)(t[1] - t[0]) / (double)d.Frequency), cpu.push_back(c1 - c0);
    Sleep(2);
  }
  std::sort(gpu.begin(), gpu.end());
  std::sort(cpu.begin(), cpu.end());
  printf("  GPU median %.3f ms, 95 %% %.3f ms | CPU median %.3f ms, 95 %% %.3f ms\n", gpu[gpu.size() / 2], gpu[gpu.size() * 95 / 100],
         cpu[cpu.size() / 2], cpu[cpu.size() * 95 / 100]);
  br.shutdown();
  return 0;
}

int runMergeBench() {
  FakeVd vd;
  makeDevice(vd.dev, vd.ctx);
  const UINT big = (kSize * 13 / 12 + 15) & ~15u;
  af::D3D11Bridge br;
  IVRDriverDirectModeComponent::SwapTextureSetDesc_t sd{kSize, kSize, (uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1};
  IVRDriverDirectModeComponent::SwapTextureSet_t eye[2], ovSet[2];
  std::vector<uint32_t> app((size_t)kSize * kSize, 0xff5a8c50u), ov;
  for (int e = 0; e < 2; e++) {
    sd.nWidth = sd.nHeight = kSize;
    vd.CreateSwapTextureSet(1, &sd, &eye[e]);
    vd.ctx->UpdateSubresource(vd.tex[eye[e].rSharedTextureHandles[0]].Get(), 0, nullptr, app.data(), kSize * 4, 0);
    sd.nWidth = sd.nHeight = big;
    vd.CreateSwapTextureSet(1, &sd, &ovSet[e]);
  }
  if (!br.init() || !br.ensureOutputSize(&vd, kSize, kSize, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1)) return 1;
  br.setNoWait(true);
  ComPtr<ID3D11Query> dj, ts[2];
  D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  hr(br.device()->CreateQuery(&qd, &dj), "query");
  qd.Query = D3D11_QUERY_TIMESTAMP;
  for (auto& t : ts) hr(br.device()->CreateQuery(&qd, &t), "query");
  printf("mergebench: app %u, overlays %u\n", kSize, big);
  for (int c = 0; c < 4; c++) {  // no overlays, an empty layer, the boxes, all of the view
    for (int e = 0; e < 2; e++) {
      mergePicture(big, e, false, ov);
      if (c == 1) std::fill(ov.begin(), ov.end(), 0u);
      if (c == 3) std::fill(ov.begin(), ov.end(), 0xc0808080u);
      vd.ctx->UpdateSubresource(vd.tex[ovSet[e].rSharedTextureHandles[0]].Get(), 0, nullptr, ov.data(), big * 4, 0);
    }
    vd.ctx->Flush();
    Sleep(50);
    std::vector<double> ms;
    for (int i = 0; i < 300; i++) {
      if (!br.ingestEyePair(eye[0].rSharedTextureHandles[0], eye[1].rSharedTextureHandles[0], 0, 0)) return 1;
      af::D3D11Bridge::Overlay o;
      o.h[0] = ovSet[0].rSharedTextureHandles[0], o.h[1] = ovSet[1].rSharedTextureHandles[0], o.fmt = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
      const char* why = "";
      if (!br.setOverlays(&o, c ? 1 : 0, &why)) return printf("no: %s\n", why), 1;
      SharedTextureHandle_t out[2];
      br.context()->Begin(dj.Get());
      br.context()->End(ts[0].Get());
      if (!br.copyRingToOutput(&vd, out)) return 1;
      br.context()->End(ts[1].Get());
      br.context()->End(dj.Get());
      br.finishFrame();
      D3D11_QUERY_DATA_TIMESTAMP_DISJOINT d{};
      UINT64 t[2] = {};
      while (br.context()->GetData(dj.Get(), &d, sizeof d, 0) == S_FALSE) Sleep(0);
      for (int k = 0; k < 2; k++)
        while (br.context()->GetData(ts[k].Get(), &t[k], sizeof t[k], 0) == S_FALSE) Sleep(0);
      if (!d.Disjoint && i >= 50) ms.push_back(1000.0 * (double)(t[1] - t[0]) / (double)d.Frequency);
      Sleep(2);
    }
    std::sort(ms.begin(), ms.end());
    const char* names[4] = {"copy alone", "empty layer", "boxes (9 %)", "all of the view"};
    printf("  %-16s median %.3f ms, 95 %% %.3f ms\n", names[c], ms[ms.size() / 2], ms[ms.size() * 95 / 100]);
  }
  br.setOverlays(nullptr, 0);
  br.shutdown();
  return 0;
}
}  // namespace

/** Without FG or SR the rest of a run says nothing (2027-01-02: a whole comparison was made that way): stop at once, rc 3. */
void abortIfHopeless(const char* msg) {
  for (const char* s : {"engine load failed", "without SR engine", "VK_ERROR_", "sr_once needs"})
    if (strstr(msg, s)) {
      printf("ABORTED: %s\n", msg);
      TerminateProcess(GetCurrentProcess(), 3);
    }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "af_pose_trace_test <dir> [--sec 12] [--fg] [--sr] [--good] [--off] [--opens N]\n");
    return 2;
  }
  if (std::string(argv[1]) == "--paths") {  // the real start: settings and log in %LOCALAPPDATA% (tools/test_folder_names.py)
    auto& hub = af::IpcHub::instance();
    hub.start();
    printf("sr_rcas %.2f\n", hub.config().srRcas);
    hub.stop();
    return 0;
  }
  double sec = 12.0;
  int opens = 1;
  bool fg = false, sr = false, good = false, off = false, toggle = false, slow = false, matrix = false, queue = false, edge = false, home = false, overlay = false, merge = false, mergebench = false, fillbench = false, nofill = false, nosr = false, timing = false, once = false, flipOnce = false;
  float scale = 1.0f, turn = 1.0f;
  float walk = 0.0f;
  double edgeMs = 22.2;
  int load = 0;
  uint32_t extra = 0;
  for (int i = 2; i < argc; i++) {
    if (std::string(argv[i]) == "--sec" && i + 1 < argc) sec = atof(argv[++i]);
    else if (std::string(argv[i]) == "--opens" && i + 1 < argc) opens = atoi(argv[++i]);
    else if (std::string(argv[i]) == "--fg") fg = true;
    else if (std::string(argv[i]) == "--sr") sr = true;
    else if (std::string(argv[i]) == "--good") good = true;
    else if (std::string(argv[i]) == "--off") off = true;
    else if (std::string(argv[i]) == "--toggle") toggle = true;
    else if (std::string(argv[i]) == "--slow") slow = true;
    else if (std::string(argv[i]) == "--matrix") matrix = true;
    else if (std::string(argv[i]) == "--queue") queue = true;
    else if (std::string(argv[i]) == "--policy")
      return i + 1 < argc ? policyReplay(argv[i + 1]) : policyRules() ? 0 : 1;
    else if (std::string(argv[i]) == "--timing") timing = true;
    else if (std::string(argv[i]) == "--extra" && i + 1 < argc) extra = (uint32_t)atoi(argv[++i]);
    else if (std::string(argv[i]) == "--edge") edge = true;
    else if (std::string(argv[i]) == "--home") home = true;
    else if (std::string(argv[i]) == "--overlay") overlay = true;
    else if (std::string(argv[i]) == "--merge") merge = true;
    else if (std::string(argv[i]) == "--mergebench") mergebench = true;
    else if (std::string(argv[i]) == "--nosr") nosr = true;
    else if (std::string(argv[i]) == "--ham" && i + 1 < argc) g_ham = atoi(argv[++i]);
    else if (std::string(argv[i]) == "--turn" && i + 1 < argc) turn = (float)atof(argv[++i]);
    else if (std::string(argv[i]) == "--busy") g_busy = true;
    else if (std::string(argv[i]) == "--once") once = true;
    else if (std::string(argv[i]) == "--right") g_right = true;
    else if (std::string(argv[i]) == "--fliponce") flipOnce = true;
    else if (std::string(argv[i]) == "--draws") g_draws = true;
    else if (std::string(argv[i]) == "--nofill") nofill = true;
    else if (std::string(argv[i]) == "--fillbench") fillbench = true;
    else if (std::string(argv[i]) == "--walk" && i + 1 < argc) walk = (float)atof(argv[++i]);
    else if (std::string(argv[i]) == "--ms" && i + 1 < argc) edgeMs = atof(argv[++i]);
    else if (std::string(argv[i]) == "--size" && i + 1 < argc) kSize = (UINT)atoi(argv[++i]) & ~3u;
    else if (std::string(argv[i]) == "--scale" && i + 1 < argc) scale = (float)atof(argv[++i]);
    else if (std::string(argv[i]) == "--load" && i + 1 < argc) load = atoi(argv[++i]);
  }
  timeBeginPeriod(1);
  setvbuf(stdout, nullptr, _IONBF, 0);
  auto& ipc = af::IpcHub::instance();
  ipc.setEcho(true, abortIfHopeless);
  af::DriverConfig cfg;
  cfg.mode = fg ? "fg" : "double_blend";
  cfg.captureDir = "models\\captures";
  cfg.poseTrace = !off;
  cfg.srEnabled = sr;
  cfg.srOnce = once;
  if (matrix) cfg.srPath = "matrix";
  ipc.setConfigForTest(cfg, argv[1]);
  static FakeContext vrctx;
  VRDriverContext() = &vrctx;
  static FakeDisplay disp;
  g_realDisplay = &disp;
  if (timing) return runTiming(argv[1], cfg);
  if (mergebench) return runMergeBench();
  if (fillbench) return runFillBench();
  if (merge) {
    cfg.poseTrace = false;
    ipc.setConfigForTest(cfg, argv[1]);
    return runMerge(argv[1], fg, cfg);
  }
  if (queue) {
    cfg.mode = fg ? "fg" : sr ? "passthrough" : "copy_passthrough";
    cfg.poseTrace = true;
    cfg.queueDrain = !off;
    cfg.stallTestS = 3.0f;
    ipc.setConfigForTest(cfg, argv[1]);
    return runQueue(argv[1], sec, fg, cfg);
  }
  if (edge) {
    cfg.mode = fg ? "fg" : "passthrough";
    cfg.poseTrace = false;
    cfg.srEnabled = !nosr;
    cfg.edgeFill = !nofill;
    ipc.setConfigForTest(cfg, argv[1]);
    return runEdge(argv[1], sec, fg, turn, walk, edgeMs, cfg);
  }
  if (home) {
    cfg.mode = fg ? "fg" : "passthrough";
    cfg.poseTrace = false;
    cfg.srEnabled = true;
    ipc.setConfigForTest(cfg, argv[1]);
    return runHome(argv[1], sec, fg, cfg);
  }
  if (toggle) {
    cfg.mode = fg ? "fg" : "passthrough";
    cfg.poseTrace = false;
    cfg.srEnabled = true;
    cfg.jitterPx = 1.0f;
    ipc.setConfigForTest(cfg, argv[1]);
    return runToggle(argv[1], sec, fg, scale, load, slow, cfg, flipOnce);
  }

  FakeVd vd;
  vd.extra = extra;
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

  IVRDriverDirectModeComponent::SwapTextureSet_t ovSet[2];
  ComPtr<ID3D11Texture2D> ovTex[2][3];
  uint32_t ovTurned = 0, ovKept = 0, ovWrong = 0;
  HmdMatrix34_t ovPose{};
  std::mt19937 ovRnd(3);
  if (overlay) {
    cfg.overlayPoseTest = 3.0f;
    ipc.setConfigForTest(cfg, argv[1]);
    opens = 1;
    for (int e = 0; e < 2; e++) {
      proxy->CreateSwapTextureSet(4343, &sd, &ovSet[e]);
      for (int i = 0; i < 3; i++)
        hr(dev->OpenSharedResource((HANDLE)(uintptr_t)ovSet[e].rSharedTextureHandles[i], IID_PPV_ARGS(&ovTex[e][i])), "overlay texture");
    }
    vd.onLayers = [&](const std::vector<HmdMatrix34_t>& l) {
      if (l.size() < 2) return;
      float r[9];  // ours against what "SteamVR" handed over
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r[i * 3 + j] = ovPose.m[0][i] * l[1].m[0][j] + ovPose.m[1][i] * l[1].m[1][j] + ovPose.m[2][i] * l[1].m[2][j];
      const float yaw = asinf(std::clamp(r[2], -1.0f, 1.0f)) * 57.29578f;
      (std::abs(yaw) < 0.01f ? ovKept : std::abs(yaw - 3.0f) < 0.02f ? ovTurned : ovWrong)++;
    };
  }

  World world;
  std::vector<uint32_t> px((size_t)kSize * kSize), opx(overlay ? px.size() : 0);
  bool ovOpened = false;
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
    if (overlay && !ovOpened && t > sec * 333.0) {
      ovOpened = true;
      for (bool open : {true, false}) {
        cfg.dashboardVisible = open;
        ipc.setConfigForTest(cfg, argv[1]);
        proxy->Present((SharedTextureHandle_t)hSync);
        proxy->PostPresent(nullptr);
      }
    }
    g_headScale = overlay && t < sec * 667.0 ? 0.004 : 1.0;
    const M3 head = headAt(t);
    const bool stale = !good && t > sec * 500.0;
    world.draw(headAt(stale ? prevT : t), px);
    prevT = t;
    drawMs = qpcMsNow() - t0 - (t - drawMs - kLead);
    hr(km->AcquireSync(0, 100), "sync");
    for (auto& x : eyeTex) ctx->UpdateSubresource(x.Get(), 0, nullptr, px.data(), kSize * 4, 0);
    if (overlay) {
      const double was = g_headScale;
      const M3 o = headAt(t - 12.0, (ovRnd() % 2001 / 1000.0 - 1.0) * 0.05 / 57.29578, (ovRnd() % 2001 / 1000.0 - 1.0) * 0.05 / 57.29578);
      g_headScale = was;
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) ovPose.m[i][j] = o.m[i][j];
      for (UINT y = 0; y < kSize; y++)
        for (UINT x = 0; x < kSize; x++) {
          // windows at tangents -0.35 .. -0.05 / 0 .. 0.25 and 0.1 .. 0.3 / -0.3 .. -0.1, their edges by how far they cover the pixel
          const float dx = -kLeft + (x + 0.5f) / kSize * (kLeft + kRight), dy = kUp - (y + 0.5f) / kSize * (kUp + kDown);
          const float wx = o.m[0][0] * dx + o.m[0][1] * dy - o.m[0][2], wy = o.m[1][0] * dx + o.m[1][1] * dy - o.m[1][2],
                      wz = o.m[2][0] * dx + o.m[2][1] * dy - o.m[2][2];
          const float a = wz < 0.0f ? wx / -wz : 9.0f, b = wz < 0.0f ? wy / -wz : 9.0f, tpp = (kLeft + kRight) / kSize;
          auto in = [tpp](float q, float lo, float hi) { return std::clamp((q - lo) / tpp + 0.5f, 0.0f, 1.0f) * std::clamp((hi - q) / tpp + 0.5f, 0.0f, 1.0f); };
          const float cover = in(a, -0.35f, -0.05f) * in(b, 0.0f, 0.25f) + in(a, 0.1f, 0.3f) * in(b, -0.3f, -0.1f);
          const uint32_t v = (uint32_t)(cover * 255.0f);
          opx[(size_t)y * kSize + x] = v << 24 | v << 16 | v << 8 | v;
        }
      for (auto& x : ovTex) ctx->UpdateSubresource(x[frames % 3].Get(), 0, nullptr, opx.data(), kSize * 4, 0);
    }
    km->ReleaseSync(0);
    ctx->Flush();
    IVRDriverDirectModeComponent::SubmitLayerPerEye_t l[2] = {};
    for (int e = 0; e < 2; e++) {
      l[e].hTexture = eye[e].rSharedTextureHandles[0];
      l[e].bounds = {0.0f, 0.0f, 1.0f, 1.0f};
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) l[e].mHmdPose.m[i][j] = head.m[i][j];
      l[e].flHmdPosePredictionTimeInSecondsFromNow = (opens > 1 && part == 1 ? 0.006f : 0.025f) + (float)extra / 90.0f;
    }
    proxy->SubmitLayer(l);
    if (overlay) {
      for (int e = 0; e < 2; e++) {
        l[e].hTexture = ovSet[e].rSharedTextureHandles[frames % 3];
        l[e].mHmdPose = ovPose;
        l[e].flHmdPosePredictionTimeInSecondsFromNow = 0.013f;
      }
      proxy->SubmitLayer(l);
    }
    proxy->Present((SharedTextureHandle_t)hSync);
    proxy->PostPresent(nullptr);
    DriverDirectMode_FrameTiming ft{};
    ft.m_nSize = sizeof ft;
    proxy->GetFrameTiming(&ft);
    Sleep(8);  // the app stays below the refresh rate: every Present is doubled
  }
  cfg.dashboardVisible = true;
  ipc.setConfigForTest(cfg, argv[1]);
  proxy->Present((SharedTextureHandle_t)hSync);
  proxy->PostPresent(nullptr);
  printf(good ? "%d frames, all good\n" : "%d frames, the pictures one frame late from %.1f s on\n", frames, sec / 2);
  proxy.reset();  // waits for the writer
  if (overlay) {
    const bool ok = !ovWrong && ovKept > 100 && ovTurned > 20;
    printf("overlay: pose handed on as it was in %u Presents, turned by the test in %u, wrong in %u\nOVERLAY %s\n", ovKept, ovTurned, ovWrong, ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
  }
  return 0;
}
