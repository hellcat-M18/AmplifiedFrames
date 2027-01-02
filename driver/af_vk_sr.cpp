// Shared Vulkan backend for Amplified Frames driver (2026-12-19 SR, 2026-12-20 FG): see af_vk_sr.h.
#include "af_vk_sr.h"

#include "kern_vk_engine.h"
#include "fg_vk_engine.h"
#include "af_gpu_check.h"

#include <cstdarg>
#include <cstdio>
#include <mutex>

namespace af {

namespace {

struct VkSet {
  bool alive = false;
  bool hasMid = false;
  bool hasReal = false;  // SR once per app frame
  int sh = 0;  // 0: RGBA8, 1: BGRA8 (the Shared with that BGRA spec constant)
  uint32_t w = 0, h = 0, ow = 0, oh = 0;
  // SR per-eye state (lazily created when SR is loaded)
  uint32_t srGen = 0;
  std::vector<Engine> es;
  // FG external set (lazily created when FG is loaded)
  uint32_t fgGen = 0;
  int fgSet = -1;
  bool fgForSr = false;
  ImportedImage ring[2][2], mid[2], out[2], real[2][2];
};

// where a submit waits for the shared fence. The barriers that take the shared textures over start from the same stage:
// from TOP_OF_PIPE they would not wait for it (2026-12-31)
constexpr VkPipelineStageFlags kWaitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

int fmtKind(DXGI_FORMAT f) {  // 0 RGBA8, 1 BGRA8, -1 other
  switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return 0;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
      return 1;
    default:
      return -1;
  }
}

}  // namespace

struct VkSr::Impl {
  Ctx c;
  std::mutex qMtx;  // serializes queue submits / waits across worker init threads and Present thread
  VkCommandPool submitPool = VK_NULL_HANDLE;  // dedicated to Present-thread cb[] so srThread_/fgThread_ never collide

  Shared sh[2];
  bool shOn[2] = {};
  bool srOn = false;
  uint32_t srGen = 1;
  std::string model, spv;
  int botMode = 1;
  std::string srPath = "compat", srSpvDir;
  bool srForced = false;  // srPath whatever the stored result says (tests)
  gpucheck::Entry check;  // the stored result for this device (key empty = none)

  std::unique_ptr<fgvk::Ctx> fgCtx;
  std::unique_ptr<fgvk::FgVkEngine> fg;
  bool fgOn = false;
  uint32_t fgGen = 1;
  int fgSlot = 0;

  VkSemaphore sem = VK_NULL_HANDLE;
  VkSemaphore fgSem = VK_NULL_HANDLE;  // optional: D3D12 FG -> Vulkan SR hand-off (parity == 2)
  std::vector<std::unique_ptr<VkSet>> sets;
  static constexpr int kCb = 3;
  VkCommandBuffer cb[kCb] = {};
  VkFence fence[kCb] = {};
  bool pending[kCb] = {};   // submitted, its timestamps not read yet
  int pendingKind[kCb] = {};  // 0 = SR, 1 = FG, 2 = FG+SR
  int cbIdx = 0;
  int lastFgCb = -1;
  bool lastFgCached = false;
  double lastFgStartMs = 0.0, lastFgEndMs = 0.0;
  VkQueryPool qp = VK_NULL_HANDLE;
  LogFn log;

  void logf(const char* fmt, ...) {
    if (!log) return;
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    log(b);
  }

  Shared& shared(int k) {
    if (!shOn[k]) {
      // Shared::init uses c.pool + c.queue inside upload(); guard queue with qMtx.
      std::lock_guard<std::mutex> lk(qMtx);
      sh[k].init(&c, model, spv, true, botMode, k == 1, /*dirIn=*/true, /*dirOut=*/true, /*skipLoad=*/true);
      shOn[k] = true;
    }
    return sh[k];
  }

  void ensureSetSr(VkSet& s) {
    if (!srOn) kvkFail("VkSr: SR engine not loaded");
    if (s.srGen == srGen && s.es.size() == 2) return;
    for (auto& e : s.es) e.destroy();
    s.es.clear();
    Shared& shK = shared(s.sh);
    s.es.resize(2);
    std::lock_guard<std::mutex> lk(qMtx);  // Engine::init uses c.pool + c.queue, as Shared::init does
    for (int e = 0; e < 2; e++) {
      s.es[e].init(&shK, s.w, s.h, s.ow, s.oh);
      if (s.hasReal)
        s.es[e].setDirectIo(s.ring[e][0].view, s.ring[e][1].view, s.real[e][0].view, VK_NULL_HANDLE, s.real[e][1].view);
      else
        s.es[e].setDirectIo(s.ring[e][0].view, s.ring[e][1].view, s.out[e].view,
                            s.hasMid ? s.mid[e].view : VK_NULL_HANDLE);
    }
    s.srGen = srGen;
  }

  void ensureSetFg(VkSet& s, bool forSr) {
    if (!fgOn || !fg) kvkFail("VkSr: FG engine not loaded");
    if (s.fgSet >= 0 && s.fgGen == fgGen && s.fgForSr == forSr) return;
    if (s.fgSet >= 0 && s.fgGen == fgGen) {
      fg->releaseExternalSet(s.fgSet);
      s.fgSet = -1;
    }
    VkImageView rv[2][2] = {{s.ring[0][0].view, s.ring[0][1].view}, {s.ring[1][0].view, s.ring[1][1].view}};
    const bool toMid = forSr && !s.hasReal;
    VkImageView ov[2] = {toMid ? s.mid[0].view : s.out[0].view, toMid ? s.mid[1].view : s.out[1].view};
    uint32_t outW = toMid ? s.w : s.ow;
    uint32_t outH = toMid ? s.h : s.oh;
    VkImageView re[2][2] = {{s.real[0][0].view, s.real[0][1].view}, {s.real[1][0].view, s.real[1][1].view}};
    s.fgSet = fg->addExternalSet(rv, ov, outW, outH, forSr && s.hasReal ? re : nullptr);
    s.fgGen = fgGen;
    s.fgForSr = forSr;
  }

  void destroySet(VkSet& s) {
    if (!s.alive) return;
    for (auto& e : s.es) e.destroy();
    s.es.clear();
    if (s.fgSet >= 0 && fg && s.fgGen == fgGen) fg->releaseExternalSet(s.fgSet);
    s.fgSet = -1;
    s.fgGen = 0;
    s.srGen = 0;
    for (auto& r : s.ring)
      for (auto& i : r) i.destroy(c.dev);
    for (auto& r : s.real)
      for (auto& i : r) i.destroy(c.dev);
    for (auto& i : s.mid) i.destroy(c.dev);
    for (auto& i : s.out) i.destroy(c.dev);
    s.hasMid = s.hasReal = false;
    s.alive = false;
  }
};

VkSr::VkSr() : d_(std::make_unique<Impl>()) {}

VkSr::~VkSr() {
  if (!d_ || !d_->c.dev) return;
  Impl& d = *d_;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    vkDeviceWaitIdle(d.c.dev);
  }
  for (auto& s : d.sets)
    if (s) d.destroySet(*s);
  if (d.fg) { d.fg->destroy(); d.fg.reset(); }
  if (d.fgCtx) { d.fgCtx->destroy(); d.fgCtx.reset(); }
  d.fgOn = false;
  for (int k = 0; k < 2; k++)
    if (d.shOn[k]) d.sh[k].destroy();
  d.srOn = false;
  for (int i = 0; i < Impl::kCb; i++)
    if (d.fence[i]) vkDestroyFence(d.c.dev, d.fence[i], nullptr);
  if (d.qp) vkDestroyQueryPool(d.c.dev, d.qp, nullptr);
  if (d.submitPool) vkDestroyCommandPool(d.c.dev, d.submitPool, nullptr);
  if (d.fgSem) vkDestroySemaphore(d.c.dev, d.fgSem, nullptr);
  if (d.sem) vkDestroySemaphore(d.c.dev, d.sem, nullptr);
  d.c.destroy();
}

void VkSr::init(const LUID& luid, HANDLE fenceNt, const std::string& modelDir, const std::string& spvDir, LogFn log,
                HANDLE fgFenceNt, int queueMode) {
  Impl& d = *d_;
  d.log = std::move(log);
  d.c.coopMatGate = [&d](VkPhysicalDevice pd) {
    if (d.srForced) return d.srPath == "matrix";
    const std::string key = gpucheck::deviceKey(pd);
    const auto all = gpucheck::loadResults(gpucheck::resultPath());
    if (const auto* e = gpucheck::find(all, key, gpucheck::shaderHash(d.srSpvDir))) d.check = *e;
    return d.srPath == "matrix" && d.check.matrix == "ok";
  };
  d.c.init(&luid, queueMode);
  d.logf("VkSr: SR path %s (%s)", d.c.useCoopMat ? "matrix" : "compat",
         d.srForced ? "forced" : d.c.useCoopMat ? "verified" : d.srPath == "matrix" ? "matrix chosen, not verified on this GPU driver" : "chosen");
  d.logf("VkSr: queue family %u (%s), global priority %s", d.c.qfam,
         d.c.computeOnlyQueue ? "async compute" : "graphics+compute", d.c.queuePriority);

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = d.c.qfam;
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VK(vkCreateCommandPool(d.c.dev, &pci, nullptr, &d.submitPool));

  VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &sti;
  VK(vkCreateSemaphore(d.c.dev, &sci, nullptr, &d.sem));
  auto impSem = (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(d.c.dev, "vkImportSemaphoreWin32HandleKHR");
  if (!impSem) kvkFail("no vkImportSemaphoreWin32HandleKHR");
  VkImportSemaphoreWin32HandleInfoKHR isi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
  isi.semaphore = d.sem;
  isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
  isi.handle = fenceNt;
  VK(impSem(d.c.dev, &isi));
  if (fgFenceNt) {
    VK(vkCreateSemaphore(d.c.dev, &sci, nullptr, &d.fgSem));
    VkImportSemaphoreWin32HandleInfoKHR fsi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
    fsi.semaphore = d.fgSem;
    fsi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
    fsi.handle = fgFenceNt;
    VK(impSem(d.c.dev, &fsi));
  }
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = d.submitPool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = Impl::kCb;
  VK(vkAllocateCommandBuffers(d.c.dev, &cai, d.cb));
  for (int i = 0; i < Impl::kCb; i++) {
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK(vkCreateFence(d.c.dev, &fci, nullptr, &d.fence[i]));
  }
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  // Per submit slot i (base = 8*i): [0]=whole begin, [1]=whole end (used by lastFgTimes), [2]=FG begin, [3]=FG end,
  // [4]=SR begin, [5]=SR end, [6..7] unused. FG-only and SR-only spans are measured inside the shared-fence wait.
  qpi.queryCount = 8 * Impl::kCb;
  VK(vkCreateQueryPool(d.c.dev, &qpi, nullptr, &d.qp));

  if (!modelDir.empty() && !spvDir.empty()) initSr(modelDir, spvDir);
}

void VkSr::setSrPath(const std::string& path, const std::string& srSpvDir) {
  d_->srForced = path.rfind("force-", 0) == 0;
  const std::string p = d_->srForced ? path.substr(6) : path;
  d_->srPath = p == "matrix" ? p : "compat";
  d_->srSpvDir = srSpvDir;
}
bool VkSr::hasIntDot() const { return d_ && d_->c.dev && d_->c.hasIntDot; }
bool VkSr::srLoaded() const { return d_ && d_->srOn; }
bool VkSr::fgLoaded() const { return d_ && d_->fgOn; }

void VkSr::initSr(const std::string& modelDir, const std::string& spvDir) {
  Impl& d = *d_;
  if (d.srOn) unloadSr();
  d.model = modelDir + "\\model.kvk";
  d.spv = spvDir;
  {
    std::ifstream mf(pathOf(d.model), std::ios::binary);
    int32_t h[16] = {};
    mf.read((char*)h, sizeof h);
    if (!mf) kvkFail("cannot read %s", d.model.c_str());
    if (!d.srForced && d.check.sr == "none") kvkFail("SR does not work on this GPU: %s", d.check.reason.c_str());
    bool matrix = d.c.useCoopMat;
    if (matrix && !d.srForced) {  // another model than the checked ones: other pipelines
      const std::string mh = gpucheck::modelHash(d.model);
      matrix = std::find(d.check.models.begin(), d.check.models.end(), mh) != d.check.models.end();
      if (!matrix) d.logf("VkSr: this model was not verified: SR path compat");
    }
    d.botMode = !matrix ? 3 : h[11] ? 2 : 1;  // qat8 models: the int8 3x3
  }
  d.shared(0);  // loads the weights and builds the pipelines now (the worker thread), not on the first frame
  d.srGen++;
  d.srOn = true;
}

void VkSr::unloadSr() {
  Impl& d = *d_;
  if (!d.c.dev || (!d.srOn && !d.shOn[0] && !d.shOn[1])) return;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    vkDeviceWaitIdle(d.c.dev);
  }
  for (auto& s : d.sets) {
    if (!s) continue;
    for (auto& e : s->es) e.destroy();
    s->es.clear();
    s->srGen = 0;
  }
  for (int k = 0; k < 2; k++) {
    if (d.shOn[k]) {
      d.sh[k].destroy();
      d.shOn[k] = false;
    }
  }
  d.srOn = false;
  d.srGen++;
}

void VkSr::initFg(const std::string& modelPath, int w, int h, float staticRule, const std::string& spvDir) {
  Impl& d = *d_;
  if (!d.c.hasIntDot) kvkFail("VkSr: Vulkan device lacks shaderIntegerDotProduct");
  if (d.fgOn) unloadFg();
  auto fctx = std::make_unique<fgvk::Ctx>();
  fctx->adoptDevice(d.c.phys, d.c.dev, d.c.queue, d.c.qfam, d.c.tsPeriod, &d.qMtx);
  auto eng = std::make_unique<fgvk::FgVkEngine>();
  eng->cfg.modelPath = modelPath;
  eng->cfg.spvDir = spvDir;
  eng->cfg.W = w;
  eng->cfg.H = h;
  eng->cfg.eyes = 2;
  eng->cfg.featCache = false;  // half-rate pairs need not share a frame (matches D3D12Stage::startFg)
  eng->cfg.skipInternalTextures = true;
  if (staticRule >= 0.0f) eng->cfg.rule = staticRule;
  eng->load();
  eng->init(fctx.get());
  d.fgCtx = std::move(fctx);
  d.fg = std::move(eng);
  d.fgSlot = 0;
  d.fgGen++;
  d.fgOn = true;
}

void VkSr::unloadFg() {
  Impl& d = *d_;
  if (!d.c.dev || !d.fg) return;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    vkDeviceWaitIdle(d.c.dev);
  }
  for (auto& s : d.sets) {
    if (!s) continue;
    s->fgSet = -1;
    s->fgGen = 0;
    s->fgForSr = false;
  }
  d.fg->destroy();
  d.fg.reset();
  if (d.fgCtx) {
    d.fgCtx->destroy();
    d.fgCtx.reset();
  }
  d.fgOn = false;
  d.fgGen++;
}

std::string VkSr::describe() const {
  if (!d_->srOn || !d_->shOn[0]) return "(SR not loaded)";
  const Model& m = d_->sh[0].m;
  char b[160];
  snprintf(b, sizeof b, "f4 %d, n_bot %d, sub %d, taa %d, mfsr_k %d, taps %d, 3x3 %s, inAa %d", m.f4, m.nBot, m.sub, m.taa, m.mfsrK,
           m.taps, d_->botMode == 2 ? "int8" : d_->botMode == 3 ? "fp16 compat" : "fp16", m.inAa);
  return b;
}

std::string VkSr::describeFg() const {
  if (!d_->fgOn || !d_->fg) return "(FG not loaded)";
  const auto& g = *d_->fg;
  char b[192];
  snprintf(b, sizeof b, "network %dx%d, %.1f MB GPU, rule %.3f", g.W, g.H,
           (double)g.totalGpuBytes / (1024.0 * 1024.0), g.rule);
  return b;
}

int VkSr::addSet(HANDLE ring[2][2], HANDLE out[2], uint32_t w, uint32_t h, uint32_t outW, uint32_t outH,
                 DXGI_FORMAT fmt, HANDLE mid[2], HANDLE (*real)[2]) {
  Impl& d = *d_;
  const int k = fmtKind(fmt);
  if (k < 0) {
    d.logf("VkSr: texture format %d not supported (RGBA8 / BGRA8 only)", (int)fmt);
    return -1;
  }
  auto s = std::make_unique<VkSet>();
  s->sh = k;
  s->w = w; s->h = h; s->ow = outW; s->oh = outH;
  const VkFormat vf = k == 1 ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
  s->alive = true;
  try {
    for (int e = 0; e < 2; e++) {
      for (int p = 0; p < 2; p++)
        s->ring[e][p] = importD3D11Texture(d.c, ring[e][p], w, h, vf,
                                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true);
      for (int p = 0; real && p < 2; p++) {
        s->real[e][p] = importD3D11Texture(d.c, real[e][p], outW, outH, vf, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, true);
        s->hasReal = true;
      }
      if (mid && mid[0] && mid[1]) {
        // STORAGE_BIT lets Vulkan FG write mid directly; SAMPLED_BIT lets Vulkan SR read it.
        s->mid[e] = importD3D11Texture(d.c, mid[e], w, h, vf,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true);
        s->hasMid = true;
      }
      s->out[e] = importD3D11Texture(d.c, out[e], outW, outH, vf,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, true);
    }
    if (d.srOn) d.ensureSetSr(*s);
  } catch (...) {
    d.destroySet(*s);
    throw;
  }
  for (size_t i = 0; i < d.sets.size(); i++)
    if (!d.sets[i]) {
      d.sets[i] = std::move(s);
      return (int)i;
    }
  d.sets.push_back(std::move(s));
  return (int)d.sets.size() - 1;
}

void VkSr::releaseSet(int set) {
  Impl& d = *d_;
  if (set < 0 || set >= (int)d.sets.size() || !d.sets[set]) return;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    vkDeviceWaitIdle(d.c.dev);
  }
  d.destroySet(*d.sets[set]);
  d.sets[set].reset();
}

void VkSr::waitIdle() {
  if (!d_->c.dev) return;
  std::lock_guard<std::mutex> lk(d_->qMtx);
  vkDeviceWaitIdle(d_->c.dev);
}

bool VkSr::submit(int set, int parity, uint64_t waitValue, uint64_t signalValue, const float m[2][9], bool reset,
                  float jx, float jy, uint64_t fgWaitValue, float rcas) {
  Impl& d = *d_;
  if (!d.srOn || set < 0 || set >= (int)d.sets.size() || !d.sets[set]) return false;
  VkSet& s = *d.sets[set];
  const bool useMid = parity == 2;
  const int inSlot = useMid ? 2 : (parity & 1);
  if (useMid && !s.hasMid) {
    d.logf("VkSr: parity 2 (FG mid) requested on set %d without mid textures", set);
    return false;
  }
  if (fgWaitValue && !d.fgSem) {
    d.logf("VkSr: fgWaitValue given without FG fence imported");
    return false;
  }
  d.ensureSetSr(s);
  const int i = d.cbIdx;
  d.cbIdx = (d.cbIdx + 1) % Impl::kCb;
  if (vkWaitForFences(d.c.dev, 1, &d.fence[i], VK_TRUE, 100ull * 1000 * 1000) != VK_SUCCESS) {
    d.logf("VkSr: frame %d still in flight after 100 ms", i);
    return false;
  }
  pollTimestampsImpl();
  VK(vkResetFences(d.c.dev, 1, &d.fence[i]));
  VkCommandBuffer cb = d.cb[i];
  VK(vkResetCommandBuffer(cb, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cb, &bi));
  vkCmdResetQueryPool(cb, d.qp, 8 * i, 8);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i);
  const uint32_t EXT = VK_QUEUE_FAMILY_EXTERNAL, Q = d.c.qfam;
  auto outImg = [&](int e) { return s.hasReal ? s.real[e][inSlot].img : s.out[e].img; };
  for (int e = 0; e < 2; e++) {
    s.es[e].ringCur = inSlot;
    s.es[e].rcasBoost = rcas;
    VkImage inImg = useMid ? s.mid[e].img : s.ring[e][inSlot].img;
    imgBarrier(cb, inImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
               VK_ACCESS_SHADER_READ_BIT, kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    imgBarrier(cb, outImg(e), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
               VK_ACCESS_SHADER_WRITE_BIT, kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (s.es[e].s->m.mfsrK) {
      const float sx = (float)s.w / (float)s.ow;
      const float sy = (float)s.h / (float)s.oh;
      const float mIn[9] = {
          m[e][0], m[e][1] * (sx / sy), m[e][2] * sx,
          m[e][3] * (sy / sx), m[e][4], m[e][5] * sy,
          m[e][6] / sx, m[e][7] / sy, m[e][8],
      };
      s.es[e].setMfsr(mIn, reset, jx, jy);
    } else {
      s.es[e].setMotion(m[e], true, reset, jx, jy);
    }
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i + 4);  // SR only begin
  recordEyes(cb, s.es, true);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 5);  // SR only end
  // Fill the unused FG span queries too: vkGetQueryPoolResults over 6 slots returns VK_NOT_READY if even one of
  // them is only reset (never written), which used to make single-mode timings unreadable.
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i + 2);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 3);
  for (int e = 0; e < 2; e++) {
    VkImage inImg = useMid ? s.mid[e].img : s.ring[e][inSlot].img;
    imgBarrier(cb, inImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
               VK_ACCESS_SHADER_READ_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    imgBarrier(cb, outImg(e), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
               VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 1);
  VK(vkEndCommandBuffer(cb));
  VkSemaphore waitSem = fgWaitValue ? d.fgSem : d.sem;
  uint64_t waitVal = fgWaitValue ? fgWaitValue : waitValue;
  VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  tsi.waitSemaphoreValueCount = 1;
  tsi.pWaitSemaphoreValues = &waitVal;
  tsi.signalSemaphoreValueCount = 1;
  tsi.pSignalSemaphoreValues = &signalValue;
  VkPipelineStageFlags ws = kWaitStage | VK_PIPELINE_STAGE_TRANSFER_BIT;  // transfer: Engine::preFrame's buffer update
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &tsi;
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &waitSem;
  si.pWaitDstStageMask = &ws;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &d.sem;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    VK(vkQueueSubmit(d.c.queue, 1, &si, d.fence[i]));
  }
  d.pending[i] = true;
  d.pendingKind[i] = 0;
  for (auto& e : s.es) e.advance();
  return true;
}

bool VkSr::submitFg(int set, int parity, float alpha, uint64_t waitValue, uint64_t signalValue, bool thenSr,
                    const float m[2][9], bool reset, float jx, float jy, float rcas, const Once* once) {
  Impl& d = *d_;
  if (!d.fgOn || !d.fg || set < 0 || set >= (int)d.sets.size() || !d.sets[set]) return false;
  VkSet& s = *d.sets[set];
  if (thenSr && (!d.srOn || !(s.hasReal ? once != nullptr : s.hasMid))) {
    d.logf("VkSr: FG+SR requested without SR engine or mid textures (set %d)", set);
    return false;
  }
  const bool srFirst = thenSr && s.hasReal, toMid = thenSr && !s.hasReal;
  d.ensureSetFg(s, thenSr);
  if (thenSr) d.ensureSetSr(s);

  const int i = d.cbIdx;
  d.cbIdx = (d.cbIdx + 1) % Impl::kCb;
  if (vkWaitForFences(d.c.dev, 1, &d.fence[i], VK_TRUE, 100ull * 1000 * 1000) != VK_SUCCESS) {
    d.logf("VkSr: FG frame %d still in flight after 100 ms", i);
    return false;
  }
  pollTimestampsImpl();
  VK(vkResetFences(d.c.dev, 1, &d.fence[i]));
  VkCommandBuffer cb = d.cb[i];
  VK(vkResetCommandBuffer(cb, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cb, &bi));
  vkCmdResetQueryPool(cb, d.qp, 8 * i, 8);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i);

  const uint32_t EXT = VK_QUEUE_FAMILY_EXTERNAL, Q = d.c.qfam;
  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      imgBarrier(cb, s.ring[e][p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
                 VK_ACCESS_SHADER_READ_BIT, kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    for (int p = 0; srFirst && p < 2; p++)
      imgBarrier(cb, s.real[e][p].img, p == (parity & 1) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                 EXT, Q, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                 kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (toMid)
      imgBarrier(cb, s.mid[e].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
                 VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                 kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    imgBarrier(cb, s.out[e].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
               VK_ACCESS_SHADER_WRITE_BIT, kWaitStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }

  // Record FG pass into mid (if thenSr) or out directly (FG-only, and SR once).
  auto recordFg = [&] {
    const int fSlot = d.fgSlot;
    d.fgSlot ^= 1;
    fgvk::FgVkEngine::Once o;
    if (srFirst) {
      memcpy(o.prevUv, once->prevUv, sizeof o.prevUv);
      o.turned = once->turned;
      o.w = s.ow, o.h = s.oh;
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i + 2);  // FG only begin
    d.fg->recordInto(cb, fSlot, parity, /*ingest=*/true, alpha, /*doComposite=*/true, /*pair=*/0,
                     s.fgSet, thenSr ? s.w : s.ow, thenSr ? s.h : s.oh, /*recordTimestamps=*/false, srFirst ? &o : nullptr);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 3);  // FG only end
  };
  if (!srFirst) recordFg();

  if (thenSr) {
    // Same-queue, same-command-buffer barrier: FG write to mid -> SR read from mid (zero cross-API fence!)
    if (!srFirst) fgvk::FgVkEngine::memBarrier(cb);
    for (int e = 0; e < 2; e++) {
      s.es[e].ringCur = srFirst ? (parity & 1) : 2;  // the real frame, or the mid slot
      s.es[e].rcasBoost = rcas;
      if (s.es[e].s->m.mfsrK) {
        const float sx = (float)s.w / (float)s.ow;
        const float sy = (float)s.h / (float)s.oh;
        const float mIn[9] = {
            m[e][0], m[e][1] * (sx / sy), m[e][2] * sx,
            m[e][3] * (sy / sx), m[e][4], m[e][5] * sy,
            m[e][6] / sx, m[e][7] / sy, m[e][8],
        };
        s.es[e].setMfsr(mIn, reset, jx, jy);
      } else {
        s.es[e].setMotion(m[e], true, reset, jx, jy);
      }
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i + 4);  // SR only begin (after FG)
    recordEyes(cb, s.es, true);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 5);  // SR only end
    if (srFirst) {
      fgvk::FgVkEngine::memBarrier(cb);  // SR write to real -> FG's composite reads it
      recordFg();
    }
  } else {
    // Fill the unused SR span queries too so a 6-slot vkGetQueryPoolResults never returns VK_NOT_READY.
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, 8 * i + 4);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 5);
  }

  for (int e = 0; e < 2; e++) {
    for (int p = 0; p < 2; p++)
      imgBarrier(cb, s.ring[e][p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                 VK_ACCESS_SHADER_READ_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    for (int p = 0; srFirst && p < 2; p++)
      imgBarrier(cb, s.real[e][p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    if (toMid)
      imgBarrier(cb, s.mid[e].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    imgBarrier(cb, s.out[e].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
               VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  }

  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, 8 * i + 1);
  VK(vkEndCommandBuffer(cb));

  VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  tsi.waitSemaphoreValueCount = 1;
  tsi.pWaitSemaphoreValues = &waitValue;
  tsi.signalSemaphoreValueCount = 1;
  tsi.pSignalSemaphoreValues = &signalValue;
  VkPipelineStageFlags ws = kWaitStage | VK_PIPELINE_STAGE_TRANSFER_BIT;  // transfer: Engine::preFrame's buffer update
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &tsi;
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &d.sem;
  si.pWaitDstStageMask = &ws;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &d.sem;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  {
    std::lock_guard<std::mutex> lk(d.qMtx);
    VK(vkQueueSubmit(d.c.queue, 1, &si, d.fence[i]));
  }
  d.pending[i] = true;
  d.pendingKind[i] = thenSr ? 2 : 1;
  d.lastFgCb = i;
  d.lastFgCached = false;
  if (thenSr) {
    for (auto& e : s.es) e.advance();
  }
  return true;
}

void VkSr::pollGpuTimes() {
  pollTimestampsImpl();
}

void VkSr::pollTimestampsImpl() {
  Impl& d = *d_;
  if (!d.c.dev || !d.qp) return;
  for (int i = 0; i < Impl::kCb; i++) {
    if (!d.pending[i]) continue;
    if (vkGetFenceStatus(d.c.dev, d.fence[i]) != VK_SUCCESS) continue;
    uint64_t t[6] = {};
    if (vkGetQueryPoolResults(d.c.dev, d.qp, 8 * i, 6, sizeof t, t, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
      continue;
    const double nsPerTick = (double)d.c.tsPeriod * 1e-6;
    const double totalMs = (double)(t[1] - t[0]) * nsPerTick;
    const double fgPureMs = (t[3] > t[2]) ? (double)(t[3] - t[2]) * nsPerTick : 0.0;
    const double srPureMs = (t[5] > t[4]) ? (double)(t[5] - t[4]) * nsPerTick : 0.0;
    if (d.pendingKind[i] == 0) {
      lastGpuMs_ = totalMs;
      if (srPureMs > 0.0) lastSrPureMs_ = srPureMs;
    } else if (d.pendingKind[i] == 1) {
      lastFgGpuMs_ = totalMs;
      if (fgPureMs > 0.0) lastFgPureMs_ = fgPureMs;
    } else {
      lastFgSrGpuMs_ = totalMs;
      if (fgPureMs > 0.0) lastFgPureMs_ = fgPureMs;
      if (srPureMs > 0.0) lastSrPureMs_ = srPureMs;
    }
    d.pending[i] = false;
  }
}

bool VkSr::lastFgTimes(double& startQpcMs, double& endQpcMs) {
#ifdef _WIN32
  Impl& d = *d_;
  pollTimestampsImpl();
  if (d.lastFgCb < 0 || !d.c.dev || !d.c.fnCalibratedTs) return false;
  if (d.lastFgCached) {
    startQpcMs = d.lastFgStartMs;
    endQpcMs = d.lastFgEndMs;
    return true;
  }
  const int idx = d.lastFgCb;
  if (vkGetFenceStatus(d.c.dev, d.fence[idx]) != VK_SUCCESS) return false;
  uint64_t t[2] = {};
  if (vkGetQueryPoolResults(d.c.dev, d.qp, 8 * idx, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return false;
  VkCalibratedTimestampInfoKHR infos[2] = {
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, VK_TIME_DOMAIN_DEVICE_KHR},
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR},
  };
  uint64_t cal[2] = {}, maxDev = 0;
  if (d.c.fnCalibratedTs(d.c.dev, 2, infos, cal, &maxDev) != VK_SUCCESS) return false;
  LARGE_INTEGER qf{};
  if (!QueryPerformanceFrequency(&qf) || !qf.QuadPart) return false;
  const double qpcNowMs = (double)cal[1] * 1000.0 / (double)qf.QuadPart;
  const double nsPerTick = (double)d.c.tsPeriod * 1e-6;
  d.lastFgStartMs = qpcNowMs + (double)(int64_t)(t[0] - cal[0]) * nsPerTick;
  d.lastFgEndMs = qpcNowMs + (double)(int64_t)(t[1] - cal[0]) * nsPerTick;
  d.lastFgCached = true;
  const double gpuMs = (double)(t[1] - t[0]) * nsPerTick;
  if (d.pendingKind[idx] == 1) lastFgGpuMs_ = gpuMs;
  else if (d.pendingKind[idx] == 2) lastFgSrGpuMs_ = gpuMs;
  startQpcMs = d.lastFgStartMs;
  endQpcMs = d.lastFgEndMs;
  return true;
#else
  (void)startQpcMs; (void)endQpcMs;
  return false;
#endif
}

}  // namespace af
