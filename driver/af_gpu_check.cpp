// af_gpu_check.exe (2026-12-29): finds out what works on each GPU and writes gpu_check.json (af_gpu_check.h).
//   af_gpu_check [--force] [--matrix] [--out <json>] --spv <kern_vk_spv dir> --model <model.kvk> [--model ...]
// Without --matrix (each start of the GUI): SR's compat path, a few seconds, nothing when the stored result still fits. Says
// "<GPU>: matrix path to be verified" when there is no result for this GPU, driver, shaders and models: the GUI then checks it.
// With it (the GUI's popup): that path too, about 25 s, with lines "PROGRESS <0..1>" on stdout.
// Exit code: 0 = the file is up to date, 1 = failed (nothing usable written), 3 = another check is running.
//
// Each trial is a child process (--child compat|matrix|soak), so that a crash or a hang in the graphics driver ends only
// that child:
//   compat  the plain fp16 path on a device without the extension, as the driver creates it: finishes, and the picture
//           is close to a bilinear enlargement of the input
//   matrix  the cooperative matrix pipelines with the driver's settings, then both paths on the same frames: the same
//           picture, and not slower
//   soak    the matrix path as in use (90 fps, pauses) for 20 s: the same input must give the same result throughout
// "failed" is written before the matrix trials start: whatever ends them, the path stays unused.
// AF_GPU_CHECK_FAULT=crash|hang|wrong|slow|compat|compathang|pipeline|die|late|latesmall|unsupported makes a trial fail on purpose (tests; die = the parent
// ends during the matrix trial, late / latesmall = NaN / small errors some seconds into the soak).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include <cstdlib>
#include <cstring>
#include <string>

// The step a trial is at, for a crash or a hang (childStep below). The engine's calls into the graphics driver that are most
// likely to fail are caught here, so that the engine itself needs nothing for it; a pipeline is named by its entry point.
void childStep(const char* what, const char* name = "");
inline VkResult tracedCreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* o) {
  childStep("vkCreateInstance");
  return vkCreateInstance(ci, a, o);
}
inline VkResult tracedCreateDevice(VkPhysicalDevice p, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* o) {
  childStep("vkCreateDevice");
  return vkCreateDevice(p, ci, a, o);
}
inline VkResult tracedCreatePipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo* ci,
                                      const VkAllocationCallbacks* a, VkPipeline* o) {
  childStep("pipeline", ci->stage.pName);
  const char* f = getenv("AF_GPU_CHECK_FAULT");
  VkComputePipelineCreateInfo bad = *ci;
  if (f && !strcmp(f, "pipeline")) {  // a crash inside the graphics driver's DLL
    bad.stage.module = (VkShaderModule)0x10;
    ci = &bad;
  }
  const VkResult r = vkCreateComputePipelines(d, c, n, ci, a, o);
  childStep("after pipeline", ci->stage.pName);
  return r;
}
#define vkCreateInstance tracedCreateInstance
#define vkCreateDevice tracedCreateDevice
#define vkCreateComputePipelines tracedCreatePipelines
#include "kern_vk_engine.h"

#include "af_gpu_check.h"

#include <chrono>
#include <functional>
#include <memory>
#include <random>
#include <thread>

#include <intrin.h>

using namespace af::gpucheck;

namespace {

constexpr DWORD kTimeoutMs = 45000;
constexpr double kSlower = 1.03;  // matrix is kept unless it takes this much longer than compat

std::string fault() {
  const char* f = getenv("AF_GPU_CHECK_FAULT");
  return f ? f : "";
}

struct Args {
  bool force = false, matrix = false;
  std::string out, spv, child, luid, result;
  std::vector<std::string> models;
};

// ---- the trials -----------------------------------------------------------------------------------------------------

/** A shaded scene with slanted edges and a disc, moved by (dx, dy). */
std::vector<uint8_t> picture(uint32_t W, uint32_t H, float dx, float dy) {
  std::vector<uint8_t> v((size_t)W * H * 4);
  for (uint32_t y = 0; y < H; y++)
    for (uint32_t x = 0; x < W; x++) {
      const float u = (x + dx) / W, t = (y + dy) / H;
      float r = 0.25f + 0.5f * u, g = 0.3f + 0.4f * t, b = 0.6f - 0.3f * u * t;
      if (std::fmod(u * 6.0f + t * 2.0f + 8.0f, 1.0f) < 0.3f) { r *= 0.45f; g *= 0.55f; b *= 0.7f; }
      const float cx = u - 0.55f, cy = t - 0.5f;
      if (cx * cx + cy * cy < 0.04f) { r = 0.9f; g = 0.75f - 0.5f * t; b = 0.2f + 0.4f * u; }
      uint8_t* p = &v[((size_t)y * W + x) * 4];
      p[0] = (uint8_t)(r * 255.0f + 0.5f); p[1] = (uint8_t)(g * 255.0f + 0.5f); p[2] = (uint8_t)(b * 255.0f + 0.5f); p[3] = 255;
    }
  return v;
}

constexpr float kPanX = 1.5f, kPanY = 0.4f;

void setMotion(Engine& e, int f) {
  if (!e.s->m.mfsrK) return;
  const float m[9] = {1, 0, kPanX, 0, 1, kPanY, 0, 0, 1};
  auto halton = [](int i, int b) { double s = 1, r = 0; while (i > 0) { s /= b; r += s * (i % b); i /= b; } return r; };
  e.setMfsr(m, f == 0, (float)(halton(f % 8 + 1, 2) - 0.5), (float)(halton(f % 8 + 1, 3) - 0.5));
}

std::vector<uint8_t> runFrame(Ctx& c, Engine& e, const std::vector<uint8_t>& in, int f) {
  c.upload(e.in, in.data(), in.size());
  setMotion(e, f);
  VkCommandBuffer cb = c.begin();
  e.record(cb);
  c.submitWait(cb);
  e.advance();
  std::vector<uint8_t> o((size_t)e.OW * e.OH * 4);
  c.download(e.out, o.data(), o.size());
  return o;
}

struct Diff { double mean = 0, over = 0; };  // of 255; share of values more than 8 apart
Diff compare(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  double s = 0, n = 0, over = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (i % 4 == 3) continue;
    const int d = std::abs((int)a[i] - (int)b[i]);
    s += d; over += d > 8; n++;
  }
  return {s / n, over / n};
}

std::vector<uint8_t> bilinear(const std::vector<uint8_t>& in, uint32_t W, uint32_t H, uint32_t OW, uint32_t OH) {
  std::vector<uint8_t> o((size_t)OW * OH * 4);
  for (uint32_t y = 0; y < OH; y++)
    for (uint32_t x = 0; x < OW; x++) {
      const float sx = std::clamp((x + 0.5f) * W / OW - 0.5f, 0.0f, W - 1.0f), sy = std::clamp((y + 0.5f) * H / OH - 0.5f, 0.0f, H - 1.0f);
      const uint32_t x0 = (uint32_t)sx, y0 = (uint32_t)sy, x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
      const float fx = sx - x0, fy = sy - y0;
      for (int k = 0; k < 4; k++) {
        auto at = [&](uint32_t xx, uint32_t yy) { return (float)in[((size_t)yy * W + xx) * 4 + k]; };
        o[((size_t)y * OW + x) * 4 + k] = (uint8_t)((at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) +
                                                    (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy + 0.5f);
      }
    }
  return o;
}

/** Median GPU ms of one eye's frame per path, the paths taking turns (another program's load then hits both alike). */
std::vector<double> timePaths(Ctx& c, std::vector<Shared*> paths) {
  const uint32_t W = 1344, H = 1344, OW = 1904, OH = 1904;
  const auto in = picture(W, H, 0, 0);
  std::vector<std::unique_ptr<Engine>> es;
  for (auto* s : paths) {
    es.push_back(std::make_unique<Engine>());
    es.back()->init(s, W, H, OW, OH);
    c.upload(es.back()->in, in.data(), in.size());
  }
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
  VkQueryPool qp;
  VK(vkCreateQueryPool(c.dev, &qpi, nullptr, &qp));
  std::vector<std::vector<double>> ms(paths.size());
  for (int f = 0; f < 50; f++)
    for (size_t k = 0; k < es.size(); k++) {
      setMotion(*es[k], f);
      VkCommandBuffer cb = c.begin();
      vkCmdResetQueryPool(cb, qp, 0, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
      es[k]->record(cb);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
      c.submitWait(cb);
      es[k]->advance();
      uint64_t t[2] = {};
      VK(vkGetQueryPoolResults(c.dev, qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (f >= 10) ms[k].push_back((double)(t[1] - t[0]) * c.tsPeriod * 1e-6);
    }
  vkDestroyQueryPool(c.dev, qp, nullptr);
  for (auto& e : es) e->destroy();
  std::vector<double> med;
  for (auto& v : ms) { std::sort(v.begin(), v.end()); med.push_back(v[v.size() / 2]); }
  return med;
}

/** The matrix path as a headset uses it: both eyes at 90 fps for kSoakS, the later part with SR's pauses. On an RTX 5080
    the results broke some seconds in, for tenths of a second at a time, after the few frames of the other trial had been
    right (2026-12-31, WORKLOG). The input never changes, so the network's output must not either: every frame's is read
    back and compared with an early one. "" = right throughout, else what happened; stats: what was looked at. */
constexpr double kSoakS = 20, kSteadyS = 7, kFrameS = 1.0 / 90.0;

std::string soak(Ctx& c, const std::string& model, const std::string& spv, std::string& stats) {
  using Clock = std::chrono::steady_clock;
  const uint32_t W = 1920, H = 1920, OW = 2712, OH = 2712;
  constexpr int N = 3;  // frames in flight
  c.testUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  Shared s;
  s.init(&c, model, spv, true, 1, false, true, true, true);
  if (!s.m.mfsrK) { s.destroy(); c.testUsage = 0; return ""; }  // older models: not what the driver uses
  Img in[2], out[2];
  std::vector<Engine> es(2);
  const auto pic = picture(W, H, 0, 0);
  Buf up = c.buffer(pic.size(), false);
  c.upload(up, pic.data(), pic.size());
  const uint32_t layers = 3;
  for (int e = 0; e < 2; e++) {
    in[e] = makeArrayImage(&c, W, H, 1, VK_FORMAT_R8G8B8A8_UNORM);
    out[e] = makeArrayImage(&c, OW, OH, 1, VK_FORMAT_R8G8B8A8_UNORM);
    VkCommandBuffer cb = c.begin();
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; r.imageExtent = {W, H, 1};
    vkCmdCopyBufferToImage(cb, up.b, in[e].img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    c.submitWait(cb);
    es[e].init(&s, W, H, OW, OH);
    es[e].setDirectIo(in[e].view, in[e].view, out[e].view);
  }
  const uint32_t fw = es[0].fw, fh = es[0].fh;
  const size_t perEye = (size_t)fw * fh * layers * 4;  // fp16 values
  struct Slot { Buf rb; VkCommandBuffer cb{}; VkFence fence{}; bool busy = false; long frame = 0; };
  Slot sl[N];
  VkCommandPool pool;
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pi.queueFamilyIndex = c.qfam;
  VK(vkCreateCommandPool(c.dev, &pi, nullptr, &pool));
  for (auto& x : sl) {  // cached memory: the CPU reads all of it
    x.rb.size = perEye * 2 * 2;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = x.rb.size; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(c.dev, &bci, nullptr, &x.rb.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, x.rb.b, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size;
    mai.memoryTypeIndex = c.memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    VK(vkAllocateMemory(c.dev, &mai, nullptr, &x.rb.m)); VK(vkBindBufferMemory(c.dev, x.rb.b, x.rb.m, 0));
    VK(vkMapMemory(c.dev, x.rb.m, 0, VK_WHOLE_SIZE, 0, &x.rb.map));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VK(vkAllocateCommandBuffers(c.dev, &cai, &x.cb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(c.dev, &fi, nullptr, &x.fence));
  }
  auto val = [](uint16_t h) {  // fp16 -> float; NaN / Inf come out huge
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? 1e9f : e ? std::ldexp(1.0f + m / 1024.0f, e - 15) : std::ldexp(m / 1024.0f, -14);
    return h & 0x8000 ? -v : v;
  };
  std::vector<uint16_t> ref;
  long frames = 0, differ = 0, badFrames = 0;
  std::string res;
  const auto t0 = Clock::now();
  auto secs = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  auto collect = [&](Slot& x) {
    if (!x.busy) return;
    VK(vkWaitForFences(c.dev, 1, &x.fence, VK_TRUE, ~0ull)); VK(vkResetFences(c.dev, 1, &x.fence));
    x.busy = false;
    const uint16_t* v = (const uint16_t*)x.rb.map;
    if (x.frame < 8) return;  // the past frames are still filling up
    if (ref.empty()) {
      ref.assign(v, v + perEye * 2);
      for (uint16_t h : ref) if ((h & 0x7c00) == 0x7c00) { res = "not a number in the first frames"; break; }
      return;
    }
    frames++;
    if (!memcmp(v, ref.data(), ref.size() * 2)) return;
    differ++;
    long bad = 0;
    for (size_t i = 0; i < ref.size(); i++)
      if (v[i] != ref[i]) { const float a = val(v[i]), b = val(ref[i]); bad += !(std::fabs(a - b) <= 0.05f + 0.05f * std::fabs(b)); }
    if (bad < 16) return;
    badFrames++;
    char b[160];
    snprintf(b, sizeof b, "%ld of %zu values wrong in frame %ld, after %.1f s", bad, ref.size(), x.frame, secs());
    if (res.empty()) res = b;
  };
  std::mt19937 rnd(1);
  auto next = Clock::now();
  double pauseAt = kSteadyS;
  long f = 0;
  for (; res.empty() && secs() < kSoakS; f++) {
    if (secs() >= pauseAt) {
      for (auto& x : sl) collect(x);
      Sleep(rnd() % 4 ? rnd() % 300 : rnd() % 900);
      pauseAt = secs() + (8 + rnd() % 50) * kFrameS;
      next = Clock::now();
    }
    std::this_thread::sleep_until(next);
    next = std::max(next + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(kFrameS)), Clock::now());
    Slot& x = sl[f % N];
    collect(x);
    VK(vkResetCommandBuffer(x.cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(x.cb, &bi));
    if (f == 300 && (fault() == "late" || fault() == "latesmall")) {  // the last 3x3 layer's weights: NaN, or slightly off
      vkCmdFillBuffer(x.cb, s.wtsH.b, (VkDeviceSize)s.m.bot(es[0].rIndex, s.m.nBot - 1) * 2, 64, fault() == "late" ? 0x7e007e00u : 0x34003400u);
    }
    barrier(x.cb);
    const float still[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (auto& e : es) { e.ringCur = (int)(f & 1); e.setMfsr(still, f == 0, 0, 0); }
    recordEyes(x.cb, es, true);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(x.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    for (int e = 0; e < 2; e++) {
      VkBufferImageCopy r{};
      r.bufferOffset = perEye * 2 * e;
      r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers}; r.imageExtent = {fw, fh, 1};
      vkCmdCopyImageToBuffer(x.cb, es[e].prmTex.img, VK_IMAGE_LAYOUT_GENERAL, x.rb.b, 1, &r);
    }
    // the next frame writes the picture just read
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(x.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(x.cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &x.cb;
    VK(vkQueueSubmit(c.queue, 1, &si, x.fence));
    x.busy = true; x.frame = f;
    for (auto& e : es) e.advance();
  }
  for (auto& x : sl) collect(x);
  char st[128];
  snprintf(st, sizeof st, "%ld frames in %.0f s, %ld not identical, %ld wrong", frames, secs(), differ, badFrames);
  stats = st;
  VK(vkDeviceWaitIdle(c.dev));
  for (auto& x : sl) { c.free(x.rb); vkDestroyFence(c.dev, x.fence, nullptr); }
  vkDestroyCommandPool(c.dev, pool, nullptr);
  c.free(up);
  for (int e = 0; e < 2; e++) { es[e].destroy(); in[e].destroy(c.dev); out[e].destroy(c.dev); }
  s.destroy();
  c.testUsage = 0;
  return res;
}

// ---- where a trial was when it crashed or hung ---------------------------------------------------------------------------

HANDLE gStepFile = INVALID_HANDLE_VALUE;  // <result>.step, only in a child; written through at once, since nothing runs after a crash

void stepWrite(const char* s) {
  if (gStepFile == INVALID_HANDLE_VALUE) return;
  DWORD n = 0;
  WriteFile(gStepFile, s, (DWORD)strlen(s), &n, nullptr);
}

/** "<dll>+<offset>"; only the file name, no folders (they can hold the user's name). */
void moduleAt(const void* p, char* out, size_t size) {
  HMODULE m = nullptr;
  char path[MAX_PATH] = {};
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)p, &m) ||
      !GetModuleFileNameA(m, path, MAX_PATH - 1)) {
    snprintf(out, size, "?");
    return;
  }
  const char* base = strrchr(path, '\\');
  snprintf(out, size, "%s+0x%llx", base ? base + 1 : path, (unsigned long long)((const char*)p - (const char*)m));
}

/** The crash's place and its callers, innermost first. No allocation: the heap may be what broke. */
LONG WINAPI onCrash(EXCEPTION_POINTERS* x) {
  char b[400], m[300];
  moduleAt(x->ExceptionRecord->ExceptionAddress, m, sizeof m);
  snprintf(b, sizeof b, "\nin %s", m);
  stepWrite(b);
  CONTEXT c = *x->ContextRecord;
  for (int i = 0; i < 12; i++) {
    DWORD64 base = 0;
    PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c.Rip, &base, nullptr);
    if (f) {
      void* data = nullptr;
      DWORD64 frame = 0;
      RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, f, &c, &data, &frame, nullptr);
    } else {  // a leaf function
      __try {
        c.Rip = *(DWORD64*)c.Rsp;
      } __except (EXCEPTION_EXECUTE_HANDLER) { break; }
      c.Rsp += 8;
    }
    if (!c.Rip) break;
    moduleAt((const void*)c.Rip, m, sizeof m);
    snprintf(b, sizeof b, " < %s", m);
    stepWrite(b);
  }
  return EXCEPTION_EXECUTE_HANDLER;  // ends the process with the exception's code, as without this
}

/** Writes "ok|wrong|error \n text \n matrix ms \n compat ms" to a.result; the child's exit code tells a crash. */
int child(const Args& a) {
  auto finish = [&](const char* what, const std::string& text, double m = 0, double p = 0) {
    std::ofstream f(af::pathOf(a.result), std::ios::binary);
    f << what << "\n" << text << "\n" << m << "\n" << p << "\n";
    f.close();
    return 0;
  };
  gStepFile = CreateFileW(af::pathOf(a.result + ".step").c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, 0, nullptr);
  ULONG guard = 64 * 1024;  // room for onCrash after a stack overflow
  SetThreadStackGuarantee(&guard);
  SetUnhandledExceptionFilter(onCrash);
  childStep("start");
  const bool matrix = a.child == "matrix" || a.child == "soak";
  if (matrix && fault() == "crash") { volatile int* z = nullptr; *z = 1; }
  if (matrix && (fault() == "hang" || fault() == "die")) Sleep(INFINITE);
  if (!matrix && fault() == "compathang") Sleep(INFINITE);
  if (!matrix && fault() == "compat") { volatile int* z = nullptr; *z = 1; }
  try {
    uint8_t luid[8] = {};
    if (a.luid.size() != 16) return finish("error", "bad --luid");
    for (int i = 0; i < 8; i++) luid[i] = (uint8_t)std::stoul(a.luid.substr(i * 2, 2), nullptr, 16);
    Ctx c;
    c.init(luid, 0, matrix);
    childStep("device ready");
    if (matrix && !c.useCoopMat) return finish("error", "the device does not offer the matrix size");
    if (a.child == "soak") {
      std::string stats;
      childStep("soak");
      const std::string r = soak(c, a.models[0], a.spv, stats);
      c.destroy();
      return r.empty() ? finish("ok", stats) : finish("wrong", r);
    }
    double mMs = 0, pMs = 0;
    for (const auto& model : a.models) {
      Shared half, cm;
      half.init(&c, model, a.spv, true, 3);
      if (matrix) {
        // the pipelines exactly as the driver builds them (direct textures; RGBA8 and BGRA8), then the ones run here
        for (bool bgra : {false, true}) {
          Shared d;
          d.init(&c, model, a.spv, true, 1, bgra, true, true, true);
          d.destroy();
        }
        cm.init(&c, model, a.spv, true, 1);
      } else {
        for (bool bgra : {false, true}) {
          Shared d;
          d.init(&c, model, a.spv, true, 3, bgra, true, true, true);
          d.destroy();
        }
      }
      const uint32_t W = 478, H = 450, OW = 676, OH = 637;  // partly filled cells and groups at the right and bottom
      Engine eh, em;
      eh.init(&half, W, H, OW, OH);
      if (matrix) em.init(&cm, W, H, OW, OH);
      for (int f = 0; f < 5; f++) {
        childStep("frame", std::to_string(f).c_str());
        const auto in = picture(W, H, kPanX * f, kPanY * f);
        const auto oh = runFrame(c, eh, in, f);
        if (!matrix) {
          const Diff d = compare(oh, bilinear(in, W, H, OW, OH));
          printf("compat frame %d: against bilinear mean %.3f, over 8 %.4f\n", f, d.mean, d.over);
          if (d.mean > 6.0) return finish("wrong", "the picture is wrong");
        } else {
          auto om = runFrame(c, em, in, f);
          if (fault() == "wrong") for (auto& v : om) v = (uint8_t)(v / 2);
          const Diff d = compare(oh, om);
          printf("matrix frame %d: against compat mean %.4f, over 8 %.5f\n", f, d.mean, d.over);
          if (d.mean > 0.25 || d.over > 0.002) return finish("wrong", "the picture is wrong");
        }
      }
      eh.destroy();
      if (matrix) em.destroy();
      childStep("timing");
      const auto t = matrix ? timePaths(c, {&half, &cm}) : timePaths(c, {&half});
      if (pMs == 0) { pMs = t[0]; mMs = matrix ? t[1] : 0; }  // the first model's (the one in use)
      half.destroy();
      if (matrix) cm.destroy();
    }
    if (matrix && fault() == "slow") mMs = pMs * 2;
    childStep("end");
    c.destroy();
    return finish("ok", "", mMs, pMs);
  } catch (std::exception& e) {
    return finish("error", e.what());
  }
}

}  // namespace

void childStep(const char* what, const char* name) {
  char b[160];
  snprintf(b, sizeof b, "\n%s%s%s", what, *name ? " " : "", name);
  stepWrite(b);
}

namespace {

// ---- the parent -----------------------------------------------------------------------------------------------------

struct Trial { bool ok = false, wrong = false; std::string why, detail; double matrixMs = 0, compatMs = 0; };

/** progress: called with the seconds so far, about ten times a second. */
Trial runChild(const Args& a, const char* what, const std::string& luid, const std::function<void(double)>& progress = {}) {
  Trial t;
  wchar_t exe[MAX_PATH] = {}, tmpDir[MAX_PATH] = {};
  GetModuleFileNameW(nullptr, exe, MAX_PATH);
  GetTempPathW(MAX_PATH, tmpDir);
  const std::string res = af::utf8Of(tmpDir) + "af_gpu_check_" + std::to_string(GetCurrentProcessId()) + "_" + what + ".txt";
  const std::string step = res + ".step";
  DeleteFileW(af::pathOf(res).c_str());
  DeleteFileW(af::pathOf(step).c_str());
  std::string cmd = "\"" + af::utf8Of(exe) + "\" --child " + what + " --luid " + luid + " --result \"" + res + "\" --spv \"" + a.spv + "\"";
  for (auto& m : a.models) cmd += " --model \"" + m + "\"";
  // the child ends with this process, whatever ends it
  HANDLE job = CreateJobObjectA(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
  li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
  STARTUPINFOW si{sizeof si};
  PROCESS_INFORMATION pi{};
  std::wstring wcmd = af::pathOf(cmd).native();
  if (!CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
    CloseHandle(job);
    t.why = "the check could not be started";
    return t;
  }
  AssignProcessToJobObject(job, pi.hProcess);
  ResumeThread(pi.hThread);
  if (std::string(what) == "matrix" && fault() == "die") { Sleep(500); TerminateProcess(GetCurrentProcess(), 9); }
  DWORD code = 0;
  const DWORD limit = fault() == "hang" || fault() == "compathang" ? 3000 : kTimeoutMs;
  const ULONGLONG t0 = GetTickCount64();
  DWORD w = WAIT_TIMEOUT;
  while (w == WAIT_TIMEOUT && GetTickCount64() - t0 < limit) {
    if (progress) progress((GetTickCount64() - t0) / 1000.0);
    w = WaitForSingleObject(pi.hProcess, 100);
  }
  if (w != WAIT_OBJECT_0) {
    TerminateProcess(pi.hProcess, 1);
    WaitForSingleObject(pi.hProcess, 5000);
    t.why = "no answer in time";
  } else {
    GetExitCodeProcess(pi.hProcess, &code);
    std::ifstream f(af::pathOf(res));
    std::string st, text, m, p;
    if (code != 0) {
      char b[64];
      snprintf(b, sizeof b, "the graphics driver crashed (0x%08lx)", code);
      t.why = b;
    } else if (!f || !std::getline(f, st)) {
      t.why = "no result";
    } else {
      std::getline(f, text); std::getline(f, m); std::getline(f, p);
      t.ok = st == "ok"; t.wrong = st == "wrong"; t.why = text;
      t.matrixMs = atof(m.c_str()); t.compatMs = atof(p.c_str());
    }
  }
  if (w != WAIT_OBJECT_0 || code != 0) {  // a hang or a crash: the last step, and for a crash the DLLs
    std::ifstream f(af::pathOf(step));
    std::string line, at, in;
    while (std::getline(f, line)) (line.rfind("in ", 0) == 0 ? in : at) = line;
    t.detail = std::string(what) + ", step: " + (at.empty() ? "none" : at) + (in.empty() ? "" : ", " + in);
  }
  CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(job);
  DeleteFileW(af::pathOf(res).c_str());
  DeleteFileW(af::pathOf(step).c_str());
  printf("trial %s: %s %s (matrix %.3f ms, compat %.3f ms)\n", what, t.ok ? "ok" : "FAILED", t.why.c_str(), t.matrixMs, t.compatMs);
  if (!t.detail.empty()) printf("trial %s\n", t.detail.c_str());
  return t;
}

std::string esc(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
    else if (ch < 0x20 || ch >= 0x7f) o += '?';
    else o += (char)ch;
  }
  return o;
}

void writeResults(const std::filesystem::path& path, const std::vector<Entry>& v) {
  std::string s = "{\"version\": " + std::to_string(kVersion) + ", \"gpus\": [";
  for (size_t i = 0; i < v.size(); i++) {
    const Entry& e = v[i];
    char ms[96];
    snprintf(ms, sizeof ms, "\"matrix_ms\": %.3f, \"compat_ms\": %.3f", e.matrixMs, e.compatMs);
    s += std::string(i ? "," : "") + "\n  {\"name\": \"" + esc(e.name) + "\", \"key\": \"" + e.key + "\", \"shaders\": \"" + e.shaders +
         "\", \"models\": [";
    for (size_t k = 0; k < e.models.size(); k++) s += std::string(k ? ", " : "") + "\"" + e.models[k] + "\"";
    s += "],\n   \"sr\": \"" + e.sr + "\", \"reason\": \"" + esc(e.reason) + "\", \"matrix\": \"" + e.matrix +
         "\", \"matrix_reason\": \"" + esc(e.matrixReason) + "\",\n   " + ms + ", \"fg\": " + (e.fg ? "true" : "false") +
         ", \"fg_reason\": \"" + esc(e.fgReason) +
         "\",\n   \"detail\": \"" + esc(e.detail) + "\"}";
  }
  s += "\n]}\n";
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  auto tmp = path;
  tmp += L".tmp";
  HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) kvkFail("cannot write %s", af::utf8Of(tmp.native()).c_str());
  DWORD n = 0;
  const bool ok = WriteFile(h, s.data(), (DWORD)s.size(), &n, nullptr) && n == s.size() && FlushFileBuffers(h);
  CloseHandle(h);
  if (!ok || !MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    kvkFail("cannot write %s", af::utf8Of(path.native()).c_str());
}

int check(const Args& a) {
  const auto path = a.out.empty() ? resultPath() : af::pathOf(a.out);
  const std::string shaders = shaderHash(a.spv);
  if (shaders.empty()) kvkFail("SR shaders not found in %s", a.spv.c_str());
  std::vector<std::string> models;
  for (auto& m : a.models) {
    const std::string h = modelHash(m);
    if (h.empty()) kvkFail("cannot read %s", m.c_str());
    if (std::find(models.begin(), models.end(), h) == models.end()) models.push_back(h);
  }
  if (models.empty()) kvkFail("no --model given");

  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  VkInstance inst{};
  VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  vkEnumeratePhysicalDevices(inst, &n, pds.data());

  const std::vector<Entry> old = loadResults(path);
  std::vector<Entry> now;
  bool changed = false;
  auto usable = [](const VkPhysicalDeviceProperties& p, const VkPhysicalDeviceIDProperties& id) {
    return p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && id.deviceLUIDValid;
  };
  auto props = [](VkPhysicalDevice pd, VkPhysicalDeviceIDProperties& idp) {
    idp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    pp.pNext = &idp;
    vkGetPhysicalDeviceProperties2(pd, &pp);
    return pp.properties;
  };
  // the matrix path is verified on the graphics cards; on the CPU's own graphics only when there is no card
  auto isCard = [](const VkPhysicalDeviceProperties& p) { return p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU; };
  int cards = 0, others = 0, done = 0;
  for (auto pd : pds) {
    VkPhysicalDeviceIDProperties idp;
    const auto p = props(pd, idp);
    if (usable(p, idp)) (isCard(p) ? cards : others)++;
  }
  for (auto pd : pds) {
    VkPhysicalDeviceIDProperties idp;
    const auto p = props(pd, idp);
    if (!usable(p, idp)) continue;
    Entry e;
    e.name = p.deviceName;
    e.key = deviceKey(pd);
    e.shaders = shaders;
    e.models = models;
    if (find(now, e.key, shaders)) continue;  // two of the same card
    std::string luid;
    for (int i = 0; i < 8; i++) { char b[4]; snprintf(b, sizeof b, "%02x", idp.deviceLUID[i]); luid += b; }
    const Entry* o = find(old, e.key, shaders);
    if (o && !std::all_of(models.begin(), models.end(), [&](const std::string& m) {
          return std::find(o->models.begin(), o->models.end(), m) != o->models.end(); })) o = nullptr;
    // a crash or a time-out may have been a one-off (issue 10): tried again at the next start; only missing features stay
    if (o && o->sr == "none" && o->reason.rfind("missing: ", 0) != 0) o = nullptr;
    // "unsupported" stored because the compat trial had failed: not a property of the GPU
    if (o && o->sr != "none" && o->matrix == "unsupported" && Ctx::coopMatUsable(inst, pd)) o = nullptr;
    if (o && !a.force) {
      e = *o;
      printf("%s: up to date (sr %s, matrix %s)\n", e.name.c_str(), e.sr.c_str(), e.matrix.empty() ? "not verified" : e.matrix.c_str());
    } else {
      changed = true;
      printf("%s: checking\n", e.name.c_str());
      std::string miss = Ctx::missingFeatures(pd);
      for (const char* x : {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME})
        if (!Ctx::hasExtension(pd, x)) miss += (miss.empty() ? "" : ", ") + std::string(x);
      VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
      VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
      f2.pNext = &f13;
      if (miss.empty()) {
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (!f13.shaderIntegerDotProduct) e.fgReason = "missing: 8-bit integer dot product";
      } else {
        e.fgReason = "missing: " + miss;
      }
      e.fg = e.fgReason.empty();
      e.sr = "none";
      if (!miss.empty()) {
        e.reason = "missing: " + miss;
      } else if (const Trial c = runChild(a, "compat", luid); !c.ok) {
        e.reason = c.why;
        e.detail = c.detail;
      } else {
        e.sr = "compat";
        e.compatMs = c.compatMs;
      }
      if (e.sr == "none" || fault() == "unsupported" || !Ctx::coopMatUsable(inst, pd)) {
        e.matrix = "unsupported";
      } else if (o) {
        e.matrix = o->matrix; e.matrixReason = o->matrixReason; e.matrixMs = o->matrixMs;
        if (!o->matrix.empty()) e.compatMs = o->compatMs;  // timed together with the matrix path
      }
      printf("%s: sr %s%s%s, fg %s\n", e.name.c_str(), e.sr.c_str(), e.reason.empty() ? "" : " - ", e.reason.c_str(),
             e.fg ? "ok" : e.fgReason.c_str());
    }
    if (a.matrix && (isCard(p) || !cards)) {
      const int total = cards ? cards : others;
      if (e.matrix != "unsupported") {
        changed = true;
        e.matrix = "failed";
        e.matrixReason = "the check did not finish";
        auto pending = now;
        pending.push_back(e);
        for (auto& x : old) if (!find(pending, x.key, x.shaders)) pending.push_back(x);
        writeResults(path, pending);
        // the trials' shares of the bar, by the time they take
        auto part = [&](double from, double to, double expected) {
          return [=](double t) { printf("PROGRESS %.3f\n", (done + from + (to - from) * std::min(t / expected, 1.0)) / total); };
        };
        const Trial m = runChild(a, "matrix", luid, part(0.0, 0.12, 3.0));
        e.detail = m.detail;
        if (m.ok) { e.matrixMs = m.matrixMs; e.compatMs = m.compatMs; }
        if (!m.ok) {
          e.matrix = m.wrong ? "wrong" : "failed";
          e.matrixReason = m.why;
        } else if (m.matrixMs > m.compatMs * kSlower) {
          e.matrix = "slow";
          e.matrixReason = "";
        } else {
          const Trial s = runChild(a, "soak", luid, part(0.12, 1.0, kSoakS + 1.5));
          e.matrix = s.ok ? "ok" : s.wrong ? "wrong" : "failed";
          e.matrixReason = s.ok ? "" : s.why;
          e.detail = s.detail;
        }
      }
      done++;
      printf("%s: matrix %s%s%s\n", e.name.c_str(), e.matrix.c_str(), e.matrixReason.empty() ? "" : " - ", e.matrixReason.c_str());
    }
    if (!a.matrix && (isCard(p) || !cards) && e.matrix.empty()) printf("%s: matrix path to be verified\n", e.name.c_str());
    now.push_back(e);
  }
  vkDestroyInstance(inst, nullptr);
  if (now.empty()) kvkFail("no GPU with a Vulkan driver");
  if (changed) writeResults(path, now);
  return 0;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);  // inherited by the children
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = af::utf8Of(argv[i]);
    auto val = [&]() { return i + 1 < argc ? af::utf8Of(argv[++i]) : std::string(); };
    if (k == "--force") a.force = true;
    else if (k == "--matrix") a.matrix = true;
    else if (k == "--out") a.out = val();
    else if (k == "--spv") a.spv = val();
    else if (k == "--model") a.models.push_back(val());
    else if (k == "--child") a.child = val();
    else if (k == "--luid") a.luid = val();
    else if (k == "--result") a.result = val();
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
  }
  if (!a.child.empty()) return child(a);
  HANDLE mtx = CreateMutexA(nullptr, FALSE, "Local\\AmplifiedFramesGpuCheck");
  const DWORD w = WaitForSingleObject(mtx, 0);
  if (w != WAIT_OBJECT_0 && w != WAIT_ABANDONED) { printf("another check is running\n"); return 3; }
  try {
    return check(a);
  } catch (std::exception& e) {
    printf("check failed: %s\n", e.what());
    return 1;
  }
}
