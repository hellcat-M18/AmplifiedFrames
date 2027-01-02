#pragma once
// Vulkan SPIRE 1.3-1.6 frame-interpolation engine (2026-12-20):
// Port of engine/core/NativeFgEngine using SPIR-V generated directly from engine/core/native_fg_shaders.h
// (fg/vulkan/gen_fg_vk_spv.py), reusing engine/core/spire_model.{h,cpp} and OpSDot (SPV_KHR_integer_dot_product).
#include "../../engine/core/paths.h"
#include "../../engine/core/spire_model.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace af::fgvk {

[[noreturn]] inline void fail(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof b, fmt, ap);
  va_end(ap);
  throw std::runtime_error(b);
}

#define FVK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) ::af::fgvk::fail("%s:%d %s -> %d", __FILE__, __LINE__, #x, (int)r_); } while (0)

inline uint32_t f2u(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
inline uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
inline int roundTo64(int v) { return std::max(64, ((v + 32) / 64) * 64); }

inline std::vector<char> readFile(const std::string& path) {
  std::ifstream f(pathOf(path), std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Buf {
  VkBuffer b = VK_NULL_HANDLE;
  VkDeviceMemory m = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* map = nullptr;
};

struct Img {
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkImageView srvView = VK_NULL_HANDLE;  // optional secondary view (e.g. SNORM vs SINT)
  std::vector<VkImageView> mipViews;     // optional per-mip storage views
  uint32_t w = 0, h = 0, layers = 1, mips = 1;
  void destroy(VkDevice d) {
    for (auto v : mipViews) if (v) vkDestroyImageView(d, v, nullptr);
    mipViews.clear();
    if (srvView && srvView != view) vkDestroyImageView(d, srvView, nullptr);
    if (view) vkDestroyImageView(d, view, nullptr);
    if (img) vkDestroyImage(d, img, nullptr);
    if (mem) vkFreeMemory(d, mem, nullptr);
    srvView = view = VK_NULL_HANDLE; img = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
  }
};

struct Ctx {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfam = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mem{};
  float tsPeriod = 1.0f;
  bool ownsDevice = true;
  bool ownsPool = true;
  std::mutex* queueMtx = nullptr;

  void adoptDevice(VkPhysicalDevice p, VkDevice d, VkQueue q, uint32_t qf, float tsP, std::mutex* qMtx = nullptr) {
    ownsDevice = false;
    ownsPool = true;
    phys = p;
    dev = d;
    queue = q;
    qfam = qf;
    tsPeriod = tsP;
    queueMtx = qMtx;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfam;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    FVK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
  }

  void init(const void* luid = nullptr) {
    ownsDevice = true;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "fg_vk";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    FVK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto pd : pds) {
      VkPhysicalDeviceProperties pr;
      vkGetPhysicalDeviceProperties(pd, &pr);
      if (luid) {
        VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        pp.pNext = &idp;
        vkGetPhysicalDeviceProperties2(pd, &pp);
        if (idp.deviceLUIDValid && memcmp(idp.deviceLUID, luid, VK_LUID_SIZE) == 0) { phys = pd; break; }
        continue;
      }
      if (!phys || pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        if (phys) {
          VkPhysicalDeviceProperties p0;
          vkGetPhysicalDeviceProperties(phys, &p0);
          if (p0.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
        }
        phys = pd;
      }
    }
    if (!phys) fail("no Vulkan device%s", luid ? " matching LUID" : "");
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(phys, &pr);
    tsPeriod = pr.limits.timestampPeriod;
    printf("device: %s (driver %u.%u.%u)\n", pr.deviceName, VK_VERSION_MAJOR(pr.driverVersion),
           VK_VERSION_MINOR(pr.driverVersion), VK_VERSION_PATCH(pr.driverVersion));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
    for (uint32_t i = 0; i < n; i++)
      if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.subgroupSizeControl = VK_TRUE;
    f13.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.pNext = &f13;
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f2.features.shaderInt16 = VK_TRUE;
    f2.features.shaderStorageImageExtendedFormats = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    FVK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfam;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    FVK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
  }

  void destroy() {
    if (!ownsDevice) {
      if (dev) {
        if (queueMtx) {
          std::lock_guard<std::mutex> lk(*queueMtx);
          vkQueueWaitIdle(queue);
        } else {
          vkDeviceWaitIdle(dev);
        }
        if (ownsPool && pool) vkDestroyCommandPool(dev, pool, nullptr);
      }
      dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; phys = VK_NULL_HANDLE; pool = VK_NULL_HANDLE;
      queue = VK_NULL_HANDLE; queueMtx = nullptr;
      return;
    }
    if (dev) {
      vkDeviceWaitIdle(dev);
      if (pool) vkDestroyCommandPool(dev, pool, nullptr);
      vkDestroyDevice(dev, nullptr);
    }
    if (inst) vkDestroyInstance(inst, nullptr);
    dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; phys = VK_NULL_HANDLE; pool = VK_NULL_HANDLE;
  }

  uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want) return i;
    fail("no Vulkan memory type");
  }

  Buf buffer(VkDeviceSize size, bool host, size_t* accum = nullptr) const {
    Buf b;
    b.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    FVK(vkCreateBuffer(dev, &bci, nullptr, &b.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    if (accum) *accum += (size_t)mr.size;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memType(mr.memoryTypeBits, host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                          : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    FVK(vkAllocateMemory(dev, &mai, nullptr, &b.m));
    FVK(vkBindBufferMemory(dev, b.b, b.m, 0));
    if (host) FVK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
  }

  void free(Buf& b) const {
    if (b.b) { vkDestroyBuffer(dev, b.b, nullptr); vkFreeMemory(dev, b.m, nullptr); }
    b = Buf{};
  }

  VkCommandBuffer begin() const {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    FVK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    FVK(vkBeginCommandBuffer(cb, &bi));
    return cb;
  }

  void submitWait(VkCommandBuffer cb) const {
    FVK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    if (queueMtx) {
      std::lock_guard<std::mutex> lk(*queueMtx);
      FVK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      FVK(vkQueueWaitIdle(queue));
    } else {
      FVK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      FVK(vkQueueWaitIdle(queue));
    }
    vkFreeCommandBuffers(dev, pool, 1, &cb);
  }

  void upload(Buf& dst, const void* data, VkDeviceSize size) const {
    Buf st = buffer(size, true);
    memcpy(st.map, data, (size_t)size);
    VkCommandBuffer cb = begin();
    VkBufferCopy cp{0, 0, size};
    vkCmdCopyBuffer(cb, st.b, dst.b, 1, &cp);
    submitWait(cb);
    free(st);
  }

  void download(Buf& src, void* data, VkDeviceSize size, VkDeviceSize srcOff = 0) const {
    Buf st = buffer(size, true);
    VkCommandBuffer cb = begin();
    VkBufferCopy cp{srcOff, 0, size};
    vkCmdCopyBuffer(cb, src.b, st.b, 1, &cp);
    submitWait(cb);
    memcpy(data, st.map, (size_t)size);
    free(st);
  }
};

struct FgVkConfig {
  std::string modelPath = "models/fg/spire_1_6";
  std::string spvDir = "build/fgvk/spv";
  int W = 0, H = 0;       // network resolution (multiples of 64)
  int OW = 0, OH = 0;     // texture resolution (default 2*W x 2*H)
  int eyes = 2;
  bool featCache = true;
  int pairSlots = 1;
  bool verify = false;
  bool skipInternalTextures = false;
  float rule = -1.0f;
};

class FgVkEngine {
 public:
  FgVkConfig cfg;
  SpireModelData model;
  int W = 0, H = 0, OW = 0, OH = 0;
  float rule = 0.01f;
  size_t totalGpuBytes = 0;
  int lastBarriers = 0;

  static constexpr int kVsPairs = 3;
  static constexpr int kVsRings = 4;

  Ctx* c = nullptr;

  enum PipeId {
    P_INGEST, P_INGEST2X, P_INGEST_PLANAR,
    P_ALPHA0, P_ALPHA1, P_ALPHA2, P_ALPHA3,
    P_PREP_DP0, P_TGATE, P_TINIT,
    P_WB, P_CONV16, P_CONV16_S2, P_GAMMAC_OUT,
    P_WBPACK, P_GAMMA0, P_GAMMA0_16, P_GAMMA1, P_GAMMA_OUT, P_GAMMA_OUT16,
    P_CTX_UP1, P_CTX_OUT_ADD,
    P_REF_STEM, P_REF_TAIL,
    P_COMPOSITE, P_VERIFY_OUT,
    P_WB_MS,
    P_COMPOSITE_ONCE,
    P_N
  };

  void load() {
    model = SpireModelData::load(cfg.modelPath);
    rule = cfg.rule >= 0.0f ? cfg.rule : model.staticRule;
    OW = cfg.OW; OH = cfg.OH;
    if (cfg.W > 0 && cfg.H > 0) { W = cfg.W; H = cfg.H; }
    else if (OW > 0 && OH > 0) { W = roundTo64(OW / 2); H = roundTo64(OH / 2); }
    else { W = 1344; H = 1344; }
    if ((W % 64) != 0 || (H % 64) != 0) fail("FgVkEngine: network W,H must be multiples of 64");
    if (OW <= 0 || OH <= 0) { OW = W * 2; OH = H * 2; }
  }

  void init(Ctx* ctx, const std::vector<uint8_t>* prevImg = nullptr, const std::vector<uint8_t>* curImg = nullptr) {
    c = ctx;
    totalGpuBytes = 0;
    createResources();
    createPipelines();
    createDescriptors();
    createTextures(prevImg, curImg);
    createFrameObjects();
  }

  void destroy() {
    if (!c || !c->dev) return;
    VkDevice d = c->dev;
    if (c->queueMtx) {
      std::lock_guard<std::mutex> lk(*c->queueMtx);
      vkQueueWaitIdle(c->queue);
    } else {
      vkDeviceWaitIdle(d);
    }
    extSets.clear();
    if (qp) vkDestroyQueryPool(d, qp, nullptr);
    for (int i = 0; i < 2; i++) {
      if (cb[i]) vkFreeCommandBuffers(d, c->pool, 1, &cb[i]);
      if (fen[i]) vkDestroyFence(d, fen[i], nullptr);
    }
    if (dp) vkDestroyDescriptorPool(d, dp, nullptr);
    dp = VK_NULL_HANDLE; qp = VK_NULL_HANDLE;
    cb[0] = cb[1] = VK_NULL_HANDLE; fen[0] = fen[1] = VK_NULL_HANDLE;
    for (auto p : pipe) if (p) vkDestroyPipeline(d, p, nullptr);
    if (pl) vkDestroyPipelineLayout(d, pl, nullptr);
    if (dsl0) vkDestroyDescriptorSetLayout(d, dsl0, nullptr);
    if (dsl1) vkDestroyDescriptorSetLayout(d, dsl1, nullptr);
    if (sampLin) vkDestroySampler(d, sampLin, nullptr);
    if (sampPt) vkDestroySampler(d, sampPt, nullptr);
    for (auto& im : ring) for (auto& x : im) x.destroy(d);
    for (auto& x : outTex) x.destroy(d);
    pyrTex.destroy(d);
    for (auto& x : featTex) x.destroy(d);
    dInitTex.destroy(d);
    for (auto& x : dLvlTex) x.destroy(d);
    for (auto& x : dGatedTex) x.destroy(d);
    dpTex.destroy(d);
    pfTex.destroy(d);
    for (auto& x : flowGridTex) x.destroy(d);
    for (auto& x : flowDeltaS2) x.destroy(d);
    for (auto& x : maskDeltaS2) x.destroy(d);
    dum2D.destroy(d); dumArrF.destroy(d); dumArrI.destroy(d);
    c->free(constBuf); c->free(scratchBuf); c->free(verifyOutBuf);
    for (auto& a : verifyInBuf) for (auto& b : a) c->free(b);
  }

  void uploadPlanarInput(int eye, const std::vector<uint8_t>& in0, const std::vector<uint8_t>& in1) {
    c->upload(verifyInBuf[eye][0], in0.data(), in0.size());
    c->upload(verifyInBuf[eye][1], in1.data(), in1.size());
  }
  void advanceVerifyFlow(int pair) { prevFlowIdx = pair; hasPrevFlow = true; }
  void resetVerifyHistory() { prevFlowIdx = kVsPairs; hasPrevFlow = false; }

  std::vector<float> readVerifyFlow(int eye) {
    size_t bytes = (size_t)4 * W * H * 4;
    std::vector<float> out((size_t)4 * W * H);
    c->download(verifyOutBuf, out.data(), bytes, (VkDeviceSize)eye * verifyFlowEyeStride);
    return out;
  }
  std::vector<float> readVerifyMask(int eye) {
    size_t bytes = (size_t)W * H * 4;
    std::vector<float> out((size_t)W * H);
    c->download(verifyOutBuf, out.data(), bytes, verifyMaskOff + (VkDeviceSize)eye * verifyMaskEyeStride);
    return out;
  }
  std::vector<uint8_t> readOutTex(int eye) {
    size_t bytes = (size_t)OW * OH * 4;
    Buf st = c->buffer(bytes, true);
    VkCommandBuffer cmd = c->begin();
    imgBarrier(cmd, outTex[eye].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 1, 1);
    VkBufferImageCopy rg{};
    rg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    rg.imageExtent = {(uint32_t)OW, (uint32_t)OH, 1};
    vkCmdCopyImageToBuffer(cmd, outTex[eye].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st.b, 1, &rg);
    imgBarrier(cmd, outTex[eye].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, 1);
    c->submitWait(cmd);
    std::vector<uint8_t> out(bytes);
    memcpy(out.data(), st.map, bytes);
    c->free(st);
    return out;
  }

  void submitAsync(int slot, int parity, bool ingest, float alpha = 0.5f, bool doComposite = true, int pair = 0) {
    record(cb[slot], slot, parity, ingest, alpha, doComposite, pair);
    FVK(vkResetFences(c->dev, 1, &fen[slot]));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb[slot];
    FVK(vkQueueSubmit(c->queue, 1, &si, fen[slot]));
  }

  void waitSlot(int slot) {
    FVK(vkWaitForFences(c->dev, 1, &fen[slot], VK_TRUE, UINT64_MAX));
  }

  void submitAndWait(int slot, int parity, bool ingest, float alpha = 0.5f, bool doComposite = true, int pair = 0) {
    submitAsync(slot, parity, ingest, alpha, doComposite, pair);
    waitSlot(slot);
  }

  /** SR once per app frame: what the composite needs to move the upscaled real frames instead of the ring's. */
  struct Once {
    float prevUv[2][8];  // per eye: uv in the current pose -> uv in the previous frame as it was drawn (h22 = 1)
    bool turned = false;  // the ring's previous frame was turned to the current pose, its alpha 0 where that found nothing
    uint32_t w = 0, h = 0;  // the real and the generated frames' size (recordInto's outW, outH: the ring's, which FG reads)
  };
  /** realView (the upscaled real frames, outW x outH, by parity as the ring): the set of a composite with Once. */
  int addExternalSet(VkImageView ringView[2][2], VkImageView outView[2], uint32_t outW, uint32_t outH,
                     VkImageView (*realView)[2] = nullptr) {
    ExtSet es;
    es.alive = true;
    es.ow = outW;
    es.oh = outH;
    int e1 = cfg.eyes > 1 ? 1 : 0;
    for (int par = 0; par < 2; par++) {
      int prevI = par ^ 1, curI = par;
      es.dsIngest[par] = makeTexSet(
          {{0, ringView[0][prevI]}, {1, ringView[0][curI]},
           {2, ringView[e1][prevI]}, {3, ringView[e1][curI]},
           {4, flowGridTex[0].srvView}, {5, flowDeltaS2[0].srvView}, {6, maskDeltaS2[0].srvView}},
          {{0, pyrTex.mipViews[0]}, {1, pyrTex.mipViews[1]}, {2, pyrTex.mipViews[2]},
           {3, pyrTex.mipViews[3]}, {4, pyrTex.mipViews[4]}},
          true, false, false);
      if (realView)
        es.dsComposite[par] = makeTexSet(
            {{0, realView[0][prevI]}, {1, realView[0][curI]},
             {2, realView[e1][prevI]}, {3, realView[e1][curI]},
             {4, flowGridTex[0].srvView}, {5, flowDeltaS2[0].srvView}, {6, maskDeltaS2[0].srvView},
             {7, ringView[0][prevI]}, {8, ringView[e1][prevI]}},
            {{0, outView[0]}, {1, outView[e1]}},
            true, true, false);
      else
        es.dsComposite[par] = makeTexSet(
            {{0, ringView[0][prevI]}, {1, ringView[0][curI]},
             {2, ringView[e1][prevI]}, {3, ringView[e1][curI]},
             {4, flowGridTex[0].srvView}, {5, flowDeltaS2[0].srvView}, {6, maskDeltaS2[0].srvView}},
            {{0, outView[0]}, {1, outView[e1]}},
            true, true, false);
    }
    for (size_t i = 0; i < extSets.size(); i++) {
      if (!extSets[i].alive) {
        extSets[i] = es;
        return (int)i;
      }
    }
    extSets.push_back(es);
    return (int)extSets.size() - 1;
  }

  void releaseExternalSet(int id) {
    if (!c || !c->dev || !dp || id < 0 || id >= (int)extSets.size() || !extSets[id].alive) return;
    VkDescriptorSet s[4] = {extSets[id].dsIngest[0], extSets[id].dsIngest[1],
                            extSets[id].dsComposite[0], extSets[id].dsComposite[1]};
    vkFreeDescriptorSets(c->dev, dp, 4, s);
    extSets[id] = ExtSet{};
  }

  void recordInto(VkCommandBuffer cmd, int slot, int parity, bool ingest, float alpha, bool doComposite, int pair,
                  int extSet, uint32_t outW, uint32_t outH, bool recordTimestamps = false, const Once* once = nullptr) {
    recordImpl(cmd, slot, parity, ingest, alpha, doComposite, pair, extSet, outW, outH, recordTimestamps, once);
  }

  static void memBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void readTimes(int slot, uint64_t ts[6]) {
    FVK(vkGetQueryPoolResults(c->dev, qp, (uint32_t)slot * 6, 6, 6 * 8, ts, 8, VK_QUERY_RESULT_64_BIT));
  }

 private:
  struct LayerOff { uint32_t w = 0, b = 0, s = 0; float invQ = 0.0f; };
  LayerOff offAlpha[4], offGammaC[4], offGamma[3], offGammaCtx[6], offRefStem, offRefBody[2], offRefCtx[6], offRefOut;
  uint32_t offRefTWeight = 0;

  Buf constBuf, scratchBuf, verifyInBuf[2][2], verifyOutBuf;
  uint64_t offA0 = 0, offA1 = 0, offA2 = 0, strideA0 = 0, strideA1 = 0, strideA2 = 0;
  uint64_t offGc0 = 0, offGc1 = 0, strideGc = 0;
  uint64_t offGIn = 0, offGCtxIn = 0, offG0 = 0, offG1 = 0;
  uint64_t strideGIn = 0, strideGCtxIn = 0, strideG0 = 0, strideG1 = 0;
  uint64_t offRStem = 0, offRB0 = 0, strideRef = 0, strideRefB0 = 0;
  uint64_t offGCtx1 = 0, offGCtx2 = 0, offGCtx4A = 0, offGCtx4B = 0;
  uint64_t offRCtx1 = 0, offRCtx2 = 0, offRCtx4A = 0, offRCtx4B = 0;
  uint64_t strideCtx1 = 0, strideCtx2 = 0, strideCtx4A = 0, strideCtx4B = 0;
  uint64_t verifyFlowEyeStride = 0, verifyMaskOff = 0, verifyMaskEyeStride = 0;

  Img pyrTex, featTex[5], dInitTex, dLvlTex[5], dGatedTex[4], dpTex, pfTex;
  Img flowGridTex[kVsPairs + 1], flowDeltaS2[kVsPairs], maskDeltaS2[kVsPairs];
  Img ring[2][2], outTex[2];
  Img dum2D, dumArrF, dumArrI;

  VkSampler sampLin = VK_NULL_HANDLE, sampPt = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl0 = VK_NULL_HANDLE, dsl1 = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe[P_N]{};
  VkDescriptorPool dp = VK_NULL_HANDLE;

  VkDescriptorSet dsBufMain = VK_NULL_HANDLE, dsBufVerifyIn[2][2]{}, dsBufVerifyOut = VK_NULL_HANDLE;
  VkDescriptorSet dsScratch = VK_NULL_HANDLE, dsPyrSrv = VK_NULL_HANDLE, dsPyrUav = VK_NULL_HANDLE;
  VkDescriptorSet dsFeatUav[5]{}, dsTinit[kVsPairs + 1]{}, dsDpPrep[kVsPairs + 1]{};
  VkDescriptorSet dsTgate[3]{}, dsWb[5]{}, dsWbGated[3]{};
  VkDescriptorSet dsGammaCOut[5]{}, dsGammaCOutGated[3]{};
  VkDescriptorSet dsGammaOut1 = VK_NULL_HANDLE, dsGammaOut1Gated = VK_NULL_HANDLE;
  VkDescriptorSet dsGammaOut0[kVsPairs]{}, dsRefStem[kVsPairs]{}, dsRefTail[kVsPairs]{}, dsVerify[kVsPairs]{};
  struct ExtSet {
    bool alive = false;
    uint32_t ow = 0, oh = 0;
    VkDescriptorSet dsIngest[2]{}, dsComposite[2]{};
  };
  std::vector<ExtSet> extSets;

  VkDescriptorSet dsIngest[2]{}, dsComposite[2]{};

  VkCommandBuffer cb[2]{};
  VkFence fen[2]{};
  VkQueryPool qp = VK_NULL_HANDLE;

  int prevFlowIdx = kVsPairs;
  bool hasPrevFlow = false;
  int lastCurFeatSlot = 1;

  static void imgBarrier(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                         VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                         uint32_t layers, uint32_t mips) {
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.oldLayout = oldL; ib.newLayout = newL;
    ib.srcAccessMask = srcA; ib.dstAccessMask = dstA;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = img;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
    vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &ib);
  }

  Img makeImage(uint32_t w, uint32_t h, uint32_t layers, uint32_t mips, VkFormat fmt, bool isArr,
                bool mutableFeat = false, size_t* accum = nullptr, bool needXfer = false) {
    Img im;
    im.w = w; im.h = h; im.layers = layers; im.mips = mips;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                (needXfer ? (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) : 0);
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkFormat featFmts[2] = {VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SINT};
    VkImageFormatListCreateInfo fli{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    if (mutableFeat) {
      ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      fli.viewFormatCount = 2; fli.pViewFormats = featFmts;
      ici.pNext = &fli;
    }
    FVK(vkCreateImage(c->dev, &ici, nullptr, &im.img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->dev, im.img, &mr);
    if (accum) *accum += (size_t)mr.size;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = c->memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    FVK(vkAllocateMemory(c->dev, &mai, nullptr, &im.mem));
    FVK(vkBindImageMemory(c->dev, im.img, im.mem, 0));

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = im.img;
    vci.viewType = isArr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vci.format = mutableFeat ? VK_FORMAT_R8G8B8A8_SINT : fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
    FVK(vkCreateImageView(c->dev, &vci, nullptr, &im.view));
    if (mutableFeat) {
      vci.format = VK_FORMAT_R8G8B8A8_SNORM;
      FVK(vkCreateImageView(c->dev, &vci, nullptr, &im.srvView));
    } else {
      im.srvView = im.view;
    }
    if (mips > 1) {
      im.mipViews.resize(mips);
      for (uint32_t m = 0; m < mips; m++) {
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, layers};
        FVK(vkCreateImageView(c->dev, &vci, nullptr, &im.mipViews[m]));
      }
    }
    return im;
  }

  void createResources() {
    // 1. Pack weights into constBuf (identical layout to NativeFgEngine)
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
    if (model.hasGammaCtx)
      for (int i = 0; i < 6; i++)
        offGammaCtx[i] = packLayer(model.gammaCtx[i], i < 3 ? &model.gammaCtx[i + 1] : nullptr);
    offRefStem = packLayer(model.refineStem, &model.refineBody[0]);
    if (model.refineTIn) offRefTWeight = appendBytes(model.refineTWeight, 16 * sizeof(float));
    offRefBody[0] = packLayer(model.refineBody[0], model.hasRefineCtx ? nullptr : &model.refineBody[1]);
    if (model.hasRefineCtx)
      for (int i = 0; i < 6; i++)
        offRefCtx[i] = packLayer(model.refineCtx[i], i < 3 ? &model.refineCtx[i + 1] : nullptr);
    offRefBody[1] = packLayer(model.refineBody[1], nullptr);
    offRefOut = packLayer(model.refineOut, nullptr);

    uint64_t cSize = alignUp(std::max<size_t>(cbuf.size(), 256), 256);
    cbuf.resize((size_t)cSize, 0);
    constBuf = c->buffer(cSize, false, &totalGpuBytes);
    c->upload(constBuf, cbuf.data(), cSize);

    // 2. Internal textures (all kept in GENERAL layout)
    const uint32_t E = (uint32_t)cfg.eyes;
    const int nPairs = std::max(1, cfg.pairSlots);
    pyrTex = makeImage(W, H, 2 * E, 5, VK_FORMAT_R16_SFLOAT, true, false, &totalGpuBytes);
    for (int l = 0; l < 5; l++)
      featTex[l] = makeImage(W >> (l + 2), H >> (l + 2), 3 * 2 * E, 1, VK_FORMAT_R8G8B8A8_SNORM, true, true, &totalGpuBytes);
    dInitTex = makeImage(W / 64, H / 64, E, 1, VK_FORMAT_R32G32_SFLOAT, true, false, &totalGpuBytes);
    for (int l = 1; l <= 4; l++) {
      dLvlTex[l] = makeImage(W >> (l + 2), H >> (l + 2), E, 1, VK_FORMAT_R32G32_SFLOAT, true, false, &totalGpuBytes);
      if (l <= 3)
        dGatedTex[l] = makeImage(W >> (l + 2), H >> (l + 2), E, 1, VK_FORMAT_R32G32_SFLOAT, true, false, &totalGpuBytes);
    }
    dpTex = makeImage(W / 4, H / 4, E, 4, VK_FORMAT_R32G32_SFLOAT, true, false, &totalGpuBytes);
    pfTex = makeImage(W / 8, H / 8, E, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true, false, &totalGpuBytes);
    for (int i = 0; i <= kVsPairs; i++)
      flowGridTex[i] = makeImage(W / 4, H / 4, E, 1, VK_FORMAT_R32G32_SFLOAT, true, false, &totalGpuBytes, true);
    for (int p = 0; p < nPairs; p++) {
      flowDeltaS2[p] = makeImage(W / 2, H / 2, E, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true, false, &totalGpuBytes);
      maskDeltaS2[p] = makeImage(W / 2, H / 2, E, 1, VK_FORMAT_R16_SFLOAT, true, false, &totalGpuBytes);
    }
    dum2D = makeImage(1, 1, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    dumArrF = makeImage(1, 1, 1, 1, VK_FORMAT_R32G32_SFLOAT, true);
    dumArrI = makeImage(1, 1, 1, 1, VK_FORMAT_R8G8B8A8_SINT, true);

    VkCommandBuffer cmd = c->begin();
    auto initImg = [&](Img& im, bool clearZero = false) {
      imgBarrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED,
                 clearZero ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
                 0, clearZero ? VK_ACCESS_TRANSFER_WRITE_BIT : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 clearZero ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 im.layers, im.mips);
      if (clearZero) {
        VkClearColorValue z{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, im.mips, 0, im.layers};
        vkCmdClearColorImage(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &z, 1, &rng);
        imgBarrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   im.layers, im.mips);
      }
    };
    initImg(pyrTex);
    for (int l = 0; l < 5; l++) initImg(featTex[l]);
    initImg(dInitTex);
    for (int l = 1; l <= 4; l++) { initImg(dLvlTex[l]); if (l <= 3) initImg(dGatedTex[l]); }
    initImg(dpTex); initImg(pfTex);
    for (int i = 0; i <= kVsPairs; i++) initImg(flowGridTex[i], true);
    for (int p = 0; p < nPairs; p++) { initImg(flowDeltaS2[p]); initImg(maskDeltaS2[p]); }
    initImg(dum2D); initImg(dumArrF); initImg(dumArrI);
    c->submitWait(cmd);

    // 3. Aliased scratch buffer (identical to NativeFgEngine)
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
    offA2 = 0;
    uint64_t peakAlpha = std::max(offA1 + strideA1 * maxSlices, offA2 + strideA2 * maxSlices);

    uint64_t nL0 = (uint64_t)(W / 4) * (H / 4);
    strideGc = alignUp(nL0 * 16 * 2, 256);
    offGc0 = 0;
    offGc1 = alignUp(offGc0 + strideGc * E, 256);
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
    scratchBuf = c->buffer(scratchBytes, false, &totalGpuBytes);

    if (cfg.verify) {
      uint64_t inBytes = alignUp((uint64_t)3 * W * H * 4, 256);
      for (uint32_t e = 0; e < E; e++)
        for (int f = 0; f < 2; f++)
          verifyInBuf[e][f] = c->buffer(inBytes, false);
      verifyFlowEyeStride = alignUp((uint64_t)4 * W * H * 4, 256);
      verifyMaskOff = verifyFlowEyeStride * E;
      verifyMaskEyeStride = alignUp((uint64_t)W * H * 4, 256);
      verifyOutBuf = c->buffer(verifyMaskOff + verifyMaskEyeStride * E, false);
    }
  }

  void createPipelines() {
    VkSamplerCreateInfo spci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    spci.magFilter = spci.minFilter = VK_FILTER_LINEAR;
    spci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    spci.addressModeU = spci.addressModeV = spci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    spci.maxLod = VK_LOD_CLAMP_NONE;
    FVK(vkCreateSampler(c->dev, &spci, nullptr, &sampLin));
    spci.magFilter = spci.minFilter = VK_FILTER_NEAREST;
    spci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    FVK(vkCreateSampler(c->dev, &spci, nullptr, &sampPt));

    VkDescriptorSetLayoutBinding b0[6] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampLin},
        {5, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampPt},
    };
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 6; dli.pBindings = b0;
    FVK(vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &dsl0));

    VkDescriptorSetLayoutBinding b1[18];
    for (int i = 0; i < 10; i++) b1[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (int i = 0; i < 8; i++) b1[10 + i] = {(uint32_t)(10 + i), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    dli.bindingCount = 18; dli.pBindings = b1;
    FVK(vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &dsl1));

    VkDescriptorSetLayout dsls[2] = {dsl0, dsl1};
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 2; pli.pSetLayouts = dsls;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    FVK(vkCreatePipelineLayout(c->dev, &pli, nullptr, &pl));

    static const char* kNames[P_N] = {
        "IngestLumaPyr", "IngestLumaPyr2x", "IngestFromPlanar",
        "AlphaC0", "AlphaC1I8", "AlphaC2I8", "AlphaC3I8",
        "PrepareDp0", "TemporalGate", "Tinit",
        "WarpBicorr", "ConvI8_16Out", "ConvI8_16_S2", "GammaCOut",
        "WarpBicorrPack", "Gamma0I8", "Gamma0_16", "Gamma1I8", "GammaOut", "GammaOut16",
        "CtxUp1", "CtxOutAdd",
        "RefineUpStem", "RefineBody1OutTail",
        "NativeComposite", "VerifyFlowMask",
        "WarpBicorrMs",
        "NativeCompositeOnce",
    };
    for (int i = 0; i < P_N; i++) {
      auto code = readFile(cfg.spvDir + "/" + kNames[i] + ".spv");
      VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      smi.codeSize = code.size(); smi.pCode = (const uint32_t*)code.data();
      VkShaderModule sm;
      FVK(vkCreateShaderModule(c->dev, &smi, nullptr, &sm));
      VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
      cpi.layout = pl;
      FVK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe[i]));
      vkDestroyShaderModule(c->dev, sm, nullptr);
    }
  }

  VkDescriptorSet allocSet(VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &layout;
    VkDescriptorSet s;
    FVK(vkAllocateDescriptorSets(c->dev, &ai, &s));
    return s;
  }

  VkDescriptorSet makeBufSet(VkBuffer a, VkBuffer b, VkBuffer dst) {
    VkDescriptorSet s = allocSet(dsl0);
    VkDescriptorBufferInfo bi[4] = {{constBuf.b, 0, VK_WHOLE_SIZE}, {a, 0, VK_WHOLE_SIZE}, {b, 0, VK_WHOLE_SIZE}, {dst, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[4]{};
    for (int i = 0; i < 4; i++)
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
    vkUpdateDescriptorSets(c->dev, 4, wr, 0, nullptr);
    return s;
  }

  // Build a set 1 binding descriptor with safe typed defaults (override only specified t/u slots).
  VkDescriptorSet makeTexSet(std::initializer_list<std::pair<int, VkImageView>> srvs,
                             std::initializer_list<std::pair<int, VkImageView>> uavs,
                             bool t0to3Are2D = false, bool u0to1Are2D = false, bool u0IsInt = false) {
    VkDescriptorSet s = allocSet(dsl1);
    VkDescriptorImageInfo ii[18];
    VkWriteDescriptorSet wr[18];
    for (int i = 0; i < 10; i++)
      ii[i] = {VK_NULL_HANDLE, (t0to3Are2D && i < 4) ? dum2D.view : dumArrF.view, VK_IMAGE_LAYOUT_GENERAL};
    for (int i = 0; i < 8; i++)
      ii[10 + i] = {VK_NULL_HANDLE,
                    (u0to1Are2D && i < 2) ? dum2D.view : ((u0IsInt && i == 0) ? dumArrI.view : dumArrF.view),
                    VK_IMAGE_LAYOUT_GENERAL};
    for (auto& kv : srvs) ii[kv.first].imageView = kv.second;
    for (auto& kv : uavs) ii[10 + kv.first].imageView = kv.second;
    for (int i = 0; i < 18; i++) {
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, (uint32_t)i, 0, 1,
               i < 10 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               &ii[i], nullptr, nullptr};
    }
    vkUpdateDescriptorSets(c->dev, 18, wr, 0, nullptr);
    return s;
  }

  void createDescriptors() {
    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256 * 10},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256 * 8},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 256 * 2},
    };
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 256; dpi.poolSizeCount = 4; dpi.pPoolSizes = ps;
    FVK(vkCreateDescriptorPool(c->dev, &dpi, nullptr, &dp));

    dsBufMain = makeBufSet(scratchBuf.b, scratchBuf.b, scratchBuf.b);
    if (cfg.verify) {
      for (int e = 0; e < cfg.eyes; e++)
        for (int f = 0; f < 2; f++)
          dsBufVerifyIn[e][f] = makeBufSet(verifyInBuf[e][f].b, scratchBuf.b, scratchBuf.b);
      dsBufVerifyOut = makeBufSet(scratchBuf.b, scratchBuf.b, verifyOutBuf.b);
    }

    const int nPairs = std::max(1, cfg.pairSlots);
    dsScratch = makeTexSet({}, {});
    dsPyrSrv = makeTexSet({{0, pyrTex.srvView}}, {});
    dsPyrUav = makeTexSet({}, {{0, pyrTex.mipViews[0]}, {1, pyrTex.mipViews[1]}, {2, pyrTex.mipViews[2]},
                               {3, pyrTex.mipViews[3]}, {4, pyrTex.mipViews[4]}});
    for (int l = 0; l < 5; l++) dsFeatUav[l] = makeTexSet({}, {{0, featTex[l].view}}, false, false, true);
    for (int i = 0; i <= kVsPairs; i++) {
      dsTinit[i] = makeTexSet({{0, flowGridTex[i].srvView}, {1, featTex[4].srvView}}, {{0, dInitTex.view}});
      dsDpPrep[i] = makeTexSet({{0, flowGridTex[i].srvView}},
                               {{0, dpTex.mipViews[0]}, {1, dpTex.mipViews[1]}, {2, dpTex.mipViews[2]}, {3, dpTex.mipViews[3]}});
    }
    for (int l = 1; l <= 3; l++) {
      dsTgate[l - 1] = makeTexSet({{0, featTex[l].srvView}, {1, dLvlTex[l + 1].srvView}, {2, dpTex.srvView}},
                                  {{0, dGatedTex[l].view}});
      dsWbGated[l - 1] = makeTexSet({{0, featTex[l].srvView}, {1, dGatedTex[l].srvView}, {2, pfTex.srvView}, {3, dpTex.srvView}}, {});
      dsGammaCOutGated[l - 1] = makeTexSet({{0, dGatedTex[l].srvView}}, {{0, dLvlTex[l].view}});
    }
    for (int l = 0; l < 5; l++) {
      VkImageView dIn = (l == 4) ? dInitTex.srvView : dLvlTex[l + 1].srvView;
      dsWb[l] = makeTexSet({{0, featTex[l].srvView}, {1, dIn}, {2, pfTex.srvView}, {3, dpTex.srvView}}, {});
      if (l >= 1) dsGammaCOut[l] = makeTexSet({{0, dIn}}, {{0, dLvlTex[l].view}});
    }
    dsGammaOut1 = makeTexSet({{0, dLvlTex[2].srvView}}, {{0, dLvlTex[1].view}, {1, pfTex.view}});
    dsGammaOut1Gated = makeTexSet({{0, dGatedTex[1].srvView}}, {{0, dLvlTex[1].view}, {1, pfTex.view}});
    for (int p = 0; p < nPairs; p++) {
      dsGammaOut0[p] = makeTexSet({{0, dLvlTex[1].srvView}}, {{0, flowGridTex[p].view}, {1, pfTex.view}});
      dsRefStem[p] = makeTexSet({{0, pyrTex.srvView}, {1, flowGridTex[p].srvView}}, {});
      dsRefTail[p] = makeTexSet({}, {{0, flowDeltaS2[p].view}, {1, maskDeltaS2[p].view}});
      dsVerify[p] = makeTexSet({{0, flowGridTex[p].srvView}, {1, flowDeltaS2[p].srvView}, {2, maskDeltaS2[p].srvView}}, {});
    }
  }

  void createTextures(const std::vector<uint8_t>* prevImg, const std::vector<uint8_t>* curImg) {
    if (cfg.skipInternalTextures) return;
    auto defImg = [&]() {
      std::vector<uint8_t> img((size_t)OW * OH * 4);
      for (size_t i = 0; i < img.size(); i++) img[i] = (uint8_t)((i * 2654435761u) >> 24);
      return img;
    };
    std::vector<uint8_t> dImg = curImg ? *curImg : defImg();
    auto upImg = [&](Img& im, const std::vector<uint8_t>& rgba) {
      Buf st = c->buffer(rgba.size(), true);
      memcpy(st.map, rgba.data(), rgba.size());
      VkCommandBuffer cmd = c->begin();
      imgBarrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 1, 1);
      VkBufferImageCopy rg{};
      rg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      rg.imageExtent = {(uint32_t)OW, (uint32_t)OH, 1};
      vkCmdCopyBufferToImage(cmd, st.b, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
      imgBarrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, 1);
      c->submitWait(cmd);
      c->free(st);
    };
    for (int e = 0; e < cfg.eyes; e++) {
      for (int p = 0; p < 2; p++) {
        ring[e][p] = makeImage(OW, OH, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, false, false, nullptr, true);
        upImg(ring[e][p], (p == 0 && prevImg) ? *prevImg : dImg);
      }
      outTex[e] = makeImage(OW, OH, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, false, false, nullptr, true);
      VkCommandBuffer cmd = c->begin();
      imgBarrier(cmd, outTex[e].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, 1);
      c->submitWait(cmd);
    }
    int e1 = cfg.eyes > 1 ? 1 : 0;
    for (int par = 0; par < 2; par++) {
      int prevI = par ^ 1, curI = par;
      dsIngest[par] = makeTexSet(
          {{0, ring[0][prevI].srvView}, {1, ring[0][curI].srvView},
           {2, ring[e1][prevI].srvView}, {3, ring[e1][curI].srvView},
           {4, flowGridTex[0].srvView}, {5, flowDeltaS2[0].srvView}, {6, maskDeltaS2[0].srvView}},
          {{0, pyrTex.mipViews[0]}, {1, pyrTex.mipViews[1]}, {2, pyrTex.mipViews[2]},
           {3, pyrTex.mipViews[3]}, {4, pyrTex.mipViews[4]}},
          true, false, false);
      dsComposite[par] = makeTexSet(
          {{0, ring[0][prevI].srvView}, {1, ring[0][curI].srvView},
           {2, ring[e1][prevI].srvView}, {3, ring[e1][curI].srvView},
           {4, flowGridTex[0].srvView}, {5, flowDeltaS2[0].srvView}, {6, maskDeltaS2[0].srvView}},
          {{0, outTex[0].view}, {1, outTex[e1].view}},
          true, true, false);
    }
  }

  void createFrameObjects() {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c->pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 2;
    FVK(vkAllocateCommandBuffers(c->dev, &cai, cb));
    for (int i = 0; i < 2; i++) {
      VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
      FVK(vkCreateFence(c->dev, &fci, nullptr, &fen[i]));
    }
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 12;
    FVK(vkCreateQueryPool(c->dev, &qpi, nullptr, &qp));
  }

  void dispatch(VkCommandBuffer cmd, PipeId id, VkDescriptorSet s1, const uint32_t k[16], uint32_t gx, uint32_t gy, uint32_t gz,
                bool bar = true) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[id]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 1, 1, &s1, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, k);
    vkCmdDispatch(cmd, gx, gy, gz);
    if (bar) { memBarrier(cmd); lastBarriers++; }
  }

  void recordContextBranch(VkCommandBuffer cmd, uint32_t w1, uint32_t h1, const LayerOff ctxOff[6],
                           const ConvLayerSpec ctxSpec[6], uint64_t inOff, uint64_t inStride,
                           uint64_t hOff, uint64_t hStride, uint64_t outOff, uint64_t outStride,
                           uint64_t c1Off, uint64_t c2Off, uint64_t c4aOff, uint64_t c4bOff, float invQNext) {
    uint32_t w2 = w1 >> 1, h2 = h1 >> 1, w4 = w1 >> 2, h4 = h1 >> 2, E = (uint32_t)cfg.eyes;
    {
      uint32_t cin4 = (uint32_t)((ctxSpec[0].cin + 3) / 4);
      uint32_t k[16] = {w1, h1, cin4, 0u, ctxOff[0].w, ctxOff[0].b, ctxOff[0].s, f2u(ctxOff[0].invQ),
                        (uint32_t)inOff, (uint32_t)c1Off, (uint32_t)inStride, (uint32_t)strideCtx1,
                        f2u(ctxSpec[0].slope), 0, 0, 0};
      dispatch(cmd, P_CONV16, dsScratch, k, (w1 + 7) / 8, (h1 + 7) / 8, E);
    }
    {
      uint32_t k[16] = {w1, h1, w2, h2, ctxOff[1].w, ctxOff[1].b, ctxOff[1].s, f2u(ctxOff[1].invQ),
                        (uint32_t)c1Off, (uint32_t)c2Off, (uint32_t)strideCtx1, (uint32_t)strideCtx2,
                        f2u(ctxSpec[1].slope), 0, 0, 0};
      dispatch(cmd, P_CONV16_S2, dsScratch, k, (w2 + 7) / 8, (h2 + 7) / 8, E);
    }
    {
      uint32_t k[16] = {w2, h2, w4, h4, ctxOff[2].w, ctxOff[2].b, ctxOff[2].s, f2u(ctxOff[2].invQ),
                        (uint32_t)c2Off, (uint32_t)c4aOff, (uint32_t)strideCtx2, (uint32_t)strideCtx4A,
                        f2u(ctxSpec[2].slope), 0, 0, 0};
      dispatch(cmd, P_CONV16_S2, dsScratch, k, (w4 + 7) / 8, (h4 + 7) / 8, E);
    }
    {
      uint32_t k[16] = {w4, h4, 4u, 1u, ctxOff[3].w, ctxOff[3].b, ctxOff[3].s, 0u,
                        (uint32_t)c4aOff, (uint32_t)c4bOff, (uint32_t)strideCtx4A, (uint32_t)strideCtx4B,
                        f2u(ctxSpec[3].slope), 0, 0, 0};
      dispatch(cmd, P_CONV16, dsScratch, k, (w4 + 7) / 8, (h4 + 7) / 8, E);
    }
    {
      float invQUp1 = (ctxSpec[4].qin > 0.0f) ? (1.0f / ctxSpec[4].qin) : 0.0f;
      float x2Ratio = (ctxSpec[2].qin > 0.0f && ctxSpec[4].qin > 0.0f && std::fabs(ctxSpec[2].qin - ctxSpec[4].qin) > 1e-7f)
                        ? (ctxSpec[2].qin / ctxSpec[4].qin) : 1.0f;
      uint32_t k[16] = {w2, h2, w4, h4, ctxOff[4].w, ctxOff[4].b, ctxOff[4].s, f2u(invQUp1),
                        (uint32_t)c4bOff, (uint32_t)c2Off, (uint32_t)c1Off, (uint32_t)strideCtx4B,
                        (uint32_t)strideCtx2, (uint32_t)strideCtx1, f2u(ctxSpec[4].slope), f2u(x2Ratio)};
      dispatch(cmd, P_CTX_UP1, dsScratch, k, (w2 + 7) / 8, (h2 + 7) / 8, E);
    }
    {
      float invQOut = (ctxSpec[5].qin > 0.0f) ? (1.0f / ctxSpec[5].qin) : 0.0f;
      uint32_t k[16] = {w1, h1, w2, h2, ctxOff[5].w, ctxOff[5].b, ctxOff[5].s, f2u(invQOut),
                        (uint32_t)c1Off, (uint32_t)hOff, (uint32_t)outOff, (uint32_t)strideCtx1,
                        (uint32_t)hStride, (uint32_t)outStride, f2u(invQNext), 0u};
      dispatch(cmd, P_CTX_OUT_ADD, dsScratch, k, (w1 + 7) / 8, (h1 + 7) / 8, E);
    }
  }

  void record(VkCommandBuffer cmd, int slot, int parity, bool ingest, float alpha, bool doComposite, int pair) {
    FVK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    FVK(vkBeginCommandBuffer(cmd, &bi));
    recordImpl(cmd, slot, parity, ingest, alpha, doComposite, pair, -1, (uint32_t)OW, (uint32_t)OH, true);
    FVK(vkEndCommandBuffer(cmd));
  }

  void recordImpl(VkCommandBuffer cmd, int slot, int parity, bool ingest, float alpha, bool doComposite, int pair,
                  int extSet, uint32_t outW, uint32_t outH, bool recordTs, const Once* once = nullptr) {
    lastBarriers = 0;
    uint32_t E = (uint32_t)cfg.eyes;
    uint32_t q0 = (uint32_t)slot * 6;
    VkDescriptorSet ingDs = (extSet >= 0) ? extSets[extSet].dsIngest[parity & 1] : dsIngest[parity & 1];
    VkDescriptorSet cmpDs = (extSet >= 0) ? extSets[extSet].dsComposite[parity & 1] : dsComposite[parity & 1];
    if (recordTs) {
      vkCmdResetQueryPool(cmd, qp, q0, 6);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, q0 + 0);
    }
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsBufMain, 0, nullptr);

    // Stage 1: Ingest + Front
    if (ingest) {
      bool exact2x = (outW == 2 * (uint32_t)W && outH == 2 * (uint32_t)H);
      uint32_t k[16] = {(uint32_t)W, (uint32_t)H, outW, outH,
                        E, f2u(model.lumaW[0]), f2u(model.lumaW[1]), f2u(model.lumaW[2]),
                        f2u(model.lumaB), 0, 0, 0, 0, 0, 0, 0};
      dispatch(cmd, exact2x ? P_INGEST2X : P_INGEST, ingDs, k,
               (uint32_t)(W + 31) / 32, (uint32_t)(H + 31) / 32, 2 * E);
    } else {
      for (int e = 0; e < cfg.eyes; e++) {
        for (int f = 0; f < 2; f++) {
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsBufVerifyIn[e][f], 0, nullptr);
          uint32_t k[16] = {(uint32_t)W, (uint32_t)H, (uint32_t)e, (uint32_t)f,
                            (uint32_t)(e * 2 + f), f2u(model.lumaW[0]), f2u(model.lumaW[1]), f2u(model.lumaW[2]),
                            f2u(model.lumaB), 0, 0, 0, 0, 0, 0, 0};
          dispatch(cmd, P_INGEST_PLANAR, dsPyrUav, k, (uint32_t)(W + 31) / 32, (uint32_t)(H + 31) / 32, 1, false);
        }
      }
      memBarrier(cmd); lastBarriers++;
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsBufMain, 0, nullptr);
    }
    if (recordTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q0 + 1);

    // Stage 2: Alpha Feature Pyramid
    const bool useCache = cfg.featCache && !cfg.verify && hasPrevFlow;
    const uint32_t nSlices = useCache ? E : (2 * E);
    const uint32_t pyrBase = useCache ? 1u : 0u, pyrStep = useCache ? 2u : 1u;
    const uint32_t prevFeatSlot = useCache ? (uint32_t)lastCurFeatSlot : 0u;
    const uint32_t curFeatSlot = useCache ? (uint32_t)(lastCurFeatSlot ^ 1) : 1u;
    const uint32_t featBase = useCache ? curFeatSlot : 0u, featStep = useCache ? 2u : 1u;
    auto lvlOff = [&](int l, uint64_t l0) {
      uint64_t o = 0;
      for (int i = 0; i < l; i++) o += alignUp(l0 >> (2 * i), 256);
      return o;
    };
    for (int l = 0; l < 5; l++) {
      uint32_t inW = W >> l, inH = H >> l, outW = inW >> 1, outH = inH >> 1;
      uint32_t k[16] = {inW, inH, outW, outH, offAlpha[0].w, offAlpha[0].b, f2u(offAlpha[0].invQ), f2u(model.alpha[0].slope),
                        pyrBase, pyrStep, (uint32_t)(offA0 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4)), (uint32_t)l,
                        (uint32_t)strideA0, 0, 0, 0};
      dispatch(cmd, P_ALPHA0, dsPyrSrv, k, (outW + 7) / 8, (outH + 7) / 8, nSlices, false);
    }
    memBarrier(cmd); lastBarriers++;
    for (int l = 0; l < 5; l++) {
      uint32_t lw = W >> (l + 1), lh = H >> (l + 1);
      uint64_t off = lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
      uint32_t k[16] = {lw, lh, (uint32_t)strideA0, (uint32_t)strideA1,
                        offAlpha[1].w, offAlpha[1].b, offAlpha[1].s, f2u(offAlpha[1].invQ),
                        0, (uint32_t)(offA0 + off), (uint32_t)(offA1 + off), f2u(model.alpha[1].slope), 0, 0, 0, 0};
      dispatch(cmd, P_ALPHA1, dsScratch, k, (lw + 7) / 8, (lh + 7) / 8, nSlices, false);
    }
    memBarrier(cmd); lastBarriers++;
    for (int l = 0; l < 5; l++) {
      uint32_t inW = W >> (l + 1), inH = H >> (l + 1), outW = inW >> 1, outH = inH >> 1;
      uint64_t sOff = offA1 + lvlOff(l, (uint64_t)(W / 2) * (H / 2) * 4);
      uint64_t dOff = offA2 + lvlOff(l, (uint64_t)(W / 4) * (H / 4) * 12);
      uint32_t k[16] = {inW, inH, outW, outH, offAlpha[2].w, offAlpha[2].b, offAlpha[2].s, f2u(offAlpha[2].invQ),
                        (uint32_t)sOff, (uint32_t)dOff, (uint32_t)strideA1, (uint32_t)strideA2,
                        f2u(model.alpha[2].slope), 0, 0, 0};
      dispatch(cmd, P_ALPHA2, dsScratch, k, (outW + 7) / 8, (outH + 7) / 8, nSlices, false);
    }
    memBarrier(cmd); lastBarriers++;
    for (int l = 0; l < 5; l++) {
      uint32_t lw = W >> (l + 2), lh = H >> (l + 2);
      uint64_t sOff = offA2 + lvlOff(l, (uint64_t)(W / 4) * (H / 4) * 12);
      uint32_t k[16] = {lw, lh, (uint32_t)sOff, (uint32_t)strideA2,
                        offAlpha[3].w, offAlpha[3].b, offAlpha[3].s, featBase, featStep, 0, 0, 0, 0, 0, 0, 0};
      dispatch(cmd, P_ALPHA3, dsFeatUav[l], k, (lw + 7) / 8, (lh + 7) / 8, nSlices, false);
    }
    memBarrier(cmd); lastBarriers++;
    if (recordTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q0 + 2);

    // Stage 3: Tinit + Pyramid L4..L0
    if (hasPrevFlow && (model.temporalAllLevels || model.gateLevelMask != 0)) {
      uint32_t w0 = W >> 2, h0 = H >> 2;
      uint32_t k[16] = {w0, h0, w0 >> 1, h0 >> 1, w0 >> 2, h0 >> 2, w0 >> 3, h0 >> 3, 0, 0, 0, 0, 0, 0, 0, 0};
      dispatch(cmd, P_PREP_DP0, dsDpPrep[prevFlowIdx], k, (w0 + 15) / 16, (h0 + 15) / 16, E);
    }
    {
      uint32_t gW = W >> 6, gH = H >> 6;
      uint32_t k[16] = {(uint32_t)(W / 4), (uint32_t)(H / 4), gW, gH, prevFeatSlot, curFeatSlot, 1u, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      dispatch(cmd, P_TINIT, dsTinit[prevFlowIdx], k, gW, gH, E);
    }
    for (int l = 4; l >= 2; l--) {
      uint32_t lw = W >> (l + 2), lh = H >> (l + 2);
      bool doGate = (l <= 3) && hasPrevFlow && (model.temporalAllLevels || ((model.gateLevelMask & (1u << l)) != 0));
      float dMul = doGate ? 1.0f : ((l == 4) ? 1.0f : 2.0f);
      if (doGate) {
        uint32_t k[16] = {lw, lh, prevFeatSlot, curFeatSlot, (uint32_t)l, f2u(model.temporalGateMargin), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        dispatch(cmd, P_TGATE, dsTgate[l - 1], k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, prevFeatSlot, curFeatSlot, f2u(dMul), (uint32_t)offGc0, (uint32_t)strideGc, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        dispatch(cmd, model.gcMultiCorr ? P_WB_MS : P_WB, doGate ? dsWbGated[l - 1] : dsWb[l], k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, model.gcMultiCorr ? 5u : 3u, 0u, offGammaC[0].w, offGammaC[0].b, offGammaC[0].s, f2u(offGammaC[0].invQ),
                          (uint32_t)offGc0, (uint32_t)offGc1, (uint32_t)strideGc, (uint32_t)strideGc,
                          f2u(model.gammaC[0].slope), 0, 0, 0};
        dispatch(cmd, P_CONV16, dsScratch, k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, 4u, 0u, offGammaC[1].w, offGammaC[1].b, offGammaC[1].s, f2u(offGammaC[1].invQ),
                          (uint32_t)offGc1, (uint32_t)offGc0, (uint32_t)strideGc, (uint32_t)strideGc,
                          f2u(model.gammaC[1].slope), 0, 0, 0};
        dispatch(cmd, P_CONV16, dsScratch, k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, 4u, 1u, offGammaC[2].w, offGammaC[2].b, offGammaC[2].s, 0,
                          (uint32_t)offGc0, (uint32_t)offGc1, (uint32_t)strideGc, (uint32_t)strideGc,
                          f2u(model.gammaC[2].slope), 0, 0, 0};
        dispatch(cmd, P_CONV16, dsScratch, k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, (uint32_t)offGc1, (uint32_t)strideGc, offGammaC[3].w, offGammaC[3].b, f2u(dMul), 0, 0, 0, 0, 0, 0, 0, 0, 0};
        dispatch(cmd, P_GAMMAC_OUT, doGate ? dsGammaCOutGated[l - 1] : dsGammaCOut[l], k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
    }
    for (int l = 1; l >= 0; l--) {
      uint32_t lw = W >> (l + 2), lh = H >> (l + 2);
      bool writePf = (l == 1);
      uint32_t hasPf = (l == 0) ? 1u : 0u;
      bool doGate = (l == 1) && hasPrevFlow && ((model.gateLevelMask & (1u << 1)) != 0);
      float dMul = doGate ? 1.0f : 2.0f;
      if (doGate) {
        uint32_t k[16] = {lw, lh, prevFeatSlot, curFeatSlot, 1u, f2u(model.temporalGateMargin), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        dispatch(cmd, P_TGATE, dsTgate[0], k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        float invQCtx = (model.hasGammaCtx && model.gammaCtx[0].qin > 0.0f) ? (1.0f / model.gammaCtx[0].qin) : 0.0f;
        uint32_t k[16] = {lw, lh, prevFeatSlot, curFeatSlot, f2u(dMul), (uint32_t)offGIn, (uint32_t)strideGIn, hasPf,
                          f2u(1.0f / model.gamma[0].qin), model.hasTFlow ? 1u : 0u, hasPrevFlow ? 1u : 0u, (uint32_t)l,
                          (uint32_t)offGCtxIn, (uint32_t)strideGCtxIn, f2u(invQCtx), model.hasGammaCtx ? 1u : 0u};
        dispatch(cmd, P_WBPACK, doGate ? dsWbGated[0] : dsWb[l], k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      uint32_t gCin4 = (uint32_t)((model.gamma[0].cin + 3) / 4);
      if (model.gammaCh == 8 && !model.hasGammaCtx) {
        uint32_t k0[16] = {lw, lh, gCin4, 0, offGamma[0].w, offGamma[0].b, offGamma[0].s, f2u(offGamma[0].invQ),
                           (uint32_t)offGIn, (uint32_t)offG0, (uint32_t)strideGIn, (uint32_t)strideG0,
                           f2u(model.gamma[0].slope), 0, 0, 0};
        dispatch(cmd, P_GAMMA0, dsScratch, k0, (lw + 7) / 8, (lh + 7) / 8, E);
        uint32_t k1[16] = {lw, lh, 0, 0, offGamma[1].w, offGamma[1].b, offGamma[1].s, 0,
                           (uint32_t)offG0, (uint32_t)offG1, (uint32_t)strideG0, (uint32_t)strideG1,
                           f2u(model.gamma[1].slope), 0, 0, 0};
        dispatch(cmd, P_GAMMA1, dsScratch, k1, (lw + 7) / 8, (lh + 7) / 8, E);
      } else {
        uint32_t k0[16] = {lw, lh, gCin4, model.hasGammaCtx ? 1u : 0u, offGamma[0].w, offGamma[0].b, offGamma[0].s, f2u(offGamma[0].invQ),
                           (uint32_t)offGIn, (uint32_t)offG0, (uint32_t)strideGIn, (uint32_t)strideG0,
                           f2u(model.gamma[0].slope), 0, 0, 0};
        dispatch(cmd, P_GAMMA0_16, dsScratch, k0, (lw + 7) / 8, (lh + 7) / 8, E);
        uint64_t g1In = offG0, g1St = strideG0;
        if (model.hasGammaCtx) {
          float invQG1 = (model.gamma[1].qin > 0.0f) ? (1.0f / model.gamma[1].qin) : 0.0f;
          recordContextBranch(cmd, lw, lh, offGammaCtx, model.gammaCtx, offGCtxIn, strideGCtxIn,
                              offG0, strideG0, offGIn, strideGIn,
                              offGCtx1, offGCtx2, offGCtx4A, offGCtx4B, invQG1);
          g1In = offGIn; g1St = strideGIn;
        }
        uint32_t k1[16] = {lw, lh, 4u, 1u, offGamma[1].w, offGamma[1].b, offGamma[1].s, 0u,
                           (uint32_t)g1In, (uint32_t)offG1, (uint32_t)g1St, (uint32_t)strideG1,
                           f2u(model.gamma[1].slope), 0, 0, 0};
        dispatch(cmd, P_CONV16, dsScratch, k1, (lw + 7) / 8, (lh + 7) / 8, E);
      }
      {
        uint32_t k[16] = {lw, lh, (uint32_t)offG1, (uint32_t)strideG1, offGamma[2].w, offGamma[2].b, f2u(dMul), writePf ? 1u : 0u,
                          0, 0, 0, 0, 0, 0, 0, 0};
        VkDescriptorSet outDs = writePf ? (doGate ? dsGammaOut1Gated : dsGammaOut1) : dsGammaOut0[pair];
        dispatch(cmd, model.gammaCh == 16 ? P_GAMMA_OUT16 : P_GAMMA_OUT, outDs, k, (lw + 7) / 8, (lh + 7) / 8, E);
      }
    }
    if (recordTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q0 + 3);

    // Stage 4: RefineUp
    {
      uint32_t w4 = W / 4, h4 = H / 4;
      {
        uint32_t k[16] = {w4, h4, 0u, 1u, offRefStem.w, offRefStem.b, f2u(offRefStem.invQ), f2u(model.refineStem.slope),
                          (uint32_t)offRStem, (uint32_t)strideRef, model.refineTIn ? 1u : 0u, offRefTWeight,
                          f2u(2.0f * alpha - 1.0f), 0, 0, 0};
        dispatch(cmd, P_REF_STEM, dsRefStem[pair], k, (w4 + 3) / 4, h4, E);
      }
      {
        uint32_t k[16] = {w4, h4, 4u, model.hasRefineCtx ? 1u : 0u,
                          offRefBody[0].w, offRefBody[0].b, offRefBody[0].s, f2u(offRefBody[0].invQ),
                          (uint32_t)offRStem, (uint32_t)offRB0, (uint32_t)strideRef, (uint32_t)strideRefB0,
                          f2u(model.refineBody[0].slope), 0, 0, 0};
        dispatch(cmd, P_CONV16, dsScratch, k, (w4 + 7) / 8, (h4 + 7) / 8, E);
      }
      uint64_t tailIn = offRB0, tailSt = strideRefB0;
      if (model.hasRefineCtx) {
        float invQB1 = (model.refineBody[1].qin > 0.0f) ? (1.0f / model.refineBody[1].qin) : 0.0f;
        recordContextBranch(cmd, w4, h4, offRefCtx, model.refineCtx, offRStem, strideRef,
                            offRB0, strideRefB0, offRStem, strideRef,
                            offRCtx1, offRCtx2, offRCtx4A, offRCtx4B, invQB1);
        tailIn = offRStem; tailSt = strideRef;
      }
      {
        uint32_t k[16] = {w4, h4, (uint32_t)tailIn, (uint32_t)tailSt,
                          offRefBody[1].w, offRefBody[1].b, offRefBody[1].s, offRefOut.w,
                          offRefOut.b, f2u(model.refineBody[1].slope), 0, 0, 0, 0, 0, 0};
        dispatch(cmd, P_REF_TAIL, dsRefTail[pair], k, (w4 + 7) / 8, (h4 + 7) / 8, E);
      }
    }
    if (recordTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q0 + 4);

    if (cfg.verify) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsBufVerifyOut, 0, nullptr);
      uint32_t k[16] = {(uint32_t)W, (uint32_t)H, (uint32_t)verifyMaskOff, (uint32_t)verifyFlowEyeStride,
                        (uint32_t)verifyMaskEyeStride, f2u(model.upMaskBias), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      dispatch(cmd, P_VERIFY_OUT, dsVerify[pair], k, (uint32_t)(W + 7) / 8, (uint32_t)(H + 7) / 8, E);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsBufMain, 0, nullptr);
    }

    // Stage 5: Composite
    if (doComposite) {
      uint32_t k[16] = {(uint32_t)W, (uint32_t)H, outW, outH,
                        f2u(rule), f2u(alpha), f2u(model.upMaskBias), 0, 0, 0, 0, 0, 0, 0, 0, 0};
      if (!once) dispatch(cmd, P_COMPOSITE, cmpDs, k, (outW + 7) / 8, (outH + 7) / 8, E);
      for (uint32_t e = 0; once && e < E; e++) {  // eye by eye: the homography is the eye's own
        k[2] = once->w, k[3] = once->h;
        k[7] = (once->turned ? 1u : 0u) | e << 1;
        for (int i = 0; i < 8; i++) k[8 + i] = f2u(once->prevUv[e][i]);
        dispatch(cmd, P_COMPOSITE_ONCE, cmpDs, k, (once->w + 7) / 8, (once->h + 7) / 8, 1, e + 1 == E);
      }
    }
    if (recordTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q0 + 5);

    if (!cfg.verify) prevFlowIdx = pair;
    hasPrevFlow = true;
    lastCurFeatSlot = (int)curFeatSlot;
  }
};

}  // namespace af::fgvk
