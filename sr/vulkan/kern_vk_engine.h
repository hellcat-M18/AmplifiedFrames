// Vulkan kern engine (2026-12-19, AGENTS.md "Vulkan kern engine"): the context, the weight file, the pipelines (Shared)
// and one eye's engine (Engine), plus the D3D11 texture import (Windows). Used by kern_vk.cpp (tests) and the SteamVR
// driver (driver/af_vk_sr.cpp). Errors throw std::runtime_error.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11_4.h>
#include <dxgi1_6.h>
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

#include "../../engine/core/paths.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

// errors throw (the engine also runs inside the SteamVR driver, which must not exit)
[[noreturn]] inline void kvkFail(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof b, fmt, ap);
  va_end(ap);
  throw std::runtime_error(b);
}

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) kvkFail("%s:%d %s -> %d", __FILE__, __LINE__, #x, (int)r_); } while (0)

static std::vector<char> readFile(const std::string& path) {
  std::ifstream f(af::pathOf(path), std::ios::binary);
  if (!f) kvkFail("cannot read %s", path.c_str());
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct PC {
  uint32_t W, H, OW, OH, qw, qh, fw, fh;
  float sx, sy;
  uint32_t histOn, wOff, bOff, aOff;
  float rcasMax, taaMax;
  uint32_t pw, pad0, pad1, pad2;
  float hm[9];      // the history's motion (output px this frame -> previous frame), hwarp
  uint32_t hwarp;
  float jx, jy;     // VR: current frame pose jitter in input eye px
};
static_assert(sizeof(PC) == 128, "push constants");

static uint16_t toHalf(float f) {  // round to nearest even, no NaN handling needed for weights
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000u;
    uint32_t sh = (uint32_t)(14 - e);
    uint32_t hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (hm & 1))) hm++;
    return (uint16_t)(sign | hm);
  }
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  uint32_t hm = m >> 13, rem = m & 0x1fffu;
  uint32_t h = sign | ((uint32_t)e << 10) | hm;
  if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
  return (uint16_t)h;
}

static float fromHalf(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, x;
  if (e == 0) {
    if (m == 0) x = sign;
    else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; x = sign | ((e + 127 - 15) << 23) | (m << 13); }
  } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
  else x = sign | ((e + 127 - 15) << 23) | (m << 13);
  float f; memcpy(&f, &x, 4);
  return f;
}

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceSize size = 0; void* map = nullptr; };

struct Ctx {
  VkInstance inst{};
  VkPhysicalDevice phys{};
  VkDevice dev{};
  VkQueue queue{};
  uint32_t qfam = 0;
  VkCommandPool pool{};
  VkPhysicalDeviceMemoryProperties mem{};
  float tsPeriod = 1;
  bool hasExecProps = false;
  bool hasIntDot = false;
  bool useCoopMat = true;
  VkImageUsageFlags testUsage = 0;  // tests that read the engine's images back set TRANSFER_SRC
  bool computeOnlyQueue = false;
  const char* queuePriority = "NORMAL";
  PFN_vkGetCalibratedTimestampsKHR fnCalibratedTs = nullptr;

  /** luid (8 bytes, optional): the device with this adapter LUID (the D3D side's), else the first discrete GPU.
   *  queueMode: 0 = async compute, 1 = graphics+compute, -1 = env KVK_GFX_QUEUE (default async compute).
   *  wantCoopMat: false disables VK_KHR_cooperative_matrix extension/features (for non-CM paths). It is also off when
   *  coopMatGate (optional, asked once the device is chosen) says no, or the device lacks what the shaders need. */
  std::function<bool(VkPhysicalDevice)> coopMatGate;
  void init(const void* luid = nullptr, int queueMode = -1, bool wantCoopMat = true) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "kern_vk";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto pd : pds) {  // the first discrete GPU, else the first device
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
        if (phys) { VkPhysicalDeviceProperties p0; vkGetPhysicalDeviceProperties(phys, &p0); if (p0.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue; }
        phys = pd;
      }
    }
    if (!phys) kvkFail("no Vulkan device%s", luid ? " with the D3D adapter's LUID" : "");
    const std::string miss = missingFeatures(phys);
    if (!miss.empty()) kvkFail("this GPU or its driver lacks %s", miss.c_str());
    if (wantCoopMat && coopMatGate && !coopMatGate(phys)) wantCoopMat = false;
    if (wantCoopMat && !coopMatUsable(inst, phys)) wantCoopMat = false;
    useCoopMat = wantCoopMat;
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(phys, &pr);
    tsPeriod = pr.limits.timestampPeriod;
    printf("device: %s (driver %u.%u.%u)\n", pr.deviceName, VK_VERSION_MAJOR(pr.driverVersion), VK_VERSION_MINOR(pr.driverVersion), VK_VERSION_PATCH(pr.driverVersion));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
    const bool preferGfx = queueMode == 1 ? true
                         : queueMode == 0 ? false
                                          : (getenv("KVK_GFX_QUEUE") && atoi(getenv("KVK_GFX_QUEUE")) != 0);
    qfam = 0;
    computeOnlyQueue = false;
    bool foundQ = false;
    if (!preferGfx) {
      for (uint32_t i = 0; i < n; i++) {
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
          qfam = i;
          computeOnlyQueue = true;
          foundQ = true;
          break;
        }
      }
    }
    if (!foundQ) {
      for (uint32_t i = 0; i < n; i++) {
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
          qfam = i;
          foundQ = true;
          break;
        }
      }
    }
    if (!foundQ) {
      for (uint32_t i = 0; i < n; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
          qfam = i;
          computeOnlyQueue = !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT);
          foundQ = true;
          break;
        }
      }
    }
    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    fcm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    void** pNextTail = &f13.pNext;
    if (wantCoopMat) {
      *pNextTail = &fcm;
      pNextTail = &fcm.pNext;
    }
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f12.pNext = &f13; f11.pNext = &f12;
    f12.shaderFloat16 = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;  // interop: the D3D11 shared fence
    if (wantCoopMat) {
      f12.shaderInt8 = VK_TRUE;  // botQ (int8 cooperative matrices)
      f12.vulkanMemoryModel = VK_TRUE;
      f12.vulkanMemoryModelDeviceScope = VK_TRUE;
    }
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan13Features avail13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 avail2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    avail2.pNext = &avail13;
    vkGetPhysicalDeviceFeatures2(phys, &avail2);
    hasIntDot = avail13.shaderIntegerDotProduct == VK_TRUE;
    f13.shaderIntegerDotProduct = hasIntDot ? VK_TRUE : VK_FALSE;  // FG (fg/vulkan) runs on this device too
    if (wantCoopMat) {
      f13.subgroupSizeControl = VK_TRUE;
      f13.computeFullSubgroups = VK_TRUE;
    }
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.features.shaderInt16 = VK_TRUE;  // the shaders declare Int16 (validation layer, 12/19)
    f2.features.shaderStorageImageExtendedFormats = VK_TRUE;  // MFSR's R16 luma ring (12/20)
    f2.pNext = &f11;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    std::vector<const char*> exts;
    if (wantCoopMat) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef _WIN32
    exts.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    exts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#endif
    bool hasKhrGlobalPrio = false, hasExtGlobalPrio = false;
    bool hasKhrCalTs = false, hasExtCalTs = false;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fep{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    {
      uint32_t ne = 0;
      vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> ep(ne);
      vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, ep.data());
      for (auto& e : ep) {
        if (strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
          hasExecProps = true;
          exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
          fep.pipelineExecutableInfo = VK_TRUE;
          *pNextTail = &fep;
          pNextTail = &fep.pNext;
        } else if (strcmp(e.extensionName, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) {
          hasKhrGlobalPrio = true;
        } else if (strcmp(e.extensionName, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) {
          hasExtGlobalPrio = true;
        } else if (strcmp(e.extensionName, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0) {
          hasKhrCalTs = true;
        } else if (strcmp(e.extensionName, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0) {
          hasExtCalTs = true;
        }
      }
    }
    if (hasKhrCalTs) exts.push_back(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    else if (hasExtCalTs) exts.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    const bool useGlobalPrio = (hasKhrGlobalPrio || hasExtGlobalPrio) &&
                               !(getenv("KVK_NO_GLOBAL_PRIO") && atoi(getenv("KVK_NO_GLOBAL_PRIO")) != 0);
    if (useGlobalPrio) {
      exts.push_back(hasKhrGlobalPrio ? VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME : VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);
    }
    dci.enabledExtensionCount = (uint32_t)exts.size(); dci.ppEnabledExtensionNames = exts.data();
    queuePriority = "NORMAL";
    VkResult cr = VK_ERROR_UNKNOWN;
    if (useGlobalPrio) {
      struct PrioTry { VkQueueGlobalPriorityKHR p; const char* name; };
      const PrioTry tries[] = {
          {VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR, "REALTIME"},
          {VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR, "HIGH"},
      };
      for (const auto& t : tries) {
        VkDeviceQueueGlobalPriorityCreateInfoKHR gpi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
        gpi.globalPriority = t.p;
        qci.pNext = &gpi;
        cr = vkCreateDevice(phys, &dci, nullptr, &dev);
        if (cr == VK_SUCCESS) {
          queuePriority = t.name;
          break;
        }
        dev = VK_NULL_HANDLE;
      }
    }
    if (cr != VK_SUCCESS) {
      qci.pNext = nullptr;
      queuePriority = "NORMAL";
      VK(vkCreateDevice(phys, &dci, nullptr, &dev));
    }
    printf("queue: family %u (%s), global priority %s\n", qfam, computeOnlyQueue ? "async compute" : "graphics+compute",
           queuePriority);
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfam;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
    if (hasKhrCalTs) fnCalibratedTs = (PFN_vkGetCalibratedTimestampsKHR)vkGetDeviceProcAddr(dev, "vkGetCalibratedTimestampsKHR");
    else if (hasExtCalTs) fnCalibratedTs = (PFN_vkGetCalibratedTimestampsKHR)vkGetDeviceProcAddr(dev, "vkGetCalibratedTimestampsEXT");
  }

  /** What every path needs and the device does not have ("" = all there). Only asks, creates nothing. */
  static std::string missingFeatures(VkPhysicalDevice pd) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pd, &pr);
    if (pr.apiVersion < VK_API_VERSION_1_3) return "Vulkan 1.3";
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f11.pNext = &f12; f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    std::string s;
    auto need = [&](VkBool32 have, const char* n) { if (!have) s += (s.empty() ? "" : ", ") + std::string(n); };
    need(f12.shaderFloat16, "16-bit float shaders");
    need(f12.timelineSemaphore, "timeline semaphores");
    need(f11.storageBuffer16BitAccess, "16-bit storage buffers");
    need(f2.features.shaderInt16, "16-bit integer shaders");
    need(f2.features.shaderStorageImageExtendedFormats, "extended storage image formats");
    return s;
  }
  static bool hasExtension(VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ep(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ep.data());
    for (auto& e : ep) if (strcmp(e.extensionName, name) == 0) return true;
    return false;
  }
  /** The device reports what entryCM / botCM / headCM use: 16x16x16 f16 x f16 + f32 in a 32-wide subgroup. Reported is
   *  not proven (driver/af_gpu_check.h). */
  static bool coopMatUsable(VkInstance inst, VkPhysicalDevice pd) {
    if (!hasExtension(pd, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) return false;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f13.pNext = &fc; f12.pNext = &f13; f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!fc.cooperativeMatrix || !f12.shaderInt8 || !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope ||
        !f13.subgroupSizeControl || !f13.computeFullSubgroups) return false;
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p13;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (p13.minSubgroupSize > 32 || p13.maxSubgroupSize < 32 ||
        !(p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) return false;
    auto fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
        inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    uint32_t n = 0;
    if (!fn || fn(pd, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkCooperativeMatrixPropertiesKHR> v(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    fn(pd, &n, v.data());
    for (auto& m : v)
      if (m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR &&
          m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
          m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) return true;
    return false;
  }

  // VK_KHR_cooperative_matrix shapes (M x N x K, A/B/C/result types) the device offers
  void printCoopMat() {
    auto fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!fn) { printf("cooperative matrix: not available\n"); return; }
    uint32_t n = 0;
    fn(phys, &n, nullptr);
    std::vector<VkCooperativeMatrixPropertiesKHR> v(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    fn(phys, &n, v.data());
    auto ty = [](VkComponentTypeKHR t) {
      switch (t) { case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16"; case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "s8"; case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "s32"; case VK_COMPONENT_TYPE_UINT32_KHR: return "u32"; default: return "?"; }
    };
    for (auto& p : v) printf("cooperative matrix: %ux%ux%u  A %s B %s C %s R %s  scope %d\n", p.MSize, p.NSize, p.KSize,
                             ty(p.AType), ty(p.BType), ty(p.CType), ty(p.ResultType), (int)p.scope);
    for (auto fm : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM}) {
      VkFormatProperties fp;
      vkGetPhysicalDeviceFormatProperties(phys, fm, &fp);
      const auto f = fp.optimalTilingFeatures;
      printf("format %s: sampled %d storage %d xfer_src %d xfer_dst %d\n",
             fm == VK_FORMAT_R8G8B8A8_UNORM ? "R8G8B8A8_UNORM" : "B8G8R8A8_UNORM",
             !!(f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT), !!(f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
             !!(f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT), !!(f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT));
    }
  }

  void destroy() {
    if (dev) { vkDeviceWaitIdle(dev); vkDestroyCommandPool(dev, pool, nullptr); vkDestroyDevice(dev, nullptr); }
    if (inst) vkDestroyInstance(inst, nullptr);
    dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; phys = VK_NULL_HANDLE;
  }

  uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want) return i;
    kvkFail("no memory type");
  }

  Buf buffer(VkDeviceSize size, bool host) {
    Buf b;
    b.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(dev, &bci, nullptr, &b.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memType(mr.memoryTypeBits, host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK(vkAllocateMemory(dev, &mai, nullptr, &b.m));
    VK(vkBindBufferMemory(dev, b.b, b.m, 0));
    if (host) VK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
  }

  void free(Buf& b) {
    if (b.b) { vkDestroyBuffer(dev, b.b, nullptr); vkFreeMemory(dev, b.m, nullptr); }
    b = Buf{};
  }

  VkCommandBuffer begin() {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    return cb;
  }

  void submitWait(VkCommandBuffer cb) {
    VK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, pool, 1, &cb);
  }

  void upload(Buf& dst, const void* data, VkDeviceSize size) {
    Buf st = buffer(size, true);
    memcpy(st.map, data, size);
    VkCommandBuffer cb = begin();
    VkBufferCopy c{0, 0, size};
    vkCmdCopyBuffer(cb, st.b, dst.b, 1, &c);
    submitWait(cb);
    free(st);
  }

  void download(Buf& src, void* data, VkDeviceSize size) {
    Buf st = buffer(size, true);
    VkCommandBuffer cb = begin();
    VkBufferCopy c{0, 0, size};
    vkCmdCopyBuffer(cb, src.b, st.b, 1, &c);
    submitWait(cb);
    memcpy(data, st.map, size);
    free(st);
  }
};

static void barrier(VkCommandBuffer cb) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// the weight file (export_kern_vk.py)
struct Model {
  int f4, nBot, kernP, taa, sub, nR, cin, po, q8, mfsrK, taps, localAa, inAa;
  float rcasMax, taaMax, r0, rStep;
  std::vector<float> w;
  uint32_t entryW, entryB, entryA, headW, headB, botBase, layerSize;
  uint32_t qScale = 0, qW = 0, qMulAdd = 0;  // qat8: act scales, int8 weights, per (r, layer) mul / add

  void load(const std::string& path) {
    auto d = readFile(path);
    const int32_t* h = (const int32_t*)d.data();
    if (d.size() < 80 || h[0] != 0x314B564B) kvkFail("%s: not a kvk file", path.c_str());
    f4 = h[1]; nBot = h[2]; kernP = h[3]; taa = h[4]; sub = h[5]; nR = h[6]; cin = h[7]; po = h[8]; q8 = h[11]; mfsrK = h[12]; taps = h[10]; localAa = h[13]; inAa = h[14];
    if (localAa < 0 || localAa > 2) kvkFail("%s: localAa %d (0..2)", path.c_str(), localAa);
    if (inAa < 0 || inAa > 6) kvkFail("%s: inAa %d (0..6)", path.c_str(), inAa);
    if (taps != 12 && !(taps == 3 && mfsrK)) kvkFail("%s: taps %d (12, or 3 with MFSR)", path.c_str(), taps);
    const float* fl = (const float*)(d.data() + 64);
    rcasMax = fl[0]; taaMax = fl[1]; r0 = fl[2]; rStep = fl[3];
    size_t n = (d.size() - 80) / 4;
    w.assign((const float*)(d.data() + 80), (const float*)(d.data() + 80) + n);
    entryW = 0; entryB = entryW + cin * f4; entryA = entryB + f4;
    headW = entryA + f4; headB = headW + f4 * po; botBase = headB + po;
    layerSize = 9 * f4 * f4 + 2 * f4;
    size_t end = botBase + (size_t)nR * nBot * layerSize;
    if (q8) {
      qScale = (uint32_t)end; qW = qScale + nBot + 1; qMulAdd = qW + (uint32_t)(nBot * 9 * f4 * f4);
      end = qMulAdd + (size_t)nR * nBot * 2 * f4;
    }
    if (end != n) kvkFail("kvk size mismatch");
  }
  uint32_t bot(int r, int l) const { return botBase + (uint32_t)(r * nBot + l) * layerSize; }
  uint32_t mulAdd(int r, int l) const { return qMulAdd + (uint32_t)(r * nBot + l) * 2 * f4; }
};

static const char* kPasses[] = {"load", "warpHist", "diff", "entry", "entryCM", "entryH", "bot", "botCM", "botQ", "botH", "head", "headCM", "headH", "filterRcas"};
enum { P_LOAD, P_WARP, P_DIFF, P_ENTRY, P_ENTRYCM, P_ENTRYH, P_BOT, P_BOTCM, P_BOTQ, P_BOTH, P_HEAD, P_HEADCM, P_HEADH, P_FILTER, P_N };
static const int kBufBindings = 16;
static const int kBindings = 26;  // + 24 prmR (sampled 2D array), 25 prmW (storage 2D array, RGBA16F)
static uint32_t asU(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

struct Img {
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkImageView arrView = VK_NULL_HANDLE;  // a 2D array view (MFSR ring bindings)
  void destroy(VkDevice d) {
    if (arrView) vkDestroyImageView(d, arrView, nullptr);
    arrView = VK_NULL_HANDLE;
    if (view) vkDestroyImageView(d, view, nullptr);
    if (img) vkDestroyImage(d, img, nullptr);
    if (mem) vkFreeMemory(d, mem, nullptr);
    view = VK_NULL_HANDLE; img = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
  }
};

// a device-local 2D image with `layers` layers in GENERAL layout, its 2D array view (and a 2D view of layer 0)
static Img makeArrayImage(Ctx* c, uint32_t w, uint32_t h, uint32_t layers, VkFormat fmt) {
  Img im;
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt;
  ici.extent = {w, h, 1}; ici.mipLevels = 1; ici.arrayLayers = layers; ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | c->testUsage;
  ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  VK(vkCreateImage(c->dev, &ici, nullptr, &im.img));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(c->dev, im.img, &mr);
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = c->memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VK(vkAllocateMemory(c->dev, &mai, nullptr, &im.mem));
  VK(vkBindImageMemory(c->dev, im.img, im.mem, 0));
  VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vci.image = im.img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; vci.format = fmt;
  vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  VK(vkCreateImageView(c->dev, &vci, nullptr, &im.arrView));
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.subresourceRange.layerCount = 1;
  VK(vkCreateImageView(c->dev, &vci, nullptr, &im.view));
  VkCommandBuffer cb = c->begin();
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = im.img; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
  c->submitWait(cb);
  return im;
}

// pipelines and weights shared by every engine (eye)
struct Shared {
  Ctx* c;
  Model m;
  Buf wts, wtsH, mask, wtsQ;
  Img dummyImg, dummyLum, dummyPrm;  // dummyLum: R16, dummyPrm: RGBA16F
  VkSampler linSamp = VK_NULL_HANDLE;
  uint32_t headWHOff = 0;
  bool out8 = true;
  int botMode = 1;  // 0: scalar, 1: cm, 2: int8 (qat8 models, botQ), 3: half (non-CM fp16)
  bool directIn = false, directOut = false, noLoad = false;
  VkDescriptorSetLayout dsl{};
  VkPipelineLayout pl{};
  VkPipeline pipe[P_N]{};

  bool bgra = false;  // VR: B8G8R8A8 input / output
  void destroy() {
    if (!c || !c->dev) return;
    for (auto& p_ : pipe) if (p_) vkDestroyPipeline(c->dev, p_, nullptr);
    if (pl) vkDestroyPipelineLayout(c->dev, pl, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(c->dev, dsl, nullptr);
    if (linSamp) vkDestroySampler(c->dev, linSamp, nullptr);
    linSamp = VK_NULL_HANDLE;
    dummyImg.destroy(c->dev);
    dummyLum.destroy(c->dev);
    dummyPrm.destroy(c->dev);
    for (Buf* b : {&wts, &wtsH, &mask, &wtsQ}) c->free(*b);
    for (auto& p_ : pipe) p_ = VK_NULL_HANDLE;
    pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE;
  }
  void printStats() const {
    if (!c->hasExecProps) { printf("pipeline executable properties not supported\n"); return; }
    auto getExecs = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(c->dev, "vkGetPipelineExecutablePropertiesKHR");
    auto getStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(c->dev, "vkGetPipelineExecutableStatisticsKHR");
    if (!getExecs || !getStats) return;
    for (int i = 0; i < P_N; i++) {
      if (!pipe[i]) continue;
      VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
      pi.pipeline = pipe[i];
      uint32_t ne = 0;
      if (getExecs(c->dev, &pi, &ne, nullptr) != VK_SUCCESS || ne == 0) continue;
      std::vector<VkPipelineExecutablePropertiesKHR> ex(ne, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
      getExecs(c->dev, &pi, &ne, ex.data());
      for (uint32_t e = 0; e < ne; e++) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pipe[i]; ei.executableIndex = e;
        uint32_t ns = 0;
        getStats(c->dev, &ei, &ns, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> st(ns, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        getStats(c->dev, &ei, &ns, st.data());
        printf("[stats] %-10s (%s, sg=%u):", kPasses[i], ex[e].name, ex[e].subgroupSize);
        for (auto& s : st) {
          switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: printf(" %s=%u", s.name, s.value.b32); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: printf(" %s=%lld", s.name, (long long)s.value.i64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: printf(" %s=%llu", s.name, (unsigned long long)s.value.u64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: printf(" %s=%.1f", s.name, s.value.f64); break;
            default: break;
          }
        }
        printf("\n");
      }
    }
  }
  void init(Ctx* ctx, const std::string& model, std::string spvDir, bool o8, int bm, bool bgraIo = false,
            bool dirIn = false, bool dirOut = false, bool skipLoad = false) {
    bgra = bgraIo;
    directIn = dirIn;
    directOut = dirOut;
    noLoad = dirIn && skipLoad;
    c = ctx;
    out8 = o8; botMode = bm;
    m.load(model);
    if (m.inAa) noLoad = false;  // load applies input AA into ring/img
    if (m.mfsrK) {
      noLoad = false;  // load also writes the raw input ring
      if (botMode != 1 && botMode != 3) kvkFail("MFSR models need cooperative matrix or half path (KVK_BOT=cm|half)");
      if (m.mfsrK > 5 || m.sub != 1 || m.taa) kvkFail("MFSR: K <= 5, sub 1, no TAA");
    }
    if (m.f4 != 16 && m.f4 != 32) kvkFail("shaders are built for F4 16 / 32, model has %d", m.f4);
    if (botMode == 3 && (m.botBase % 8 != 0)) kvkFail("half path requires 8-element aligned botBase (got %u)", m.botBase);
    if (botMode == 2 && !m.q8) kvkFail("int8 needs a qat8 model");
    if ((botMode == 1 || botMode == 2) && !c->useCoopMat) kvkFail("cooperative matrices are off or not usable on this device");
    std::string fdir = spvDir + "/f" + std::to_string(m.f4);
    if (std::ifstream(af::pathOf(fdir + "/load.spv"))) spvDir = fdir;
    // Ensure head bias has padding to 16-channel blocks for headCM
    int nHeadBlk = (m.sub * m.sub + 1) / 2;
    size_t headBPad = (size_t)nHeadBlk * 16;
    std::vector<float> wf = m.w;
    if (m.headB + headBPad > wf.size()) wf.resize(m.headB + headBPad, 0.0f);
    wts = c->buffer(wf.size() * 4, false);
    c->upload(wts, wf.data(), wf.size() * 4);
    headWHOff = (uint32_t)((m.w.size() + 7) / 8 * 8);
    std::vector<uint16_t> wh(headWHOff + (size_t)nHeadBlk * 16 * m.f4, 0);
    for (size_t i = 0; i < m.w.size(); i++) wh[i] = toHalf(m.w[i]);
    // Transpose entry [ch][in16][out F4] -> [ch][out F4][in16] for ColMajor MatB loads.
    // Non-CM half path (botMode == 3) keeps [ch][in16][out F4] so out-channel vector loads are contiguous.
    if (botMode != 3) {
      int nEntryCh = m.cin / 16;
      for (int ch = 0; ch < nEntryCh; ch++) {
        uint32_t off = m.entryW + (uint32_t)(ch * 16 * m.f4);
        for (int ci = 0; ci < 16; ci++)
          for (int co = 0; co < m.f4; co++)
            wh[off + co * 16 + ci] = toHalf(m.w[off + ci * m.f4 + co]);
      }
    }
    // Head weights at headWHOff:
    //   CM path: [blk][out16][in F4] for ColMajor MatB loads.
    //   Non-CM half path (botMode == 3): [blk][in F4][out16] so out-channel Half8 loads are contiguous.
    for (int blk = 0; blk < nHeadBlk; blk++) {
      for (int ci = 0; ci < m.f4; ci++)
        for (int co = 0; co < 16; co++) {
          int pc = blk * 16 + co;
          uint16_t v = (pc < m.po) ? toHalf(m.w[m.headW + ci * m.po + pc]) : 0;
          if (botMode == 3) wh[headWHOff + (blk * m.f4 + ci) * 16 + co] = v;
          else wh[headWHOff + (blk * 16 + co) * m.f4 + ci] = v;
        }
    }
    // Transpose bot 3x3 matrices [tap][in][out] -> [tap][out][in] so CooperativeMatrixB ColumnMajor loads are vectorized.
    // Non-CM half path (botMode == 3) keeps [tap][in][out] so out-channel vector loads are contiguous.
    if (botMode != 3) {
      for (int r = 0; r < m.nR; r++) {
        for (int l = 0; l < m.nBot; l++) {
          uint32_t base = m.bot(r, l);
          for (int t = 0; t < 9; t++) {
            uint32_t off = base + (uint32_t)(t * m.f4 * m.f4);
            for (int ci = 0; ci < m.f4; ci++)
              for (int co = 0; co < m.f4; co++)
                wh[off + co * m.f4 + ci] = toHalf(m.w[off + ci * m.f4 + co]);
          }
        }
      }
    }
    if (wh.size() % 8 != 0) wh.resize((wh.size() + 7) / 8 * 8, 0);
    wtsH = c->buffer(wh.size() * 2, false);
    c->upload(wtsH, wh.data(), wh.size() * 2);
    // int8 bot weights (qat8): the file's int values [layer][tap][out][in], 4 per uint
    std::vector<uint32_t> wq(m.q8 ? (size_t)m.nBot * 9 * m.f4 * m.f4 / 4 : 4, 0);
    if (m.q8)
      for (size_t i = 0; i < (size_t)m.nBot * 9 * m.f4 * m.f4; i++)
        wq[i / 4] |= ((uint32_t)(int32_t)std::lround(m.w[m.qW + i]) & 255u) << (8 * (i % 4));
    wtsQ = c->buffer(wq.size() * 4, false);
    c->upload(wtsQ, wq.data(), wq.size() * 4);
    std::vector<float> mk(32 * 16, 0.0f);
    std::fill(mk.begin(), mk.begin() + 16 * 16, 1.0f);
    mask = c->buffer(mk.size() * 4, false);
    c->upload(mask, mk.data(), mk.size() * 4);
    {  // 1x1 dummy image for bindings 16/17 when direct I/O is off
      VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ici.imageType = VK_IMAGE_TYPE_2D; ici.format = VK_FORMAT_R8G8B8A8_UNORM;
      ici.extent = {1, 1, 1}; ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      VK(vkCreateImage(c->dev, &ici, nullptr, &dummyImg.img));
      VkMemoryRequirements mr;
      vkGetImageMemoryRequirements(c->dev, dummyImg.img, &mr);
      VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      mai.allocationSize = mr.size;
      mai.memoryTypeIndex = c->memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      VK(vkAllocateMemory(c->dev, &mai, nullptr, &dummyImg.mem));
      VK(vkBindImageMemory(c->dev, dummyImg.img, dummyImg.mem, 0));
      VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = dummyImg.img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = VK_FORMAT_R8G8B8A8_UNORM;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      VK(vkCreateImageView(c->dev, &vci, nullptr, &dummyImg.view));
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      VK(vkCreateImageView(c->dev, &vci, nullptr, &dummyImg.arrView));
      VkCommandBuffer cb = c->begin();
      VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      ib.image = dummyImg.img; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
      c->submitWait(cb);
    }
    dummyLum = makeArrayImage(c, 1, 1, 1, VK_FORMAT_R16_UNORM);
    dummyPrm = makeArrayImage(c, 1, 1, 3, VK_FORMAT_R16G16B16A16_SFLOAT);
    VkSamplerCreateInfo spci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    spci.magFilter = VK_FILTER_LINEAR; spci.minFilter = VK_FILTER_LINEAR;
    spci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    spci.addressModeU = spci.addressModeV = spci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK(vkCreateSampler(c->dev, &spci, nullptr, &linSamp));
    VkDescriptorSetLayoutBinding b[kBindings];
    for (int i = 0; i < kBufBindings; i++) b[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[16] = {16, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[17] = {17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[18] = {18, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &linSamp};
    b[19] = {19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[20] = {20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[21] = {21, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[22] = {22, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[23] = {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[24] = {24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[25] = {25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = kBindings; dli.pBindings = b;
    VK(vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VK(vkCreatePipelineLayout(c->dev, &pli, nullptr, &pl));
    uint32_t spec[12] = {(uint32_t)m.sub, (uint32_t)m.taa, out8 ? 1u : 0u, botMode == 2 ? 1u : 0u, bgra ? 1u : 0u,
                         directIn ? 1u : 0u, directOut ? 1u : 0u, noLoad ? 1u : 0u, (uint32_t)m.mfsrK, m.taps == 3 ? 1u : 0u,
                         (uint32_t)m.localAa, (uint32_t)m.inAa};
    VkSpecializationMapEntry me[12] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}, {5, 20, 4}, {6, 24, 4}, {7, 28, 4},
                                       {8, 32, 4}, {9, 36, 4}, {10, 40, 4}, {11, 44, 4}};
    VkSpecializationInfo si{12, me, sizeof(spec), spec};
    const bool wantStats = c->hasExecProps && getenv("KVK_STATS") && atoi(getenv("KVK_STATS")) != 0;
    for (int i = 0; i < P_N; i++) {
      const bool isCmPass = (i == P_ENTRYCM || i == P_BOTCM || i == P_BOTQ || i == P_HEADCM);
      const bool isHalfPass = (i == P_ENTRYH || i == P_BOTH || i == P_HEADH);
      const bool isScalarPass = (i == P_ENTRY || i == P_BOT || i == P_HEAD);
      // only this mode's passes: a pipeline that is not used can still fail or crash in a driver
      if (isHalfPass && botMode != 3) continue;
      if (isScalarPass && botMode != 0) continue;
      if (isCmPass && (botMode == 0 || botMode == 3)) continue;
      if ((i == P_BOTQ && botMode != 2) || (i == P_BOTCM && botMode != 1)) continue;
      auto code = readFile(spvDir + "/" + kPasses[i] + ".spv");
      VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      smi.codeSize = code.size(); smi.pCode = (const uint32_t*)code.data();
      VkShaderModule sm;
      VK(vkCreateShaderModule(c->dev, &smi, nullptr, &sm));
      VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      if (wantStats) cpi.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
      // the cooperative matrix pass: one wave32 subgroup per workgroup
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
      rss.requiredSubgroupSize = 32;
      bool needWave32 = isCmPass;
      cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, needWave32 ? &rss : nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, kPasses[i], &si};
      cpi.layout = pl;
      VK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe[i]));
      vkDestroyShaderModule(c->dev, sm, nullptr);
    }
    if (wantStats) printStats();
  }

  // the entry pass's weights (+ 1 / scale of bot 0's input for int8)
  void entryParams(PC& q) const {
    q.wOff = m.entryW; q.bOff = m.entryB; q.aOff = m.entryA;
    if (botMode == 2) q.pad1 = asU(1.0f / m.w[m.qScale]);
  }
  int entryPass(uint32_t qw, uint32_t qh, uint32_t& gx, uint32_t& gy) const {
    auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
    if (botMode == 3) { gx = cdiv(qw, 16); gy = cdiv(qh, 8); return P_ENTRYH; }
    if (botMode >= 1) { gx = cdiv(qw, 16); gy = qh; return P_ENTRYCM; }
    gx = cdiv(qw, 8); gy = cdiv(qh, 8); return P_ENTRY;
  }
  // bot layer l at r index ri: its pass, its push-constant offsets, tile size (cols x rows) and z groups per workgroup
  int botParams(PC& q, int ri, int l, uint32_t& rows, uint32_t* colsOut = nullptr, uint32_t* gzOut = nullptr) const {
    static uint32_t botRows = getenv("KVK_BOT_ROWS") ? atoi(getenv("KVK_BOT_ROWS")) : 4;
    q.wOff = m.bot(ri, l); q.bOff = q.wOff + 9 * m.f4 * m.f4; q.aOff = q.bOff + m.f4;
    if (gzOut) *gzOut = 1;
    if (botMode == 3) {
      if (colsOut) *colsOut = 16;
      rows = 8;
      return P_BOTH;
    }
    if (botMode == 2) {
      q.wOff = (uint32_t)(l * 9 * m.f4 * m.f4 / 4);
      q.bOff = m.mulAdd(ri, l); q.pad1 = q.bOff + m.f4;
      q.pad0 = asU(m.w[m.qScale + l + 1]);
      q.pad2 = (l == m.nBot - 1) ? 1u : 0u;
      static uint32_t qRows = getenv("KVK_BOTQ_ROWS") ? atoi(getenv("KVK_BOTQ_ROWS")) : 4;
      if (colsOut) *colsOut = 16;
      rows = qRows;  // BOTQ_ROWS of the botQ shader
      return P_BOTQ;
    }
    if (colsOut) *colsOut = (botMode == 1) ? 16 : 8;
    rows = botMode == 1 ? botRows : 8;
    return botMode == 1 ? P_BOTCM : P_BOT;
  }
  int headPass(uint32_t qw, uint32_t qh, uint32_t& gx, uint32_t& gy) const {
    auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
    if (botMode == 3) { gx = cdiv(qw, 16); gy = cdiv(qh, 8); return P_HEADH; }
    if (botMode >= 1) { gx = cdiv(qw, 16); gy = qh; return P_HEADCM; }
    gx = cdiv(qw, 8); gy = cdiv(qh, 8); return P_HEAD;
  }
};

// one eye: its buffers, its history
struct Engine {
  Shared* s;
  Ctx* c;
  uint32_t W = 0, H = 0, OW = 0, OH = 0, qw = 0, qh = 0, fw = 0, fh = 0, pw = 0;
  int rIndex = 0;
  Buf in, img, dif, X[2], XQ[2], prm, hist[2], histWarp, out;
  // MFSR (B1): the raw input ring (K + 1 RGBA8 layers), per-frame maps, the past frames' motion and jitter
  Img ring, lum, prmTex;
  Buf mfsrB;
  std::vector<float> mfsrHost;
  double Hc[5][9] = {}, Hp[5][9] = {};  // composed: this frame's / the previous frame's input px -> past frame k's
  float jp[5][2] = {}, jpPrev[5][2] = {}, jLast[2] = {0, 0};
  int mfsrCount = 0;                      // frames since reset (past frames available, capped at K)
  int mfsrValid = 0;
  long long frameNo = 0;                  // ring position
  float hm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // VR: the history's motion for the next frame (setMotion)
  bool hwarp = false;
  float jx = 0.0f, jy = 0.0f;                  // VR: current frame pose jitter in input eye px
  float rcasBoost = 0.0f;                      // VR: user-requested additive RCAS sharpening (0..1)
  VkDescriptorPool dp{};
  VkDescriptorSet set[3][2][2]{};  // [input slot 0/1 = ring, 2 = FG mid][x parity][history parity]
  int cur = 0;                     // history parity: this frame reads hist[cur]
  int ringCur = 0;                 // direct input slot (0 or 1 = ring parity, 2 = FG mid)
  bool hasHist = false;

  void destroy() {
    if (!c || !c->dev) return;
    if (dp) vkDestroyDescriptorPool(c->dev, dp, nullptr);
    dp = VK_NULL_HANDLE;
    for (Buf* b : {&in, &img, &dif, &X[0], &X[1], &XQ[0], &XQ[1], &prm, &hist[0], &hist[1], &histWarp, &out, &mfsrB}) c->free(*b);
    ring.destroy(c->dev);
    lum.destroy(c->dev);
    prmTex.destroy(c->dev);
  }
  void init(Shared* sh, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    s = sh; c = sh->c;
    W = w; H = h; OW = ow; OH = oh;
    qw = (W + 3) / 4; qh = (H + 3) / 4;
    fw = qw * s->m.sub; fh = qh * s->m.sub;
    pw = (qw + 15) / 16 * 16 + 2;
    float r = 0.5f * ((float)OW / W + (float)OH / H);
    rIndex = std::clamp((int)std::lround((r - s->m.r0) / s->m.rStep), 0, s->m.nR - 1);
    if (!s->directIn) in = c->buffer((VkDeviceSize)W * H * 4, false);
    else in = c->buffer(16, false);
    if (!s->noLoad && !s->m.mfsrK) img = c->buffer((VkDeviceSize)W * H * 8, false);
    else img = c->buffer(16, false);
    // dif and the history belong to the TAA models: the shaders touch them only with taa (2027-01-02: 16 bytes without)
    const bool taa = s->m.taa != 0;
    dif = c->buffer(taa ? (VkDeviceSize)W * H * 2 : 16, false);
    VkDeviceSize xs = (VkDeviceSize)pw * (qh + 2) * s->m.f4 * 2;
    for (auto& x : X) x = c->buffer(xs, false);
    for (auto& x : XQ) x = c->buffer(s->botMode == 2 ? xs / 2 : 16, false);  // int8 features
    prm = c->buffer(16, false);
    prmTex = makeArrayImage(c, fw, fh, s->m.mfsrK ? 3u : 2u, VK_FORMAT_R16G16B16A16_SFLOAT);
    const int K = s->m.mfsrK;
    mfsrHost.assign(1 + 20 * std::max(K, 1), 0.0f);
    mfsrB = c->buffer(mfsrHost.size() * 4, false);
    if (K) {  // the ring: K + 1 layers of the raw input, RGBA8, and its luma, R16
      ring = makeArrayImage(c, W, H, (uint32_t)K + 1, VK_FORMAT_R8G8B8A8_UNORM);
      lum = makeArrayImage(c, W, H, (uint32_t)K + 1, VK_FORMAT_R16_UNORM);
    }
    for (int k = 0; k < 5; k++) for (int i = 0; i < 9; i++) Hc[k][i] = Hp[k][i] = (i % 4 == 0) ? 1.0 : 0.0;
    for (auto* x : {&hist[0], &hist[1], &histWarp}) *x = c->buffer(taa ? (VkDeviceSize)OW * OH * 4 : 16, false);
    if (!s->directOut) out = c->buffer((VkDeviceSize)OW * OH * (s->out8 ? 4 : 8), false);
    else out = c->buffer(16, false);
    VkCommandBuffer cb = c->begin();  // zero borders (and everything else)
    for (Buf* b : {&X[0], &X[1], &XQ[0], &XQ[1], &hist[0], &hist[1]}) vkCmdFillBuffer(cb, b->b, 0, VK_WHOLE_SIZE, 0);
    c->submitWait(cb);
    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12 * (kBufBindings + 1)},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 48},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 48},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 12},
    };
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 12; dpi.poolSizeCount = 4; dpi.pPoolSizes = ps;
    VK(vkCreateDescriptorPool(c->dev, &dpi, nullptr, &dp));
    for (int rp = 0; rp < 3; rp++) for (int xp = 0; xp < 2; xp++) for (int hp = 0; hp < 2; hp++) {
      VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &s->dsl;
      VK(vkAllocateDescriptorSets(c->dev, &dai, &set[rp][xp][hp]));
      Buf* bs[kBufBindings] = {&in, &img, &dif, &X[xp], &X[1 - xp], &prm, &hist[hp], &hist[1 - hp], &out, &s->wts,
                               &s->wtsH, &s->mask, &XQ[xp], &XQ[1 - xp], &s->wtsQ, &histWarp};
      VkDescriptorBufferInfo bi[kBufBindings];
      VkDescriptorImageInfo ii[2] = {
          {VK_NULL_HANDLE, s->dummyImg.view, VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, s->dummyImg.view, VK_IMAGE_LAYOUT_GENERAL},
      };
      VkWriteDescriptorSet wr[kBufBindings + 9];
      for (int i = 0; i < kBufBindings; i++) {
        bi[i] = {bs[i]->b, 0, VK_WHOLE_SIZE};
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
      }
      wr[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 16, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii[0], nullptr, nullptr};
      wr[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], nullptr, nullptr};
      VkDescriptorBufferInfo mbi{mfsrB.b, 0, VK_WHOLE_SIZE};
      VkImageView rv = ring.arrView ? ring.arrView : s->dummyImg.arrView;
      VkDescriptorImageInfo ri[2] = {{VK_NULL_HANDLE, rv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, rv, VK_IMAGE_LAYOUT_GENERAL}};
      wr[18] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 19, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mbi, nullptr};
      wr[19] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 20, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ri[0], nullptr, nullptr};
      wr[20] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 21, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ri[1], nullptr, nullptr};
      VkImageView lv = lum.arrView ? lum.arrView : s->dummyLum.arrView;
      VkDescriptorImageInfo li[2] = {{VK_NULL_HANDLE, lv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, lv, VK_IMAGE_LAYOUT_GENERAL}};
      wr[21] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 22, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &li[0], nullptr, nullptr};
      wr[22] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 23, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &li[1], nullptr, nullptr};
      VkImageView pv = prmTex.arrView ? prmTex.arrView : s->dummyPrm.arrView;
      VkDescriptorImageInfo pi_[2] = {{VK_NULL_HANDLE, pv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, pv, VK_IMAGE_LAYOUT_GENERAL}};
      wr[23] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 24, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &pi_[0], nullptr, nullptr};
      wr[24] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 25, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pi_[1], nullptr, nullptr};
      vkUpdateDescriptorSets(c->dev, 25, wr, 0, nullptr);
    }
  }

  /** out1: where in1 goes (default: outV, as in0 and midV) */
  void setDirectIo(VkImageView in0, VkImageView in1, VkImageView outV, VkImageView midV = VK_NULL_HANDLE,
                   VkImageView out1 = VK_NULL_HANDLE) {
    VkImageView ins[3] = {in0 ? in0 : s->dummyImg.view, in1 ? in1 : s->dummyImg.view,
                          midV ? midV : s->dummyImg.view};
    VkImageView ov = outV ? outV : s->dummyImg.view;
    for (int rp = 0; rp < 3; rp++) for (int xp = 0; xp < 2; xp++) for (int hp = 0; hp < 2; hp++) {
      VkDescriptorImageInfo ii[2] = {
          {VK_NULL_HANDLE, ins[rp], VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, out1 && rp == 1 ? out1 : ov, VK_IMAGE_LAYOUT_GENERAL},
      };
      VkWriteDescriptorSet wr[2] = {
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 16, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii[0], nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], nullptr, nullptr},
      };
      vkUpdateDescriptorSets(c->dev, 2, wr, 0, nullptr);
    }
  }

  PC pc() const {
    PC p{};
    p.W = W; p.H = H; p.OW = OW; p.OH = OH; p.qw = qw; p.qh = qh; p.fw = fw; p.fh = fh;
    p.sx = (float)W / OW; p.sy = (float)H / OH;
    p.histOn = (s->m.taa && hasHist) ? 1 : 0;
    p.rcasMax = s->m.rcasMax; p.taaMax = s->m.taaMax;
    p.pw = pw;
    memcpy(p.hm, hm, sizeof(hm));
    p.hwarp = (p.histOn && hwarp) ? 1u : 0u;
    p.jx = jx;
    p.jy = jy;
    return p;
  }
  /** VR: the motion of this frame's output px to the previous frame's (row-major 3x3, corner origin); warp false: the
   *  history is used where it lies (video). reset drops the history. jx/jy: current frame pose jitter in input eye px. */
  /** MFSR (B1): this frame's motion m (row-major 3x3: this frame's unjittered input px -> the previous frame's, corner
   *  origin) and jitter (jitX, jitY: input px, the engine's sign, as setMotion: a pixel centre i + 0.5 samples view
   *  position i + 0.5 - jit). Call before record() every frame; reset drops the past frames. */
  void setMfsr(const float m[9], bool reset, float jitX, float jitY) {
    const int K = s->m.mfsrK;
    if (reset) mfsrCount = 0;
    jx = jitX; jy = jitY;
    for (int k = K - 1; k >= 0; k--) {
      if (k == 0) { for (int i = 0; i < 9; i++) Hc[0][i] = m[i]; jp[0][0] = jLast[0]; jp[0][1] = jLast[1]; continue; }
      for (int r = 0; r < 3; r++) for (int cc = 0; cc < 3; cc++) {  // Hc[k] = Hp[k - 1] . m
        double a = 0;
        for (int t = 0; t < 3; t++) a += Hp[k - 1][r * 3 + t] * m[t * 3 + cc];
        Hc[k][r * 3 + cc] = a;
      }
      jp[k][0] = jpPrev[k - 1][0]; jp[k][1] = jpPrev[k - 1][1];
    }
    mfsrValid = std::min(mfsrCount, K);
    // the per-frame floats (kern_vk.hlsl mfsrP): F_k = T(+jp_k) Hc[k] (torch jitter = -engine jitter), E_k = F_k T(-j)
    // Pre-normalized to past UV [0, 1] and taking raw integer pixel indices (ix, iy) / (ox, oy):
    //   Euv_k * (ix, iy, 1)  = diag(1/W, 1/H, 1) * E_k * (ix + 0.5, iy + 0.5, 1)
    //   Fuv_k * (ox, oy, 1)  = diag(1/W, 1/H, 1) * F_k * ((ox + 0.5) * W/OW, (oy + 0.5) * H/OH, 1)
    // Invalid frames (k >= mfsrValid) map to (1e6, 1e6) so in-bounds is 0 without a separate valid load.
    auto& f = mfsrHost;
    const int L = K + 1;
    const double invW = 1.0 / W, invH = 1.0 / H;
    const double sx = (double)W / OW, sy = (double)H / OH;
    f[0] = (float)(frameNo % L);
    for (int k = 0; k < K; k++) {
      f[1 + k] = (float)(((frameNo - 1 - k) % L + L) % L);
      f[1 + K + k] = k < mfsrValid ? 1.0f : 0.0f;
      if (k >= mfsrValid) {
        const float out[9] = {0, 0, 1e6f, 0, 0, 1e6f, 0, 0, 1};
        for (int i = 0; i < 9; i++) { f[1 + 2 * K + 9 * k + i] = out[i]; f[1 + 11 * K + 9 * k + i] = out[i]; }
        continue;
      }
      double F[9];
      for (int i = 0; i < 9; i++) F[i] = Hc[k][i];
      for (int cc = 0; cc < 3; cc++) { F[cc] += jp[k][0] * Hc[k][6 + cc]; F[3 + cc] += jp[k][1] * Hc[k][6 + cc]; }
      double E[9];
      for (int r = 0; r < 3; r++) {
        E[r * 3] = F[r * 3]; E[r * 3 + 1] = F[r * 3 + 1];
        E[r * 3 + 2] = F[r * 3 + 2] - jitX * F[r * 3] - jitY * F[r * 3 + 1];
      }
      for (int r = 0; r < 3; r++) {
        E[r * 3 + 2] += 0.5 * E[r * 3] + 0.5 * E[r * 3 + 1];
        F[r * 3 + 2] += 0.5 * sx * F[r * 3] + 0.5 * sy * F[r * 3 + 1];
        F[r * 3] *= sx;
        F[r * 3 + 1] *= sy;
      }
      for (int cc = 0; cc < 3; cc++) {
        E[cc] *= invW; E[3 + cc] *= invH;
        F[cc] *= invW; F[3 + cc] *= invH;
      }
      for (int i = 0; i < 9; i++) { f[1 + 2 * K + 9 * k + i] = (float)E[i]; f[1 + 11 * K + 9 * k + i] = (float)F[i]; }
    }
  }
  // the per-frame MFSR floats into the GPU buffer (before this eye's passes)
  void preFrame(VkCommandBuffer cb) {
    if (!s->m.mfsrK) return;
    // the frame before may still be reading (or writing) it: the shared fence orders the shaders, not this write
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdUpdateBuffer(cb, mfsrB.b, 0, mfsrHost.size() * 4, mfsrHost.data());
    barrier(cb);
  }

  void setMotion(const float m[9], bool warp, bool reset, float jitX = 0.0f, float jitY = 0.0f) {
    memcpy(hm, m, sizeof(hm));
    hwarp = warp;
    jx = jitX;
    jy = jitY;
    if (reset) hasHist = false;
  }

  // records one frame; ts: a query pool with 2 x (passes) slots from tsBase, or null. Returns the pass names in order.
  std::vector<std::string> record(VkCommandBuffer cb, VkQueryPool ts = VK_NULL_HANDLE, uint32_t tsBase = 0) {
    std::vector<std::string> names;
    const Model& m = s->m;
    PC p = pc();
    preFrame(cb);
    auto run = [&](int pass, int xp, const char* name, PC q, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
      if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, tsBase + 2 * (uint32_t)names.size());
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[pass]);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &set[ringCur][xp][cur], 0, nullptr);
      vkCmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &q);
      vkCmdDispatch(cb, gx, gy, gz);
      barrier(cb);
      if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts, tsBase + 2 * (uint32_t)names.size() + 1);
      names.push_back(name);
    };
    auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
    if (!s->noLoad) run(P_LOAD, 0, "load", p, cdiv(W, 16), cdiv(H, 8));
    if (p.hwarp) run(P_WARP, 0, "warpHist", p, cdiv(OW, 16), cdiv(OH, 8));
    if (p.histOn) run(P_DIFF, 0, "diff", p, cdiv(W, 16), cdiv(H, 16));
    PC q = p;
    s->entryParams(q);
    uint32_t egx, egy;
    int ePass = s->entryPass(qw, qh, egx, egy);
    run(ePass, 1, "entry", q, egx, egy);  // xout = X[0] (XQ[0] for int8)
    int xp = 0;  // xout = X[0] after entry
    static int stopAt = getenv("KVK_STOP") ? atoi(getenv("KVK_STOP")) : 1 << 30;  // debug: only the first k bot layers
    for (int l = 0; l < std::min(m.nBot, stopAt); l++) {
      q = p;
      uint32_t cols, rows, gz;
      int pass = s->botParams(q, rIndex, l, rows, &cols, &gz);
      run(pass, xp, ("bot" + std::to_string(l)).c_str(), q, cdiv(qw, cols), cdiv(qh, rows), gz);
      xp ^= 1;
    }
    q = p;
    q.wOff = m.headW; q.bOff = m.headB; q.pad0 = s->headWHOff;
    uint32_t hgx, hgy;
    int hPass = s->headPass(qw, qh, hgx, hgy);
    run(hPass, xp, "head", q, hgx, hgy);
    q = p;
    q.pad0 = asU(rcasBoost);
    run(P_FILTER, 0, "filterRcas", q, cdiv(OW, 30), cdiv(OH, 30));  // FA 32 - apron
    return names;
  }

  void advance() {
    cur = 1 - cur; hasHist = true;
    if (s->m.mfsrK) {
      memcpy(Hp, Hc, sizeof(Hc)); memcpy(jpPrev, jp, sizeof(jp));
      jLast[0] = jx; jLast[1] = jy;
      mfsrCount++;
      frameNo++;
    }
  }
};

static std::vector<std::string> recordEyes(VkCommandBuffer cb, std::vector<Engine>& es, bool hybrid,
                                           VkQueryPool ts = VK_NULL_HANDLE, uint32_t tsBase = 0, uint32_t maxPass = 32) {
  int eyes = (int)es.size();
  if (!hybrid || eyes == 1) {
    std::vector<std::string> names;
    for (int i = 0; i < eyes; i++) names = es[i].record(cb, ts, tsBase + 2 * maxPass * i);
    return names;
  }
  // Hybrid eye scheduling:
  //   noLoad: group warpHist, diff, entry, bot, head, filterRcas across eyes (eliminates per-eye barriers, overlaps
  //   tail/head waves across eyes). !noLoad: keep load->diff->entry per eye so img stays hot in Infinity Cache.
  std::vector<std::string> names;
  const Shared* s = es[0].s;
  const Model& m = s->m;
  for (auto& e : es) e.preFrame(cb);
  auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
  auto runGroup = [&](int pass, const char* name, auto makePc, auto makeXp, uint32_t gx, uint32_t gy, bool needBar = true, uint32_t gz = 1) {
    uint32_t k = (uint32_t)names.size();
    if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, tsBase + 2 * k);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[pass]);
    for (int i = 0; i < eyes; i++) {
      Engine& e = es[i];
      PC q = makePc(e);
      int xp = makeXp(e);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &e.set[e.ringCur][xp][e.cur], 0, nullptr);
      vkCmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &q);
      vkCmdDispatch(cb, gx, gy, gz);
    }
    if (needBar) barrier(cb);
    if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts, tsBase + 2 * k + 1);
    names.push_back(name);
  };
  auto runEye = [&](int i, int pass, int xp, const char* name, PC q, uint32_t gx, uint32_t gy) {
    Engine& e = es[i];
    uint32_t k = (uint32_t)names.size();
    if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, tsBase + 2 * k);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[pass]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &e.set[e.ringCur][xp][e.cur], 0, nullptr);
    vkCmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &q);
    vkCmdDispatch(cb, gx, gy, 1);
    barrier(cb);
    if (ts) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts, tsBase + 2 * k + 1);
    names.push_back(std::string(name) + "_" + std::to_string(i));
  };
  Engine& e0 = es[0];
  const char* egf = getenv("KVK_GROUP_FRONT");
  const int groupFront = egf ? atoi(egf) : (s->m.f4 <= 16 ? 1 : 0);
  if (s->noLoad && groupFront) {
    PC p0 = e0.pc();
    if (p0.hwarp) runGroup(P_WARP, "warpHist", [](const Engine& e) { return e.pc(); }, [](const Engine&) { return 0; },
                           cdiv(e0.OW, 16), cdiv(e0.OH, 8));
    if (p0.histOn) runGroup(P_DIFF, "diff", [](const Engine& e) { return e.pc(); }, [](const Engine&) { return 0; },
                            cdiv(e0.W, 16), cdiv(e0.H, 16));
    uint32_t egx, egy;
    int ePass = s->entryPass(e0.qw, e0.qh, egx, egy);
    runGroup(ePass, "entry",
             [s](const Engine& e) { PC q = e.pc(); s->entryParams(q); return q; }, [](const Engine&) { return 1; },
             egx, egy);
  } else {
    for (int i = 0; i < eyes; i++) {
      Engine& e = es[i];
      PC p = e.pc();
      if (!s->noLoad) runEye(i, P_LOAD, 0, "load", p, cdiv(e.W, 16), cdiv(e.H, 8));
      if (p.hwarp) runEye(i, P_WARP, 0, "warpHist", p, cdiv(e.OW, 16), cdiv(e.OH, 8));
      if (p.histOn) runEye(i, P_DIFF, 0, "diff", p, cdiv(e.W, 16), cdiv(e.H, 16));
      PC q = p;
      s->entryParams(q);
      uint32_t egx, egy;
      int ePass = s->entryPass(e.qw, e.qh, egx, egy);
      runEye(i, ePass, 1, "entry", q, egx, egy);
    }
  }
  int xp = 0;
  for (int l = 0; l < m.nBot; l++) {
    int curXp = xp;
    PC q0 = e0.pc();
    uint32_t cols, rows, gz;
    int pass = s->botParams(q0, e0.rIndex, l, rows, &cols, &gz);
    runGroup(pass, ("bot" + std::to_string(l)).c_str(),
             [&](const Engine& e) { PC q = e.pc(); uint32_t r_; s->botParams(q, e.rIndex, l, r_); return q; },
             [curXp](const Engine&) { return curXp; },
             cdiv(e0.qw, cols), cdiv(e0.qh, rows), true, gz);
    xp ^= 1;
  }
  int headXp = xp;
  uint32_t hgx, hgy;
  int hPass = s->headPass(e0.qw, e0.qh, hgx, hgy);
  runGroup(hPass, "head",
           [&](const Engine& e) { PC q = e.pc(); q.wOff = m.headW; q.bOff = m.headB; q.pad0 = s->headWHOff; return q; },
           [headXp](const Engine&) { return headXp; },
           hgx, hgy);
  runGroup(P_FILTER, "filterRcas", [](const Engine& e) { PC q = e.pc(); q.pad0 = asU(e.rcasBoost); return q; },
           [](const Engine&) { return 0; }, cdiv(e0.OW, 30), cdiv(e0.OH, 30), !s->directOut);
  return names;
}


#ifdef _WIN32
// ---- interop (Windows): D3D11 shared textures and fence <-> Vulkan
#define HRCHK(x) do { HRESULT h_ = (x); if (FAILED(h_)) kvkFail("%s:%d %s -> 0x%08lx", __FILE__, __LINE__, #x, (unsigned long)h_); } while (0)
template <class T> static void rel(T*& p) { if (p) { p->Release(); p = nullptr; } }

struct ImportedImage {
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  void destroy(VkDevice d) {
    if (view) vkDestroyImageView(d, view, nullptr);
    if (img) vkDestroyImage(d, img, nullptr);
    if (mem) vkFreeMemory(d, mem, nullptr);
    view = VK_NULL_HANDLE; img = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
  }
};

static ImportedImage importD3D11Texture(Ctx& c, HANDLE h, uint32_t w, uint32_t hgt, VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM,
                                        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                        bool createView = false) {
  const auto ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
  VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  emi.handleTypes = ht;
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.pNext = &emi;
  ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt;
  ici.extent = {w, hgt, 1}; ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = usage;
  ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  ImportedImage r;
  VK(vkCreateImage(c.dev, &ici, nullptr, &r.img));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(c.dev, r.img, &mr);
  auto getProps = (PFN_vkGetMemoryWin32HandlePropertiesKHR)vkGetDeviceProcAddr(c.dev, "vkGetMemoryWin32HandlePropertiesKHR");
  VkMemoryWin32HandlePropertiesKHR hp{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
  VK(getProps(c.dev, ht, h, &hp));
  VkImportMemoryWin32HandleInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
  imp.handleType = ht; imp.handle = h;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.image = r.img; imp.pNext = &ded;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = c.memType(mr.memoryTypeBits & hp.memoryTypeBits, 0);
  VK(vkAllocateMemory(c.dev, &mai, nullptr, &r.mem));
  VK(vkBindImageMemory(c.dev, r.img, r.mem, 0));
  if (createView) {
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = r.img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK(vkCreateImageView(c.dev, &vci, nullptr, &r.view));
  }
  return r;
}

// one image barrier; external = the queue family transfer to / from the D3D11 side
static void imgBarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, uint32_t srcQ, uint32_t dstQ,
                       VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = srcA; b.dstAccessMask = dstA; b.oldLayout = from; b.newLayout = to;
  b.srcQueueFamilyIndex = srcQ; b.dstQueueFamilyIndex = dstQ; b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cb, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}
#endif
