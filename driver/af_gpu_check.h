#pragma once
// What works on this GPU. SR runs the plain fp16 path ("compat": entryH / botH / headH); the cooperative matrix one
// ("matrix": entryCM / botCM / headCM) only when it passed (checked by itself since 2027-01-01). A driver may report
// VK_KHR_cooperative_matrix and still crash or give wrong results, so nothing is decided from the GPU's name or its reported
// features alone: af_gpu_check.exe (next to the driver DLL, started by the GUI) runs the paths in child processes and
// writes the result to %LOCALAPPDATA%\AmplifiedFrames\gpu_check.json. The driver only reads that file. Matrix not verified
// for this GPU, driver version, shaders and model = compat.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json.h"
#include "paths.h"

namespace af::gpucheck {

constexpr int kVersion = 3;  // raise when the check itself changes: older results are then ignored

struct Entry {
  std::string name, key, shaders;
  std::vector<std::string> models;
  std::string sr, reason;  // "compat" | "none" (no SR on this GPU)
  std::string matrix, matrixReason;  // "" (not verified) | "ok" | "slow" | "wrong" | "failed" | "unsupported"
  double matrixMs = 0, compatMs = 0;
  bool fg = false;
  std::string fgReason;
  std::string detail;  // a trial crashed or hung: at which step, in which DLLs (for the log and the bug report)
};

inline std::string hex64(uint64_t v) {
  char b[20];
  snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
  return b;
}
inline uint64_t fnv(const char* p, size_t n, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)p[i]) * 1099511628211ull;
  return h;
}

/** The GPU and its driver version (pipelineCacheUUID changes with the driver build). */
inline std::string deviceKey(VkPhysicalDevice pd) {
  VkPhysicalDeviceProperties p;
  vkGetPhysicalDeviceProperties(pd, &p);
  char b[96];
  snprintf(b, sizeof b, "%04x-%04x-%08x-", p.vendorID, p.deviceID, p.driverVersion);
  return b + hex64(fnv((const char*)p.pipelineCacheUUID, VK_UUID_SIZE));
}

/** The SR shaders of both paths; "" when one is missing. */
inline std::string shaderHash(const std::string& spvDir) {
  uint64_t h = fnv("", 0);
  for (const char* n : {"load", "entryCM", "botCM", "headCM", "entryH", "botH", "headH", "filterRcas"}) {
    std::ifstream f(af::pathOf(spvDir + "/f16/" + n + ".spv"), std::ios::binary);
    if (!f) return "";
    const std::string s((std::istreambuf_iterator<char>(f)), {});
    h = fnv(s.data(), s.size(), h);
  }
  return hex64(h);
}

/** A model's header (it sets the shaders' specialization constants); "" when unreadable. */
inline std::string modelHash(const std::string& kvk) {
  std::ifstream f(af::pathOf(kvk), std::ios::binary);
  char b[80] = {};
  if (!f.read(b, sizeof b)) return "";
  return hex64(fnv(b, sizeof b));
}

inline std::filesystem::path resultPath() {
  const wchar_t* d = _wgetenv(L"LOCALAPPDATA");
  return std::filesystem::path(d ? d : L".") / L"AmplifiedFrames" / L"gpu_check.json";
}

inline std::vector<Entry> loadResults(const std::filesystem::path& path) {
  std::vector<Entry> out;
  try {
    std::ifstream f(path, std::ios::binary);
    if (!f) return out;
    const std::string txt((std::istreambuf_iterator<char>(f)), {});
    if (txt.empty() || txt.back() != '\n') return out;  // the writer ends the file with one: a cut file is ignored
    const Json j = Json::parse(txt);
    if ((int)j["version"].i64() != kVersion) return out;
    const Json& g = j["gpus"];
    for (size_t i = 0; i < g.size(); i++) {
      Entry e;
      e.name = g[i]["name"].str(); e.key = g[i]["key"].str(); e.shaders = g[i]["shaders"].str();
      e.sr = g[i]["sr"].str(); e.reason = g[i]["reason"].str();
      e.matrix = g[i]["matrix"].str(); e.matrixReason = g[i]["matrix_reason"].str();
      e.matrixMs = g[i]["matrix_ms"].num(); e.compatMs = g[i]["compat_ms"].num();
      e.fg = g[i]["fg"].b; e.fgReason = g[i]["fg_reason"].str();
      e.detail = g[i]["detail"].str();  // "" in files from before 2027-01-03
      const Json& m = g[i]["models"];
      for (size_t k = 0; k < m.size(); k++) e.models.push_back(m[k].str());
      out.push_back(e);
    }
  } catch (...) {
    out.clear();
  }
  return out;
}

inline const Entry* find(const std::vector<Entry>& v, const std::string& key, const std::string& shaders) {
  if (key.empty() || shaders.empty()) return nullptr;
  for (auto& e : v) if (e.key == key && e.shaders == shaders) return &e;
  return nullptr;
}

}  // namespace af::gpucheck
