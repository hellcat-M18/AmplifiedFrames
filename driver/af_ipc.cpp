#include "af_ipc.h"

#include "../engine/core/json.h"
#include "../engine/core/paths.h"

#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace af {

namespace {

std::string getLocalAppDataDir() {
  wchar_t buf[MAX_PATH] = {};
  DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) return ".";
  int len = WideCharToMultiByte(CP_UTF8, 0, buf, -1, nullptr, 0, nullptr, nullptr);
  std::string s((size_t)len, 0);
  WideCharToMultiByte(CP_UTF8, 0, buf, -1, s.data(), len, nullptr, nullptr);
  if (!s.empty() && s.back() == '\0') s.pop_back();
  return s + "\\AmplifiedFrames";
}

std::string getProcessStem() {
  char path[MAX_PATH] = {};
  GetModuleFileNameA(nullptr, path, MAX_PATH);
  std::filesystem::path p(path);
  std::string stem = p.stem().string();
  for (char& c : stem) {
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
  }
  return stem.empty() ? "unknown" : stem;
}

std::string nowTimeStr() {
  SYSTEMTIME st{};
  GetLocalTime(&st);
  char buf[32];
  snprintf(buf, sizeof buf, "%02u:%02u:%02u.%03u", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
  return buf;
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') continue;
    else if (c < 0x20) {
      char b[8];
      snprintf(b, sizeof b, "\\u%04x", c);
      out += b;
    } else {
      out += (char)c;
    }
  }
  return out;
}

}  // namespace

IpcHub& IpcHub::instance() {
  static IpcHub inst;
  return inst;
}

IpcHub::~IpcHub() { stop(); }

void IpcHub::start() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true)) return;

  appDataDir_ = getLocalAppDataDir();
  std::error_code ec;
  std::filesystem::create_directories(pathOf(appDataDir_), ec);

  procTag_ = getProcessStem();
  DWORD pid = GetCurrentProcessId();
  pipeName_ = std::string(R"(\\.\pipe\AmplifiedFrames_)") + procTag_;

  std::string logPath = appDataDir_ + "\\driver_" + procTag_ + "_" + std::to_string(pid) + ".log";
  {
    std::lock_guard<std::mutex> lk(logMu_);
    logFile_ = _wfsopen(pathOf(logPath).c_str(), L"w", _SH_DENYNO);
  }

  reloadConfigFromDisk();
  log("IpcHub started in %s (pid=%lu, pipe=%s)", procTag_.c_str(), (unsigned long)pid, pipeName_.c_str());

  running_ = true;
  worker_ = std::thread(&IpcHub::workerLoop, this);
}

void IpcHub::stop() {
  running_ = false;
  if (started_.load()) {
    // Unblock ConnectNamedPipe if waiting
    HANDLE hWake = CreateFileA(pipeName_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (hWake != INVALID_HANDLE_VALUE) CloseHandle(hWake);
  }
  if (worker_.joinable()) worker_.join();
  std::lock_guard<std::mutex> lk(logMu_);
  if (logFile_) {
    fclose(logFile_);
    logFile_ = nullptr;
  }
}

// The settings keys of config.json and of a GUI "CMD" line (real_vd_dll is read when the real driver is loaded, once).
static void applyConfig(DriverConfig& c, const Json& j) {
  auto str = [&](const char* k, std::string& v) {
    if (j.has(k) && j[k].t == Json::Str && !j[k].str().empty()) v = j[k].str();
  };
  auto boolean = [&](const char* k, bool& v) {
    if (j.has(k) && j[k].t == Json::Bool) v = j[k].b;
  };
  auto num = [&](const char* k, float& v) {
    if (j.has(k) && j[k].t == Json::Num) v = (float)j[k].num();
  };
  auto integer = [&](const char* k, int& v) {
    if (j.has(k) && j[k].t == Json::Num) v = (int)j[k].i64();
  };
  boolean("enabled", c.enabled);
  str("mode", c.mode);
  str("fg_policy", c.fgPolicy);
  str("real_vd_dll", c.realVdDll);
  integer("net_size", c.netSize);
  str("fg_model", c.fgModel);
  str("fg_backend", c.fgBackend);
  str("vk_queue", c.vkQueue);
  str("sr_path", c.srPath);
  boolean("sr_enabled", c.srEnabled);
  str("sr_model", c.srModel);
  num("sr_out_scale", c.srOutScale);
  num("sr_input_scale", c.srInputScale);
  num("sr_rcas", c.srRcas);
  c.srInputScale = std::clamp(c.srInputScale, 0.25f, 1.0f);
  if (j.has("capture_dir") && j["capture_dir"].t == Json::Str) c.captureDir = j["capture_dir"].str();
  num("static_rule", c.staticRule);
  num("fg_alpha", c.fgAlpha);
  boolean("verbose_log", c.verboseLog);
  boolean("pose_trace", c.poseTrace);
  num("overlay_pose_test", c.overlayPoseTest);
  boolean("overlay_merge", c.overlayMerge);
  boolean("edge_fill", c.edgeFill);
  boolean("sr_once", c.srOnce);
  boolean("queue_drain", c.queueDrain);
  num("stall_test_s", c.stallTestS);
  boolean("fg_off_dashboard", c.fgOffDashboard);
  num("jitter_px", c.jitterPx);
  integer("jitter_phases", c.jitterPhases);
}

DriverConfig IpcHub::config() {
  std::lock_guard<std::mutex> lk(cfgMu_);
  return cfg_;
}

void IpcHub::reloadConfigFromDisk() {
  std::string cfgPath = appDataDir_ + "\\config.json";
  std::ifstream f(pathOf(cfgPath), std::ios::binary);
  if (!f) return;
  try {
    std::stringstream ss;
    ss << f.rdbuf();
    Json j = Json::parse(ss.str());
    std::lock_guard<std::mutex> lk(cfgMu_);
    applyConfig(cfg_, j);
  } catch (...) {
    // Ignore partial or malformed config during concurrent writes
  }
}

void IpcHub::appendLogLineLocked(const std::string& line) {
  if (logFile_) {
    fprintf(logFile_, "%s\n", line.c_str());
    fflush(logFile_);
  }
  if (echo_) printf("  %s\n", line.c_str());
  if (pendingLines_.size() < 256) pendingLines_.push_back(line);
}

void IpcHub::log(const char* fmt, ...) {
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);

  if (onLine_) onLine_(msg);
  std::string full = "[" + nowTimeStr() + "][" + procTag_ + "] " + msg;
  std::lock_guard<std::mutex> lk(logMu_);
  appendLogLineLocked(full);
}

void IpcHub::logVerbose(const char* fmt, ...) {
  if (!config().verboseLog) return;
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);

  std::string full = "[" + nowTimeStr() + "][" + procTag_ + "][V] " + msg;
  std::lock_guard<std::mutex> lk(logMu_);
  appendLogLineLocked(full);
}

void IpcHub::handleCommandLine(const std::string& line) {
  try {
    Json j = Json::parse(line);
    std::lock_guard<std::mutex> lk(cfgMu_);
    if (j.has("dashboard_visible") && j["dashboard_visible"].t == Json::Bool) {
      if (cfg_.dashboardVisible != j["dashboard_visible"].b) log("dashboard visible=%d", j["dashboard_visible"].b ? 1 : 0);
      cfg_.dashboardVisible = j["dashboard_visible"].b;
    }
    if (j.has("snapshot") && j["snapshot"].t == Json::Bool && j["snapshot"].b) {
      requestSnapshot();
      log("Snapshot requested via IPC");
    }
    if (!j.has("mode")) return;  // a state message only (dashboard), not a config update
    applyConfig(cfg_, j);
    log("Config updated via IPC: enabled=%d mode=%s model=%s fgBackend=%s vkQueue=%s sr=%d/%s/in=%.2f/out=%.2f/rcas=%.2f/once=%d net=%d rule=%.3f alpha=%.2f policy=%s offDash=%d verbose=%d",
        cfg_.enabled ? 1 : 0, cfg_.mode.c_str(), cfg_.fgModel.c_str(), cfg_.fgBackend.c_str(), cfg_.vkQueue.c_str(), cfg_.srEnabled ? 1 : 0, cfg_.srModel.c_str(), cfg_.srInputScale, cfg_.srOutScale, cfg_.srRcas, cfg_.srOnce ? 1 : 0, cfg_.netSize, cfg_.staticRule, cfg_.fgAlpha, cfg_.fgPolicy.c_str(), cfg_.fgOffDashboard ? 1 : 0, cfg_.verboseLog ? 1 : 0);
  } catch (...) {
  }
}

std::string IpcHub::formatStatsJson() {
  DriverConfig c = config();
  char buf[1024];
  snprintf(buf, sizeof buf,
           "{\"proc\":\"%s\",\"pid\":%lu,\"enabled\":%s,\"mode\":\"%s\",\"sr_enabled\":%s,\"net_size\":%d,\"static_rule\":%.4f,"
           "\"verbose_log\":%s,\"comp_kind\":%u,\"fg_active\":%u,\"w\":%u,\"h\":%u,\"rec_w\":%u,\"rec_h\":%u,\"sr_out_w\":%u,\"sr_out_h\":%u,\"dxgi_fmt\":%u,\"samples\":%u,\"tex_flags\":%u,"
           "\"swap_sets\":%llu,\"layers\":%u,\"has_depth\":%u,\"presents\":%llu,\"out_presents\":%llu,\"fg_gen\":%llu,\"submits\":%llu,"
           "\"new_frames\":%llu,\"repeat_frames\":%llu,\"present_fps\":%.2f,\"out_present_fps\":%.2f,\"new_frame_fps\":%.2f,"
           "\"present_ms\":%.3f,\"overhead_us\":%.2f,\"fg_ms\":%.3f,\"sr_ms\":%.3f}",
           jsonEscape(procTag_).c_str(), (unsigned long)GetCurrentProcessId(),
           c.enabled ? "true" : "false", jsonEscape(c.mode).c_str(), c.srEnabled ? "true" : "false", c.netSize, c.staticRule,
           c.verboseLog ? "true" : "false",
           stats_.activeComponentKind.load(), stats_.fgActive.load(), stats_.width.load(), stats_.height.load(),
           stats_.recWidth.load(), stats_.recHeight.load(), stats_.srOutWidth.load(), stats_.srOutHeight.load(),
           stats_.dxgiFormat.load(), stats_.sampleCount.load(), stats_.textureFlags.load(),
           (unsigned long long)stats_.swapSetCount.load(), stats_.layersLastFrame.load(),
           stats_.hasDepthLayer.load(),
           (unsigned long long)stats_.presentCount.load(), (unsigned long long)stats_.outPresentCount.load(),
           (unsigned long long)stats_.fgGeneratedCount.load(), (unsigned long long)stats_.submitLayerCount.load(),
           (unsigned long long)stats_.newFrameCount.load(), (unsigned long long)stats_.repeatFrameCount.load(),
           stats_.presentFps.load(), stats_.outPresentFps.load(), stats_.newFrameFps.load(),
           stats_.presentIntervalMs.load(), stats_.passthroughOverheadUs.load(), stats_.fgTimeMs.load(), stats_.srTimeMs.load());
  return buf;
}

void IpcHub::workerLoop() {
  while (running_) {
    HANDLE hPipe = CreateNamedPipeA(
        pipeName_.c_str(),
        PIPE_ACCESS_DUPLEX,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        1, 65536, 16384, 0, nullptr);
    if (hPipe == INVALID_HANDLE_VALUE) {
      Sleep(500);
      continue;
    }

    BOOL connected = ConnectNamedPipe(hPipe, nullptr) ? TRUE : (GetLastError() == ERROR_PIPE_CONNECTED);
    if (!connected || !running_) {
      CloseHandle(hPipe);
      continue;
    }

    std::string rxBuf;
    ULONGLONG lastStatsMs = 0;

    while (running_) {
      // Drain incoming commands without blocking
      DWORD avail = 0;
      if (!PeekNamedPipe(hPipe, nullptr, 0, nullptr, &avail, nullptr)) break;
      while (avail > 0) {
        char tmp[1024];
        DWORD got = 0;
        if (!ReadFile(hPipe, tmp, std::min<DWORD>(avail, (DWORD)sizeof tmp), &got, nullptr) || got == 0) {
          avail = 0;
          break;
        }
        rxBuf.append(tmp, got);
        size_t pos;
        while ((pos = rxBuf.find('\n')) != std::string::npos) {
          std::string line = rxBuf.substr(0, pos);
          rxBuf.erase(0, pos + 1);
          if (line.rfind("CMD ", 0) == 0) handleCommandLine(line.substr(4));
        }
        if (!PeekNamedPipe(hPipe, nullptr, 0, nullptr, &avail, nullptr)) break;
      }

      std::string outPayload;
      {
        std::lock_guard<std::mutex> lk(logMu_);
        for (const auto& l : pendingLines_) {
          outPayload += "LOG ";
          outPayload += l;
          outPayload += '\n';
        }
        pendingLines_.clear();
      }

      ULONGLONG nowMs = GetTickCount64();
      if (nowMs - lastStatsMs >= 250) {
        lastStatsMs = nowMs;
        outPayload += "STATS ";
        outPayload += formatStatsJson();
        outPayload += '\n';
      }

      if (!outPayload.empty()) {
        DWORD written = 0;
        if (!WriteFile(hPipe, outPayload.data(), (DWORD)outPayload.size(), &written, nullptr)) break;
      }
      Sleep(50);
    }

    FlushFileBuffers(hPipe);
    DisconnectNamedPipe(hPipe);
    CloseHandle(hPipe);
  }
}

}  // namespace af
