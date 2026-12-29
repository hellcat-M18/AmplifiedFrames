// Standalone Vulkan SPIRE 1.3-1.6 FG verifier and benchmark (2026-12-20).
//   fg_vk verify --model models/fg/spire_1_6 --spv build/fgvk/spv --cap models/captures/spire_1_3_960x576
//   fg_vk bench  --model models/fg/spire_1_6 --spv build/fgvk/spv --size 1344x1344 [--frames 200] [--eyes 2] [--feat-cache 0|1]
#include "fg_vk_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace af::fgvk;

static std::vector<uint8_t> readBin(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("cannot read %s", p.c_str());
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool parseWxH(const std::string& s, int& w, int& h) {
  auto x = s.find('x');
  if (x == std::string::npos) return false;
  w = atoi(s.substr(0, x).c_str());
  h = atoi(s.substr(x + 1).c_str());
  return w > 0 && h > 0;
}

static int runVerify(int argc, char** argv) {
  FgVkConfig cfg;
  std::string capDir;
  cfg.verify = true;
  cfg.featCache = false;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.modelPath = argv[++i];
    else if (a == "--spv" && i + 1 < argc) cfg.spvDir = argv[++i];
    else if (a == "--cap" && i + 1 < argc) capDir = argv[++i];
    else if (a == "--size" && i + 1 < argc) parseWxH(argv[++i], cfg.W, cfg.H);
    else if (a == "--eyes" && i + 1 < argc) cfg.eyes = atoi(argv[++i]);
  }
  if (capDir.empty()) { fprintf(stderr, "--cap <capture dir> required\n"); return 2; }
  // Parse WxH from cap dir if omitted (e.g. spire_1_3_960x576)
  if (cfg.W == 0) {
    auto u = capDir.rfind('_');
    if (u != std::string::npos) parseWxH(capDir.substr(u + 1), cfg.W, cfg.H);
  }
  Ctx ctx; ctx.init();
  FgVkEngine eng; eng.cfg = cfg; eng.load(); eng.init(&ctx);

  auto in0 = readBin(capDir + "/in0.bin");
  auto in1 = readBin(capDir + "/in1.bin");
  auto refFlowB = readBin(capDir + "/ref_flow.bin");
  auto refMaskB = readBin(capDir + "/ref_mask.bin");
  const float* refFlow = (const float*)refFlowB.data();
  const float* refMask = (const float*)refMaskB.data();

  for (int e = 0; e < eng.cfg.eyes; e++) eng.uploadPlanarInput(e, in0, in1);
  eng.resetVerifyHistory();
  for (int k = 0; k < 3; k++) eng.submitAndWait(k & 1, 1, false, 0.5f, false, 0);

  size_t nPx = (size_t)eng.W * eng.H;
  bool ok = true;
  for (int e = 0; e < eng.cfg.eyes; e++) {
    auto f = eng.readVerifyFlow(e);
    auto m = eng.readVerifyMask(e);
    double fSum = 0, fMax = 0, mSum = 0, mMax = 0;
    size_t fOver = 0;
    for (size_t i = 0; i < nPx * 4; i++) {
      double d = std::fabs((double)f[i] - (double)refFlow[i]);
      fSum += d; fMax = std::max(fMax, d); if (d > 0.1) fOver++;
    }
    for (size_t i = 0; i < nPx; i++) {
      double d = std::fabs((double)m[i] - (double)refMask[i]);
      mSum += d; mMax = std::max(mMax, d);
    }
    printf("VERIFY eye %d (%dx%d): flow mean %.5f max %.4f (>0.1px: %zu / %zu, %.2f%%), mask mean %.5f max %.4f\n",
           e, eng.W, eng.H, fSum / (nPx * 4), fMax, fOver, nPx * 4, 100.0 * fOver / (nPx * 4),
           mSum / nPx, mMax);
    ok &= (fSum / (nPx * 4) < 0.05);
  }
  eng.destroy(); ctx.destroy();
  return ok ? 0 : 1;
}

static int runBench(int argc, char** argv) {
  FgVkConfig cfg;
  int frames = 300, warm = 60;
  bool sync = false;
  cfg.W = 1344; cfg.H = 1344;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.modelPath = argv[++i];
    else if (a == "--spv" && i + 1 < argc) cfg.spvDir = argv[++i];
    else if (a == "--size" && i + 1 < argc) parseWxH(argv[++i], cfg.W, cfg.H);
    else if (a == "--tex-size" && i + 1 < argc) parseWxH(argv[++i], cfg.OW, cfg.OH);
    else if (a == "--frames" && i + 1 < argc) frames = atoi(argv[++i]);
    else if (a == "--warm" && i + 1 < argc) warm = atoi(argv[++i]);
    else if (a == "--eyes" && i + 1 < argc) cfg.eyes = atoi(argv[++i]);
    else if (a == "--feat-cache" && i + 1 < argc) cfg.featCache = atoi(argv[++i]) != 0;
    else if (a == "--sync") sync = true;
  }
  Ctx ctx; ctx.init();
  FgVkEngine eng; eng.cfg = cfg; eng.load();
  auto t0 = std::chrono::steady_clock::now();
  eng.init(&ctx);
  double initMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  std::vector<double> tot, sIng, sAlp, sPyr, sRef, sCmp;
  auto pushSample = [&](int sl) {
    uint64_t ts[6] = {};
    eng.readTimes(sl, ts);
    auto ms = [&](int a, int b) { return (ts[b] - ts[a]) * ctx.tsPeriod * 1e-6; };
    sIng.push_back(ms(0, 1)); sAlp.push_back(ms(1, 2)); sPyr.push_back(ms(2, 3));
    sRef.push_back(ms(3, 4)); sCmp.push_back(ms(4, 5)); tot.push_back(ms(0, 5));
  };
  if (sync) {
    for (int i = 0; i < warm; i++) eng.submitAndWait(i & 1, i & 1, true, 0.5f, true, 0);
    for (int i = 0; i < frames; i++) {
      int sl = i & 1;
      eng.submitAndWait(sl, i & 1, true, 0.5f, true, 0);
      pushSample(sl);
    }
  } else {
    bool used[2] = {};
    int total = warm + frames;
    for (int k = 0; k < total; k++) {
      int s = k & 1;
      if (used[s]) {
        eng.waitSlot(s);
        if (k - 2 >= warm) pushSample(s);
      }
      eng.submitAsync(s, k & 1, true, 0.5f, true, 0);
      used[s] = true;
    }
    for (int s = 0; s < 2; s++) {
      if (used[s]) {
        eng.waitSlot(s);
        pushSample(s);
      }
    }
  }
  auto pct = [](std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[(size_t)(p * (v.size() - 1))];
  };
  printf("FG_VK %dx%d (tex %dx%d, eyes=%d, featCache=%d, sync=%d, init=%.1f ms, vram=%.1f MB, barriers=%d):\n",
         eng.W, eng.H, eng.OW, eng.OH, eng.cfg.eyes, eng.cfg.featCache ? 1 : 0, sync ? 1 : 0, initMs,
         (double)eng.totalGpuBytes / (1024.0 * 1024.0), eng.lastBarriers);
  printf("  ingest+front=%.4f ms  alpha=%.4f ms  pyramid=%.4f ms  refine=%.4f ms  composite=%.4f ms\n",
         pct(sIng, 0.5), pct(sAlp, 0.5), pct(sPyr, 0.5), pct(sRef, 0.5), pct(sCmp, 0.5));
  printf("  gpu_total_ms: med=%.4f ms  p99=%.4f ms  min=%.4f ms\n",
         pct(tot, 0.5), pct(tot, 0.99), pct(tot, 0.0));

  eng.destroy(); ctx.destroy();
  return 0;
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) { fprintf(stderr, "usage: fg_vk verify|bench ...\n"); return 2; }
    std::string mode = argv[1];
    if (mode == "verify") return runVerify(argc, argv);
    if (mode == "bench") return runBench(argc, argv);
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
  } catch (const std::exception& e) {
    fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
