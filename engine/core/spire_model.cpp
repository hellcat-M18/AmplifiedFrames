#include "spire_model.h"

#include "json.h"
#include "paths.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace af {

namespace {

std::string readTextFile(const std::string& p) {
  std::ifstream f(pathOf(p), std::ios::binary);
  if (!f) throw std::runtime_error("spire_model: cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

std::vector<float> readFloatBin(const std::string& p) {
  std::ifstream f(pathOf(p), std::ios::binary);
  if (!f) throw std::runtime_error("spire_model: cannot read " + p);
  f.seekg(0, std::ios::end);
  std::streamoff sz = f.tellg();
  f.seekg(0, std::ios::beg);
  if (sz < 0 || (sz % 4) != 0) throw std::runtime_error("spire_model: bad bin size " + p);
  std::vector<float> out((size_t)sz / 4);
  if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
  return out;
}

uint32_t pack4I8(int a, int b, int c, int d) {
  return (uint32_t)(a & 0xff) | ((uint32_t)(b & 0xff) << 8) | ((uint32_t)(c & 0xff) << 16) |
         ((uint32_t)(d & 0xff) << 24);
}

ConvLayerSpec parseConv(const Json& op, const std::vector<float>& bin) {
  ConvLayerSpec sp;
  sp.cin = (int)op["cin"].i64();
  sp.cout = (int)op["cout"].i64();
  sp.k = (int)op["k"].i64();
  sp.s = (int)op["s"].i64();
  sp.p = (int)op["p"].i64();
  sp.act = op["act"].str();
  sp.slope = op.has("slope") ? (float)op["slope"].num() : 0.1f;

  size_t wOff = (size_t)op["w"].i64();
  size_t bOff = (size_t)op["b"].i64();
  size_t wCnt = (size_t)sp.cout * sp.cin * sp.k * sp.k;
  if (wOff + wCnt > bin.size() || bOff + sp.cout > bin.size())
    throw std::runtime_error("spire_model: weight offset out of range");

  sp.wFloat.assign(bin.begin() + wOff, bin.begin() + wOff + wCnt);
  sp.bias.assign(bin.begin() + bOff, bin.begin() + bOff + sp.cout);

  if (op.has("in_scale") && op["in_scale"].t == Json::Arr) {
    for (auto& v : op["in_scale"].a) sp.inScale.push_back((float)v.num());
  }

  if (op.has("qin") && op.has("ws")) {
    sp.quantized = true;
    sp.qin = (float)op["qin"].num();
    size_t wsOff = (size_t)op["ws"].i64();
    if (wsOff + sp.cout > bin.size()) throw std::runtime_error("spire_model: ws offset out of range");
    sp.wScale.assign(bin.begin() + wsOff, bin.begin() + wsOff + sp.cout);

    int cout4 = (sp.cout + 3) / 4;
    int cin4 = (sp.cin + 3) / 4;
    sp.totScale.resize((size_t)cout4 * 4, 0.0f);
    for (int oc = 0; oc < sp.cout; oc++) sp.totScale[oc] = sp.qin * sp.wScale[oc];

    // Pack weights in [og, tap, wg, 4(oc_in_group)] layout so each uint4 holds 4 output channels for 1 tap & 4 input chs.
    int taps = sp.k * sp.k;
    sp.wPackedI8.resize((size_t)cout4 * taps * cin4 * 4, 0u);
    for (int og = 0; og < cout4; og++) {
      for (int tap = 0; tap < taps; tap++) {
        for (int wg = 0; wg < cin4; wg++) {
          for (int lane = 0; lane < 4; lane++) {
            int oc = og * 4 + lane;
            int qv[4] = {0, 0, 0, 0};
            if (oc < sp.cout) {
              for (int j = 0; j < 4; j++) {
                int ic = wg * 4 + j;
                if (ic < sp.cin) {
                  float wf = sp.wFloat[(size_t)(oc * sp.cin + ic) * taps + tap];
                  qv[j] = (int)std::lround(std::clamp(wf, -127.0f, 127.0f));
                }
              }
            }
            sp.wPackedI8[((size_t)og * taps + tap) * cin4 * 4 + wg * 4 + lane] = pack4I8(qv[0], qv[1], qv[2], qv[3]);
          }
        }
      }
    }
  }
  return sp;
}

bool fileExists(const std::string& p) {
  std::ifstream f(pathOf(p), std::ios::binary);
  return (bool)f;
}

std::string resolveModelBase(const std::string& modelPath) {
  std::string base = modelPath;
  while (!base.empty() && (base.back() == '/' || base.back() == '\\')) base.pop_back();
  if (base.size() > 5 && base.substr(base.size() - 5) == ".json") base = base.substr(0, base.size() - 5);
  if (fileExists(base + ".json") && fileExists(base + ".bin")) return base;
  if (fileExists(base + "/spire_1_6.json") && fileExists(base + "/spire_1_6.bin")) return base + "/spire_1_6";
  if (fileExists(base + "/spire_1_5.json") && fileExists(base + "/spire_1_5.bin")) return base + "/spire_1_5";
  if (fileExists(base + "/spire_1_4.json") && fileExists(base + "/spire_1_4.bin")) return base + "/spire_1_4";
  if (fileExists(base + "/spire_1_3.json") && fileExists(base + "/spire_1_3.bin")) return base + "/spire_1_3";
  throw std::runtime_error("spire_model: cannot find <model>.json and <model>.bin at " + modelPath);
}

}  // namespace

SpireModelData SpireModelData::load(const std::string& modelPath) {
  std::string base = resolveModelBase(modelPath);
  Json ir = Json::parse(readTextFile(base + ".json"));
  if (ir["kind"].str() != "spire") throw std::runtime_error("spire_model: unsupported kind " + ir["kind"].str());
  std::vector<float> bin = readFloatBin(base + ".bin");

  SpireModelData m;
  m.name = ir["name"].str();
  m.temporal = ir.has("temporal") && ir["temporal"].b;
  if (ir.has("temporalCfg") && ir["temporalCfg"].t == Json::Obj) {
    auto& tc = ir["temporalCfg"];
    if (tc.has("allLevels")) m.temporalAllLevels = tc["allLevels"].b;
    if (tc.has("gateMargin")) m.temporalGateMargin = (float)tc["gateMargin"].num();
    if (tc.has("gateLevels") && tc["gateLevels"].t == Json::Arr) {
      for (auto& v : tc["gateLevels"].a) {
        int lv = (int)v.i64();
        if (lv >= 0 && lv < 8) m.gateLevelMask |= (1u << lv);
      }
    }
  }
  if (ir.has("staticRule")) m.staticRule = (float)ir["staticRule"].num();
  if (ir.has("refineTWeight") && ir["refineTWeight"].t == Json::Arr) {
    m.refineTIn = true;
    auto& arr = ir["refineTWeight"].a;
    for (size_t i = 0; i < std::min<size_t>(arr.size(), 16); i++) m.refineTWeight[i] = (float)arr[i].num();
  }

  auto& ops = ir["ops"].a;
  // ops[0]: img0 -> luma 1x1 conv
  if (ops.empty() || ops[0]["op"].str() != "conv" || (int)ops[0]["cin"].i64() != 3 || (int)ops[0]["cout"].i64() != 1)
    throw std::runtime_error("spire_model: unexpected ops[0] luma layout");
  {
    ConvLayerSpec luma = parseConv(ops[0], bin);
    for (int c = 0; c < 3; c++) m.lumaW[c] = luma.wFloat[c];
    m.lumaB = luma.bias[0];
  }

  // Alpha: first 4 convs starting at the first cin=1, s=2 conv
  size_t alphaStart = ops.size();
  for (size_t i = 0; i < ops.size(); i++) {
    if (ops[i]["op"].str() == "conv" && (int)ops[i]["cin"].i64() == 1 && (int)ops[i]["s"].i64() == 2) {
      alphaStart = i;
      break;
    }
  }
  int alphaIdx = 0;
  for (size_t i = alphaStart; i < ops.size() && alphaIdx < 4; i++) {
    if (ops[i]["op"].str() == "conv") m.alpha[alphaIdx++] = parseConv(ops[i], bin);
  }
  if (alphaIdx != 4) throw std::runtime_error("spire_model: expected 4 alpha layers");

  // gamma_c: first 4 convs immediately following the first bicorr op
  size_t firstBicorr = ops.size();
  for (size_t i = 0; i < ops.size(); i++) {
    if (ops[i]["op"].str() == "bicorr") {
      firstBicorr = i;
      break;
    }
  }
  if (firstBicorr < ops.size() && ops[firstBicorr].has("ms2") && ops[firstBicorr]["ms2"].i64() != 0) m.gcMultiCorr = true;
  int gcIdx = 0;
  for (size_t i = firstBicorr + 1; i < ops.size() && gcIdx < 4; i++) {
    if (ops[i]["op"].str() == "conv") m.gammaC[gcIdx++] = parseConv(ops[i], bin);
  }
  if (gcIdx != 4) throw std::runtime_error("spire_model: expected 4 gamma_c layers");
  if (m.gammaC[0].cin != (m.gcMultiCorr ? 17 : 9))
    throw std::runtime_error("spire_model: gamma_c[0] cin " + std::to_string(m.gammaC[0].cin) + " does not match bicorr");

  // Locate refine_up_in
  int refStart = -1;
  for (size_t i = 0; i < ops.size(); i++) {
    if (ops[i]["op"].str() == "refine_up_in") {
      refStart = (int)i;
      break;
    }
  }
  if (refStart < 0) throw std::runtime_error("spire_model: refine_up_in not found");

  // gamma (+ optional gammaCtx): find first conv before refStart with cin >= 30, collect up to cout == 6
  size_t gStart = ops.size();
  for (size_t i = 0; i < (size_t)refStart; i++) {
    if (ops[i]["op"].str() == "conv" && (int)ops[i]["cin"].i64() >= 30) {
      gStart = i;
      break;
    }
  }
  std::vector<ConvLayerSpec> gConvs;
  for (size_t i = gStart; i < (size_t)refStart; i++) {
    if (ops[i]["op"].str() != "conv") continue;
    gConvs.push_back(parseConv(ops[i], bin));
    if (gConvs.back().cout == 6) break;
  }
  if (gConvs.size() == 3) {
    m.hasGammaCtx = false;
    for (int i = 0; i < 3; i++) m.gamma[i] = std::move(gConvs[i]);
  } else if (gConvs.size() == 9) {
    m.hasGammaCtx = true;
    m.gamma[0] = std::move(gConvs[0]);
    for (int i = 0; i < 6; i++) m.gammaCtx[i] = std::move(gConvs[1 + i]);
    m.gamma[1] = std::move(gConvs[7]);
    m.gamma[2] = std::move(gConvs[8]);
  } else {
    throw std::runtime_error("spire_model: expected 3 or 9 gamma conv layers, got " + std::to_string(gConvs.size()));
  }
  m.gammaCh = m.gamma[0].cout;
  m.hasTFlow = (m.gamma[0].cin == 42);
  if (m.hasTFlow) m.temporalAllLevels = true;

  // RefineUp (+ optional refineCtx): following convs (4 or 10) + up_flow/up_mask
  std::vector<ConvLayerSpec> refConvs;
  for (size_t i = (size_t)refStart + 1; i < ops.size(); i++) {
    if (ops[i]["op"].str() == "conv") refConvs.push_back(parseConv(ops[i], bin));
    if (ops[i]["op"].str() == "up_flow") m.refineR = (int)ops[i]["r"].i64();
    if (ops[i]["op"].str() == "up_mask" && ops[i].has("v")) m.upMaskBias = (float)ops[i]["v"].num();
  }
  if (refConvs.size() == 4) {
    m.hasRefineCtx = false;
    m.refineStem = std::move(refConvs[0]);
    m.refineBody[0] = std::move(refConvs[1]);
    m.refineBody[1] = std::move(refConvs[2]);
    m.refineOut = std::move(refConvs[3]);
  } else if (refConvs.size() == 10) {
    m.hasRefineCtx = true;
    m.refineStem = std::move(refConvs[0]);
    m.refineBody[0] = std::move(refConvs[1]);
    for (int i = 0; i < 6; i++) m.refineCtx[i] = std::move(refConvs[2 + i]);
    m.refineBody[1] = std::move(refConvs[8]);
    m.refineOut = std::move(refConvs[9]);
  } else {
    throw std::runtime_error("spire_model: expected 4 or 10 refine conv layers, got " + std::to_string(refConvs.size()));
  }

  return m;
}

}  // namespace af
