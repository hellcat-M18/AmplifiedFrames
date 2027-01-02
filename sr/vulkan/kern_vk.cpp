// Vulkan kern engine + test driver (2026-12-19, AGENTS.md "Vulkan kern engine"). The DispUNetSR kern net on the
// input grid with kern_sub and TAA (sr/vulkan/kern_vk.hlsl, weights from sr/vulkan/export_kern_vk.py).
//   kern_vk verify <model.kvk> <spv dir> W H OW OH <in1.bin> <ref1.bin> [<in2.bin> <ref2.bin>]
//       (in*.bin RGBA8 H x W x 4, ref*.bin OH x OW x 3 f32 from Youtube_MLSR/tools/eval/ref_kern.py; frame 2 runs with
//       frame 1's picture as the unwarped history, as ref_kern.py)
//   kern_vk verifyseq <model.kvk> <spv dir> W H OW OH <dir> <frames>
//       (MFSR / B1 models: in<t>.bin, ref<t>.bin and motion.txt from Youtube_MLSR/tools/eval/ref_kern_mfsr.py, frame t
//       with its motion and jitter through setMfsr)
//   kern_vk runseq <model.kvk> <spv dir> W H OW OH <dir> <frames> [<out dir>]
//       (as verifyseq without references: writes out<t>.bin RGBA8; KVK_NO_PAST=1: every frame alone, KVK_RCAS=x)
//   kern_vk bench <model.kvk> <spv dir> W H OW OH [frames 300] [eyes 2]
//       (MFSR models: a slow pan + Halton jitter every frame, all K past frames in use after the warm-up)
//       (GPU timestamps per pass, median over frames; each eye is its own engine with its own history)
//       (noise input read from a buffer: with input AA the load pass shows about 5x its time in the driver. Use interop
//       with a real picture and KVK_INTEROP_PASS=1 for the driver's times)
//   kern_vk caps   (the device's cooperative matrix shapes)
//   kern_vk interop <model.kvk> <spv dir> W H OW OH <in1.bin|-> <ref1.bin|-> [<in2.bin|-> <ref2.bin|-> [frames 300 [eyes 2]]]
//       ("-": no comparison, timing only)
//       (Windows: the bridge's hand-over. D3D11 shared NT-handle textures (RGBA8 TYPELESS) imported as VkImages, the
//       D3D11 shared fence imported as a timeline semaphore; D3D11 Signal(v1) -> Vulkan wait v1, copy in, the engine,
//       copy out, signal v2 -> D3D11 Wait(v2) -> read back and compare (eye 0), then a timed run)
// Environment: KVK_BOT=scalar|cm|int8|half (the 3x3: scalar, cooperative matrix fp16, int8 = botQ, or half = plain fp16
// without VK_KHR_cooperative_matrix; default int8 for qat8 models, else cm), KVK_OUT8=0|1 (output RGBA16F or RGBA8; default: verify 0, bench 1), KVK_BOT_ROWS / KVK_BOTQ_ROWS
// (rows per workgroup; botQ's must match the shader's BOTQ_ROWS). Debug (verify): KVK_DUMP=<file> (the head's input after
// frame 1, float [qh][qw][f4]), KVK_DUMPQ=<file> (both int8 feature buffers, raw), KVK_STOP=k (only the first k bot layers),
// KVK_MOTION=a,b,c,d,e,f (frame 2's history warped with that affine, as ref_kern.py --motion), KVK_REPEAT=n.
// Shaders: <spv dir>/f16 or /f32 by the model's width (CMakeLists builds both).
#include "kern_vk_engine.h"

static std::vector<float> runVerify(Ctx& c, Engine& e, const std::string& inF) {
  auto rgba = readFile(inF);
  if (rgba.size() != (size_t)e.W * e.H * 4) { fprintf(stderr, "%s: expected %u bytes\n", inF.c_str(), e.W * e.H * 4); exit(1); }
  c.upload(e.in, rgba.data(), rgba.size());
  VkCommandBuffer cb = c.begin();
  e.record(cb);
  c.submitWait(cb);
  e.advance();
  size_t n = (size_t)e.OW * e.OH * 4;
  std::vector<float> o(n);
  if (e.s->out8) {
    std::vector<uint8_t> b(n);
    c.download(e.out, b.data(), n);
    for (size_t i = 0; i < n; i++) o[i] = b[i] / 255.0f;
  } else {
    std::vector<uint16_t> b(n);
    c.download(e.out, b.data(), n * 2);
    for (size_t i = 0; i < n; i++) o[i] = fromHalf(b[i]);
  }
  return o;
}

static bool compare(const std::vector<float>& o, const std::string& refF, const char* tag, uint32_t OW, uint32_t OH) {
  auto rb = readFile(refF);
  const float* ref = (const float*)rb.data();
  if (rb.size() != (size_t)OW * OH * 12) { fprintf(stderr, "%s: expected %u bytes\n", refF.c_str(), OW * OH * 12); exit(1); }
  double sum = 0, mx = 0;
  size_t over2 = 0, n = (size_t)OW * OH * 3;
  for (size_t i = 0; i < (size_t)OW * OH; i++) for (int k = 0; k < 3; k++) {
    double d = std::fabs(o[i * 4 + k] - ref[i * 3 + k]) * 255.0;
    sum += d; mx = std::max(mx, d); over2 += d > 2.0;
  }
  bool ok = sum / n < 0.8;
  printf("%s %s: mean |err| %.3f/255, max %.2f/255, >2/255 %zu\n", ok ? "PASS" : "FAIL", tag, sum / n, mx, over2);
  return ok;
}

#ifdef _WIN32
static int runInterop(Ctx& c, Shared& sh, uint32_t W, uint32_t H, uint32_t OW, uint32_t OH, int argc, char** argv) {
  if (!sh.out8) { fprintf(stderr, "interop needs the RGBA8 output (KVK_OUT8=1)\n"); return 2; }
  int frames = argc > 12 ? atoi(argv[12]) : 300, eyes = argc > 13 ? atoi(argv[13]) : 2;
  // D3D11 on the Vulkan device's adapter (LUID)
  VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  pp.pNext = &idp;
  vkGetPhysicalDeviceProperties2(c.phys, &pp);
  if (!idp.deviceLUIDValid) { fprintf(stderr, "no device LUID\n"); return 1; }
  IDXGIFactory1* fac = nullptr;
  HRCHK(CreateDXGIFactory1(IID_PPV_ARGS(&fac)));
  IDXGIAdapter1* ad = nullptr;
  for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
    DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d);
    if (memcmp(&d.AdapterLuid, idp.deviceLUID, sizeof(LUID)) == 0) break;
    rel(ad);
  }
  if (!ad) { fprintf(stderr, "no DXGI adapter with the Vulkan device's LUID\n"); return 1; }
  ID3D11Device* d0 = nullptr; ID3D11DeviceContext* x0 = nullptr;
  HRCHK(D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &d0, nullptr, &x0));
  ID3D11Device5* d5 = nullptr; ID3D11DeviceContext4* x4 = nullptr;
  HRCHK(d0->QueryInterface(IID_PPV_ARGS(&d5)));
  HRCHK(x0->QueryInterface(IID_PPV_ARGS(&x4)));
  printf("D3D11 and Vulkan on the same adapter (LUID match)\n");
  // the shared fence (D3D11) as a Vulkan timeline semaphore
  ID3D11Fence* f11 = nullptr;
  HRCHK(d5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&f11)));
  HANDLE fh = nullptr;
  HRCHK(f11->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &fh));
  VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &sti;
  VkSemaphore sem;
  VK(vkCreateSemaphore(c.dev, &sci, nullptr, &sem));
  auto impSem = (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(c.dev, "vkImportSemaphoreWin32HandleKHR");
  VkImportSemaphoreWin32HandleInfoKHR isi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
  isi.semaphore = sem; isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT; isi.handle = fh;
  VK(impSem(c.dev, &isi));
  // per eye: shared input (W x H) and output (OW x OH) textures, imported; a staging texture for the read-back
  auto mkTex = [&](uint32_t w, uint32_t h, bool shared, ID3D11Texture2D** t) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1; td.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    td.SampleDesc.Count = 1;
    if (shared) {
      td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
      td.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    } else {
      td.Usage = D3D11_USAGE_STAGING; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    }
    HRCHK(d0->CreateTexture2D(&td, nullptr, t));
  };
  auto ntHandle = [&](ID3D11Texture2D* t) {
    IDXGIResource1* r1 = nullptr;
    HRCHK(t->QueryInterface(IID_PPV_ARGS(&r1)));
    HANDLE h = nullptr;
    HRCHK(r1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &h));
    rel(r1);
    return h;
  };
  std::vector<Engine> es(eyes);
  std::vector<ID3D11Texture2D*> tin(eyes), tout(eyes), tst(eyes);
  std::vector<ImportedImage> vin(eyes), vout(eyes);
  const bool directIn = sh.directIn, directOut = sh.directOut;
  for (int i = 0; i < eyes; i++) {
    es[i].init(&sh, W, H, OW, OH);
    mkTex(W, H, true, &tin[i]); mkTex(OW, OH, true, &tout[i]); mkTex(OW, OH, false, &tst[i]);
    HANDLE hi = ntHandle(tin[i]), ho = ntHandle(tout[i]);
    VkImageUsageFlags inUse = directIn ? (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                                       : (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VkImageUsageFlags outUse = directOut ? (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                                         : (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    vin[i] = importD3D11Texture(c, hi, W, H, VK_FORMAT_R8G8B8A8_UNORM, inUse, directIn);
    vout[i] = importD3D11Texture(c, ho, OW, OH, VK_FORMAT_R8G8B8A8_UNORM, outUse, directOut);
    if (directIn || directOut) es[i].setDirectIo(vin[i].view, vin[i].view, vout[i].view);
    CloseHandle(hi); CloseHandle(ho);
  }
  const uint32_t EXT = VK_QUEUE_FAMILY_EXTERNAL, Q = c.qfam;
  const uint32_t maxPass = 40;
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2 * maxPass * eyes + 6;
  VkQueryPool qp;
  VK(vkCreateQueryPool(c.dev, &qpi, nullptr, &qp));
  const uint32_t tsIn = 2 * maxPass * eyes, tsOut = tsIn + 2, tsAll = tsIn + 4;
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = c.pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
  VkCommandBuffer cb;
  VK(vkAllocateCommandBuffers(c.dev, &cai, &cb));
  uint64_t fv = 0;
  int mfsrFrame = 0;
  auto haltonI = [](int i, int b) { double f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i /= b; } return r; };
  // one frame: D3D11 Signal(v1) -> Vulkan wait v1, copy in, engine, copy out, signal v2 -> D3D11 Wait(v2)
  auto frame = [&](bool timed) {
    if (sh.m.mfsrK) {
      const float a = 0.002f * std::sin(0.1f * mfsrFrame), ca = std::cos(a), sa = std::sin(a), cx = W * 0.5f, cy = H * 0.5f;
      float m[9] = {ca, -sa, cx - ca * cx + sa * cy + 1.5f, sa, ca, cy - sa * cx - ca * cy + 0.4f, 0, 0, 1};
      for (auto& e : es) e.setMfsr(m, mfsrFrame == 0, (float)(haltonI(mfsrFrame % 8 + 1, 2) - 0.5), (float)(haltonI(mfsrFrame % 8 + 1, 3) - 0.5));
      mfsrFrame++;
    }
    uint64_t v1 = ++fv, v2 = ++fv;
    HRCHK(x4->Signal(f11, v1));
    x4->Flush();
    VK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, qpi.queryCount);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, tsAll);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, tsIn);
    if (directIn) {
      for (int i = 0; i < eyes; i++)
        imgBarrier(cb, vin[i].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
                   VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    } else {
      for (int i = 0; i < eyes; i++) {
        imgBarrier(cb, vin[i].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, EXT, Q, 0,
                   VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy rg{};
        rg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rg.imageExtent = {W, H, 1};
        vkCmdCopyImageToBuffer(cb, vin[i].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, es[i].in.b, 1, &rg);
        imgBarrier(cb, vin[i].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                   VK_ACCESS_TRANSFER_READ_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
      }
      barrier(cb);
    }
    if (directOut) {
      for (int i = 0; i < eyes; i++)
        imgBarrier(cb, vout[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, EXT, Q, 0,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, tsIn + 1);
    recordEyes(cb, es, true, qp, 0, maxPass);
    if (directIn) {
      for (int i = 0; i < eyes; i++)
        imgBarrier(cb, vin[i].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                   VK_ACCESS_SHADER_READ_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    if (directOut) {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, tsOut);
      for (int i = 0; i < eyes; i++)
        imgBarrier(cb, vout[i].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                   VK_ACCESS_SHADER_WRITE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, tsOut);
      for (int i = 0; i < eyes; i++) {
        imgBarrier(cb, vout[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, EXT, Q, 0,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy rg{};
        rg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rg.imageExtent = {OW, OH, 1};
        vkCmdCopyBufferToImage(cb, es[i].out.b, vout[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
        imgBarrier(cb, vout[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, Q, EXT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
      }
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, tsOut + 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, tsAll + 1);
    VK(vkEndCommandBuffer(cb));
    VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tsi.waitSemaphoreValueCount = 1; tsi.pWaitSemaphoreValues = &v1;
    tsi.signalSemaphoreValueCount = 1; tsi.pSignalSemaphoreValues = &v2;
    VkPipelineStageFlags ws = directIn ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &tsi;
    si.waitSemaphoreCount = 1; si.pWaitSemaphores = &sem; si.pWaitDstStageMask = &ws;
    si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sem;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
    HRCHK(x4->Wait(f11, v2));
    for (auto& e : es) e.advance();
    (void)timed;
  };
  auto finish = [&]() {  // the D3D11 side done with the frame: Signal(v3) after its Wait(v2), CPU wait for v3
    uint64_t v3 = ++fv;
    HRCHK(x4->Signal(f11, v3));
    x4->Flush();
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HRCHK(f11->SetEventOnCompletion(v3, ev));
    WaitForSingleObject(ev, 5000);
    CloseHandle(ev);
    VK(vkQueueWaitIdle(c.queue));
  };
  // correctness: eye 0 (all eyes get the same frames)
  bool ok = true;
  for (int k = 0; k < 2 && 9 + 2 * k < argc && std::string(argv[8 + 2 * k]) != "-"; k++) {
    auto rgba = readFile(argv[8 + 2 * k]);
    if (rgba.size() != (size_t)W * H * 4) { fprintf(stderr, "%s: expected %u bytes\n", argv[8 + 2 * k], W * H * 4); return 1; }
    for (int i = 0; i < eyes; i++) x4->UpdateSubresource(tin[i], 0, nullptr, rgba.data(), W * 4, 0);
    frame(false);
    x4->CopyResource(tst[0], tout[0]);
    finish();
    D3D11_MAPPED_SUBRESOURCE ms;
    HRCHK(x4->Map(tst[0], 0, D3D11_MAP_READ, 0, &ms));
    std::vector<float> o((size_t)OW * OH * 4);
    for (uint32_t y = 0; y < OH; y++)
      for (uint32_t x = 0; x < OW * 4; x++) o[(size_t)y * OW * 4 + x] = ((const uint8_t*)ms.pData)[(size_t)y * ms.RowPitch + x] / 255.0f;
    x4->Unmap(tst[0], 0);
    ok &= compare(o, argv[9 + 2 * k], k == 0 ? "interop frame 1" : "interop frame 2", OW, OH);
  }
  // timing: GPU (Vulkan timestamps: copy in, engine, copy out) and the CPU round trip D3D11 Signal -> D3D11 sees v3
  std::vector<double> tIn, tOut, tAll, tCpu;
  std::vector<std::vector<double>> perPass;
  std::vector<std::string> passNames;
  const bool printPass = getenv("KVK_INTEROP_PASS") && atoi(getenv("KVK_INTEROP_PASS")) != 0;
  LARGE_INTEGER qf; QueryPerformanceFrequency(&qf);
  for (int f = 0; f < frames + 10; f++) {
    LARGE_INTEGER a, b;
    QueryPerformanceCounter(&a);
    frame(true);
    finish();
    QueryPerformanceCounter(&b);
    std::vector<uint64_t> t(qpi.queryCount);
    VkResult qr = vkGetQueryPoolResults(c.dev, qp, 0, qpi.queryCount, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT);
    if (qr != VK_SUCCESS && qr != VK_NOT_READY) VK(qr);
    if (f < 10) continue;
    auto ms = [&](uint32_t k) { return (t[k + 1] - t[k]) * c.tsPeriod * 1e-6; };
    tIn.push_back(ms(tsIn)); tOut.push_back(ms(tsOut)); tAll.push_back(ms(tsAll));
    tCpu.push_back((b.QuadPart - a.QuadPart) * 1000.0 / qf.QuadPart);
    if (printPass) {
      if (passNames.empty()) {
        VkCommandBuffer tmp = c.begin();
        passNames = recordEyes(tmp, es, true, qp, 0, maxPass);
        VK(vkEndCommandBuffer(tmp));
        vkFreeCommandBuffers(c.dev, c.pool, 1, &tmp);
        perPass.resize(passNames.size());
      }
      for (size_t k = 0; k < passNames.size(); k++) perPass[k].push_back(ms(2 * (uint32_t)k));
    }
  }
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  printf("interop %d eye(s) %ux%u -> %ux%u, %d frames: Vulkan GPU total %.3f ms (copy in %.3f, copy out %.3f); "
         "CPU round trip (D3D11 Signal .. D3D11 done) %.3f ms\n", eyes, W, H, OW, OH, frames, med(tAll), med(tIn),
         med(tOut), med(tCpu));
  if (printPass) {
    double bots = 0, loads = 0, diffs = 0, entries = 0, heads = 0, filters = 0;
    for (size_t k = 0; k < passNames.size(); k++) {
      double v = med(perPass[k]);
      if (passNames[k].rfind("bot", 0) == 0) bots += v;
      else if (passNames[k].rfind("load", 0) == 0) loads += v;
      else if (passNames[k].rfind("diff", 0) == 0) diffs += v;
      else if (passNames[k].rfind("entry", 0) == 0) entries += v;
      else if (passNames[k].rfind("head", 0) == 0) heads += v;
      else if (passNames[k].rfind("filterRcas", 0) == 0) filters += v;
    }
    if (loads > 0) printf("  load       %.3f\n", loads);
    if (diffs > 0) printf("  diff       %.3f\n", diffs);
    printf("  entry      %.3f\n", entries);
    printf("  bot x%d     %.3f (%.3f each)\n", sh.m.nBot, bots, bots / sh.m.nBot);
    printf("  head       %.3f\n", heads);
    printf("  filterRcas %.3f\n", filters);
  }
  return ok ? 0 : 1;
}
#endif

int main(int argc, char** argv) {
  if (argc < 8 && !(argc > 1 && std::string(argv[1]) == "caps")) { fprintf(stderr, "usage: kern_vk verify|bench <model.kvk> <spv dir> W H OW OH ...\n"); return 2; }
  std::string mode = argv[1];
  if (mode == "caps") { Ctx c; c.init(); c.printCoopMat(); return 0; }
  uint32_t W = atoi(argv[4]), H = atoi(argv[5]), OW = atoi(argv[6]), OH = atoi(argv[7]);
  const char* eo = getenv("KVK_OUT8");
  const char* eb = getenv("KVK_BOT");
  bool out8 = eo ? atoi(eo) != 0 : mode != "verify";  // interop: RGBA8 (the shared textures)
  int botMode = 1;  // default: int8 for qat8 models (KVK_BOT=cm for their fp16 path), else cooperative matrix fp16
  if (eb && std::string(eb) == "scalar") botMode = 0;
  else if (eb && std::string(eb) == "int8") botMode = 2;
  else if (eb && std::string(eb) == "half") botMode = 3;
  else if (!eb) {
    std::ifstream mf(argv[2], std::ios::binary);
    int32_t h[16] = {};
    mf.read((char*)h, sizeof(h));
    if (h[11]) botMode = 2;
  }
  Ctx c;
  c.init(nullptr, -1, botMode != 3);
  Shared sh;
  const char* edi = getenv("KVK_DIRECT_IO");
  const char* enl = getenv("KVK_NO_LOAD");
  bool directIo = (mode == "interop") && (edi ? atoi(edi) != 0 : true);
  bool noLoad = directIo && (enl ? atoi(enl) != 0 : true);
  sh.init(&c, argv[2], argv[3], out8, botMode, false, directIo, directIo, noLoad);
  const char* bmName = botMode == 0 ? "scalar" : botMode == 1 ? "cooperative matrix fp16" : botMode == 2 ? "cooperative matrix int8" : "half (no CM)";
  printf("model: f4 %d, n_bot %d, sub %d, taa %d; %ux%u -> %ux%u; out %s, 3x3 %s%s%s\n", sh.m.f4, sh.m.nBot, sh.m.sub, sh.m.taa,
         W, H, OW, OH, out8 ? "RGBA8" : "RGBA16F", bmName, directIo ? ", direct IO" : "", noLoad ? ", no load" : "");
#ifdef _WIN32
  if (mode == "interop") return runInterop(c, sh, W, H, OW, OH, argc, argv);
#endif
  if (mode == "verifyseq") {
    if (!sh.m.mfsrK || argc < 10) { fprintf(stderr, "verifyseq: an MFSR model, <dir> <frames>\n"); return 2; }
    Engine e;
    e.init(&sh, W, H, OW, OH);
    std::string dir = argv[8];
    int n = atoi(argv[9]);
    std::ifstream mf(dir + "/motion.txt");
    bool ok = true;
    for (int t = 0; t < n; t++) {
      float m[9], j[2];
      for (float& v : m) mf >> v;
      mf >> j[0] >> j[1];
      if (!mf) { fprintf(stderr, "motion.txt: frame %d missing\n", t); return 1; }
      e.setMfsr(m, t == 0, j[0], j[1]);
      std::string tag = "frame " + std::to_string(t);
      ok &= compare(runVerify(c, e, dir + "/in" + std::to_string(t) + ".bin"), dir + "/ref" + std::to_string(t) + ".bin",
                    tag.c_str(), OW, OH);
    }
    return ok ? 0 : 1;
  }
  if (mode == "runseq") {  // verifyseq without references: writes out<t>.bin (RGBA8); KVK_NO_PAST=1 drops the past frames
    if (!sh.m.mfsrK || argc < 10) { fprintf(stderr, "runseq: an MFSR model, <dir> <frames>\n"); return 2; }
    Engine e;
    e.init(&sh, W, H, OW, OH);
    if (const char* r = getenv("KVK_RCAS")) e.rcasBoost = (float)atof(r);
    const char* np = getenv("KVK_NO_PAST");
    const bool noPast = np && atoi(np) != 0;
    const std::string dir = argv[8], outDir = argc > 10 ? argv[10] : argv[8];
    const int n = atoi(argv[9]);
    std::ifstream mf(dir + "/motion.txt");
    for (int t = 0; t < n; t++) {
      float m[9], j[2];
      for (float& v : m) mf >> v;
      mf >> j[0] >> j[1];
      if (!mf) { fprintf(stderr, "motion.txt: frame %d missing\n", t); return 1; }
      e.setMfsr(m, t == 0 || noPast, j[0], j[1]);
      auto o = runVerify(c, e, dir + "/in" + std::to_string(t) + ".bin");
      std::vector<uint8_t> b(o.size());
      for (size_t i = 0; i < o.size(); i++) b[i] = (uint8_t)std::lround(std::max(0.0f, std::min(1.0f, o[i])) * 255.0f);
      std::ofstream(outDir + "/out" + std::to_string(t) + ".bin", std::ios::binary).write((const char*)b.data(), b.size());
    }
    return 0;
  }
  if (mode == "run") {
    if (argc < 10) { fprintf(stderr, "run: <in.bin> <out.bin>\n"); return 2; }
    Engine e;
    e.init(&sh, W, H, OW, OH);
    if (sh.m.mfsrK) {
      const float mId[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      e.setMfsr(mId, true, 0.0f, 0.0f);
    }
    auto o = runVerify(c, e, argv[8]);
    std::vector<uint8_t> b(o.size());
    for (size_t i = 0; i < o.size(); i++) {
      float v = std::max(0.0f, std::min(1.0f, o[i]));
      b[i] = (uint8_t)std::lround(v * 255.0f);
    }
    std::ofstream(argv[9], std::ios::binary).write((const char*)b.data(), b.size());
    return 0;
  }
  if (mode == "verify") {
    Engine e;
    e.init(&sh, W, H, OW, OH);
    printf("r index %d\n", e.rIndex);
    bool ok = compare(runVerify(c, e, argv[8]), argv[9], "frame 1", OW, OH);
    if (const char* dq = getenv("KVK_DUMPQ")) {  // debug: both int8 feature buffers, raw [pw x (qh + 2) x f4] each
      size_t nq = (size_t)e.pw * (e.qh + 2) * sh.m.f4;
      std::vector<int8_t> a(2 * nq);
      c.download(e.XQ[0], a.data(), nq);
      c.download(e.XQ[1], a.data() + nq, nq);
      std::ofstream(dq, std::ios::binary).write((const char*)a.data(), a.size());
    }
    if (const char* dp = getenv("KVK_DUMP")) {  // the head's input after frame 1: float [qh][qw][f4]
      int f4 = sh.m.f4;
      std::vector<uint16_t> xb((size_t)e.pw * (e.qh + 2) * f4);
      c.download(e.X[sh.m.nBot % 2], xb.data(), xb.size() * 2);
      std::vector<float> o((size_t)e.qh * e.qw * f4);
      for (uint32_t y = 0; y < e.qh; y++)
        for (uint32_t x = 0; x < e.qw; x++)
          for (int ch = 0; ch < f4; ch++)
            o[((size_t)y * e.qw + x) * f4 + ch] = fromHalf(xb[((size_t)(y + 1) * e.pw + x + 1) * f4 + ch]);
      std::ofstream(dp, std::ios::binary).write((const char*)o.data(), o.size() * 4);
    }
    if (const char* mo = getenv("KVK_MOTION")) {  // frame 2's history motion a,b,c,d,e,f (ref_kern.py --motion)
      float m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      sscanf(mo, "%f,%f,%f,%f,%f,%f", &m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);
      e.setMotion(m, true, false);
    }
    if (argc > 11) ok &= compare(runVerify(c, e, argv[10]), argv[11], "frame 2", OW, OH);
    // KVK_REPEAT=n: n more frames of the last pair (a still picture's converged TAA, as the driver's srio --dump)
    if (const char* rp = getenv("KVK_REPEAT"); rp && argc > 11) {
      const int n = atoi(rp);
      std::vector<float> prev;
      for (int k = 0; k < n; k++) {
        auto o = runVerify(c, e, argv[10]);
        if (k == n - 1) {
          ok &= compare(o, argv[11], "last repeat", OW, OH);
          double sd = 0, mx = 0;  // a still picture: how much the last frame still moves (flicker)
          size_t big = 0;
          for (size_t i = 0; i < o.size() && i < prev.size(); i++) {
            const double d = fabs(o[i] - prev[i]) * 255.0;
            sd += d;
            mx = std::max(mx, d);
            big += d > 2.0;
          }
          printf("still picture, last frame vs the one before: mean |d| %.3f/255, max %.2f/255, >2/255 %zu\n",
                 sd / std::max<size_t>(1, o.size()), mx, big);
        }
        prev = std::move(o);
      }
    }
    return ok ? 0 : 1;
  }
  // bench
  int frames = argc > 8 ? atoi(argv[8]) : 300, eyes = argc > 9 ? atoi(argv[9]) : 2;
  std::vector<Engine> es(eyes);
  std::vector<uint8_t> noise((size_t)W * H * 4);
  uint32_t st = 12345;
  for (auto& v : noise) { st = st * 1664525u + 1013904223u; v = (uint8_t)(st >> 24); }
  for (auto& e : es) { e.init(&sh, W, H, OW, OH); c.upload(e.in, noise.data(), noise.size()); }
  const uint32_t maxPass = 32;
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2 * maxPass * eyes + 2;
  VkQueryPool qp;
  VK(vkCreateQueryPool(c.dev, &qpi, nullptr, &qp));
  std::vector<std::vector<double>> per;  // [pass] -> ms per frame (summed over eyes)
  std::vector<double> total;
  std::vector<std::string> names;
  const char* ei = getenv("KVK_INTERLEAVE");
  bool hybrid = ei ? atoi(ei) != 0 : true;
  auto halton = [](int i, int b) { double f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i /= b; } return r; };
  for (int f = 0; f < frames + 10; f++) {
    if (sh.m.mfsrK) {  // a slow pan with a slight rotation, Halton jitter
      const float a = 0.002f * std::sin(0.1f * f), ca = std::cos(a), sa = std::sin(a), cx = W * 0.5f, cy = H * 0.5f;
      float m[9] = {ca, -sa, cx - ca * cx + sa * cy + 1.5f, sa, ca, cy - sa * cx - ca * cy + 0.4f, 0, 0, 1};
      for (auto& e : es) e.setMfsr(m, f == 0, (float)(halton(f % 8 + 1, 2) - 0.5), (float)(halton(f % 8 + 1, 3) - 0.5));
    }
    VkCommandBuffer cb = c.begin();
    vkCmdResetQueryPool(cb, qp, 0, qpi.queryCount);
    uint32_t tsEnd = 2 * maxPass * eyes;
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, tsEnd);
    names = recordEyes(cb, es, hybrid, qp, 0, maxPass);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, tsEnd + 1);
    c.submitWait(cb);
    for (auto& e : es) e.advance();
    std::vector<uint64_t> t(qpi.queryCount);
    // the queue is idle: every written query is available; unused slots give VK_NOT_READY (no WAIT: it would block)
    VkResult qr = vkGetQueryPoolResults(c.dev, qp, 0, qpi.queryCount, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT);
    if (qr != VK_SUCCESS && qr != VK_NOT_READY) VK(qr);
    if (f < 10) continue;  // warm-up (and the first frames without a history)
    if (per.empty()) per.resize(names.size());
    for (size_t k = 0; k < names.size(); k++) {
      double s = 0;
      if (!hybrid || eyes == 1) {
        for (int i = 0; i < eyes; i++) s += (t[2 * maxPass * i + 2 * k + 1] - t[2 * maxPass * i + 2 * k]) * c.tsPeriod * 1e-6;
      } else {
        s = (t[2 * k + 1] - t[2 * k]) * c.tsPeriod * 1e-6;
      }
      per[k].push_back(s);
    }
    total.push_back((t[tsEnd + 1] - t[tsEnd]) * c.tsPeriod * 1e-6);
  }
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  printf("bench %d eye(s) %ux%u -> %ux%u, %d frames (%s): total median %.3f ms (min %.3f)\n", eyes, W, H, OW, OH, frames,
         (hybrid && eyes > 1) ? "hybrid" : "seq", med(total), *std::min_element(total.begin(), total.end()));
  double bots = 0, loads = 0, diffs = 0, entries = 0, heads = 0, filters = 0;
  for (size_t k = 0; k < names.size(); k++) {
    double v = med(per[k]);
    if (names[k].rfind("bot", 0) == 0) bots += v;
    else if (names[k].rfind("load", 0) == 0) loads += v;
    else if (names[k].rfind("diff", 0) == 0) diffs += v;
    else if (names[k].rfind("entry", 0) == 0) entries += v;
    else if (names[k].rfind("head", 0) == 0) heads += v;
    else if (names[k].rfind("filterRcas", 0) == 0) filters += v;
  }
  printf("  load    %.3f\n", loads);
  if (diffs > 0) printf("  diff    %.3f\n", diffs);
  printf("  entry   %.3f\n", entries);
  printf("  bot x%d %.3f (%.3f each)\n", sh.m.nBot, bots, bots / sh.m.nBot);
  printf("  head    %.3f\n", heads);
  printf("  filterRcas %.3f\n", filters);
  return 0;
}
