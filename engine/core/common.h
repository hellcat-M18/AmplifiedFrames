// Small D3D12 helpers shared by the FG engine, vrfgbench and gpuload.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dxcapi.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

#define CK(x)                                                                                   \
  do {                                                                                          \
    HRESULT hr_ = (x);                                                                          \
    if (FAILED(hr_)) {                                                                          \
      char m_[512];                                                                             \
      snprintf(m_, sizeof m_, "%s failed: 0x%08lx (%s:%d)", #x, (unsigned long)hr_, __FILE__, __LINE__); \
      throw std::runtime_error(m_);                                                             \
    }                                                                                           \
  } while (0)

inline double qpcFreq() {
  static double f = [] { LARGE_INTEGER q; QueryPerformanceFrequency(&q); return (double)q.QuadPart; }();
  return f;
}
inline int64_t qpcNow() { LARGE_INTEGER q; QueryPerformanceCounter(&q); return q.QuadPart; }
inline double qpcUs(int64_t q) { return q * 1e6 / qpcFreq(); }

/** The adapter with the most dedicated VRAM (the discrete GPU). */
inline ComPtr<IDXGIAdapter1> pickAdapter(std::wstring* name = nullptr) {
  ComPtr<IDXGIFactory6> f;
  CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)));
  ComPtr<IDXGIAdapter1> a;
  CK(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)));
  if (name) { DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d); *name = d.Description; }
  return a;
}

inline std::string narrow(const std::wstring& w) {
  std::string s(WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr), 0);
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), (int)s.size(), nullptr, nullptr);
  if (!s.empty()) s.pop_back();
  return s;
}

/** HLSL -> DXIL with dxcompiler.dll. It is looked up next to the module this code is linked into (the exe, or the
 *  driver DLL inside vrserver.exe, whose own folder is not on the DLL search path), then by name. dxil.dll (the
 *  validator that signs the DXIL) is loaded from the same folder first, so dxcompiler's later LoadLibrary("dxil.dll")
 *  finds it already loaded. */
struct Dxc {
  ComPtr<IDxcCompiler3> comp;
  ComPtr<IDxcUtils> utils;
  static std::wstring moduleDir() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&moduleDir, &self);
    wchar_t p[MAX_PATH] = {};
    GetModuleFileNameW(self, p, MAX_PATH);
    std::wstring s = p;
    size_t k = s.find_last_of(L"\\/");
    return k == std::wstring::npos ? L"" : s.substr(0, k + 1);
  }
  Dxc() {
    const std::wstring dir = moduleDir();
    LoadLibraryW((dir + L"dxil.dll").c_str());
    HMODULE m = LoadLibraryW((dir + L"dxcompiler.dll").c_str());
    if (!m) m = LoadLibraryW(L"dxcompiler.dll");
    if (!m) throw std::runtime_error("dxcompiler.dll not found");
    auto create = (DxcCreateInstanceProc)GetProcAddress(m, "DxcCreateInstance");
    CK(create(CLSID_DxcCompiler, IID_PPV_ARGS(&comp)));
    CK(create(CLSID_DxcUtils, IID_PPV_ARGS(&utils)));
  }
  std::vector<uint8_t> compile(const std::string& src, const wchar_t* entry, const wchar_t* target, std::vector<const wchar_t*> extra = {}) {
    std::vector<const wchar_t*> args = {L"-E", entry, L"-T", target};
    for (auto a : extra) args.push_back(a);
    DxcBuffer b{src.data(), src.size(), DXC_CP_UTF8};
    ComPtr<IDxcResult> r;
    CK(comp->Compile(&b, args.data(), (UINT32)args.size(), nullptr, IID_PPV_ARGS(&r)));
    HRESULT st;
    r->GetStatus(&st);
    ComPtr<IDxcBlobUtf8> err;
    r->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
    if (FAILED(st)) throw std::runtime_error(std::string("dxc: ") + (err ? err->GetStringPointer() : "?"));
    ComPtr<IDxcBlob> obj;
    CK(r->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr));
    auto p = (const uint8_t*)obj->GetBufferPointer();
    return {p, p + obj->GetBufferSize()};
  }

  /** Compile HLSL with an optional on-disk DXIL cache (keyed by FNV-1a of target + extra + source). */
  std::vector<uint8_t> compileCached(const std::wstring& cacheDir, const std::string& name, const std::string& src,
                                     const wchar_t* entry, const wchar_t* target, std::vector<const wchar_t*> extra = {}) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* data, size_t len) {
      const uint8_t* p = (const uint8_t*)data;
      for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ull; }
    };
    mix(target, wcslen(target) * sizeof(wchar_t));
    for (auto a : extra) mix(a, wcslen(a) * sizeof(wchar_t));
    mix(src.data(), src.size());
    std::wstring cachePath;
    if (!cacheDir.empty()) {
      CreateDirectoryW(cacheDir.c_str(), nullptr);
      wchar_t hex[32];
      swprintf(hex, 32, L"%016llx.dxil", (unsigned long long)h);
      cachePath = cacheDir + L"\\" + hex;
      FILE* f = nullptr;
      if (_wfopen_s(&f, cachePath.c_str(), L"rb") == 0 && f) {
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz > 0) {
          std::vector<uint8_t> dxil((size_t)sz);
          if (fread(dxil.data(), 1, (size_t)sz, f) == (size_t)sz) {
            fclose(f);
            return dxil;
          }
        }
        fclose(f);
      }
    }
    auto dxil = compile(src, entry, target, std::move(extra));
    if (!cachePath.empty()) {
      FILE* f = nullptr;
      if (_wfopen_s(&f, cachePath.c_str(), L"wb") == 0 && f) {
        fwrite(dxil.data(), 1, dxil.size(), f);
        fclose(f);
      }
    }
    (void)name;
    return dxil;
  }
};

inline D3D12_HEAP_PROPERTIES heapProps(D3D12_HEAP_TYPE t) {
  D3D12_HEAP_PROPERTIES h{};
  h.Type = t;
  return h;
}

inline ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* dev, uint64_t size, D3D12_HEAP_TYPE heap = D3D12_HEAP_TYPE_DEFAULT,
                                         D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = size;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = heap == D3D12_HEAP_TYPE_DEFAULT ? flags : D3D12_RESOURCE_FLAG_NONE;
  if (heap == D3D12_HEAP_TYPE_UPLOAD) state = D3D12_RESOURCE_STATE_GENERIC_READ;
  if (heap == D3D12_HEAP_TYPE_READBACK) state = D3D12_RESOURCE_STATE_COPY_DEST;
  auto hp = heapProps(heap);
  ComPtr<ID3D12Resource> r;
  CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)));
  return r;
}

inline D3D12_RESOURCE_BARRIER uavBarrier(ID3D12Resource* r = nullptr) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.UAV.pResource = r;
  return b;
}

inline D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
  D3D12_RESOURCE_BARRIER x{};
  x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  x.Transition.pResource = r;
  x.Transition.StateBefore = a;
  x.Transition.StateAfter = b;
  x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  return x;
}

/** Fence wrapper: signal on a queue, wait on the CPU. */
struct Fence {
  ComPtr<ID3D12Fence> f;
  HANDLE ev = nullptr;
  uint64_t value = 0;
  explicit Fence(ID3D12Device* dev) {
    CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)));
    ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  }
  uint64_t signal(ID3D12CommandQueue* q) { CK(q->Signal(f.Get(), ++value)); return value; }
  bool done(uint64_t v) const { return f->GetCompletedValue() >= v; }
  void wait(uint64_t v) {
    if (done(v)) return;
    CK(f->SetEventOnCompletion(v, ev));
    WaitForSingleObject(ev, INFINITE);
  }
};

/** GPU timestamp -> QPC ticks of this process, from one calibration point. */
struct Clock {
  uint64_t gpu0 = 0, cpu0 = 0;
  double gpuFreq = 1;
  void calibrate(ID3D12CommandQueue* q) {
    uint64_t f;
    CK(q->GetTimestampFrequency(&f));
    gpuFreq = (double)f;
    CK(q->GetClockCalibration(&gpu0, &cpu0));
  }
  double toQpcUs(uint64_t ts) const { return qpcUs((int64_t)cpu0) + ((double)ts - (double)gpu0) * 1e6 / gpuFreq; }
  double ms(uint64_t a, uint64_t b) const { return ((double)b - (double)a) * 1e3 / gpuFreq; }
};

/** Absolute-time pacing with a high-resolution waitable timer. */
struct Pacer {
  HANDLE timer;
  int64_t start;
  double periodQpc;
  /** startQpc: QPC tick of the first tick, or 0 to use now. */
  explicit Pacer(double hz, int64_t startQpc = 0) {
    timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    start = startQpc != 0 ? startQpc : qpcNow();
    periodQpc = qpcFreq() / hz;
  }
  /** Sleeps until tick k; returns the tick's QPC time. */
  int64_t waitTick(int64_t k) {
    int64_t t = start + (int64_t)(k * periodQpc);
    for (;;) {
      int64_t now = qpcNow();
      if (now >= t) return t;
      double us = (t - now) * 1e6 / qpcFreq();
      if (us > 600) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)((us - 500) * 10);  // 100 ns units, relative
        SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0);
        WaitForSingleObject(timer, INFINITE);
      } else {
        YieldProcessor();
      }
    }
  }
};
