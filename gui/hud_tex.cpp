#define WIN32_LEAN_AND_MEAN
#include <d3d11.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

namespace {
ComPtr<ID3D11Device> g_dev;
ComPtr<ID3D11DeviceContext> g_ctx;
ComPtr<ID3D11Texture2D> g_tex;
int g_w = 0;
int g_h = 0;
}  // namespace

extern "C" __declspec(dllexport) void af_hud_shutdown() {
  g_tex.Reset();
  g_ctx.Reset();
  g_dev.Reset();
  g_w = 0;
  g_h = 0;
}

extern "C" __declspec(dllexport) void* af_hud_init(int width, int height) {
  if (width <= 0 || height <= 0) return nullptr;
  if (g_dev && g_tex && g_w == width && g_h == height) {
    return g_tex.Get();
  }
  af_hud_shutdown();

  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
  HRESULT hr = D3D11CreateDevice(
      nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
      D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl, 1,
      D3D11_SDK_VERSION, &g_dev, nullptr, &g_ctx);
  if (FAILED(hr) || !g_dev || !g_ctx) return nullptr;

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = static_cast<UINT>(width);
  td.Height = static_cast<UINT>(height);
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc.Count = 1;
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  td.MiscFlags = D3D11_RESOURCE_MISC_SHARED;

  hr = g_dev->CreateTexture2D(&td, nullptr, &g_tex);
  if (FAILED(hr) || !g_tex) {
    af_hud_shutdown();
    return nullptr;
  }
  g_w = width;
  g_h = height;
  return g_tex.Get();
}

extern "C" __declspec(dllexport) int af_hud_update(const void* rgba, int width, int height) {
  if (!rgba || !g_ctx || !g_tex || width != g_w || height != g_h) return 0;
  g_ctx->UpdateSubresource(g_tex.Get(), 0, nullptr, rgba, static_cast<UINT>(width * 4), 0);
  g_ctx->Flush();
  return 1;
}
