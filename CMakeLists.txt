cmake_minimum_required(VERSION 3.20)
project(amplified_frames CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(/utf-8 /W3 /EHsc)
add_compile_definitions(UNICODE _UNICODE)

set(ORT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime CACHE PATH "ONNX Runtime DirectML package (include/, bin/)")
set(OPENVR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/openvr CACHE PATH "OpenVR SDK (headers/)")
# Windows SDK bin directory holding dxcompiler.dll and dxil.dll
set(SDK_BIN "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64" CACHE PATH "Windows SDK bin dir")
# The SDK ships the C++/WinRT projections, so cppwinrt.exe does not have to run at build time.
set(SDK_ROOT "C:/Program Files (x86)/Windows Kits/10" CACHE PATH "Windows SDK root")
set(SDK_VER  "10.0.26100.0" CACHE STRING "Windows SDK version")
set(SDK_CPPWINRT "${SDK_ROOT}/Include/${SDK_VER}/cppwinrt")
set(DIST_DRIVER ${CMAKE_CURRENT_SOURCE_DIR}/dist/driver_amplified_frames)

# Generate chunked embedded HLSL headers from sr/native/*.hlsl (MSVC C2026 < 16KB/literal)
function(af_embed_hlsl SRC_HLSL OUT_HEADER NS_NAME FN_NAME)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SRC_HLSL}")
  file(READ "${SRC_HLSL}" HLSL_SRC)
  string(LENGTH "${HLSL_SRC}" HLSL_LEN)
  set(HLSL_INIT "")
  set(_pos 0)
  while(_pos LESS HLSL_LEN)
    math(EXPR _rem "${HLSL_LEN} - ${_pos}")
    if(_rem GREATER 8000)
      set(_take 8000)
    else()
      set(_take ${_rem})
    endif()
    string(SUBSTRING "${HLSL_SRC}" ${_pos} ${_take} _chunk)
    string(APPEND HLSL_INIT "  R\"AF_HLSL(${_chunk})AF_HLSL\",\n")
    math(EXPR _pos "${_pos} + ${_take}")
  endwhile()
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(WRITE "${OUT_HEADER}"
    "#pragma once\n#include <string>\nnamespace ${NS_NAME} {\ninline std::string ${FN_NAME}() {\n  static const char* kParts[] = {\n${HLSL_INIT}  nullptr };\n  std::string out;\n  for (int i = 0; kParts[i]; i++) out += kParts[i];\n  return out;\n}\n}\n")
endfunction()

af_embed_hlsl("${CMAKE_CURRENT_SOURCE_DIR}/sr/native/sr_shaders.hlsl"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/native_sr_shaders.h" "af::native_sr_shaders" "srShadersHlsl")
af_embed_hlsl("${CMAKE_CURRENT_SOURCE_DIR}/sr/native/sr_unet_shaders.hlsl"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/native_sr_unet_shaders.h" "af::native_sr_unet_shaders" "srUnetShadersHlsl")
af_embed_hlsl("${CMAKE_CURRENT_SOURCE_DIR}/sr/native/disp_unet_shaders.hlsl"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/native_disp_unet_shaders.h" "af::native_disp_unet_shaders" "dispUnetShadersHlsl")

# ---- D3D12 inference engine (capture replay + native SPIRE + native RenderSR/RecUNetSR), linked by vrfgbench and the driver ----
add_library(af_engine STATIC engine/core/fg_engine.cpp engine/core/spire_model.cpp engine/core/native_fg_engine.cpp engine/core/native_sr_engine.cpp engine/core/native_sr_unet_engine.cpp engine/core/native_disp_unet_engine.cpp)
target_include_directories(af_engine PUBLIC engine/core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(af_engine PUBLIC d3d12 dxgi)

# ---- Vulkan kern SR in the driver (2026-12-19, sr/vulkan): the engine header + driver/af_vk_sr.cpp; the SPIR-V is
# built by sr/vulkan (cmake -S sr/vulkan -B build/vkw) and copied next to the dll as kern_vk_spv/ ----
find_package(Vulkan REQUIRED)
set(AF_VK_SPV ${CMAKE_CURRENT_SOURCE_DIR}/build/vkw/spv CACHE PATH "SPIR-V of sr/vulkan (f16/, f32/)")
set(AF_FG_VK_SPV ${CMAKE_CURRENT_SOURCE_DIR}/build/fgvk/spv CACHE PATH "SPIR-V of fg/vulkan (26 SPIRE compute shaders)")
add_library(af_vk_sr STATIC driver/af_vk_sr.cpp)
target_include_directories(af_vk_sr PUBLIC driver PRIVATE sr/vulkan fg/vulkan engine/core)
target_link_libraries(af_vk_sr PUBLIC Vulkan::Vulkan d3d11 dxgi af_engine)

# ---- Amplified Frames: OpenVR proxy driver (driver_amplified_frames.dll) ----
add_library(amplified_driver SHARED driver/af_proxy_driver.cpp driver/af_ipc.cpp driver/af_d3d11_bridge.cpp driver/af_d3d12_stage.cpp)
set_target_properties(amplified_driver PROPERTIES OUTPUT_NAME "driver_amplified_frames")
target_include_directories(amplified_driver PRIVATE ${OPENVR_DIR}/headers)
target_link_libraries(amplified_driver af_engine af_vk_sr d3d11 d3d12 dxgi d3dcompiler)
add_custom_command(TARGET amplified_driver POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DRIVER}/bin/win64"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DRIVER}/resources/settings"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/driver/package/driver.vrdrivermanifest "${DIST_DRIVER}/driver.vrdrivermanifest"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/driver/package/resources/settings/default.vrsettings "${DIST_DRIVER}/resources/settings/default.vrsettings"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:amplified_driver> "${DIST_DRIVER}/bin/win64/driver_amplified_frames.dll"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SDK_BIN}/dxcompiler.dll ${SDK_BIN}/dxil.dll "${DIST_DRIVER}/bin/win64"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_VK_SPV}" "${DIST_DRIVER}/bin/win64/kern_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_FG_VK_SPV}" "${DIST_DRIVER}/bin/win64/fg_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${DIST_DRIVER}/bin/win64/fg_vk_spv/_hlsl")

# Which SR path works on this GPU (2026-12-29): started by the GUI, lives next to the DLL and its shaders
add_executable(af_gpu_check driver/af_gpu_check.cpp)
target_include_directories(af_gpu_check PRIVATE driver sr/vulkan engine/core)
target_link_libraries(af_gpu_check Vulkan::Vulkan d3d11 dxgi)
add_custom_command(TARGET af_gpu_check POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DRIVER}/bin/win64"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:af_gpu_check> "${DIST_DRIVER}/bin/win64/af_gpu_check.exe")
add_dependencies(amplified_driver af_gpu_check)

# D3D11 <-> D3D12 hand-over check (shared textures + shared fence, as d3d12_blend uses them)
add_executable(af_interop_test driver/test/af_interop_test.cpp driver/af_d3d12_stage.cpp)
target_link_libraries(af_interop_test af_engine af_vk_sr d3d11 d3d12 dxgi d3dcompiler)
add_custom_command(TARGET af_interop_test POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_VK_SPV}" "$<TARGET_FILE_DIR:af_interop_test>/kern_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_FG_VK_SPV}" "$<TARGET_FILE_DIR:af_interop_test>/fg_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E rm -rf "$<TARGET_FILE_DIR:af_interop_test>/fg_vk_spv/_hlsl")

# SR I/O profile without a headset: the driver's bridge + D3D12 stage with stand-ins for vrcompositor and VD
add_executable(af_srio_bench driver/test/af_srio_bench.cpp driver/af_d3d11_bridge.cpp driver/af_d3d12_stage.cpp driver/af_ipc.cpp)
target_include_directories(af_srio_bench PRIVATE ${OPENVR_DIR}/headers)
target_link_libraries(af_srio_bench af_engine af_vk_sr d3d11 d3d12 dxgi d3dcompiler winmm)
add_custom_command(TARGET af_srio_bench POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_VK_SPV}" "$<TARGET_FILE_DIR:af_srio_bench>/kern_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${AF_FG_VK_SPV}" "$<TARGET_FILE_DIR:af_srio_bench>/fg_vk_spv"
  COMMAND ${CMAKE_COMMAND} -E rm -rf "$<TARGET_FILE_DIR:af_srio_bench>/fg_vk_spv/_hlsl")

# The pose flight recorder through the driver's Present path (tools/pose_trace.py reads the result)
add_executable(af_pose_trace_test driver/test/af_pose_trace_test.cpp driver/af_d3d11_bridge.cpp driver/af_d3d12_stage.cpp driver/af_ipc.cpp)
target_include_directories(af_pose_trace_test PRIVATE ${OPENVR_DIR}/headers)
target_link_libraries(af_pose_trace_test af_engine af_vk_sr d3d11 d3d12 dxgi d3dcompiler winmm)


# The benches below are development only and absent from the public repository (tools/export_public.py).
set(AF_TOOL_TARGETS af_interop_test af_srio_bench af_pose_trace_test)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/bench/vrfgbench.cpp")
list(APPEND AF_TOOL_TARGETS gpuload vrfgbench native_bench sr_rec_test)

# ---- harness around the engine: timing, verification, profile, desktop capture, ORT DirectML ----
add_executable(vrfgbench engine/bench/vrfgbench.cpp engine/proto/capture.cpp engine/proto/capture_wgc.cpp engine/proto/overlay.cpp)
target_include_directories(vrfgbench PRIVATE ${ORT_DIR}/include "${SDK_CPPWINRT}")
target_compile_options(vrfgbench PRIVATE /bigobj)
target_link_libraries(vrfgbench af_engine d3d12 dxgi d3d11 dwmapi windowsapp ${ORT_DIR}/bin/onnxruntime.lib)
add_custom_command(TARGET vrfgbench POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_DIR}/bin/onnxruntime.dll ${ORT_DIR}/bin/onnxruntime_providers_shared.dll
          ${ORT_DIR}/bin/DirectML.dll $<TARGET_FILE_DIR:vrfgbench>)

# GPU load generator (stand-in for a VR game, separate process)
add_executable(gpuload engine/bench/gpuload.cpp)
target_link_libraries(gpuload d3d12 dxgi)

# Native D3D12 SPIRE bench & verifier
add_executable(native_bench engine/bench/native_bench.cpp)
target_link_libraries(native_bench af_engine d3d12 dxgi)

# NativeSrEngine recurrent mode (TaaRecSR) check and timing
add_executable(sr_rec_test engine/bench/sr_rec_test.cpp)
target_link_libraries(sr_rec_test af_engine d3d12 dxgi)

endif()

foreach(t ${AF_TOOL_TARGETS})
  add_custom_command(TARGET ${t} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SDK_BIN}/dxcompiler.dll ${SDK_BIN}/dxil.dll $<TARGET_FILE_DIR:${t}>)
endforeach()

# Lightweight C++ launcher wrapper for the portable Python GUI
add_executable(AmplifiedFrames WIN32 gui/launcher/main.cpp gui/launcher/resource.rc)
add_custom_command(TARGET AmplifiedFrames POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/dist/amplified_frames_app"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:AmplifiedFrames> "${CMAKE_CURRENT_SOURCE_DIR}/dist/amplified_frames_app/AmplifiedFrames.exe")

# Tiny D3D11 texture helper DLL for VR HUD overlay (setOverlayTexture)
add_library(af_hud_tex SHARED gui/hud_tex.cpp)
target_link_libraries(af_hud_tex d3d11)
add_custom_command(TARGET af_hud_tex POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/dist/amplified_frames_app/gui"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:af_hud_tex> "${CMAKE_CURRENT_SOURCE_DIR}/dist/amplified_frames_app/gui/af_hud_tex.dll")
