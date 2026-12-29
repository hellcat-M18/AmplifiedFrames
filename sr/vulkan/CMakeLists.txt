# Vulkan kern engine (2026-12-19, AGENTS.md "Vulkan kern engine"). Standalone:
#   cmake -S sr/vulkan -B build/vk -DCMAKE_BUILD_TYPE=Release && cmake --build build/vk
# DXC (HLSL -> SPIR-V) 1.10 or later (vk/khr/cooperative_matrix.h): DXC=<path to dxc>, or found in ~/.local/opt/dxc/bin
# (Linux) or D:/tools/dxc_1.10/bin/x64 (Windows). Shaders are built per feature width: spv/f16/, spv/f32/.
cmake_minimum_required(VERSION 3.20)
project(kern_vk CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Vulkan REQUIRED)

find_program(DXC NAMES dxc HINTS $ENV{DXC} $ENV{HOME}/.local/opt/dxc/bin D:/tools/dxc_1.10/bin/x64 NO_DEFAULT_PATH)
if(NOT DXC)
  find_program(DXC NAMES dxc REQUIRED)
endif()
set(SHADER ${CMAKE_CURRENT_SOURCE_DIR}/kern_vk.hlsl)
get_filename_component(DXC_BIN ${DXC} DIRECTORY)
find_path(DXC_INC vk/khr/cooperative_matrix.h HINTS ${DXC_BIN}/../include/hlsl ${DXC_BIN}/../../inc/hlsl NO_DEFAULT_PATH REQUIRED)
set(SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SPVS)
foreach(f 16 32)
  file(MAKE_DIRECTORY ${SPV_DIR}/f${f})
  foreach(e load warpHist diff entry entryCM entryH bot botCM botQ botH head headCM headH filterRcas)
    set(EXTRA_DEFS)
    if(e STREQUAL "botH" OR e STREQUAL "entryH" OR e STREQUAL "headH")
      list(APPEND EXTRA_DEFS -DHALF_PACKED=1)
    endif()
    add_custom_command(OUTPUT ${SPV_DIR}/f${f}/${e}.spv
      COMMAND ${DXC} -spirv -T cs_6_6 -E ${e} -O3 -enable-16bit-types -HV 2021 -fspv-target-env=vulkan1.3 -DF4=${f} ${EXTRA_DEFS} -I ${DXC_INC} ${SHADER} -Fo ${SPV_DIR}/f${f}/${e}.spv
      DEPENDS ${SHADER} VERBATIM)
    list(APPEND SPVS ${SPV_DIR}/f${f}/${e}.spv)
  endforeach()
endforeach()
add_custom_target(kern_vk_spv ALL DEPENDS ${SPVS})

add_executable(kern_vk kern_vk.cpp)
target_link_libraries(kern_vk Vulkan::Vulkan)
if(WIN32)
  target_link_libraries(kern_vk d3d11 dxgi)  # interop mode
endif()
add_dependencies(kern_vk kern_vk_spv)
