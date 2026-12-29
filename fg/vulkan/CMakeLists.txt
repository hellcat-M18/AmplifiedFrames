cmake_minimum_required(VERSION 3.20)
project(fg_vk CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Vulkan REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

find_program(DXC NAMES dxc HINTS $ENV{DXC} $ENV{HOME}/.local/opt/dxc/bin D:/tools/dxc_1.10/bin/x64 NO_DEFAULT_PATH)
if(NOT DXC)
  find_program(DXC NAMES dxc REQUIRED)
endif()

set(SHADER_HDR ${CMAKE_CURRENT_SOURCE_DIR}/../../engine/core/native_fg_shaders.h)
set(GEN_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/gen_fg_vk_spv.py)
set(SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
set(SPV_STAMP ${SPV_DIR}/AlphaC0.spv)

add_custom_command(OUTPUT ${SPV_STAMP}
  COMMAND ${Python3_EXECUTABLE} ${GEN_SCRIPT} ${SHADER_HDR} ${SPV_DIR} ${DXC}
  DEPENDS ${SHADER_HDR} ${GEN_SCRIPT} VERBATIM)
add_custom_target(fg_vk_spv ALL DEPENDS ${SPV_STAMP})

add_executable(fg_vk fg_vk.cpp ../../engine/core/spire_model.cpp)
target_include_directories(fg_vk PRIVATE ../../engine/core)
target_link_libraries(fg_vk Vulkan::Vulkan)
add_dependencies(fg_vk fg_vk_spv)
