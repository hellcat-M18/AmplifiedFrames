# Third-party notices

## Source code in this repository

| Component | Where | License |
|---|---|---|
| OpenVR SDK header (Valve) | `third_party/openvr/headers/openvr_driver.h` | BSD-3-Clause, [text](licenses/OpenVR.txt) |
| FidelityFX FSR 1 (AMD): RCAS and the EASU-style filter are adapted from it | `sr/vulkan/kern_vk.hlsl`, `sr/native/*.hlsl` | MIT, [text](licenses/FidelityFX-FSR.txt) |
| FXAA 3.11 (NVIDIA, Timothy Lottes): the edge search and sub-pixel terms are re-implemented and extended from it | `sr/vulkan/kern_vk.hlsl` | BSD-3-Clause, [text](licenses/NVIDIA-FXAA.txt) |

The `cmaa_fix` option in `sr/vulkan/kern_vk.hlsl` is a small filter of our own, inspired by Intel CMAA2; it contains no CMAA2 code.

## Added to the binary package

| Component | License |
|---|---|
| Python 3.11 (embeddable package, with its bundled OpenSSL, SQLite, libffi, ...) | `python/LICENSE.txt` in the package |
| Tcl/Tk 8.6 | `licenses/TclTk.txt` in the package |
| CustomTkinter | MIT, `licenses/` in the package |
| darkdetect | BSD-3-Clause, `licenses/` in the package |
| packaging | Apache-2.0 or BSD-2-Clause, `licenses/` in the package |
| pyopenvr | BSD-3-Clause, `licenses/` in the package |
| `dxcompiler.dll`, `dxil.dll` (Microsoft DirectX Shader Compiler, from the Windows SDK) | Microsoft Windows SDK license terms; `licenses/` in the package |
