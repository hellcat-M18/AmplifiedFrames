# Amplified Frames

[日本語](README.md) | **English**

An experimental driver and GUI that add **neural frame generation (2x)** and **neural upscaling** to SteamVR games before they are handed to Virtual Desktop.

![Main page](images/main_en.png)

*The numbers are an example (RX 7800 XT, 2688×2688 per eye).*

> **This is experimental.** It runs as a SteamVR driver, so a bug can keep SteamVR from starting or break the picture. Read [Turning it off](#turning-it-off) first.

## Requirements

| Item | Details |
|---|---|
| OS | Windows 11 (64-bit) |
| Connection | Virtual Desktop Streamer (installed in its default location) and SteamVR |
| GPU | Vulkan 1.3 with 16-bit float in shaders. Frame generation also needs the 8-bit integer dot product. `VK_KHR_cooperative_matrix` makes upscaling faster where it works, but is not required. See [Expected GPU support](#expected-gpu-support) |
| Tested on | **Radeon RX 7800 XT only** (both matrix and compatibility). Other GPUs, including NVIDIA, Intel and generations without matrix instructions, are untested |
| Runtime | Microsoft Visual C++ 2015-2022 Redistributable (x64) |

Steam Link, ALVR and wired headsets are not supported.

## How to use

1. Extract the zip anywhere you like, in a folder you will not move later.
2. Start `AmplifiedFrames.exe`. It registers the SteamVR driver by itself.
3. Start SteamVR, or restart it if it was already running. Frame Generation and Upscaling can each be switched on and off in the GUI.

If you extract a newer version into another folder, start the `AmplifiedFrames.exe` in that folder and the registration moves to it.

### Language

The GUI is available in English and Japanese. It starts in the display language of Windows: Japanese on a Japanese system, English otherwise. To change it, use "言語 / Language" at the top of the **Options** tab; it switches at once. The log stays in English.

`v0.1.0-pre1` has the English GUI only.

### Default settings

These apply on the first start. Settings from an earlier version are kept.

| Item | Default |
|---|---|
| Frame Generation | On (2x) |
| Upscaling | On, Render Scale 100% |
| RCAS Sharpness | 15% |

At a Render Scale of 100%, Upscaling mainly works as anti-aliasing. Lower Render Scale to take load off the GPU.

The resolution it upscales to is set **in Virtual Desktop** (VR Graphics Quality in the headset's Streaming tab). Render Scale only changes the resolution the game renders at; the output always matches the per-eye resolution Virtual Desktop asks for. Render Scale is a share of the pixel count, so 50% means about 71% of the width and of the height. Restart SteamVR after changing the setting in Virtual Desktop.

While the GUI is running, it replaces SteamVR's global resolution scale with the Render Scale value, and restores the original when it closes. It may not be restored if, for example, SteamVR crashes. In that case, check the resolution in the SteamVR settings.

### Upscaling compute path

There are two ways of computing the upscaling. Choose one with SR Compute Path in the Options tab (restart SteamVR to apply).

- **compatibility**: does not use matrix instructions. Works on most GPUs.
- **matrix**: uses matrix instructions (`VK_KHR_cooperative_matrix`). The picture quality is almost the same and it is a little faster. On an RX 7800 XT, upscaling took about 2.1 ms, against about 2.5 ms in compatibility mode (1920×1920 → 2712×2712 per eye, both eyes).

With some combinations of GPU and graphics driver, matrix gives wrong results, seen as black squares in the picture for example. **At the first start, after you confirm, a check runs and matrix is used only when no problem was found** (about 30 seconds, with a progress bar). When the graphics driver, the GPU or the upscaling in this software changed, it offers to run the check again.

- Before an automatic check runs, a dialog asks first. Press Test Now to run the check. Choosing Not Now, Esc or the close button skips it for now and leaves compatibility mode on; the app asks again at the next start. Choosing matrix in the settings starts the check immediately without asking.
- If SteamVR is running during the check, the switch takes effect from the next start of SteamVR. The picture may stutter during the check.
- If this software is closed while a check is running, it asks again at the next start.
- If you cancel a running check, compatibility mode stays on and the app does not offer the check again by itself. Choose matrix in the settings to check again.
- Once you choose compatibility yourself, no check starts by itself.
- When a problem is found, or matrix is not supported or not faster, compatibility mode stays on.
- When a problem is found, please let us know with the Report Bug button that is shown.
- The check is short and can miss a rare problem. If the picture looks wrong, go back to compatibility.

What your GPU supports is shown under GPU Compatibility in the Options tab. It is checked in a few seconds at the first start and after updates. When the GPU does not support a feature, the GUI shows why.

### Expected GPU support

These are expectations per generation of desktop GPUs. **Only the RX 7800 XT has been tested**; the rest is inferred from the features each GPU supports (such as the Windows reports in the [Vulkan Hardware Database](https://vulkan.gpuinfo.org/)). Whether matrix can be used is decided by the check at the first start and after changes; otherwise compatibility is used.

| Expectation | NVIDIA | AMD | Intel |
|---|---|---|---|
| **matrix** also available | GeForce RTX 20 / 30 / 40 / 50 | Radeon RX 7000 / 9000 | — |
| **compatibility** only | GeForce GTX 16 | Radeon RX 5000 / 6000, RX Vega, Radeon VII | Arc A / B series |
| Does not run (no 16-bit float in shaders) | GeForce GTX 10 and older | Radeon RX 400 / 500 | — |

- To use matrix on a GeForce card, update the graphics driver to 621.47 or later (see [Known issues](#known-issues)).
- On the Radeon RX 6000 and older and on Intel Arc, the driver may report support for matrix instructions, but there is no dedicated hardware or the supported matrix shapes do not fit, so matrix is not expected to work.
- Use a recent graphics driver. An old one can lack required features even on a supported generation.
- Running is not the same as being fast enough for VR. A slower GPU may not keep up.

### Recommended VRChat settings

Keep the graphics settings **you normally use and turn off only MSAA** (set Multisample Antialiasing to Disabled in the Graphics settings). Upscaling (VASS) takes care of anti-aliasing, so you save the GPU load of MSAA. Turn MSAA back on if you use the software without Upscaling.

### Turning it off

Press **Disable** in the Options tab and restart SteamVR. Once disabled, the driver is not enabled again until you press **Enable Driver**. Press Disable before deleting the folder as well. The driver is registered in `%LOCALAPPDATA%\openvr\openvrpaths.vrpath`; the contents from before the first change are kept next to it in `openvrpaths.vrpath.af_backup`. If the GUI does not open, remove the `driver_amplified_frames` line from `external_drivers` in that JSON file.

## Models

| Name | Purpose |
|---|---|
| SPIRE 1.7 | Frame generation |
| VASS 1.3 | Upscaling combined with anti-aliasing |

See [models/README.md](models/README.md) for the terms of the weights and [DATASETS.md](DATASETS.md) for the training data.

## Known issues

- With NVIDIA graphics drivers of the 615 series (such as 616.92 and 617.42), matrix can give wrong results. **Update to 621.47 or later.** Users with an RTX 3060 Ti and an RTX 4090 reported that the update fixed it. The same problem was reported on an RTX 5080, where we do not know yet whether the update helps. This problem has not been reported in compatibility mode.
- Generated frames can break up in fast motion or on fine repeating patterns.
- With frame generation on, the picture can appear out of step with your head movement (pose mismatch). Since `v0.1.0-pre2` the driver detects this state and recovers from it by itself, but we are still checking whether that works in every case. If it stays, opening and closing the SteamVR dashboard once may clear it.
- Frame generation is 2x only.

To report a bug, use **Report Bug** in the app. Describe the problem, when it happens and how often, then press Create. The app adds your PC's hardware, software versions, settings and recent logs, and produces a text and a zip of the logs. Paste the text into the GitHub page that opens, attach the zip and submit it (a GitHub account is required). English and Japanese are both fine.

The app never sends anything by itself. User names and device serial numbers are masked, but anyone can read what you post, so look through it first.

## Building

You need Visual Studio 2022 (C++), Windows SDK 10.0.26100, CMake 3.20 or later, the Vulkan SDK, [DXC](https://github.com/microsoft/DirectXShaderCompiler/releases) 1.10 or later (with `dxc.exe` on the PATH) and Python 3.11.

```powershell
# 1. Shaders
cmake -S sr/vulkan -B build/vkw -G "Visual Studio 17 2022" -A x64
cmake --build build/vkw --config Release
cmake -S fg/vulkan -B build/fgvk -G "Visual Studio 17 2022" -A x64
cmake --build build/fgvk --config Release

# 2. Driver and launcher
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release

# 3. The package (dist/amplified_frames_app/)
python -m venv .venv
.\.venv\Scripts\pip install -r gui\requirements.txt
.\.venv\Scripts\python .\tools\build_gui_dist.py
```

Checks without a headset:

```powershell
.\build\Release\af_interop_test.exe 60                                      # D3D11 / D3D12 hand-over
.\build\Release\af_interop_test.exe --fgsrlive spire_1_7 vass_1_3_tanfxaa 1920 1920 2712 2712  # frame generation and upscaling
.\build\Release\af_srio_bench.exe --sr vass_1_3_tanfxaa --edge-load --sec 10  # upscaling
.\.venv\Scripts\python .\gui\af_app.pyw --selftest
```

## Development

This repository is an export of the parts needed to run the software, taken from a private development repository. It does not contain the training code or the experiment records. Pull requests are merged on the development side and appear here with the next export.

## License

The code is under the [MIT License](LICENSE). The model weights (`models/`) are separate, under [FSL-1.1-MIT](models/LICENSE.md): free to use except in a competing commercial product or service, and each version also becomes available under MIT two years after its release ([details](models/README.md)). The license texts are what counts. Third-party work is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The idea of moving the HMD pose slightly to gather more samples for upscaling comes from [DLSSVRCHAT](https://github.com/patinbsb/DLSSVRCHAT) (none of its code is used).

This is unofficial software, not affiliated with the owners of Virtual Desktop, SteamVR or VRChat.
