"""Assemble the self-contained Amplified Frames GUI distribution folder.

Usage:
    .\.venv\Scripts\python.exe .\tools\build_gui_dist.py
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "amplified_frames_app"
CACHE_DIR = ROOT / "build" / "_cache"

PY_VER = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
PY_SHORT = f"{sys.version_info.major}{sys.version_info.minor}"
EMBED_URL = f"https://www.python.org/ftp/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip"
EMBED_ZIP = CACHE_DIR / f"python-{PY_VER}-embed-amd64.zip"

SITE_PACKAGES_NEEDED = [
    "customtkinter",
    "darkdetect",
    "packaging",
    "openvr",
]

DEFAULT_MODELS = [
    "fg/spire_1_7.json",
    "fg/spire_1_7.bin",
    "sr/vass_1_3_tanfxaa/meta.json",
    "sr/vass_1_3_tanfxaa/model.kvk",
]
SDK_LICENSES = Path(r"C:\Program Files (x86)\Windows Kits\10\Licenses\10.0.26100.0")


# The shaders have their own builds; the driver's build only copies what is there (2027-01-03: a package without the
# shader the new driver needs, and no error anywhere). Build folder, folder in the driver, sources.
SHADERS = [
    ("fgvk", "fg_vk_spv", ["engine/core/native_fg_shaders.h", "fg/vulkan/gen_fg_vk_spv.py"]),
    ("vkw", "kern_vk_spv", ["sr/vulkan/kern_vk.hlsl"]),
]


def check_shaders(driver: Path):
    for build, name, sources in SHADERS:
        def files(d: Path) -> dict:
            return {p.relative_to(d).as_posix(): p for p in d.rglob("*.spv")}

        built, packed = files(ROOT / "build" / build / "spv"), files(driver / "bin" / "win64" / name)
        newest = max((p.stat().st_mtime for p in built.values()), default=0)
        if newest < max((ROOT / s).stat().st_mtime for s in sources):
            raise SystemExit(f"Shaders older than their source: cmake --build build/{build} --config Release")
        if any(k not in packed or p.read_bytes() != packed[k].read_bytes() for k, p in built.items()):
            raise SystemExit(f"{name} in {driver} is not what build/{build} made: "
                             "delete build/Release/driver_amplified_frames.dll and build amplified_driver again")


def copy_licenses(py_dir: Path):
    """licenses/: the Python packages, Tcl/Tk and the Windows SDK (dxcompiler.dll, dxil.dll), plus our own notices."""
    out = DIST / "licenses"
    out.mkdir(parents=True, exist_ok=True)
    for pkg in SITE_PACKAGES_NEEDED:
        infos = list((ROOT / ".venv" / "Lib" / "site-packages").glob(f"{pkg}-*.dist-info"))
        texts = [p for d in infos for p in d.rglob("LICENSE*") if p.is_file()]
        if not texts:
            raise FileNotFoundError(f"No license text for {pkg}")
        for p in texts:
            shutil.copy2(p, out / f"{pkg}-{p.name}.txt")
    shutil.copy2(Path(sys.base_prefix) / "tcl" / "tk8.6" / "license.terms", out / "TclTk.txt")
    for name in ("sdk_license.rtf", "sdk_third_party_notices.rtf"):
        shutil.copy2(SDK_LICENSES / name, out / f"Windows-{name}")
    # the public repository has these at its root, the development one in public_release/
    base = ROOT if (ROOT / "THIRD_PARTY_NOTICES.md").exists() else ROOT / "public_release"
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", "DATASETS.md", "ATTRIBUTION_UGC.txt"):
        shutil.copy2(base / name, DIST / name)
    for p in (base / "licenses").iterdir():
        shutil.copy2(p, out / p.name)
    for name in ("README.md", "LICENSE.md"):
        shutil.copy2(base / (f"models/{name}" if base == ROOT else f"models_{name}"), DIST / "models" / name)


def ensure_embed_zip() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not EMBED_ZIP.exists():
        print(f"Downloading {EMBED_URL} ...")
        urllib.request.urlretrieve(EMBED_URL, EMBED_ZIP)
    return EMBED_ZIP


def copy_tree_clean(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main():
    launcher = ROOT / "build" / "Release" / "AmplifiedFrames.exe"
    if not launcher.exists():
        raise FileNotFoundError(
            f"Launcher not built yet: {launcher}\n"
            "Run: cmake --build build --config Release --target AmplifiedFrames"
        )

    if (ROOT / "dist" / "driver_amplified_frames").exists():
        check_shaders(ROOT / "dist" / "driver_amplified_frames")
    DIST.mkdir(parents=True, exist_ok=True)
    dst_exe = DIST / "AmplifiedFrames.exe"
    try:
        shutil.copy2(launcher, dst_exe)
    except PermissionError:
        if not dst_exe.exists():
            raise
        print(f"Note: {dst_exe.name} is currently running; skipped exe overwrite.")

    # 1. Embeddable Python (repair/populate if any core runtime or package is missing, or --clean)
    py_dir = DIST / "python"
    clean_py = "--clean" in sys.argv
    if clean_py and py_dir.exists():
        shutil.rmtree(py_dir)

    ready_marker = py_dir / "Lib" / "site-packages" / "customtkinter"
    if not ready_marker.exists() or not (py_dir / f"python{PY_SHORT}._pth").exists():
        py_dir.mkdir(parents=True, exist_ok=True)
        if not (py_dir / "pythonw.exe").exists():
            with zipfile.ZipFile(ensure_embed_zip(), "r") as zf:
                zf.extractall(py_dir)

        # 2. Copy tkinter runtime from base Python installation
        base_py = Path(sys.base_prefix)
        dlls_dir = base_py / "DLLs"
        for name in ("_tkinter.pyd", "tcl86t.dll", "tk86t.dll", "zlib1.dll"):
            p = dlls_dir / name
            if p.exists() and not (py_dir / name).exists():
                shutil.copy2(p, py_dir / name)

        lib_dir = py_dir / "Lib"
        lib_dir.mkdir(exist_ok=True)
        shutil.copytree(base_py / "Lib" / "tkinter", lib_dir / "tkinter", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(base_py / "tcl" / "tcl8.6", py_dir / "tcl" / "tcl8.6", dirs_exist_ok=True)
        shutil.copytree(base_py / "tcl" / "tk8.6", py_dir / "tcl" / "tk8.6", dirs_exist_ok=True)

        # 3. Copy required site-packages from .venv
        venv_sp = ROOT / ".venv" / "Lib" / "site-packages"
        dst_sp = lib_dir / "site-packages"
        dst_sp.mkdir(parents=True, exist_ok=True)
        for pkg in SITE_PACKAGES_NEEDED:
            src_pkg = venv_sp / pkg
            if not src_pkg.exists():
                raise FileNotFoundError(f"Missing package in .venv: {src_pkg}")
            if not (dst_sp / pkg).exists():
                shutil.copytree(src_pkg, dst_sp / pkg, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        # 4. Configure pythonXY._pth
        pth_file = py_dir / f"python{PY_SHORT}._pth"
        pth_file.write_text(
            f"python{PY_SHORT}.zip\n.\nLib\nLib\\site-packages\nimport site\n",
            encoding="utf-8",
        )

    # 5. Copy GUI script, logo assets, and optional D3D11 HUD helper DLL
    gui_dst = DIST / "gui"
    gui_dst.mkdir(parents=True, exist_ok=True)
    for name in ("af_app.pyw", "bug_report.py", "i18n.py"):
        shutil.copy2(ROOT / "gui" / name, gui_dst / name)
    assets_src = ROOT / "gui" / "assets"
    if assets_src.exists():
        copy_tree_clean(assets_src, gui_dst / "assets")
    hud_dll = ROOT / "build" / "Release" / "af_hud_tex.dll"
    if hud_dll.exists():
        shutil.copy2(hud_dll, gui_dst / "af_hud_tex.dll")

    # 6. Copy built SteamVR proxy driver if present
    drv_src = ROOT / "dist" / "driver_amplified_frames"
    if drv_src.exists():
        copy_tree_clean(drv_src, DIST / "driver_amplified_frames")

    # 7. Default models: the driver looks for models/ in its parent folders
    for rel in DEFAULT_MODELS:
        src = ROOT / "models" / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing model: {src}")
        dst = DIST / "models" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # 8. License texts
    copy_licenses(py_dir)

    print(f"Bundle ready: {DIST}")


if __name__ == "__main__":
    main()
