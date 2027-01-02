r"""Amplified Frames - settings, telemetry and logs for the SteamVR proxy driver (CustomTkinter).

Launch (with venv):
    .\.venv\Scripts\pythonw.exe .\gui\af_app.pyw
Console checks:
    .\.venv\Scripts\python.exe .\gui\af_app.pyw --selftest
    .\.venv\Scripts\python.exe .\gui\af_app.pyw --screenshot <out_dir>
Packaged by tools/build_gui_dist.py (dist/amplified_frames_app, started by AmplifiedFrames.exe).
"""
from __future__ import annotations

import base64
import colorsys
import contextlib
import ctypes
from ctypes import wintypes
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import zlib
from pathlib import Path

import customtkinter as ctk
from tkinter import messagebox

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the packaged Python does not add the script's folder
import bug_report
import i18n
from i18n import N_, tr

APP_VERSION = "0.1.0-pre7-1"  # the next release; shown in bug reports

# ---------------------------------------------------------------------------
# Paths & IPC constants (shared with the driver, driver/af_ipc.cpp)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
# The proxy driver next to the app (packaged) or in dist/ (repo checkout)
_DIST_CANDIDATES = [
    ROOT / "driver_amplified_frames",
    ROOT / "dist" / "driver_amplified_frames",
]
PROXY_DRIVER_DIR = next((p for p in _DIST_CANDIDATES if p.exists()), _DIST_CANDIDATES[1])
REAL_VD_DRIVER_DIR = Path(r"C:\Program Files\Virtual Desktop Streamer\OpenVRDriver")

LOCAL_APPDATA = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
OPENVR_PATHS = LOCAL_APPDATA / "openvr" / "openvrpaths.vrpath"
OPENVR_PATHS_BACKUP = LOCAL_APPDATA / "openvr" / "openvrpaths.vrpath.af_backup"
AF_DIR = LOCAL_APPDATA / "AmplifiedFrames"
CONFIG_PATH = AF_DIR / "config.json"
GPU_CHECK_PATH = AF_DIR / "gpu_check.json"  # written by af_gpu_check.exe, read by the driver

PIPES = {
    "vrcompositor": r"\\.\pipe\AmplifiedFrames_vrcompositor",
    "vrserver": r"\\.\pipe\AmplifiedFrames_vrserver",
}

APP_KEY = "amplified.frames.app"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_PATH = ASSETS_DIR / "af_logo.ico"
LAUNCHER_EXE = ROOT / "AmplifiedFrames.exe"
DRIVER_DISABLED_TEXT = N_("SteamVR proxy driver is currently disabled.")
VRMANIFEST_PATH = (ROOT / "appmanifest.vrmanifest") if LAUNCHER_EXE.exists() else (AF_DIR / "amplified_frames.vrmanifest")

# ---------------------------------------------------------------------------
# Models & settings
# ---------------------------------------------------------------------------
FG_MODEL_LABELS = {"SPIRE 1.7": "spire_1_7", "SPIRE 1.6": "spire_1_6"}  # 1.7 (2026-12-27): Vulkan FG only
FG_MODEL_FROM_ID = {v: k for k, v in FG_MODEL_LABELS.items()}
SR_MODEL_LABELS = {"VASS 1.3": "vass_1_3_tanfxaa", "VASS 1.2": "vass_1_1_tanfxaa"}
SR_MODEL_FROM_ID = {v: k for k, v in SR_MODEL_LABELS.items()}
DEFAULT_FG_MODEL = "spire_1_7"
DEFAULT_SR_MODEL = "vass_1_3_tanfxaa"


def installed_models(labels: dict[str, str], subdir: str, probe: str) -> list[str]:
    """Labels whose files are under models/ (the public package ships the default models only); all of them if none is
    found, so the menu is never empty."""
    found = [k for k, v in labels.items() if (ROOT / "models" / subdir / probe.format(v)).exists()]
    return found or list(labels)


# ---------------------------------------------------------------------------
# GPU check (driver/af_gpu_check.h): what works on this GPU; the matrix path only when SrVerifyDialog found no problem
# ---------------------------------------------------------------------------
def gpu_check_command(cfg: dict) -> list[str]:
    """af_gpu_check.exe with its files; [] when something is missing."""
    exe = PROXY_DRIVER_DIR / "bin" / "win64" / "af_gpu_check.exe"
    names = [str(cfg.get("sr_model", DEFAULT_SR_MODEL)), *SR_MODEL_LABELS.values()]
    models = [m for m in (ROOT / "models" / "sr" / n / "model.kvk" for n in dict.fromkeys(names)) if m.is_file()]
    if not exe.is_file() or not models:
        return []
    cmd = [str(exe), "--spv", str(exe.parent / "kern_vk_spv")]
    for m in models:
        cmd += ["--model", str(m)]
    return cmd


GPU_CHECK_MISSING = "af_gpu_check.exe or the SR models are missing"
MATRIX_DUE = ": matrix path to be verified"  # af_gpu_check: first start, or another GPU, graphics driver or SR version


def run_gpu_check(cfg: dict, force: bool = False) -> tuple[int, str]:
    """The check at each start (blocking; it returns at once when the stored result still fits this GPU, graphics driver
    and shaders). Returns (exit code, output); 0 = gpu_check.json is up to date, 3 = another check is running."""
    cmd = gpu_check_command(cfg)
    if not cmd:
        return 1, GPU_CHECK_MISSING
    if force:
        cmd.append("--force")
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)
    return p.returncode, p.stdout.decode("utf-8", errors="replace").strip()


class MatrixCheck:
    """Verifies the matrix path (af_gpu_check --matrix) on its own thread. progress(0..1) and done(exit code, output) are
    called from that thread; nothing is called after cancel(), which also ends the check."""

    def __init__(self, cfg: dict, progress, done):
        self._cmd, self._progress, self._done = gpu_check_command(cfg), progress, done
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._cancelled = False
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self):
        with self._lock:
            self._cancelled = True
            if self._proc and self._proc.poll() is None:
                self._proc.kill()  # its children end with it

    def _run(self):
        code, out = 1, [GPU_CHECK_MISSING]
        end = time.time() + 60
        while self._cmd and not self._cancelled:
            out = []
            try:
                with self._lock:
                    if self._cancelled:
                        return
                    self._proc = subprocess.Popen(
                        [*self._cmd, "--matrix"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
                for line in self._proc.stdout:
                    if line.startswith("PROGRESS "):
                        if not self._cancelled:
                            self._progress(float(line.split()[1]))
                    else:
                        out.append(line.rstrip())
                code = self._proc.wait()
            except (OSError, ValueError) as e:
                code, out = 1, [str(e)]
            if code != 3 or time.time() > end:
                break
            time.sleep(0.5)  # the check of the app's start is still running
        if not self._cancelled:
            self._done(code, "\n".join(out))


def load_gpu_check() -> list[dict]:
    try:
        gpus = json.loads(GPU_CHECK_PATH.read_text(encoding="utf-8"))["gpus"]
        return [g for g in gpus if isinstance(g, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


GPU_REASONS = (  # driver/af_gpu_check.cpp; other reasons name Vulkan features and stay as they are
    N_("no answer in time"), N_("the check did not finish"))
MATRIX_STATES = {  # gpu_check.json "matrix"
    "": N_("not verified"), "ok": N_("verified"), "slow": N_("not faster than compatibility mode"),
    "wrong": N_("gave wrong results"), "failed": N_("the check failed"), "unsupported": N_("not supported")}


def english(text: str, **values) -> str:
    return text.format(**values) if values else text


def describe_gpu(g: dict, tr=english) -> str:
    """Four lines: name, SR, FG, matrix path. In English and with details for the bug report; the Options page passes i18n.tr."""
    if g.get("sr") == "compat":
        txt = tr("SR: available")
    else:
        txt = tr("SR: not available ({why})", why=tr(str(g.get("reason", ""))))
    fg = tr("FG: available") if g.get("fg") else tr("FG: not available ({why})", why=g.get("fg_reason", ""))
    state = MATRIX_STATES.get(g.get("matrix", ""), "not verified")
    if g.get("matrix_reason") == "the check did not finish":  # cancelled, or this app was closed
        state = "the check did not finish"
    matrix = tr("Matrix path: {state}", state=tr(state))
    if tr is english and g.get("matrix_reason") not in (None, "", state):
        matrix += f" ({g['matrix_reason']})"
    return f"{g.get('name', 'GPU')}\n{txt}\n{fg}\n{matrix}"


# NVIDIA's Release 615 drivers get the matrix path wrong (616.92 and 617.42 did, on 3060 Ti and 4090; fine from this one on)
NVIDIA_GOOD_DRIVER = "621.47"


def old_nvidia_driver(gpus: list[dict]) -> str:
    """The driver version of the first of these GPUs that has an NVIDIA driver older than NVIDIA_GOOD_DRIVER, else ""."""
    versions = [bug_report.nvidia_driver(str(g.get("name", ""))) for g in gpus]
    return next((v for v in versions if v and float(v) < float(NVIDIA_GOOD_DRIVER)), "")


SR_PATH_LABELS = {"compatibility": "compat", "matrix": "matrix"}
SR_PATH_FROM_ID = {v: k for k, v in SR_PATH_LABELS.items()}

SR_SCALE_PRESETS = ["100%", "75%", "50%", "25%"]
DEFAULT_SR_INPUT_SCALE = 1.0
DEFAULT_SR_RCAS = 0.15

# Keys of past driver experiments (removed 2026-12-26 / 28): dropped from config.json on load.
OBSOLETE_CONFIG_KEYS = (
    "fg_repeat_probe", "fg_single_probe", "fg_present2_comp_sync", "fg_pose_offset_test", "fg_pose_offset_px",
    "fg_own_sync", "fg_timing_fix", "jitter_comp_mode", "jitter_mode", "fg_pacing",
    "sr_jitter_enabled",  # 2026-12-31: always on with SR
)


def parse_render_scale_pct(raw: str) -> float | None:
    """'75%' / '75' -> 0.75 (25 .. 100 %, whole percent); None if not a valid scale."""
    s = raw.strip().rstrip("%").strip()
    if not s:
        return None
    try:
        pct = float(s)
    except ValueError:
        return None
    if 25.0 <= pct <= 100.0:
        return round(pct) / 100.0
    return None


def scale_label(scale: float) -> str:
    return f"{int(round(scale * 100))}%"


# ---------------------------------------------------------------------------
# Two-tone soft light palette (low glare, high contrast, configurable accent)
# ---------------------------------------------------------------------------
DEFAULT_ACCENT_HEX = "#EDAF38"

PALETTE_SWATCHES = [
    "#EDAF38",  # Default Amber
    "#0369A1",  # Deep Sky
    "#0EA5E9",  # Sky Blue
    "#0891B2",  # Cyan
    "#0F766E",  # Teal
    "#15803D",  # Sage Green
    "#1D4ED8",  # Cobalt
    "#4338CA",  # Indigo
    "#7E22CE",  # Violet
    "#BE123C",  # Crimson
    "#475569",  # Slate
    "#1F2937",  # Charcoal
]


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int] | None:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def derive_accent_colors(hex_str: str) -> dict[str, str]:
    r, g, b = _hex_to_rgb(hex_str) or _hex_to_rgb(DEFAULT_ACCENT_HEX)
    base = _rgb_to_hex(r, g, b)
    hover = _rgb_to_hex(int(r * 0.82), int(g * 0.82), int(b * 0.82))
    lum = 0.299 * r + 0.587 * g + 0.114 * b  # auto-contrast text on solid accent buttons
    return {
        "accent": base,
        "accent_hover": hover,
        "accent_text": "#111827" if lum > 155 else "#FFFFFF",
    }


PALETTE = {
    "bg_sidebar": "#CFD5DE",      # Tone 1: muted cool slate (sidebar)
    "bg_canvas": "#DDE2E8",       # soft low-glare backdrop
    "bg_card": "#ECEFF4",         # Tone 2: off-white card (no pure #FFFFFF glare)
    "bg_card_hover": "#C3CAD5",
    "bg_input": "#E1E5EC",
    "border": "#AEB7C4",
    "text_primary": "#111827",    # high-contrast dark ink
    "text_secondary": "#374151",
    "text_muted": "#4B5563",
    **derive_accent_colors(DEFAULT_ACCENT_HEX),
    "status_off": "#8A94A3",
    "status_warn": "#B45309",
    "danger_bg": "#F3DCDC",
    "danger_fg": "#991B1B",
}


def _render_logo_png_b64(size: int, accent_hex: str, ss: int = 4) -> str:
    """Render the Amplified Frames chamfered AF mark as a base64 RGBA PNG (no Pillow required)."""
    accent_rgb = _hex_to_rgb(accent_hex) or _hex_to_rgb(DEFAULT_ACCENT_HEX)
    slope = 124.0 / 256.0
    m, c, r = 24.0, 62.0, 488.0
    badge = [(m + c, m), (r - c, m), (r, m + c), (r, r - c), (r - c, r), (m + c, r), (m, r - c), (m, m + c)]
    ax, y_top, y_bot = 208.0, 128.0, 384.0
    x_l_out, x_r_out, x_l_in_bot, x_r_in_bot = 84.0, 332.0, 134.0, 282.0
    y_in_apex = y_bot - (ax - x_l_in_bot) / slope
    cb_bot, cb_top, cb_gap = 346.0, 302.0, 22.0
    x_cb_r_bot = x_r_in_bot - (y_bot - cb_bot) * slope
    x_cb_r_top = x_r_in_bot - (y_bot - cb_top) * slope
    x_cb_l_bot = x_l_in_bot + (y_bot - cb_bot) * slope + cb_gap
    x_cb_l_top = x_cb_l_bot + (cb_bot - cb_top) * slope
    poly_a = [
        (ax, y_top), (x_r_out, y_bot), (x_r_in_bot, y_bot),
        (x_cb_r_bot, cb_bot), (x_cb_l_bot, cb_bot), (x_cb_l_top, cb_top), (x_cb_r_top, cb_top),
        (ax, y_in_apex), (x_l_in_bot, y_bot), (x_l_out, y_bot),
    ]
    gap = 28.0
    poly_f1 = [
        (ax + gap, 128.0), (428.0, 128.0),
        (428.0, 176.0), (ax + 48.0 * slope + gap, 176.0),
    ]
    poly_f2 = [
        (ax + 88.0 * slope + gap, 216.0), (398.0, 216.0),
        (398.0, 264.0), (ax + 136.0 * slope + gap, 264.0),
    ]
    scale = 512.0 / size
    layers = [
        ([(x / scale, y / scale) for x, y in pts], col)
        for pts, col in (
            (badge, (17, 24, 39)),
            (poly_a, (236, 239, 244)),
            (poly_f1, accent_rgb),
            (poly_f2, (236, 239, 244)),
        )
    ]
    inv_ss = 1.0 / ss
    inv_ss2 = 1.0 / (ss * ss)
    raw = bytearray()
    for py in range(size):
        raw.append(0)
        row_r = [0.0] * size
        row_g = [0.0] * size
        row_b = [0.0] * size
        row_a = [0.0] * size
        for sy in range(ss):
            y = py + (sy + 0.5) * inv_ss
            sub_r = [0.0] * (size * ss)
            sub_g = [0.0] * (size * ss)
            sub_b = [0.0] * (size * ss)
            sub_a = [0.0] * (size * ss)
            for pts, (cr, cg, cb) in layers:
                xs: list[float] = []
                n = len(pts)
                for i in range(n):
                    x1, y1 = pts[i]
                    x2, y2 = pts[(i + 1) % n]
                    if (y1 <= y < y2) or (y2 <= y < y1):
                        xs.append(x1 + (y - y1) / (y2 - y1) * (x2 - x1))
                xs.sort()
                for i in range(0, len(xs) - 1, 2):
                    i0 = max(0, int(xs[i] * ss + 0.5))
                    i1 = min(size * ss, int(xs[i + 1] * ss + 0.5))
                    for idx in range(i0, i1):
                        sub_r[idx], sub_g[idx], sub_b[idx], sub_a[idx] = cr, cg, cb, 1.0
            for px in range(size):
                base = px * ss
                sr = sg = sb = sa = 0.0
                for k in range(ss):
                    a = sub_a[base + k]
                    if a:
                        sr += sub_r[base + k]
                        sg += sub_g[base + k]
                        sb += sub_b[base + k]
                        sa += a
                row_r[px] += sr
                row_g[px] += sg
                row_b[px] += sb
                row_a[px] += sa
        for px in range(size):
            a_sum = row_a[px]
            if a_sum > 0.0:
                raw.extend((
                    min(255, int(row_r[px] / a_sum + 0.5)),
                    min(255, int(row_g[px] / a_sum + 0.5)),
                    min(255, int(row_b[px] / a_sum + 0.5)),
                    min(255, int(a_sum * inv_ss2 * 255.0 + 0.5)),
                ))
            else:
                raw.extend((0, 0, 0, 0))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), level=6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def font(size: int, weight: str = "normal", family: str = "") -> ctk.CTkFont:
    """family "": the font of the UI's language."""
    return ctk.CTkFont(family=family or i18n.ui_font(), size=size, weight=weight)


class HSVColorPicker(ctk.CTkFrame):
    """Embedded 2D saturation/value plane + hue bar picker (no external deps)."""

    def __init__(self, parent, initial_hex: str, on_change, on_commit, sv_w: int = 180, sv_h: int = 128):
        super().__init__(parent, fg_color="transparent")
        self.sv_w = sv_w
        self.sv_h = sv_h
        self.hue_w = 22
        self.on_change = on_change
        self.on_commit = on_commit

        self.h = 0.56
        self.s = 0.98
        self.v = 0.63
        self._set_hsv_from_hex(initial_hex)

        # Left: 2D SV canvas
        self.sv_canvas = tk.Canvas(
            self, width=sv_w, height=sv_h, highlightthickness=1, highlightbackground=PALETTE["border"], bd=0,
            cursor="crosshair",
        )
        self.sv_canvas.grid(row=0, column=0, padx=(0, 10))
        self._sv_img = tk.PhotoImage(width=sv_w, height=sv_h)
        self.sv_canvas.create_image(0, 0, anchor="nw", image=self._sv_img)
        self._sv_cursor_outer = self.sv_canvas.create_oval(0, 0, 10, 10, outline="#111827", width=2)
        self._sv_cursor_inner = self.sv_canvas.create_oval(0, 0, 8, 8, outline="#FFFFFF", width=2)

        # Right: hue bar canvas
        self.hue_canvas = tk.Canvas(
            self, width=self.hue_w, height=sv_h, highlightthickness=1, highlightbackground=PALETTE["border"], bd=0,
            cursor="sb_v_double_arrow",
        )
        self.hue_canvas.grid(row=0, column=1)
        self._hue_img = tk.PhotoImage(width=self.hue_w, height=sv_h)
        self.hue_canvas.create_image(0, 0, anchor="nw", image=self._hue_img)
        self._hue_bar_line = self.hue_canvas.create_rectangle(0, 0, self.hue_w, 3, outline="#111827", fill="#FFFFFF", width=1)

        self._render_hue_bar()
        self._render_sv_plane()
        self._update_cursors()

        for canvas, drag in ((self.sv_canvas, self._on_sv_drag), (self.hue_canvas, self._on_hue_drag)):
            canvas.bind("<Button-1>", drag)
            canvas.bind("<B1-Motion>", drag)
            canvas.bind("<ButtonRelease-1>", self._on_release)

    def _set_hsv_from_hex(self, hex_str: str):
        rgb = _hex_to_rgb(hex_str)
        if rgb:
            h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
            if s > 0.001:
                self.h = h
            self.s = s
            self.v = v

    def set_hex(self, hex_str: str):
        self._set_hsv_from_hex(hex_str)
        self._render_sv_plane()
        self._update_cursors()

    def current_hex(self) -> str:
        r, g, b = colorsys.hsv_to_rgb(self.h, self.s, self.v)
        return _rgb_to_hex(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

    def _render_hue_bar(self):
        rows = []
        for y in range(self.sv_h):
            r, g, b = colorsys.hsv_to_rgb(y / max(1, self.sv_h - 1), 1.0, 1.0)
            c = _rgb_to_hex(int(r * 255), int(g * 255), int(b * 255))
            rows.append("{" + " ".join([c] * self.hue_w) + "}")
        self._hue_img.put(" ".join(rows))

    def _render_sv_plane(self):
        hr, hg, hb = colorsys.hsv_to_rgb(self.h, 1.0, 1.0)
        w, h = self.sv_w, self.sv_h
        inv_w = 1.0 / max(1, w - 1)
        inv_h = 1.0 / max(1, h - 1)
        rows = []
        for y in range(h):
            v255 = (1.0 - y * inv_h) * 255.0
            row_colors = []
            for x in range(w):
                sat = x * inv_w
                one_m_s = 1.0 - sat
                r = int((one_m_s + sat * hr) * v255)
                g = int((one_m_s + sat * hg) * v255)
                b = int((one_m_s + sat * hb) * v255)
                row_colors.append(f"#{r:02x}{g:02x}{b:02x}")
            rows.append("{" + " ".join(row_colors) + "}")
        self._sv_img.put(" ".join(rows))

    def _update_cursors(self):
        cx = int(self.s * (self.sv_w - 1))
        cy = int((1.0 - self.v) * (self.sv_h - 1))
        self.sv_canvas.coords(self._sv_cursor_outer, cx - 6, cy - 6, cx + 6, cy + 6)
        self.sv_canvas.coords(self._sv_cursor_inner, cx - 5, cy - 5, cx + 5, cy + 5)
        hy = int(self.h * (self.sv_h - 1))
        self.hue_canvas.coords(self._hue_bar_line, 0, hy - 2, self.hue_w, hy + 2)

    def _on_sv_drag(self, event):
        x = max(0, min(self.sv_w - 1, event.x))
        y = max(0, min(self.sv_h - 1, event.y))
        self.s = x / max(1, self.sv_w - 1)
        self.v = 1.0 - (y / max(1, self.sv_h - 1))
        self._update_cursors()
        self.on_change(self.current_hex())

    def _on_hue_drag(self, event):
        y = max(0, min(self.sv_h - 1, event.y))
        self.h = y / max(1, self.sv_h - 1)
        self._render_sv_plane()
        self._update_cursors()
        self.on_change(self.current_hex())

    def _on_release(self, _event):
        self.on_commit(self.current_hex())


class PowerToggleButton(ctk.CTkFrame):
    """Clickable power-icon toggle (green = ON, gray = OFF, ignores the accent color)."""

    COLOR_ON = "#16A34A"
    COLOR_ON_HOVER = "#15803D"
    COLOR_OFF = "#8A94A3"
    COLOR_OFF_HOVER = "#6B7280"

    def __init__(self, parent, text: str, variable: ctk.BooleanVar, command):
        super().__init__(parent, fg_color="transparent")
        self.variable = variable
        self.command = command
        self._hover = False

        self.canvas = tk.Canvas(self, width=32, height=32, bg=PALETTE["bg_card"], highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(side="left", padx=(0, 10))
        self.lbl = ctk.CTkLabel(self, text=text, font=font(17, "bold"), text_color=PALETTE["text_primary"], cursor="hand2")
        self.lbl.pack(side="left")

        for w in (self.canvas, self.lbl):
            w.bind("<Button-1>", self._toggle)
            w.bind("<Enter>", lambda _e: self._set_hover(True))
            w.bind("<Leave>", lambda _e: self._set_hover(False))

        self.variable.trace_add("write", lambda *_: self.redraw())
        self.redraw()

    def _toggle(self, _event=None):
        self.variable.set(not bool(self.variable.get()))
        if self.command:
            self.command()

    def _set_hover(self, hover: bool):
        self._hover = hover
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.variable.get():
            fill = self.COLOR_ON_HOVER if self._hover else self.COLOR_ON
        else:
            fill = self.COLOR_OFF_HOVER if self._hover else self.COLOR_OFF
        c.create_oval(2, 2, 30, 30, fill=fill, outline="")  # circular badge
        # power symbol: open arc + top vertical stem
        c.create_arc(9, 9, 23, 23, start=125, extent=290, style="arc", outline="#FFFFFF", width=2.4)
        c.create_line(16, 7, 16, 15, fill="#FFFFFF", width=2.4, capstyle="round")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def norm_path_str(p: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def load_config() -> dict:
    """config.json shared with the driver. Keys the GUI does not show (vk_queue, net_size, verbose_log, ...) are kept
    as they are and sent along; the driver has its own defaults for them."""
    cfg = {
        "enabled": True,
        "mode": "fg",
        "fg_model": DEFAULT_FG_MODEL,
        "fg_backend": "auto",
        "fg_policy": "aggressive",
        "fg_off_dashboard": False,
        "sr_enabled": True,
        "sr_model": DEFAULT_SR_MODEL,
        "sr_path": "compat",
        "sr_input_scale": DEFAULT_SR_INPUT_SCALE,
        "sr_rcas": DEFAULT_SR_RCAS,
        "jitter_px": 1.0,  # what the GUI writes for SR on
        "ui_accent": DEFAULT_ACCENT_HEX,
        "ui_language": "auto",  # i18n.LANGUAGES
        "autolaunch_steamvr": True,
        "exit_with_steamvr": True,
        "hud_overlay_enabled": False,
    }
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    for k in OBSOLETE_CONFIG_KEYS:
        cfg.pop(k, None)
    # no longer choices (2026-12-31): an old value could not be changed back
    cfg["fg_backend"] = "auto"
    if cfg.get("sr_path") != "matrix":
        cfg["sr_path"] = "compat"  # "auto" until 2026-12-31
    cfg["fg_off_dashboard"] = False  # the compositor's own picture, shown with the dashboard, gets no FG anyway
    return cfg


def save_config(cfg: dict):
    AF_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)


# ---------------------------------------------------------------------------
# SteamVR integration (auto-launch manifest, render scale, driver registration)
# ---------------------------------------------------------------------------
def get_launcher_binary_and_args() -> tuple[str, str]:
    if LAUNCHER_EXE.exists():
        # a relative path works when the manifest sits right next to AmplifiedFrames.exe
        if VRMANIFEST_PATH.parent == LAUNCHER_EXE.parent:
            return LAUNCHER_EXE.name, "--autolaunched"
        return str(LAUNCHER_EXE), "--autolaunched"
    return sys.executable, f'"{Path(__file__).resolve()}" --autolaunched'


def write_vrmanifest() -> Path:
    AF_DIR.mkdir(parents=True, exist_ok=True)
    binary, args = get_launcher_binary_and_args()
    manifest = {
        "source": "builtin",
        "applications": [
            {
                "app_key": APP_KEY,
                "launch_type": "binary",
                "binary_path_windows": binary,
                "arguments": args,
                "is_dashboard_overlay": True,
                "strings": {
                    "en_us": {
                        "name": "Amplified Frames",
                        "description": "Frame Generation and Super Resolution for SteamVR",
                    }
                },
            }
        ],
    }
    VRMANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return VRMANIFEST_PATH


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


# set up once: several threads look for processes at the same time
_TH32 = ctypes.WinDLL("kernel32")
_TH32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_TH32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_TH32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_TH32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_TH32.CloseHandle.argtypes = [wintypes.HANDLE]


def _is_process_running(exe_name: str) -> bool:
    """Return True if a Windows process matching exe_name (case-insensitive) is currently running."""
    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    k32 = _TH32
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return False
    target = exe_name.lower()
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if not k32.Process32FirstW(snap, ctypes.byref(pe)):
            return False
        while True:
            if pe.szExeFile.lower() == target:
                return True
            if not k32.Process32NextW(snap, ctypes.byref(pe)):
                return False
    finally:
        k32.CloseHandle(snap)


def _is_steamvr_running() -> bool:
    """True only when SteamVR itself (both vrserver and vrmonitor) is actively running."""
    return _is_process_running("vrserver.exe") and _is_process_running("vrmonitor.exe")


def _with_openvr(fn) -> tuple[bool, str]:
    """Runs fn(openvr) inside a Utility session (or the session this process already has), never auto-launching SteamVR."""
    if not _is_steamvr_running():
        return False, "SteamVR not running"
    try:
        import openvr
    except Exception as e:
        return False, f"openvr unavailable: {e}"
    we_inited = False
    try:
        try:
            openvr.VRSettings()
        except Exception:
            openvr.init(openvr.VRApplication_Utility)
            we_inited = True
        return fn(openvr)
    except Exception as e:
        return False, str(e)
    finally:
        if we_inited:
            try:
                openvr.shutdown()
            except Exception:
                pass


def sync_steamvr_autolaunch(enable: bool) -> tuple[bool, str]:
    """Registers the .vrmanifest and sets auto-launch (needs SteamVR running)."""
    manifest_path = write_vrmanifest()

    def run(openvr) -> tuple[bool, str]:
        apps = openvr.VRApplications()
        err = apps.addApplicationManifest(str(manifest_path), False)
        if err not in (None, openvr.VRApplicationError_None):
            return False, f"addApplicationManifest err={err}"
        err = apps.setApplicationAutoLaunch(APP_KEY, bool(enable))
        if err not in (None, openvr.VRApplicationError_None):
            return False, f"setApplicationAutoLaunch err={err}"
        return True, N_("Auto-launch enabled") if enable else N_("Auto-launch disabled")

    return _with_openvr(run)


def sync_steamvr_supersample(apply_scale: bool, scale: float, cfg: dict) -> tuple[bool, str]:
    """Render Scale -> SteamVR's steamvr.supersampleScale while the app runs; the original value is kept in
    cfg["saved_steamvr_supersample"] and restored on exit."""

    def run(openvr) -> tuple[bool, str]:
        settings = openvr.VRSettings()
        sec = openvr.k_pch_SteamVR_Section
        key = openvr.k_pch_SteamVR_SupersampleScale_Float
        if apply_scale:
            if "saved_steamvr_supersample" not in cfg:
                try:
                    orig = float(settings.getFloat(sec, key))
                except Exception:
                    orig = 1.0
                cfg["saved_steamvr_supersample"] = orig if 0.2 <= orig <= 5.0 else 1.0
                save_config(cfg)
            target = max(0.25, min(1.0, float(scale)))
            settings.setFloat(sec, key, target)
            return True, f"SteamVR supersampleScale -> {scale_label(target)}"
        if "saved_steamvr_supersample" in cfg:
            orig = float(cfg.pop("saved_steamvr_supersample"))
            save_config(cfg)
            settings.setFloat(sec, key, orig)
            return True, f"Restored SteamVR supersampleScale -> {scale_label(orig)}"
        return True, "SteamVR supersampleScale unchanged"

    return _with_openvr(run)


def get_driver_registration_state() -> tuple[bool, str]:
    if not OPENVR_PATHS.exists():
        return False, N_("SteamVR config not found")
    try:
        data = json.loads(OPENVR_PATHS.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Read error: {e}"
    ext = data.get("external_drivers") or []
    proxy_n = norm_path_str(PROXY_DRIVER_DIR)
    if any(norm_path_str(x) == proxy_n for x in ext):
        return True, N_("Driver Enabled")
    if any(Path(x).name.lower() == PROXY_DRIVER_DIR.name for x in ext):
        return True, N_("Driver Enabled (External)")
    return False, N_("Driver Disabled")


def switch_driver_registration(enable_proxy: bool) -> tuple[bool, str]:
    """Adds / removes our driver in openvrpaths.vrpath (the real VD driver stays registered)."""
    if not OPENVR_PATHS.exists():
        raise FileNotFoundError(f"Not found: {OPENVR_PATHS}")
    if enable_proxy:
        dll = PROXY_DRIVER_DIR / "bin" / "win64" / "driver_amplified_frames.dll"
        if not dll.exists():
            raise FileNotFoundError(f"Driver DLL not built yet:\n{dll}")

    data = json.loads(OPENVR_PATHS.read_text(encoding="utf-8"))
    if not OPENVR_PATHS_BACKUP.exists():
        shutil.copy2(OPENVR_PATHS, OPENVR_PATHS_BACKUP)

    proxy_n = norm_path_str(PROXY_DRIVER_DIR)
    real_n = norm_path_str(REAL_VD_DRIVER_DIR)
    cleaned = [
        x for x in (data.get("external_drivers") or [])
        if norm_path_str(x) != proxy_n and Path(x).name.lower() != PROXY_DRIVER_DIR.name
    ]
    if not any(norm_path_str(x) == real_n for x in cleaned) and REAL_VD_DRIVER_DIR.exists():
        cleaned.append(str(REAL_VD_DRIVER_DIR))
    if enable_proxy:
        cleaned.append(str(PROXY_DRIVER_DIR))
    data["external_drivers"] = cleaned

    tmp = OPENVR_PATHS.with_suffix(".vrpath.tmp")
    tmp.write_text(json.dumps(data, indent="\t"), encoding="utf-8")
    tmp.replace(OPENVR_PATHS)
    return get_driver_registration_state()


def auto_register_driver(cfg: dict) -> tuple[str, str]:
    """Registers the driver of the packaged app when the user starts AmplifiedFrames.exe, so that no setup step is left.
    Returns ("registered" | "unchanged" | "blocked", message). Left alone: a repo checkout (no exe next to gui/), a
    start by SteamVR itself, a user who pressed Disable, and a package inside a build tree whose dist/ driver is the
    registered one. Another copy (an older version in another folder) is replaced by this one."""
    if not LAUNCHER_EXE.exists() or "--autolaunched" in sys.argv or cfg.get("driver_opt_out"):
        return "unchanged", ""
    if not OPENVR_PATHS.exists():
        return "blocked", N_("SteamVR was not found. Start SteamVR once, then start this app again.")
    if not REAL_VD_DRIVER_DIR.exists():
        return "blocked", N_("Virtual Desktop Streamer was not found. Install it, then start this app again.")
    try:
        data = json.loads(OPENVR_PATHS.read_text(encoding="utf-8"))
        ours = [norm_path_str(x) for x in (data.get("external_drivers") or [])
                if Path(x).name.lower() == PROXY_DRIVER_DIR.name]
        build_tree = ROOT.parent / PROXY_DRIVER_DIR.name
        if ours == [norm_path_str(PROXY_DRIVER_DIR)] or (build_tree.exists() and ours == [norm_path_str(build_tree)]):
            return "unchanged", ""
        switch_driver_registration(True)
    except Exception as e:
        return "blocked", tr("The SteamVR driver could not be enabled: {e}", e=e)
    return "registered", f"Driver registered: {PROXY_DRIVER_DIR}"


# ---------------------------------------------------------------------------
# Driver pipes ("CMD <json>" out; "LOG <line>" / "STATS <json>" in, see af_ipc.cpp)
# ---------------------------------------------------------------------------
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
]
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.PeekNamedPipe.argtypes = [
    wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
]
kernel32.PeekNamedPipe.restype = wintypes.BOOL
kernel32.ReadFile.argtypes = [
    wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
]
kernel32.ReadFile.restype = wintypes.BOOL
kernel32.WriteFile.argtypes = [
    wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
]
kernel32.WriteFile.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


class PipeClientThread(threading.Thread):
    def __init__(self, tag: str, pipe_name: str, out_q: queue.Queue, stop_ev: threading.Event):
        super().__init__(daemon=True, name=f"Pipe-{tag}")
        self.tag = tag
        self.pipe_name = pipe_name
        self.out_q = out_q
        self.stop_ev = stop_ev
        self.cmd_q: queue.Queue[str] = queue.Queue()
        self.connected = False

    def send_command(self, cfg: dict):
        self.cmd_q.put("CMD " + json.dumps(cfg) + "\n")

    def _drain_commands(self):
        while True:
            try:
                yield self.cmd_q.get_nowait()
            except queue.Empty:
                return

    def run(self):
        while not self.stop_ev.is_set():
            h = kernel32.CreateFileW(self.pipe_name, GENERIC_READ | GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None)
            if h == INVALID_HANDLE_VALUE or not h:
                time.sleep(0.5)
                continue

            self.connected = True
            for _ in self._drain_commands():  # stale commands from before the connection
                pass
            self.out_q.put(("CONN", self.tag, True))
            buf = b""
            try:
                while not self.stop_ev.is_set():
                    for cmd in self._drain_commands():
                        data = cmd.encode("utf-8")
                        written = wintypes.DWORD(0)
                        if not kernel32.WriteFile(h, data, len(data), ctypes.byref(written), None):
                            raise OSError("WriteFile failed")

                    avail = wintypes.DWORD(0)
                    if not kernel32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
                        raise OSError("PeekNamedPipe failed")
                    if avail.value == 0:
                        time.sleep(0.05)
                        continue
                    chunk = ctypes.create_string_buffer(min(avail.value, 65536))
                    got = wintypes.DWORD(0)
                    if not kernel32.ReadFile(h, chunk, len(chunk), ctypes.byref(got), None) or got.value == 0:
                        raise OSError("ReadFile failed")
                    buf += chunk.raw[: got.value]
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                        if line.startswith("LOG "):
                            self.out_q.put(("LOG", self.tag, line[4:]))
                        elif line.startswith("STATS "):
                            try:
                                self.out_q.put(("STATS", self.tag, json.loads(line[6:])))
                            except json.JSONDecodeError:
                                pass
            except Exception:
                pass
            finally:
                self.connected = False
                self.out_q.put(("CONN", self.tag, False))
                kernel32.CloseHandle(h)
                time.sleep(0.3)


# ---------------------------------------------------------------------------
# VR performance HUD (GDI-rendered bitmap -> D3D11 texture via af_hud_tex.dll, raw upload as fallback)
# ---------------------------------------------------------------------------
class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def _bgra32_header(w: int, h: int) -> BITMAPINFOHEADER:
    """Top-down 32-bit DIB."""
    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    return bmi


_HUD_TEX_DLL = None


def _get_hud_tex_dll():
    global _HUD_TEX_DLL
    if _HUD_TEX_DLL is not None:
        return _HUD_TEX_DLL
    for cand in (
        Path(__file__).resolve().parent / "af_hud_tex.dll",
        ROOT / "build" / "Release" / "af_hud_tex.dll",
    ):
        if cand.exists():
            try:
                dll = ctypes.CDLL(str(cand))
                dll.af_hud_init.argtypes = [ctypes.c_int, ctypes.c_int]
                dll.af_hud_init.restype = ctypes.c_void_p
                dll.af_hud_update.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                dll.af_hud_update.restype = ctypes.c_int
                dll.af_hud_shutdown.argtypes = []
                dll.af_hud_shutdown.restype = None
                _HUD_TEX_DLL = dll
                return dll
            except Exception:
                pass
    return None


def render_hud_rgba(
    fg_on: bool, fps_text: str, fg_ms_text: str, sr_on: bool, res_text: str, sr_ms_text: str,
) -> tuple[ctypes.Array, int, int]:
    """A compact 420x104 RGBA performance HUD bitmap, drawn with GDI (no external deps)."""
    w, h = 420, 104
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    bmi = _bgra32_header(w, h)
    bits = ctypes.c_void_p()
    hdc_screen = user32.GetDC(0)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateDIBSection(hdc_screen, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old_bmp = gdi32.SelectObject(hdc_mem, hbmp)

    # COLORREF is 0x00BBGGRR. Background #14181F, border #475569
    bg_brush = gdi32.CreateSolidBrush(0x001F1814)
    border_pen = gdi32.CreatePen(0, 2, 0x00695547)
    old_brush = gdi32.SelectObject(hdc_mem, bg_brush)
    old_pen = gdi32.SelectObject(hdc_mem, border_pen)
    gdi32.RoundRect(hdc_mem, 1, 1, w - 1, h - 1, 14, 14)

    gdi32.SetBkMode(hdc_mem, 1)  # TRANSPARENT
    font_hdr = gdi32.CreateFontW(-15, 0, 0, 0, 700, 0, 0, 0, 0, 0, 0, 4, 0, "Segoe UI")
    font_val = gdi32.CreateFontW(-20, 0, 0, 0, 700, 0, 0, 0, 0, 0, 0, 4, 0, "Consolas")

    def draw_text(x: int, y: int, text: str, colorref: int, hfont):
        gdi32.SelectObject(hdc_mem, hfont)
        gdi32.SetTextColor(hdc_mem, colorref)
        rc = wintypes.RECT(x, y, w - 14, h - 6)
        user32.DrawTextW(hdc_mem, text, len(text), ctypes.byref(rc), 0)

    on_col, off_col, val_col = 0x005EC522, 0x009CA3AF, 0x00F4EFEA  # green, gray, near-white
    draw_text(14, 10, "AMPLIFIED FRAMES", 0x0038AFED, font_hdr)  # #EDAF38
    draw_text(14, 38, "FG", on_col if fg_on else off_col, font_hdr)
    draw_text(48, 35, f"{fps_text} fps   {fg_ms_text}", val_col, font_val)
    draw_text(14, 70, "SR", on_col if sr_on else off_col, font_hdr)
    draw_text(48, 67, f"{res_text}   {sr_ms_text}", val_col, font_val)

    gdi32.GdiFlush()
    out = bytearray((ctypes.c_ubyte * (w * h * 4)).from_address(bits.value))
    # BGRA -> RGBA; the rounded panel is opaque 228, outside it transparent 0
    out[0::4], out[2::4] = out[2::4], out[0::4]
    for i in range(0, len(out), 4):
        out[i + 3] = 228 if (out[i] or out[i + 1] or out[i + 2]) else 0

    gdi32.SelectObject(hdc_mem, old_pen)
    gdi32.SelectObject(hdc_mem, old_brush)
    gdi32.SelectObject(hdc_mem, old_bmp)
    for obj in (font_hdr, font_val, border_pen, bg_brush, hbmp):
        gdi32.DeleteObject(obj)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(0, hdc_screen)

    return (ctypes.c_ubyte * len(out)).from_buffer(out), w, h


class DashboardWatcher(threading.Thread):
    """Watches SteamVR (dashboard visibility, quit) as an overlay app and owns the optional VR HUD overlay."""

    def __init__(self, out_q: queue.Queue, stop_ev: threading.Event):
        super().__init__(daemon=True, name="DashboardWatcher")
        self.out_q = out_q
        self.stop_ev = stop_ev

    def _log(self, msg: str):
        self.out_q.put(("LOG", "steamvr", f"[SteamVR] {msg}"))

    def _create_hud(self, openvr, overlay):
        hud = overlay.createOverlay("amplified.frames.hud", "Amplified Frames HUD")
        overlay.setOverlayWidthInMeters(hud, 0.44)
        overlay.setOverlayAlpha(hud, 0.92)
        # slightly below eye level (y = -0.34 m, z = -1.10 m), tilted up (-42 deg pitch)
        rad = math.radians(-42.0)
        c, s = math.cos(rad), math.sin(rad)
        mat = openvr.HmdMatrix34_t()
        mat.m[0][0], mat.m[0][1], mat.m[0][2], mat.m[0][3] = 1.0, 0.0, 0.0, 0.0
        mat.m[1][0], mat.m[1][1], mat.m[1][2], mat.m[1][3] = 0.0, c, -s, -0.34
        mat.m[2][0], mat.m[2][1], mat.m[2][2], mat.m[2][3] = 0.0, s, c, -1.10
        overlay.setOverlayTransformTrackedDeviceRelative(hud, openvr.k_unTrackedDeviceIndex_Hmd, mat)
        overlay.hideOverlay(hud)
        return hud

    def run(self):
        try:
            import openvr
        except Exception as e:
            self._log(f"openvr not available: {e}")
            return
        last_vis = None
        while not self.stop_ev.is_set():
            # Never auto-launch SteamVR when the user just opens the settings GUI;
            # wait until both vrserver.exe and vrmonitor.exe are running before calling openvr.init(Overlay).
            if not _is_steamvr_running():
                self.stop_ev.wait(2.0)
                continue
            try:
                openvr.init(openvr.VRApplication_Overlay)
            except Exception:
                self.stop_ev.wait(3.0)
                continue
            self._log("Connected to SteamVR runtime")
            self.out_q.put(("STEAMVR_CONNECTED", None, True))
            quit_seen = False
            hud = None
            overlay = None
            try:
                system = openvr.VRSystem()
                overlay = openvr.VROverlay()
                try:
                    hud = self._create_hud(openvr, overlay)
                    self.out_q.put(("HUD_READY", None, (overlay, hud)))
                except Exception as he:
                    self._log(f"HUD overlay setup failed: {he}")

                ev = openvr.VREvent_t()
                while not self.stop_ev.is_set():
                    while system.pollNextEvent(ev):
                        if ev.eventType == openvr.VREvent_Quit:
                            quit_seen = True
                    if quit_seen:
                        self.out_q.put(("STEAMVR_QUIT", None, True))
                        break
                    vis = bool(overlay.isDashboardVisible())
                    if vis != last_vis:
                        last_vis = vis
                        self.out_q.put(("DASH", None, vis))
                    self.stop_ev.wait(0.1)
            except Exception as e:
                self._log(f"Error: {e}")
            finally:
                self.out_q.put(("HUD_READY", None, None))
                if hud and overlay:
                    try:
                        overlay.destroyOverlay(hud)
                    except Exception:
                        pass
                try:
                    openvr.shutdown()
                except Exception:
                    pass
            if last_vis is not None:
                last_vis = None
                self.out_q.put(("DASH", None, None))
            self._log("Disconnected from SteamVR runtime")
            self.stop_ev.wait(8.0 if quit_seen else 3.0)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class SrVerifyDialog(ctk.CTkToplevel):
    """Popup for the matrix path. Chosen in Options it starts the check at once; by itself (auto: first start, or something
    changed) it first asks, and only Test Now starts the check. Then it shows a progress bar, says what it found and switches
    the setting only when all is well. Closing it early ends the check (or the question, before anything ran) and changes nothing."""
    W, H = 460, 260

    def __init__(self, app: "AmplifiedFramesWindow", auto: bool = False):
        super().__init__(app, fg_color=PALETTE["bg_canvas"])
        self.app, self.auto = app, auto
        self.check: MatrixCheck | None = None
        self.title(tr("Matrix Path Check"))
        self.resizable(False, False)
        self.transient(app)
        k = ctk.ScalingTracker.get_window_scaling(app)
        x = app.winfo_rootx() + (app.winfo_width() - int(self.W * k)) // 2
        y = app.winfo_rooty() + (app.winfo_height() - int(self.H * k)) // 2
        self.geometry(f"{self.W}x{self.H}+{max(x, 0)}+{max(y, 0)}")
        if ICON_PATH.is_file():
            self.iconbitmap(str(ICON_PATH))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _e: self.close())
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.lbl_title = app._label(self, "", size=16, weight="bold", color="text_primary")
        self.lbl_title.grid(row=0, column=0, sticky="w", padx=20, pady=(18, 6))
        self.lbl_text = app._label(self, "", anchor="nw")
        self.lbl_text.configure(justify="left", wraplength=self.W - 40)
        self.lbl_text.grid(row=1, column=0, sticky="nw", padx=20)
        self.row_bar = ctk.CTkFrame(self, fg_color="transparent")
        self.row_bar.grid(row=2, column=0, sticky="ew", padx=20, pady=(4, 0))
        self.row_bar.grid_columnconfigure(0, weight=1)
        self.bar = ctk.CTkProgressBar(self.row_bar, height=12, corner_radius=6, fg_color=PALETTE["bg_card_hover"],
                                      progress_color=PALETTE["accent"])
        self.bar.grid(row=0, column=0, sticky="ew")
        self.lbl_pct = app._label(self.row_bar, "0%", color="text_primary", anchor="e")
        self.lbl_pct.configure(width=44)
        self.lbl_pct.grid(row=0, column=1, padx=(8, 0))
        self.buttons = ctk.CTkFrame(self, fg_color="transparent")
        self.buttons.grid(row=3, column=0, sticky="e", padx=20, pady=16)
        if auto:
            text = tr("Check whether the faster way of upscaling works correctly on this GPU (at the first start and after updates).\nIt takes about 30 seconds. In VR, the picture may stutter during the test.\nIf it is cancelled or fails, upscaling stays in compatibility mode.")
            if _is_process_running("vrserver.exe"):
                text += "\n" + tr("SteamVR is running now: the picture in VR may stutter even more during the test.")
            self.lbl_title.configure(text=tr("Test the matrix path?"))
            self.lbl_text.configure(text=text)
            self.row_bar.grid_remove()
            self._set_buttons((tr("Not Now"), self.close), (tr("Test Now"), self._start_check))
        else:
            self._start_check()
        self.after(50, self._take_focus)

    def _start_check(self):
        if self.check is not None or not self.winfo_exists():
            return
        if self.auto:
            self.app._append_log("[GPU check] Verifying the matrix path.")
        self.lbl_title.configure(text=tr("Checking the matrix path..."))
        self.lbl_text.configure(text=tr("Checking whether a faster way of upscaling works correctly on this GPU (at the first start and after updates). This takes about 30 seconds. In VR, the picture may stutter until it is done.")
                                if self.auto else
                                tr("Checking whether it works correctly on this GPU. This takes about 30 seconds. In VR, the picture may stutter until it is done."))
        self.row_bar.grid()
        self._progress(0.0)
        self._set_buttons((tr("Cancel"), self.close))
        q = self.app.msg_q
        self.check = MatrixCheck(self.app.cfg, lambda p: q.put(("SR_VERIFY", self, p)),
                                 lambda code, out: q.put(("SR_VERIFY", self, (code, out))))

    def _take_focus(self):
        try:  # not before the window is on screen
            self.grab_set()
            self.focus_force()
        except tk.TclError:
            pass

    def _set_buttons(self, *buttons):
        """(text, command) from left to right; the last one is the main action when there are two."""
        for w in self.buttons.winfo_children():
            w.destroy()
        for i, (text, command) in enumerate(buttons):
            if i and i == len(buttons) - 1:
                b = ctk.CTkButton(self.buttons, text=text, width=130, height=32, corner_radius=6, fg_color=PALETTE["accent"],
                                  hover_color=PALETTE["accent_hover"], text_color=PALETTE["accent_text"], font=font(13, "bold"),
                                  command=command)
            else:
                b = self.app._plain_button(self.buttons, text, command, width=110, height=32, size=13)
            b.pack(side="left", padx=(8 if i else 0, 0))

    def _progress(self, p: float):
        self.bar.set(p)
        self.lbl_pct.configure(text=f"{p * 100:.0f}%")

    def _finish(self, title: str, text: str, *buttons):
        self.row_bar.grid_remove()
        self.lbl_title.configure(text=title)
        self.lbl_text.configure(text=text)
        self._set_buttons((tr("Close"), self.close), *buttons)

    def on_message(self, m):
        if isinstance(m, float):
            self._progress(m)
            return
        self.check = None
        self.app.cfg.pop("sr_check_pending", None)
        save_config(self.app.cfg)
        code, out = m
        for ln in out.splitlines():
            self.app._append_log(f"[GPU check] {ln}")
        self._show_result(load_gpu_check() if code == 0 else [], (out.splitlines() or ["no output"])[-1])
        self.app._show_gpu_check()

    def _show_result(self, gpus: list[dict], problem: str):
        by_state = {s: [g for g in gpus if g.get("matrix", "") == s] for s in MATRIX_STATES}
        stays = tr("Upscaling stays in compatibility mode.")
        bad = by_state["wrong"] + by_state["failed"]
        if by_state["ok"]:
            self.app.var_sr_path.set("matrix")
            self.app._on_setting_changed()
            self._finish(tr("No problems found"),
                         tr("Switched to the matrix path. Please restart SteamVR to use it. Until then, upscaling runs in compatibility mode.")
                         if _is_process_running("vrserver.exe") else
                         tr("Switched to the matrix path. It is used from the next start of SteamVR."))
        elif bad or not gpus:
            details = "\n".join(f"{g.get('name', 'GPU')}: {MATRIX_STATES[g['matrix']]} ({g.get('matrix_reason', '')})" for g in bad) or problem
            if by_state["wrong"]:
                title, text = tr("Problem found"), tr("The matrix path gave wrong results on this GPU.")
            else:
                why = tr(str(bad[0].get("matrix_reason", ""))) if bad else problem
                title, text = tr("The check failed"), tr("The matrix path could not be checked ({why}).", why=why)

            old = old_nvidia_driver(bad)
            if old:  # a known bug: nothing to report until the driver is up to date
                self._finish(tr("A graphics driver update is recommended"),
                             tr("You can keep using this app as it is: upscaling runs in compatibility mode.\n\nA slightly faster method (matrix) seems to fail because of a bug in the NVIDIA driver ({v}). Updating to {good} or later should fix it. After that, the check runs again when you start this app.",
                                v=old, good=NVIDIA_GOOD_DRIVER))
                return

            def report():
                self.close()
                self.app._report_matrix_problem(details)

            self._finish(title, f"{text} {stays}\n\n" + tr("Please report it on GitHub, so that we can look into it. Report Bug fills in what the check found."),
                         (tr("Report Bug"), report))
        elif by_state["slow"]:
            g = by_state["slow"][0]
            self._finish(tr("Not faster on this GPU"),
                         tr("The matrix path works, but takes {m} ms against {c} ms in compatibility mode.",
                            m=f"{g.get('matrix_ms', 0):.2f}", c=f"{g.get('compat_ms', 0):.2f}") + " " + stays)
        else:
            self._finish(tr("Not supported"),
                         tr("This GPU or its graphics driver does not support the matrix path.") + " " + stays)

    def close(self, app_closing: bool = False):
        """app_closing=True: the app itself is closing (often SteamVR's end), so a running auto check runs again next start.
        Otherwise (Cancel, Not Now, Esc, X): a running check's pending flag is cleared, and a confirm-only close keeps it."""
        if not self.winfo_exists():
            return
        if self.check is not None:
            self.check.cancel()
            self.check = None
            if app_closing:
                if self.auto:
                    self.app.cfg["sr_check_pending"] = True
                    save_config(self.app.cfg)
            else:
                self.app.cfg.pop("sr_check_pending", None)
                save_config(self.app.cfg)
            self.app._append_log("[GPU check] The check of the matrix path was cancelled.")
        if self.app._sr_verify is self:
            self.app._sr_verify = None
        self.app._show_gpu_check()
        self.grab_release()
        self.destroy()


class AmplifiedFramesWindow(ctk.CTk):
    TABS = (N_("Main"), N_("Log"), N_("Options"))

    def __init__(self):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AmplifiedFrames.App")
        except Exception:
            pass
        super().__init__()
        ctk.set_appearance_mode("light")

        self.title("Amplified Frames")
        self._hicon_big: int | None = None
        self._hicon_small: int | None = None
        self._set_window_icon()
        self.after(250, self._set_window_icon)
        self.geometry("780x390")
        self.minsize(780, 390)
        self.configure(fg_color=PALETTE["bg_canvas"])

        self.cfg = load_config()
        i18n.set_language(str(self.cfg.get("ui_language", "auto")))
        self.msg_q: queue.Queue = queue.Queue()
        self.stop_ev = threading.Event()
        self.conn_by_proc: dict[str, bool] = {k: False for k in PIPES}
        self.stats_by_proc: dict[str, dict] = {}
        self.pipe_threads = {tag: PipeClientThread(tag, pname, self.msg_q, self.stop_ev) for tag, pname in PIPES.items()}
        for t in self.pipe_threads.values():
            t.start()

        self.dash_visible: bool | None = None
        self.dash_watcher = DashboardWatcher(self.msg_q, self.stop_ev)
        self._vr_hud_overlay = None
        self._vr_hud_handle = None
        self._vr_hud_visible = False

        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        self.pages: dict[str, ctk.CTkFrame] = {}
        # widgets recolored when the accent changes
        self._accent_menus: list = []
        self._accent_buttons: list[ctk.CTkButton] = []
        self._accent_checks: list[ctk.CTkCheckBox] = []
        self._palette_btns: dict[str, ctk.CTkButton] = {}
        self._brand_logo_photo: tk.PhotoImage | None = None
        self._suppress_auto_save = True
        self._restart_needed = False  # the driver was registered while SteamVR was running
        self._driver_problem = ""     # why it could not be registered at the start
        self._gpu_problem = ""        # why FG or SR cannot run on this GPU
        self._sr_unavailable = False
        self._gpu_checking = False
        self._sr_verify: SrVerifyDialog | None = None
        self._sr_reverify = False     # the matrix path was in use, but its check no longer fits this PC
        self._report: bug_report.Report | None = None
        self._report_busy = False

        self._build_layout()
        self._sync_ui_from_config()
        self._apply_accent_hex(self.var_accent_hex.get(), save=False)
        self._suppress_auto_save = False

        self._refresh_status_indicators()
        self.dash_watcher.start()
        self.after(100, self._poll_queue)
        self.after(500, self._tick_hud_overlay)
        self.after(2000, self._periodic_driver_check)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _set_window_icon(self):
        if not ICON_PATH.exists():
            return
        try:
            self.update_idletasks()
            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = [wintypes.HWND]
            user32.GetParent.restype = wintypes.HWND
            user32.LoadImageW.argtypes = [
                wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                ctypes.c_int, ctypes.c_int, wintypes.UINT,
            ]
            user32.LoadImageW.restype = wintypes.HANDLE
            user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.SendMessageW.restype = ctypes.c_ssize_t
            user32.DestroyIcon.argtypes = [wintypes.HICON]

            hwnd = user32.GetParent(self.winfo_id()) or self.winfo_id()
            IMAGE_ICON = 1
            LR_LOADFROMFILE = 0x0010
            WM_SETICON = 0x0080
            ICON_SMALL, ICON_BIG = 0, 1

            # Load crisp dedicated sizes from the multi-size .ico (Tkinter's iconbitmap upscales 16x16 on taskbar)
            big_sz = max(48, int(user32.GetSystemMetrics(11)) * 2)   # >= 2x SM_CXICON for HiDPI taskbar / Alt+Tab
            sm_sz = max(16, int(user32.GetSystemMetrics(49)))        # SM_CXSMICON for title bar
            h_big = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, big_sz, big_sz, LR_LOADFROMFILE)
            h_small = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, sm_sz, sm_sz, LR_LOADFROMFILE)
            if h_big:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
                if self._hicon_big and self._hicon_big != h_big:
                    user32.DestroyIcon(self._hicon_big)
                self._hicon_big = h_big
            if h_small:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
                if self._hicon_small and self._hicon_small != h_small:
                    user32.DestroyIcon(self._hicon_small)
                self._hicon_small = h_small
        except Exception:
            try:
                self.iconbitmap(str(ICON_PATH))
            except Exception:
                pass

    def _update_brand_logo(self, accent_hex: str):
        if not hasattr(self, "lbl_brand_logo"):
            return
        try:
            b64 = _render_logo_png_b64(36, accent_hex, ss=4)
            photo = tk.PhotoImage(data=b64)
            self._brand_logo_photo = photo
            self.lbl_brand_logo.configure(image=photo)
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Widget helpers
    # -----------------------------------------------------------------------
    @staticmethod
    def _label(parent, text: str, size: int = 13, weight: str = "normal", color: str = "text_secondary",
               anchor: str = "w", family: str = "") -> ctk.CTkLabel:
        return ctk.CTkLabel(parent, text=text, font=font(size, weight, family), text_color=PALETTE[color], anchor=anchor)

    @staticmethod
    def _card(parent) -> ctk.CTkFrame:
        return ctk.CTkFrame(parent, fg_color=PALETTE["bg_card"], border_width=1, border_color=PALETTE["border"], corner_radius=10)

    def _option_menu(self, parent, values: list[str], variable, width: int, on_change=True) -> ctk.CTkOptionMenu:
        menu = ctk.CTkOptionMenu(
            parent, values=values, variable=variable, width=width, height=30, corner_radius=6,
            fg_color=PALETTE["bg_input"], button_color=PALETTE["accent"], button_hover_color=PALETTE["accent_hover"],
            text_color=PALETTE["text_primary"], font=font(13, "bold"),
            command=on_change if callable(on_change) else (lambda _: self._on_setting_changed()) if on_change else None,
        )
        self._accent_menus.append(menu)
        return menu

    def _checkbox(self, parent, text: str, variable, command=None) -> ctk.CTkCheckBox:
        chk = ctk.CTkCheckBox(
            parent, text=text, variable=variable, font=font(13), text_color=PALETTE["text_secondary"],
            fg_color=PALETTE["accent"], hover_color=PALETTE["accent_hover"], border_color=PALETTE["border"],
            checkbox_width=18, checkbox_height=18, command=command,
        )
        self._accent_checks.append(chk)
        return chk

    @staticmethod
    def _plain_button(parent, text: str, command, width: int, height: int = 30, size: int = 12,
                      fg: str = "bg_card") -> ctk.CTkButton:
        return ctk.CTkButton(
            parent, text=text, width=width, height=height, corner_radius=6, fg_color=PALETTE[fg],
            hover_color=PALETTE["bg_card_hover"], border_width=1, border_color=PALETTE["border"],
            text_color=PALETTE["text_primary"], font=font(size), command=command,
        )

    def _accent_button(self, parent, text: str, command, width: int, height: int = 30, size: int = 13) -> ctk.CTkButton:
        btn = ctk.CTkButton(
            parent, text=text, width=width, height=height, corner_radius=6, fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"], text_color=PALETTE["accent_text"], font=font(size, "bold"),
            command=command,
        )
        self._accent_buttons.append(btn)
        return btn

    def _metric(self, parent, column: int, title: str, placeholder: str, size: int = 28) -> ctk.CTkLabel:
        """A titled big number in a card body (column 0 left-aligned, 1 right-aligned); returns the value label."""
        side = "w" if column == 0 else "e"
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=0, column=column, sticky="s" + side)
        self._label(box, title, anchor=side).pack(anchor=side)
        value = self._label(box, placeholder, size=size, weight="bold", color="text_primary", anchor=side, family="Consolas")
        value.pack(anchor=side, pady=(2, 0))
        return value

    # -----------------------------------------------------------------------
    # Layout
    # -----------------------------------------------------------------------
    def _build_layout(self):
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---- left sidebar (tone 1) ----
        sidebar = ctk.CTkFrame(self, width=192, corner_radius=0, fg_color=PALETTE["bg_sidebar"], border_width=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(3, weight=1)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=14, pady=(16, 10))
        brand_row = ctk.CTkFrame(brand, fg_color="transparent")
        brand_row.pack(fill="x")
        self.lbl_brand_logo = tk.Label(brand_row, bg=PALETTE["bg_sidebar"], bd=0, highlightthickness=0)
        self.lbl_brand_logo.pack(side="left", padx=(0, 8))
        title_col = ctk.CTkFrame(brand_row, fg_color="transparent")
        title_col.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            title_col, text="Amplified", font=font(14, "bold"),
            text_color=PALETTE["text_primary"], anchor="w", height=18,
        ).pack(fill="x")
        ctk.CTkLabel(
            title_col, text="Frames", font=font(13, "bold"),
            text_color=PALETTE["text_secondary"], anchor="w", height=16,
        ).pack(fill="x")
        self.lbl_conn_badge = self._label(brand, tr("● Standby (Offline)"), size=12)
        self.lbl_conn_badge.pack(fill="x", pady=(6, 0))

        ctk.CTkFrame(sidebar, height=1, fg_color=PALETTE["border"]).grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))

        nav = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav.grid(row=2, column=0, sticky="ew", padx=12)
        nav.grid_columnconfigure(0, weight=1)
        for idx, name in enumerate(self.TABS):
            btn = ctk.CTkButton(
                nav, text=f"  {tr(name)}", width=168, height=36, corner_radius=6, anchor="w", font=font(14, "bold"),
                fg_color="transparent", hover_color=PALETTE["bg_card_hover"], text_color=PALETTE["text_secondary"],
                command=lambda n=name: self._select_tab(n),
            )
            btn.grid(row=idx, column=0, sticky="ew", pady=2)
            self.nav_buttons[name] = btn

        bottom = ctk.CTkFrame(sidebar, fg_color="transparent")
        bottom.grid(row=4, column=0, sticky="sew", padx=12, pady=14)
        bottom.grid_columnconfigure(0, weight=1)
        self.lbl_save_toast = self._label(bottom, "", size=12, weight="bold", color="accent_hover")
        self.lbl_save_toast.pack(fill="x", pady=(0, 6))
        self._plain_button(bottom, tr("Report Bug"), self._on_report_bug, width=168, height=32, size=13).pack(fill="x")

        ctk.CTkFrame(self, width=1, corner_radius=0, fg_color=PALETTE["border"]).grid(row=0, column=1, sticky="ns")

        # ---- right content ----
        self.content_area = ctk.CTkFrame(self, fg_color=PALETTE["bg_canvas"], corner_radius=0)
        self.content_area.grid(row=0, column=2, sticky="nsew", padx=16, pady=14)
        self.content_area.grid_rowconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(0, weight=1)

        self.pages["Main"] = self._build_main_page(self.content_area)
        self.pages["Log"] = self._build_log_page(self.content_area)
        self.pages["Options"] = self._build_options_page(self.content_area)
        self.pages["Report"] = self._build_report_page(self.content_area)
        self.pages["ReportDone"] = self._build_report_done_page(self.content_area)
        self._select_tab("Main")

    def _feature_card(self, page, row: int, title: str, variable: ctk.BooleanVar):
        """Main page card: power toggle + controls in the header, two metrics in the body. Returns (controls, body)."""
        card = self._card(page)
        card.grid(row=row, column=0, sticky="nsew", pady=(0, 12) if row == 1 else 0)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(card, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 4))
        head.grid_columnconfigure(1, weight=1)
        PowerToggleButton(head, text=title, variable=variable, command=self._on_setting_changed).grid(row=0, column=0, sticky="w")
        controls = ctk.CTkFrame(head, fg_color="transparent")
        controls.grid(row=0, column=2, sticky="e")

        body = ctk.CTkFrame(card, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(4, 12))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        return controls, body

    def _build_main_page(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkFrame(parent, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        page.grid_rowconfigure(2, weight=1)

        # 1-click banner while the driver is not registered
        self.driver_banner = ctk.CTkFrame(
            page, fg_color=PALETTE["danger_bg"], border_width=1, border_color=PALETTE["border"], corner_radius=8, height=40,
        )
        self.driver_banner.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.driver_banner.grid_columnconfigure(0, weight=1)
        self.lbl_driver_banner = self._label(self.driver_banner, tr(DRIVER_DISABLED_TEXT), size=12, color="danger_fg")
        self.lbl_driver_banner.configure(justify="left", wraplength=400)
        self.lbl_driver_banner.grid(row=0, column=0, padx=14, pady=8, sticky="w")
        self.btn_driver_banner = self._accent_button(
            self.driver_banner, tr("Enable Driver"), lambda: self._set_driver_enabled(True), width=110, height=26, size=11)
        self.btn_driver_banner.grid(row=0, column=1, padx=12, pady=6)

        # ---- Frame Generation ----
        self.var_fg_enabled = ctk.BooleanVar(value=True)
        controls, body = self._feature_card(page, 1, tr("Frame Generation"), self.var_fg_enabled)
        self._label(controls, tr("Rate"), size=12).pack(side="left", padx=(0, 5))
        self.var_fg_mult = ctk.StringVar(value="2x")
        self._option_menu(controls, ["2x"], self.var_fg_mult, width=66, on_change=False).pack(side="left", padx=(0, 12))
        self._label(controls, tr("Model"), size=12).pack(side="left", padx=(0, 5))
        self.var_fg_model = ctk.StringVar(value=FG_MODEL_FROM_ID[DEFAULT_FG_MODEL])
        self._option_menu(controls, installed_models(FG_MODEL_LABELS, "fg", "{}.json"), self.var_fg_model, width=136).pack(side="left")
        self.lbl_fg_fps = self._metric(body, 0, tr("FPS (Output / Game)"), "--- / ---")
        self.lbl_fg_ms = self._metric(body, 1, tr("Inference Overhead"), "--- ms")

        # ---- Upscaling ----
        self.var_sr_enabled = ctk.BooleanVar(value=True)
        controls, body = self._feature_card(page, 2, tr("Upscaling"), self.var_sr_enabled)
        self._label(controls, tr("Render Scale"), size=12).pack(side="left", padx=(0, 5))
        self.var_sr_scale_label = ctk.StringVar(value=scale_label(DEFAULT_SR_INPUT_SCALE))
        self.opt_sr_scale = ctk.CTkComboBox(
            controls, values=SR_SCALE_PRESETS, variable=self.var_sr_scale_label, width=86, height=30, corner_radius=6,
            fg_color=PALETTE["bg_input"], border_color=PALETTE["border"], button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"], text_color=PALETTE["text_primary"], font=font(13, "bold"),
            command=lambda _: self._on_render_scale_commit(),
        )
        self.opt_sr_scale.pack(side="left", padx=(0, 12))
        self.opt_sr_scale.bind("<Return>", lambda _e: self._on_render_scale_commit())
        self.opt_sr_scale.bind("<FocusOut>", lambda _e: self._on_render_scale_commit())
        self._accent_menus.append(self.opt_sr_scale)
        self._label(controls, tr("Model"), size=12).pack(side="left", padx=(0, 5))
        self.var_sr_model = ctk.StringVar(value=SR_MODEL_FROM_ID[DEFAULT_SR_MODEL])
        self._option_menu(controls, installed_models(SR_MODEL_LABELS, "sr", "{}/meta.json"), self.var_sr_model, width=136).pack(side="left")
        self.lbl_sr_res = self._metric(body, 0, tr("Per-Eye Resolution"), "---×--- → ---×---", size=24)
        self.lbl_sr_ms = self._metric(body, 1, tr("Upscale Time"), "--- ms")

        rcas_row = ctk.CTkFrame(body, fg_color="transparent")
        rcas_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        rcas_row.grid_columnconfigure(1, weight=1)
        self._label(rcas_row, tr("RCAS Sharpness"), size=12).grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.var_sr_rcas = ctk.DoubleVar(value=DEFAULT_SR_RCAS * 100.0)
        self.sld_sr_rcas = ctk.CTkSlider(
            rcas_row, from_=0.0, to=100.0, number_of_steps=20, variable=self.var_sr_rcas,
            fg_color=PALETTE["bg_input"], progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"], button_hover_color=PALETTE["accent_hover"],
            command=self._on_rcas_slide,
        )
        self.sld_sr_rcas.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self.sld_sr_rcas.bind("<ButtonRelease-1>", lambda _e: self._on_setting_changed())
        self.lbl_sr_rcas_val = self._label(rcas_row, "0%", size=12, weight="bold", color="text_primary")
        self.lbl_sr_rcas_val.configure(width=40, anchor="e", font=font(12, "bold", "Consolas"))
        self.lbl_sr_rcas_val.grid(row=0, column=2, sticky="e")
        return page

    def _build_log_page(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkFrame(parent, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(page, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        bar.grid_columnconfigure(0, weight=1)
        self._label(bar, tr("Logs"), size=17, weight="bold", color="text_primary").grid(row=0, column=0, sticky="w")

        btns = ctk.CTkFrame(bar, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="e")
        self.var_autoscroll = ctk.BooleanVar(value=True)
        self._checkbox(btns, tr("Auto-scroll"), self.var_autoscroll).pack(side="left", padx=(0, 10))
        for label, cmd in [
            (tr("Snapshot"), self._request_snapshot),
            (tr("Load Latest"), self._load_latest_log_file),
            (tr("Open Folder"), self._open_logs_dir),
            (tr("Clear"), self._clear_log),
        ]:
            self._plain_button(btns, label, cmd, width=88).pack(side="left", padx=3)

        self.txt_log = ctk.CTkTextbox(
            page, fg_color=PALETTE["bg_sidebar"], border_width=1, border_color=PALETTE["border"], corner_radius=8,
            text_color=PALETTE["text_primary"], font=font(12, family="Consolas"), wrap="none",
        )
        self.txt_log.grid(row=1, column=0, sticky="nsew")
        self.txt_log.configure(state="disabled")
        self._append_log("[App] Ready. Waiting for SteamVR driver pipe...")
        return page

    def _build_options_page(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(
            parent, fg_color="transparent", scrollbar_button_color=PALETTE["border"],
            scrollbar_button_hover_color=PALETTE["bg_card_hover"],
        )
        page.grid_columnconfigure(0, weight=1)

        # ---- language (both names, so that it is found from either) ----
        sec = self._option_card(page, "言語 / Language", row=0)
        self.var_language = ctk.StringVar(value=i18n.LANGUAGES["auto"])
        menu = self._option_menu(sec, list(i18n.LANGUAGES.values()), self.var_language, width=145, on_change=False)
        menu.configure(command=lambda _: self.after(10, self._on_language_changed))  # after the menu's own work: it is rebuilt
        menu.grid(row=0, column=1, sticky="e", padx=16, pady=(10, 8))

        # ---- SteamVR & driver ----
        sec = self._option_card(page, tr("SteamVR & Driver Integration"), row=1)
        self.lbl_drv_state = self._label(sec, tr("Checking..."), weight="bold")
        self.lbl_drv_state.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 10))
        drv_btns = ctk.CTkFrame(sec, fg_color="transparent")
        drv_btns.grid(row=1, column=1, sticky="e", padx=16, pady=(0, 10))
        self._accent_button(drv_btns, tr("Enable Driver"), lambda: self._set_driver_enabled(True), width=112).pack(side="left", padx=(0, 6))
        self._plain_button(drv_btns, tr("Disable"), lambda: self._set_driver_enabled(False), width=84, size=13, fg="bg_input").pack(side="left")

        self.var_autolaunch = ctk.BooleanVar(value=True)
        self.var_exit_with_steamvr = ctk.BooleanVar(value=True)
        self._check_row(sec, 2, tr("Launch automatically with SteamVR"), self.var_autolaunch, self._on_autolaunch_toggled)
        self._check_row(sec, 3, tr("Close automatically when SteamVR exits"), self.var_exit_with_steamvr, last=True)

        # ---- runtime ----
        sec = self._option_card(page, tr("Runtime Behavior"), row=2)
        self.var_fg_policy = ctk.StringVar(value="aggressive")
        self._option_row(sec, 1, tr("FG Policy"), self._option_menu(sec, ["aggressive", "adaptive"], self.var_fg_policy, width=145))
        self.var_hud_overlay = ctk.BooleanVar(value=False)
        self._check_row(sec, 2, tr("Show Performance HUD in VR"), self.var_hud_overlay, last=True, pady_top=4)

        # ---- GPU ----
        sec = self._option_card(page, tr("GPU Compatibility"), row=3)
        self.lbl_gpu_check = self._label(sec, "")
        self.lbl_gpu_check.configure(justify="left", wraplength=340)
        self.lbl_gpu_check.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 8))
        self.btn_gpu_check = self._plain_button(sec, tr("Check Again"), lambda: self.start_gpu_check(force=True), width=112,
                                                size=13, fg="bg_input")
        self.btn_gpu_check.grid(row=1, column=1, sticky="ne", padx=16, pady=(0, 8))
        self.var_sr_path = ctk.StringVar(value="compatibility")
        self._option_row(sec, 2, tr("SR Compute Path (restart SteamVR to apply)"),
                         self._option_menu(sec, list(SR_PATH_LABELS), self.var_sr_path, width=145, on_change=self._on_sr_path_chosen))

        # ---- appearance ----
        sec = self._option_card(page, tr("Appearance"), row=4)
        self.var_accent_hex = ctk.StringVar(value=DEFAULT_ACCENT_HEX)
        body = ctk.CTkFrame(sec, fg_color="transparent")
        body.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 14))
        body.grid_columnconfigure(1, weight=1)

        self.hsv_picker = HSVColorPicker(
            body, initial_hex=PALETTE["accent"],
            on_change=lambda hx: self._apply_accent_hex(hx, save=False, sync_picker=False),
            on_commit=lambda hx: self._apply_accent_hex(hx, save=True, sync_picker=False),
        )
        self.hsv_picker.grid(row=0, column=0, sticky="nw")

        right = ctk.CTkFrame(body, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(18, 0))
        preview = ctk.CTkFrame(right, fg_color="transparent")
        preview.pack(fill="x", pady=(0, 10))
        self.accent_swatch = ctk.CTkFrame(
            preview, width=36, height=30, corner_radius=6, fg_color=PALETTE["accent"], border_width=1, border_color=PALETTE["border"],
        )
        self.accent_swatch.pack(side="left", padx=(0, 8))
        ent_hex = ctk.CTkEntry(
            preview, textvariable=self.var_accent_hex, width=94, height=30, corner_radius=6, fg_color=PALETTE["bg_input"],
            border_color=PALETTE["border"], text_color=PALETTE["text_primary"], font=font(13, "bold", "Consolas"),
        )
        ent_hex.pack(side="left", padx=(0, 6))
        ent_hex.bind("<Return>", lambda _e: self._apply_accent_hex(self.var_accent_hex.get(), save=True))
        self._accent_button(preview, tr("Apply"), lambda: self._apply_accent_hex(self.var_accent_hex.get(), save=True),
                            width=62, size=12).pack(side="left")

        self._label(right, tr("Quick Presets"), size=12).pack(fill="x", pady=(2, 6))
        swatches = ctk.CTkFrame(right, fg_color="transparent")
        swatches.pack(anchor="w")
        for idx, hex_code in enumerate(PALETTE_SWATCHES):
            r_idx, c_idx = divmod(idx, 6)
            btn = ctk.CTkButton(
                swatches, text="", width=28, height=28, corner_radius=6, fg_color=hex_code, hover_color=hex_code,
                border_width=2, border_color=PALETTE["bg_card"], command=lambda c=hex_code: self._apply_accent_hex(c, save=True),
            )
            btn.grid(row=r_idx, column=c_idx, padx=(0, 6), pady=(0, 6))
            self._palette_btns[hex_code.upper()] = btn

        # ---- GPU assignment (planned) ----
        sec = self._option_card(page, tr("GPU Assignment (Planned)"), row=5)
        self._label(sec, tr("Offload FG / SR inference to a secondary GPU separate from the main rendering GPU."),
                    size=12, color="text_muted").grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 8))
        self._option_row(sec, 2, tr("Inference GPU"), ctk.CTkOptionMenu(
            sec, values=[tr("Auto (Same as Display)")], state="disabled", width=200, height=30, corner_radius=6,
            fg_color=PALETTE["bg_input"], button_color=PALETTE["border"], text_color=PALETTE["text_muted"], font=font(13),
        ))
        return page

    REPORT_FREQUENCIES = (N_("Select"), N_("Always"), N_("Often"), N_("Sometimes"), N_("Once"))
    REPORT_PERIODS = (5, 15, 30, 60)  # minutes

    def _textbox(self, parent, height: int, wrap: str = "word", size: int = 13, family: str = "") -> ctk.CTkTextbox:
        return ctk.CTkTextbox(
            parent, height=height, fg_color=PALETTE["bg_card"], border_width=1, border_color=PALETTE["border"],
            corner_radius=6, text_color=PALETTE["text_primary"], font=font(size, family=family), wrap=wrap, undo=True,
        )

    def _build_report_page(self, parent) -> ctk.CTkFrame:
        """What the user writes; the rest is collected by bug_report.py."""
        page = ctk.CTkFrame(parent, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure((2, 4), weight=1)
        self._label(page, tr("Report Bug"), size=17, weight="bold", color="text_primary").grid(row=0, column=0, sticky="w")
        self._label(page, tr("What is wrong?")).grid(row=1, column=0, sticky="w", pady=(4, 2))
        self.txt_report_problem = self._textbox(page, 60)
        self.txt_report_problem.grid(row=2, column=0, sticky="nsew")
        self._label(page, tr("When does it happen? (game, actions, settings)")).grid(
            row=3, column=0, sticky="w", pady=(6, 2))
        self.txt_report_condition = self._textbox(page, 60)
        self.txt_report_condition.grid(row=4, column=0, sticky="nsew")
        for box in (self.txt_report_problem, self.txt_report_condition):
            box.bind("<Tab>", lambda e: (e.widget.tk_focusNext().focus(), "break")[1])

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        self.var_report_frequency = ctk.StringVar(value=tr(self.REPORT_FREQUENCIES[0]))
        self.var_report_period = ctk.StringVar(value=tr("{n} min", n=15))
        self._label(row, tr("Frequency")).pack(side="left", padx=(0, 6))
        self._option_menu(row, [tr(x) for x in self.REPORT_FREQUENCIES], self.var_report_frequency, 160, on_change=False).pack(side="left")
        self._label(row, tr("Logs: last")).pack(side="left", padx=(14, 6))
        self._option_menu(row, [tr("{n} min", n=n) for n in self.REPORT_PERIODS], self.var_report_period, 90, on_change=False).pack(side="left")

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=6, column=0, sticky="ew", pady=(10, 0))
        row.grid_columnconfigure(0, weight=1)
        self.lbl_report_note = self._label(row, "", size=12)
        self.lbl_report_note.configure(justify="left", wraplength=410)
        self.lbl_report_note.grid(row=0, column=0, sticky="w")
        self._report_note()
        self.btn_report_create = self._accent_button(row, tr("Create"), self._on_report_create, width=130, height=34)
        self.btn_report_create.grid(row=0, column=1, sticky="e", padx=(8, 0))
        return page

    def _build_report_done_page(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkFrame(parent, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)
        bar = ctk.CTkFrame(page, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self._label(bar, tr("Report ready"), size=17, weight="bold", color="text_primary").grid(row=0, column=0, sticky="w")
        self._plain_button(bar, tr("Back"), lambda: self._select_tab("Report"), width=96).grid(row=0, column=1, sticky="e")
        self.lbl_report_steps = self._label(page, "")
        self.lbl_report_steps.configure(justify="left", wraplength=540)
        self.lbl_report_steps.grid(row=1, column=0, sticky="w", pady=(4, 6))
        self.ent_report_url = ctk.CTkEntry(
            page, height=28, corner_radius=6, fg_color=PALETTE["bg_input"], border_color=PALETTE["border"], border_width=1,
            text_color=PALETTE["text_primary"], font=font(12, family="Consolas"),
        )
        self.ent_report_url.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        self.txt_report_body = self._textbox(page, 80, wrap="none", size=12, family="Consolas")
        self.txt_report_body.grid(row=3, column=0, sticky="nsew")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self._accent_button(row, tr("Copy & Open GitHub"), self._on_report_open, width=260, height=34).pack(side="right")
        self._plain_button(row, tr("Copy"), self._copy_report, width=116, height=34).pack(side="right", padx=8)
        self.btn_report_zip = self._plain_button(row, tr("Show Log Zip"), self._show_report_zip, width=130, height=34)
        self.btn_report_zip.pack(side="left")
        return page

    def _option_card(self, parent, title: str, row: int) -> ctk.CTkFrame:
        card = self._card(parent)
        card.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        card.grid_columnconfigure(0, weight=1)
        self._label(card, title, size=15, weight="bold", color="text_primary").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 8))
        return card

    def _option_row(self, card: ctk.CTkFrame, row: int, label: str, widget):
        self._label(card, label).grid(row=row, column=0, sticky="w", padx=16, pady=(4, 12))
        widget.grid(row=row, column=1, sticky="e", padx=16, pady=(4, 12))

    def _check_row(self, card: ctk.CTkFrame, row: int, text: str, variable, command=None, last: bool = False,
                   pady_top: int = 0):
        chk = self._checkbox(card, text, variable, command or self._on_setting_changed)
        chk.grid(row=row, column=0, columnspan=2, sticky="w", padx=16, pady=(pady_top, 14 if last else 8))

    # -----------------------------------------------------------------------
    # Navigation & settings
    # -----------------------------------------------------------------------
    def _select_tab(self, name: str):
        self._tab = name
        for k, frame in self.pages.items():
            if k == name:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_forget()
        for k, btn in self.nav_buttons.items():
            active = k == name
            btn.configure(
                fg_color=PALETTE["bg_card"] if active else "transparent",
                text_color=PALETTE["text_primary" if active else "text_secondary"],
            )

    def _current_scale(self) -> float:
        parsed = parse_render_scale_pct(self.var_sr_scale_label.get())
        return parsed if parsed is not None else float(self.cfg.get("sr_input_scale", DEFAULT_SR_INPUT_SCALE))

    def _sync_ui_from_config(self):
        c = self.cfg
        self.var_fg_enabled.set(c.get("mode", "passthrough") == "fg")
        self.var_sr_enabled.set(bool(c.get("sr_enabled", True)))
        self.var_fg_model.set(FG_MODEL_FROM_ID.get(str(c.get("fg_model")), FG_MODEL_FROM_ID[DEFAULT_FG_MODEL]))
        self.var_sr_model.set(SR_MODEL_FROM_ID.get(str(c.get("sr_model")), SR_MODEL_FROM_ID[DEFAULT_SR_MODEL]))
        scale = max(0.25, min(1.0, float(c.get("sr_input_scale", DEFAULT_SR_INPUT_SCALE))))
        self.var_sr_scale_label.set(scale_label(scale))
        rcas_pct = round(max(0.0, min(1.0, float(c.get("sr_rcas", DEFAULT_SR_RCAS)))) * 100.0 / 5.0) * 5.0
        self.var_sr_rcas.set(rcas_pct)
        self.lbl_sr_rcas_val.configure(text=f"{int(rcas_pct)}%")
        self.var_fg_policy.set(str(c.get("fg_policy", "aggressive")))
        self.var_autolaunch.set(bool(c.get("autolaunch_steamvr", True)))
        self.var_exit_with_steamvr.set(bool(c.get("exit_with_steamvr", True)))
        self.var_hud_overlay.set(bool(c.get("hud_overlay_enabled", False)))
        self.var_sr_path.set(SR_PATH_FROM_ID.get(str(c.get("sr_path")), "compatibility"))
        lang = str(c.get("ui_language", "auto"))
        self.var_language.set(i18n.LANGUAGES.get(lang, i18n.LANGUAGES["auto"]))
        self._show_gpu_check()
        raw_acc = str(c.get("ui_accent", DEFAULT_ACCENT_HEX))
        self.var_accent_hex.set(raw_acc if _hex_to_rgb(raw_acc) else DEFAULT_ACCENT_HEX)

    def _apply_accent_hex(self, hex_str: str, save: bool = True, sync_picker: bool = True):
        if _hex_to_rgb(hex_str) is None:
            if save:
                messagebox.showerror(tr("Invalid Color"), tr("Please enter a valid 6-digit hex color (e.g. #0369A1)."))
            return
        colors = derive_accent_colors(hex_str)
        PALETTE.update(colors)
        accent = colors["accent"]
        self.var_accent_hex.set(accent)
        self.accent_swatch.configure(fg_color=accent)
        if sync_picker:
            self.hsv_picker.set_hex(accent)
        for menu in self._accent_menus:
            menu.configure(button_color=accent, button_hover_color=colors["accent_hover"])
        for btn in self._accent_buttons:
            btn.configure(fg_color=accent, hover_color=colors["accent_hover"], text_color=colors["accent_text"])
        for chk in self._accent_checks:
            chk.configure(fg_color=accent, hover_color=colors["accent_hover"])
        if hasattr(self, "sld_sr_rcas"):
            self.sld_sr_rcas.configure(progress_color=accent, button_color=accent, button_hover_color=colors["accent_hover"])
        self.lbl_save_toast.configure(text_color=colors["accent_hover"])
        self._update_brand_logo(accent)
        for code, btn in self._palette_btns.items():
            selected = code == accent.upper()
            btn.configure(border_color=PALETTE["text_primary" if selected else "bg_card"], border_width=3 if selected else 2)
        if save and not self._suppress_auto_save:
            self.cfg["ui_accent"] = accent
            save_config(self.cfg)
            self._show_save_toast(tr("Accent: {accent}", accent=accent))

    def _on_rcas_slide(self, value: float):
        pct = int(round(float(value) / 5.0) * 5)
        self.lbl_sr_rcas_val.configure(text=f"{pct}%")

    def _on_render_scale_commit(self):
        if self._suppress_auto_save:
            return
        parsed = parse_render_scale_pct(self.var_sr_scale_label.get())
        if parsed is None:
            self.var_sr_scale_label.set(scale_label(float(self.cfg.get("sr_input_scale", DEFAULT_SR_INPUT_SCALE))))
            self._show_save_toast(tr("Scale: 25% - 100%"))
            return
        self.var_sr_scale_label.set(scale_label(parsed))
        self._on_setting_changed()

    def _wanted_jitter_px(self) -> float:
        """1 px with SR; 0 without it, also when SR cannot run on this GPU (the jitter alone would only shimmer)."""
        c = self.cfg
        return 1.0 if c.get("sr_enabled") and not self._sr_unavailable else 0.0

    def _send_to_driver(self, msg: dict):
        for t in self.pipe_threads.values():
            if t.connected:
                t.send_command(msg)

    def _on_setting_changed(self):
        if self._suppress_auto_save:
            return
        c = self.cfg
        c["enabled"] = True
        c["mode"] = "fg" if self.var_fg_enabled.get() else "passthrough"
        c["sr_enabled"] = bool(self.var_sr_enabled.get())
        c["fg_model"] = FG_MODEL_LABELS.get(self.var_fg_model.get(), DEFAULT_FG_MODEL)
        c["sr_model"] = SR_MODEL_LABELS.get(self.var_sr_model.get(), DEFAULT_SR_MODEL)
        c["sr_input_scale"] = self._current_scale()
        c["sr_rcas"] = round(max(0.0, min(100.0, float(self.var_sr_rcas.get()))) / 100.0, 2)
        c["sr_path"] = SR_PATH_LABELS.get(self.var_sr_path.get(), "compat")
        c["jitter_px"] = self._wanted_jitter_px()
        c["fg_policy"] = self.var_fg_policy.get()
        c["autolaunch_steamvr"] = bool(self.var_autolaunch.get())
        c["exit_with_steamvr"] = bool(self.var_exit_with_steamvr.get())
        c["hud_overlay_enabled"] = bool(self.var_hud_overlay.get())
        save_config(c)
        self._send_to_driver(c)
        self._apply_render_scale()
        self._update_telemetry()
        self._show_save_toast(tr("Saved & applied"))

    def _on_language_changed(self):
        chosen = next(k for k, v in i18n.LANGUAGES.items() if v == self.var_language.get())
        if chosen == self.cfg.get("ui_language", "auto"):
            return
        self.cfg["ui_language"] = chosen
        save_config(self.cfg)
        self._set_language(chosen)
        self._show_save_toast(tr("Saved & applied"))

    def _set_language(self, setting: str):
        """Builds the pages again in the new language; what the user wrote and the log stay."""
        old = i18n.language()
        choices = self._report_choices()
        if i18n.set_language(setting) == old:
            return
        texts = {n: getattr(self, n).get("1.0", "end-1c")
                 for n in ("txt_log", "txt_report_problem", "txt_report_condition", "txt_report_body")}
        autoscroll, tab = self.var_autoscroll.get(), self._tab
        self._suppress_auto_save = True
        for child in self.winfo_children():
            child.destroy()
        for reg in (self.nav_buttons, self.pages, self._accent_menus, self._accent_buttons, self._accent_checks, self._palette_btns):
            reg.clear()
        self._build_layout()
        self._sync_ui_from_config()
        self._apply_accent_hex(self.var_accent_hex.get(), save=False)
        self._clear_log()
        self._append_log(texts["txt_log"].rstrip("\n"))
        self.var_autoscroll.set(autoscroll)
        self.txt_report_problem.insert("1.0", texts["txt_report_problem"])
        self.txt_report_condition.insert("1.0", texts["txt_report_condition"])
        self.var_report_frequency.set(tr(self.REPORT_FREQUENCIES[choices[0]]))
        self.var_report_period.set(tr("{n} min", n=self.REPORT_PERIODS[choices[1]]))
        if self._report:
            self._show_report()
            self.txt_report_body.delete("1.0", "end")
            self.txt_report_body.insert("1.0", texts["txt_report_body"])
        if self._gpu_checking:
            self.btn_gpu_check.configure(state="disabled")
        if self._report_busy:
            self.btn_report_create.configure(state="disabled", text=tr("Collecting"))
        self._suppress_auto_save = False
        self._update_telemetry()
        self._refresh_status_indicators()
        self._select_tab(tab)

    def _apply_render_scale(self):
        ok, msg = sync_steamvr_supersample(True, float(self.cfg.get("sr_input_scale", DEFAULT_SR_INPUT_SCALE)), self.cfg)
        if ok and "->" in msg:
            self._append_log(f"[SteamVR] {msg}")

    def _on_autolaunch_toggled(self):
        self._on_setting_changed()
        ok, msg = sync_steamvr_autolaunch(bool(self.var_autolaunch.get()))
        if ok:
            self._append_log(f"[SteamVR] {msg}")
            self._show_save_toast(tr(msg))
        else:
            self._append_log(f"[SteamVR] Manifest updated; will sync auto-launch when SteamVR runs ({msg})")
            self._show_save_toast(tr("Saved (syncs on SteamVR)"))

    def _show_save_toast(self, msg: str):
        self.lbl_save_toast.configure(text=msg)
        self.after(2000, lambda: self.lbl_save_toast.configure(text=""))

    # -----------------------------------------------------------------------
    # Driver & logs
    # -----------------------------------------------------------------------
    def _refresh_status_indicators(self):
        enabled, desc = get_driver_registration_state()
        self.lbl_drv_state.configure(text=tr(desc), text_color=PALETTE["accent" if enabled else "status_warn"])
        if self._restart_needed and not (enabled and _is_process_running("vrserver.exe")):
            self._restart_needed = False
        if enabled and not self._restart_needed and not self._gpu_problem:
            self.driver_banner.grid_forget()
        else:
            if enabled and self._gpu_problem:
                self.driver_banner.configure(fg_color=PALETTE["danger_bg"])
                self.lbl_driver_banner.configure(text=self._gpu_problem, text_color=PALETTE["danger_fg"], justify="left")
                self.btn_driver_banner.grid_remove()
            elif enabled:
                self.driver_banner.configure(fg_color=PALETTE["bg_card"])
                self.lbl_driver_banner.configure(text=tr("Driver enabled. Restart SteamVR to start using it."),
                                                 text_color=PALETTE["text_primary"])
                self.btn_driver_banner.grid_remove()
            else:
                self.driver_banner.configure(fg_color=PALETTE["danger_bg"])
                self.lbl_driver_banner.configure(text=tr(self._driver_problem or DRIVER_DISABLED_TEXT),
                                                 text_color=PALETTE["danger_fg"])
                self.btn_driver_banner.grid()
            self.driver_banner.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        if any(self.conn_by_proc.values()):
            self.lbl_conn_badge.configure(text=tr("● Connected (SteamVR active)"), text_color=PALETTE["accent"])
        else:
            self.lbl_conn_badge.configure(text=tr("● Standby (Offline)"), text_color=PALETTE["text_secondary"])

    def _periodic_driver_check(self):
        self._refresh_status_indicators()
        self.after(2000, self._periodic_driver_check)

    def auto_enable_driver(self):
        """At a normal start of the app (main()), not in the console checks."""
        if not CONFIG_PATH.exists():
            save_config(self.cfg)  # first start: the driver reads the defaults too (without a file it only passes through)
        result, msg = auto_register_driver(self.cfg)
        if msg:
            self._append_log(f"[App] {msg}")
        self._restart_needed = result == "registered"  # shown only while SteamVR is running
        self._driver_problem = msg if result == "blocked" else ""
        self._refresh_status_indicators()

    def start_gpu_check(self, force: bool = False):
        """af_gpu_check.exe on its own thread (a few seconds for a new GPU, graphics driver or shaders, else under one)."""
        if self._gpu_checking:
            return
        self._gpu_checking = True
        self.btn_gpu_check.configure(state="disabled")
        self._show_gpu_check()
        cfg = dict(self.cfg)
        threading.Thread(target=lambda: self.msg_q.put(("GPU_CHECK", "", run_gpu_check(cfg, force))), daemon=True).start()

    def _on_gpu_check_done(self, code: int, out: str):
        self._gpu_checking = False
        self.btn_gpu_check.configure(state="normal")
        for ln in out.splitlines():
            self._append_log(f"[GPU check] {ln}")
        if code == 0 and self.cfg.get("sr_path") == "matrix" and not any(g.get("matrix") == "ok" for g in load_gpu_check()):
            # the graphics driver or this app was updated: the driver already runs compat, the setting follows
            self._sr_reverify = True
            self.var_sr_path.set("compatibility")
            self._on_setting_changed()
            self._append_log("[GPU check] The matrix path has to be verified again. SR runs in compatibility mode.")
        self._show_gpu_check(problem="" if code in (0, 3) else (out.splitlines() or ["no output"])[-1])
        jitter = self._wanted_jitter_px()
        if (jitter > 0) != (float(self.cfg.get("jitter_px", 0.0)) > 0):
            self.cfg["jitter_px"] = jitter
            save_config(self.cfg)
            self._send_to_driver(self.cfg)
        if ": checking" in out and _is_process_running("vrserver.exe"):
            self._append_log("[GPU check] The driver uses the new result from the next start of SteamVR.")
        # the matrix path by itself, also while SteamVR is running; whoever chose compatibility keeps it
        if (code == 0 and not self._sr_verify and self.cfg.get("sr_path") != "matrix" and not self.cfg.get("sr_path_manual")
                and (MATRIX_DUE in out or self.cfg.get("sr_check_pending"))):
            self._sr_verify = SrVerifyDialog(self, auto=True)
            self._show_gpu_check()

    def _show_gpu_check(self, problem: str = ""):
        gpus = load_gpu_check()
        if self._gpu_checking:
            txt = tr("Checking this GPU...")
        else:
            txt = "\n\n".join(describe_gpu(g, tr) for g in gpus) or tr("Not checked yet.")
            if self._sr_reverify and not self._sr_verify:
                txt += "\n" + tr("The graphics driver or this app was updated, so the SR Compute Path is back to compatibility. Choose matrix again to verify it.")
            if problem:
                txt += "\n" + tr("The check failed: {problem}", problem=problem)
        self.lbl_gpu_check.configure(text=txt)
        # the Main page's banner, only when no GPU of this PC can run it
        lines = []
        if gpus and not any(g.get("fg") for g in gpus):
            lines.append(tr("Frame Generation does not work on this GPU: {why}", why=gpus[0].get("fg_reason", "")))
        self._sr_unavailable = bool(gpus) and not any(g.get("sr") == "compat" for g in gpus)
        if self._sr_unavailable:
            lines.append(tr("Upscaling does not work on this GPU: {why}", why=tr(gpus[0].get("reason", ""))))
        self._gpu_problem = "\n".join(lines)
        self._refresh_status_indicators()

    def _on_sr_path_chosen(self, choice: str):
        """compatibility at once; matrix only after SrVerifyDialog found it to work on this GPU."""
        if self._sr_verify:
            self._sr_verify.close()  # close any open question or running check before replacing it
        self._sr_reverify = False
        self.cfg["sr_path_manual"] = SR_PATH_LABELS[choice] == "compat"  # no check by itself then
        self.cfg.pop("sr_check_pending", None)
        save_config(self.cfg)
        if SR_PATH_LABELS[choice] == "matrix" and self.cfg.get("sr_path") != "matrix":
            self.var_sr_path.set("compatibility")
            self._sr_verify = SrVerifyDialog(self)
        else:
            self._on_setting_changed()
        self._show_gpu_check()

    def _report_matrix_problem(self, details: str):
        """The Report page with what the check found; the user adds the frequency and sends it."""
        for box, text in ((self.txt_report_problem, tr("The check of the matrix path found a problem.") + "\n" + details),
                          (self.txt_report_condition, tr("Options > SR Compute Path > matrix"))):
            old = box.get("1.0", "end").strip()
            if text not in old:
                box.insert("end", ("\n\n" if old else "") + text)
        self._on_report_bug()

    def _set_driver_enabled(self, enable: bool):
        try:
            _, desc = switch_driver_registration(enable)
            self.cfg["driver_opt_out"] = not enable  # Disable is remembered: the next start does not enable it again
            save_config(self.cfg)
            self._restart_needed = enable
            self._driver_problem = ""
            self._append_log(f"[App] Driver registration -> {desc} (Restart SteamVR to apply)")
            self._refresh_status_indicators()
            self._show_save_toast(tr("Restart SteamVR to apply"))
        except Exception as e:
            messagebox.showerror("Amplified Frames", str(e))

    # -----------------------------------------------------------------------
    # Bug report (bug_report.py)
    # -----------------------------------------------------------------------
    def _on_report_bug(self):
        self._select_tab("Report")
        self.txt_report_problem.focus()

    def _report_note(self, problem: str = ""):
        self.lbl_report_note.configure(
            text=problem or tr("Hardware, versions, settings and logs are added.\nNothing is sent yet."),
            text_color=PALETTE["danger_fg" if problem else "text_secondary"])

    def _report_choices(self) -> tuple[int, int]:
        """The rows of REPORT_FREQUENCIES and REPORT_PERIODS chosen in the menus."""
        return ([tr(x) for x in self.REPORT_FREQUENCIES].index(self.var_report_frequency.get()),
                [tr("{n} min", n=n) for n in self.REPORT_PERIODS].index(self.var_report_period.get()))

    def _on_report_create(self):
        problem = self.txt_report_problem.get("1.0", "end").strip()
        condition = self.txt_report_condition.get("1.0", "end").strip()
        freq, n_min = self._report_choices()
        if not problem or not condition or freq == 0:
            self._report_note(tr("Please fill in all three fields."))
            return
        self._report_note()
        self._report_busy = True
        self.btn_report_create.configure(state="disabled", text=tr("Collecting"))
        minutes, cfg = self.REPORT_PERIODS[n_min], dict(self.cfg)
        en = self.REPORT_FREQUENCIES[freq]
        frequency = f"{i18n.JA[en]} / {en}"  # the report itself is in both languages, whoever writes it

        def work():
            try:
                env = bug_report.collect_environment(
                    APP_VERSION, PROXY_DRIVER_DIR, get_driver_registration_state()[1], OPENVR_PATHS, REAL_VD_DRIVER_DIR,
                    [describe_gpu(g) for g in load_gpu_check()])
                res = bug_report.build_report(problem, condition, frequency, minutes, env, cfg, AF_DIR, AF_DIR / "reports",
                                              str(Path.home()), str(ROOT))
            except Exception as e:  # shown on the page: a failed report must not look like a finished one
                res = e
            self.msg_q.put(("REPORT", "", res))

        threading.Thread(target=work, daemon=True).start()

    def _on_report_done(self, res):
        self._report_busy = False
        self.btn_report_create.configure(state="normal", text=tr("Create"))
        if isinstance(res, Exception):
            self._append_log(f"[App] Report failed: {res!r}")
            self._report_note(tr("Could not create the report: {e}", e=res))
            return
        self._report = res
        self._show_report()
        self._select_tab("ReportDone")

    def _show_report(self):
        res = self._report
        steps = [tr("1. Check the text, then press Copy & Open GitHub."), tr("2. Paste it into the page with Ctrl+V.")]
        if res.zip_path:
            steps.append(tr("3. Drag the log zip into the text, then submit."))
        self.lbl_report_steps.configure(text="\n".join(steps))
        self.btn_report_zip.configure(state="normal" if res.zip_path else "disabled")
        self.ent_report_url.configure(state="normal")
        self.ent_report_url.delete(0, "end")
        self.ent_report_url.insert(0, res.url)
        self.ent_report_url.configure(state="readonly")
        self.txt_report_body.delete("1.0", "end")
        self.txt_report_body.insert("1.0", res.body)

    def _copy_report(self):
        self.clipboard_clear()
        self.clipboard_append(self.txt_report_body.get("1.0", "end-1c"))  # as shown: the user may have changed it
        self.update_idletasks()
        self._show_save_toast(tr("Copied"))

    def _on_report_open(self):
        self._copy_report()
        os.startfile(self._report.url)

    def _show_report_zip(self):
        subprocess.Popen(f'explorer /select,"{self._report.zip_path}"')

    def _request_snapshot(self):
        sent = sum(1 for t in self.pipe_threads.values() if t.connected)
        self._send_to_driver({"snapshot": True})
        if sent:
            self._append_log(f"[App] Snapshot requested ({sent} pipe(s)) -> {AF_DIR}")
        else:
            self._append_log("[App] Snapshot: no driver pipe connected (start SteamVR first).")

    def _open_logs_dir(self):
        AF_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(AF_DIR))

    def _load_latest_log_file(self):
        logs = sorted(AF_DIR.glob("driver_*.log"), key=lambda p: p.stat().st_mtime, reverse=True) if AF_DIR.exists() else []
        if not logs:
            self._append_log("[App] No driver_*.log files found yet.")
            return
        self._append_log(f"[App] --- {logs[0].name} ---")
        for ln in logs[0].read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
            self._append_log(ln)

    def _clear_log(self):
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _append_log(self, line: str):
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", line + "\n")
        num_lines = int(self.txt_log.index("end-1c").split(".")[0])
        if num_lines > 1500:
            self.txt_log.delete("1.0", f"{num_lines - 1000}.0")
        self.txt_log.configure(state="disabled")
        if self.var_autoscroll.get():
            self.txt_log.see("end")

    # -----------------------------------------------------------------------
    # Queue polling & telemetry
    # -----------------------------------------------------------------------
    def _poll_queue(self):
        dirty_stats = False
        for _ in range(100):
            try:
                kind, tag, payload = self.msg_q.get_nowait()
            except queue.Empty:
                break
            if kind == "CONN":
                self.conn_by_proc[tag] = bool(payload)
                self._append_log(f"[IPC:{tag}] {'Connected' if payload else 'Disconnected'}")
                if payload:
                    self.pipe_threads[tag].send_command(self.cfg)
                    self.pipe_threads[tag].send_command({"dashboard_visible": bool(self.dash_visible)})
                elif not any(self.conn_by_proc.values()):
                    self.stats_by_proc.clear()
                    self._reset_telemetry()
                self._refresh_status_indicators()
            elif kind == "LOG":
                self._append_log(str(payload))
            elif kind == "DASH":
                self.dash_visible = payload
                self._send_to_driver({"dashboard_visible": bool(payload)})
            elif kind == "STEAMVR_CONNECTED":
                ok, msg = sync_steamvr_autolaunch(bool(self.cfg.get("autolaunch_steamvr", True)))
                if ok:
                    self._append_log(f"[SteamVR] Synced manifest ({msg})")
                self._apply_render_scale()
            elif kind == "GPU_CHECK":
                self._on_gpu_check_done(*payload)
            elif kind == "SR_VERIFY":  # tag: the dialog it belongs to; a closed one's messages are dropped
                if self._sr_verify is tag:
                    tag.on_message(payload)
            elif kind == "REPORT":
                self._on_report_done(payload)
            elif kind == "HUD_READY":
                self._vr_hud_overlay, self._vr_hud_handle = payload if payload else (None, None)
                self._vr_hud_visible = False
            elif kind == "STEAMVR_QUIT":
                self._append_log("[SteamVR] Quit event received.")
                if "--autolaunched" in sys.argv or bool(self.cfg.get("exit_with_steamvr", True)):
                    self._on_close()
                    return
            elif kind == "STATS":
                self.stats_by_proc[tag] = payload
                dirty_stats = True
        if dirty_stats:
            self._update_telemetry()
        self.after(100, self._poll_queue)

    def _reset_telemetry(self):
        self.lbl_fg_fps.configure(text="--- / ---")
        self.lbl_fg_ms.configure(text="--- ms")
        self.lbl_sr_res.configure(text="---×--- → ---×---")
        self.lbl_sr_ms.configure(text="--- ms")

    def _active_stats(self) -> dict | None:
        """The process whose DirectMode component is in use (vrcompositor normally, vrserver otherwise)."""
        st = self.stats_by_proc.get("vrcompositor")
        if not st or st.get("comp_kind", 0) == 0:
            srv = self.stats_by_proc.get("vrserver")
            if srv and (not st or srv.get("comp_kind", 0) > 0):
                st = srv
        return st

    def _update_telemetry(self):
        st = self._active_stats()
        if not st:
            self._reset_telemetry()
            return

        ofps = float(st.get("out_present_fps", 0.0))
        pfps = float(st.get("present_fps", 0.0))
        fg_ms = float(st.get("fg_ms", 0.0))
        self.lbl_fg_fps.configure(text=f"{ofps:.0f} / {pfps:.0f}" if ofps > 0 else "--- / ---")
        self.lbl_fg_ms.configure(text=f"{fg_ms:.2f} ms" if fg_ms > 0 else "--- ms")

        sr_on = bool(self.var_sr_enabled.get())
        rec_w, rec_h = int(st.get("rec_w", 0)), int(st.get("rec_h", 0))
        w, h = int(st.get("w", 0)), int(st.get("h", 0))
        side = math.sqrt(max(0.25, min(1.0, self._current_scale())))  # the scale is a pixel-count ratio
        if rec_w > 0 and rec_h > 0:
            in_w = max(64, int(round(rec_w * side)) & ~1)
            in_h = max(64, int(round(rec_h * side)) & ~1)
            res_txt = f"{in_w}×{in_h} → {rec_w}×{rec_h}" if sr_on else f"{in_w}×{in_h}"
        elif w > 0 and h > 0:
            if sr_on:
                out_w = int(st.get("sr_out_w", 0)) or int(round(w / side))
                out_h = int(st.get("sr_out_h", 0)) or int(round(h / side))
                res_txt = f"{w}×{h} → {out_w}×{out_h}"
            else:
                res_txt = f"{w}×{h}"
        else:
            res_txt = "---×--- → ---×---"
        self.lbl_sr_res.configure(text=res_txt)

        sr_ms = float(st.get("sr_ms", 0.0))
        self.lbl_sr_ms.configure(text=f"{sr_ms:.2f} ms" if sr_ms > 0 else "--- ms")

    def _tick_hud_overlay(self):
        ov, h = self._vr_hud_overlay, self._vr_hud_handle
        if ov is not None and h:
            try:
                import openvr
                if self.var_hud_overlay.get():
                    c_arr, w, ht = render_hud_rgba(
                        bool(self.var_fg_enabled.get()), self.lbl_fg_fps.cget("text"), self.lbl_fg_ms.cget("text"),
                        bool(self.var_sr_enabled.get()), self.lbl_sr_res.cget("text"), self.lbl_sr_ms.cget("text"),
                    )
                    dll = _get_hud_tex_dll()
                    tex_ptr = dll.af_hud_init(w, ht) if dll else None
                    if tex_ptr and dll.af_hud_update(c_arr, w, ht):
                        tex = openvr.Texture_t()
                        tex.handle = ctypes.c_void_p(tex_ptr)
                        tex.eType = openvr.TextureType_DirectX
                        tex.eColorSpace = openvr.ColorSpace_Auto
                        ov.setOverlayTexture(h, tex)
                    else:
                        ov.setOverlayRaw(h, c_arr, w, ht, 4)
                    if not self._vr_hud_visible:
                        ov.showOverlay(h)
                        self._vr_hud_visible = True
                elif self._vr_hud_visible:
                    ov.hideOverlay(h)
                    self._vr_hud_visible = False
            except Exception:
                pass
        self.after(500, self._tick_hud_overlay)

    def _on_close(self):
        if self._sr_verify:
            self._sr_verify.close(app_closing=True)
        if _HUD_TEX_DLL is not None:
            try:
                _HUD_TEX_DLL.af_hud_shutdown()
            except Exception:
                pass
        if "saved_steamvr_supersample" in self.cfg:
            sync_steamvr_supersample(False, 1.0, self.cfg)
        self.stop_ev.set()
        self.destroy()


# ---------------------------------------------------------------------------
# Console checks (--selftest / --screenshot)
# ---------------------------------------------------------------------------
def _save_hwnd_png(hwnd: int, path: Path):
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return
    hdc_win = user32.GetWindowDC(hwnd)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    old = gdi32.SelectObject(hdc_mem, hbmp)
    user32.PrintWindow(hwnd, hdc_mem, 2)  # PW_RENDERFULLCONTENT

    bmi = _bgra32_header(w, h)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
    gdi32.SelectObject(hdc_mem, old)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(hwnd, hdc_win)

    raw = buf.raw
    stride = w * 4
    # the window rectangle includes Windows' invisible resize border, black in the picture
    vis = wintypes.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), 9, ctypes.byref(vis), ctypes.sizeof(vis)) == 0:  # EXTENDED_FRAME_BOUNDS
        x0, y0 = max(0, vis.left - rect.left), max(0, vis.top - rect.top)
        w, h = min(w - x0, vis.right - vis.left), min(h - y0, vis.bottom - vis.top)
    else:
        x0 = y0 = 0
    alpha_row = b"\xff" * w
    rows = []
    for y in range(h):
        row = raw[(y0 + y) * stride + x0 * 4:][:w * 4]
        rgba = bytearray(w * 4)
        rgba[0::4] = row[2::4]
        rgba[1::4] = row[1::4]
        rgba[2::4] = row[0::4]
        rgba[3::4] = alpha_row
        rows.append(b"\x00" + bytes(rgba))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _pump(app: ctk.CTk, wait: float = 0.15):
    app.update()
    time.sleep(wait)
    app.update()


def _run_report(app: AmplifiedFramesWindow):
    """Create, as the button does, until the finished page is up."""
    app._on_report_create()
    end = time.time() + 20
    while not app.pages["ReportDone"].winfo_ismapped():
        if time.time() > end:
            raise RuntimeError("no report: " + app.lbl_report_note.cget("text"))
        _pump(app, 0.05)
    _pump(app)


@contextlib.contextmanager
def _own_folder():
    """The checks use an empty data folder: default settings, and nothing is written to the user's. They never talk to
    SteamVR either: openvr.init starts it when it is not running, and the app writes its settings."""
    global AF_DIR, CONFIG_PATH, GPU_CHECK_PATH, _is_steamvr_running
    real = AF_DIR, CONFIG_PATH, GPU_CHECK_PATH, _is_steamvr_running
    _is_steamvr_running = lambda: False
    with tempfile.TemporaryDirectory() as tmp:
        AF_DIR, CONFIG_PATH, GPU_CHECK_PATH = Path(tmp), Path(tmp) / "config.json", Path(tmp) / "gpu_check.json"
        try:
            yield Path(tmp)
        finally:
            AF_DIR, CONFIG_PATH, GPU_CHECK_PATH, _is_steamvr_running = real


@contextlib.contextmanager
def _sample_matrix_checks(app: AmplifiedFramesWindow):
    """Yields play(state, reason): the popup as after such a check, without running one; state None leaves it running."""
    global MatrixCheck, _is_process_running
    real = MatrixCheck, _is_process_running

    made: list = []

    class Sample:
        def __init__(self, cfg, progress, done):
            self.progress, self.done, self.cancelled = progress, done, False
            made.append(self)

        def cancel(self):
            self.cancelled = True

    def store(state: str, reason: str = ""):
        GPU_CHECK_PATH.write_text(json.dumps({"gpus": [{
            "name": "Sample GPU", "sr": "compat", "reason": "", "matrix": state, "matrix_reason": reason, "matrix_ms": 0.71,
            "compat_ms": 0.65, "fg": True, "fg_reason": ""}]}), encoding="utf-8")

    def play(state: str | None, reason: str = "") -> SrVerifyDialog:
        app._on_sr_path_chosen("matrix")
        dlg = app._sr_verify
        dlg.on_message(0.42)
        if state is not None:
            store(state, reason)
            dlg.on_message((0, "Sample GPU: matrix " + state))
        _pump(app, 0.1)
        return dlg

    MatrixCheck, _is_process_running = Sample, lambda name: False
    play.store = store
    play.made = made
    try:
        yield play
    finally:
        MatrixCheck, _is_process_running = real


SAMPLE_WRONG = "1286400 of 5529600 values wrong in frame 344, after 3.8 s"


# RX 7800 XT at 2688 x 2688 per eye, Render Scale 100%: VRChat (driver log of 2026-12-30), fg_ms from af_interop_test --fgsrlive
SAMPLE_STATS = {"comp_kind": 1, "out_present_fps": 90.0, "present_fps": 45.0, "rec_w": 2688, "rec_h": 2688, "w": 2688, "h": 2688,
                "fg_ms": 2.04, "sr_ms": 2.70}


def run_screenshots(out_dir: Path) -> int:
    """<out_dir>/<language>/*.png of every page; main.png shows SAMPLE_STATS as if SteamVR were running."""
    with _own_folder():
        app = AmplifiedFramesWindow()
        _pump(app, 0.25)
        hwnd = ctypes.windll.user32.GetParent(app.winfo_id())
        for lang in ("en", "ja"):
            out = out_dir / lang
            app._set_language(lang)
            app.conn_by_proc["vrserver"], app.stats_by_proc["vrserver"] = True, SAMPLE_STATS
            app._update_telemetry()
            app._refresh_status_indicators()
            app.driver_banner.grid_forget()
            for tab in app.TABS:
                app._select_tab(tab)
                _pump(app)
                _save_hwnd_png(hwnd, out / f"{tab.lower()}.png")
            app._select_tab("Options")
            with _sample_matrix_checks(app) as play:
                play.store("")
                app._show_gpu_check()
                for i, y in ((1, 0.0), (2, 0.33), (3, 0.66), (4, 1.0)):
                    app.pages["Options"]._parent_canvas.yview_moveto(y)
                    _pump(app)
                    if i > 1:
                        _save_hwnd_png(hwnd, out / f"options_{i}.png")
                for state, reason in ((None, ""), ("ok", ""), ("wrong", SAMPLE_WRONG), ("failed", "no answer in time"), ("slow", ""),
                                      ("unsupported", "")):
                    app.cfg["sr_path"] = "compat"
                    dlg = play(state, reason)
                    _pump(app, 0.3)
                    _save_hwnd_png(ctypes.windll.user32.GetParent(dlg.winfo_id()), out / f"matrix_{state or 'running'}.png")
                    dlg.close()
                app.cfg["sr_path"] = "compat"
                real, bug_report.nvidia_driver = bug_report.nvidia_driver, lambda name: "616.92"
                for state, reason in (("wrong", SAMPLE_WRONG), ("failed", "no answer in time")):
                    dlg = play(state, reason)
                    _pump(app, 0.3)
                    _save_hwnd_png(ctypes.windll.user32.GetParent(dlg.winfo_id()), out / f"matrix_{state}_old_driver.png")
                    dlg.close()
                bug_report.nvidia_driver = real
                real, globals()["_is_process_running"] = _is_process_running, lambda name: True
                dlg = play("ok")
                _pump(app, 0.3)
                _save_hwnd_png(ctypes.windll.user32.GetParent(dlg.winfo_id()), out / "matrix_ok_steamvr.png")
                dlg.close()
                globals()["_is_process_running"] = real
                app.cfg["sr_path"] = "compat"
                app._on_gpu_check_done(0, "Sample GPU" + MATRIX_DUE)
                _pump(app, 0.3)
                _save_hwnd_png(ctypes.windll.user32.GetParent(app._sr_verify.winfo_id()), out / "matrix_confirm.png")
                app._sr_verify.close()
                real_proc = globals()["_is_process_running"]
                globals()["_is_process_running"] = lambda name: True
                try:
                    app._on_gpu_check_done(0, "Sample GPU" + MATRIX_DUE)
                    _pump(app, 0.3)
                    _save_hwnd_png(ctypes.windll.user32.GetParent(app._sr_verify.winfo_id()), out / "matrix_confirm_steamvr.png")
                    app._sr_verify.close()
                finally:
                    globals()["_is_process_running"] = real_proc
                app._on_gpu_check_done(0, "Sample GPU" + MATRIX_DUE)
                app._sr_verify.buttons.winfo_children()[-1].invoke()  # Test Now
                app._sr_verify.on_message(0.42)
                _pump(app, 0.3)
                _save_hwnd_png(ctypes.windll.user32.GetParent(app._sr_verify.winfo_id()), out / "matrix_auto.png")
                app._sr_verify.close()
                app.cfg["sr_path"] = "compat"
                app._sync_ui_from_config()
            app._select_tab("Report")
            for box, text in ((app.txt_report_problem, "SR を有効にすると、ときどき市松模様の黒い四角が出る。"),
                              (app.txt_report_condition, "VRChat、SR 100%、FG 2x")):
                box.delete("1.0", "end")
                box.insert("1.0", text)
            app.var_report_frequency.set(tr(app.REPORT_FREQUENCIES[3]))
            _pump(app)
            _save_hwnd_png(hwnd, out / "report.png")
            _run_report(app)
            _save_hwnd_png(hwnd, out / "report_done.png")
        app._on_close()
    print(f"SCREENSHOTS OK: {out_dir}")
    return 0


def _selftest_auto_matrix(app: AmplifiedFramesWindow, play, saved):
    """The check that starts by itself: when it asks, and that it leaves the user's choice alone."""
    global _is_process_running
    due = "Sample GPU: checking\nSample GPU" + MATRIX_DUE

    def finish(state: str):
        play.store(state)
        app._sr_verify.on_message((0, "Sample GPU: matrix " + state))

    def raw() -> dict:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def keys() -> dict:
        r = raw()
        return {k: r.get(k) for k in ("sr_path", "sr_path_manual", "sr_check_pending")}

    def assert_confirm(dlg):
        app.update()
        assert dlg and app._sr_verify is dlg and dlg.auto and dlg.check is None and not dlg.row_bar.winfo_ismapped()
        assert len(dlg.buttons.winfo_children()) == 2 and dlg.buttons.winfo_children()[-1].cget("text") == "Test Now"

    def reset_compat():
        if app._sr_verify:
            app._sr_verify.close(app_closing=True)
        app._sr_reverify = False
        app.var_sr_path.set("compatibility")
        app._on_sr_path_chosen("compatibility")  # clears sr_check_pending and sets sr_path_manual
        app.cfg["sr_path_manual"] = False
        save_config(app.cfg)

    def close_app_via_steamvr() -> list:
        ended, real = [], (app.destroy, app.stop_ev)
        app.destroy, app.stop_ev = lambda: ended.append(1), threading.Event()
        try:
            app.msg_q.put(("STEAMVR_QUIT", None, True))
            app._poll_queue()
        finally:
            app.destroy, app.stop_ev = real
        return ended

    # first start or something changed: asks first, and once Test Now is pressed it runs once and matrix when all is well;
    # the same while SteamVR is running
    for steamvr in (False, True):
        _is_process_running = lambda name: steamvr  # _sample_matrix_checks puts the real one back
        reset_compat()
        play.store("")  # another graphics driver
        app._on_gpu_check_done(0, due)
        dlg = app._sr_verify
        assert_confirm(dlg)
        assert ("SteamVR" in dlg.lbl_text.cget("text")) == steamvr
        # Not Now starts nothing and leaves the config untouched (no cancel log): asked again next time
        before = keys()
        log_before, made_before = app.txt_log.get("1.0", "end"), len(play.made)
        not_now = dlg.buttons.winfo_children()[0]
        assert not_now.cget("text") == "Not Now"
        not_now.invoke()
        app.update()
        assert app._sr_verify is None and not dlg.winfo_exists() and keys() == before
        assert "cancelled" not in app.txt_log.get("1.0", "end")[len(log_before):] and len(play.made) == made_before
        # a second _on_gpu_check_done while the confirm dialog is open keeps the same dialog and starts nothing
        app._on_gpu_check_done(0, due)
        dlg = app._sr_verify
        assert_confirm(dlg)
        app._on_gpu_check_done(0, due)
        assert app._sr_verify is dlg
        assert_confirm(dlg)
        # X (the WM_DELETE_WINDOW protocol handler) and Escape each close the question cleanly
        log_before, made_before = app.txt_log.get("1.0", "end"), len(play.made)
        dlg.tk.eval(str(dlg.tk.call("wm", "protocol", dlg._w, "WM_DELETE_WINDOW")))
        app.update()
        assert app._sr_verify is None and not dlg.winfo_exists() and keys() == before
        assert "cancelled" not in app.txt_log.get("1.0", "end")[len(log_before):] and len(play.made) == made_before
        app._on_gpu_check_done(0, due)
        dlg = app._sr_verify
        assert_confirm(dlg)
        log_before, made_before = app.txt_log.get("1.0", "end"), len(play.made)
        dlg.focus_force()  # a key press goes to the focused window, as the modal popup has in real use
        _pump(app, 0.06)
        dlg.event_generate("<Escape>")
        _pump(app, 0.05)
        assert app._sr_verify is None and not dlg.winfo_exists() and keys() == before
        assert "cancelled" not in app.txt_log.get("1.0", "end")[len(log_before):] and len(play.made) == made_before
        # a closed confirm dialog ignores _start_check and late results
        dlg._start_check()
        assert len(play.made) == made_before
        play.store("ok")
        app.msg_q.put(("SR_VERIFY", dlg, (0, "late")))
        app._poll_queue()
        assert app._sr_verify is None and saved("sr_path") == "compat"
        # Test Now: starts one MatrixCheck with the progress bar and Cancel; further _start_check calls are no-ops
        reset_compat()
        play.store("")
        app._on_gpu_check_done(0, due)
        dlg = app._sr_verify
        assert_confirm(dlg)
        log_before, made_before = app.txt_log.get("1.0", "end"), len(play.made)
        dlg.buttons.winfo_children()[-1].invoke()
        dlg._start_check()
        dlg._start_check()
        dlg.update()
        assert dlg.check and dlg.check is play.made[-1] and len(play.made) == made_before + 1
        assert app.txt_log.get("1.0", "end")[len(log_before):].count("Verifying the matrix path.") == 1
        assert dlg.row_bar.winfo_ismapped() and dlg.lbl_title.cget("text") == "Checking the matrix path..."
        assert len(dlg.buttons.winfo_children()) == 1 and dlg.buttons.winfo_children()[0].cget("text") == "Cancel"
        for _ in range(12):
            dlg.on_message(0.5)
        app._on_gpu_check_done(0, due)
        assert app._sr_verify is dlg and not dlg.check.cancelled
        old_done = dlg
        finish("ok")
        assert saved("sr_path") == "matrix" and ("restart SteamVR" in dlg.lbl_text.cget("text")) == steamvr
        dlg.close()
        # nothing to check: the stored result fits
        app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix ok)")
        assert app._sr_verify is None and saved("sr_path") == "matrix"
        app.var_sr_path.set("compatibility")  # as the menu does
        app._on_sr_path_chosen("compatibility")
        assert saved("sr_path") == "compat"
        new_dlg = play(None)  # a newer manual check running; a late result from the old dialog must not touch it
        app.msg_q.put(("SR_VERIFY", old_done, (0, "Sample GPU: matrix wrong")))
        app._poll_queue()
        assert app._sr_verify is new_dlg and new_dlg.check and not new_dlg.check.cancelled and saved("sr_path") == "compat"
        new_dlg.close()
    _is_process_running = lambda name: False
    # the reverify hint hidden while the confirm dialog is open appears after Not Now closes it
    reset_compat()
    app.var_sr_path.set("matrix")
    app.cfg["sr_path"] = "matrix"
    save_config(app.cfg)
    play.store("")  # the stored result no longer fits
    app._on_gpu_check_done(0, due)
    dlg = app._sr_verify
    assert_confirm(dlg)
    assert app._sr_reverify and "updated" not in app.lbl_gpu_check.cget("text")
    dlg.buttons.winfo_children()[0].invoke()  # Not Now
    app.update()
    assert app._sr_verify is None and "updated" in app.lbl_gpu_check.cget("text")
    reset_compat()
    # the app ends while still asking: nothing was cancelled and nothing is pending, yet the next start asks again (MATRIX_DUE)
    play.store("")
    app._on_gpu_check_done(0, due)
    dlg = app._sr_verify
    assert_confirm(dlg)
    assert close_app_via_steamvr()
    assert app._sr_verify is None and "sr_check_pending" not in raw()
    # the app ends during the check (with SteamVR, for example): again at the next start, until there is a result
    app._on_gpu_check_done(0, due)
    dlg = app._sr_verify
    assert_confirm(dlg)
    dlg._start_check()
    check = dlg.check
    assert close_app_via_steamvr()
    assert check.cancelled and app._sr_verify is None and saved("sr_check_pending")
    play.store("failed", "the check did not finish")
    app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix failed)")
    assert_confirm(app._sr_verify)  # sr_check_pending asks first too
    app._sr_verify._start_check()
    finish("wrong")
    assert saved("sr_path") == "compat" and "sr_check_pending" not in raw()
    app._sr_verify.close()
    # pending true + Test Now + user Cancel: pending is cleared and it does not prompt again on its own
    reset_compat()
    app.cfg["sr_check_pending"] = True
    save_config(app.cfg)
    play.store("")
    app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix failed)")
    dlg = app._sr_verify
    assert_confirm(dlg)
    dlg.buttons.winfo_children()[-1].invoke()  # Test Now
    check = dlg.check
    assert check
    dlg.buttons.winfo_children()[0].invoke()  # Cancel
    app.update()
    assert check.cancelled and app._sr_verify is None and "sr_check_pending" not in raw() and saved("sr_path") == "compat"
    play.store("failed", "the check did not finish")
    app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix failed)")
    assert app._sr_verify is None
    # pending true + the app closes during the running check: pending stays true
    reset_compat()
    app.cfg["sr_check_pending"] = True
    save_config(app.cfg)
    play.store("")
    app._on_gpu_check_done(0, due)
    dlg = app._sr_verify
    assert_confirm(dlg)
    dlg._start_check()
    check = dlg.check
    assert close_app_via_steamvr()
    assert check.cancelled and app._sr_verify is None and saved("sr_check_pending")
    # pending true + Not Now: pending stays true, and the next check without MATRIX_DUE opens confirm again
    app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix failed)")
    dlg = app._sr_verify
    assert_confirm(dlg)
    dlg.buttons.winfo_children()[0].invoke()  # Not Now
    app.update()
    assert app._sr_verify is None and saved("sr_check_pending")
    app._on_gpu_check_done(0, "Sample GPU: up to date (sr compat, matrix failed)")
    dlg = app._sr_verify
    assert_confirm(dlg)
    dlg.focus_force()
    _pump(app, 0.06)
    dlg.event_generate("<Escape>")  # Esc in confirm also leaves an old pending flag alone
    _pump(app, 0.05)
    assert app._sr_verify is None and saved("sr_check_pending")
    # choosing compatibility while an auto confirm is open closes the question and keeps compatibility + manual
    reset_compat()
    app.cfg["sr_check_pending"] = True
    save_config(app.cfg)
    play.store("")
    app._on_gpu_check_done(0, due)
    old = app._sr_verify
    assert_confirm(old)
    app.var_sr_path.set("compatibility")  # as the menu does
    app._on_sr_path_chosen("compatibility")
    assert app._sr_verify is None and not old.winfo_exists()
    assert saved("sr_path") == "compat" and saved("sr_path_manual") and "sr_check_pending" not in raw()
    # choosing matrix while an auto confirm is open closes it and leaves exactly one running manual dialog
    reset_compat()
    app._on_gpu_check_done(0, due)
    old = app._sr_verify
    assert_confirm(old)
    made_before = len(play.made)
    app._on_sr_path_chosen("matrix")
    new = app._sr_verify
    assert new and new is not old and not new.auto and new.check is not None and not old.winfo_exists()
    assert len(play.made) == made_before + 1 and saved("sr_path") == "compat"
    # compatibility chosen by the user stays; choosing matrix lifts that
    app._on_sr_path_chosen("compatibility")
    app._on_gpu_check_done(0, due)
    assert app._sr_verify is None and not new.winfo_exists() and saved("sr_path_manual") and saved("sr_path") == "compat"
    play("ok").close()
    assert not saved("sr_path_manual") and saved("sr_path") == "matrix"
    # manual choice of matrix still starts at once without asking
    app.cfg["sr_path"] = "compat"
    app._on_sr_path_chosen("matrix")
    assert app._sr_verify and not app._sr_verify.auto and app._sr_verify.check is not None
    app._sr_verify.close()


def run_selftest() -> int:
    i18n.check(Path(__file__))
    with _own_folder() as tmp:
        app = AmplifiedFramesWindow()
        app._set_language("en")
        app.update()
        for tab in ("Log", "Options", "Main"):
            app._select_tab(tab)
            app.update()
        def saved(key: str):
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))[key]

        # the matrix path: only a check that found no problem switches the setting
        assert app.cfg["sr_path"] == "compat"
        app._on_setting_changed()
        with _sample_matrix_checks(app) as play:
            for state in ("wrong", "failed", "slow", "unsupported"):
                dlg = play(state, SAMPLE_WRONG)
                assert saved("sr_path") == "compat" and app.var_sr_path.get() == "compatibility" and dlg.winfo_ismapped()
                assert not dlg.row_bar.winfo_ismapped() and len(dlg.buttons.winfo_children()) == (2 if state in ("wrong", "failed") else 1)
                if state == "wrong":
                    dlg.buttons.winfo_children()[1].invoke()
                    app.update()
                    assert app.pages["Report"].winfo_ismapped() and SAMPLE_WRONG in app.txt_report_problem.get("1.0", "end")
                    app.txt_report_problem.delete("1.0", "end")
                    app.txt_report_condition.delete("1.0", "end")
                else:
                    dlg.close()
                assert app._sr_verify is None
            real = bug_report.nvidia_driver
            for version, old in (("616.92", True), ("621.46", True), ("621.47", False), ("630.10", False), ("", False)):
                bug_report.nvidia_driver = lambda name, v=version: v
                for state in ("wrong", "failed"):
                    dlg = play(state, SAMPLE_WRONG)
                    assert (NVIDIA_GOOD_DRIVER in dlg.lbl_text.cget("text")) == old and saved("sr_path") == "compat"
                    assert len(dlg.buttons.winfo_children()) == (1 if old else 2)
                    dlg.close()
            bug_report.nvidia_driver = real
            dlg = play(None)
            check = dlg.check
            dlg.close()
            app.msg_q.put(("SR_VERIFY", dlg, (0, "late")))  # a closed popup's result changes nothing
            play.store("ok")
            app._poll_queue()
            assert check.cancelled and saved("sr_path") == "compat"
            play("ok").close()
            assert saved("sr_path") == "matrix" and app.var_sr_path.get() == "matrix"
            app._on_gpu_check_done(0, "up to date")
            assert saved("sr_path") == "matrix"
            play.store("")  # another graphics driver
            app._on_gpu_check_done(0, "checking")
            assert saved("sr_path") == "compat" and "updated" in app.lbl_gpu_check.cget("text")
            _selftest_auto_matrix(app, play, saved)
        bug_report.selftest(tmp)  # leaves the synthetic logs
        app._on_report_bug()
        app._on_report_create()
        assert not app.pages["ReportDone"].winfo_ismapped() and "Please" in app.lbl_report_note.cget("text")
        app.txt_report_problem.insert("1.0", "p")
        app.txt_report_condition.insert("1.0", "c")
        app.var_report_frequency.set(tr(app.REPORT_FREQUENCIES[1]))
        # the language changes under a half-written report, by the menu
        app._append_log("a line")
        app.var_language.set(i18n.LANGUAGES["ja"])
        app._on_language_changed()
        app.update()
        assert json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["ui_language"] == "ja" and i18n.language() == "ja"
        assert app.pages["Report"].winfo_ismapped() and "a line" in app.txt_log.get("1.0", "end")
        assert app.txt_report_problem.get("1.0", "end-1c") == "p" and app.var_report_frequency.get() == "毎回"
        _run_report(app)
        body = app.txt_report_body.get("1.0", "end-1c")
        assert body == app._report.body and app._report.zip_path.is_file() and "毎回 / Always" in body
        app.txt_report_body.insert("1.0", "edited ")
        app._set_language("en")
        app.update()
        assert app.pages["ReportDone"].winfo_ismapped() and app.txt_report_body.get("1.0", "end-1c") == "edited " + body
        app._on_close()
    print("SELFTEST OK: every tab in both languages, bug report built.")
    return 0


def main():
    if "--selftest" in sys.argv:
        raise SystemExit(run_selftest())
    if "--screenshot" in sys.argv:
        idx = sys.argv.index("--screenshot")
        out_dir = Path(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else Path("scratch_ui")
        raise SystemExit(run_screenshots(out_dir))
    app = AmplifiedFramesWindow()
    app.auto_enable_driver()
    app.start_gpu_check()
    app.mainloop()


if __name__ == "__main__":
    main()
