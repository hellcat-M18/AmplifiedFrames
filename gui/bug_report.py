"""The bug report behind the GUI's "Report Bug" page: what the user wrote, this PC's hardware and versions, and the
driver logs of the last minutes, as one text for a GitHub issue plus a zip with the complete logs of that time.

Nothing is sent from here. User folders and device serial numbers are replaced in everything that is written.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import hashlib
import json
import os
import platform
import re
import sys
import urllib.parse
import winreg
import zipfile
from ctypes import wintypes
from pathlib import Path

REPO_URL = "https://github.com/hellcat-M18/AmplifiedFrames"
MAX_BODY = 60000  # GitHub takes 65536 characters
HEAD_LINES = 45   # the start of a log (GPU, devices, resolutions) is kept whatever the time

_TIME = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\.(\d{3})\]")
# Lines the driver writes all the time; thinned out first when the text gets too long
_PERIODIC = re.compile(r"\] (DIAG |FGLAT |SRIO |GetFrameTiming|D3D12Stage: Vulkan|TIMELINE)")


# Written once, at the start: which way the models run. Always in the text, however long the log is
_KEY = re.compile(r"\] (VkSr: (SR path|queue family|this model was not verified)|D3D11Bridge initialized|SteamVR resolution)")
_SR_PATH = re.compile(r"\] VkSr: SR path (.+)")


# ---------------------------------------------------------------------------
# Private strings
# ---------------------------------------------------------------------------
_USER_DIR = re.compile(r"([A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+)[^\\/\"'<>|:*?\r\n]+", re.I)
_QUOTED_DEVICE = re.compile(r"(?:serial=|HMD )'([^']*)'")
_SERIAL = re.compile(r"LHR-\w+|(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{6,}")


def make_masker(texts: list[str], home: str, app_dir: str):
    """A function that takes the private strings out of a text. Serial numbers are found where the logs name devices, and
    replaced everywhere."""
    serials = set()
    for t in texts:
        for name in set(_QUOTED_DEVICE.findall(t)):
            serials.update(_SERIAL.findall(name.split("_")[0]))
    folders = []
    for path, label in ((app_dir, "<app>"), (home, "<home>")):
        if len(path) > 3:
            for form in {path, path.replace("\\", "\\\\"), path.replace("\\", "/")}:
                folders.append((re.compile(re.escape(form) + r"(?![^\\/\"'\s,;)\]])", re.I), label))

    def mask(text: str) -> str:
        for pat, label in folders:
            text = pat.sub(lambda _m, s=label: s, text)
        text = _USER_DIR.sub(lambda m: m.group(1) + "<user>", text)
        for s in sorted(serials, key=len, reverse=True):
            text = text.replace(s, "<serial>")
        return text

    return mask


# ---------------------------------------------------------------------------
# Hardware & versions
# ---------------------------------------------------------------------------
def _reg(path: str, name: str):
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _file_version(path: Path) -> str:
    try:
        ver = ctypes.WinDLL("version")
        size = ver.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return ""
        buf = ctypes.create_string_buffer(size)
        ptr, n = ctypes.c_void_p(), wintypes.UINT()
        if not ver.GetFileVersionInfoW(str(path), 0, size, buf) or \
                not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(n)):
            return ""
        ms, ls = ctypes.cast(ptr, ctypes.POINTER(wintypes.DWORD * 4)).contents[2:4]
        return f"{ms >> 16}.{ms & 0xffff}.{ls >> 16}.{ls & 0xffff}"
    except (OSError, ValueError):
        return ""


_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def _nvidia_version(driver: str) -> str:
    d = driver.replace(".", "")[-5:]  # 32.0.15.9186 -> 591.86
    return f"{d[:3]}.{d[3:]}"


def nvidia_driver(name: str) -> str:
    """The NVIDIA driver of the GPU with this name, "616.92"; "" for other makers or when it is not found."""
    if "nvidia" not in name.lower():
        return ""
    keys = [rf"{_DISPLAY_CLASS}\{i:04d}" for i in range(32)]
    found = [_nvidia_version(str(_reg(k, "DriverVersion") or "")) for k in keys if _reg(k, "DriverDesc") == name]
    return max((v for v in found if re.fullmatch(r"\d{3}\.\d\d", v)), default="")  # an entry of an older card slot may be left


def _gpus() -> list[str]:
    out = []
    for i in range(32):
        key = rf"{_DISPLAY_CLASS}\{i:04d}"
        if not str(_reg(key, "MatchingDeviceId") or "").lower().startswith("pci\\"):
            continue  # virtual displays
        name, driver = _reg(key, "DriverDesc"), _reg(key, "DriverVersion")
        amd, mem = _reg(key, "RadeonSoftwareVersion"), _reg(key, "HardwareInformation.qwMemorySize")
        txt = f"{name}, driver {driver}"
        if amd:
            txt += f" (Adrenalin {amd})"
        elif "nvidia" in str(name).lower() and driver:
            txt += f" ({_nvidia_version(str(driver))})"
        if isinstance(mem, int) and mem > 0:
            txt += f", {mem / 2**30:.0f} GB"
        out.append(txt)
    return out


def _msaa_text(value) -> str:
    """VRChat's own number: 1 = Disabled (its log says "x1"), else the samples; no entry while never changed."""
    if value is None:
        return "no entry (VRChat's default is x4)"
    return {1: "off", 2: "x2", 4: "x4", 8: "x8"}.get(value, f"value {value}")


def vrchat_msaa() -> str:
    """VRChat's Multisample Antialiasing now. The driver cannot see it: the eye textures it gets are resolved."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\VRChat\VRChat") as k:
            try:
                return _msaa_text(winreg.QueryValueEx(k, "VRC_ADVANCED_GRAPHICS_ANTIALIASING_h4197584722")[0])
            except FileNotFoundError:
                return _msaa_text(None)
    except OSError:
        return "VRChat settings not found"


def _ram_gb() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [(f"v{i}", ctypes.c_uint64) for i in range(7)]

    m = MemoryStatus()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.v0 / 2**30


def collect_environment(app_version: str, driver_dir: Path, driver_state: str, openvr_paths: Path, vd_dir: Path,
                        gpu_check: list[str]) -> list[tuple[str, str]]:
    """(name, value) rows; a value that cannot be read is "unknown"."""
    dll = driver_dir / "bin" / "win64" / "driver_amplified_frames.dll"
    try:
        built = dt.datetime.fromtimestamp(dll.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        driver = f"{hashlib.sha256(dll.read_bytes()).hexdigest()[:12]} ({built}), {driver_state}"
    except OSError:
        driver = f"DLL not readable, {driver_state}"
    paths = _read_json(openvr_paths)
    steamvr = hmd = ""
    for d in paths.get("runtime") or []:
        try:
            steamvr = (Path(d) / "bin" / "version.txt").read_text(encoding="utf-8").strip()
            break
        except OSError:
            pass
    for d in paths.get("config") or []:
        last = _read_json(Path(d) / "steamvr.vrsettings").get("LastKnown") or {}
        hmd = " / ".join(str(last[k]) for k in ("HMDManufacturer", "HMDModel", "ActualHMDDriver") if last.get(k))
        if hmd:
            break
    others = [Path(d).name for d in paths.get("external_drivers") or [] if Path(d).name != driver_dir.name]
    nt = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    win = sys.getwindowsversion()
    cpu = _reg(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString") or platform.processor()
    hags = {2: "on", 1: "off"}.get(_reg(r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "HwSchMode"), "")
    rows = [
        ("Amplified Frames", app_version),
        ("Driver", driver),
        ("GPU", "; ".join(_gpus())),
        ("GPU check", "; ".join(" / ".join(g.splitlines()[1:]) for g in gpu_check) or "not run"),
        ("HAGS", hags),
        ("CPU / RAM", f"{str(cpu).strip()} / {_ram_gb():.0f} GB"),
        ("Windows", f"{'11' if win.build >= 22000 else '10'} {_reg(nt, 'DisplayVersion') or ''} "
                    f"({win.build}.{_reg(nt, 'UBR') or 0})"),
        ("HMD", hmd),
        ("SteamVR", steamvr),
        ("Virtual Desktop", _file_version(vd_dir.parent / "VirtualDesktop.Streamer.exe")),
        ("VRChat MSAA", vrchat_msaa()),
        ("Other SteamVR drivers", ", ".join(others) or "none"),
    ]
    return [(k, v or "unknown") for k, v in rows]


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------
class LogPart:
    """One log file: its start and the lines of the wanted time."""

    def __init__(self, name: str, head: list[str], lines: list[str], begin: dt.datetime, end: dt.datetime):
        self.name, self.head, self.lines, self.begin, self.end = name, head, lines, begin, end


def _read_lines(path: Path) -> list[str]:
    out = []
    for raw in path.read_bytes().splitlines():
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(raw.decode("mbcs", errors="replace"))  # the driver writes paths in the ANSI code page
    return out


def _line_times(lines: list[str], mtime: dt.datetime) -> list[dt.datetime | None]:
    """The lines have a time of day only: dated backwards from the file's last change."""
    out: list[dt.datetime | None] = [None] * len(lines)
    day, later = mtime.date(), None
    for i in range(len(lines) - 1, -1, -1):
        m = _TIME.match(lines[i])
        if not m:
            out[i] = later
            continue
        h, mi, s, ms = map(int, m.groups())
        t = dt.datetime.combine(day, dt.time(h, mi, s, ms * 1000))
        ref = later or mtime
        if t - ref > dt.timedelta(hours=12):  # past midnight (a little out of order is only threads)
            t -= dt.timedelta(days=1)
        elif later is None and ref - t > dt.timedelta(hours=12):
            t += dt.timedelta(days=1)
        day, out[i], later = t.date(), t, t
    return out


def collect_logs(log_dir: Path, minutes: int) -> list[LogPart]:
    """The last minutes the driver was running (not the last minutes before now), over a restart of SteamVR too."""
    files = []
    for p in log_dir.glob("driver_*.log"):
        try:
            files.append((dt.datetime.fromtimestamp(p.stat().st_mtime), p))
        except OSError:
            pass
    files.sort(reverse=True)
    parts: list[LogPart] = []
    cutoff = None
    for mtime, p in files:
        if cutoff and mtime < cutoff:
            break
        try:
            lines = _read_lines(p)
        except OSError:
            continue
        times = _line_times(lines, mtime)
        known = [t for t in times if t]
        if not known:
            continue
        if cutoff is None:
            cutoff = known[-1] - dt.timedelta(minutes=minutes)
        first = next((i for i, t in enumerate(times) if t and t >= cutoff), len(lines))
        if first == len(lines):
            continue
        head = [ln for ln in lines[:min(first, 400)] if not _PERIODIC.search(ln)][:HEAD_LINES]
        head += [ln for ln in lines[:first] if _KEY.search(ln) and ln not in head][-12:]
        parts.append(LogPart(p.name, head, lines[first:], times[first], known[-1]))
    return parts[::-1]


def _fit(lines: list[str], budget: int) -> list[str]:
    """Lines within budget characters: the _KEY lines and the first ones (a quarter at most), then events (the newest if
    even they are too long), then the periodic lines, evenly thinned over the whole time."""
    size = [len(ln) + 1 for ln in lines]
    if sum(size) <= budget:
        return lines
    keep = [False] * len(lines)
    periodic = [bool(_PERIODIC.search(ln)) for ln in lines]
    left = budget
    first = [i for i in range(min(len(lines), 400)) if not periodic[i]][:HEAD_LINES]
    for i in [i for i, ln in enumerate(lines) if _KEY.search(ln)][-12:] + first:
        if not keep[i] and size[i] <= left - budget * 3 // 4:
            keep[i] = True
            left -= size[i]
    for i in range(len(lines) - 1, -1, -1):
        if not periodic[i] and not keep[i]:
            if size[i] > left - budget // 3:  # a third stays for the periodic lines
                break
            keep[i] = True
            left -= size[i]
    kinds: dict[str, list[int]] = {}
    for i, ln in enumerate(lines):
        if periodic[i]:
            kinds.setdefault(_PERIODIC.search(ln).group(1), []).append(i)
    total = sum(size[i] for idx in kinds.values() for i in idx)
    if total:
        step = max(1, -(-total // max(1, left)))
        for idx in kinds.values():
            for i in idx[::-1][::step]:
                if size[i] <= left:
                    keep[i] = True
                    left -= size[i]
    return [ln for i, ln in enumerate(lines) if keep[i]]


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
class Report:
    def __init__(self, title: str, body: str, zip_path: Path | None):
        self.title, self.body, self.zip_path = title, body, zip_path

    @property
    def url(self) -> str:
        """The new issue page with the title filled in (the text is too long for a link)."""
        return f"{REPO_URL}/issues/new?" + urllib.parse.urlencode({"title": self.title}, quote_via=urllib.parse.quote)


def build_report(problem: str, condition: str, frequency: str, minutes: int, env: list[tuple[str, str]], cfg: dict,
                 log_dir: Path, out_dir: Path, home: str, app_dir: str) -> Report:
    parts = collect_logs(log_dir, minutes)
    mask = make_masker(["\n".join(p.head + p.lines) for p in parts], home, app_dir)
    for p in parts:
        p.head, p.lines = mask("\n".join(p.head)).split("\n"), mask("\n".join(p.lines)).split("\n")
    cfg_text = mask(json.dumps(cfg, indent=2, ensure_ascii=False))
    env = [(k, mask(v)) for k, v in env]
    paths = [m.group(1).strip() for p in parts for ln in p.head + p.lines if (m := _SR_PATH.search(ln))]
    at = next((i + 1 for i, (k, _) in enumerate(env) if k == "GPU check"), len(env))
    env.insert(at, ("SR path in use", paths[-1] if paths else "not in the log"))

    zip_path = None
    if parts:
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"af_report_{dt.datetime.now():%Y%m%d_%H%M%S}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("environment.txt", "\n".join(f"{k}: {v}" for k, v in env) + "\n")
            z.writestr("config.json", cfg_text)
            for p in parts:
                z.writestr(p.name, "\n".join([*p.head, "---- start of the period ----", *p.lines]) + "\n")

    first = next((ln.strip() for ln in problem.splitlines() if ln.strip()), "")
    title = "[Bug] " + (first if len(first) <= 60 else first[:59] + "…")
    text = [
        f"### 発生している問題 / Problem\n\n{problem.strip()}\n",
        f"### 発生条件 / When it happens\n\n{condition.strip()}\n",
        f"### 頻度 / Frequency\n\n{frequency}\n",
        "### 環境 / Environment\n\n| | |\n|---|---|",
        *("| {} | {} |".format(k, v.replace("|", "\\|")) for k, v in env),
        f"\n<details><summary>Settings</summary>\n\n```json\n{cfg_text}\n```\n</details>\n",
    ]
    body = "\n".join(text)
    if not parts:
        return Report(title, body + "\nNo driver log was found.\n", None)

    budget = max(4000, MAX_BODY - len(body) - 300 * len(parts))
    # the newest log gets what the older ones leave
    logs = []
    for n, p in enumerate(parts):
        share = budget // (len(parts) - n)
        head = _fit(p.head, share // 3)
        lines = _fit(p.lines, share - sum(len(ln) + 1 for ln in head))
        budget -= sum(len(ln) + 1 for ln in head + lines)
        cut = "" if len(lines) == len(p.lines) else f", {len(lines)} of {len(p.lines)} lines (all of them in the zip)"
        logs.append(f"\n<details><summary>{p.name}: {p.begin:%m-%d %H:%M:%S} - {p.end:%m-%d %H:%M:%S}{cut}</summary>\n\n"
                    "```text\n" + "\n".join([*head, "----", *lines]).replace("```", "'''") + "\n```\n</details>\n")
    return Report(title, body + "".join(logs), zip_path)


# ---------------------------------------------------------------------------
# Check (af_app.pyw --selftest)
# ---------------------------------------------------------------------------
def selftest(tmp: Path):
    assert _nvidia_version("32.0.16.1692") == "616.92" and nvidia_driver("AMD Radeon RX 7800 XT") == ""
    assert [_msaa_text(v) for v in (1, 4, 3)] == ["off", "x4", "value 3"] and "default" in _msaa_text(None) and vrchat_msaa()
    home, app = "C:" + r"\Users\Taro Yamada", r"D:\games\AF"
    day = dt.datetime(2026, 1, 2, 0, 20)

    def write(name: str, start: dt.datetime, end: dt.datetime, extra: list[str]):
        out, t = [f"[{start:%H:%M:%S}.000][vrserver] {x}" for x in extra], start
        while t <= end:
            out.append(f"[{t:%H:%M:%S}.000][vrserver] DIAG mode=fg+sr " + "x" * 370)
            if t.second == 0:
                out.append(f"[{t:%H:%M:%S}.000][vrserver] event {t:%H:%M}")
            t += dt.timedelta(seconds=1)
        p = tmp / name
        p.write_bytes("\n".join(out).encode("mbcs", errors="replace"))
        os.utime(p, (end.timestamp(), end.timestamp()))

    names = ["HookedTrackedDeviceAdded(serial='1ABCD5E1F12345_Controller_Left', class=2)",
             "Shim HMD '1ABCD5E1F12345' Activate(id=0) -> 0", "HookedTrackedDeviceAdded(serial='LHR-ABCDEFAB', class=3)",
             "HookedTrackedDeviceAdded(serial='Knee Right', class=3)", "model 1ABCD5E1F12345 of " + home + r"\x\y.json",
             "dll " + app + r"\driver\a.dll", "other D:" + r"\Users\someone\z"]
    write("driver_vrserver_1.log", day - dt.timedelta(hours=5), day - dt.timedelta(hours=4), ["too old"])
    write("driver_vrserver_2.log", day - dt.timedelta(minutes=60), day - dt.timedelta(minutes=15), names)  # over midnight
    write("driver_vrserver_3.log", day - dt.timedelta(minutes=10), day, names)
    env = [("GPU", "x | y"), ("Path", home + r"\a")]
    r = build_report("画面が黒い\n二行目", "c", "f", 30, env, {"real_vd_dll": home + r"\vd.dll"}, tmp, tmp / "reports", home, app)
    with zipfile.ZipFile(r.zip_path) as z:
        files = {n: z.read(n).decode("utf-8") for n in z.namelist()}
    for what, text in (("body", r.body), ("zip", "\n".join(files.values()))):
        for s in ("1ABCD5E1F12345", "LHR-ABCDEFAB", "Taro", "Yamada", "someone", r"D:\games"):
            assert s not in text, f"{what}: private string left: {s}"
        for s in ("<serial>_Controller_Left", "'Knee Right'", r"<app>\driver", "event 00:15"):
            assert s in text, f"{what}: missing {s}"
        assert "event 23:49" not in text and "event 23:51" in text, f"{what}: wrong period"
    assert "| SR path in use | not in the log |" in r.body
    assert set(files) == {"environment.txt", "config.json", "driver_vrserver_2.log", "driver_vrserver_3.log"}
    assert 40000 < len(r.body) < 65536, len(r.body)
    assert r.title == "[Bug] 画面が黒い" and len(r.url) < 2000
    long = build_report("あ" * 9000, "c", "f", 60, env, {}, tmp, tmp / "reports", home, app)
    assert len(long.body) < 65536 and len(long.title) < 80 and len(long.url) < 2000
    # the start of a log that is wholly in the period, and the path line behind a long start, are never cut
    for name, lead, minutes in (("whole", 3, 60), ("behind", 200, 5)):
        d = tmp / name
        d.mkdir()
        start = [f"start {i} " + "y" * 150 for i in range(lead)] + ["VkSr: SR path matrix (verified)"]
        out = [f"[00:00:00.000][vrserver] {x}" for x in start]
        out += [f"[00:{s // 60:02d}:{s % 60:02d}.000][vrserver] STALL {n} " + "z" * 150 for s in range(1, 1200) for n in range(2)]
        p = d / "driver_vrserver_4.log"
        p.write_text("\n".join(out), encoding="utf-8")
        os.utime(p, (day.timestamp(), day.timestamp()))
        cut = build_report("p", "c", "f", minutes, env, {}, d, tmp / "reports", home, app)
        assert len(cut.body) < 65536 and "STALL 1 " in cut.body and "[00:19:59.000]" in cut.body, name
        for s in ("start 0 ", "] VkSr: SR path matrix (verified)", "| SR path in use | matrix (verified) |"):
            assert s in cut.body, f"{name}: missing {s}"
    none = build_report("p", "c", "f", 30, env, {}, tmp / "nothing", tmp / "reports", home, app)
    assert none.zip_path is None and "No driver log" in none.body
