"""The GUI's languages. The English text in the code is the key; JA has its Japanese.

    tr("Saved & applied")            the text in the current language (English when it is missing)
    tr("Failed: {e}", e=e)           filled in after the lookup
    N_("Driver Enabled")             only marks a text that is stored in English and shown with tr() later

af_app.pyw --selftest (check()) finds texts without a translation and translations without a text.
The Log tab stays in English: it is mixed with the driver's own log.
"""
from __future__ import annotations

import ast
import ctypes
import string
from pathlib import Path

LANGUAGES = {"auto": "自動 / Auto", "ja": "日本語", "en": "English"}  # config.json "ui_language"
FONTS = {"ja": "Yu Gothic UI", "en": "Segoe UI"}

JA = {
    # sidebar
    "Main": "メイン",
    "Log": "ログ",
    "Options": "設定",
    "Report Bug": "不具合を報告",
    "● Standby (Offline)": "● 待機中（未接続）",
    "● Connected (SteamVR active)": "● 接続中（SteamVR）",
    "Saved & applied": "保存して反映しました",
    "Saved (syncs on SteamVR)": "保存済み（次回 SteamVR で反映）",
    "Accent: {accent}": "テーマカラー：{accent}",
    "Scale: 25% - 100%": "25%～100% で指定してください",
    "Copied": "コピーしました",
    "Auto-launch enabled": "自動起動を有効にしました",
    "Auto-launch disabled": "自動起動を無効にしました",
    "Restart SteamVR to apply": "SteamVR の再起動で反映",
    # main page
    "SteamVR proxy driver is currently disabled.": "SteamVR 用のドライバが無効になっています。",
    "Driver enabled. Restart SteamVR to start using it.": "ドライバを有効にしました。SteamVR を再起動すると使えます。",
    "SteamVR was not found. Start SteamVR once, then start this app again.":
        "SteamVR が見つかりません。一度起動してから、このアプリを開き直してください。",
    "Virtual Desktop Streamer was not found. Install it, then start this app again.":
        "Virtual Desktop Streamer が見つかりません。インストール後に、このアプリを開き直してください。",
    "The SteamVR driver could not be enabled: {e}": "SteamVR 用のドライバを有効にできませんでした：{e}",
    "Frame Generation does not work on this GPU: {why}": "この GPU ではフレーム生成を使えません：{why}",
    "Upscaling does not work on this GPU: {why}": "この GPU ではアップスケールを使えません：{why}",
    "Enable Driver": "有効化",
    "Frame Generation": "フレーム生成",
    "Rate": "倍率",
    "Model": "モデル",
    "FPS (Output / Game)": "FPS（出力 / ゲーム）",
    "Inference Overhead": "処理時間",
    "Upscaling": "アップスケール",
    "Render Scale": "描画解像度",
    "Per-Eye Resolution": "片目の解像度",
    "Upscale Time": "処理時間",
    "RCAS Sharpness": "シャープネス（RCAS）",
    # log page
    "Logs": "ログ",
    "Auto-scroll": "自動スクロール",
    "Snapshot": "画像を保存",
    "Load Latest": "最新を表示",
    "Open Folder": "フォルダを開く",
    "Clear": "消去",
    # options page
    "SteamVR & Driver Integration": "SteamVR とドライバ",
    "Checking...": "確認中…",
    "Disable": "無効化",
    "Driver Enabled": "ドライバ：有効",
    "Driver Enabled (External)": "ドライバ：有効（別のフォルダのもの）",
    "Driver Disabled": "ドライバ：無効",
    "SteamVR config not found": "SteamVR の設定ファイルが見つかりません",
    "Launch automatically with SteamVR": "SteamVR と一緒に起動する",
    "Close automatically when SteamVR exits": "SteamVR の終了時に一緒に閉じる",
    "Runtime Behavior": "動作",
    "FG Policy": "フレーム生成の方針",
    "Show Performance HUD in VR": "パフォーマンスオーバーレイを表示する",
    "GPU Compatibility": "GPU の対応状況",
    "Check Again": "再チェック",
    "SR Compute Path (restart SteamVR to apply)": "アップスケールの計算方法（SteamVR の再起動で反映）",
    "Checking this GPU...": "この GPU を確認しています…",
    "Not checked yet.": "まだ確認していません。",
    "The graphics driver or this app was updated, so the SR Compute Path is back to compatibility. Choose matrix again to verify it.":
        "グラフィックドライバか本ソフトが更新されたため、アップスケールの計算方法を compatibility に戻しました。matrix を選び直すと、もう一度検証します。",
    "The check failed: {problem}": "確認に失敗しました：{problem}",
    "SR: available": "アップスケール：利用可能",
    "SR: not available ({why})": "アップスケール：利用不可（{why}）",
    "FG: available": "フレーム生成：利用可能",
    "FG: not available ({why})": "フレーム生成：利用不可（{why}）",
    "Matrix path: {state}": "行列命令（matrix）：{state}",
    "not verified": "未検証",
    "verified": "検証済み",
    "not faster than compatibility mode": "互換モードより速くない",
    "gave wrong results": "計算結果に異常あり",
    "the check failed": "検証に失敗",
    "not supported": "非対応",
    "no answer in time": "時間内に応答がありませんでした",
    "the check did not finish": "検証が途中で終わりました",
    # the popup for the matrix path
    "Matrix Path Check": "行列命令（matrix）の検証",
    "Test the matrix path?": "行列命令（matrix）のテストをしますか？",
    "Check whether the faster way of upscaling works correctly on this GPU (at the first start and after updates).\nIt takes about 30 seconds. In VR, the picture may stutter during the test.\nIf it is cancelled or fails, upscaling stays in compatibility mode.":
        "このGPUで、行列命令（matrix）の計算が正しく動くか試しますか？\n約30秒かかります（初回と、ドライバなどの更新後に行います）。テスト中はVRの映像がカクつくことがあります。\n中止または失敗のときは、互換モードのまま使えます。",
    "SteamVR is running now: the picture in VR may stutter even more during the test.":
        "現在 SteamVR が起動しています。テスト中は VR の映像がさらにカクつくことがあります。",
    "Test Now": "テストする",
    "Not Now": "あとで",
    "Checking the matrix path...": "検証中…",
    "Checking whether it works correctly on this GPU. This takes about 30 seconds. In VR, the picture may stutter until it is done.":
        "この GPU で行列命令が正しく動くか確かめています（約 30 秒）。\nVR の使用中は、終わるまで映像がカクつくことがあります。",
    "Checking whether a faster way of upscaling works correctly on this GPU (at the first start and after updates). This takes about 30 seconds. In VR, the picture may stutter until it is done.":
        "この GPU で、アップスケールの速い計算方法（行列命令）が\n正しく動くか確かめています（約 30 秒）。\n初回と、ドライバなどの更新後に行います。\nVR の使用中は、終わるまで映像がカクつくことがあります。",
    "Cancel": "中止",
    "Close": "閉じる",
    "Upscaling stays in compatibility mode.": "アップスケールは互換モードのまま使えます。",
    "No problems found": "問題ありませんでした",
    "Switched to the matrix path. Please restart SteamVR to use it. Until then, upscaling runs in compatibility mode.":
        "matrix に切り替えました。\n使うには、SteamVR を再起動してください。\n再起動するまでは、互換モードで動きます。",
    "Switched to the matrix path. It is used from the next start of SteamVR.":
        "matrix に切り替えました。\n次に SteamVR を起動したときから使われます。",
    "Problem found": "異常が見つかりました",
    "The matrix path gave wrong results on this GPU.": "この GPU では、行列命令の計算結果に異常がありました。",
    "The check failed": "検証できませんでした",
    "The matrix path could not be checked ({why}).": "行列命令を検証できませんでした（{why}）。",
    "Please report it on GitHub, so that we can look into it. Report Bug fills in what the check found.":
        "原因を調べるため、GitHub の Issue で報告をお願いします。\n「不具合を報告」を押すと、検証結果が入った報告画面が開きます。",
    "A graphics driver update is recommended": "ドライバの更新をおすすめします",
    "You can keep using this app as it is: upscaling runs in compatibility mode.\n\nA slightly faster method (matrix) seems to fail because of a bug in the NVIDIA driver ({v}). Updating to {good} or later should fix it. After that, the check runs again when you start this app.":
        "このままでも使えます（アップスケールは互換モードで動きます）。\n\n少し速い計算方法（matrix）は、NVIDIA ドライバ（{v}）の\n不具合のため使えないようです。\n{good} 以降に更新すると直る見込みです。\n更新後に本ソフトを起動すると、もう一度検証します。",
    "Not faster on this GPU": "この GPU では速くなりません",
    "The matrix path works, but takes {m} ms against {c} ms in compatibility mode.":
        "行列命令は動きますが、処理時間は {m} ms で、互換モードの {c} ms より速くありません。",
    "Not supported": "非対応です",
    "This GPU or its graphics driver does not support the matrix path.":
        "この GPU またはグラフィックドライバは、行列命令に対応していません。",
    "The check of the matrix path found a problem.": "行列命令（matrix）の検証で異常が見つかりました。",
    "Options > SR Compute Path > matrix": "設定の「アップスケールの計算方法」で matrix を選んだとき",
    "Appearance": "テーマカラー",
    "Apply": "適用",
    "Quick Presets": "色の候補",
    "Invalid Color": "色の指定が正しくありません",
    "Please enter a valid 6-digit hex color (e.g. #0369A1).": "6 桁の 16 進数で入力してください（例：#0369A1）。",
    "GPU Assignment (Planned)": "GPU の割り当て（予定）",
    "Offload FG / SR inference to a secondary GPU separate from the main rendering GPU.":
        "フレーム生成とアップスケールを、描画用とは別の GPU で動かす予定の機能です。",
    "Inference GPU": "計算に使う GPU",
    "Auto (Same as Display)": "自動（表示と同じ）",
    # bug report
    "What is wrong?": "発生している問題",
    "When does it happen? (game, actions, settings)": "発生条件（ゲーム名、操作、設定など）",
    "Frequency": "頻度",
    "Select": "選択",
    "Always": "毎回",
    "Often": "よくある",
    "Sometimes": "ときどき",
    "Once": "一度だけ",
    "Logs: last": "ログ：直近",
    "{n} min": "{n} 分",
    "Hardware, versions, settings and logs are added.\nNothing is sent yet.": "構成・版・設定・ログは自動で付きます。\nまだ送信はしません。",
    "Please fill in all three fields.": "問題・発生条件・頻度をすべて入力してください。",
    "Could not create the report: {e}": "作成できませんでした：{e}",
    "Create": "作成",
    "Collecting": "収集中",
    "Report ready": "報告の準備ができました",
    "Back": "戻る",
    "1. Check the text, then press Copy & Open GitHub.": "1. 内容を確認し、「コピーして GitHub を開く」を押す",
    "2. Paste it into the page with Ctrl+V.": "2. 開いたページの本文に Ctrl+V で貼る",
    "3. Drag the log zip into the text, then submit.": "3. ログの zip を本文へドラッグして、投稿する",
    "Copy & Open GitHub": "コピーして GitHub を開く",
    "Copy": "コピーのみ",
    "Show Log Zip": "ログの zip を表示",
}

_lang = "en"


def system_language() -> str:
    """"ja" when Windows is shown in Japanese, else "en"."""
    return "ja" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x11 else "en"


def set_language(setting: str) -> str:
    """setting: a key of LANGUAGES; anything else counts as "auto". Returns the language now in use."""
    global _lang
    _lang = setting if setting in FONTS else system_language()
    return _lang


def language() -> str:
    return _lang


def ui_font() -> str:
    return FONTS[_lang]


def N_(text: str) -> str:
    return text


def tr(text: str, **values) -> str:
    s = JA.get(text, text) if _lang == "ja" else text
    return s.format(**values) if values else s


def _fields(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f is not None}


def check(*sources: Path):
    """Every tr("...") / N_("...") has its Japanese with the same {fields}, and JA has nothing else."""
    used = set()
    for src in sources:
        for n in ast.walk(ast.parse(src.read_text(encoding="utf-8-sig"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("tr", "N_"):
                if n.args and isinstance(n.args[0], ast.Constant):
                    used.add(n.args[0].value)
                assert n.func.id == "tr" and not isinstance(n.args[0], ast.JoinedStr) or isinstance(n.args[0], ast.Constant), \
                    f"{src.name}:{n.lineno}: a text built at run time cannot be looked up"
    assert not used - set(JA), f"no Japanese for: {sorted(used - set(JA))}"
    assert not set(JA) - used, f"no longer used: {sorted(set(JA) - used)}"
    for en, ja in JA.items():
        assert _fields(en) == _fields(ja), f"different fields: {en!r}"
