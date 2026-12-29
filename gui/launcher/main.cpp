#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <string>
#include <vector>

namespace {

bool FileExists(const std::wstring& path) {
    DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring DirName(const std::wstring& path) {
    size_t pos = path.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : path.substr(0, pos);
}

std::wstring JoinPath(const std::wstring& a, const std::wstring& b) {
    if (a.empty()) return b;
    wchar_t last = a.back();
    if (last == L'\\' || last == L'/') return a + b;
    return a + L"\\" + b;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR pCmdLine, int) {
    // Prevent duplicate GUI instances; bring existing window to front if already open.
    HANDLE hMutex = CreateMutexW(nullptr, TRUE, L"Local\\AmplifiedFrames_GUI_Singleton");
    if (hMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND hwnd = FindWindowW(nullptr, L"Amplified Frames");
        if (hwnd) {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
        CloseHandle(hMutex);
        return 0;
    }

    wchar_t exeBuf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, exeBuf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) {
        MessageBoxW(nullptr, L"Failed to resolve executable path.", L"Amplified Frames", MB_ICONERROR);
        return 1;
    }
    std::wstring exeDir = DirName(exeBuf);

    // Search order: packaged portable layout first, then repo checkout layout.
    std::wstring pythonExe;
    std::wstring appScript;
    std::wstring workDir = exeDir;

    std::wstring portablePy = JoinPath(exeDir, L"python\\pythonw.exe");
    std::wstring packagedScript = JoinPath(exeDir, L"gui\\af_app.pyw");
    if (FileExists(portablePy) && FileExists(packagedScript)) {
        pythonExe = portablePy;
        appScript = packagedScript;
    } else {
        // Fallback for running from build/Release/ inside repo
        std::wstring repoRoot = DirName(DirName(exeDir));
        std::wstring venvPy = JoinPath(repoRoot, L".venv\\Scripts\\pythonw.exe");
        std::wstring repoScript = JoinPath(repoRoot, L"gui\\af_app.pyw");
        if (FileExists(venvPy) && FileExists(repoScript)) {
            pythonExe = venvPy;
            appScript = repoScript;
            workDir = repoRoot;
        }
    }

    if (pythonExe.empty() || appScript.empty()) {
        MessageBoxW(
            nullptr,
            L"Could not locate pythonw.exe or gui\\af_app.pyw.\nPlease verify your installation folder.",
            L"Amplified Frames",
            MB_ICONERROR);
        return 1;
    }

    std::wstring cmd = L"\"" + pythonExe + L"\" \"" + appScript + L"\"";
    if (pCmdLine && pCmdLine[0] != L'\0') {
        cmd += L" ";
        cmd += pCmdLine;
    }

    std::vector<wchar_t> cmdBuf(cmd.begin(), cmd.end());
    cmdBuf.push_back(L'\0');

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    BOOL ok = CreateProcessW(
        pythonExe.c_str(),
        cmdBuf.data(),
        nullptr,
        nullptr,
        FALSE,
        0,
        nullptr,
        workDir.c_str(),
        &si,
        &pi);

    if (!ok) {
        MessageBoxW(nullptr, L"Failed to launch Amplified Frames UI.", L"Amplified Frames", MB_ICONERROR);
        return 1;
    }

    // Release mutex before waiting or exiting so child / future launches work cleanly,
    // actually keep it until child exits so SteamVR doesn't spawn duplicates.
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    CloseHandle(pi.hProcess);
    if (hMutex) CloseHandle(hMutex);
    return 0;
}
