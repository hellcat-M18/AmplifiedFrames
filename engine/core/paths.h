// Paths as 8-bit text are UTF-8 in this project. std::ifstream(std::string), fopen and the ...A functions read them in
// the Windows code page instead, so a folder with e.g. a Japanese name was not found (2026-12-31: no SR and no FG when
// the zip was extracted into one). Open every file through pathOf().
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <filesystem>
#include <string>

namespace af {

/** UTF-8 -> path. Text that is not UTF-8 (the arguments of a bench's main()) is taken as the Windows code page. */
inline std::filesystem::path pathOf(const std::string& s) {
  if (s.empty()) return {};
  UINT cp = CP_UTF8;
  int n = MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, s.data(), (int)s.size(), nullptr, 0);
  if (n <= 0) n = MultiByteToWideChar(cp = CP_ACP, 0, s.data(), (int)s.size(), nullptr, 0);
  std::wstring w((size_t)n, L'\0');
  MultiByteToWideChar(cp, 0, s.data(), (int)s.size(), w.data(), n);
  return std::filesystem::path(w);
}

inline std::string utf8Of(const std::wstring& w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
  std::string s((size_t)n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
  return s;
}

}  // namespace af
