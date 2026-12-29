// Minimal JSON reader (enough for vrfg-capture/1).
#pragma once
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
  double n = 0;
  bool b = false;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;

  const Json& operator[](const std::string& k) const {
    static Json none;
    auto it = o.find(k);
    return it == o.end() ? none : it->second;
  }
  const Json& operator[](size_t i) const { return a.at(i); }
  bool has(const std::string& k) const { return o.count(k) > 0; }
  size_t size() const { return t == Arr ? a.size() : o.size(); }
  double num(double d = 0) const { return t == Num ? n : d; }
  int64_t i64(int64_t d = 0) const { return t == Num ? (int64_t)n : d; }
  const std::string& str() const { return s; }

  static Json parse(const std::string& src) {
    size_t p = 0;
    Json j = value(src, p);
    return j;
  }

 private:
  static void ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) p++;
  }
  static std::string string(const std::string& s, size_t& p) {
    std::string r;
    p++;  // "
    while (s[p] != '"') {
      char c = s[p++];
      if (c == '\\') {
        char e = s[p++];
        switch (e) {
          case 'n': r += '\n'; break;
          case 't': r += '\t'; break;
          case 'r': r += '\r'; break;
          case 'b': r += '\b'; break;
          case 'f': r += '\f'; break;
          case 'u': {
            unsigned cp = std::stoul(s.substr(p, 4), nullptr, 16);
            p += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && s[p] == '\\' && s[p + 1] == 'u') {
              unsigned lo = std::stoul(s.substr(p + 2, 4), nullptr, 16);
              p += 6;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            if (cp < 0x80) r += (char)cp;
            else if (cp < 0x800) { r += (char)(0xC0 | (cp >> 6)); r += (char)(0x80 | (cp & 63)); }
            else if (cp < 0x10000) { r += (char)(0xE0 | (cp >> 12)); r += (char)(0x80 | ((cp >> 6) & 63)); r += (char)(0x80 | (cp & 63)); }
            else { r += (char)(0xF0 | (cp >> 18)); r += (char)(0x80 | ((cp >> 12) & 63)); r += (char)(0x80 | ((cp >> 6) & 63)); r += (char)(0x80 | (cp & 63)); }
            break;
          }
          default: r += e;
        }
      } else {
        r += c;
      }
    }
    p++;
    return r;
  }
  static Json value(const std::string& s, size_t& p) {
    ws(s, p);
    Json j;
    char c = s[p];
    if (c == '{') {
      j.t = Obj;
      p++;
      ws(s, p);
      if (s[p] == '}') { p++; return j; }
      for (;;) {
        ws(s, p);
        std::string k = string(s, p);
        ws(s, p);
        p++;  // :
        j.o[k] = value(s, p);
        ws(s, p);
        if (s[p++] == '}') break;
      }
    } else if (c == '[') {
      j.t = Arr;
      p++;
      ws(s, p);
      if (s[p] == ']') { p++; return j; }
      for (;;) {
        j.a.push_back(value(s, p));
        ws(s, p);
        if (s[p++] == ']') break;
      }
    } else if (c == '"') {
      j.t = Str;
      j.s = string(s, p);
    } else if (c == 't' || c == 'f') {
      j.t = Bool;
      j.b = c == 't';
      p += j.b ? 4 : 5;
    } else if (c == 'n') {
      p += 4;
    } else {
      j.t = Num;
      char* e;
      j.n = strtod(s.c_str() + p, &e);
      p = e - s.c_str();
    }
    return j;
  }
};
