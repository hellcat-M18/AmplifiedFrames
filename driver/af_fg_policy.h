// When FG is on (2026-12-04) and an estimate of the headset's real refresh rate (2027-01-02). No driver types in here, so the
// rules can be run on their own (af_pose_trace_test --policy: made-up sessions, or the frame times of real ones).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace af {

/** The headset's refresh rate from the time between Presents, for the time of the generated frame only (FG on/off goes by
 *  SteamVR's property, see below). VD leaves that property at 90 when the headset drops to 72 (PICO 4 on a low battery,
 *  also in the middle of a session). In a heavy scene nothing tells the two apart: the last rate found stays. Averaging single intervals below 15 ms,
 *  as before, gave 79 Hz on a 72 Hz headset: single intervals scatter by some ms, and only the long ones were left out.
 *  Here the mean of kWin intervals in a row has to fit one of the rates:
 *   - nothing runs faster than the headset, so a faster mean raises the rate, whoever drew the frames;
 *   - a slower one may just be a slow app. It lowers the rate only when the frames are SteamVR's own (they keep up), or
 *     when FG holds the app to two vsyncs although it is done early (the pair then takes exactly two of them). */
class RefreshRate {
 public:
  static constexpr int kWin = 45, kUp = 2, kDown = 3;
  static constexpr double kFit = 0.02;
  enum class Frame { App, Compositor, Doubled };

  double ms() const { return ms_; }
  int hz() const { return (int)std::lround(1000.0 / ms_); }

  /** One interval and the kind of frame that began it. early: with Doubled, the app was done well within a vsync.
   *  True when the rate changed. */
  bool add(double dt, Frame kind, bool early) {
    if (dt <= 0.0 || dt > 100.0) return restart();
    if (kind != kind_) restart();
    kind_ = kind;
    sum_ += dt;
    early_ += early ? 1 : 0;
    if (++n_ < kWin) return false;
    const double mean = sum_ / kWin / (kind == Frame::Doubled ? 2.0 : 1.0);
    const bool canLower = kind == Frame::Compositor || (kind == Frame::Doubled && early_ > kWin * 3 / 4);
    restart();
    static constexpr double kRates[] = {72.0, 80.0, 90.0, 120.0};
    double fit = 0.0;
    for (const double r : kRates)
      if (std::abs(mean * r / 1000.0 - 1.0) < kFit) fit = 1000.0 / r;
    if (fit == 0.0) return false;  // a hitch or a slow app: says nothing
    if (std::abs(fit - ms_) < 0.01) {
      votes_ = 0;
      return false;
    }
    if (fit > ms_ && !canLower) return false;
    votes_ = fit == vote_ ? votes_ + 1 : 1;
    vote_ = fit;
    if (votes_ < (fit < ms_ ? kUp : kDown)) return false;
    ms_ = fit;
    votes_ = 0;
    return true;
  }

 private:
  bool restart() {
    sum_ = 0.0;
    n_ = early_ = 0;
    return false;
  }
  double ms_ = 1000.0 / 90.0, sum_ = 0.0, vote_ = 0.0;
  int n_ = 0, early_ = 0, votes_ = 0;
  Frame kind_ = Frame::App;
};

// Doubling under VD holds the app to 2 vsyncs per frame (45 fps at 90 Hz), so while on the app's own rate is not seen in
// dt. aggressive and balanced (default since 2027-01-02): on when the app's own rate (the last kSingleWin single-Present
// dt, the slowest one left out) is under 90 % / 75 % of the refresh rate; off when the app is done well within a vsync
// after we release it (median rdy), then the single-Present dt decides again (an off that bounces back on at once doubles
// the minimum on-time). adaptive: on at 60 fps or slower (16.5 ms), off when a probe frame (every kDoubleProbeEvery) shows
// < 15 ms. All: at least kMinHold frames on (kOffHold off) between switches, a load (see present) turns off.
// The refresh rate is the one SteamVR reports, no guess. 75 % of a reported 90 is 67.5 fps, which an app on a headset that
// fell to 72 Hz still passes; with 90 % (81 fps) FG then stays on nearly all the time.
// The slowest one left out (2027-01-02): one hitch of 40-90 ms moved the mean of 8 over the limit, and an app that held its
// full rate was halved for the 2.5 s of kMinHold (9 of 13 switches to on in a recording). Not the median: an app locked to
// the vsync has intervals of 1 or 2 of them, and its median stays at 1 until almost every second frame is late.
class FgPolicy {
 public:
  static constexpr int kSingleWin = 8, kRdyWin = 9, kMinHold = 90, kMaxHold = 1440, kOffHold = 30;
  // stall -> off: dt over kLoadDtMs, or a second dt over kStallMs within kStallWin Presents of the previous one
  static constexpr double kStallMs = 100.0, kLoadDtMs = 300.0;
  static constexpr int64_t kStallWin = 30;
  static constexpr double kAggressive = 0.9, kBalanced = 0.75, kAdaptiveOnMs = 16.5;
  enum class Mode { Aggressive, Balanced, Adaptive };

  bool on() const { return on_; }
  const RefreshRate& refresh() const { return refresh_; }
  /** The refresh rate SteamVR reports; true when it is another one than before. */
  bool setReported(double hz) {
    if (!(hz >= 30.0 && hz <= 500.0) || std::abs(1000.0 / hz - reported_) < 0.001) return false;
    reported_ = 1000.0 / hz;
    return true;
  }
  /** Mean time between the app's frames from which FG comes on. */
  double onMs(Mode m) const {
    return m == Mode::Adaptive ? kAdaptiveOnMs : reported_ / (m == Mode::Aggressive ? kAggressive : kBalanced);
  }

  /** Each Present, before step: the time since the last one and what that one was (known = there was one).
   *  True when the refresh rate changed.
   *  2026-12-05: an isolated stall (VD's 100 ms syncTexture timeout, about once per 45 s in VRChat) does not turn FG off:
   *  each one became an off for >= kOffHold frames and an on again, two visible changes of VD's pacing on top of the
   *  hitch. A load shows as a very long dt or as stalls close together. */
  bool present(int64_t seq, double dtMs, bool known, RefreshRate::Frame last) {
    if (dtMs > kStallMs) {
      if (dtMs > kLoadDtMs || seq - lastStallSeq_ <= kStallWin) stall_ = true;
      lastStallSeq_ = seq;
    } else if (dtMs > 0.0 && known && last != RefreshRate::Frame::Doubled) {
      single_[singleIdx_++ % kSingleWin] = dtMs;
      if (singleCount_ < kSingleWin) singleCount_++;
      lastSingle_ = dtMs;
    }
    return known && refresh_.add(dtMs, last, rdyCount_ == kRdyWin && rdyMedian() < 0.75 * refresh_.ms());
  }
  /** fg: how long after our release the app's frame was done on the GPU. */
  void ready(double ms) {
    rdy_[rdyIdx_++ % kRdyWin] = ms;
    if (rdyCount_ < kRdyWin) rdyCount_++;
  }
  /** One app frame: true when FG was switched. rdyKnown: ready() is called in this mode (fg). */
  bool step(bool doubleMode, Mode mode, bool rdyKnown) {
    if (!doubleMode) {
      on_ = stall_ = false;
      return false;
    }
    if (hold_ < 1000000) hold_++;
    const double V = reported_;
    if (stall_) {
      stall_ = false;
      const bool was = on_;
      if (on_) set(false, false);
      singleCount_ = 0;
      return was;
    }
    if (!on_) {
      // an off from rdy may come straight back (the app did not fit after all): no minimum wait, but count it
      const bool bounce = offByRdy_ && hold_ < kSingleWin + 20;
      if (!offByRdy_ && hold_ < kOffHold) return false;
      if (singleCount_ < kSingleWin) return false;
      if (singleMean() >= onMs(mode)) {
        holdNeed_ = bounce ? std::min(kMaxHold, holdNeed_ * 2) : kMinHold;
        return set(true, false);
      }
      if (offByRdy_ && hold_ >= kSingleWin + 20) {
        offByRdy_ = false;  // the off held: normal minimum wait from here
        holdNeed_ = kMinHold;
      }
      return false;
    }
    if (hold_ < holdNeed_) return false;
    if (mode != Mode::Adaptive && rdyKnown) return rdyCount_ == kRdyWin && rdyMedian() < 0.75 * V && set(false, true);
    if (lastSingle_ <= 0.0) return false;
    const bool fast = lastSingle_ < (mode != Mode::Adaptive ? 1.05 * V : 15.0);
    lastSingle_ = 0.0;
    return fast && set(false, false);
  }

 private:
  bool set(bool on, bool byRdy) {
    on_ = on;
    offByRdy_ = !on && byRdy;
    hold_ = 0;
    singleCount_ = rdyCount_ = 0;
    lastSingle_ = 0.0;
    return true;
  }
  double singleMean() const {
    double sum = 0.0, worst = 0.0;
    for (const double v : single_) {
      sum += v;
      worst = std::max(worst, v);
    }
    return (sum - worst) / (kSingleWin - 1);
  }
  double rdyMedian() const {
    double v[kRdyWin];
    std::copy(rdy_, rdy_ + kRdyWin, v);
    std::nth_element(v, v + kRdyWin / 2, v + kRdyWin);
    return v[kRdyWin / 2];
  }

  RefreshRate refresh_;
  double reported_ = 1000.0 / 90.0;
  double single_[kSingleWin] = {}, rdy_[kRdyWin] = {}, lastSingle_ = 0.0;
  int singleIdx_ = 0, singleCount_ = 0, rdyIdx_ = 0, rdyCount_ = 0;
  int hold_ = 0, holdNeed_ = kMinHold;
  bool on_ = false, stall_ = false, offByRdy_ = false;
  int64_t lastStallSeq_ = -1000000;
};

}  // namespace af
