// The pose mismatch (2026-12-31): after VD stalled once, SteamVR can stay one frame ahead of us. The next app frame then
// always waits already when PostPresent returns. VRChat draws every frame into the same texture, so by the time a frame's
// turn comes its picture is the next one: VD gets an old pose with a new picture until something drops a frame.
// The sign is the time from PostPresent's return to the next Present: 0.0 ms, against 1-4 ms otherwise (485 of 485 frames
// in the recording of it, 4 of 36594 elsewhere). A low pose prediction time is no sign, heavy scenes have it too.
// QueueDrain says when to drop a frame: it is read as any other (SteamVR waits for its sync texture to be taken), but VD
// does not see it and PostPresent returns at once.
#pragma once
#include <cstdint>

namespace af {

class QueueDrain {
 public:
  static constexpr double kGapMs = 0.3;
  static constexpr uint32_t kRun = 10;         // waiting frames in a row before one is dropped
  static constexpr uint32_t kClearRun = 3;     // frames that did not wait: the queue is empty again
  static constexpr uint32_t kQuickTries = 3;   // these follow each other at once, the later ones after a pause
  static constexpr uint32_t kGiveUp = 8;       // tries in a row without success: none until the queue was empty once by itself
  static constexpr double kAsleepMs = 80.0;    // VD holds every frame for 100 ms while the headset sleeps: not our case
  static constexpr double kPauseMs = 10000.0, kMaxPauseMs = 60000.0;
  static constexpr double kCalmMs = 2000.0;    // not stuck for this long: the next time is a new stall, not a relapse

  enum class Event { None, Drop, Cleared, GaveUp };

  /** One app frame at its Present. gapMs: since our PostPresent returned, < 0 = unknown. Drop = drop this frame. */
  Event step(double nowMs, double gapMs) {
    const bool asleep = nowMs - lastMs_ > kAsleepMs;
    lastMs_ = nowMs;
    if (asleep) {
      other();
      return Event::None;
    }
    const bool waited = gapMs >= 0.0 && gapMs < kGapMs;
    if (left_ > 0) {  // the rest of this try
      left_--;
      return Event::Drop;
    }
    run_ = waited ? run_ + 1 : 0;
    clear_ = waited ? 0 : clear_ + 1;
    if (gaveUp_) {
      if (clear_ < kClearRun) return Event::None;
      gaveUp_ = pending_ = false;
      failed_ = 0;
    }
    if (pending_ && clear_ >= kClearRun) {
      pending_ = false;
      failed_ = 0;
      return Event::Cleared;
    }
    if (run_ < kRun) return Event::None;
    if (nowMs - stuckMs_ > kCalmMs) {
      tries_ = 0;
      nextMs_ = -1e18;
    }
    stuckMs_ = nowMs;
    if (nowMs < nextMs_) return Event::None;
    if (pending_ && ++failed_ >= kGiveUp) {
      gaveUp_ = true;
      return Event::GaveUp;
    }
    tries_++;
    pending_ = true;
    run_ = clear_ = 0;
    left_ = failed_ < 2 ? failed_ : 2;  // one frame, then two, then three
    dropsLast_ = left_ + 1;
    if (tries_ >= kQuickTries) {
      double pause = kPauseMs;
      for (uint32_t i = kQuickTries; i < tries_ && pause < kMaxPauseMs; i++) pause *= 2.0;
      nextMs_ = nowMs + (pause < kMaxPauseMs ? pause : kMaxPauseMs);
    }
    return Event::Drop;
  }
  /** The compositor's own frames, the dashboard: nothing is counted across them. */
  void other() { run_ = clear_ = left_ = 0; }
  uint32_t tries() const { return tries_; }
  uint32_t dropsOfTry() const { return dropsLast_; }

 private:
  uint32_t run_ = 0, clear_ = 0, left_ = 0, tries_ = 0, failed_ = 0, dropsLast_ = 0;
  bool pending_ = false, gaveUp_ = false;
  double nextMs_ = -1e18, stuckMs_ = -1e18, lastMs_ = -1e18;
};

}  // namespace af
