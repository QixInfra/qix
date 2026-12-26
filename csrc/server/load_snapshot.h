// The load snapshot: what a router's headroom reader needs from the engine,
// written by the driver thread and read without a lock by any other thread.
//
//   running, waiting        rows in a step, and requests not yet in one
//   kv_free_blocks, total   the GPU KV pool
//   step_ns_p50, p99        driver iteration time over the last window of
//                           iterations that had running rows
//   steps                   iterations written since the first subscriber
//
// One writer, any number of readers. The writer is the driver thread
// (ServeLoop::publish_gauges). It writes only while subscribers() is not 0, so
// with no reader the cost on the driver is one relaxed atomic load per
// iteration. A reader calls subscribe() once, then read().
//
// The fields sit in atomic words under a sequence counter (a seqlock): the
// writer makes the counter odd, stores the words, makes it even. A reader
// retries while the counter is odd or changed under it. Every word is an
// atomic, so no single word is ever torn; the counter makes the eight words one
// cut. The counter and the words use sequentially consistent loads and stores.
// Weaker orders are not enough here: with relaxed word loads and an acquire
// counter load, an Apple M-series core ran the second counter load before the
// word loads and a reader got words of two writes (640 of them in the hammer
// test, LoadSnapshot.AReaderNeverSeesAHalfWrittenSnapshot). The writer pays
// ten ordered stores per iteration, and only while a reader is subscribed.
//
// This is the engine-side struct. The plugin ABI declaration that exposes it to
// a provider (tnd_load_snapshot in include/tnd/plugin/) is not in this file.
#ifndef TND_SERVER_LOAD_SNAPSHOT_H
#define TND_SERVER_LOAD_SNAPSHOT_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tnd {
namespace server {

struct LoadSnapshotView {
  uint64_t steps = 0;
  int64_t running = 0;
  int64_t waiting = 0;
  int64_t kv_free_blocks = 0;
  int64_t kv_total_blocks = 0;
  uint64_t step_ns_p50 = 0; // 0 until the window holds one iteration
  uint64_t step_ns_p99 = 0;
  uint64_t window_steps = 0; // iterations the two quantiles were taken over
};

class LoadSnapshot {
public:
  // Readers. subscribe() turns the writer on; unsubscribe() turns it off when
  // the last reader leaves.
  void subscribe() { subscribers_.fetch_add(1, std::memory_order_relaxed); }
  void unsubscribe() { subscribers_.fetch_sub(1, std::memory_order_relaxed); }
  uint32_t subscribers() const { return subscribers_.load(std::memory_order_relaxed); }

  // False when nothing was written yet, or the writer kept the reader out for
  // kReadTries attempts (the caller keeps its last value).
  bool read(LoadSnapshotView *out) const {
    for (int i = 0; i < kReadTries; ++i) {
      const uint64_t s0 = seq_.load(); // seq_cst throughout: see the class comment
      if (s0 == 0) return false;
      if (s0 & 1u) continue;
      uint64_t w[kWords];
      for (size_t k = 0; k < kWords; ++k) w[k] = words_[k].load();
      if (seq_.load() != s0) continue;
      out->steps = w[0];
      out->running = static_cast<int64_t>(w[1]);
      out->waiting = static_cast<int64_t>(w[2]);
      out->kv_free_blocks = static_cast<int64_t>(w[3]);
      out->kv_total_blocks = static_cast<int64_t>(w[4]);
      out->step_ns_p50 = w[5];
      out->step_ns_p99 = w[6];
      out->window_steps = w[7];
      return true;
    }
    return false;
  }

  // The writer (one thread).
  void write(const LoadSnapshotView &v) {
    const uint64_t s = seq_.load();
    seq_.store(s + 1); // odd: a write is in progress
    const uint64_t w[kWords] = {v.steps,
                                static_cast<uint64_t>(v.running),
                                static_cast<uint64_t>(v.waiting),
                                static_cast<uint64_t>(v.kv_free_blocks),
                                static_cast<uint64_t>(v.kv_total_blocks),
                                v.step_ns_p50,
                                v.step_ns_p99,
                                v.window_steps};
    for (size_t k = 0; k < kWords; ++k) words_[k].store(w[k]);
    seq_.store(s + 2);
  }

private:
  static constexpr size_t kWords = 8;
  static constexpr int kReadTries = 64;
  std::atomic<uint32_t> subscribers_{0};
  std::atomic<uint64_t> seq_{0};
  std::array<std::atomic<uint64_t>, kWords> words_{};
};

// The last kSize iteration times, for the two quantiles. Driver thread only.
// kSize is a window length, not a tuned value: 256 iterations is 2.6 s at a
// 10 ms step. UNMEASURED whether a router wants a longer or a shorter window.
class StepTimeWindow {
public:
  static constexpr size_t kSize = 256;
  void add(uint64_t ns) {
    ring_[next_ % kSize] = ns;
    ++next_;
  }
  size_t size() const { return std::min<size_t>(next_, kSize); }
  void clear() { next_ = 0; }
  // Nearest-rank quantiles over what the window holds. Both 0 when it is empty.
  void quantiles(uint64_t *p50, uint64_t *p99) const {
    const size_t n = size();
    *p50 = *p99 = 0;
    if (n == 0) return;
    std::array<uint64_t, kSize> tmp;
    std::copy(ring_.begin(), ring_.begin() + static_cast<std::ptrdiff_t>(n), tmp.begin());
    const auto rank = [n](unsigned pct) { return (n * pct + 99) / 100 - 1; }; // ceil(n*pct/100) - 1
    const size_t i50 = rank(50), i99 = rank(99);
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(i99), tmp.begin() + static_cast<std::ptrdiff_t>(n));
    *p99 = tmp[i99];
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(i50), tmp.begin() + static_cast<std::ptrdiff_t>(i99 + 1));
    *p50 = tmp[i50];
  }

private:
  std::array<uint64_t, kSize> ring_{};
  size_t next_ = 0;
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_LOAD_SNAPSHOT_H
