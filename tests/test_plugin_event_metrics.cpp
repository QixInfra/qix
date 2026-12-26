// The EVENTS queue families of GET /metrics: EventBus::stats (csrc/plugin_host/events.h) and
// render_events_prometheus (csrc/server/prom_render.h). GPU-free.
//
// What the tests pin:
//   - a forced loss raises the lost counter by exactly the number lost;
//   - a provider that stops collecting shows a waiting count equal to the queue size and a
//     "seconds since collected" that grows, and a collection resets both;
//   - with no provider nothing is rendered, so the metrics page is the page it was before.
#include <gtest/gtest.h>

#include <chrono>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "csrc/plugin_host/events.h"
#include "csrc/server/prom_render.h"

using tnd::plugin_host::EventBus;
using tnd::plugin_host::EventStats;
using tnd::server::render_events_prometheus;

namespace {

// A provider that counts what drain hands it. `in_drain`, when set, runs inside drain.
struct Listener {
  size_t got = 0;
  void (*in_drain)(Listener *) = nullptr;
  EventBus *bus = nullptr;
  EventStats seen_in_drain;
  tnd_events_v1 table{};
  Listener(uint32_t mask, uint32_t overflow) {
    table.struct_size = sizeof(table);
    table.subscribe_mask = mask;
    table.no_loss_overflow = overflow;
    table.drain_period_steps = 1;
    table.drain = [](void *c, const tnd_event *, size_t n, uint32_t, const uint64_t *, size_t) {
      auto *self = static_cast<Listener *>(c);
      self->got += n;
      if (self->in_drain != nullptr) self->in_drain(self);
    };
  }
};

const uint32_t kEveryClass = TND_EV_SUBSCRIBE(TND_EV_SECURITY) | TND_EV_SUBSCRIBE(TND_EV_ADMIN) |
                             TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_USAGE) |
                             TND_EV_SUBSCRIBE(TND_EV_FAULT);

// 1 HTTP thread, 1 row, a waiting queue of 1, 1 admission a step, 1 fault source, drain period 1:
// lossy ring (1 + 4 x 1) x 1 = 5, SECURITY 1, ADMIN 1, USAGE (1 + 1) + 1 x 1 = 3, FAULT 2 x 1 = 2.
tnd::plugin_host::EventsSizing small_sizing() {
  tnd::plugin_host::EventsSizing s;
  s.http_threads = 1;
  s.row_cap = 1;
  s.waiting_queue_cap = 1;
  s.admit_cap_per_step = 1;
  s.fault_sources = 1;
  return s;
}

std::vector<std::string> lines_of(const std::string &s) {
  std::vector<std::string> out;
  std::istringstream in(s);
  for (std::string l; std::getline(in, l);) out.push_back(l);
  return out;
}

bool has_line(const std::string &body, const std::string &line) {
  for (const std::string &l : lines_of(body))
    if (l == line) return true;
  return false;
}

std::string series(const char *family, const char *cls, uint64_t v) {
  return std::string(family) + "{class=\"" + cls + "\"} " + std::to_string(v);
}

const char *const kFamilies[] = {"tnd_events_written_total", "tnd_events_lost_total",
                                 "tnd_events_waiting", "tnd_events_queue_size",
                                 "tnd_events_seconds_since_collected"};

} // namespace

// Done criterion 3. With no provider the reading says so at its first branch and the renderer
// returns an empty string: the body of GET /metrics is the one it was before these families.
// The same holds after a provider detaches, and for a provider that subscribes to nothing.
TEST(EventMetrics, WithNoProviderNothingIsRendered) {
  EventBus bus;
  EXPECT_FALSE(bus.stats().any);
  EXPECT_EQ(render_events_prometheus(bus.stats()), "");
  EXPECT_EQ(render_events_prometheus(EventStats{}), "");

  Listener none(0, TND_EV_OVERFLOW_FAIL_CLOSED);
  bus.attach(&none.table, &none);
  bus.size(small_sizing());
  EXPECT_EQ(render_events_prometheus(bus.stats()), "") << "a provider that subscribes to no class";

  Listener all(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  bus.attach(&all.table, &all);
  bus.size(small_sizing());
  EXPECT_NE(render_events_prometheus(bus.stats()), "");
  bus.attach(nullptr, nullptr);
  EXPECT_EQ(render_events_prometheus(bus.stats()), "") << "detached";
}

// Done criterion 1. A share of N that takes N + K records refuses K. The page then shows
// written N + K, lost K, waiting N and size N for that class, and the other classes show no
// loss. A collection empties `waiting` and leaves the two counters where they were.
TEST(EventMetrics, AForcedLossRaisesTheLostCounterByTheNumberLost) {
  const size_t N = 4, K = 3;
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  bus.size(small_sizing());
  bus.set_share_capacity(TND_EV_SECURITY, N);
  size_t refused = 0;
  for (size_t i = 0; i < N + K; ++i)
    if (!bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0)) ++refused;
  ASSERT_EQ(refused, K);

  std::string body = render_events_prometheus(bus.stats());
  EXPECT_TRUE(has_line(body, series("tnd_events_written_total", "security", N + K))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_lost_total", "security", K))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_waiting", "security", N))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "security", N))) << body;
  for (const char *cls : {"admin", "usage", "fault", "operations"}) {
    EXPECT_TRUE(has_line(body, series("tnd_events_written_total", cls, 0))) << cls;
    EXPECT_TRUE(has_line(body, series("tnd_events_lost_total", cls, 0))) << cls;
    EXPECT_TRUE(has_line(body, series("tnd_events_waiting", cls, 0))) << cls;
  }
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "admin", 1)));
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "usage", 3)));
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "fault", 2)));
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "operations", 5)));

  // A second loss adds exactly what was lost: one more refused record, one more on the counter.
  EXPECT_FALSE(bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0));
  EXPECT_EQ(bus.stats().cls[TND_EV_SECURITY].lost, K + 1);

  EXPECT_EQ(bus.pump(0), N);
  body = render_events_prometheus(bus.stats());
  EXPECT_TRUE(has_line(body, series("tnd_events_waiting", "security", 0))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_lost_total", "security", K + 1))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_written_total", "security", N + K + 1))) << body;
  EXPECT_TRUE(has_line(body, series("tnd_events_queue_size", "security", N))) << body;
}

// The other four classes lose records in their own ways, and each loss lands on its own class:
// the driver's ring drops what does not fit, a FAULT writer is refused and a lost fault hand-off
// is counted with no record, and a USAGE place held by a running request is not a waiting record.
TEST(EventMetrics, EveryClassCountsItsOwnQueue) {
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  bus.size(small_sizing());

  for (uint64_t r = 1; r <= 8; ++r) bus.op(TND_EV_OP_START, r, 0, 100, nullptr, 0);  // ring of 5
  for (int i = 0; i < 3; ++i) (void)bus.post(TND_EV_FAULT_REPORT, 0, 0, nullptr, 0);  // share of 2
  bus.lose_fault();
  ASSERT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
  ASSERT_EQ(bus.usage_reserve(), EventBus::Place::kHeld);
  tnd_usage u{};
  bus.usage_write(7, 0, &u);  // one of the two places now holds a record

  EventStats s = bus.stats();
  EXPECT_EQ(s.cls[TND_EV_OPERATIONS].written, 8u);
  EXPECT_EQ(s.cls[TND_EV_OPERATIONS].lost, 3u);
  EXPECT_EQ(s.cls[TND_EV_OPERATIONS].waiting, 5u);
  EXPECT_EQ(s.cls[TND_EV_OPERATIONS].size, 5u);
  EXPECT_EQ(s.cls[TND_EV_FAULT].written, 4u) << "three posts and one lost hand-off";
  EXPECT_EQ(s.cls[TND_EV_FAULT].lost, 2u) << "one refused post, one lost hand-off";
  EXPECT_EQ(s.cls[TND_EV_FAULT].waiting, 2u);
  EXPECT_EQ(s.cls[TND_EV_USAGE].written, 1u);
  EXPECT_EQ(s.cls[TND_EV_USAGE].lost, 0u);
  EXPECT_EQ(s.cls[TND_EV_USAGE].waiting, 1u) << "the reserved place with no record is not waiting";
  EXPECT_EQ(s.cls[TND_EV_USAGE].size, 3u);
  EXPECT_EQ(s.cls[TND_EV_SECURITY].written, 0u);
  EXPECT_FALSE(s.cls[0].on);
  EXPECT_FALSE(s.cls[TND_EV_KV].on) << "a reserved class has no queue and no series";

  EXPECT_EQ(bus.pump(0), 5u + 2u + 1u);
  s = bus.stats();
  for (uint32_t c : {TND_EV_OPERATIONS, TND_EV_FAULT, TND_EV_USAGE})
    EXPECT_EQ(s.cls[c].waiting, 0u) << c;
  EXPECT_EQ(s.cls[TND_EV_OPERATIONS].lost, 3u);
  EXPECT_EQ(s.cls[TND_EV_FAULT].lost, 2u);
  bus.usage_give_back();
}

// Done criterion 2. A provider that stops collecting: the share fills to its size, and the
// time since the last collection only grows. The stamps come from the monotonic clock; the
// rendered seconds are checked with a reading whose `now_ns` the test sets, so no number here
// depends on how long this machine took. The one sleep is 30 ms, a lower bound only.
TEST(EventMetrics, AProviderThatStopsCollectingShowsAFullQueueAndAGrowingTime) {
  const size_t N = 3;
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  bus.size(small_sizing());
  bus.set_share_capacity(TND_EV_ADMIN, N);
  for (size_t i = 0; i < N + 2; ++i) (void)bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0);

  const EventStats a = bus.stats();
  EXPECT_EQ(a.cls[TND_EV_ADMIN].waiting, N) << "waiting reaches the queue size";
  EXPECT_EQ(a.cls[TND_EV_ADMIN].size, N);
  ASSERT_GT(a.cls[TND_EV_ADMIN].collected_ns, 0u) << "counted from attach before the first pump";
  ASSERT_GE(a.now_ns, a.cls[TND_EV_ADMIN].collected_ns);

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const EventStats b = bus.stats();
  EXPECT_EQ(b.cls[TND_EV_ADMIN].collected_ns, a.cls[TND_EV_ADMIN].collected_ns)
      << "nothing collected: the stamp does not move";
  EXPECT_GE(b.now_ns - b.cls[TND_EV_ADMIN].collected_ns,
            a.now_ns - a.cls[TND_EV_ADMIN].collected_ns + 30ull * 1000 * 1000)
      << "the time since the last collection grew by at least the 30 ms slept";
  EXPECT_EQ(b.cls[TND_EV_ADMIN].waiting, N);

  // The same reading 61.5 s later, by a clock the test owns: the alert threshold is 60 s.
  EventStats late = b;
  late.now_ns = b.cls[TND_EV_ADMIN].collected_ns + 61500000000ull;
  EXPECT_TRUE(has_line(render_events_prometheus(late),
                       "tnd_events_seconds_since_collected{class=\"admin\"} 61.5"))
      << render_events_prometheus(late);
  // A collection that ended after the reading's clock was read is 0, never negative.
  late.now_ns = b.cls[TND_EV_ADMIN].collected_ns - 1;
  EXPECT_TRUE(has_line(render_events_prometheus(late),
                       "tnd_events_seconds_since_collected{class=\"admin\"} 0.0"));

  // The provider collects again: nothing waits, and the stamp moves forward for every class,
  // the empty ones included (it found none waiting).
  EXPECT_EQ(bus.pump(0), N);
  const EventStats c = bus.stats();
  EXPECT_EQ(c.cls[TND_EV_ADMIN].waiting, 0u);
  for (uint32_t cls : {TND_EV_SECURITY, TND_EV_ADMIN, TND_EV_USAGE, TND_EV_FAULT, TND_EV_OPERATIONS}) {
    EXPECT_GT(c.cls[cls].collected_ns, b.cls[cls].collected_ns) << cls;
    EXPECT_LT(c.now_ns - c.cls[cls].collected_ns, b.now_ns - b.cls[cls].collected_ns)
        << "seconds since collected reset for class " << cls;
  }

  // A pump that finds every queue empty still counts: an idle server does not look stalled.
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  EXPECT_EQ(bus.pump(0), 0u);
  EXPECT_GT(bus.stats().cls[TND_EV_ADMIN].collected_ns, c.cls[TND_EV_ADMIN].collected_ns);
}

// A bounded pump that runs out before a class has not collected that class: its time keeps
// growing while the classes the call did reach are reset.
TEST(EventMetrics, ABoundedPumpDoesNotResetAClassItNeverReached) {
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  tnd::plugin_host::EventsSizing sizing = small_sizing();
  sizing.http_threads = 2;  // SECURITY 2, ADMIN 2
  bus.size(sizing);
  for (int i = 0; i < 2; ++i) ASSERT_TRUE(bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0));
  for (int i = 0; i < 2; ++i) ASSERT_TRUE(bus.post(TND_EV_ADMIN_CACHE_RESET, 0, 0, nullptr, 0));
  bus.op(TND_EV_OP_START, 1, 0, 100, nullptr, 0);
  const EventStats before = bus.stats();
  std::this_thread::sleep_for(std::chrono::milliseconds(2));

  EXPECT_EQ(bus.pump(2), 2u) << "the two SECURITY records; the bound ends the call there";
  const EventStats after = bus.stats();
  EXPECT_GT(after.cls[TND_EV_SECURITY].collected_ns, before.cls[TND_EV_SECURITY].collected_ns);
  EXPECT_EQ(after.cls[TND_EV_ADMIN].collected_ns, before.cls[TND_EV_ADMIN].collected_ns)
      << "ADMIN had records and the call took none";
  EXPECT_EQ(after.cls[TND_EV_OPERATIONS].collected_ns, before.cls[TND_EV_OPERATIONS].collected_ns)
      << "the ring had a record and the call took none";
  EXPECT_EQ(after.cls[TND_EV_ADMIN].waiting, 2u);
  EXPECT_EQ(after.cls[TND_EV_OPERATIONS].waiting, 1u);
}

// A provider stuck inside `drain` has not collected. The records it was handed still count as
// waiting (their places are not free), and the stamp moves only when the call returns.
TEST(EventMetrics, RecordsInsideARunningDrainStillWaitUntilItReturns) {
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  l.bus = &bus;
  l.in_drain = [](Listener *self) { self->seen_in_drain = self->bus->stats(); };
  bus.attach(&l.table, &l);
  bus.size(small_sizing());
  bus.set_share_capacity(TND_EV_SECURITY, 3);
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(bus.post(TND_EV_SEC_ADMIT_REJECT, 0, 0, nullptr, 0));
  const EventStats before = bus.stats();
  std::this_thread::sleep_for(std::chrono::milliseconds(2));

  EXPECT_EQ(bus.pump(0), 3u);
  EXPECT_EQ(l.seen_in_drain.cls[TND_EV_SECURITY].waiting, 3u) << "still waiting while drain runs";
  EXPECT_EQ(l.seen_in_drain.cls[TND_EV_SECURITY].collected_ns,
            before.cls[TND_EV_SECURITY].collected_ns)
      << "not collected until drain returns";
  const EventStats after = bus.stats();
  EXPECT_EQ(after.cls[TND_EV_SECURITY].waiting, 0u);
  EXPECT_GT(after.cls[TND_EV_SECURITY].collected_ns, before.cls[TND_EV_SECURITY].collected_ns);
}

// A reading never shows more lost than written, even while the two writers that take no lock
// (the driver's `op` into a full ring, the watchdog's `lose_fault`) are adding to both counts.
// Those writers add to "written" and then to "lost" with relaxed atomics, so a reader on another
// core may see the new "lost" with the old "written"; `stats` raises "written" to "lost" then.
// Each count on its own never goes down from one reading to the next.
TEST(EventMetrics, AReadingNeverShowsMoreLostThanWrittenWhileWritersRun) {
  Listener l(kEveryClass, TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  bus.size(small_sizing());
  for (uint64_t r = 1; r <= 5; ++r) bus.op(TND_EV_OP_START, r, 0, 100, nullptr, 0);  // fill the ring of 5

  const uint64_t kLosses = 200000;
  std::thread watchdog([&bus, kLosses] {
    for (uint64_t i = 0; i < kLosses; ++i) bus.lose_fault();
  });
  std::thread driver([&bus, kLosses] {
    for (uint64_t i = 0; i < kLosses; ++i) bus.op(TND_EV_OP_START, 9, 0, 100, nullptr, 0);  // each one dropped
  });
  uint64_t last_written[TND_EV_N_CLASSES] = {}, last_lost[TND_EV_N_CLASSES] = {};
  uint64_t bad = 0, stepped_down = 0;
  bool done = false;
  while (!done) {
    const EventStats s = bus.stats();
    done = s.cls[TND_EV_FAULT].lost == kLosses && s.cls[TND_EV_OPERATIONS].lost == kLosses;
    for (uint32_t c : {TND_EV_FAULT, TND_EV_OPERATIONS}) {
      if (s.cls[c].written < s.cls[c].lost) ++bad;
      if (s.cls[c].written < last_written[c] || s.cls[c].lost < last_lost[c]) ++stepped_down;
      last_written[c] = s.cls[c].written;
      last_lost[c] = s.cls[c].lost;
    }
  }
  watchdog.join();
  driver.join();
  EXPECT_EQ(bad, 0u) << "readings with written < lost";
  EXPECT_EQ(stepped_down, 0u) << "readings where a counter went down";
  const EventStats end = bus.stats();
  EXPECT_EQ(end.cls[TND_EV_FAULT].written, kLosses);
  EXPECT_EQ(end.cls[TND_EV_FAULT].lost, kLosses);
  EXPECT_EQ(end.cls[TND_EV_OPERATIONS].written, kLosses + 5);
  EXPECT_EQ(end.cls[TND_EV_OPERATIONS].lost, kLosses);
}

// The exposition: every family has one HELP and one TYPE line before its samples, `class` is
// the only label, and only the classes the provider subscribed to have a series.
TEST(EventMetrics, OnlySubscribedClassesAreRenderedAndClassIsTheOnlyLabel) {
  Listener l(TND_EV_SUBSCRIBE(TND_EV_USAGE) | TND_EV_SUBSCRIBE(TND_EV_OPERATIONS),
             TND_EV_OVERFLOW_FAIL_CLOSED);
  EventBus bus;
  bus.attach(&l.table, &l);
  bus.size(small_sizing());
  const std::string body = render_events_prometheus(bus.stats());
  const std::vector<std::string> lines = lines_of(body);
  ASSERT_FALSE(body.empty());
  EXPECT_EQ(body.back(), '\n');

  for (const char *family : kFamilies) {
    const std::string name(family);
    int help = 0, type = 0, samples = 0, first_sample = -1, type_at = -1;
    for (size_t i = 0; i < lines.size(); ++i) {
      const std::string &ln = lines[i];
      if (ln.rfind("# HELP " + name + " ", 0) == 0) ++help;
      if (ln.rfind("# TYPE " + name + " ", 0) == 0) {
        ++type;
        type_at = static_cast<int>(i);
      }
      if (ln.rfind(name + "{", 0) == 0) {
        ++samples;
        if (first_sample < 0) first_sample = static_cast<int>(i);
      }
    }
    EXPECT_EQ(help, 1) << name;
    EXPECT_EQ(type, 1) << name;
    EXPECT_EQ(samples, 2) << name << ": usage and operations only";
    EXPECT_LT(type_at, first_sample) << name;
  }
  EXPECT_TRUE(has_line(body, "# TYPE tnd_events_written_total counter"));
  EXPECT_TRUE(has_line(body, "# TYPE tnd_events_lost_total counter"));
  EXPECT_TRUE(has_line(body, "# TYPE tnd_events_waiting gauge"));
  EXPECT_TRUE(has_line(body, "# TYPE tnd_events_queue_size gauge"));
  EXPECT_TRUE(has_line(body, "# TYPE tnd_events_seconds_since_collected gauge"));

  size_t n_samples = 0;
  for (const std::string &ln : lines) {
    if (ln.empty() || ln[0] == '#') continue;
    ++n_samples;
    const size_t open = ln.find('{'), close = ln.find('}');
    ASSERT_NE(open, std::string::npos) << ln;
    ASSERT_NE(close, std::string::npos) << ln;
    const std::string labels = ln.substr(open + 1, close - open - 1);
    EXPECT_TRUE(labels == "class=\"usage\"" || labels == "class=\"operations\"") << ln;
  }
  EXPECT_EQ(n_samples, 10u) << "five families, two classes";
  EXPECT_EQ(body.find("model_name"), std::string::npos);
  EXPECT_EQ(body.find("tenant"), std::string::npos);
  EXPECT_EQ(body.find("security"), std::string::npos);
}
