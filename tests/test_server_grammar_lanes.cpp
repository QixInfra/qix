// The two grammar-compile lanes (csrc/server/grammar_compile_lanes.h): which
// waiting compile gets the next slot, that long compiles cannot take every
// slot, that short compiles cannot starve the long lane (also while compiles
// that overran are running), that a short compile which overruns stops holding
// its slot, that a lane's queue is bounded, and that a policy which throws
// breaks nothing. No XGrammar here: a "compile" is a held ticket.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/grammar_compile_lanes.h"

namespace {

using namespace tnd::server;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

CompileLaneOptions lanes_of(int slots, int long_slots, int pass_limit = 4, int overrun = 0,
                            std::chrono::milliseconds run_limit = 60s) {
  CompileLaneOptions o;
  o.slots = slots;
  o.long_slots = long_slots;
  o.long_pass_limit = pass_limit;
  o.overrun_slots = overrun;
  o.short_run_limit = run_limit;
  return o;
}

// Polls until `done()` holds; fails the test after 10 s.
template <class F> void wait_for(F done) {
  const auto give_up = Clock::now() + 10s;
  while (!done()) {
    ASSERT_LT(Clock::now(), give_up) << "the lanes did not reach the expected state";
    std::this_thread::sleep_for(1ms);
  }
}

// Compiles that wait for a slot on threads of their own. Each one, once
// admitted, writes its name to `order` and gives the slot back at once.
struct Queue {
  explicit Queue(std::shared_ptr<CompileLanes> l) : lanes(std::move(l)) {}
  ~Queue() {
    for (auto &t : threads) t.join();
  }
  // Returns when the compile is in the waiting queue, so arrival order is the call order.
  void enqueue(CompileLane lane, const std::string &name) {
    const auto before = lanes->stats();
    threads.emplace_back([this, lane, name] {
      CompileLanes::Ticket t = lanes->acquire(lane);
      std::lock_guard<std::mutex> lk(mu);
      order.push_back(name);
    });
    wait_for([&] {
      const auto s = lanes->stats();
      return s.short_waiting + s.long_waiting == before.short_waiting + before.long_waiting + 1;
    });
  }
  std::vector<std::string> admitted() {
    std::lock_guard<std::mutex> lk(mu);
    return order;
  }
  std::shared_ptr<CompileLanes> lanes;
  std::mutex mu;
  std::vector<std::string> order;
  std::vector<std::thread> threads;
};

TEST(GrammarCompileLanes, DeriveKeepsASlotThatIsNeverLong) {
  struct Row { int slots, long_slots, overrun; };
  for (const Row r : {Row{1, 1, 0}, Row{2, 1, 1}, Row{3, 1, 2}, Row{4, 2, 2}, Row{12, 6, 6}}) {
    const auto o = CompileLaneOptions::derive(r.slots);
    EXPECT_EQ(o.slots, r.slots);
    EXPECT_EQ(o.long_slots, r.long_slots) << r.slots << " slots";
    EXPECT_EQ(o.overrun_slots, r.overrun) << r.slots << " slots";
    if (r.slots >= 2) {
      EXPECT_LT(o.long_slots, o.slots) << "one slot must never be long";
    }
  }
  EXPECT_EQ(CompileLaneOptions::derive(0).slots, 1);
}

// The admission rule alone, as a function of the counts.
TEST(GrammarCompileLanes, TheDefaultPolicyAdmitsShortFirstUntilALongWasPassedTooOften) {
  LaneCounts c;
  c.slots = 2;
  c.long_slots = 1;
  c.long_pass_limit = 2;
  const std::vector<WaitingCompile> long_then_short = {{CompileLane::kLong, 0, 0},
                                                       {CompileLane::kShort, 0, 1}};
  // One slot free: the short compile goes first, though the long one came first.
  c.short_running = 1;
  EXPECT_EQ(default_admission(c, long_then_short), 1);
  // The long one was passed twice: it goes first now.
  c.long_passed = 2;
  EXPECT_EQ(default_admission(c, long_then_short), 0);
  // No slot free: nobody, and the short compile does not jump the passed long one.
  c.short_running = 2;
  EXPECT_EQ(default_admission(c, long_then_short), -1);
  // The long lane is full: a long compile waits, a short one takes the free slot.
  c = LaneCounts{2, 1, 0, 1, 2, 2};
  EXPECT_EQ(default_admission(c, long_then_short), 1);
  EXPECT_EQ(default_admission(c, {{CompileLane::kLong, 0, 0}}), -1);
  // Only long compiles wait, and a long slot is free.
  c = LaneCounts{2, 1, 1, 0, 0, 2};
  EXPECT_EQ(default_admission(c, {{CompileLane::kLong, 0, 0}, {CompileLane::kLong, 0, 1}}), 0);
  EXPECT_EQ(default_admission(c, {}), -1);
}

TEST(GrammarCompileLanes, LongCompilesNeverHoldEverySlot) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(4, 2));
  CompileLanes::Ticket l1 = lanes->acquire(CompileLane::kLong);
  CompileLanes::Ticket l2 = lanes->acquire(CompileLane::kLong);
  ASSERT_TRUE(l1);
  ASSERT_TRUE(l2);
  // A third long compile waits, though two slots are free.
  EXPECT_FALSE(lanes->acquire(CompileLane::kLong, Clock::now() + 30ms));
  EXPECT_EQ(lanes->stats().gave_up, 1u);
  // Short compiles take the two free slots at once.
  const auto t0 = Clock::now();
  CompileLanes::Ticket s1 = lanes->acquire(CompileLane::kShort, Clock::now() + 5s);
  CompileLanes::Ticket s2 = lanes->acquire(CompileLane::kShort, Clock::now() + 5s);
  EXPECT_TRUE(s1);
  EXPECT_TRUE(s2);
  EXPECT_LT(Clock::now() - t0, 1s);
  // A long slot comes free: the next long compile starts.
  l1.release();
  s1.release();
  EXPECT_TRUE(lanes->acquire(CompileLane::kLong, Clock::now() + 5s));
}

// The finding this fixes: with two slots, two slow compiles used to make every
// structured-output request wait.
TEST(GrammarCompileLanes, AShortCompileStartsWhileLongOnesFillTheLongLaneAndQueueBehindIt) {
  auto lanes = std::make_shared<CompileLanes>(CompileLaneOptions::derive(2));
  CompileLanes::Ticket running_long = lanes->acquire(CompileLane::kLong);
  ASSERT_TRUE(running_long);
  Queue q(lanes);
  q.enqueue(CompileLane::kLong, "long-2");
  q.enqueue(CompileLane::kLong, "long-3");
  for (int i = 0; i < 20; ++i) {
    const auto t0 = Clock::now();
    CompileLanes::Ticket s = lanes->acquire(CompileLane::kShort, Clock::now() + 5s);
    ASSERT_TRUE(s) << "short compile " << i;
    EXPECT_LT(Clock::now() - t0, 1s);
  }
  EXPECT_TRUE(q.admitted().empty()) << "the long lane has one slot, and it is held";
  running_long.release();
  wait_for([&] { return q.admitted().size() == 2; });
  EXPECT_EQ(q.admitted(), (std::vector<std::string>{"long-2", "long-3"}));
}

TEST(GrammarCompileLanes, ShortGoesFirstAndALongCompileIsPassedAtMostTheLimit) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(2, 1, /*pass_limit=*/2));
  // Both slots are busy with short compiles; one of them stays busy throughout,
  // so exactly one slot changes hands.
  CompileLanes::Ticket stays = lanes->acquire(CompileLane::kShort);
  CompileLanes::Ticket first = lanes->acquire(CompileLane::kShort);
  Queue q(lanes);
  q.enqueue(CompileLane::kLong, "long");
  for (const char *name : {"s1", "s2", "s3", "s4", "s5"}) q.enqueue(CompileLane::kShort, name);
  EXPECT_TRUE(q.admitted().empty());
  first.release();
  wait_for([&] { return q.admitted().size() == 6; });
  // Two short compiles pass the long one, which came before both. Then it runs.
  EXPECT_EQ(q.admitted(), (std::vector<std::string>{"s1", "s2", "long", "s3", "s4", "s5"}));
  const auto s = lanes->stats();
  EXPECT_EQ(s.long_admitted, 1u);
  EXPECT_EQ(s.short_admitted, 7u);
}

// No starvation under a stream of short compiles that never stops: threads keep
// the short lane full the whole time, and the long compile still starts.
TEST(GrammarCompileLanes, AnEndlessStreamOfShortCompilesDoesNotStarveTheLongLane) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(2, 1, /*pass_limit=*/4));
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> shorts{0};
  std::vector<std::thread> stream;
  for (int t = 0; t < 6; ++t)
    stream.emplace_back([&] {
      while (!stop.load()) {
        CompileLanes::Ticket s = lanes->acquire(CompileLane::kShort);
        shorts.fetch_add(1);
        std::this_thread::sleep_for(200us);
      }
    });
  wait_for([&] { return shorts.load() > 50; });
  for (int i = 0; i < 5; ++i) {
    // The exact count of passes is pinned by the test above; here the point is
    // that the long compile starts at all while the stream never pauses.
    CompileLanes::Ticket l = lanes->acquire(CompileLane::kLong, Clock::now() + 10s);
    ASSERT_TRUE(l) << "long compile " << i << " starved";
  }
  stop.store(true);
  for (auto &t : stream) t.join();
  EXPECT_EQ(lanes->stats().long_admitted, 5u);
}

TEST(GrammarCompileLanes, AShortCompileThatOverrunsStopsHoldingItsSlot) {
  // 2 slots, 1 long, 1 overrun, and a 40 ms run limit.
  auto lanes = std::make_shared<CompileLanes>(lanes_of(2, 1, 4, /*overrun=*/1, 40ms));
  CompileLanes::Ticket a = lanes->acquire(CompileLane::kShort);
  CompileLanes::Ticket b = lanes->acquire(CompileLane::kShort);
  EXPECT_EQ(a.lane(), CompileLane::kShort);
  // Both slots are held by compiles estimated short that do not end. A third
  // short compile starts once the first passes the run limit, not when it ends.
  const auto t0 = Clock::now();
  CompileLanes::Ticket c = lanes->acquire(CompileLane::kShort, Clock::now() + 10s);
  const auto waited = Clock::now() - t0;
  ASSERT_TRUE(c);
  EXPECT_GE(waited, 20ms);
  EXPECT_LT(waited, 5s);
  EXPECT_EQ(a.lane(), CompileLane::kLong) << "the oldest was recounted";
  EXPECT_EQ(b.lane(), CompileLane::kShort) << "one overrun slot: one recount at a time";
  auto s = lanes->stats();
  EXPECT_EQ(s.recounted, 1u);
  EXPECT_EQ(s.counts.recounted_running, 1);
  EXPECT_EQ(s.counts.long_running, 0) << "a recounted compile is not counted against the long slots";
  EXPECT_EQ(s.counts.short_running, 2);
  // The bound: slots + overrun_slots compiles at once, no more. A fourth waits,
  // of either lane.
  EXPECT_FALSE(lanes->acquire(CompileLane::kShort, Clock::now() + 80ms));
  EXPECT_FALSE(lanes->acquire(CompileLane::kLong, Clock::now() + 20ms));
  // One slot back: a long compile starts beside the recounted one. Before
  // 2026-12-25 the recounted compile held the long lane's only slot.
  b.release();
  CompileLanes::Ticket l = lanes->acquire(CompileLane::kLong, Clock::now() + 5s);
  EXPECT_TRUE(l);
  // The overrun slot comes back with `a`, and goes to the next compile past
  // its limit when one is there (`c`, if the lanes looked since).
  a.release();
  c.release();
  l.release();
  const auto end = lanes->stats();
  EXPECT_EQ(end.counts.recounted_running, 0);
  EXPECT_EQ(end.counts.short_running + end.counts.long_running, 0);
  EXPECT_LE(end.recounted, 2u);
}

TEST(GrammarCompileLanes, WithNoOverrunSlotNothingIsRecounted) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(2, 1, 4, /*overrun=*/0, 20ms));
  CompileLanes::Ticket a = lanes->acquire(CompileLane::kShort);
  CompileLanes::Ticket b = lanes->acquire(CompileLane::kShort);
  EXPECT_FALSE(lanes->acquire(CompileLane::kShort, Clock::now() + 120ms));
  EXPECT_EQ(lanes->stats().recounted, 0u);
  EXPECT_EQ(a.lane(), CompileLane::kShort);
  EXPECT_EQ(b.lane(), CompileLane::kShort);
}

// Compiles estimated short that each overrun are recounted, but not into the
// long lane's count: a waiting long compile is still admitted after its passes.
// The load: 2 slots, a 20 ms run limit, four clients whose "short" compiles each
// run 60 ms, with no pause.
TEST(GrammarCompileLanes, CompilesThatOverrunDoNotKeepALongCompileOut) {
  CompileLaneOptions o = CompileLaneOptions::derive(2);
  o.short_run_limit = 20ms;
  auto lanes = std::make_shared<CompileLanes>(o);
  std::atomic<bool> stop{false};
  std::vector<std::thread> stream;
  for (int k = 0; k < 4; ++k)
    stream.emplace_back([&] {
      while (!stop.load()) {
        CompileLanes::Ticket t = lanes->acquire(CompileLane::kShort);
        std::this_thread::sleep_for(60ms);
      }
    });
  wait_for([&] { return lanes->stats().recounted >= 1; });
  for (int i = 0; i < 3; ++i) {
    const uint64_t shorts_before = lanes->stats().short_admitted;
    CompileLanes::Ticket l = lanes->acquire(CompileLane::kLong, Clock::now() + 10s);
    ASSERT_TRUE(l) << "long compile " << i << " was kept out by compiles that overran";
    // Passed at most long_pass_limit times, plus the short compiles admitted
    // between the count above and its arrival in the queue.
    EXPECT_LE(lanes->stats().short_admitted - shorts_before, static_cast<uint64_t>(o.long_pass_limit) + 8)
        << "long compile " << i;
  }
  stop.store(true);
  for (auto &t : stream) t.join();
  EXPECT_EQ(lanes->stats().long_admitted, 3u);
}

// Rule 6: a lane's queue is bounded, and a full one refuses at once.
// A compile's turn is the moment it took its place (enter), not the moment its
// thread reached acquire. Before 2026-12-25 the turn was the second: of two
// requests, the one whose thread started later lost its turn, and the test
// above failed once on a loaded machine with s3 ahead of s2.
TEST(GrammarCompileLanes, TheTurnIsTheOrderThePlacesWereTaken) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(1, 1));
  CompileLanes::Ticket busy = lanes->acquire(CompileLane::kShort);
  CompileLanes::Place first = lanes->enter(CompileLane::kShort);
  CompileLanes::Place second = lanes->enter(CompileLane::kShort);
  CompileLanes::Place third = lanes->enter(CompileLane::kShort);
  std::mutex mu;
  std::vector<std::string> order;
  // The policy is asked each time a compile joins the queue: it tells the test
  // how many stand in it.
  std::atomic<size_t> queued{0};
  lanes->set_policy([&](const LaneCounts &c, const std::vector<WaitingCompile> &w) {
    queued.store(w.size());
    return default_admission(c, w);
  });
  auto run = [&](CompileLanes::Place *place, const char *name) {
    return std::thread([&, place, name] {
      CompileLanes::Ticket t = lanes->acquire(std::move(*place));
      std::lock_guard<std::mutex> lk(mu);
      order.push_back(name);
    });
  };
  // The threads reach acquire in the opposite order.
  std::thread t3 = run(&third, "third");
  wait_for([&] { return queued.load() == 1; });
  std::thread t2 = run(&second, "second");
  wait_for([&] { return queued.load() == 2; });
  std::thread t1 = run(&first, "first");
  wait_for([&] { return queued.load() == 3; });
  busy.release();
  t1.join();
  t2.join();
  t3.join();
  lanes->set_policy(nullptr); // before `queued` goes away
  EXPECT_EQ(order, (std::vector<std::string>{"first", "second", "third"}));
}

TEST(GrammarCompileLanes, AFullQueueRefusesAtOnce) {
  CompileLaneOptions o = lanes_of(1, 1);
  o.max_short_waiting = 2;
  o.max_long_waiting = 1;
  auto lanes = std::make_shared<CompileLanes>(o);
  // A free slot: the first compile waits for nobody and is never refused.
  CompileLanes::Place first = lanes->enter(CompileLane::kShort);
  ASSERT_TRUE(first);
  CompileLanes::Ticket held = lanes->acquire(std::move(first));
  ASSERT_TRUE(held);
  EXPECT_EQ(lanes->stats().short_waiting, 0);
  // The slot is busy: two short compiles and one long may wait.
  CompileLanes::Place s1 = lanes->enter(CompileLane::kShort), s2 = lanes->enter(CompileLane::kShort);
  CompileLanes::Place l1 = lanes->enter(CompileLane::kLong);
  EXPECT_TRUE(s1);
  EXPECT_TRUE(s2);
  EXPECT_TRUE(l1);
  const auto t0 = Clock::now();
  EXPECT_FALSE(lanes->enter(CompileLane::kShort));
  EXPECT_FALSE(lanes->enter(CompileLane::kLong));
  EXPECT_FALSE(lanes->enter(CompileLane::kLong));
  EXPECT_LT(Clock::now() - t0, 1s) << "a refusal never waits";
  auto s = lanes->stats();
  EXPECT_EQ(s.short_queue_full, 1u);
  EXPECT_EQ(s.long_queue_full, 2u);
  EXPECT_EQ(s.short_waiting, 2);
  EXPECT_EQ(s.long_waiting, 1);
  // A place given back is free again; a place taken to acquire() waits as before.
  s2 = CompileLanes::Place();
  EXPECT_EQ(lanes->stats().short_waiting, 1);
  EXPECT_TRUE(lanes->enter(CompileLane::kShort)) << "and this one is given back at the end of the line";
  EXPECT_EQ(lanes->stats().short_waiting, 1);
  EXPECT_FALSE(lanes->acquire(std::move(s1), Clock::now() + 20ms)) << "the slot is still held";
  EXPECT_EQ(lanes->stats().short_waiting, 0) << "a waiter that gave up left the queue";
  held.release();
  CompileLanes::Ticket l = lanes->acquire(std::move(l1), Clock::now() + 5s);
  EXPECT_TRUE(l);
  EXPECT_EQ(lanes->stats().long_waiting, 0);
  EXPECT_FALSE(lanes->acquire(CompileLanes::Place())) << "no place, no ticket";
  // No bound: 0.
  auto open = std::make_shared<CompileLanes>(lanes_of(1, 1));
  CompileLanes::Ticket h2 = open->acquire(CompileLane::kShort);
  std::vector<CompileLanes::Place> many;
  for (int i = 0; i < 200; ++i) many.push_back(open->enter(i % 2 ? CompileLane::kLong : CompileLane::kShort));
  for (const auto &place : many) EXPECT_TRUE(place);
  // The derived bounds.
  EXPECT_EQ(CompileLaneOptions::derive(2).max_long_waiting, kLongWaitingPerSlot);
  EXPECT_EQ(CompileLaneOptions::derive(2).max_short_waiting, 2 * kShortWaitingPerSlot);
  EXPECT_EQ(CompileLaneOptions::derive(8).max_long_waiting, 4 * kLongWaitingPerSlot);
}

// A policy that throws: the default policy decides that turn, the throw is
// counted, and nothing stays in the queue.
TEST(GrammarCompileLanes, APolicyThatThrowsIsCountedAndTheDefaultDecides) {
  std::atomic<bool> throwing{true};
  auto lanes = std::make_shared<CompileLanes>(lanes_of(1, 1));
  lanes->set_policy([&](const LaneCounts &c, const std::vector<WaitingCompile> &w) -> int {
    if (throwing.load()) throw std::runtime_error("the policy failed");
    return default_admission(c, w);
  });
  CompileLanes::Ticket held = lanes->acquire(CompileLane::kShort);
  ASSERT_TRUE(held) << "the default policy admitted it";
  EXPECT_GE(lanes->stats().policy_errors, 1u);
  // A waiter that gives up while the policy throws leaves the queue.
  EXPECT_FALSE(lanes->acquire(CompileLane::kShort, Clock::now() + 30ms));
  EXPECT_EQ(lanes->stats().short_waiting, 0);
  // A waiter is admitted when the slot comes back, from the destructor of the
  // ticket that held it: that path must not throw.
  std::atomic<bool> got{false};
  std::thread waiter([&] {
    CompileLanes::Ticket t = lanes->acquire(CompileLane::kLong, Clock::now() + 10s);
    got.store(static_cast<bool>(t));
  });
  wait_for([&] { return lanes->stats().long_waiting == 1; });
  { CompileLanes::Ticket moved = std::move(held); } // released by a destructor
  waiter.join();
  EXPECT_TRUE(got.load());
  const auto s = lanes->stats();
  EXPECT_EQ(s.short_waiting + s.long_waiting, 0);
  EXPECT_EQ(s.counts.short_running + s.counts.long_running, 0);
  // A null policy is the default policy again.
  throwing.store(false);
  lanes->set_policy(nullptr);
  const uint64_t errors = lanes->stats().policy_errors;
  EXPECT_TRUE(lanes->acquire(CompileLane::kShort, Clock::now() + 5s));
  EXPECT_EQ(lanes->stats().policy_errors, errors);
}

TEST(GrammarCompileLanes, AWaiterGivesUpAtItsDeadlineAndLeavesTheQueue) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(1, 1));
  CompileLanes::Ticket held = lanes->acquire(CompileLane::kShort);
  const auto t0 = Clock::now();
  EXPECT_FALSE(lanes->acquire(CompileLane::kShort, Clock::now() + 50ms));
  EXPECT_GE(Clock::now() - t0, 50ms);
  EXPECT_FALSE(lanes->acquire(CompileLane::kLong, Clock::now() - 1ms)) << "a deadline already past";
  auto s = lanes->stats();
  EXPECT_EQ(s.gave_up, 2u);
  EXPECT_EQ(s.short_waiting + s.long_waiting, 0);
  held.release();
  EXPECT_TRUE(lanes->acquire(CompileLane::kLong, Clock::now() + 5s));
}

TEST(GrammarCompileLanes, BlockedSlotsCountAsBusy) {
  auto lanes = std::make_shared<CompileLanes>(CompileLaneOptions::derive(2));
  lanes->block_slots(1);
  EXPECT_TRUE(lanes->acquire(CompileLane::kShort, Clock::now() + 5s));
  lanes->block_slots(1);
  EXPECT_FALSE(lanes->acquire(CompileLane::kShort, Clock::now() + 20ms));
  EXPECT_FALSE(lanes->acquire(CompileLane::kLong, Clock::now() + 20ms));
  lanes->unblock_slots(2);
  EXPECT_TRUE(lanes->acquire(CompileLane::kLong, Clock::now() + 5s));
}

// The seam for a later per-tenant plugin: the policy orders the queue, here by
// owner, and cannot admit past the slots.
TEST(GrammarCompileLanes, AReplacementPolicyOrdersTheQueueButCannotOverfillTheSlots) {
  auto highest_owner_first = [](const LaneCounts &c, const std::vector<WaitingCompile> &w) {
    int best = -1;
    for (size_t i = 0; i < w.size(); ++i)
      if (best < 0 || w[i].owner > w[static_cast<size_t>(best)].owner) best = static_cast<int>(i);
    (void)c;
    return best; // even when no slot is free: the lanes must refuse that
  };
  auto lanes = std::make_shared<CompileLanes>(lanes_of(1, 1));
  lanes->set_policy(highest_owner_first); // installed after construction, as a plugin would
  CompileLanes::Ticket held = lanes->acquire(CompileLane::kShort);
  std::mutex mu;
  std::vector<uint64_t> order;
  std::vector<std::thread> threads;
  for (uint64_t owner : {1u, 3u, 2u}) {
    threads.emplace_back([&, owner] {
      CompileLanes::Ticket t = lanes->acquire(CompileLane::kShort, CompileLanes::kNoDeadline, owner);
      std::lock_guard<std::mutex> lk(mu);
      order.push_back(owner);
    });
    wait_for([&] { return lanes->stats().short_waiting == static_cast<int>(threads.size()); });
  }
  EXPECT_EQ(lanes->stats().counts.short_running, 1) << "the policy named a waiter; no slot was free";
  held.release();
  for (auto &t : threads) t.join();
  EXPECT_EQ(order, (std::vector<uint64_t>{3, 2, 1}));
}

// The long lane's priority reaches the compile thread, and on Linux the threads
// it creates afterwards (XGrammar's workers) and a thread recounted later.
TEST(GrammarCompileLanes, ALongCompileThreadRunsAtLowerPriority) {
  auto lanes = std::make_shared<CompileLanes>(lanes_of(2, 1, 4, 1, 30ms));
  int before = 0, after = 0, child = 0, short_thread = 0;
  std::thread([&] {
    before = current_thread_priority();
    CompileLanes::Ticket t = lanes->acquire(CompileLane::kLong);
    t.bind_compile_thread();
    after = current_thread_priority();
    std::thread([&] { child = current_thread_priority(); }).join();
  }).join();
  std::thread([&] {
    CompileLanes::Ticket t = lanes->acquire(CompileLane::kShort);
    t.bind_compile_thread();
    short_thread = current_thread_priority();
  }).join();
  EXPECT_EQ(short_thread, before) << "a short compile keeps its priority";
#if defined(__linux__)
  EXPECT_EQ(before, 0);
  EXPECT_EQ(after, kLongLaneNice);
  EXPECT_EQ(child, kLongLaneNice) << "a thread made by the compile thread inherits its nice value";
  // Rule 4: a bound short compile that overruns is lowered by another thread.
  // Only the compile's own thread: a worker it started before the recount
  // keeps its priority, because nothing names it (grammar_compile_lanes.h).
  std::atomic<bool> release{false};
  int recounted_priority = -1, earlier_worker_priority = -1;
  std::thread slow([&] {
    CompileLanes::Ticket t = lanes->acquire(CompileLane::kShort);
    t.bind_compile_thread();
    std::thread worker([&] {
      while (!release.load()) std::this_thread::sleep_for(1ms);
      earlier_worker_priority = current_thread_priority();
    });
    while (!release.load()) std::this_thread::sleep_for(1ms);
    recounted_priority = current_thread_priority();
    worker.join();
  });
  wait_for([&] { return lanes->stats().recounted == 1; });
  release.store(true);
  slow.join();
  EXPECT_EQ(recounted_priority, kLongLaneNice);
  EXPECT_EQ(earlier_worker_priority, 0) << "the recount does not reach a worker started before it";
#elif defined(__APPLE__)
  EXPECT_NE(after, before) << "the utility QoS class";
  (void)child; // macOS: a new thread does not inherit the class (measured 2026-12-25)
#endif
}

// Rule 8 past the share, in the lanes alone: a place given past the share waits
// at most short_run_limit for a slot. One that gets a slot in time compiles;
// one that does not is given back and refused, and a place inside the share
// still waits.
TEST(GrammarCompileLanes, APlacePastTheShareWaitsAtMostShortRunLimit) {
  const auto no_limit = std::chrono::steady_clock::time_point::max();
  // 8 HTTP workers, so 4 slow requests wait with no time limit; one long slot.
  auto make = [](std::chrono::milliseconds limit) {
    CompileLaneOptions o = CompileLaneOptions::derive(2);
    o.http_workers = 8;
    o.long_http_share = 0.5;
    o.max_long_waiting = 64;
    o.short_run_limit = limit;
    auto lanes = std::make_shared<CompileLanes>(o);
    lanes->block_slots(o.slots);
    return lanes;
  };
  auto fill_share = [&](CompileLanes &lanes) {
    std::vector<CompileLanes::Place> inside;
    for (int i = 0; i < 4; ++i) {
      inside.push_back(lanes.enter(CompileLane::kLong, i + 1));
      EXPECT_EQ(inside.back().wait_until(), no_limit) << i;
    }
    return inside;
  };
  {
    SCOPED_TRACE("no slot frees in time");
    const auto lanes = make(std::chrono::milliseconds(200));
    const std::vector<CompileLanes::Place> inside = fill_share(*lanes);
    CompileLanes::Place late = lanes->enter(CompileLane::kLong, 5);
    ASSERT_TRUE(static_cast<bool>(late));
    ASSERT_NE(late.wait_until(), no_limit);
    const auto t0 = std::chrono::steady_clock::now();
    CompileLanes::Ticket refused = lanes->acquire(std::move(late), CompileLanes::kNoDeadline);
    const auto waited = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(static_cast<bool>(refused));
    EXPECT_TRUE(refused.refused());
    EXPECT_GE(waited, std::chrono::milliseconds(150));
    EXPECT_LT(waited, std::chrono::seconds(20));
    const auto s = lanes->stats();
    EXPECT_EQ(s.long_waiting, 4) << "the places inside the share are still there";
    EXPECT_EQ(s.long_queue_full, 1u);
    EXPECT_EQ(s.long_past_share, 1u);
    EXPECT_EQ(s.gave_up, 0u);
  }
  {
    SCOPED_TRACE("slots free in time");
    const auto lanes = make(std::chrono::seconds(30));
    std::vector<CompileLanes::Place> inside = fill_share(*lanes);
    CompileLanes::Place late = lanes->enter(CompileLane::kLong, 5);
    ASSERT_NE(late.wait_until(), no_limit);
    // The places inside the share go first, each holding the long slot for a moment.
    std::vector<std::thread> compiles;
    std::atomic<int> got{0};
    for (auto &p : inside)
      compiles.emplace_back([&lanes, &got, place = std::move(p)]() mutable {
        if (lanes->acquire(std::move(place), CompileLanes::kNoDeadline)) ++got;
      });
    lanes->unblock_slots(lanes->options().slots);
    CompileLanes::Ticket in_time = lanes->acquire(std::move(late), CompileLanes::kNoDeadline);
    EXPECT_TRUE(static_cast<bool>(in_time));
    EXPECT_FALSE(in_time.refused());
    in_time.release();
    for (auto &c : compiles) c.join();
    EXPECT_EQ(got, 4);
    const auto s = lanes->stats();
    EXPECT_EQ(s.long_queue_full, 0u);
    EXPECT_EQ(s.long_admitted, 5u);
    EXPECT_EQ(s.long_waiting, 0);
  }
}

} // namespace
