#ifndef TND_SERVER_GRAMMAR_COMPILE_LANES_H
#define TND_SERVER_GRAMMAR_COMPILE_LANES_H

// Which grammar compile runs next (2026-12-25).
//
// XGrammar cannot stop a compile, so a slow one holds its slot until it ends.
// Before this file every compile shared one pool of slots, and as many slow
// compiles as there are slots (two on most hosts) made every structured-output
// request wait. Now a compile is in one of two lanes:
//
//   * short: the estimate (grammar_cost.h) says it is cheap. Almost every real
//     schema and pattern.
//   * long: the estimate says it is costly, or the text could not be read.
//
// The rules, all in this file:
//
//   1. Long compiles use at most `long_slots` of the `slots`. The rest are
//      never held by a compile that was known to be long, so a short compile
//      does not wait behind long ones. This needs two slots: with one slot both
//      lanes share it (CompileLaneOptions::derive(1)), and the start-up line
//      says so. GrammarCompilerOptions::derive never gives fewer than two.
//   2. A short compile may use any free slot, the long lane's included.
//   3. When a slot is free and both lanes wait, the short compile goes first.
//      A waiting long compile is passed this way at most `long_pass_limit`
//      times; then no short compile starts until it has started. So short
//      compiles cannot starve the long lane. It waits only for a free slot and
//      for the long compiles ahead of it.
//   4. A short compile that runs past `short_run_limit` was estimated wrong.
//      It is recounted: it stops holding a slot, so the next compile of either
//      lane can start. At most `overrun_slots` compiles are recounted at a
//      time, so at most slots + overrun_slots compiles run at once. A
//      recounted compile does not count against `long_slots` (before
//      2026-12-25 it did, and a stream of short compiles that each overran
//      kept a waiting long compile out for good).
//      The recount is slot accounting. It also lowers the priority of the
//      compile's own thread (Linux), but not of the worker threads XGrammar
//      started for that compile before the recount: nothing names them. With
//      more than one compile thread, most of a recounted compile keeps its
//      priority.
//   5. A long compile runs at a lower thread priority (lower_thread_priority).
//      Its XGrammar workers start after the drop and inherit it on Linux.
//   6. A lane's queue is bounded: `max_short_waiting` and `max_long_waiting`
//      compiles may wait. enter() refuses the next one at once, before any
//      thread is made for it; the HTTP handler answers 503 with Retry-After.
//      A compile that can start at once is never refused by this rule.
//   7. A request for a constraint that is being compiled already waits for that
//      compile (GrammarCompilerService::compile). It is in no lane, takes no
//      turn and starts no thread, but it holds an HTTP worker as a waiting
//      compile does. So it takes a Seat. Rule 8 bounds the seats of those who
//      wait for a long compile. The place in the queue belongs to everybody who
//      waits for the compile: it is given up when the last of their deadlines
//      has passed (GiveUpAt).
//   8. Slow requests share the HTTP workers. A slow request waits for a long
//      compile, or has one running, and can hold its worker for seconds. All
//      slow requests together get `long_http_share` of `http_workers` with no
//      time limit. The count is taken when one more would join them, also when
//      its compile could start at once. The engine's requests are not taken off
//      `http_workers` first: the request that asks already holds its own worker.
//      Past that share a new long compile is not refused at once. enter() gives
//      it a place that may wait at most `short_run_limit` for a slot: as long as
//      a short compile may run before rule 4 recounts it. When no slot is free
//      by then, acquire() gives the place back and returns an empty Ticket whose
//      refused() is true; the HTTP handler answers 503 with Retry-After. So past
//      the share the long lane keeps what its compiles, as they really run,
//      drain within `short_run_limit`. The estimate cannot tell a long-lane
//      compile of 1 ms from one of seconds; the time it waits does.
//      The wait limit is UNMEASURED. It reuses short_run_limit because that is
//      how long a short compile may hold a slot before rule 4 recounts it. No
//      server measured how long a burst of distinct long compiles takes to
//      drain. A burst the long slots cannot drain within the limit is still
//      refused past the share, and each place past the share holds its HTTP
//      worker for up to the limit, so other requests may wait that much longer
//      for a worker during such a burst.
//      A request that joins a long compile (rule 7) is refused past the share
//      only once that compile has had its place for `short_run_limit`. Before
//      then it adds no compile, and it waits at most for that one compile, whose
//      place is counted already. Its seat counts all the same, so the requests
//      after it see the worker it holds.
//      Quick requests, those that wait for a short compile, are not bounded by
//      this rule. Each holds its worker for milliseconds, as a request with no
//      grammar does, and a refusal only frees the worker for the next arrival.
//      Before 2026-12-26 a quick request could wait only while at most
//      `http_workers` requests were open. On a full pool every quick request
//      whose compile could not start at once got a 503, while requests with no
//      grammar were served. A quick compile that waits is bounded by rule 6
//      alone, which the HTTP server sets to the whole pool
//      (GrammarCompilerOptions::within_http_workers). A request that waits for
//      a quick compile (rule 7) is bounded only by the pool itself.
//      The rule is off when `http_workers` or `max_long_waiting` is 0, and for a
//      caller that passes `http_held` 0: one that holds no HTTP worker.
//
// One function decides rules 1 to 3: the AdmissionPolicy. It sees the counts
// and every waiting compile, and names the one to admit; `owner` on a waiting
// compile is the tenant's id (0: none). A policy that throws is counted and
// the default policy decides that turn.
//
// A policy only ORDERS the queue. It cannot refuse a compile, and a compile
// it holds back still has its place in the queue and its HTTP worker. What a
// per-tenant budget needs beside it is the CompileGate below: `admit` is asked
// before a compile takes a place and may refuse it or send it to the long
// lane, and `done` is told what the compile used. The gate is called by
// GrammarCompilerService::compile, not by this class. Both are C++ only: no C
// ABI and no plugin-host binding exists for them yet, and no caller sets one
// outside the tests.
//
// No XGrammar and no HTTP here: the unit tests drive this class alone.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tnd {
namespace server {

enum class CompileLane { kShort, kLong };

struct CompileLaneOptions {
  int slots = 1;      // compiles that may run at once (before rule 4)
  int long_slots = 1; // of them, how many may be long
  int overrun_slots = 0;
  int long_pass_limit = 4;
  std::chrono::nanoseconds short_run_limit = std::chrono::seconds(1);
  // Rule 6. 0: no bound for this lane. A long bound of 0 turns rule 8 off too.
  int max_short_waiting = 0;
  int max_long_waiting = 0;
  // Rule 8: the server's HTTP workers without the ones kept for /health and
  // /metrics. 0: not known, rule 8 is off.
  int http_workers = 0;
  double long_http_share = 1;
  // long_slots = half the slots, at least 1, and always one slot fewer than
  // `slots` when there are two or more: with 2 slots, 1 is long and 1 is never
  // long. overrun_slots = the slots that are never long.
  // The queue bounds here are UNMEASURED first values, for a caller that knows
  // no HTTP pool. A waiting compile holds one thread. Long: kLongWaitingPerSlot
  // per long slot; a long compile takes 0.25 s to about 10 s, so the last in a
  // full queue waits seconds to tens of seconds. Short: kShortWaitingPerSlot per
  // slot; a short compile takes at most short_run_limit before it is recounted.
  // The HTTP server replaces both from its pool
  // (GrammarCompilerOptions::within_http_workers).
  static CompileLaneOptions derive(int slots);
};
inline constexpr int kLongWaitingPerSlot = 4;
inline constexpr int kShortWaitingPerSlot = 64;

// The counts an admission decision reads.
struct LaneCounts {
  int slots = 0, long_slots = 0;
  int short_running = 0; // short compiles inside their run limit, and held slots
  int long_running = 0;  // long compiles
  int long_passed = 0;   // short compiles admitted while a long one waited, since the last long admission
  int long_pass_limit = 0;
  int recounted_running = 0; // short compiles past their run limit (rule 4): they hold no slot
};

struct WaitingCompile {
  CompileLane lane = CompileLane::kShort;
  uint64_t owner = 0;    // the tenant's id (tnd_request_ctx.tenant_id); 0: none
  uint64_t arrival = 0;  // order of arrival, lower first
  double cost_units = 0; // the estimate (grammar_cost.h); 0: not given
};

// Returns the index in `waiting` (arrival order) of the compile to admit now,
// or -1 for none. Called again after each admission until it returns -1. It
// runs under the lanes' lock: it must not block and must not call the lanes.
using AdmissionPolicy = std::function<int(const LaneCounts &, const std::vector<WaitingCompile> &)>;

// ---- The gate: before a compile queues, and after it ends ---------------------

// What `admit` is told about one compile. Not called for a constraint the
// server compiled before (no lane, no slot), nor for one the cost limits
// refuse, nor for a request that waits for another request's compile (rule 7).
struct CompileRequest {
  CompileLane lane = CompileLane::kShort; // the lane the estimate chose
  uint64_t owner = 0;                     // the tenant's id; 0: none
  double cost_units = 0;                  // the estimate (grammar_cost.h)
};

struct CompileVerdict {
  enum class Action {
    kAdmit,  // take a place in the lane's queue
    kDemote, // the same, in the long lane (lower priority, the long slots only)
    kRefuse, // no place, no thread: the HTTP handler answers `status` with Retry-After
  };
  Action action = Action::kAdmit;
  // kRefuse only. 429: the owner used up its own allowance; 503: the server is
  // busy. The metrics count the refusal by this status (http_server.cpp,
  // grammar_timeout_slot): 400, 404, 500 and 503 under their own code, any
  // other as "unknown".
  int status = 429;
  uint64_t retry_after_ms = 1000; // less than 1000 is answered as 1000 (GrammarCompileRefused)
  std::string code = "grammar_compile_refused"; // the `code` of the error body
  std::string reason;                           // its message
};

// What `done` is told. Exactly once for every compile `admit` did not refuse,
// when the compile holds no slot any more: after it compiled, after XGrammar
// rejected it, after its deadline or its wait limit (rule 8) passed while it
// waited, and when the queue
// was full or no thread could be made (ran and waited are then 0). `done`
// follows the slot, not the waiting request: a request that gave up at its
// deadline while the compile ran is reported when that compile ends.
struct CompileUsage {
  CompileLane lane = CompileLane::kShort; // as admitted (after a demotion)
  uint64_t owner = 0;
  double cost_units = 0;
  std::chrono::nanoseconds waited{0}; // in the queue
  std::chrono::nanoseconds ran{0};    // holding a slot, wall clock
  bool started = false;               // it got a slot
  bool compiled = false;              // it ended with a compiled grammar
};

// Either function may be empty. Both are called outside every lock of the
// lanes, `admit` on the request's thread and `done` on the compile's. One that
// throws is counted (GrammarCompilerService::Stats::gate_errors); `admit` then
// admits.
struct CompileGate {
  std::function<CompileVerdict(const CompileRequest &)> admit;
  std::function<void(const CompileUsage &)> done;
};

// Rules 1 to 3 above, first come first served inside a lane.
int default_admission(const LaneCounts &counts, const std::vector<WaitingCompile> &waiting);
// The two tests the default policy is made of; a replacement policy keeps them.
bool short_may_start(const LaneCounts &counts);
bool long_may_start(const LaneCounts &counts);

class CompileLanes : public std::enable_shared_from_this<CompileLanes> {
public:
  explicit CompileLanes(const CompileLaneOptions &options,
                        AdmissionPolicy policy = default_admission);

  // Replaces the admission policy (rules 1 to 3). Null: the default policy.
  // The slot bounds stay the lanes' own: a policy orders the queue, it cannot
  // admit past them.
  void set_policy(AdmissionPolicy policy);

  // A place in a lane's queue (rule 6). Gives the place back when destroyed
  // unless acquire() took it.
  class Place {
  public:
    Place() = default;
    Place(Place &&other) noexcept;
    Place &operator=(Place &&other) noexcept;
    ~Place();
    explicit operator bool() const { return lanes_ != nullptr; }
    CompileLane lane() const { return lane_; }
    // Rule 8: the latest time this place may still wait for a slot. max():
    // no such limit, the place was inside the share.
    std::chrono::steady_clock::time_point wait_until() const { return wait_until_; }

  private:
    friend class CompileLanes;
    void give_back() noexcept;
    std::shared_ptr<CompileLanes> lanes_;
    CompileLane lane_ = CompileLane::kShort;
    uint64_t arrival_ = 0;
    std::chrono::steady_clock::time_point wait_until_ = std::chrono::steady_clock::time_point::max();
  };
  // Takes a place in `lane`'s queue. An empty Place: the queue is full (rule
  // 6). Never waits. Call it before making the compile's thread. The order of
  // arrival is the order of these calls, not the order in which the compiles'
  // threads then reach acquire(): a compile whose thread starts late keeps its
  // turn. `http_held` > 0: the caller holds an HTTP worker, and rule 8 applies
  // to a long compile: past the share the place may wait at most
  // short_run_limit (Place::wait_until). 0: only rule 6 holds.
  Place enter(CompileLane lane, int http_held = 0);

  // Rule 7: a request that waits for another request's compile. Counted until
  // it is destroyed.
  class Seat {
  public:
    Seat() = default;
    Seat(Seat &&other) noexcept : lanes_(std::move(other.lanes_)), lane_(other.lane_) {}
    Seat &operator=(Seat &&) = delete;
    ~Seat();
    explicit operator bool() const { return lanes_ != nullptr; }

  private:
    friend class CompileLanes;
    std::shared_ptr<CompileLanes> lanes_;
    CompileLane lane_ = CompileLane::kShort;
  };
  // `lane`: the lane of the compile it waits for. `lane_at`: when that compile
  // took its place in the queue; rule 8 refuses no seat before short_run_limit
  // has passed since then. An empty Seat: rule 8 leaves no HTTP worker for it,
  // which only happens for a long compile. Never waits.
  Seat take_seat(CompileLane lane, int http_held = 0,
                 std::chrono::steady_clock::time_point lane_at = std::chrono::steady_clock::time_point::min());

  // One admitted compile. Gives its slot back when destroyed.
  class Ticket {
  public:
    Ticket() = default;
    Ticket(Ticket &&other) noexcept;
    Ticket &operator=(Ticket &&other) noexcept;
    ~Ticket();
    explicit operator bool() const { return entry_ != nullptr; }
    // Call on the thread that compiles, when that thread ends with the
    // compile: a long compile drops to the long lane's priority now, and a
    // short one is dropped later if rule 4 recounts it.
    void bind_compile_thread();
    // kLong for a long compile and for a short one rule 4 recounted.
    CompileLane lane() const;
    // An empty ticket because the place's wait limit passed (rule 8), not a
    // deadline: the request is refused as a full queue is.
    bool refused() const { return refused_; }
    void release() noexcept;

  private:
    friend class CompileLanes;
    struct Entry;
    std::shared_ptr<CompileLanes> lanes_;
    std::shared_ptr<Entry> entry_;
    bool refused_ = false;
  };

  static constexpr std::chrono::steady_clock::time_point kNoDeadline =
      std::chrono::steady_clock::time_point::max();
  // The last deadline of those who wait for a compile. Asked under the lanes'
  // lock when the one it gave before has passed, so it must not block, throw or
  // call the lanes. A later answer keeps the compile in its place.
  using GiveUpAt = std::function<std::chrono::steady_clock::time_point()>;
  // Waits for a slot, in the place enter() gave. An empty ticket: the deadline
  // passed first, the place's wait limit passed (refused()), or `place` was
  // empty. Throws only std::bad_alloc, and then the place is given back and
  // nothing of this call stays in the queue.
  Ticket acquire(Place place, const GiveUpAt &give_up_at, uint64_t owner = 0, double cost_units = 0);
  Ticket acquire(Place place, std::chrono::steady_clock::time_point deadline = kNoDeadline,
                 uint64_t owner = 0, double cost_units = 0);
  // enter() without the queue bound, then acquire(). For callers that have
  // their own thread already (the unit tests).
  Ticket acquire(CompileLane lane,
                 std::chrono::steady_clock::time_point deadline = kNoDeadline, uint64_t owner = 0);

  // Tests: take `n` slots out of use (as compiles of no lane), and give them back.
  void block_slots(int n);
  void unblock_slots(int n);

  struct Stats {
    LaneCounts counts;
    int short_waiting = 0, long_waiting = 0; // places taken and not yet admitted
    int seated = 0;      // rule 7: requests that wait for another request's compile
    int long_seated = 0; // of them, for a long one
    uint64_t short_admitted = 0, long_admitted = 0;
    uint64_t recounted = 0; // rule 4
    uint64_t gave_up = 0;   // deadline passed while waiting
    uint64_t short_queue_full = 0, long_queue_full = 0; // refusals by rules 6 and 8
    // Rule 8: long places given past the share, each with a wait limit of
    // short_run_limit. Those whose limit passed are in long_queue_full too.
    uint64_t long_past_share = 0;
    uint64_t policy_errors = 0; // the policy threw, or an admission ran out of memory
    // The mean time a long compile held its slot, over those that ended
    // (weighted to the recent ones); 0: none ended yet.
    std::chrono::nanoseconds long_run_mean{0};
  };
  Stats stats();
  const CompileLaneOptions &options() const { return options_; }
  std::string describe() const;

private:
  struct Waiter;
  LaneCounts counts_locked() const;
  void admit_locked() noexcept;
  void recount_locked(std::chrono::steady_clock::time_point now) noexcept;
  std::chrono::steady_clock::time_point next_recount_locked() const;
  // The front waiter watches rule 4's recount time for every waiter. Wakes it
  // when that time is now earlier than the time it sleeps until.
  void wake_front_locked() noexcept;
  void finish(const std::shared_ptr<Ticket::Entry> &entry) noexcept;
  Place place_locked(CompileLane lane);
  bool http_room_locked(CompileLane lane, int http_held) const; // rule 8

  const CompileLaneOptions options_;
  AdmissionPolicy policy_;
  std::mutex mu_;
  // No condition variable here: each Waiter has its own (since 2026-12-26).
  // One shared by all made every finished compile wake every waiter, and each
  // woken waiter scanned the whole queue. Measured on a 16-core arm64 macOS
  // host, 2 slots, compiles that cost nothing: 512 waiting compiles drained in 334 ms
  // wall and 2,449 ms CPU with the shared one, 7 ms and 17 ms with one each;
  // 1,024 in 2,070 ms and 12,620 ms against 24 ms and 42 ms.
  int blocked_ = 0;
  int short_running_ = 0, long_running_ = 0, recounted_running_ = 0, long_passed_ = 0;
  int places_[2] = {0, 0}; // by lane: places taken and not yet admitted
  int seated_[2] = {0, 0}; // by lane: rule 7
  uint64_t arrivals_ = 0;
  std::list<Waiter *> waiting_;                          // arrival order
  std::list<std::shared_ptr<Ticket::Entry>> short_runs_; // start order
  double long_run_mean_ns_ = 0;
  Stats totals_;
};

// The long lane's thread priority. Linux: the calling thread's nice value
// becomes kLongLaneNice (per-thread on Linux; an unprivileged thread cannot
// raise it back, which is why a compile runs on a thread of its own). macOS:
// the utility QoS class. Threads the calling thread creates afterwards inherit
// it on both, and XGrammar creates its worker threads inside the compile.
// Returns false when the system refused.
bool lower_thread_priority();
// Linux only: the same for another thread of this process, by its kernel
// thread id. Returns false elsewhere.
bool lower_thread_priority_of(int64_t thread_id);
// The calling thread's kernel thread id (Linux), else 0.
int64_t current_thread_id();
// The calling thread's nice value (Linux) or QoS class number (macOS).
int current_thread_priority();
// UNMEASURED: nice 10 gives a long compile about a tenth of a core against one
// busy thread at nice 0 (the kernel's weight table: 110 against 1024). Nice 19
// (weight 15) would make a 2 s compile hold its slot for minutes on a busy
// host. The idle class (SCHED_IDLE) can get no time at all, which would break
// rule 3.
inline constexpr int kLongLaneNice = 10;

} // namespace server
} // namespace tnd

#endif // TND_SERVER_GRAMMAR_COMPILE_LANES_H
