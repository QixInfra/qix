#include "csrc/server/grammar_compile_lanes.h"

#include <algorithm>
#include <iterator>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace tnd {
namespace server {

using Clock = std::chrono::steady_clock;

CompileLaneOptions CompileLaneOptions::derive(int slots) {
  CompileLaneOptions o;
  o.slots = std::max(1, slots);
  o.long_slots = o.slots == 1 ? 1 : std::max(1, o.slots / 2);
  o.overrun_slots = o.slots - o.long_slots;
  o.max_long_waiting = kLongWaitingPerSlot * o.long_slots;
  o.max_short_waiting = kShortWaitingPerSlot * o.slots;
  return o;
}

bool short_may_start(const LaneCounts &c) { return c.short_running + c.long_running < c.slots; }

bool long_may_start(const LaneCounts &c) {
  return c.long_running < c.long_slots && c.short_running + c.long_running < c.slots;
}

int default_admission(const LaneCounts &c, const std::vector<WaitingCompile> &waiting) {
  int first_short = -1, first_long = -1;
  for (size_t i = 0; i < waiting.size() && (first_short < 0 || first_long < 0); ++i) {
    if (waiting[i].lane == CompileLane::kShort && first_short < 0) first_short = static_cast<int>(i);
    if (waiting[i].lane == CompileLane::kLong && first_long < 0) first_long = static_cast<int>(i);
  }
  // Rule 3: a long compile that was passed `long_pass_limit` times takes the
  // next slot the long lane may use. Short compiles wait for it. Not while
  // long compiles hold every long slot: then it waits for one of them, and
  // short compiles are not what keeps it out. (`long_running` holds no
  // recounted compile, so a short compile that overran cannot switch this off.)
  if (first_long >= 0 && c.long_passed >= c.long_pass_limit && c.long_running < c.long_slots)
    return long_may_start(c) ? first_long : -1;
  if (first_short >= 0 && short_may_start(c)) return first_short;
  if (first_long >= 0 && long_may_start(c)) return first_long;
  return -1;
}

struct CompileLanes::Ticket::Entry {
  CompileLane lane = CompileLane::kShort;
  Clock::time_point started;
  int64_t thread_id = 0; // set by bind_compile_thread
  bool bound = false;
  bool recounted = false;
  bool done = false;
};

struct CompileLanes::Waiter {
  WaitingCompile info;
  std::shared_ptr<Ticket::Entry> entry; // made by acquire() before it waits
  std::list<Waiter *>::iterator at;     // in waiting_
  bool admitted = false;
  const GiveUpAt *give_up_at = nullptr;
  Clock::time_point deadline = kNoDeadline; // the last answer; set after the first look for a free slot
  Clock::time_point wait_until = kNoDeadline; // rule 8: Place::wait_until
  // Signalled when admit_locked admits this waiter, and when it is the front
  // waiter and the recount time moved before `wake` (wake_front_locked).
  std::condition_variable cv;
  Clock::time_point wake = kNoDeadline; // when its thread wakes by itself
  // Its thread may not have woken yet. A slot that frees now is not for a
  // compile nobody waits for, nor for one whose wait limit passed.
  bool nobody_waits(Clock::time_point now) const {
    return now >= wait_until || (now >= deadline && now >= (*give_up_at)());
  }
};

CompileLanes::CompileLanes(const CompileLaneOptions &options, AdmissionPolicy policy)
    : options_(options), policy_(policy ? std::move(policy) : AdmissionPolicy(default_admission)) {}

void CompileLanes::set_policy(AdmissionPolicy policy) {
  std::lock_guard<std::mutex> lk(mu_);
  policy_ = policy ? std::move(policy) : AdmissionPolicy(default_admission);
  admit_locked();
  wake_front_locked();
}

void CompileLanes::wake_front_locked() noexcept {
  if (waiting_.empty()) return;
  Waiter *front = waiting_.front();
  if (next_recount_locked() < front->wake) front->cv.notify_one();
}

void CompileLanes::recount_locked(Clock::time_point now) noexcept {
  while (!short_runs_.empty() && recounted_running_ < options_.overrun_slots) {
    const std::shared_ptr<Ticket::Entry> &e = short_runs_.front();
    if (now - e->started < options_.short_run_limit) break;
    e->recounted = true;
    --short_running_;
    ++recounted_running_;
    ++totals_.recounted;
    // The compile's own thread only; see rule 4 for what this does not reach.
    if (e->bound) lower_thread_priority_of(e->thread_id);
    short_runs_.pop_front();
  }
}

Clock::time_point CompileLanes::next_recount_locked() const {
  if (short_runs_.empty() || recounted_running_ >= options_.overrun_slots) return kNoDeadline;
  return short_runs_.front()->started + options_.short_run_limit;
}

LaneCounts CompileLanes::counts_locked() const {
  LaneCounts c;
  c.slots = options_.slots;
  c.long_slots = options_.long_slots;
  c.short_running = short_running_ + blocked_;
  c.long_running = long_running_;
  c.recounted_running = recounted_running_;
  c.long_passed = long_passed_;
  c.long_pass_limit = options_.long_pass_limit;
  return c;
}

// Never throws: it runs where a compile ends (a destructor) and where a waiter
// stands in the queue by a pointer to its stack. A failure admits nobody this
// turn; every waiter is woken to run it again.
// It wakes only the waiters it admits, and the front waiter when the recount
// time moved before the time that waiter sleeps until.
void CompileLanes::admit_locked() noexcept {
  if (waiting_.empty()) return;
  try {
    std::vector<WaitingCompile> view;
    std::vector<Waiter *> who;
    view.reserve(waiting_.size());
    who.reserve(waiting_.size());
    int longs_waiting = 0;
    const Clock::time_point now = Clock::now();
    for (Waiter *w : waiting_) {
      if (w->nobody_waits(now)) continue;
      view.push_back(w->info);
      who.push_back(w);
      longs_waiting += w->info.lane == CompileLane::kLong;
    }
    bool admitted_any = false;
    while (!view.empty()) {
      if (longs_waiting == 0) long_passed_ = 0;
      const LaneCounts c = counts_locked();
      int pick;
      try {
        pick = policy_(c, view);
      } catch (...) {
        // A policy that throws must not stop the lanes: the default decides.
        ++totals_.policy_errors;
        pick = default_admission(c, view);
      }
      if (pick < 0 || pick >= static_cast<int>(view.size())) break;
      const bool is_long = view[static_cast<size_t>(pick)].lane == CompileLane::kLong;
      // A policy orders the queue. It cannot admit past the slots.
      if (is_long ? !long_may_start(c) : !short_may_start(c)) break;
      Waiter *w = who[static_cast<size_t>(pick)];
      w->entry->lane = w->info.lane;
      w->entry->started = Clock::now();
      if (!is_long) short_runs_.push_back(w->entry); // the one step that can throw: before any count moves
      if (is_long) {
        ++long_running_;
        ++totals_.long_admitted;
        long_passed_ = 0;
        --longs_waiting;
      } else {
        ++short_running_;
        ++totals_.short_admitted;
        if (longs_waiting > 0) ++long_passed_;
      }
      --places_[is_long ? 1 : 0];
      waiting_.erase(w->at);
      w->admitted = true;
      w->cv.notify_one();
      view.erase(view.begin() + pick);
      who.erase(who.begin() + pick);
      admitted_any = true;
    }
    // A short compile that started can bring the recount time forward, and
    // the front waiter may be a new one.
    if (admitted_any) wake_front_locked();
  } catch (...) {
    ++totals_.policy_errors;
    for (Waiter *w : waiting_) w->cv.notify_one();
  }
}

CompileLanes::Place CompileLanes::place_locked(CompileLane lane) {
  ++places_[lane == CompileLane::kLong ? 1 : 0];
  Place p;
  p.lanes_ = shared_from_this();
  p.lane_ = lane;
  p.arrival_ = arrivals_++;
  return p;
}

bool CompileLanes::http_room_locked(CompileLane lane, int http_held) const {
  if (options_.http_workers <= 0 || http_held <= 0) return true;
  // A quick request holds its worker for milliseconds, as a request with no
  // grammar does: rule 6 alone bounds it.
  if (lane == CompileLane::kShort || options_.max_long_waiting <= 0) return true;
  // Every slow request holds a worker, its own. A compile whose request gave
  // up holds none and is counted all the same, until it ends.
  const int slow = places_[1] + seated_[1] + long_running_;
  return slow < options_.long_http_share * options_.http_workers;
}

CompileLanes::Place CompileLanes::enter(CompileLane lane, int http_held) {
  std::lock_guard<std::mutex> lk(mu_);
  const Clock::time_point now = Clock::now();
  recount_locked(now);
  const bool is_long = lane == CompileLane::kLong;
  const int cap = is_long ? options_.max_long_waiting : options_.max_short_waiting;
  // Rule 6: a compile that can start at once waits for nobody, so the bound is
  // on those that would stand behind others.
  const LaneCounts c = counts_locked();
  const bool starts_now = places_[is_long ? 1 : 0] == 0 && (is_long ? long_may_start(c) : short_may_start(c));
  const bool full = cap > 0 && places_[is_long ? 1 : 0] >= cap;
  if (!starts_now && full) {
    ++(is_long ? totals_.long_queue_full : totals_.short_queue_full);
    return Place();
  }
  // Rule 8, in both cases: past the share a slow request may wait for a slot
  // only as long as a short compile may run. Counted before the place is.
  const bool past_share = !http_room_locked(lane, http_held);
  Place p = place_locked(lane);
  if (past_share) {
    p.wait_until_ = now + options_.short_run_limit;
    ++totals_.long_past_share;
  }
  return p;
}

CompileLanes::Seat CompileLanes::take_seat(CompileLane lane, int http_held, Clock::time_point lane_at) {
  const bool is_long = lane == CompileLane::kLong;
  Seat seat;
  // Rule 8, for a request that joins: refused only once the compile it joins
  // has had its place for short_run_limit. It counts all the same.
  const bool new_compile = lane_at != Clock::time_point::min() && Clock::now() - lane_at < options_.short_run_limit;
  std::lock_guard<std::mutex> lk(mu_);
  if (!new_compile && !http_room_locked(lane, http_held)) {
    ++(is_long ? totals_.long_queue_full : totals_.short_queue_full);
    return seat;
  }
  ++seated_[is_long ? 1 : 0];
  seat.lanes_ = shared_from_this();
  seat.lane_ = lane;
  return seat;
}

CompileLanes::Seat::~Seat() {
  if (!lanes_) return;
  std::lock_guard<std::mutex> lk(lanes_->mu_);
  --lanes_->seated_[lane_ == CompileLane::kLong ? 1 : 0];
}

CompileLanes::Ticket CompileLanes::acquire(CompileLane lane, Clock::time_point deadline, uint64_t owner) {
  Place place;
  {
    std::lock_guard<std::mutex> lk(mu_);
    place = place_locked(lane);
  }
  return acquire(std::move(place), deadline, owner, 0);
}

CompileLanes::Ticket CompileLanes::acquire(Place place, Clock::time_point deadline, uint64_t owner,
                                           double cost_units) {
  return acquire(std::move(place), [deadline] { return deadline; }, owner, cost_units);
}

CompileLanes::Ticket CompileLanes::acquire(Place place, const GiveUpAt &give_up_at, uint64_t owner,
                                           double cost_units) {
  if (!place) return Ticket();
  // Everything that allocates happens before this compile is in the queue;
  // `place` gives its place back if one of them throws.
  Ticket t;
  t.lanes_ = shared_from_this();
  Waiter w;
  w.entry = std::make_shared<Ticket::Entry>();
  w.info.lane = place.lane_;
  w.info.owner = owner;
  w.info.cost_units = cost_units;
  w.give_up_at = &give_up_at;
  w.wait_until = place.wait_until_;
  std::unique_lock<std::mutex> lk(mu_);
  // In the order the places were taken. Almost always that is the end of the
  // list; a compile whose thread was slower than a later one's steps in front.
  w.info.arrival = place.arrival_;
  auto after = waiting_.end();
  while (after != waiting_.begin() && (*std::prev(after))->info.arrival > w.info.arrival) --after;
  w.at = waiting_.insert(after, &w);
  place.lanes_.reset(); // the place is the waiter's now: admit_locked or the lines below give it back
  Clock::time_point now = Clock::now();
  while (true) { // nothing in this loop throws
    // Woken because it was admitted: nothing to look at.
    if (!w.admitted) {
      recount_locked(now);
      admit_locked();
    }
    if (w.admitted) break;
    if (w.deadline == kNoDeadline || now >= w.deadline) w.deadline = give_up_at(); // somebody else may still wait
    if (now >= w.deadline || now >= w.wait_until) {
      const bool is_long = w.info.lane == CompileLane::kLong;
      const bool was_front = waiting_.front() == &w;
      waiting_.erase(w.at);
      --places_[is_long ? 1 : 0];
      if (was_front) wake_front_locked(); // the next one watches the recount time now
      Ticket gone;
      if (now >= w.deadline) {
        ++totals_.gave_up;
      } else { // rule 8: the wait limit of a place past the share
        ++(is_long ? totals_.long_queue_full : totals_.short_queue_full);
        gone.refused_ = true;
      }
      return gone;
    }
    // Wake at the deadline or the wait limit. The front waiter also wakes when
    // a running short compile reaches its run limit: nobody else recounts it
    // while every thread waits. Whoever moves that time earlier, or makes
    // another waiter the front one, wakes the front waiter (wake_front_locked).
    const Clock::time_point own = std::min(w.deadline, w.wait_until);
    w.wake = waiting_.front() == &w ? std::min(own, next_recount_locked()) : own;
    if (w.wake == kNoDeadline)
      w.cv.wait(lk);
    else
      w.cv.wait_until(lk, w.wake);
    now = Clock::now();
  }
  t.entry_ = std::move(w.entry);
  return t;
}

void CompileLanes::finish(const std::shared_ptr<Ticket::Entry> &entry) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (entry->done) return;
  entry->done = true;
  if (entry->recounted) {
    --recounted_running_;
  } else if (entry->lane == CompileLane::kLong) {
    --long_running_;
    // One number for the long queue's Retry-After. A quarter of the newest
    // run each time: UNMEASURED choice, it only has to follow the last few.
    const double ran = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - entry->started).count());
    long_run_mean_ns_ = long_run_mean_ns_ <= 0 ? ran : 0.75 * long_run_mean_ns_ + 0.25 * ran;
  } else {
    --short_running_;
    short_runs_.remove(entry);
  }
  recount_locked(Clock::now());
  admit_locked();
  // A recounted compile that ended lets rule 4 recount another one.
  wake_front_locked();
}

void CompileLanes::block_slots(int n) {
  std::lock_guard<std::mutex> lk(mu_);
  blocked_ += n;
}

void CompileLanes::unblock_slots(int n) {
  std::lock_guard<std::mutex> lk(mu_);
  blocked_ -= n;
  admit_locked();
  wake_front_locked();
}

CompileLanes::Stats CompileLanes::stats() {
  std::lock_guard<std::mutex> lk(mu_);
  recount_locked(Clock::now());
  admit_locked();
  Stats s = totals_;
  s.counts = counts_locked();
  s.short_waiting = places_[0];
  s.long_run_mean = std::chrono::nanoseconds(static_cast<int64_t>(long_run_mean_ns_));
  s.long_waiting = places_[1];
  s.seated = seated_[0] + seated_[1];
  s.long_seated = seated_[1];
  return s;
}

std::string CompileLanes::describe() const {
  std::string d;
  if (options_.slots < 2)
    d = "lanes: 1 slot, shared by short and long compiles (no slot is kept for short ones)";
  else
    d = "lanes: at most " + std::to_string(options_.long_slots) + " of " + std::to_string(options_.slots) +
        " slots for long compiles";
  d += ", a long compile is passed at most " + std::to_string(options_.long_pass_limit) +
       " times, a short compile is recounted after " +
       std::to_string(
           std::chrono::duration_cast<std::chrono::milliseconds>(options_.short_run_limit).count()) +
       " ms (at most " + std::to_string(options_.overrun_slots) + " at a time), at most " +
       std::to_string(options_.max_short_waiting) + " short and " + std::to_string(options_.max_long_waiting) +
       " long compiles wait (0 = no bound)";
  if (options_.http_workers > 0 && options_.max_long_waiting > 0)
    d += "; requests that wait for a long compile or run one hold " +
         std::to_string(static_cast<int>(options_.long_http_share * 100)) + " % of the " +
         std::to_string(options_.http_workers) + " HTTP workers, and past that a long compile waits at most " +
         std::to_string(
             std::chrono::duration_cast<std::chrono::milliseconds>(options_.short_run_limit).count()) +
         " ms for a slot";
  return d;
}

CompileLanes::Place::Place(Place &&o) noexcept
    : lanes_(std::move(o.lanes_)), lane_(o.lane_), arrival_(o.arrival_), wait_until_(o.wait_until_) {}

CompileLanes::Place &CompileLanes::Place::operator=(Place &&o) noexcept {
  if (this != &o) {
    give_back();
    lanes_ = std::move(o.lanes_);
    lane_ = o.lane_;
    arrival_ = o.arrival_;
    wait_until_ = o.wait_until_;
  }
  return *this;
}

CompileLanes::Place::~Place() { give_back(); }

void CompileLanes::Place::give_back() noexcept {
  if (!lanes_) return;
  {
    std::lock_guard<std::mutex> lk(lanes_->mu_);
    --lanes_->places_[lane_ == CompileLane::kLong ? 1 : 0];
  }
  lanes_.reset();
}

CompileLanes::Ticket::Ticket(Ticket &&o) noexcept
    : lanes_(std::move(o.lanes_)), entry_(std::move(o.entry_)), refused_(o.refused_) {}

CompileLanes::Ticket &CompileLanes::Ticket::operator=(Ticket &&o) noexcept {
  if (this != &o) {
    release();
    lanes_ = std::move(o.lanes_);
    entry_ = std::move(o.entry_);
    refused_ = o.refused_;
  }
  return *this;
}

CompileLanes::Ticket::~Ticket() { release(); }

void CompileLanes::Ticket::release() noexcept {
  if (lanes_ && entry_) lanes_->finish(entry_);
  lanes_.reset();
  entry_.reset();
}

CompileLane CompileLanes::Ticket::lane() const {
  if (!entry_) return CompileLane::kShort;
  std::lock_guard<std::mutex> lk(lanes_->mu_);
  return entry_->recounted ? CompileLane::kLong : entry_->lane;
}

void CompileLanes::Ticket::bind_compile_thread() {
  if (!entry_) return;
  bool is_long;
  {
    std::lock_guard<std::mutex> lk(lanes_->mu_);
    entry_->thread_id = current_thread_id();
    entry_->bound = true;
    is_long = entry_->lane == CompileLane::kLong || entry_->recounted;
  }
  if (is_long) lower_thread_priority();
}

// ---- Thread priority ----------------------------------------------------------

int64_t current_thread_id() {
#if defined(__linux__)
  return static_cast<int64_t>(::syscall(SYS_gettid));
#else
  return 0;
#endif
}

bool lower_thread_priority_of(int64_t thread_id) {
#if defined(__linux__)
  // On Linux a nice value belongs to one thread, and PRIO_PROCESS with a
  // thread id sets that thread's (setpriority(2), "C library/kernel differences").
  return thread_id > 0 &&
         ::setpriority(PRIO_PROCESS, static_cast<id_t>(thread_id), kLongLaneNice) == 0;
#else
  (void)thread_id;
  return false;
#endif
}

bool lower_thread_priority() {
#if defined(__linux__)
  return lower_thread_priority_of(current_thread_id());
#elif defined(__APPLE__)
  return ::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0;
#else
  return false;
#endif
}

int current_thread_priority() {
#if defined(__linux__)
  return ::getpriority(PRIO_PROCESS, static_cast<id_t>(current_thread_id()));
#elif defined(__APPLE__)
  qos_class_t qos = QOS_CLASS_UNSPECIFIED;
  int relative = 0;
  ::pthread_get_qos_class_np(::pthread_self(), &qos, &relative);
  return static_cast<int>(qos);
#else
  return 0;
#endif
}

} // namespace server
} // namespace tnd
