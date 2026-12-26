#pragma once
// OutputReserve: how many output tokens the KV fit cap reserves for one row.
//
// The fit cap (SchedulerCore::set_fit_cap) admits a request only while the
// blocks promised to the running rows, plus this request's, fit the KV pool.
// A row's promise is its prompt plus an output reserve. This class owns that
// reserve. It learns from the answer lengths of finished GENERATE requests.
//
// The rule. The pool must hold the SUM of what the admitted rows end up
// with, not each row's worst case. For N rows whose answers have mean m and
// standard deviation s, the sum is about N*m, with a spread of sqrt(N)*s. So
// a reserve per row of
//
//     reserve(N) = max(kFloorTokens, m + kZ * s / sqrt(N))
//
// covers the sum kZ standard deviations above its mean. With many similar
// answers the reserve sits near the mean. With few rows, or with lengths
// that vary a lot, it rises. The old rule was max(64, 2 x m) for every N.
//
// Before the first finish the reserve is kStartTokens (512 tokens assumed,
// times 2: the old rule's start value). The first finish sets m to its
// length and s to m, the spread of an exponential distribution, so a few
// rows reserve more than the old 2 x m (3 x m for one row, 2 x m for four)
// until finished answers show the real spread. That prior is UNMEASURED; it
// fades by (1 - kWeight) per finish.
//
// m and s are exponential moving averages, weight kWeight per finish, so
// the reserve follows a change in the load. O(1) per call, no allocation.
// Not thread-safe: the scheduler's driver thread owns it.
//
// The scheduler still caps the reserve at the request's max_output_tokens
// and never reserves less than the output a request already produced.

#include <cmath>
#include <cstdint>

namespace tnd {

class OutputReserve {
public:
    // The old rule's start value: SchedulerCore::kFitOutInitTokens (512) x 2.
    static constexpr int32_t kStartTokens = 1024;
    // The old rule's floor (kFitOutFloorTokens). UNMEASURED.
    static constexpr int32_t kFloorTokens = 64;
    // Standard deviations of the sum the reserve covers. Replays of one 1x
    // H100 gpt-oss-120b run (2026-12-24, z from 0 to 3) differ by at most 1.3 % in
    // output tok/s at 32-120 rows, where s / sqrt(N) is small; z only matters
    // with few rows. 2 is kept as the margin there, which no replay measured:
    // UNMEASURED for under 30 rows. A replay, not a GPU run.
    static constexpr double kZ = 2.0;
    // Weight of one finish in the moving mean and variance: the old rule's
    // 1/8 (the last 8 to 16 finishes dominate). UNMEASURED.
    static constexpr double kWeight = 1.0 / 8.0;

    // One finished GENERATE request with this many output tokens. Aborted
    // requests MUST NOT be passed: their length says nothing about answers.
    void observe(int32_t answer_tokens) {
        const double x = answer_tokens > 0 ? double(answer_tokens) : 0.0;
        if (finishes_ == 0) {
            mean_ = x;
            var_ = x * x;  // the prior: spread = mean (see the top)
        } else {
            // West's exponentially weighted mean and variance.
            const double d = x - mean_;
            const double inc = kWeight * d;
            mean_ += inc;
            var_ = (1.0 - kWeight) * (var_ + d * inc);
        }
        ++finishes_;
    }

    // Output tokens to reserve per row when `rows` rows share the pool
    // (rows < 1 counts as 1).
    int32_t reserve(int32_t rows) const {
        if (finishes_ == 0)
            return kStartTokens;
        const double n = rows > 1 ? double(rows) : 1.0;
        double r = mean_ + kZ * spread() / std::sqrt(n);
        if (r < double(kFloorTokens))
            r = double(kFloorTokens);
        if (r > double(1 << 30))
            r = double(1 << 30);
        return static_cast<int32_t>(std::ceil(r));
    }

    // Moving mean of the answer length; kStartTokens / 2 before the first finish.
    double mean() const { return finishes_ > 0 ? mean_ : double(kStartTokens) / 2.0; }
    // Moving standard deviation of the answer length; 0 before the first finish.
    double spread() const { return var_ > 0.0 ? std::sqrt(var_) : 0.0; }
    int64_t finishes() const { return finishes_; }

private:
    double mean_ = 0.0;
    double var_ = 0.0;
    int64_t finishes_ = 0;
};

}  // namespace tnd
