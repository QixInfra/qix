// CUDA MoE aligner: one block, one launch. See moe_align.h for the contract.
//
// The kernel runs one thread per routed slot and four steps, split by
// __syncthreads:
//   1. clear the bitset words this call uses;
//   2. each slot sets bit (slot % 32) of word bits[slot / 32][expert];
//   3. thread e counts expert e (popcount of its words), rounds the count up
//      to block_size, and a warp-shuffle scan gives each expert its first row;
//   4. each slot's row is its expert's first row plus its rank, and the rank is
//      the number of set bits of its expert below its own bit. Then the padding
//      rows, the tail rows and expert_ids are written.
// Step 4 writes disjoint rows (slot rows, padding rows, tail rows), so it needs
// no barrier and the outputs need no pre-fill.
//
// The rank comes from the bitset, not from an atomic counter, so slots of one
// expert land in increasing slot order on every run. vLLM's
// moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu, two launches) takes
// its in-expert order from atomics, so that order changes from run to run.
//
// Static shared memory: 32 KB bitset + 3 KB per-expert arrays + 128 B, under
// the 48 KB static limit of every target (sm_80 through sm_120). Only plain
// shared-memory atomics, __popc and __shfl_up_sync are used: all exist on
// sm_70 and later.

#include "csrc/moe/moe_align.h"

#include <climits>

namespace tnd {
namespace moe {
namespace {

// One thread per routed slot at the 1,024-slot limit. UNMEASURED against 256
// or 512 threads with several slots per thread.
constexpr int kThreads = kMoeAlignMaxSlots;
constexpr int kWarps = kThreads / 32;
constexpr int kWords = kMoeAlignMaxSlots / 32;

static_assert(kMoeAlignMaxSlots % 32 == 0, "slots fill whole bitset words");
static_assert(kMoeAlignMaxExperts <= kThreads, "one thread counts one expert");
static_assert(kWords * kMoeAlignMaxExperts * 4 + 3 * kMoeAlignMaxExperts * 4 +
                      kWarps * 4 <
                  48 * 1024,
              "static shared memory stays under 48 KB");

__global__ void __launch_bounds__(kThreads)
    moe_align_kernel(const int32_t *__restrict__ topk_ids,
                     int32_t *__restrict__ sorted_ids,
                     int32_t *__restrict__ expert_ids,
                     int32_t *__restrict__ num_post, int numel,
                     int num_experts, int block_size, int max_padded) {
  // bits[w][e] bit l is set when slot 32 * w + l routes to expert e. Word-major,
  // so the counting threads (one per expert) read consecutive banks.
  __shared__ uint32_t bits[kWords][kMoeAlignMaxExperts];
  __shared__ int s_cnt[kMoeAlignMaxExperts];
  __shared__ int s_start[kMoeAlignMaxExperts];
  __shared__ int s_end[kMoeAlignMaxExperts];
  __shared__ int s_warp_sum[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int words = (numel + 31) >> 5;

  // 1. Clear the words in use; read this thread's slot.
  uint32_t *flat = &bits[0][0];
  for (int i = tid; i < words * kMoeAlignMaxExperts; i += kThreads) {
    flat[i] = 0u;
  }
  int id = -1;
  if (tid < numel) {
    id = topk_ids[tid];
    if (id < 0 || id >= num_experts) {
      id = -1;  // no row, no block
    }
  }
  __syncthreads();

  // 2. One bit per routed slot.
  if (id >= 0) {
    atomicOr(&bits[tid >> 5][id], 1u << lane);
  }
  __syncthreads();

  // 3. Count, pad and scan. Every thread runs the scan (threads past
  // num_experts carry 0), so each warp's __shfl_up_sync has all 32 lanes.
  int cnt = 0;
  if (tid < num_experts) {
    for (int w = 0; w < words; ++w) {
      cnt += __popc(bits[w][tid]);
    }
  }
  const int padded = (cnt + block_size - 1) / block_size * block_size;
  int incl = padded;
  for (int d = 1; d < 32; d <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) {
      incl += up;
    }
  }
  if (lane == 31) {
    s_warp_sum[warp] = incl;
  }
  __syncthreads();
  if (tid < num_experts) {
    for (int w = 0; w < warp; ++w) {  // at most 7 warps before expert 255
      incl += s_warp_sum[w];
    }
    s_cnt[tid] = cnt;
    s_start[tid] = incl - padded;
    s_end[tid] = incl;
    if (tid == num_experts - 1) {
      *num_post = incl;
    }
  }
  __syncthreads();
  const int total = s_end[num_experts - 1];

  // 4a. Slot rows. Rank = set bits of this expert in earlier words, plus the
  // bits below this lane in this word.
  if (id >= 0) {
    const int w0 = tid >> 5;
    int rank = __popc(bits[w0][id] & ((1u << lane) - 1u));
    for (int w = 0; w < w0; ++w) {
      rank += __popc(bits[w][id]);
    }
    sorted_ids[s_start[id] + rank] = tid;
  }

  // 4b. Padding rows: expert e owns padded_e - count_e < block_size of them.
  // Item i is padding row j = i % (block_size - 1) of expert i / (block_size - 1).
  const int pad_max = block_size - 1;
  if (pad_max > 0) {
    const int items = num_experts * pad_max;
    for (int i = tid; i < items; i += kThreads) {
      const int e = i / pad_max;
      const int j = i - e * pad_max;
      const int first_pad = s_start[e] + s_cnt[e];
      if (first_pad + j < s_end[e]) {
        sorted_ids[first_pad + j] = numel;
      }
    }
  }

  // 4c. Tail rows [total, max_padded).
  for (int r = total + tid; r < max_padded; r += kThreads) {
    sorted_ids[r] = numel;
  }

  // 4d. expert_ids: the first expert whose segment ends past the block's first
  // row. Empty experts end where the previous one ends, so they never match.
  const int live_blocks = total / block_size;
  for (int b = tid; b < live_blocks; b += kThreads) {
    const int row = b * block_size;
    int lo = 0;
    int hi = num_experts - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_end[mid] > row) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    expert_ids[b] = lo;
  }
}

}  // namespace

cudaError_t launch_moe_align(const int32_t *topk_ids, int32_t *sorted_ids,
                             int32_t *expert_ids, int32_t *num_post, int numel,
                             int num_experts, int block_size,
                             cudaStream_t stream) {
  if (numel < 0 || numel > kMoeAlignMaxSlots || num_experts < 1 ||
      num_experts > kMoeAlignMaxExperts || block_size < 1) {
    return cudaErrorInvalidValue;
  }
  const int64_t max_padded =
      moe_align_max_padded(numel, num_experts, block_size);
  if (max_padded > INT_MAX) {
    return cudaErrorInvalidValue;
  }
  if (num_post == nullptr || (numel > 0 && topk_ids == nullptr) ||
      (max_padded > 0 && (sorted_ids == nullptr || expert_ids == nullptr))) {
    return cudaErrorInvalidValue;
  }
  moe_align_kernel<<<1, kThreads, 0, stream>>>(
      topk_ids, sorted_ids, expert_ids, num_post, numel, num_experts,
      block_size, static_cast<int>(max_padded));
  return cudaGetLastError();
}

}  // namespace moe
}  // namespace tnd
