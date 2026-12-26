// CUDA MoE aligner launcher (raw pointers, no torch). It sorts routed slots by
// expert and pads each expert's segment to a whole number of GEMM blocks, in one
// launch. Same output as the Triton `moe_align_fused_kernel` in
// python/tnd/kernels/fused_moe_triton.py, bit for bit.
//
// Caller: csrc/torch_bindings.cpp (torch op `tnd_paged::moe_align`).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace tnd {
namespace moe {

// Largest routed-slot count one launch takes. The kernel runs one thread per
// slot in one block of this many threads.
constexpr int kMoeAlignMaxSlots = 1024;
// Largest expert count one launch takes. The shared-memory bitset is
// [kMoeAlignMaxSlots / 32][kMoeAlignMaxExperts] words: 32 KB.
constexpr int kMoeAlignMaxExperts = 256;

// Rows of `sorted_ids`: numel + num_experts * (block_size - 1).
inline int64_t moe_align_max_padded(int64_t numel, int64_t num_experts,
                                    int64_t block_size) {
  return numel + num_experts * (block_size - 1);
}

// Entries of `expert_ids`: ceil(max_padded / block_size).
inline int64_t moe_align_max_blocks(int64_t numel, int64_t num_experts,
                                    int64_t block_size) {
  return (moe_align_max_padded(numel, num_experts, block_size) + block_size -
          1) /
         block_size;
}

// Aligns `numel` routed slots into blocks of `block_size` rows.
//
// Inputs: `topk_ids` is int32 [numel], the expert of each routed slot. An id
// outside [0, num_experts) (the EP sentinel num_experts, or anything else) gets
// no row and no block.
//
// Outputs, all int32 and written in full by the kernel (no pre-fill needed):
// - `sorted_ids` [moe_align_max_padded(...)]: expert e owns rows
//   [start_e, start_e + padded_e), padded_e = count_e rounded up to block_size,
//   start_e = sum of padded_k for k < e. Its first count_e rows hold its slots
//   in increasing slot order; every other row, the tail past num_post included,
//   holds `numel`.
// - `expert_ids` [moe_align_max_blocks(...)]: entry b is the expert that owns
//   row b * block_size, for b < num_post / block_size. Later entries are not
//   written.
// - `num_post` [1]: the sum of padded_e over all experts.
//
// The order is deterministic: two calls on the same ids give the same bits.
// No host read and no allocation, so the launch can be captured in a CUDA graph.
//
// Returns cudaErrorInvalidValue without launching when numel is outside
// [0, kMoeAlignMaxSlots], num_experts is outside [1, kMoeAlignMaxExperts],
// block_size < 1, moe_align_max_padded(...) > INT32_MAX, or a pointer the call
// writes or reads is null. numel == 0 still launches: it writes num_post = 0
// and fills sorted_ids with 0.
cudaError_t launch_moe_align(const int32_t *topk_ids, int32_t *sorted_ids,
                             int32_t *expert_ids, int32_t *num_post, int numel,
                             int num_experts, int block_size,
                             cudaStream_t stream);

}  // namespace moe
}  // namespace tnd
