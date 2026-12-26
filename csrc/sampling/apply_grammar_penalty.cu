#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace tnd {

namespace {

// Host-only launch check. Kept out of a macro so nvcc device compilation does
// not have to parse fprintf/stderr/abort, which are unavailable in device code.
__host__ inline void tnd_check_kernel_launch(const char* kernel_name,
                                             const char* file, int line) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(kernel_name) + " launch failed at " +
                             file + ":" + std::to_string(line) + ": " +
                             cudaGetErrorString(err));
  }
}

template <typename T>
__device__ __forceinline__ T mask_sentinel();

template <>
__device__ __forceinline__ float mask_sentinel<float>() { return -1e38f; }

template <>
__device__ __forceinline__ __half mask_sentinel<__half>() {
    return __float2half(-65504.0f);
}

template <>
__device__ __forceinline__ __nv_bfloat16 mask_sentinel<__nv_bfloat16>() {
    return __float2bfloat16(-3.38953e38f);
}

/**
 * @brief Warp-level reduction for max value and its index.
 */
__device__ __forceinline__ void warp_reduce_max(float& max_val, int& max_idx) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, max_val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, max_idx, offset);
        if (other_val > max_val) {
            max_val = other_val;
            max_idx = other_idx;
        } else if (other_val == max_val && other_idx < max_idx) {
            max_idx = other_idx;
        }
    }
}

/**
 * @brief Simple logit masking kernel for non-greedy or eager paths.
 */
template <typename T>
__global__ void apply_grammar_penalty_kernel(
    T* __restrict__ logits,                // [batch_size, vocab_size]
    const uint32_t* __restrict__ bitmasks, // [batch_size, bitmask_size]
    int vocab_size,
    int bitmask_size) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_idx = blockIdx.y;

    if (tid >= vocab_size) return;

    int bit_idx = tid % 32;
    int word_idx = tid / 32;

    // A token past the mask's width (the LM head's padding past the tokenizer's vocab) is
    // not a token: disallowed, and its word is never read.
    bool allowed = word_idx < bitmask_size &&
        ((bitmasks[static_cast<size_t>(batch_idx) * bitmask_size + word_idx] >> bit_idx) & 1);

    if (!allowed) {
        logits[batch_idx * vocab_size + tid] = mask_sentinel<T>();
    }
}

// Score `k` of a 16-byte load, as float.
template <typename T>
__device__ __forceinline__ float load_elem(const uint4& v, int k);

template <>
__device__ __forceinline__ float load_elem<float>(const uint4& v, int k) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __uint_as_float(w[k]);
}

template <>
__device__ __forceinline__ float load_elem<__half>(const uint4& v, int k) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    const unsigned short raw = static_cast<unsigned short>(w[k / 2] >> (16 * (k % 2)));
    __half h;
    memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

template <>
__device__ __forceinline__ float load_elem<__nv_bfloat16>(const uint4& v, int k) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __uint_as_float((w[k / 2] >> (16 * (k % 2))) << 16);
}

/**
 * @brief Mask bits of tokens `t0 .. t0 + n - 1` (n <= 8), token `t0` in bit 0.
 *
 * A token before the row (`t0 < 0`), past the row or past the mask's own width (LM-head padding)
 * reads 0: not allowed. Its mask word is never read.
 */
__device__ __forceinline__ uint32_t allowed_bits(const uint32_t* row_mask, int bitmask_size,
                                                 int vocab_size, int t0, int n) {
    const int word = t0 >> 5;                      // floor: -1 for a token before the row
    const int shift = t0 & 31;
    uint32_t bits = (word >= 0 && word < bitmask_size) ? row_mask[word] >> shift : 0u;
    if (shift + n > 32 && word + 1 < bitmask_size) {
        bits |= row_mask[word + 1] << (32 - shift);   // shift >= 25 here, never 0
    }
    if (t0 + n > vocab_size) bits &= (1u << (vocab_size - t0)) - 1u;
    return bits;
}

/**
 * @brief One thread's share of a row: its highest allowed score, the lowest token id on a tie.
 *
 * A thread that reads one score, waits for it and reads the next is limited by memory latency:
 * 196 waits in a row for 201,088 scores, 147 us at 1 row and at 30 (gpt-oss-120b, 1x H100,
 * 2026-12-24). So a thread loads 16 bytes (8 bf16 or fp16 scores, 4 fp32) and issues
 * `kInFlight` loads before it looks at the first: 7 waits. `kInFlight` = 4 is UNMEASURED.
 *
 * Loads are 16-byte aligned whatever the row's start is. The first and the last one can hold
 * scores of the neighbouring rows, which `allowed_bits` rules out. An aligned 16-byte load that
 * holds one byte of the tensor never leaves its memory page.
 */
template <typename T>
__device__ __forceinline__ void scan_row(const T* row_logits, const uint32_t* row_mask,
                                         int vocab_size, int bitmask_size, int tid, int threads,
                                         float& best_val, int& best_idx) {
    constexpr int kPerLoad = 16 / static_cast<int>(sizeof(T));
    constexpr int kInFlight = 4;

    const uintptr_t start = reinterpret_cast<uintptr_t>(row_logits);
    const int head = static_cast<int>((start & 15) / sizeof(T));   // scores before the row
    const uint4* loads = reinterpret_cast<const uint4*>(start & ~static_cast<uintptr_t>(15));
    const int num_loads = (head + vocab_size + kPerLoad - 1) / kPerLoad;

    for (int i = tid; i < num_loads; i += threads * kInFlight) {
        uint4 v[kInFlight];
        uint32_t bits[kInFlight];
#pragma unroll
        for (int u = 0; u < kInFlight; ++u) {
            const int j = i + u * threads;
            bits[u] = 0u;
            if (j < num_loads) {
                v[u] = loads[j];
                bits[u] = allowed_bits(row_mask, bitmask_size, vocab_size,
                                       j * kPerLoad - head, kPerLoad);
            }
        }
#pragma unroll
        for (int u = 0; u < kInFlight; ++u) {
            const int t0 = (i + u * threads) * kPerLoad - head;
#pragma unroll
            for (int k = 0; k < kPerLoad; ++k) {
                if (!((bits[u] >> k) & 1u)) continue;
                const float val = load_elem<T>(v[u], k);
                if (val > best_val) {
                    best_val = val;
                    best_idx = t0 + k;
                }
            }
        }
    }
}

/**
 * @brief Fused kernel for NVIDIA GPUs: Masking + Argmax + EOS Check.
 *
 * Each block handles one request (row).
 * Optimized for NVIDIA architecture using warp shuffles and shared memory.
 */
template <typename T>
__global__ void fused_greedy_sample_kernel(
    const T* __restrict__ logits,                // [batch_size, vocab_size]
    const uint32_t* __restrict__ bitmasks,       // [batch_size, bitmask_size]
    const int32_t* __restrict__ eos_ids,         // [num_eos]
    int* __restrict__ next_tokens,               // [batch_size]
    int* __restrict__ finished,                  // [batch_size] (0 or 1)
    int vocab_size,
    int bitmask_size,
    int num_eos) {

    extern __shared__ char s_mem[];
    float* s_max_vals = (float*)s_mem;
    int* s_max_indices = (int*)&s_max_vals[blockDim.x / 32];

    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    float local_max_val = -1e38f;
    int local_max_idx = 0;

    scan_row<T>(logits + static_cast<size_t>(batch_idx) * vocab_size,
                bitmasks + static_cast<size_t>(batch_idx) * bitmask_size,
                vocab_size, bitmask_size, tid, blockDim.x, local_max_val, local_max_idx);

    warp_reduce_max(local_max_val, local_max_idx);

    int lane = tid % 32;
    int wid = tid / 32;
    if (lane == 0) {
        s_max_vals[wid] = local_max_val;
        s_max_indices[wid] = local_max_idx;
    }
    __syncthreads();

    if (wid == 0) {
        local_max_val = (tid < blockDim.x / 32) ? s_max_vals[lane] : -1e38f;
        local_max_idx = (tid < blockDim.x / 32) ? s_max_indices[lane] : 0;
        warp_reduce_max(local_max_val, local_max_idx);

        if (tid == 0) {
            next_tokens[batch_idx] = local_max_idx;
            bool is_eos = false;
            for (int e = 0; e < num_eos; ++e) {
                if (local_max_idx == eos_ids[e]) {
                    is_eos = true;
                    break;
                }
            }
            finished[batch_idx] = is_eos ? 1 : 0;
        }
    }
}

} // namespace


template <typename T>
void launch_fused_greedy_sample_T(
    const T* logits,
    const uint32_t* bitmasks,
    const int32_t* eos_ids,
    int* next_tokens,
    int* finished,
    int batch_size,
    int vocab_size,
    int num_eos,
    cudaStream_t stream,
    int bitmask_words) {

    if (batch_size <= 0 || vocab_size <= 0) return;
    // The mask's own row width, from its shape: the graph buffers size it from the
    // tokenizer's vocab, narrower than the LM head's logits; deriving it from the logits read
    // every row after the first at the wrong offset. <= 0: the old width, for callers without one.
    int bitmask_size = bitmask_words > 0 ? bitmask_words : (vocab_size + 31) / 32;
    int threads = 1024; // Use max threads for max throughput on wide vocabs
    int shared_mem = (threads / 32) * (sizeof(float) + sizeof(int));
    fused_greedy_sample_kernel<T><<<batch_size, threads, shared_mem, stream>>>(
        logits, bitmasks, eos_ids, next_tokens, finished,
        vocab_size, bitmask_size, num_eos);
    tnd_check_kernel_launch("fused_greedy_sample_kernel", __FILE__, __LINE__);
}

template <typename T>
void launch_apply_grammar_penalty_T(
    T* logits,
    const uint32_t* bitmasks,
    int batch_size,
    int vocab_size,
    cudaStream_t stream,
    int bitmask_words) {

    if (batch_size <= 0 || vocab_size <= 0) return;
    int bitmask_size = bitmask_words > 0 ? bitmask_words : (vocab_size + 31) / 32;
    dim3 block(256);
    dim3 grid((vocab_size + block.x - 1) / block.x, batch_size);
    apply_grammar_penalty_kernel<T><<<grid, block, 0, stream>>>(
        logits, bitmasks, vocab_size, bitmask_size);
}

// fp32 wrappers preserve the original ABI (called from torch_bindings.cpp).
void launch_apply_grammar_penalty(
    float* logits, const uint32_t* bitmasks,
    int batch_size, int vocab_size, cudaStream_t stream) {
    launch_apply_grammar_penalty_T<float>(logits, bitmasks, batch_size, vocab_size, stream, 0);
}

void launch_fused_greedy_sample(
    const float* logits, const uint32_t* bitmasks,
    const int32_t* eos_ids, int* next_tokens, int* finished,
    int batch_size, int vocab_size, int num_eos, cudaStream_t stream) {
    launch_fused_greedy_sample_T<float>(logits, bitmasks, eos_ids, next_tokens,
                                        finished, batch_size, vocab_size, num_eos, stream, 0);
}

// Explicit instantiations for the typed launchers used by the dispatched
// torch binding (csrc/torch_bindings.cpp). Keeping these out-of-line means
// host code can declare the templates as `extern` and link against the .cu
// without needing the kernel definitions in a header.
template void launch_apply_grammar_penalty_T<float>(float*, const uint32_t*, int, int, cudaStream_t, int);
template void launch_apply_grammar_penalty_T<__half>(__half*, const uint32_t*, int, int, cudaStream_t, int);
template void launch_apply_grammar_penalty_T<__nv_bfloat16>(__nv_bfloat16*, const uint32_t*, int, int, cudaStream_t, int);

template void launch_fused_greedy_sample_T<float>(const float*, const uint32_t*, const int32_t*, int*, int*, int, int, int, cudaStream_t, int);
template void launch_fused_greedy_sample_T<__half>(const __half*, const uint32_t*, const int32_t*, int*, int*, int, int, int, cudaStream_t, int);
template void launch_fused_greedy_sample_T<__nv_bfloat16>(const __nv_bfloat16*, const uint32_t*, const int32_t*, int*, int*, int, int, int, cudaStream_t, int);

} // namespace tnd
