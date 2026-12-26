// ============================================================================
// Grouped expert GEMM for SM90 (Hopper: H100, H200) ONLY: MXFP4 weights x bf16
// activations (W4A16), the gpt-oss expert layers. Plan G2a,
//.
//
// Compiled for sm_90a only, in the same directory scope as the Hopper FP8 GEMM
// (csrc/quant/sm90/CMakeLists.txt). The body is moe_grouped_gemm.cuh, over the
// vendored TensorRT-LLM collective (csrc/quant/moe/trtllm/). This file chooses
// only the configurations and which one a call runs:
//   * weight element cutlass::float_e2m1_t, low nibble first (gpt-oss's layout).
//     Its scale group is fixed at 32 by the collective, whatever the tile is.
//   * three tiles, all 128 weight rows (N) x T tokens x 128 K, cluster 1x1x1,
//     ptr-array schedules:
//       - decode, T = 16 (Sm90MoeTile): an expert sees a few rows. Three
//         decode kernels share this tile shape or its token count
//         (TND_MOE_SM90_DECODE_VARIANT, below the tiles); the default is the
//         Pingpong one, the fastest measured (beside kDecodeVariants).
//       - prefill, T = 64 (Sm90MoePrefillTile) and T = 128
//         (Sm90MoePrefill128Tile), Cooperative: an expert sees tens to
//         thousands of rows. The kernel re-reads and re-decodes each 128-row
//         weight block once per token tile, so a wider tile cuts the decode per
//         row. Both apply the weight scale before the MMA
//         (moe_prescale_mainloop.cuh), so a thread holds one copy of its
//         accumulators, not five, and the 128-token tile fits its registers.
//     K 128 is the smallest tile the collective's 64 x 128 scale fold blocks
//     allow (static_assert "TileShapeK to be a multiple of 128",
//     trtllm/.../sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp:235).
//     The weight-row tile stays 128: the Cooperative kernel splits it over two
//     consumer warpgroups of 64 rows (CUTLASS 4.5.0
//     sm90_gemm_array_tma_warpspecialized_cooperative.hpp, static_assert
//     "Tile Size ... greater than or equal to 128 along the M-dimension"; the
//     builder's AtomLayoutMNK 2x1x1, trtllm/.../sm90_gmma_builder_mixed_input.inl:204-207),
//     and keeping it keeps the scale fold layout and the N padding the loader
//     already writes.
//   * the kernel's N and K are multiples of 128 (gpt-oss: 2880 -> 2944), and
//     only the scales are stored at them, reordered into fold blocks
//     (python/tnd/kernels/moe_gemm.py, prepare_mxfp4_for_sm90). The weights
//     keep their own rows and K (w_rows, w_k) and x keeps its real width: TMA
//     zero-fills the tile edges past all three. Until 2026-12-24 the weights
//     were zero-padded in memory to the kernel's N and K: 1.69 GiB for
//     gpt-oss-120b, which the kernel also read on every step (2.2 % of the
//     gate_up bytes and 4.5 % of the down bytes).
//
// FIRST GPU RUN 2026-11-20 (2x H100): refused by can_implement before these
// fixes (no prebuilt TMA descriptors; K 2880 not a multiple of 128). Correctness
// gate: tests/test_moe_gemm_sm90_gpu.py (its 512-rows-per-expert case runs the
// widest prefill tile, the others the decode tile); speed gate: G2b.
// ============================================================================

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "csrc/quant/moe/moe_grouped_gemm.cuh"

namespace {

using Sm90MoeTile = cute::Shape<cute::_128, cute::_16, cute::_128>;
using Sm90MoePrefillTile = cute::Shape<cute::_128, cute::_64, cute::_128>;
using Sm90MoePrefill128Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Sm90MoeCluster = cute::Shape<cute::_1, cute::_1, cute::_1>;

using MoeW4A16Sm90 = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoeTile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>;

// Prefill: the weight scale is folded into the weight before the MMA.
using MoeW4A16Sm90Prefill = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoePrefillTile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative, /*PrescaleWeights=*/true>;

using MoeW4A16Sm90Prefill128 = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoePrefill128Tile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative, /*PrescaleWeights=*/true>;

static_assert(cute::size<0>(Sm90MoePrefillTile{}) == cute::size<0>(Sm90MoeTile{}) &&
                  cute::size<0>(Sm90MoePrefill128Tile{}) == cute::size<0>(Sm90MoeTile{}),
              "every tile keeps the 128 weight rows, so one stored scale layout serves all");

// ---------------------------------------------------------------------------
// Decode variants, for an A/B of the decode tile only.
// TND_MOE_SM90_DECODE_VARIANT picks one for an A/B (decode_variant() below);
// unset runs "128pingpong", the fastest of the three on 1x H100 (2026-12-24,
// the table beside kDecodeVariants). All three compiled and ran.
//
// "256coop": 256 weight rows x 16 tokens x 128 K, Cooperative, cluster 1x1x1.
//   Each of the two consumer warpgroups owns 128 weight rows, so a CTA covers
//   twice the weight rows of today's tile and gpt-oss-120b's 1-token step has
//   about half the CTAs (gate_up 5,760 rows: 23 tiles per expert, not 45).
//   Shared memory, by hand from the vendored builder's
//   compute_stage_count_or_override_folded_weight_scale
//   (trtllm/.../sm90_gmma_builder_mixed_input.inl:51-85, StageCountAutoCarveout):
//     per stage: weight 256 x 128 x 4 bit = 16,384 B, x 16 x 128 x 2 B =
//     4,096 B, scales 256 x 128 / 32 x 1 B = 1,024 B; 21,504 B, already a
//     multiple of the 1,024 B swizzle alignment, + 16 B of pipeline barriers =
//     21,520 B per stage.
//     capacity: 232,448 B (sm_90's 227 KB) - 256 B (two prebuilt TMA
//     descriptors, inl:235) = 232,192 B, floored to 1,024 B = 231,424 B.
//     carveout: the epilogue's SharedStorage, about 8.8 KB (D staging 2 x 128 x
//     16 x 2 B = 8,192 B, three TMA descriptors 384 B, barriers), rounded up
//     to 9,216 B. The exact sizeof is not known until a compile.
//     stages = (231,424 - 9,216) / 21,520 = 10 (10.3 floored), so about 210 KB
//     of mainloop + 8.8 KB of epilogue: under 227 KB by construction, because
//     the formula subtracts the carveout first. Today's 128 x 16 tile has
//     13,328 B per stage and 16 stages by the same formula.
//   Registers: 16 fp32 accumulators per consumer thread per copy (128 rows x 16
//   tokens / 128 threads), twice today's 8, with
//   up to 5 live copies (mixed_input_.hpp:1069). Spills are UNMEASURED until
//   the preflight's register report.
//   The weight's N must be a multiple of 256: run() refuses otherwise
//   (moe_grouped_gemm.cuh:462, N % TileM), and so does the vendored
//   can_implement (mixed_input_.hpp:629, scale_mn % TileShapeM). The loader pads
//   for the variant in force (python/tnd/kernels/moe_gemm.py pad_rows):
//   gpt-oss-120b's 5,760 and 2,880 rows become 5,888 and 3,072, so 23 and 12
//   tiles per expert. The variable must be set before the weights load; weights
//   padded to 128 throw on the first call, and no other kernel runs instead.
//
// "128pingpong": today's 128 x 16 x 128 tile with the ptr-array Pingpong kernel
//   and epilogue schedules. One consumer warpgroup owns a whole 128-row tile
//   and the two warpgroups take turns (one runs its MMAs while the other runs
//   its epilogue). The vendored builder accepts the schedule
//   (sm90_gmma_builder_mixed_input.inl:105, AtomLayoutMNK 1x1x1 at :204-207),
//   CUTLASS's MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput dispatch policy
//   lists it, and the vendored mainloop has no schedule-specific code: the
//   CUTLASS 4.5.0 ptr-array Pingpong kernel calls the same mainloop hooks as
//   the Cooperative one. Its epilogue tile is 64 x 16 (two per CTA tile), so
//   its shared memory per stage and its stage count match today's tile.
//   Registers: 16 fp32 accumulators per consumer thread per copy, as above.
//   Measured: 3-5 % faster than 128coop from 8 tokens a step on 1x H100, so
//   taking turns does hide part of the epilogue (beside kDecodeVariants).
// ---------------------------------------------------------------------------
using Sm90MoeDecode256Tile = cute::Shape<cute::_256, cute::_16, cute::_128>;

using MoeW4A16Sm90Decode256 = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoeDecode256Tile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>;

using MoeW4A16Sm90DecodePingpong = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoeTile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong>;

static_assert(cute::size<1>(Sm90MoeDecode256Tile{}) == cute::size<1>(Sm90MoeTile{}),
              "a decode variant keeps the decode token tile");

// Tokens per tile: the tile's N in the swapped problem (weight rows, tokens, K).
constexpr int kDecodeTokenTile = cute::size<1>(Sm90MoeTile{});
constexpr int kPrefillTokenTile = cute::size<1>(Sm90MoePrefillTile{});
constexpr int kWidePrefillTokenTile = cute::size<1>(Sm90MoePrefill128Tile{});
static_assert(kDecodeTokenTile < kPrefillTokenTile && kPrefillTokenTile < kWidePrefillTokenTile,
              "the tiles are named from narrow to wide");

// TND_MOE_SM90_TOKEN_TILE forces one tile, for an A/B of the kernels only.
// Unset or empty: 0, the derived rule below decides. Any other value is refused.
int token_tile_override() {
  static const int forced = [] {
    const char* s = std::getenv("TND_MOE_SM90_TOKEN_TILE");
    if (s == nullptr || *s == '\0') return 0;
    const std::string v(s);
    if (v == std::to_string(kDecodeTokenTile)) return kDecodeTokenTile;
    if (v == std::to_string(kPrefillTokenTile)) return kPrefillTokenTile;
    if (v == std::to_string(kWidePrefillTokenTile)) return kWidePrefillTokenTile;
    throw std::runtime_error("TND_MOE_SM90_TOKEN_TILE=" + v + ": must be " +
                             std::to_string(kDecodeTokenTile) + ", " +
                             std::to_string(kPrefillTokenTile) + " or " +
                             std::to_string(kWidePrefillTokenTile) + " (or unset for the derived rule)");
  }();
  return forced;
}

// Which decode kernel runs when the token tile is the decode tile (16).
enum class DecodeVariant { k128Coop, k256Coop, k128Pingpong };

struct DecodeVariantName {
  const char* name;
  DecodeVariant variant;
};

// The values TND_MOE_SM90_DECODE_VARIANT accepts. "128pingpong" is the default.
//
// Measured 2026-12-24 on one H100 SXM, CUDA graphs, gpt-oss-120b expert
// geometry, median ms per layer of the whole expert block (route, two GEMMs,
// epilogues), 128coop -> 128pingpong:
//   m=1 0.0718 -> 0.0719, m=8 0.2088 -> 0.1987, m=16 0.3352 -> 0.3217,
//   m=30 0.4965 -> 0.4732, m=64 0.6741 -> 0.6391, m=128 0.7696 -> 0.7299,
//   m=256 0.7852 -> 0.7435. Equal at 1 token, 3-5 % faster from 8 tokens on,
//   with the min/max ranges apart. 256coop sat between the two up to m=30, where
//   its run hit the 280 s limit. One run per variant; sm_90 H200 is the same
//   kernel and UNMEASURED. Blackwell does not build this unit.
constexpr DecodeVariantName kDecodeVariants[] = {
    {"128coop", DecodeVariant::k128Coop},
    {"256coop", DecodeVariant::k256Coop},
    {"128pingpong", DecodeVariant::k128Pingpong},
};

// TND_MOE_SM90_DECODE_VARIANT picks a decode kernel, for an A/B only. Read once
// per process. Unset or empty: "128pingpong", the fastest measured (above). Any other value is
// refused with the allowed list; a refused value throws again on every call,
// because a static whose initializer throws stays uninitialized.
DecodeVariant decode_variant() {
  static const DecodeVariant chosen = [] {
    const char* s = std::getenv("TND_MOE_SM90_DECODE_VARIANT");
    if (s == nullptr || *s == '\0') return DecodeVariant::k128Pingpong;
    const std::string v(s);
    std::string allowed;
    for (const DecodeVariantName& d : kDecodeVariants) {
      if (v == d.name) return d.variant;
      allowed += (allowed.empty() ? "" : ", ") + std::string(d.name);
    }
    throw std::runtime_error("TND_MOE_SM90_DECODE_VARIANT=" + v + ": must be one of " +
                             allowed + " (or unset for 128pingpong)");
  }();
  return chosen;
}

}  // namespace

namespace tnd {

// Which tile a call runs, from the rows the call holds (tokens x top_k, sorted
// by expert) and the experts it spans. The rows per expert stay on the GPU, so
// the rule uses their mean, r = rows / num_experts:
//   r <= 16         the 16-token tile: a mean expert fits one decode tile;
//   16 < r < 64     the 64-token tile;
//   r >= 64         the 128-token tile: a mean expert fills a 64-token tile.
// gpt-oss-120b (128 experts, top-4) switches above 512 tokens and at 2,048;
// gpt-oss-20b (32 experts, top-4) above 128 and at 512.
//
// R is fixed per captured CUDA graph, so a graph always replays the kernel it
// captured.
//
// Measured 2026-12-25 on one H100 SXM, gpt-oss-120b geometry (128 experts,
// top-4), the whole expert block, ms a layer, CUDA graphs, one run, scale bytes
// 111..138 (2,048 and 8,192 tokens: 119..122):
//   tokens    16 tile   64 tile   128 tile
//      256     0.7385    1.1012     1.5714
//      512     1.0175    1.0985     1.5610
//      768     1.3734    1.1161     1.6003
//    1,024               1.1301     1.5758
//    2,048               1.7049     1.5866
//    4,096               2.7865     2.3753
//    8,192               5.0397     4.1978
// Straight lines between the cells put the crossovers near 570 tokens (17.9
// rows per expert) and 1,830 tokens (57 rows), so the rule is at most 8 % off
// between each switch and its crossover. The mean also hides routing skew. H200
// is the same kernel and UNMEASURED.
int moe_w4a16_mxfp4_sm90_token_tile(int64_t rows, int num_experts) {
  const int forced = token_tile_override();
  if (forced != 0) return forced;
  if (rows <= 0 || num_experts <= 0) return kDecodeTokenTile;
  if (rows <= static_cast<int64_t>(kDecodeTokenTile) * num_experts) return kDecodeTokenTile;
  if (rows < static_cast<int64_t>(kPrefillTokenTile) * num_experts) return kPrefillTokenTile;
  return kWidePrefillTokenTile;
}

// The scratch must fit the kernel that runs. Invariant: this function and
// launch_moe_w4a16_mxfp4_sm90 map a token tile to the same kernel. Both switch
// on decode_variant() for the decode tile. It is read once per process, so the
// variant cannot change between the two calls. Both name the same kernel per
// case (tests/test_moe_gemm_sm90.py checks it from this
// source). If they ever disagree, run() refuses a scratch that is too small
// for its own kernel and throws; it never writes past the buffer.
size_t moe_w4a16_mxfp4_sm90_scratch_bytes(int num_experts, int token_tile) {
  if (token_tile == kDecodeTokenTile) {
    switch (decode_variant()) {
      case DecodeVariant::k128Coop:
        return moe_gemm::scratch_bytes<MoeW4A16Sm90>(num_experts);
      case DecodeVariant::k256Coop:
        return moe_gemm::scratch_bytes<MoeW4A16Sm90Decode256>(num_experts);
      case DecodeVariant::k128Pingpong:
        return moe_gemm::scratch_bytes<MoeW4A16Sm90DecodePingpong>(num_experts);
    }
    throw std::logic_error("moe_w4a16_mxfp4_sm90: decode variant out of range");
  }
  if (token_tile == kPrefillTokenTile) {
    return moe_gemm::scratch_bytes<MoeW4A16Sm90Prefill>(num_experts);
  }
  if (token_tile == kWidePrefillTokenTile) {
    return moe_gemm::scratch_bytes<MoeW4A16Sm90Prefill128>(num_experts);
  }
  throw std::runtime_error("moe_w4a16_mxfp4_sm90: no kernel for token tile " +
                           std::to_string(token_tile));
}

// x [R, x_row] bf16; w [E, w_rows, w_k/2] packed e2m1 in the kernel's word
// order, w_rows <= N and w_k <= K; w_scale [E, N/64, K/128, 256] raw E8M0
// fold blocks at the padded N and K; offsets
// [E+1] int64 on the device; out [R, N] bf16. Rows of out outside
// offsets[0]..offsets[E] are not written. token_tile comes from
// moe_w4a16_mxfp4_sm90_token_tile, and scratch holds
// moe_w4a16_mxfp4_sm90_scratch_bytes(E, token_tile) bytes. The decode tile
// runs the kernel decode_variant() names. The prefill tiles take scale bytes up
// to 128 + kFoldShift only; the loader refuses a larger one.
void launch_moe_w4a16_mxfp4_sm90(const __nv_bfloat16* x, const uint8_t* w,
                                 const uint8_t* w_scale, const int64_t* offsets,
                                 __nv_bfloat16* out, int num_experts, int N, int K, int w_rows,
                                 int w_k, int x_row, int token_tile, void* scratch,
                                 size_t scratch_bytes, cudaStream_t stream) {
  const auto* xx = reinterpret_cast<const moe_gemm::ElementX*>(x);
  const auto* ss = reinterpret_cast<const moe_gemm::ElementScale*>(w_scale);
  auto* oo = reinterpret_cast<moe_gemm::ElementD*>(out);
  if (token_tile == kDecodeTokenTile) {
    switch (decode_variant()) {
      case DecodeVariant::k128Coop:
        moe_gemm::run<MoeW4A16Sm90>(xx, w, ss, offsets, oo, num_experts, N, K, w_rows, w_k,
                                    x_row, /*group=*/32, scratch, scratch_bytes, stream,
                                    "moe_w4a16_mxfp4_sm90");
        return;
      case DecodeVariant::k256Coop:
        moe_gemm::run<MoeW4A16Sm90Decode256>(xx, w, ss, offsets, oo, num_experts, N, K, w_rows,
                                             w_k, x_row, /*group=*/32, scratch, scratch_bytes,
                                             stream, "moe_w4a16_mxfp4_sm90_decode256");
        return;
      case DecodeVariant::k128Pingpong:
        moe_gemm::run<MoeW4A16Sm90DecodePingpong>(xx, w, ss, offsets, oo, num_experts, N, K,
                                                  w_rows, w_k, x_row, /*group=*/32, scratch,
                                                  scratch_bytes, stream,
                                                  "moe_w4a16_mxfp4_sm90_decode_pingpong");
        return;
    }
    throw std::logic_error("moe_w4a16_mxfp4_sm90: decode variant out of range");
  } else if (token_tile == kPrefillTokenTile) {
    moe_gemm::run<MoeW4A16Sm90Prefill>(xx, w, ss, offsets, oo, num_experts, N, K, w_rows, w_k,
                                       x_row, /*group=*/32, scratch, scratch_bytes, stream,
                                       "moe_w4a16_mxfp4_sm90_prefill");
  } else if (token_tile == kWidePrefillTokenTile) {
    moe_gemm::run<MoeW4A16Sm90Prefill128>(xx, w, ss, offsets, oo, num_experts, N, K, w_rows, w_k,
                                          x_row, /*group=*/32, scratch, scratch_bytes, stream,
                                          "moe_w4a16_mxfp4_sm90_prefill128");
  } else {
    throw std::runtime_error("moe_w4a16_mxfp4_sm90: no kernel for token tile " +
                             std::to_string(token_tile));
  }
}

}  // namespace tnd
