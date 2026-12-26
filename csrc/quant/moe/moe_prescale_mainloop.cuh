// ============================================================================
// MXFP4 x bf16 on Hopper with the weight scale applied BEFORE the MMA.
//
// The vendored collective (trtllm/, MixedInputScaleMode::kPostMma) multiplies
// each 32-wide K chunk into its own copy of the accumulators and scales that
// copy afterwards. With a 128-deep K tile a consumer thread holds five copies:
// four chunks and the total. An fp32 copy of a 64 x T warpgroup tile is T / 2
// registers per thread, so five copies are 160 registers at T = 64 and 320 at
// T = 128, more than the 255 a thread has: that kernel spills. Every chunk also
// costs one fused multiply-add per accumulator and a wait for its MMAs.
//
// Here the scale is folded into the weight while it is decoded, so one copy is
// enough. It costs no extra instruction per weight. The vendored decoder
// (psx_cvt_triton_fp4x8_to_bf16x8_interleaved, mixed_input_utils.hpp) places the
// e2m1 bits in the low bits of a bf16 and multiplies by the constant 2^126;
// this one multiplies by 2^126 * 2^(s - 127) * 2^-kFoldShift, where s is the
// block's E8M0 byte. A power of two changes the exponent only, so the weight
// stays exact.
//
// kFoldShift: 2^126 * 2^(s - 127) leaves bf16's range for s > 128, and
// gpt-oss-120b's scale bytes run from 111 to 138 (read from the checkpoint,
// 2026-12-24). The shift moves the limit to s = 128 + 32 = 160, and the
// epilogue's alpha multiplies the shift back (MoeGroupedGemm::OutputScale).
// The loader refuses a larger byte (python/tnd/kernels/moe_gemm.py,
// SCALE_MAX). At the low end the folded weight stays a normal bf16 down to
// s = 34, a weight of 2^-94; below that it goes to zero.
//
// Everything else -- shared memory, the producer, the prebuilt descriptors, the
// tail -- is the vendored collective's, inherited unchanged. This class hides
// its consumer loop, mma(). The commit and wait pattern is the one of the
// vendored FP8 loop (..._mixed_input_prescale.hpp), which accepts only FP8
// activations: the K blocks are committed in groups of four, so when the last
// group of a K tile is committed and one group may stay in flight, the group
// that reads weight registers 0..3 has retired and they can be rewritten.
// ============================================================================
#pragma once

#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass_extensions/gemm/collective/collective_builder_mixed_input.hpp"

namespace tnd_moe {

inline constexpr int kFoldShift = 32;

// The bf16x2 multiplier for one weight row's scale byte s: 2^(s - 1 - kFoldShift)
// in both halves. Its exponent field is s + 126 - kFoldShift, and bf16 keeps the
// exponent in bits 7..14.
__device__ __forceinline__ __nv_bfloat162 fold_multiplier(uint32_t s) {
  const uint32_t half = (s + 126u - static_cast<uint32_t>(kFoldShift)) << 7;
  const uint32_t both = half | (half << 16);
  return reinterpret_cast<const __nv_bfloat162&>(both);
}

// Eight interleaved e2m1 values of two weight rows -> four bf16x2 registers in
// the MMA's operand A order: registers 0 and 2 hold row 0, 1 and 3 row 1 (row 0
// + 8 of the tile). The fields are the vendored decoder's
// (python/tnd/kernels/moe_gemm.py, SM90_LANE_FIELD_BITS).
__device__ __forceinline__ void decode_scaled(uint32_t w, __nv_bfloat162 row0, __nv_bfloat162 row1,
                                              __nv_bfloat162* out) {
  const uint32_t a = w & 0x81C081C0u;
  const uint32_t b = (w << 3) & 0x81C081C0u;
  const uint32_t c = (w << 6) & 0x81C081C0u;
  const uint32_t d =
      ((w << 1) & 0x80008000u) | ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);
  out[0] = __hmul2(reinterpret_cast<const __nv_bfloat162&>(a), row0);
  out[1] = __hmul2(reinterpret_cast<const __nv_bfloat162&>(b), row1);
  out[2] = __hmul2(reinterpret_cast<const __nv_bfloat162&>(c), row0);
  out[3] = __hmul2(reinterpret_cast<const __nv_bfloat162&>(d), row1);
}

template <class Base>
struct PrescaleBf16Mainloop : public Base {
  using TileShape = typename Base::TileShape;
  using TiledMma = typename Base::TiledMma;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using PipelineState = typename Base::PipelineState;
  using TensorStorage = typename Base::TensorStorage;
  using Params = typename Base::Params;
  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using Utils = cutlass::gemm::collective::detail::MixedGroupedGemmInputUtils<Base>;

  static_assert(cute::is_same_v<ElementA, cutlass::float_e2m1_t> &&
                    cute::is_same_v<ElementB, cutlass::bfloat16_t>,
                "the folded multiplier is for MXFP4 weights and bf16 activations");
  static_assert(cute::size<2>(TileShape{}) == 128,
                "one K tile is one scale fold block deep: four scale bytes per weight row");

  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read,
                          FrgTensorC& accum, int k_tile_count, int thread_idx,
                          TensorStorage& shared_tensors, Params const& /*mainloop_params*/) {
    using namespace cute;
    static_assert(is_rmem<FrgTensorC>::value, "the accumulators must be registers");
    constexpr int kWarpGroup = cutlass::NumThreadsPerWarpGroup;

    Tensor sA_ = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()),
                             typename Base::SmemLayoutA{});  // (BLK_M,BLK_K,PIPE)
    Tensor sA = as_position_independent_swizzle_tensor(sA_);
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()),
                            typename Base::SmemLayoutB{});  // (BLK_N,BLK_K,PIPE)
    Tensor sS = make_tensor(make_smem_ptr(shared_tensors.smem_scale.begin()),
                            typename Base::SmemLayoutWeightScaleExpanded{});

    constexpr int kMmaWarpGroups = size(TiledMma{}) / kWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<kMmaWarpGroups>{}, Int<kWarpGroup>{});
    const int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / kWarpGroup, 0);

    TiledMma tiled_mma;
    auto thread_slice = tiled_mma.get_thread_slice(thread_idx);
    auto warpgroup_slice = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCsB = warpgroup_slice.partition_B(sB);            // (MMA,MMA_N,MMA_K,PIPE)
    Tensor tCrB = warpgroup_slice.make_fragment_B(tCsB);      // descriptors
    Tensor tCsS = thread_slice.partition_A(sS);               // (MMA,MMA_M,MMA_K,PIPE)
    Tensor tCrA = thread_slice.partition_fragment_A(sA(_, _, Int<0>{}));  // bf16, (MMA,MMA_M,MMA_K)

    // The 4-bit weights are read as if they were bf16, four values per element,
    // so one ldmatrix register holds the eight values of one MMA K block.
    using LdsmAtom = Copy_Atom<SM75_U32x4_LDSM_N, ElementB>;
    auto tiled_ldsm = make_tiled_copy_A(LdsmAtom{}, tiled_mma);
    auto thread_ldsm = tiled_ldsm.get_thread_slice(thread_idx);
    Tensor tCsA_ldsm = thread_ldsm.partition_S(recast<ElementB>(sA));
    using ValuesPerElement = Int<sizeof_bits_v<ElementB> / sizeof_bits_v<ElementA>>;
    Tensor tCrA_load = make_fragment_like<ElementB>(
        replace<2>(tCrA.shape(), size(get<2>(tCrA.shape())) / ValuesPerElement{}));
    Tensor tCrA_load_view = thread_ldsm.retile_D(tCrA_load);
    auto load_shape = tCrA_load.shape();
    Tensor tCrA_4b = make_tensor(
        recast_ptr<ElementA>(tCrA_load.data()),
        make_layout(make_shape(size<0>(load_shape), get<1>(load_shape),
                               make_shape(ValuesPerElement{}, size<2>(load_shape))),
                    make_stride(Int<1>{}, size<0>(load_shape) * ValuesPerElement{},
                                make_stride(size<0>(load_shape), size<0>(load_shape) *
                                                                     ValuesPerElement{} *
                                                                     size<1>(load_shape)))));

    constexpr int kBlocks = decltype(size<2>(tCrA))::value;   // MMA K blocks per K tile
    constexpr int kMmaM = decltype(size<1>(tCrA))::value;     // MMA rows blocks per warpgroup
    constexpr int kBlockK = decltype(size<0, 1>(tCsB))::value;
    constexpr int kBlocksPerScale = Base::ScalingGroupSize / kBlockK;
    constexpr int kCommit = 4;
    static_assert(kBlocks % kCommit == 0 && kBlocks / kCommit == 2,
                  "two commit groups per K tile: the wait below leaves one in flight");
    static_assert(kBlocks / kBlocksPerScale == 4, "four scale groups per K tile");
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<2>(accum));

    // One word per weight row: the four scale bytes of its four K groups, which
    // the fold block stores next to each other.
    uint32_t scale_word[kMmaM][2];
    auto load_scales = [&](int stage) {
      for_each(make_seq<kMmaM>{}, [&](auto m_c) {
        constexpr int m = decltype(m_c)::value;
        for_each(make_seq<2>{}, [&](auto row_c) {
          constexpr int row = decltype(row_c)::value;
          scale_word[m][row] = *reinterpret_cast<const uint32_t*>(
              &tCsS(make_coord(make_tuple(0, row, 0), m, 0, stage)));
        });
      });
    };
    auto load_weights = [&](auto block_c, int stage) {
      constexpr int block = decltype(block_c)::value;
      Utils::copy_tensors_A(tiled_ldsm, tCsA_ldsm, tCrA_load_view, block, stage);
    };
    auto decode = [&](auto block_c) {
      constexpr int block = decltype(block_c)::value;
      constexpr int byte = 8 * (block / kBlocksPerScale);
      Tensor src = tCrA_4b(_, _, Int<block>{});
      Tensor dst = tCrA(_, _, Int<block>{});
      Tensor src_vm = group_modes<1, -1>(zipped_divide(src, Int<8>{}));
      Tensor dst_vm = group_modes<1, -1>(zipped_divide(dst, Int<8>{}));
      static_assert(decltype(size<1>(dst_vm))::value == kMmaM, "one word per MMA row block");
      for_each(make_seq<kMmaM>{}, [&](auto m_c) {
        constexpr int m = decltype(m_c)::value;
        auto&& word = recast<uint32_t>(src_vm(_, Int<m>{}))(0);
        auto&& regs = recast<cutlass::uint128_t>(dst_vm(_, Int<m>{}))(0);
        decode_scaled(word, fold_multiplier((scale_word[m][0] >> byte) & 0xFFu),
                      fold_multiplier((scale_word[m][1] >> byte) & 0xFFu),
                      reinterpret_cast<__nv_bfloat162*>(&regs));
      });
    };
    auto multiply = [&](auto block_c, int stage) {
      constexpr int block = decltype(block_c)::value;
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_, _, Int<block>{}), tCrB(_, _, Int<block>{}, stage), accum);
      tiled_mma.accumulate_ = GMMA::ScaleOut::One;
      if constexpr ((block + 1) % kCommit == 0) {
        warpgroup_commit_batch();
        warpgroup_wait<1>();
      }
    };
    // Blocks 0 and 1 of a K tile are loaded, and block 0 decoded, before the
    // tile's first MMA; the rest is loaded two blocks ahead and decoded one ahead.
    auto begin_tile = [&](int stage) {
      load_weights(Int<0>{}, stage);
      load_weights(Int<1>{}, stage);
      load_scales(stage);
      decode(Int<0>{});
    };
    auto prepare_next_block = [&](auto block_c, int stage) {
      constexpr int block = decltype(block_c)::value;
      if constexpr (block < kBlocks - 2) load_weights(Int<block + 2>{}, stage);
      if constexpr (block < kBlocks - 1) decode(Int<block + 1>{});
    };

    PipelineState smem_pipe_release = smem_pipe_read;
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;

    // First K tile.
    auto token = pipeline.consumer_try_wait(smem_pipe_read);
    pipeline.consumer_wait(smem_pipe_read, token);
    int stage = smem_pipe_read.index();
    ++smem_pipe_read;
    begin_tile(stage);
    for_each(make_seq<kBlocks>{}, [&](auto block_c) {
      multiply(block_c, stage);
      prepare_next_block(block_c, stage);
    });

    // The other K tiles. A stage is released one K tile late, when its MMAs have
    // retired; mma_tail (inherited) releases the last one.
    CUTLASS_PRAGMA_NO_UNROLL
    for (--k_tile_count; k_tile_count > 0; --k_tile_count) {
      token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, token);
      stage = smem_pipe_read.index();
      ++smem_pipe_read;
      begin_tile(stage);
      for_each(make_seq<kBlocks>{}, [&](auto block_c) {
        constexpr int block = decltype(block_c)::value;
        multiply(block_c, stage);
        if constexpr (block == kCommit - 1) {
          pipeline.consumer_release(smem_pipe_release);
          ++smem_pipe_release;
        }
        prepare_next_block(block_c, stage);
      });
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
  }
};

}  // namespace tnd_moe
