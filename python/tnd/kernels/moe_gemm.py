"""Grouped expert GEMM on Hopper: MXFP4 weights x bf16 activations (plan G2a).

The kernel is C++/CUDA (``csrc/quant/moe/``), registered as
``torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90``. This module holds the one-time load
transform it needs and a torch reference to check it against. Nothing here runs per step
except the thin call in :func:`grouped_gemm_w4a16_sm90`.

Layouts:
  x        [R, K]          bf16, rows sorted by expert; K is the model's real width
  w_packed [E, N, K/2]     uint8, two e2m1 values per byte, low nibble first (gpt-oss as stored)
  scales   [E, N, K/32]    uint8 E8M0 as stored
  offsets  [E + 1]         int64 on the device; expert e owns rows offsets[e] .. offsets[e+1]

What the kernel reads, made once at load by :func:`prepare_mxfp4_for_sm90`:
  w        [E, Nw, Kw/2]          the weight's own rows and K, bytes in the kernel's word order
                                  (:func:`interleave_mxfp4_for_sm90`). Nw and Kw are N and K rounded
                                  up to one word block, 16 rows and 64 values (gpt-oss: 2880 and
                                  5760 are whole blocks, so nothing is added).
  scales   [E, Np/64, Kp/128, 256] the same E8M0 bytes in the collective's "fold block" order, one
                                  256-byte block per 64 weight rows x 128 values of K. Within a
                                  block, byte fm*16 + ms*4 + g is weight row 16*ms + fm, scale group
                                  g (the collective's SmemLayoutWeightScaleExpanded). Nothing is
                                  converted: the collective reads the exponent itself. Np and Kp are
                                  N and K padded to the kernel's tile (gpt-oss: 2880 -> 2944).

The kernel's problem is Np x Kp: the vendored collective's K tile and scale blocks are 128 deep
and its M tile is 128 rows, and it refused K 2880 (2026-11-20, 2x H100). Only the scales are
stored at Np and Kp. The weights and x keep their own extents, and TMA reads zeros past them, so
a tile edge is neither stored nor read. Until 2026-12-24 the weights were zero-padded in memory
to Np and Kp: 1.69 GiB for gpt-oss-120b on one GPU, read again on every step.
`TND_MOE_SM90_WEIGHT_LAYOUT=tile` stores them that way again, for an A/B of the two layouts
(:func:`sm90_weight_layout`).
"""

from __future__ import annotations

import os
import sys

import torch

from tnd.models.deepseek_v4_quant import dequant_mxfp4

OP_NAME = "moe_grouped_gemm_w4a16_sm90"
SCALE_GROUP = 32
PAD = 128            # the collective's K granularity and M tile
WORD_ROWS = 16       # weight rows per block of the kernel's word order (interleave_mxfp4_for_sm90)
WORD_K = 64          # values of K per block of the kernel's word order (32 bytes)
FOLD_ROWS = 64       # weight rows per scale fold block
FOLD_K = 128         # values of K per scale fold block (4 scale groups)
SCALE_ONE = 127      # E8M0 byte for 2^0, used for padded scale groups (their weights are zero)


def pad128(n: int) -> int:
    """The kernel's K for a weight's K: the next multiple of its 128-deep K tile.

    The scales are stored at it. The weights are not (:func:`sm90_stored_shape`).
    """
    return -(-int(n) // PAD) * PAD


# Tokens per tile of the three sm_90 kernels (csrc/quant/moe/moe_gemm_sm90.cu: Sm90MoeTile,
# Sm90MoePrefillTile, Sm90MoePrefill128Tile). The op chooses between them itself; these mirror its rule for tests and
# for anyone sizing a benchmark around the switch.
SM90_DECODE_TOKEN_TILE = 16
SM90_PREFILL_TOKEN_TILE = 64
SM90_WIDE_PREFILL_TOKEN_TILE = 128

# The largest E8M0 byte the sm_90 prefill kernels take: 128 + kFoldShift
# (csrc/quant/moe/moe_prescale_mainloop.cuh). They fold the scale into a bf16 multiplier, which a
# larger byte would overflow. gpt-oss-120b's bytes run from 111 to 138 (its checkpoint, 2026-12-24).
SM90_SCALE_MAX = 160


def sm90_token_tile(tokens: int, num_experts: int, top_k: int = 1) -> int:
    """The token tile the sm_90 op runs for `tokens` tokens routed top-`top_k` over `num_experts`.

    The mirror of `moe_w4a16_mxfp4_sm90_token_tile` (csrc/quant/moe/moe_gemm_sm90.cu), which
    decides at call time from the op's rows (`tokens * top_k`) and experts. The rows per expert
    stay on the GPU, so the rule takes their mean: up to 16 rows per expert run the 16-token tile,
    fewer than 64 the 64-token tile, and the rest the 128-token tile. gpt-oss-120b (128 experts,
    top-4) switches above 512 tokens and at 2,048; gpt-oss-20b (32 experts, top-4) above 128 and at
    512. The timings behind the rule (1x H100, 2026-12-25) are beside the C++ function.
    `TND_MOE_SM90_TOKEN_TILE` (16, 64 or 128) overrides the C++ rule for an A/B; this mirror
    ignores it.
    """
    rows = int(tokens) * int(top_k)
    if rows <= 0 or num_experts <= 0:
        return SM90_DECODE_TOKEN_TILE
    if rows <= SM90_DECODE_TOKEN_TILE * int(num_experts):
        return SM90_DECODE_TOKEN_TILE
    if rows < SM90_PREFILL_TOKEN_TILE * int(num_experts):
        return SM90_PREFILL_TOKEN_TILE
    return SM90_WIDE_PREFILL_TOKEN_TILE


# The decode kernels `TND_MOE_SM90_DECODE_VARIANT` selects, for an A/B only:
# value -> (weight rows per tile, kernel schedule). The mirror of `kDecodeVariants` and the
# decode aliases in csrc/quant/moe/moe_gemm_sm90.cu. "128pingpong" is the default: the fastest of the three
# on 1x H100 at 8 to 256 tokens a step and equal at 1 (2026-12-24, the measurement beside
# `kDecodeVariants` in that file).
# "256coop" needs the kernel's N to be a multiple of 256: `pad_rows` pads the scales for the
# variant in force, so the variable must be set before the weights load.
SM90_DECODE_VARIANTS = {
    "128coop": (128, "cooperative"),
    "256coop": (256, "cooperative"),
    "128pingpong": (128, "pingpong"),
}
SM90_DEFAULT_DECODE_VARIANT = "128pingpong"


def sm90_decode_variant(value: str | None = None) -> str:
    """The decode kernel the sm_90 op runs, from `TND_MOE_SM90_DECODE_VARIANT` (or `value`).

    The mirror of `decode_variant()` in csrc/quant/moe/moe_gemm_sm90.cu: unset or empty is
    "128pingpong"; any name outside `SM90_DECODE_VARIANTS` is refused. It acts only when the token
    tile is the decode tile (16). The C++ side reads the variable once per process.
    """
    v = os.environ.get("TND_MOE_SM90_DECODE_VARIANT", "") if value is None else value
    if not v:
        return SM90_DEFAULT_DECODE_VARIANT
    if v not in SM90_DECODE_VARIANTS:
        raise ValueError(f"TND_MOE_SM90_DECODE_VARIANT={v}: must be one of "
                         f"{', '.join(SM90_DECODE_VARIANTS)} (or unset for 128pingpong)")
    return v


def pad_rows(n: int) -> int:
    """The kernel's N for a weight's N: a multiple of the decode variant's weight-row tile.

    128 by default, the same as :func:`pad128`; 256 under "256coop" (gpt-oss-120b: 5,760 -> 5,888
    and 2,880 -> 3,072). A multiple of 256 is also one of 128, so the prefill kernels read the
    same scales. The scales are stored at it. The weights are not (:func:`sm90_stored_shape`).
    """
    tile = SM90_DECODE_VARIANTS[sm90_decode_variant()][0]
    return -(-int(n) // tile) * tile


# How the weights are stored, for an A/B only: "stored" (the default) keeps the weight's own
# rows and K; "tile" zero-pads them to the kernel's N and K, the layout before 2026-12-24.
SM90_WEIGHT_LAYOUTS = ("stored", "tile")


def sm90_weight_layout(value: str | None = None) -> str:
    """The weight layout :func:`prepare_mxfp4_for_sm90` writes, from `TND_MOE_SM90_WEIGHT_LAYOUT`.

    Unset or empty is "stored". The op reads both layouts: it takes the weight's extents from the
    weight tensor and the kernel's N and K from the scales. The variable must be set before the
    weights load, and the memory estimate (`tnd.serve._gpt_oss_mxfp4_pad_bytes`) follows it.
    """
    v = os.environ.get("TND_MOE_SM90_WEIGHT_LAYOUT", "") if value is None else value
    if not v:
        return SM90_WEIGHT_LAYOUTS[0]
    if v not in SM90_WEIGHT_LAYOUTS:
        raise ValueError(f"TND_MOE_SM90_WEIGHT_LAYOUT={v}: must be one of "
                         f"{', '.join(SM90_WEIGHT_LAYOUTS)} (or unset for stored)")
    return v


def sm90_stored_shape(n: int, k: int) -> tuple[int, int, int, int]:
    """`(w_rows, w_k, N, K)` for a weight of `n` rows and `k` values: what is stored, and at what.

    `N` and `K` are the kernel's padded extents (:func:`pad_rows`, :func:`pad128`); the scale fold
    blocks are stored at them. `w_rows` and `w_k` are the weight's stored extents: `n` and `k`
    rounded up to one block of the kernel's word order (16 rows, 64 values), or `N` and `K` under
    the "tile" layout. TMA reads zeros between `w_rows` and `N` and between `w_k` and `K`.
    gpt-oss-120b: `(5760, 2880, 5760, 2944)` for gate_up and `(2880, 2880, 2944, 2944)` for down.
    """
    np_, kp = pad_rows(n), pad128(k)
    if sm90_weight_layout() == "tile":
        return np_, kp, np_, kp
    return -(-int(n) // WORD_ROWS) * WORD_ROWS, -(-int(k) // WORD_K) * WORD_K, np_, kp


def sm90_pad_bytes(n: int, k: int) -> int:
    """Bytes one expert's stored weights and scales take beyond the checkpoint's `n x k` stack.

    gpt-oss-120b: 11,520 B for gate_up and 11,648 B for down (the scales' padding alone), against
    195,840 B and 198,016 B under the "tile" layout.
    """
    w_rows, w_k, np_, kp = sm90_stored_shape(n, k)
    return (w_rows * w_k // 2 + np_ * kp // SCALE_GROUP) - (n * k // 2 + n * k // SCALE_GROUP)


def available() -> bool:
    """The op exists only in builds where its sm_90a kernel was compiled.

    `tnd.sampler` loads `libtnd_paged_cuda.so` on import; without that import the op is never
    registered and this returned False on a build that has it (2026-11-20, 2x H100: the GPU suites
    skipped instead of running).
    """
    import tnd.sampler  # noqa: F401  -- loads libtnd_paged_cuda.so, which registers the op

    ops = getattr(torch.ops, "tnd_paged", None)
    return ops is not None and hasattr(ops, OP_NAME)


# Where each e2m1 code's bits sit inside one 16-bit lane of the sm_90 kernel's weight word, as
# (sign, exponent bit 1, exponent bit 0, mantissa) bit positions, for the lane's four fields A, B,
# C, D. Read from `psx_cvt_triton_fp4x8_to_bf16x8_interleaved`
# (csrc/quant/moe/trtllm/cutlass_extensions/detail/collective/mixed_input_utils.hpp:52-101):
# A = mask 0x81C0, B = (x << 3) & 0x81C0, C = (x << 6) & 0x81C0, D = sign bit 14, exponent bits
# 11-10, mantissa bit 13. The decoder builds a bf16 from those bits and multiplies by 2^126.
SM90_LANE_FIELD_BITS = ((15, 8, 7, 6), (12, 5, 4, 3), (9, 2, 1, 0), (14, 11, 10, 13))


def _sm90_field_luts(device: torch.device) -> list[torch.Tensor]:
    """Four 256-entry int32 tables: a logical byte (two codes, low nibble first) -> its 32-bit
    contribution to one weight word when it fills field f. The low nibble goes to the word's low
    lane (bits 0-15), the high nibble to its high lane (bits 16-31), both in field f."""
    byte = torch.arange(256, dtype=torch.int32)
    luts = []
    for bits in SM90_LANE_FIELD_BITS:
        word = torch.zeros(256, dtype=torch.int32)
        for lane_shift, code in ((0, byte & 0xF), (16, byte >> 4)):
            for src, dst in zip((3, 2, 1, 0), bits):          # s, e1, e0, m of the e2m1 code
                word |= ((code >> src) & 1) << (dst + lane_shift)
        luts.append(word.to(device))
    return luts


def interleave_mxfp4_for_sm90(packed: torch.Tensor) -> torch.Tensor:
    """Plain packed e2m1 `[E, N, K/2]` (low nibble first) -> the byte order the sm_90 kernel reads.

    The vendored collective does not read the checkpoint's nibbles. Its mainloop loads the 4-bit
    weight tile from shared memory with `ldmatrix` as if it were bf16 (`SM75_U32x4_LDSM_N` on
    `recast<ElementB>(sA)`), reinterprets each thread's registers as four 8-value k-blocks
    (`tCrA_load_4b_layout`), and decodes each 32-bit word with a bit-interleaved converter
    (sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp:1035-1058, mixed_input_utils.hpp
    :556-564). So one word at physical row `16g + 8*(r%2) + t1`, bytes `32c + 16*(r//2) + 4*t0`
    .. `+3` must hold the eight values one MMA thread needs for k-block `4c + r`:

      rows `16g + t1` and `16g + t1 + 8`, columns `k0, k0+1, k0+8, k0+9`, `k0 = 64c + 16r + 2*t0`,

    with the low lane (bytes 0-1) carrying column `k0 (+8)` and the high lane column `k0+1 (+9)`,
    and inside a lane field A = (row, k0), B = (row + 8, k0), C = (row, k0 + 8), D = (row + 8,
    k0 + 8) at the bit positions in `SM90_LANE_FIELD_BITS`. Fed the plain layout, the kernel
    decodes weights uncorrelated with the checkpoint (cosine about 0 against the oracle).

    N must be a multiple of 16 and K of 64: one block of 16 rows x 64 values holds only its own
    values, so a stored extent that ends on a block is whole. Zero bytes stay zero, so the zeros
    TMA reads past the stored extents decode to zero weights. Runs once, at load; the inverse is
    :func:`deinterleave_mxfp4_for_sm90`.
    """
    if packed.dtype != torch.uint8 or packed.dim() != 3:
        raise ValueError(f"expected uint8 [E, N, K/2] weights, got {packed.dtype} {tuple(packed.shape)}")
    E, N, half_k = packed.shape
    if N % 16 or half_k % 32:
        raise ValueError(f"the sm_90 weight word needs N % 16 == 0 and K % 64 == 0, got N={N} K={2 * half_k}")
    if sys.byteorder != "little":
        raise RuntimeError("interleave_mxfp4_for_sm90 views int32 words as bytes; needs a little-endian host")
    luts = _sm90_field_luts(packed.device)
    out = torch.empty_like(packed)
    # Bounded chunks: one expert of gpt-oss-120b's gate_up is 8.5 MB of bytes and 4x that as words.
    chunk = max(1, (64 << 20) // max(1, N * half_k))
    for e0 in range(0, E, chunk):
        p = packed[e0:e0 + chunk]
        n_e = p.shape[0]
        # Logical byte (row = 16g + 8h + t1, byte = 32c + 16rh + 8rl + 4kh + t0) -> its word slot.
        v = p.reshape(n_e, N // 16, 2, 8, half_k // 32, 2, 2, 2, 4)  # e g h t1 c rh rl kh t0
        fields = v.permute(0, 1, 6, 3, 4, 5, 8, 7, 2).reshape(-1, 4).to(torch.int32)  # A B C D
        word = luts[0].index_select(0, fields[:, 0])
        for f in range(1, 4):
            word |= luts[f].index_select(0, fields[:, f])
        out[e0:e0 + chunk] = word.view(torch.uint8).reshape(n_e, N, half_k)
    return out


def deinterleave_mxfp4_for_sm90(packed: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`interleave_mxfp4_for_sm90`: kernel byte order -> plain `[E, N, K/2]`.

    For the torch oracle and tests; the serving path never de-interleaves.
    """
    if packed.dtype != torch.uint8 or packed.dim() != 3:
        raise ValueError(f"expected uint8 [E, N, K/2] weights, got {packed.dtype} {tuple(packed.shape)}")
    E, N, half_k = packed.shape
    if N % 16 or half_k % 32:
        raise ValueError(f"the sm_90 weight word needs N % 16 == 0 and K % 64 == 0, got N={N} K={2 * half_k}")
    b = packed.reshape(-1, 4).to(torch.int32)
    word = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    fields = []
    for bits in SM90_LANE_FIELD_BITS:
        byte = torch.zeros_like(word)
        for lane_shift, nib_shift in ((0, 0), (16, 4)):
            for src, dst in zip((3, 2, 1, 0), bits):
                byte |= ((word >> (dst + lane_shift)) & 1) << (src + nib_shift)
        fields.append(byte)
    f = torch.stack(fields, dim=-1).to(torch.uint8)                  # [..., A B C D]
    f = f.reshape(E, N // 16, 2, 8, half_k // 32, 2, 4, 2, 2)        # e g rl t1 c rh t0 kh h
    return f.permute(0, 1, 8, 3, 4, 5, 2, 7, 6).reshape(E, N, half_k).contiguous()


def prepare_mxfp4_for_sm90(w_packed: torch.Tensor,
                           scales_e8m0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint layout -> the kernel's. Run once at weight load.

    `w_packed [E, N, K/2]`, `scales_e8m0 [E, N, K/32]` -> `(w [E, Nw, Kw/2], scales
    [E, Np/64, Kp/128, 256])`, both contiguous uint8, with the four extents from
    :func:`sm90_stored_shape`. The weight bytes come back in the kernel's 32-bit word order
    (:func:`interleave_mxfp4_for_sm90`); the kernel decodes plain bytes as unrelated weights, so
    every caller gets the order from here. Weight bytes added up to Nw and Kw are 0 (two +0.0
    values), and so is what TMA reads past them; padded scale bytes are 127 (2^0), so every value
    outside the real N x K contributes exactly zero. The scale bytes are moved, never converted:
    byte 0 (MX's zero block) reaches the kernel as 0.
    """
    if w_packed.dim() != 3 or w_packed.dtype != torch.uint8:
        raise ValueError(f"expected uint8 [E, N, K/2] weights, got {w_packed.dtype} "
                         f"{tuple(w_packed.shape)}")
    if scales_e8m0.dim() != 3:
        raise ValueError(f"expected [E, N, K/32] scales, got {tuple(scales_e8m0.shape)}")
    if scales_e8m0.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {scales_e8m0.dtype}")
    largest = int(scales_e8m0.max()) if scales_e8m0.numel() else 0
    if largest > SM90_SCALE_MAX:
        raise ValueError(f"MXFP4 scale byte {largest} is above {SM90_SCALE_MAX}, the largest the "
                         "sm_90 prefill kernels take")
    E, N, half_k = w_packed.shape
    K = 2 * half_k
    if scales_e8m0.shape != (E, N, K // SCALE_GROUP) or K % SCALE_GROUP:
        raise ValueError(f"weights {tuple(w_packed.shape)} and scales {tuple(scales_e8m0.shape)} "
                         f"disagree (K = {K}, one scale per {SCALE_GROUP})")
    Nw, Kw, Np, Kp = sm90_stored_shape(N, K)
    if (Nw, Kw) == (N, K):
        w = w_packed
    else:
        w = torch.zeros(E, Nw, Kw // 2, dtype=torch.uint8, device=w_packed.device)
        w[:, :N, :half_k] = w_packed
    s = torch.full((E, Np, Kp // SCALE_GROUP), SCALE_ONE, dtype=torch.uint8,
                   device=scales_e8m0.device)
    s[:, :N, :K // SCALE_GROUP] = scales_e8m0
    groups = FOLD_K // SCALE_GROUP                    # 4 scale groups per block
    slices = FOLD_ROWS // 16                          # 4 M slices of 16 rows
    # [E, m64, ms, fm, k128, g] -> [E, m64, k128, fm, ms, g]: row = 64*m64 + 16*ms + fm.
    folded = s.view(E, Np // FOLD_ROWS, slices, 16, Kp // FOLD_K, groups).permute(0, 1, 4, 3, 2, 5)
    return (interleave_mxfp4_for_sm90(w),
            folded.reshape(E, Np // FOLD_ROWS, Kp // FOLD_K, FOLD_ROWS * groups).contiguous())


def unfold_mxfp4_scales_for_sm90(folded: torch.Tensor) -> torch.Tensor:
    """The inverse of the scale half of :func:`prepare_mxfp4_for_sm90`: `[E, Np, Kp/32]`, padded.

    For the torch oracle and tests; the serving path never unfolds.
    """
    if folded.dim() != 4 or folded.shape[3] != FOLD_ROWS * (FOLD_K // SCALE_GROUP):
        raise ValueError(f"expected [E, N/64, K/128, 256] fold blocks, got {tuple(folded.shape)}")
    E, m64, k128, _ = folded.shape
    groups = FOLD_K // SCALE_GROUP
    s = folded.view(E, m64, k128, 16, FOLD_ROWS // 16, groups).permute(0, 1, 4, 3, 2, 5)
    return s.reshape(E, m64 * FOLD_ROWS, k128 * groups).contiguous()


def grouped_gemm_w4a16_sm90(x: torch.Tensor, w: torch.Tensor, scales_folded: torch.Tensor,
                            offsets: torch.Tensor, n: int) -> torch.Tensor:
    """out[R, n] = per-expert x @ dequant(w)^T, from :func:`prepare_mxfp4_for_sm90`'s tensors.

    `n` is the weight's real N; the kernel writes its padded N (the scales' rows) and this returns
    the first `n` columns (a view when N was padded). No host sync: offsets stay on the device.
    """
    out = getattr(torch.ops.tnd_paged, OP_NAME)(x, w, scales_folded, offsets)
    return out if out.shape[1] == n else out[:, :n]


def reference_grouped_mxfp4(x: torch.Tensor, w_packed: torch.Tensor, scales_e8m0: torch.Tensor,
                            offsets: torch.Tensor) -> torch.Tensor:
    """The oracle: dequantize each expert with :func:`dequant_mxfp4` and matmul in fp32.

    Reads ``offsets`` on the host, so it is for tests only.
    """
    offs = [int(v) for v in offsets.cpu().tolist()]
    out = torch.zeros(x.shape[0], w_packed.shape[1], dtype=torch.float32, device=x.device)
    for e in range(w_packed.shape[0]):
        lo, hi = offs[e], offs[e + 1]
        if hi <= lo:
            continue
        w = dequant_mxfp4(w_packed[e], scales_e8m0[e], block=SCALE_GROUP, out_dtype=torch.float32)
        out[lo:hi] = x[lo:hi].float() @ w.T
    return out.to(x.dtype)
