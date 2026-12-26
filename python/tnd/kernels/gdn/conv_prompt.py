# TND kernels (not vendored). The prompt rows' short causal conv of a Gated DeltaNet layer, written
# for `Qwen3XGatedDeltaNet._prompt_varlen` (`python/tnd/models/qwen3_x_moe.py`). They replace the
# torch path's transposed copy, two token gathers, `F.conv1d`, SiLU, the three copies the chunk
# kernel's input guard made of strided q, k and v, and its two L2-norm launches. vLLM runs the same
# step as one kernel, `gdn_prefill_conv`. `conv_decode.py` is the decode step's version.

"""The causal conv of packed prompt rows: q, k and v in, ready for the chunk kernel, and each row's
window out (``tnd.kernels.gdn.conv_prompt``)."""

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn import configs
from tnd.kernels.gdn.op import unflatten_program_id


# Why this kernel was slow until 2026-12-24, and what changed. The torch-profiler trace of one
# Qwen3.6 prompt step on H100 (1 x 8,192 tokens, Triton 3.4.0, 2026-12-24) shows the old kernel
# at 255 registers a thread, 13 % achieved occupancy and 505 us a layer. Read from the code (the
# SASS was not checked), three causes:
# - `stride_mixed` was unspecialised, so Triton could not prove 16-byte alignment and loaded each
#   element on its own, with its own 64-bit address. It is the projection's row width, fixed for a
#   model, so it is specialised now (one compile). `L` changes every step and stays unspecialised.
# - A tile was 64 tokens x 128 channels at 4 warps: 64 values a thread for each of the four lags,
#   plus the window gathers inside the same loop. The tile is `configs.conv_prompt` now (32 tokens
#   at 128 channels), and the window gathers run in their own loop, only in a block that holds
#   one of a row's first K - 1 tokens.
# - The q, k and v stores shared one pointer built from runtime branches; each block has its own
#   store with a constant row width now.
@triton.jit(do_not_specialize=['L'])
def _conv_prompt_kernel(
    mixed,          # [L, C] the prompt tokens' projected qkv
    conv_state,     # [slots, C, K] the layer's window pool, newest column last; read only
    weight,         # [C, K] depthwise conv weight
    row_of,         # [L] each token's row
    cu_seqlens,     # [rows + 1] row bounds in the tokens, from 0
    read_idx,       # [rows] slot each row reads
    fresh,          # [rows] 0: the row starts a sequence (zero window, slot not read)
    out,            # [L * C] q, then k, then v, each contiguous over the tokens
    L,
    stride_mixed,
    eps,
    C: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    KEY_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # One program covers BLOCK_T tokens of one head's D channels, so it can normalise q and k by
    # itself. The heads of one token block are consecutive programs: together they read whole
    # token rows of `mixed`.
    NH: tl.constexpr = (C + D - 1) // D
    i_c, i_t = unflatten_program_id(NH)
    o_t = i_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m_t = o_t < L
    first_c = i_c * D
    o_d = tl.arange(0, BLOCK_D)
    o_c = first_c + o_d
    if BLOCK_D == D and C % D == 0:
        # Every channel of the tile exists: only the token rows are masked, so the mask is the
        # same across each row and does not split a vector load.
        m_tc = m_t[:, None] & (o_d < BLOCK_D)[None, :]
    else:
        m_tc = m_t[:, None] & ((o_d < D) & (o_c < C))[None, :]

    r = tl.load(row_of + o_t, mask=m_t, other=0).to(tl.int64)
    rel = o_t - tl.load(cu_seqlens + r, mask=m_t, other=0).to(tl.int64)
    # Only a block that holds one of a row's first K - 1 tokens reads the carried window.
    near = tl.min(tl.where(m_t, rel, K)) < K - 1

    # The torch path's rounding: the pool's dtype, then the weight's, then fp32. Each (token, lag)
    # term comes from exactly one source: the row's own token (rel >= lag) or the carried window
    # (rel < lag). The window terms are the higher lags, so adding them after this loop sums the
    # terms in the same order as one loop over both sources.
    acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
    for lag in tl.static_range(0, K):
        p_x = mixed + (o_t - lag)[:, None] * stride_mixed + o_c[None, :]
        x = tl.load(p_x, mask=m_tc & (rel >= lag)[:, None], other=0)
        x = x.to(conv_state.dtype.element_ty).to(weight.dtype.element_ty).to(tl.float32)
        w = tl.load(weight + o_c * K + (K - 1 - lag), mask=o_c < C, other=0).to(tl.float32)
        acc += x * w[None, :]
    if near:
        slot = tl.load(read_idx + r, mask=m_t, other=0).to(tl.int64)
        keep = tl.load(fresh + r, mask=m_t, other=0).to(tl.float32) != 0
        for lag in tl.static_range(1, K):
            p_s = conv_state + (slot * C * K + K + rel - lag)[:, None] + o_c[None, :] * K
            x = tl.load(p_s, mask=m_tc & ((rel < lag) & keep)[:, None], other=0)
            x = x.to(weight.dtype.element_ty).to(tl.float32)
            w = tl.load(weight + o_c * K + (K - 1 - lag), mask=o_c < C, other=0).to(tl.float32)
            acc += x * w[None, :]
    y = acc * tl.sigmoid(acc)

    # Three stores, one per block of `out`, so each row width is a constant the compiler sees.
    if first_c < KEY_DIM:
        # q: `l2norm_fwd` on the rounded SiLU output, without the round trip to memory.
        y = y.to(out.dtype.element_ty).to(tl.float32)
        y = y * (1 / tl.sqrt(tl.sum(y * y, 1) + eps))[:, None]
        p_o = out + first_c + o_t[:, None] * KEY_DIM + o_d[None, :]
        tl.store(p_o, y.to(out.dtype.element_ty), mask=m_tc)
    elif first_c < 2 * KEY_DIM:
        y = y.to(out.dtype.element_ty).to(tl.float32)
        y = y * (1 / tl.sqrt(tl.sum(y * y, 1) + eps))[:, None]
        p_o = (out + L * tl.cast(KEY_DIM, tl.int64) + (first_c - KEY_DIM)
               + o_t[:, None] * KEY_DIM + o_d[None, :])
        tl.store(p_o, y.to(out.dtype.element_ty), mask=m_tc)
    else:
        VD: tl.constexpr = C - 2 * KEY_DIM
        p_o = (out + 2 * L * tl.cast(KEY_DIM, tl.int64) + (first_c - 2 * KEY_DIM)
               + o_t[:, None] * VD + o_d[None, :])
        tl.store(p_o, y.to(out.dtype.element_ty), mask=m_tc)


@triton.jit(do_not_specialize=['stride_mixed'])
def _conv_prompt_window_kernel(
    mixed, conv_state, cu_seqlens, read_idx, write_idx, fresh, stride_mixed,
    C: tl.constexpr,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    o_c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    o_k = tl.arange(0, BLOCK_K)
    m_ck = (o_c < C)[:, None] & (o_k < K)[None, :]
    slot_r = tl.load(read_idx + i_n).to(tl.int64)
    slot_w = tl.load(write_idx + i_n).to(tl.int64)
    end = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    n = end - tl.load(cu_seqlens + i_n).to(tl.int64)
    # Column k of the new window is the row's token n - K + k, or, before the row's first token,
    # column n + k of the window the row came with.
    own = o_k + n >= K
    win = tl.load(mixed + (end - K + o_k)[None, :] * stride_mixed + o_c[:, None],
                  mask=m_ck & own[None, :], other=0).to(conv_state.dtype.element_ty)
    # A scalar branch: a row that starts a sequence must not read its slot (it can hold NaN).
    if tl.load(fresh + i_n).to(tl.float32) != 0:
        win += tl.load(conv_state + slot_r * C * K + o_c[:, None] * K + (n + o_k)[None, :],
                       mask=m_ck & (o_k + n < K)[None, :], other=0)
    # Each program has read its slice of the slot before it stores the same slice.
    tl.store(conv_state + slot_w * C * K + o_c[:, None] * K + o_k[None, :], win, mask=m_ck)


def _check(mixed, conv_state, weight=None):
    C, K = int(conv_state.shape[1]), int(conv_state.shape[2])
    if mixed.dim() != 2 or mixed.shape[1] != C or mixed.stride(1) != 1:
        raise ValueError(f"mixed must be [L, {C}] with unit last stride, got {tuple(mixed.shape)}")
    if not conv_state.is_contiguous():
        raise ValueError("conv_state must be contiguous: the kernels index the pool directly")
    if weight is not None and (tuple(weight.shape) != (C, K) or not weight.is_contiguous()):
        raise ValueError(f"conv weight must be contiguous [{C}, {K}], got {tuple(weight.shape)}")
    return C, K


def conv_prompt_qkv(mixed: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor,
                    row_of: torch.Tensor, cu_seqlens: torch.Tensor, read_idx: torch.Tensor,
                    fresh: torch.Tensor, key_dim: int, head_k_dim: int, out_dtype: torch.dtype,
                    eps: float = 1e-6):
    """The conv, SiLU and q/k L2 norm of ``L`` packed prompt tokens. Changes no state.

    Token ``t`` of a row sees the row's tokens ``t - K + 1 .. t``; the columns before its first
    token come from the row's stored window, or are zero for a ``fresh == 0`` row, which does not
    read its slot. Returns ``(q, k, v)`` as contiguous ``[L, key_dim]``, ``[L, key_dim]`` and
    ``[L, C - 2 * key_dim]`` blocks of one buffer; q and k are normalised per ``head_k_dim``
    channels, as `l2norm_fwd` does (same ``eps``)."""
    C, K = _check(mixed, conv_state, weight)
    if key_dim % head_k_dim or not 0 < 2 * key_dim < C:
        raise ValueError(f"key_dim {key_dim} must be whole heads of {head_k_dim} and leave room "
                         f"for v in {C} channels")
    L = int(mixed.shape[0])
    out = torch.empty(L * C, dtype=out_dtype, device=mixed.device)
    if L > 0:
        cfg = configs.conv_prompt(mixed.device, C, head_k_dim)
        grid = (triton.cdiv(L, cfg['BLOCK_T']) * triton.cdiv(C, head_k_dim),)
        _conv_prompt_kernel[grid](
            mixed, conv_state, weight, row_of, cu_seqlens, read_idx, fresh, out, L,
            mixed.stride(0), eps, C=C, K=K, D=head_k_dim, KEY_DIM=key_dim,
            BLOCK_D=triton.next_power_of_2(head_k_dim), **cfg)
    n = L * key_dim
    return out[:n].view(L, key_dim), out[n:2 * n].view(L, key_dim), out[2 * n:].view(L, -1)


def conv_prompt_window(mixed: torch.Tensor, conv_state: torch.Tensor, cu_seqlens: torch.Tensor,
                       read_idx: torch.Tensor, write_idx: torch.Tensor,
                       fresh: torch.Tensor) -> None:
    """Write each row's last ``K`` conv inputs into slot ``write_idx``. A row shorter than ``K``
    keeps the newest columns of the window it came with. Run it after `conv_prompt_qkv` and after
    the step's last allocation: it replaces the window that call reads. No row's write slot may be
    another row's read slot."""
    C, K = _check(mixed, conv_state)
    rows = int(cu_seqlens.shape[0]) - 1
    if rows <= 0:
        return
    BLOCK_C = min(256, triton.next_power_of_2(C))
    _conv_prompt_window_kernel[(rows, triton.cdiv(C, BLOCK_C))](
        mixed, conv_state, cu_seqlens, read_idx, write_idx, fresh, mixed.stride(0),
        C=C, K=K, BLOCK_C=BLOCK_C, BLOCK_K=triton.next_power_of_2(K))
