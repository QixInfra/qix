"""Triton kernels: fused SiLU-mul (SwiGLU activation), fused add + LayerNorm, RoPE split.

The fused RMSNorm and residual-add + RMSNorm that used to open this file are CUDA
kernels now (`csrc/norm/rmsnorm.cu`, dispatched by `tnd/kernels/rmsnorm.py`).

These replace the unfused PyTorch ops in `LlamaMLP.forward`. Goal is to cut the
small-elementwise cost shown in the nsys profile (silu, rsqrt, mean reduce,
residual add ≈ 25 % of GPU time on A100; see docs/performance/v18_1_*.md).

The kernels handle (num_tokens, hidden) shapes — the model already flattens
batch × seqlen before calling. They are bit-exact-ish vs the PyTorch path
within fp16 numerical tolerance.
"""
from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=8)
def _device_cc(device) -> int:
    """Compute capability as an int (90 for Hopper), 0 if unavailable."""
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return major * 10 + minor
    except (RuntimeError, AssertionError, ValueError):
        return 0


# ----------------------------------------------------------------------
# Fused SiLU-and-mul: y = silu(gate) * up
# Replaces:
#     act_fn(self.gate_proj(x)) * self.up_proj(x)
# (kept linear projections separate; only the elementwise step is fused).
# ----------------------------------------------------------------------

@triton.jit
def _silu_and_mul_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0)
    offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = g / (1.0 + tl.exp(-g))   # SiLU = x * sigmoid(x)
    # tl.store implicitly casts the f32 value to out_ptr's dtype.
    tl.store(out_ptr + offs, s * u, mask=mask)


def silu_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """y = silu(gate) * up, in one kernel. Same shape as gate/up.

    Inputs must be contiguous. v25 callers operate on the fused gate_up
    tensor directly via `silu_and_mul_split` instead, which avoids the
    contiguous copy that .split() halves would otherwise require.
    """
    assert gate.shape == up.shape and gate.is_cuda
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _silu_and_mul_kernel[grid](
        gate.contiguous(), up.contiguous(), out, n,
        BLOCK_SIZE=BLOCK,
    )
    return out


# ----------------------------------------------------------------------
# v25: silu_and_mul that reads directly from a fused gate_up tensor of
# shape [..., 2*intermediate]. Avoids the .contiguous() copies that
# split-then-call would require — the .split() halves are strided views
# of gate_up with stride[-1]=1 but stride[-2]=2*intermediate, so passing
# them to a flat-indexed kernel forces a 4N×I-byte copy. Reading from
# gate_up directly with a 2D-aware kernel is one pass over half the
# memory.
# ----------------------------------------------------------------------

@triton.jit
def _silu_and_mul_split_kernel(
    gate_up_ptr,   # [n_rows, 2*I] in
    out_ptr,       # [n_rows, I] out
    n_rows,
    I,             # intermediate size; gate slice is [:, :I], up slice is [:, I:2I]
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_I)
    mask = cols < I

    base = row * (2 * I)
    g = tl.load(gate_up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + base + I + cols, mask=mask, other=0.0).to(tl.float32)
    s = g / (1.0 + tl.exp(-g))   # silu
    tl.store(out_ptr + row * I + cols, s * u, mask=mask)


def silu_and_mul_split(gate_up: torch.Tensor, intermediate: int) -> torch.Tensor:
    """Read [..., :intermediate] as gate, [..., intermediate:] as up; return
    silu(gate) * up of shape [..., intermediate]. One kernel, no copies."""
    assert gate_up.is_cuda and gate_up.is_contiguous()
    *batch, total = gate_up.shape
    assert total == 2 * intermediate, (total, intermediate)
    n_rows = 1
    for s in batch:
        n_rows *= s
    out = torch.empty(*batch, intermediate, dtype=gate_up.dtype, device=gate_up.device)
    BLOCK = triton.next_power_of_2(intermediate)
    if BLOCK > 16384:
        # Out of single-block reduction range; fall back via copy.
        gate, up = gate_up.split(intermediate, dim=-1)
        return silu_and_mul(gate.contiguous(), up.contiguous())
    _silu_and_mul_split_kernel[(n_rows,)](
        gate_up.contiguous(), out, n_rows, intermediate,
        BLOCK_I=BLOCK,
        num_warps=4 if BLOCK <= 2048 else 8,
    )
    return out


def silu_and_mul_into(
    out: torch.Tensor, gate_up_2d: torch.Tensor, intermediate: int,
) -> torch.Tensor:
    """In-place variant of ``silu_and_mul_split`` that writes into a
    caller-provided ``out`` buffer instead of allocating.

    ``gate_up_2d`` is a 2D ``[rows, 2*intermediate]`` tensor (gate slice
    ``[:, :intermediate]``, up slice ``[:, intermediate:]``); ``out`` is a
    ``[rows, intermediate]`` buffer. Reusing the buffer matters for the fused
    MoE path, where ``out`` is the GEMM2 input cache. One kernel, no copies.

    Falls back to a copy via :func:`silu_and_mul` for rows wider than the
    single-block reduction range, copying the result into ``out``.
    """
    assert gate_up_2d.is_cuda and gate_up_2d.dim() == 2
    n_rows, total = gate_up_2d.shape
    assert total == 2 * intermediate, (total, intermediate)
    assert out.shape == (n_rows, intermediate), (out.shape, n_rows, intermediate)

    BLOCK = triton.next_power_of_2(intermediate)
    if BLOCK > 16384:
        # Out of single-block reduction range; fall back via copy.
        gate, up = gate_up_2d.split(intermediate, dim=-1)
        out.copy_(silu_and_mul(gate.contiguous(), up.contiguous()))
        return out
    _silu_and_mul_split_kernel[(n_rows,)](
        gate_up_2d.contiguous(), out, n_rows, intermediate,
        BLOCK_I=BLOCK,
        num_warps=4 if BLOCK <= 2048 else 8,
    )
    return out


# ----------------------------------------------------------------------
# Frame B Phase 2: Fused (residual-add) + LayerNorm for BERT/RoBERTa.
# Replaces `LN(dense_out + residual)` (BERT BertSelfOutput / BertOutput)
# which is 3 ops in eager mode: `add` + `mean/var reduce` + `affine`.
# Fused into one kernel pass: one read of (x, residual), one write of out.
#
# Differs from the CUDA fused_add_rmsnorm (csrc/norm/rmsnorm.cu):
#   - LayerNorm subtracts the mean (RMSNorm doesn't)
#   - LayerNorm has a bias term (RMSNorm doesn't)
#
# BERT-base has 12 layers × 2 of these fusion sites per layer = 24 calls
# per forward.
# ----------------------------------------------------------------------

@triton.jit
def _fused_add_layernorm_kernel(
    x_ptr,                # [n_rows, n_cols] in (e.g., dense output)
    residual_ptr,         # [n_rows, n_cols] in (the residual to add)
    w_ptr,                # [n_cols] LayerNorm weight (gamma)
    b_ptr,                # [n_cols] LayerNorm bias (beta)
    y_ptr,                # [n_rows, n_cols] out
    eps,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    base = row * n_cols

    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(residual_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + r

    # LayerNorm: mean & variance over the feature dim.
    # Both reductions in fp32 to match PyTorch's nn.LayerNorm semantics.
    mean = tl.sum(s, axis=0) / n_cols
    s_centered = tl.where(mask, s - mean, 0.0)
    var = tl.sum(s_centered * s_centered, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = s_centered * rstd * w + b

    # Implicit cast to storage dtype on store.
    tl.store(y_ptr + base + cols, y, mask=mask)


def _layernorm_torch(s: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                     eps: float) -> torch.Tensor:
    """Fallback for shapes outside Triton's single-block reduction range."""
    mean = s.to(torch.float32).mean(dim=-1, keepdim=True)
    var = ((s.to(torch.float32) - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (s.to(torch.float32) - mean) / torch.sqrt(var + eps)
    return (y * weight.to(torch.float32) + bias.to(torch.float32)).to(weight.dtype)


def fused_add_layernorm(
    x: torch.Tensor, residual: torch.Tensor,
    weight: torch.Tensor, bias: torch.Tensor, eps: float,
) -> torch.Tensor:
    """One-kernel residual-add + LayerNorm. Returns the normalized output.

    Replaces `LN(dense_out + residual)` in BertSelfOutput / BertOutput.
    `weight` is gamma; `bias` is beta. Both are [hidden_size] vectors.

    Inputs of unsupported shape fall back to the torch path (no Triton)
    so the kernel never silently produces wrong outputs.
    """
    assert x.is_cuda and residual.is_cuda and x.shape == residual.shape
    orig_shape = x.shape
    n_cols = orig_shape[-1]

    x2 = x.contiguous().view(-1, n_cols)
    r2 = residual.contiguous().view(-1, n_cols)
    n_rows = x2.shape[0]

    BLOCK = triton.next_power_of_2(n_cols)
    if BLOCK > 16384:
        # Single-block reduction can't hold this row. Fall back to torch.
        s = x2 + r2
        out = _layernorm_torch(s, weight, bias, eps)
        return out.view(orig_shape)

    out = torch.empty_like(x2)
    _fused_add_layernorm_kernel[(n_rows,)](
        x2, r2, weight, bias, out, float(eps), n_cols,
        BLOCK_SIZE=BLOCK,
        num_warps=4 if BLOCK <= 2048 else 8,
    )
    return out.view(orig_shape)


# ----------------------------------------------------------------------
# CUTLASS-2 follow-up (2026-05-24): LayerNorm-only Triton kernel.
# Drop-in replacement for F.layer_norm in the K2 path where the residual
# has already been folded into the CUTLASS GEMM via the
# LinearCombinationBiasElementwise epilogue. Identical reduction shape
# to fused_add_layernorm minus the residual load.
# ----------------------------------------------------------------------

@triton.jit
def _layernorm_kernel(
    x_ptr,                # [n_rows, n_cols] in
    w_ptr,                # [n_cols] LayerNorm weight (gamma)
    b_ptr,                # [n_cols] LayerNorm bias (beta)
    y_ptr,                # [n_rows, n_cols] out
    eps,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    base = row * n_cols

    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_centered * rstd * w + b

    tl.store(y_ptr + base + cols, y, mask=mask)


def layernorm_triton(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float,
) -> torch.Tensor:
    """LN-only Triton kernel. Returns LayerNorm(x) elementwise over the
    last dim. Replaces `F.layer_norm` in the K2 path (where the residual
    has already been folded into the CUTLASS GEMM).
    """
    assert x.is_cuda
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x2 = x.contiguous().view(-1, n_cols)
    n_rows = x2.shape[0]

    BLOCK = triton.next_power_of_2(n_cols)
    if BLOCK > 16384:
        # Single-block reduction can't hold this row. Fall back to torch.
        return torch.nn.functional.layer_norm(x, (n_cols,), weight, bias, eps)

    out = torch.empty_like(x2)
    _layernorm_kernel[(n_rows,)](
        x2, weight, bias, out, float(eps), n_cols,
        BLOCK_SIZE=BLOCK,
        num_warps=4 if BLOCK <= 2048 else 8,
    )
    return out.view(orig_shape)


# ----------------------------------------------------------------------
# Frame B Phase 3 (attempted 2026-05-19): fused GELU(linear(x, W, b))
# Targets the BERT FFN intermediate dense layer (768 -> 3072 for BGE-base).
# Standard tiled matmul with bias-add and GELU in the epilogue.
# ----------------------------------------------------------------------

@triton.jit
def _gelu_dense_kernel(
    x_ptr,     # [M, K]      input        (fp16)
    w_ptr,     # [K, N]      weight.T     (fp16)
    b_ptr,     # [N]         bias         (fp16)
    out_ptr,   # [M, N]      output       (fp16) — gelu(x @ W.T + b)
    M, N, K,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x_mask = (offs_m[:, None] < M) & ((k + offs_k)[None, :] < K)
        w_mask = ((k + offs_k)[:, None] < K) & (offs_n[None, :] < N)
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU tanh-approximation (matches F.gelu(approximate="tanh") in PyTorch).
    # gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # tanh(u) computed inline via exp to avoid libdevice (not available in all
    # Triton versions). tanh(u) = 1 - 2/(e^{2u}+1).
    c1 = 0.7978845608028654   # sqrt(2/pi)
    c2 = 0.044715
    u = c1 * (acc + c2 * acc * acc * acc)
    e = tl.exp(-2.0 * u)
    t = (1.0 - e) / (1.0 + e)
    gelu = 0.5 * acc * (1.0 + t)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, gelu, mask=out_mask)


def fused_gelu_dense(
    x: torch.Tensor,         # [M, K] or [B, S, K]
    weight: torch.Tensor,    # [N, K] (matches nn.Linear.weight)
    bias: torch.Tensor,      # [N]
) -> torch.Tensor:           # same leading shape as x, last dim N
    """Fused GELU(Linear(x, W, b)) for the BERT FFN intermediate.

    Uses tanh-approximation GELU (matches F.gelu(approximate="tanh")).
    Exact-erf GELU isn't supportable without libdevice across Triton
    versions; the tanh approximation is what most BERT-family models
    use in practice and the cosine drift vs exact GELU is < 1e-3.

    Math: out = gelu_tanh(x @ W.T + b). Single Triton kernel: 1 launch,
    no [M, N] HBM round-trip between matmul and elementwise GELU.
    """
    assert x.is_cuda and weight.is_cuda and bias.is_cuda
    assert x.dtype == weight.dtype == bias.dtype
    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    M, K = x2.shape
    N = weight.shape[0]
    assert weight.shape[1] == K, f"weight K mismatch: {weight.shape} vs K={K}"
    assert bias.shape == (N,), f"bias shape mismatch: {bias.shape} vs (N={N},)"

    # nn.Linear stores weight as [N, K]; we want W^T as [K, N] for the matmul.
    # transpose() is a stride-only view, no copy.
    wt = weight.t().contiguous()  # [K, N] — explicit contiguous for predictable strides

    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_M = 32
    BLOCK_N = 128
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _gelu_dense_kernel[grid](
        x2, wt, bias, out,
        M, N, K,
        x2.stride(0), x2.stride(1),
        wt.stride(0), wt.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out.view(*orig_shape[:-1], N)


# ----------------------------------------------------------------------
# Fused RoPE (NeoX) — q and k rotated in ONE kernel.
#
# Replaces `RotaryEmbedding.forward` + `_apply_rotary` x2, which in eager
# PyTorch is, PER LAYER:
#     cos_cached[positions], sin_cached[positions]      2 gather kernels
#     x1*cos, x2*sin, x2*cos, x1*sin  (x q and k)       8 mul kernels
#     sub + add                       (x q and k)       4 add kernels
#     torch.cat                       (x q and k)       2 cat/copy kernels
#     .to(x.dtype)                    (x q and k)       2 dtype-cast copies
#                                                      ~18 launches -> 1
#
# Measured on H100 (2026-08-03 head-to-head profile, 30 s window, 28 layers,
# 1700 forwards): those launches were 380,864 muls / 190,432 adds /
# 95,216 cats / 97,249 gathers plus the dominant 142,822 direct_copy
# launches -- together ~4.4 s of 25.5 s GPU time. The dtype casts are the
# expensive part: cos/sin are fp32 and x is fp16, so every intermediate is
# materialised in fp32 and copied back down.
#
# This kernel keeps the fp32 math (identical numerics) but never
# materialises an fp32 tensor in HBM -- the cast happens in registers on
# store.
# ----------------------------------------------------------------------

@triton.jit
def _fused_rope_kernel(
    q_ptr, k_ptr,             # in  [T, Hq, D] / [T, Hk, D] (may be strided views)
    qo_ptr, ko_ptr,           # out [T, Hq, D] / [T, Hk, D] (contiguous)
    cos_ptr, sin_ptr,         # [max_pos, D//2] fp32
    pos_ptr,                  # [T] int64 absolute positions
    num_q_heads,
    q_st, k_st,               # token strides of the INPUT views
    qo_st, ko_st,             # token strides of the outputs
    head_st,                  # head stride == D (contiguous within a head)
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)

    pos = tl.load(pos_ptr + tok)
    lanes = tl.arange(0, BLOCK)
    mask = lanes < HALF

    cos = tl.load(cos_ptr + pos * HALF + lanes, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + pos * HALF + lanes, mask=mask, other=0.0).to(tl.float32)

    # First num_q_heads programs handle q; the rest handle k. `head` is a
    # scalar (program_id), so this is a scalar branch — NOT tl.where on
    # pointer values, which is not portable across Triton versions.
    if head < num_q_heads:
        in_base = q_ptr + tok * q_st + head * head_st
        out_base = qo_ptr + tok * qo_st + head * head_st
    else:
        h = head - num_q_heads
        in_base = k_ptr + tok * k_st + h * head_st
        out_base = ko_ptr + tok * ko_st + h * head_st

    x1 = tl.load(in_base + lanes, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(in_base + HALF + lanes, mask=mask, other=0.0).to(tl.float32)

    # Cast back to storage dtype happens in registers on store — no fp32
    # tensor ever reaches HBM.
    tl.store(out_base + lanes, x1 * cos - x2 * sin, mask=mask)
    tl.store(out_base + HALF + lanes, x2 * cos + x1 * sin, mask=mask)


@functools.lru_cache(maxsize=8)
def _rope_launch_config(half: int, cc: int) -> tuple[int, int]:
    """Per-arch launch configuration for the fused RoPE kernel.

    ONE kernel body, arch-selected launch parameters. A rotary application is
    pure streaming elementwise work (2 loads + 2 stores per lane, no reduction
    and no shared memory), so the arch difference that matters is how much
    work keeps a scheduler busy, not the instruction mix — which is why this
    selects warps/stages rather than dispatching to different kernel bodies.
    If a future arch needs a genuinely different body, branch here.

    Cached: this runs on the per-layer hot path (28x per forward step), so the
    env read and the capability query must not repeat per call.

    Override with TND_ROPE_NUM_WARPS / TND_ROPE_NUM_STAGES for tuning.
    """

    # A program handles `half` lanes (head_dim // 2), typically 64.
    if half <= 32:
        warps = 1
    elif half <= 64:
        warps = 2
    else:
        warps = 4

    if cc >= 90:
        # Hopper/Blackwell: more memory parallelism per SM, deeper pipelining
        # pays on a pure-streaming kernel.
        stages = 3
    elif cc >= 80:
        stages = 2          # Ampere/Ada
    else:
        stages = 1          # Volta/Turing and older
        warps = max(1, warps // 2)

    warps = int(os.environ.get("TND_ROPE_NUM_WARPS", warps))
    stages = int(os.environ.get("TND_ROPE_NUM_STAGES", stages))
    return warps, stages


# ----------------------------------------------------------------------
# Fused QKV-split + RoPE + v-contiguous — the whole post-projection chain
# in one kernel, one read of the QKV row.
#
# v1 (`fused_rope` below) collapsed 18 launches to 1 and still LOST 5.5%
# end-to-end. Post-mortem found three defects, all addressed here:
#
#   1. UNDER-VECTORISED. One program per (token, head) with BLOCK=HALF=64
#      and num_warps=2 gives 64 threads over 64 lanes -> ONE fp16 per
#      thread, 2-byte accesses. The ATen kernels it replaced vectorise to
#      float4 (8 halves/thread). Here a program covers HEADS_PER_PROG heads
#      as a [HP, HALF] block, so the contiguous last dim yields 8 elements
#      (16 bytes) per thread.
#   2. REDUNDANT cos/sin TRAFFIC. v1 reloaded cos/sin per (token, head) —
#      32x redundant on Qwen2.5-7B (28 q + 4 kv heads). Here they are loaded
#      once per program and broadcast across HP heads.
#   3. THE CHAIN WAS STILL SPLIT. The caller separately did qkv.split(),
#      .view(), RoPE, and v.reshape().contiguous() — the QKV row was read
#      repeatedly and v paid its own copy kernel (1 of the 3 direct_copy
#      launches per layer). This kernel reads the row once and writes
#      q/k/v directly.
#
# Layout fact that makes the input side branch-free: q_size == Hq * D, so q
# and k are simply the first (Hq + Hk) contiguous heads of the QKV row —
# rope-head h lives at row offset h * D with no conditional.
#
# Grid is (T, q_blocks + k_blocks + v_blocks); the region is selected by a
# SCALAR branch on program_id(1), so no block ever straddles a region and
# there is no tl.where on pointers.
# ----------------------------------------------------------------------

@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,                  # [T, Hq*D + 2*Hk*D]
    q_out, k_out, v_out,      # [T,Hq,D] / [T,Hk,D] / [T,Hk,D] contiguous
    cos_ptr, sin_ptr,         # [max_pos, HALF] fp32
    pos_ptr,                  # [T]
    qkv_st,                   # token stride of qkv
    num_q_heads, num_kv_heads,
    q_blocks, k_blocks,       # block counts per region
    HALF: tl.constexpr,
    HP: tl.constexpr,         # heads per program
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)

    offs_h = tl.arange(0, HP)
    offs_d = tl.arange(0, HALF)
    D = 2 * HALF

    # Scalar region select. q and k are contiguous heads of the same row, so
    # the input offset is uniform; only the destination and head bound differ.
    if blk < q_blocks:
        h = blk * HP + offs_h
        h_mask = h < num_q_heads
        in_head = h                                  # q starts at row offset 0
        out_ptr = q_out + tok * num_q_heads * D + h * D
        do_rope = True
    elif blk < q_blocks + k_blocks:
        b = blk - q_blocks
        h = b * HP + offs_h
        h_mask = h < num_kv_heads
        in_head = h + num_q_heads                    # k follows q
        out_ptr = k_out + tok * num_kv_heads * D + h * D
        do_rope = True
    else:
        b = blk - q_blocks - k_blocks
        h = b * HP + offs_h
        h_mask = h < num_kv_heads
        in_head = h + num_q_heads + num_kv_heads     # v follows k
        out_ptr = v_out + tok * num_kv_heads * D + h * D
        do_rope = False

    in_ptr = qkv_ptr + tok * qkv_st + in_head[:, None] * D + offs_d[None, :]
    m = h_mask[:, None]

    # Two contiguous HALF-wide rows per head: the rotary halves.
    x1 = tl.load(in_ptr, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(in_ptr + HALF, mask=m, other=0.0).to(tl.float32)

    if do_rope:
        # cos/sin: one load per program, broadcast over HP heads.
        pos = tl.load(pos_ptr + tok)
        cos = tl.load(cos_ptr + pos * HALF + offs_d).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + pos * HALF + offs_d).to(tl.float32)[None, :]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
    else:
        o1 = x1                                      # v: pure contiguous copy
        o2 = x2

    op = out_ptr[:, None] + offs_d[None, :]
    tl.store(op, o1, mask=m)
    tl.store(op + HALF, o2, mask=m)


def fused_qkv_rope_split(
    qkv: torch.Tensor,        # [T, Hq*D + 2*Hk*D]
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cos_cached: torch.Tensor,
    sin_cached: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a fused QKV projection into (q, k, v), applying RoPE to q and k.

    Replaces, per layer: ``qkv.split`` + 2x ``.view`` + ``v.reshape().contiguous()``
    + ``rotary(q, k, positions)`` — i.e. the split, the v copy, and ~18 rotary
    elementwise launches — with ONE kernel and ONE read of the QKV row.

    Returns fresh contiguous q, k, v, matching the previous call site's contract.
    """
    assert qkv.is_cuda and qkv.dim() == 2, f"expected [T, qkv_dim], got {qkv.shape}"
    T, qkv_dim = qkv.shape
    D = head_dim
    half = D // 2
    assert D % 2 == 0, f"head_dim must be even, got {D}"
    expect = (num_q_heads + 2 * num_kv_heads) * D
    assert qkv_dim == expect, f"qkv dim {qkv_dim} != expected {expect}"
    assert qkv.stride(1) == 1, "qkv must be row-contiguous"

    cos_c = cos_cached if cos_cached.is_contiguous() else cos_cached.contiguous()
    sin_c = sin_cached if sin_cached.is_contiguous() else sin_cached.contiguous()
    assert cos_c.shape[-1] == half, (
        f"cos cache last dim {cos_c.shape[-1]} != head_dim//2 {half}"
    )

    q = torch.empty((T, num_q_heads, D), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((T, num_kv_heads, D), dtype=qkv.dtype, device=qkv.device)
    v = torch.empty((T, num_kv_heads, D), dtype=qkv.dtype, device=qkv.device)

    hp, warps, stages = _qkv_rope_config(half, num_kv_heads, _device_cc(qkv.device))
    q_blocks = triton.cdiv(num_q_heads, hp)
    k_blocks = triton.cdiv(num_kv_heads, hp)
    grid = (T, q_blocks + 2 * k_blocks)

    _fused_qkv_rope_kernel[grid](
        qkv, q, k, v, cos_c, sin_c, positions,
        qkv.stride(0),
        num_q_heads, num_kv_heads,
        q_blocks, k_blocks,
        HALF=half, HP=hp,
        num_warps=warps, num_stages=stages,
    )
    return q, k, v


# ----------------------------------------------------------------------
# Fused QKV split + per-head q/k RMSNorm + RoPE + v-contiguous (Qwen3).
#
# Qwen3 (dense and MoE) normalises every q head and every k head over
# head_dim with a learned [head_dim] weight, between the projection and RoPE.
# The eager chain per layer is: 2 copy kernels (reshape of the strided q/k
# split views) + 2 RMSNorm kernels + ~18 RoPE elementwise kernels + 1 v copy
# = 23 launches. This kernel does all of it in ONE launch and ONE read of
# the QKV row, on the vectorised [HP, HALF] layout of `_fused_qkv_rope_kernel`
# above (several heads per program; see `_qkv_rope_config`).
#
# Rounding sites match the CUDA eager path (`csrc/norm/rmsnorm.cu` then the
# eager RoPE): the norm is computed in fp32 as (x * rstd) * w and rounded to
# the storage dtype once; RoPE then reads that rounded value, computes in fp32
# and rounds once on store. Only the sum-of-squares order and the sqrt differ.
# ----------------------------------------------------------------------

@triton.jit
def _fused_qkv_norm_rope_kernel(
    qkv_ptr,                  # [T, Hq*D + 2*Hk*D]
    q_out, k_out, v_out,      # [T,Hq,D] / [T,Hk,D] / [T,Hk,D] contiguous
    qw_ptr, kw_ptr,           # [D] q_norm / k_norm weights
    cos_ptr, sin_ptr,         # [max_pos, HALF] fp32
    pos_ptr,                  # [T]
    qkv_st,                   # token stride of qkv
    num_q_heads, num_kv_heads,
    q_blocks, k_blocks,
    eps,
    HALF: tl.constexpr,
    HP: tl.constexpr,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)

    offs_h = tl.arange(0, HP)
    offs_d = tl.arange(0, HALF)
    D = 2 * HALF

    if blk < q_blocks:
        h = blk * HP + offs_h
        h_mask = h < num_q_heads
        in_head = h
        out_ptr = q_out + tok * num_q_heads * D + h * D
        w_ptr = qw_ptr
        do_rope = True
    elif blk < q_blocks + k_blocks:
        b = blk - q_blocks
        h = b * HP + offs_h
        h_mask = h < num_kv_heads
        in_head = h + num_q_heads
        out_ptr = k_out + tok * num_kv_heads * D + h * D
        w_ptr = kw_ptr
        do_rope = True
    else:
        b = blk - q_blocks - k_blocks
        h = b * HP + offs_h
        h_mask = h < num_kv_heads
        in_head = h + num_q_heads + num_kv_heads
        out_ptr = v_out + tok * num_kv_heads * D + h * D
        w_ptr = qw_ptr                               # unused for v
        do_rope = False

    in_ptr = qkv_ptr + tok * qkv_st + in_head[:, None] * D + offs_d[None, :]
    m = h_mask[:, None]
    op = out_ptr[:, None] + offs_d[None, :]

    x1r = tl.load(in_ptr, mask=m, other=0.0)
    x2r = tl.load(in_ptr + HALF, mask=m, other=0.0)

    if do_rope:
        x1 = x1r.to(tl.float32)
        x2 = x2r.to(tl.float32)
        # RMSNorm over the whole head (both halves), one rstd per head row.
        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
        rstd = 1.0 / tl.sqrt_rn(ss / D + eps)
        w1 = tl.load(w_ptr + offs_d).to(tl.float32)[None, :]
        w2 = tl.load(w_ptr + HALF + offs_d).to(tl.float32)[None, :]
        # Round to the storage dtype once, as the CUDA RMSNorm op does.
        n1 = ((x1 * rstd[:, None]) * w1).to(x1r.dtype).to(tl.float32)
        n2 = ((x2 * rstd[:, None]) * w2).to(x1r.dtype).to(tl.float32)

        pos = tl.load(pos_ptr + tok)
        cos = tl.load(cos_ptr + pos * HALF + offs_d).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + pos * HALF + offs_d).to(tl.float32)[None, :]
        tl.store(op, (n1 * cos - n2 * sin).to(x1r.dtype), mask=m)
        tl.store(op + HALF, (n2 * cos + n1 * sin).to(x1r.dtype), mask=m)
    else:
        tl.store(op, x1r, mask=m)                    # v: pure contiguous copy
        tl.store(op + HALF, x2r, mask=m)


def fused_qkv_norm_rope_split(
    qkv: torch.Tensor,        # [T, Hq*D + 2*Hk*D]
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_norm_weight: torch.Tensor,  # [D]
    k_norm_weight: torch.Tensor,  # [D]
    eps: float,
    cos_cached: torch.Tensor,
    sin_cached: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a fused QKV row into (q, k, v), RMS-normalise every q and k head, apply RoPE.

    Replaces, per layer: ``qkv.split`` + the two q/k reshape copies + the two
    RMSNorm kernels + ~18 eager RoPE kernels + ``v.contiguous()`` (23 launches)
    with ONE launch. Returns fresh contiguous q, k, v in ``qkv``'s dtype.

    Raises ``ValueError`` for a shape or dtype this kernel does not cover; the
    caller then runs the eager path.
    """
    if qkv.dim() != 2 or qkv.stride(1) != 1:
        raise ValueError(f"expected a row-contiguous [T, qkv_dim], got {tuple(qkv.shape)}")
    T, qkv_dim = qkv.shape
    D = head_dim
    half = D // 2
    # tl.arange needs a power-of-two width; Qwen3 has head_dim 128 (half 64).
    if D % 2 or half & (half - 1):
        raise ValueError(f"head_dim {D} is not twice a power of two")
    if qkv_dim != (num_q_heads + 2 * num_kv_heads) * D:
        raise ValueError(f"qkv dim {qkv_dim} != (Hq + 2*Hk) * D")
    if qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {qkv.dtype}")
    for w in (q_norm_weight, k_norm_weight):
        if w.shape != (D,) or w.dtype != qkv.dtype or w.device != qkv.device:
            raise ValueError("q/k norm weight must be [head_dim] in qkv's dtype and device")
    if cos_cached.shape[-1] != half:
        raise ValueError(f"cos cache last dim {cos_cached.shape[-1]} != head_dim//2 {half}")

    cos_c = cos_cached if cos_cached.is_contiguous() else cos_cached.contiguous()
    sin_c = sin_cached if sin_cached.is_contiguous() else sin_cached.contiguous()

    q = torch.empty((T, num_q_heads, D), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((T, num_kv_heads, D), dtype=qkv.dtype, device=qkv.device)
    v = torch.empty((T, num_kv_heads, D), dtype=qkv.dtype, device=qkv.device)
    if T == 0:
        return q, k, v

    hp, warps, stages = _qkv_rope_config(half, num_kv_heads, _device_cc(qkv.device))
    hp = 1 << (max(1, hp).bit_length() - 1)   # tl.arange(0, HP) needs a power of two
    q_blocks = triton.cdiv(num_q_heads, hp)
    k_blocks = triton.cdiv(num_kv_heads, hp)
    grid = (T, q_blocks + 2 * k_blocks)

    _fused_qkv_norm_rope_kernel[grid](
        qkv, q, k, v,
        q_norm_weight.contiguous(), k_norm_weight.contiguous(),
        cos_c, sin_c, positions,
        qkv.stride(0),
        num_q_heads, num_kv_heads,
        q_blocks, k_blocks,
        float(eps),
        HALF=half, HP=hp,
        num_warps=warps, num_stages=stages,
    )
    return q, k, v


@functools.lru_cache(maxsize=16)
def _qkv_rope_config(half: int, num_kv_heads: int, cc: int) -> tuple[int, int, int]:
    """Per-arch (heads-per-program, warps, stages) for the fused QKV+RoPE kernel.

    The controlling quantity is ELEMENTS PER THREAD: v1 regressed because it ran
    one fp16 per thread. Target >= 8 (16-byte accesses, float4-class), which is
    what the ATen kernels this replaces already achieve.

        elements/thread = (HP * HALF) / (warps * 32)

    HP is capped at num_kv_heads for the k/v regions so their blocks are not
    mostly masked-off waste (Qwen2.5-7B has 28 q heads but only 4 kv heads).

    Override with TND_ROPE_HP / TND_ROPE_NUM_WARPS / TND_ROPE_NUM_STAGES.
    """
    hp = max(1, min(8, num_kv_heads)) if num_kv_heads < 8 else 8
    # Choose warps so each thread moves >= 8 elements.
    warps = max(1, (hp * half) // (8 * 32))
    warps = min(8, warps)
    stages = 3 if cc >= 90 else (2 if cc >= 80 else 1)

    hp = int(os.environ.get("TND_ROPE_HP", hp))
    warps = int(os.environ.get("TND_ROPE_NUM_WARPS", warps))
    stages = int(os.environ.get("TND_ROPE_NUM_STAGES", stages))
    return hp, warps, stages


def fused_rope(
    q: torch.Tensor,          # [T, Hq, D]
    k: torch.Tensor,          # [T, Hk, D]
    cos_cached: torch.Tensor, # [max_pos, D//2] fp32
    sin_cached: torch.Tensor, # [max_pos, D//2] fp32
    positions: torch.Tensor,  # [T] integer
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX rotary embedding for q and k in a single kernel launch.

    Returns FRESH CONTIGUOUS tensors, matching the contract of the eager
    ``_apply_rotary`` path (which returned `torch.cat(...)` results). The
    inputs may be strided views over a fused QKV projection; their token
    strides are passed to the kernel, so no pre-pass `.contiguous()` copy is
    needed.
    """
    assert q.is_cuda and k.is_cuda
    assert q.dim() == 3 and k.dim() == 3, f"expected [T,H,D], got {q.shape} / {k.shape}"
    T, Hq, D = q.shape
    Tk, Hk, Dk = k.shape
    assert T == Tk and D == Dk, f"q/k mismatch: {q.shape} vs {k.shape}"
    assert D % 2 == 0, f"head_dim must be even, got {D}"
    half = D // 2

    # Head-contiguous is required (head stride == D). A fused-QKV split view
    # satisfies this; anything exotic falls back to the caller's eager path.
    if q.stride(2) != 1 or k.stride(2) != 1 or q.stride(1) != D or k.stride(1) != D:
        raise ValueError("fused_rope requires head-contiguous q/k")

    cos_c = cos_cached if cos_cached.is_contiguous() else cos_cached.contiguous()
    sin_c = sin_cached if sin_cached.is_contiguous() else sin_cached.contiguous()
    assert cos_c.shape[-1] == half, (
        f"cos cache last dim {cos_c.shape[-1]} != head_dim//2 {half}"
    )

    q_out = torch.empty((T, Hq, D), dtype=q.dtype, device=q.device)
    k_out = torch.empty((T, Hk, D), dtype=k.dtype, device=k.device)

    BLOCK = triton.next_power_of_2(half)
    warps, stages = _rope_launch_config(half, _device_cc(q.device))

    _fused_rope_kernel[(T, Hq + Hk)](
        q, k, q_out, k_out, cos_c, sin_c, positions,
        Hq,
        q.stride(0), k.stride(0),
        q_out.stride(0), k_out.stride(0),
        D,
        HALF=half, BLOCK=BLOCK,
        num_warps=warps, num_stages=stages,
    )
    return q_out, k_out


# ----------------------------------------------------------------------
# Gated full attention (Qwen3.5/3.6-MoE, `qwen3_5_moe`): split + per-head q/k RMSNorm +
# partial RoPE + v copy in one launch, and the output gate in one more.
#
# Terms. The joint projection row is ``[q_0 g_0 q_1 g_1 ... | k | v]``: per query head its
# query (head_dim values) then its output gate (head_dim values), then the key heads, then
# the value heads. "Partial RoPE" turns only the first ``rotary_dim`` dims of a head (64 of
# 256 on Qwen3.6); the other dims pass through after the norm.
#
# The eager chain this replaces (`Qwen3XGatedAttention._project_qkv` and
# `_GatedOProj.forward`, `python/tnd/models/qwen3_x_moe.py`) is 32 launches per layer: the
# gate copy, two reshape copies, two norms and their two fp32 casts, two slice copies, about
# 18 RoPE elementwise launches, two `cat`s, the v copy, the sigmoid and the multiply. On 1x
# H100 at one 8,192-token prompt step it measured 8.3 ms in 320 launches over the 10 layers.
#
# Why a new kernel beside `_fused_qkv_norm_rope_kernel` and not an extension of it: that
# kernel's [HP, HALF] tile assumes RoPE turns the whole head and that q heads sit back to
# back. Here a head is three segments (two rotary halves and a pass-through tail) and q
# heads are 2 * head_dim apart. Branching that kernel would change the code the Qwen3 and
# Qwen3-MoE callers compile; a separate kernel at the end of the file leaves their compiled
# code, and their Triton cache entries (the key holds the start line), as they were.
#
# Rounding sites match the eager path: the norm is (x * rstd) * w in fp32 with the
# multiplicative weight ``w`` (``1 + weight`` for the zero-centred norm), rounded once to
# the storage dtype; RoPE reads that rounded value, computes in fp32 and rounds once on
# store; the tail stores the rounded norm unchanged. Only the sum-of-squares order, the sqrt
# and FMA contraction differ.
# ----------------------------------------------------------------------

@triton.jit
def _fused_gated_qkv_norm_rope_kernel(
    qkv_ptr,                  # [T, 2*Hq*D + 2*Hk*D] joint row (q/gate interleaved per head)
    q_out, k_out, v_out,      # [T,Hq,D] / [T,Hk,D] / [T,Hk,D] contiguous
    qw_ptr, kw_ptr,           # [D] multiplicative norm weights (any float dtype)
    cos_ptr, sin_ptr,         # [max_pos, R2]
    pos_ptr,                  # [T] integer positions
    qkv_st,                   # token stride of qkv
    num_q_heads, num_kv_heads,
    q_head_st,                # row distance between q heads (2 * D: the gate sits between)
    k_off, v_off,             # row offsets of the k and v regions
    q_blocks, k_blocks,
    q_eps, k_eps,
    D: tl.constexpr,          # head_dim, a power of two
    R2: tl.constexpr,         # rotary_dim // 2
    HP: tl.constexpr,         # heads per program, a power of two
):
    tok_i = tl.program_id(0)
    tok = tok_i.to(tl.int64)  # T * row width can pass 2**31 at long prompts
    blk = tl.program_id(1)

    offs_h = tl.arange(0, HP)
    offs_d = tl.arange(0, D)

    if blk < q_blocks:
        h = blk * HP + offs_h
        h_mask = h < num_q_heads
        in_off = h * q_head_st
        out_base = q_out + tok * num_q_heads * D + h * D
        w_ptr = qw_ptr
        eps = q_eps
        do_norm = True
    elif blk < q_blocks + k_blocks:
        h = (blk - q_blocks) * HP + offs_h
        h_mask = h < num_kv_heads
        in_off = k_off + h * D
        out_base = k_out + tok * num_kv_heads * D + h * D
        w_ptr = kw_ptr
        eps = k_eps
        do_norm = True
    else:
        h = (blk - q_blocks - k_blocks) * HP + offs_h
        h_mask = h < num_kv_heads
        in_off = v_off + h * D
        out_base = v_out + tok * num_kv_heads * D + h * D
        w_ptr = qw_ptr                               # unused for v
        eps = q_eps
        do_norm = False

    row = qkv_ptr + tok * qkv_st + in_off[:, None]
    m = h_mask[:, None]
    op = out_base[:, None] + offs_d[None, :]
    xr = tl.load(row + offs_d[None, :], mask=m, other=0.0)

    if do_norm:
        x = xr.to(tl.float32)
        rstd = 1.0 / tl.sqrt_rn(tl.sum(x * x, axis=1) / D + eps)
        w = tl.load(w_ptr + offs_d).to(tl.float32)[None, :]
        n = ((x * rstd[:, None]) * w).to(xr.dtype).to(tl.float32)

        # Lane d < R2 pairs with d + R2; lane R2 <= d < 2*R2 pairs with d - R2; the tail
        # pairs with itself and gets cos 1, sin 0, so it stores the rounded norm unchanged.
        first = offs_d < R2
        rot = offs_d < 2 * R2
        partner = tl.where(first, offs_d + R2, tl.where(rot, offs_d - R2, offs_d))
        xp = tl.load(row + partner[None, :], mask=m & rot[None, :], other=0.0).to(tl.float32)
        wp = tl.load(w_ptr + partner).to(tl.float32)[None, :]
        np_ = ((xp * rstd[:, None]) * wp).to(xr.dtype).to(tl.float32)

        pos = tl.load(pos_ptr + tok_i).to(tl.int64)
        ci = tl.where(first, offs_d, tl.where(rot, offs_d - R2, 0))
        cos = tl.load(cos_ptr + pos * R2 + ci, mask=rot, other=1.0).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + pos * R2 + ci, mask=rot, other=0.0).to(tl.float32)[None, :]
        sgn = tl.where(first, -1.0, 1.0)[None, :]
        tl.store(op, (n * cos + sgn * np_ * sin).to(xr.dtype), mask=m)
    else:
        tl.store(op, xr, mask=m)                     # v: a contiguous copy


@functools.lru_cache(maxsize=16)
def _gated_heads_config(head_dim: int, num_heads: int) -> tuple[int, int]:
    """(heads per program, warps) for the two gated-attention kernels below.

    The rule is the one `_qkv_rope_config` states: each thread moves 8 elements, a 16-byte
    access in fp16/bf16, which is what the ATen elementwise kernels it replaces reach.
    ``HP`` is the largest power of two <= ``min(8, num_heads)``, so a block of the smallest
    region (2 KV heads on Qwen3.6) is not mostly masked off. UNMEASURED on any GPU: the H100
    run of `benchmarks/bench_qkv_gate_rope.py` is the first measurement.
    """
    hp = 1 << (max(1, min(8, num_heads)).bit_length() - 1)
    warps = max(1, min(8, (hp * head_dim) // (8 * 32)))
    return hp, warps


def fused_gated_qkv_norm_rope_split(
    qkv: torch.Tensor,            # [T, 2*Hq*D + 2*Hk*D]
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    q_norm_weight: torch.Tensor,  # [D] multiplicative weight (``1 + w`` for a zero-centred norm)
    k_norm_weight: torch.Tensor,  # [D]
    q_eps: float,
    k_eps: float,
    cos_cached: torch.Tensor,     # [max_pos, rotary_dim // 2]
    sin_cached: torch.Tensor,
    positions: torch.Tensor,      # [T]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a gated joint projection row into (q, k, v, gate) in one launch.

    q and k are RMS-normalised per head with their weights, then NeoX RoPE turns their first
    ``rotary_dim`` dims; v is copied. Returns fresh contiguous q ``[T, Hq, D]``, k and v
    ``[T, Hk, D]`` in ``qkv``'s dtype, and the gate as a strided view of ``qkv``
    (``[T, Hq, D]``, last dim contiguous): no copy is made, so ``qkv`` stays alive while the
    gate is held.

    Raises ``ValueError`` for a shape or dtype the kernel does not cover; the caller then
    runs the eager path. Every launch argument is fixed by the model's geometry; the row
    count only sets the grid, so a new row count compiles nothing.
    """
    if qkv.dim() != 2 or qkv.stride(1) != 1:
        raise ValueError(f"expected a row-contiguous [T, qkv_dim], got {tuple(qkv.shape)}")
    T, qkv_dim = qkv.shape
    D, Hq, Hk = int(head_dim), int(num_q_heads), int(num_kv_heads)
    if D < 2 or D & (D - 1):
        raise ValueError(f"head_dim {D} is not a power of two")
    rd = int(rotary_dim)
    if rd < 2 or rd % 2 or rd > D:
        raise ValueError(f"rotary_dim {rd} must be even and in [2, head_dim {D}]")
    if qkv_dim != (2 * Hq + 2 * Hk) * D:
        raise ValueError(f"qkv dim {qkv_dim} != (2*Hq + 2*Hk) * D")
    if qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {qkv.dtype}")
    for w in (q_norm_weight, k_norm_weight):
        if w.shape != (D,) or not w.is_floating_point() or w.device != qkv.device:
            raise ValueError("q/k norm weight must be a float [head_dim] on qkv's device")
    if q_norm_weight.dtype != k_norm_weight.dtype:
        raise ValueError("q and k norm weights must share a dtype")
    for c in (cos_cached, sin_cached):
        if c.dim() != 2 or c.shape[-1] != rd // 2 or not c.is_contiguous() or c.device != qkv.device:
            raise ValueError(f"cos/sin cache must be a contiguous [max_pos, {rd // 2}] on qkv's device")
    if positions.shape != (T,) or positions.is_floating_point() or positions.device != qkv.device:
        raise ValueError("positions must be an integer [T] on qkv's device")

    q = torch.empty((T, Hq, D), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((T, Hk, D), dtype=qkv.dtype, device=qkv.device)
    v = torch.empty((T, Hk, D), dtype=qkv.dtype, device=qkv.device)
    gate = qkv[:, : 2 * Hq * D].unflatten(-1, (Hq, 2, D))[:, :, 1]
    if T == 0:
        return q, k, v, gate

    hp, warps = _gated_heads_config(D, min(Hq, Hk))
    q_blocks = triton.cdiv(Hq, hp)
    k_blocks = triton.cdiv(Hk, hp)
    _fused_gated_qkv_norm_rope_kernel[(T, q_blocks + 2 * k_blocks)](
        qkv, q, k, v,
        q_norm_weight.contiguous(), k_norm_weight.contiguous(),
        cos_cached, sin_cached, positions,
        qkv.stride(0),
        Hq, Hk,
        2 * D,
        2 * Hq * D, 2 * Hq * D + Hk * D,
        q_blocks, k_blocks,
        float(q_eps), float(k_eps),
        D=D, R2=rd // 2, HP=hp,
        num_warps=warps,
    )
    return q, k, v, gate


@triton.jit
def _sigmoid_gate_mul_kernel(
    x_ptr,                    # [T, H*D] attention output, rows contiguous
    g_ptr,                    # [T, H, D] gate, last dim contiguous (may be a strided view)
    out_ptr,                  # [T, H*D] contiguous
    x_st, g_st, g_head_st,    # token strides of x and the gate; head stride of the gate
    num_heads,
    D: tl.constexpr,
    HP: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HP + tl.arange(0, HP)
    offs_d = tl.arange(0, D)
    m = (h < num_heads)[:, None]
    col = h[:, None] * D + offs_d[None, :]

    xr = tl.load(x_ptr + tok * x_st + col, mask=m, other=0.0)
    g = tl.load(g_ptr + tok * g_st + h[:, None] * g_head_st + offs_d[None, :], mask=m, other=0.0)
    # Two roundings, as eager ``x * torch.sigmoid(gate)``: the sigmoid, then the product.
    s = tl.sigmoid(g.to(tl.float32)).to(g.dtype).to(tl.float32)
    tl.store(out_ptr + tok * num_heads * D + col, (xr.to(tl.float32) * s).to(xr.dtype), mask=m)


def sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * sigmoid(gate)`` in one launch: the output gate of a gated attention layer.

    ``x``: ``[T, H*D]`` with contiguous rows. ``gate``: ``[T, H, D]`` in x's dtype with a
    contiguous last dim, such as the view `fused_gated_qkv_norm_rope_split` returns. Returns a
    fresh contiguous ``[T, H*D]``. Raises ``ValueError`` for anything else; the caller then
    runs the eager ops.
    """
    if gate.dim() != 3 or gate.stride(2) != 1:
        raise ValueError(f"gate must be [T, H, D] with a contiguous last dim, got {tuple(gate.shape)}")
    T, H, D = gate.shape
    if x.dim() != 2 or x.shape != (T, H * D) or x.stride(1) != 1:
        raise ValueError(f"x {tuple(x.shape)} must be a row-contiguous [T, H*D] for gate {tuple(gate.shape)}")
    if x.dtype != gate.dtype or x.device != gate.device:
        raise ValueError("x and gate must share dtype and device")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {x.dtype}")
    if D < 1 or D & (D - 1):
        raise ValueError(f"head_dim {D} is not a power of two")
    out = torch.empty((T, H * D), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    hp, warps = _gated_heads_config(D, H)
    _sigmoid_gate_mul_kernel[(T, triton.cdiv(H, hp))](
        x, gate, out,
        x.stride(0), gate.stride(0), gate.stride(1),
        H,
        D=D, HP=hp,
        num_warps=warps,
    )
    return out
