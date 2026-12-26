# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Copyright (c) 2024, Tri Dao.
#
# based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/modules/norm/layernorm_gated.py. Forward
# only: the backward kernel, the autograd function and the nn.Modules are dropped; `rmsnorm_gated`
# is a thin forward entry over `layer_norm_fwd`. This kernel is not autotuned upstream. Modified
# (2026-12-24): a program normalises `ROWS` rows instead of one, with rows and warps from
# `configs.layer_norm_group`.

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn import configs


@triton.heuristics({"HAS_BIAS": lambda args: args["b"] is not None, "HAS_GATE": lambda args: args["g"] is not None})
@triton.jit(do_not_specialize=['T'])
def layer_norm_fwd_kernel_group(
    x,
    y,
    w,
    b,
    g,
    mean,
    rstd,
    stride_x_row,
    stride_y_row,
    stride_g_row,
    T,
    D,
    eps,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
):
    # TND: one program normalises ROWS rows of group i_g (upstream: one row), so a 128-wide row
    # does not run as a one-warp program of its own (`configs.layer_norm_group`).
    i_t = tl.program_id(0).to(tl.int64)
    i_g = tl.program_id(1).to(tl.int64)
    o_r = i_t * ROWS + tl.arange(0, ROWS)
    m_r = o_r < T
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    m = m_r[:, None] & m_d[None, :]
    x += i_g * D
    y += i_g * D
    if HAS_GATE:
        g += i_g * D
    if not IS_RMS_NORM:
        mean += i_g * T
    rstd += i_g * T
    w += i_g * D
    if HAS_BIAS:
        b += i_g * D

    b_x = tl.load(x + o_r[:, None] * stride_x_row + o_d[None, :], mask=m, other=0.).to(tl.float32)
    if HAS_GATE:
        p_g = g + o_r[:, None] * stride_g_row + o_d[None, :]
    if HAS_GATE and not NORM_BEFORE_GATE:
        b_g = tl.load(p_g, mask=m, other=0.).to(tl.float32)
        b_x *= b_g * tl.sigmoid(b_g)
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=1) / D
        tl.store(mean + o_r, b_mean, mask=m_r)
        b_xbar = tl.where(m, b_x - b_mean[:, None], 0.)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    else:
        b_xbar = tl.where(m, b_x, 0.)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    tl.store(rstd + o_r, b_rstd, mask=m_r)

    b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_xhat = (b_x - b_mean[:, None]) * b_rstd[:, None] if not IS_RMS_NORM else b_x * b_rstd[:, None]
    b_y = b_xhat * b_w[None, :] + b_b[None, :] if HAS_BIAS else b_xhat * b_w[None, :]
    if HAS_GATE and NORM_BEFORE_GATE:
        b_g = tl.load(p_g, mask=m, other=0.).to(tl.float32)
        b_y *= b_g * tl.sigmoid(b_g)

    tl.store(y + o_r[:, None] * stride_y_row + o_d[None, :], b_y, mask=m)


def layer_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    z: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = False,
):
    T, D = x.shape
    if group_size is None:
        group_size = D
    assert D % group_size == 0
    G = D // group_size
    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (T, D)
    assert weight.shape == (D,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (D,)

    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = torch.empty((G * T,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((G * T,), dtype=torch.float32, device=x.device)

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    cfg = configs.layer_norm_group(x.device, BD)
    grid = (triton.cdiv(T, cfg['ROWS']), G)
    if grid[0] == 0:
        return out, mean, rstd
    layer_norm_fwd_kernel_group[grid](
        x=x,
        y=out,
        w=weight,
        b=bias,
        g=z,
        mean=mean,
        rstd=rstd,
        stride_x_row=x.stride(0),
        stride_y_row=out.stride(0),
        stride_g_row=z.stride(0) if z is not None else 0,
        T=T,
        D=group_size,
        eps=eps,
        BD=BD,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        **cfg,
    )
    return out, mean, rstd



def rmsnorm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None = None,
    eps: float = 1e-6,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gated RMSNorm forward over the last dim.

    ``norm_before_gate=True``: ``y = rmsnorm(x) * weight * silu(z)`` (Qwen3-Next / Qwen3.5 /
    Qwen3.6 `RMSNormGated`). ``norm_before_gate=False``: ``y = rmsnorm(x * silu(z)) * weight``.
    Math runs in fp32; ``y`` takes ``x``'s dtype. Upstream's `RMSNormGated` module defaults to
    ``norm_before_gate=False``; this entry defaults to the Qwen order.
    """
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    z2 = None
    if z is not None:
        if z.shape != shape:
            raise ValueError(f"z must have x's shape {tuple(shape)}, got {tuple(z.shape)}")
        z2 = z.reshape(-1, shape[-1])
        if z2.stride(-1) != 1:
            z2 = z2.contiguous()
    weight = weight.contiguous()
    out2 = None if out is None else out.view(-1, shape[-1])
    if x2.shape[0] == 0:
        return torch.empty_like(x) if out is None else out
    y, _, _ = layer_norm_fwd(
        x2, weight, None, eps, z=z2, out=out2, group_size=group_size,
        norm_before_gate=norm_before_gate, is_rms_norm=True,
    )
    return y.reshape(shape)
