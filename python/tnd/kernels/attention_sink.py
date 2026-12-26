"""The attention sink applied to a decode attention output, in one launch (gpt-oss).

WHY. gpt-oss adds one learned sink logit per head to each softmax denominator. FlashInfer's decode
kernel has no sink, so `FlashInferSinkDecodeRunner` runs it without one and corrects the output
after (`tnd.flashinfer_attention.apply_sink_correction`). In torch that correction is 8 elementwise
kernels per layer (a multiply, a subtract, `exp2`, an add, a reciprocal, a cast to fp32, a multiply
and a cast back), so 288 kernels per gpt-oss-120b decode step (36 layers). A served run on
1x H100 engaged that runner for both layer kinds, `window_left=127` and `-1` (2026-12-24, its
start-up log). vLLM 0.33.0 adds the sink inside FA3's softmax finalize
(`hopper/softmax.h`, `finalize_aux`), so it pays no extra launch. The time of the 8 torch kernels is
UNMEASURED; `benchmarks/bench_gptoss_decode_kernel_census.py` names it.

WHAT. `sink_correct(out, lse, sink)` returns ``out [rows, H, D]`` scaled by
``1 / (1 + 2 ** (sink * log2(e) - lse))`` per (row, head), computed in fp32 and rounded once to
``out``'s dtype, in a new tensor (``out`` is left as it is, as the torch formula leaves it). ``lse [rows, H]`` is FlashInfer's base-2 log-sum-exp and ``sink [H]`` is in natural units: the
formula of `csrc/attention/flashinfer_decode.cu` `sink_correction_kernel`. One program per row; the
row count is the grid, never a kernel argument, so a new batch size compiles nothing. A ``-inf``
sink gives a factor of exactly 1.0 (``exp2(-inf) == 0``). The result can differ from the torch
version by one unit in the last place of ``out``'s dtype: ``tl.exp2`` and the division lower to the
GPU's fast fp32 instructions.

`sink_reference` is the torch formula, for a CPU and for the tests.
"""
from __future__ import annotations

import logging
import os

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- no Triton: the torch formula serves
    _HAS_TRITON = False

__all__ = ["fused_ok", "sink_correct", "sink_reference"]

_LOG = logging.getLogger(__name__)
_LOG2E = 1.4426950408889634  # log2(e)
#: Largest padded H x D one program holds: 64 x 64, gpt-oss-120b's (64 query heads, head dim 64), 32 fp32
#: values a thread at `_NUM_WARPS` 4. A larger head tile is refused (torch serves) until its register use is
#: measured, not guessed.
_MAX_TILE = 4096
#: Warps per program. UNMEASURED: measure 2, 4 and 8 on sm_90 and sm_100 at 30 and 256 rows (gpt-oss
#: H = D = 64) with `benchmarks/bench_gptoss_decode_kernel_census.py`; 4 gives 32 values a thread at 64 x 64.
_NUM_WARPS = 4


#: `@triton.jit` picks the interpreter or the compiler when this module is imported, so the variable is read
#: once, here, as `gpt_oss_moe_fused.py` does: a later change of the environment must not send CPU tensors
#: to a compiled kernel.
_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
_FALLBACK_LOGGED = False


def sink_reference(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """The torch formula: a new tensor of ``out``'s dtype (8 elementwise kernels)."""
    factor = torch.reciprocal(1.0 + torch.exp2(sink.float() * _LOG2E - lse.float()))
    return (out.float() * factor.unsqueeze(-1)).to(out.dtype)


def fused_ok(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> bool:
    """Whether `sink_correct` runs the kernel: Triton imports, the tensors are on a CUDA device (or
    on the CPU under ``TRITON_INTERPRET=1``), ``out`` is ``[rows, H, D]`` with unit last stride,
    ``lse`` is ``[rows, H]`` with unit last stride, ``sink`` is ``[H]`` and contiguous, and one row
    fits one program (``H x D`` at most `_MAX_TILE`)."""
    if not _HAS_TRITON or out.dim() != 3 or lse.dim() != 2 or sink.dim() != 1:
        return False
    if not (out.is_cuda or _INTERPRET):
        return False
    rows, heads, dim = out.shape
    return (out.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and lse.shape[0] == rows and lse.shape[1] == heads and sink.shape[0] == heads
            and out.stride(2) == 1 and lse.stride(1) == 1 and sink.is_contiguous()
            and out.device == lse.device == sink.device
            and triton.next_power_of_2(heads) * triton.next_power_of_2(dim) <= _MAX_TILE)


if _HAS_TRITON:
    _LOG2E_C = tl.constexpr(_LOG2E)  # a kernel reads a module global only as a constexpr

    @triton.jit
    def _sink_correct_kernel(out_ptr, lse_ptr, sink_ptr, res_ptr, stride_or, stride_oh, stride_lr,
                             stride_rr, stride_rh,
                             H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr, BD: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, BH)
        d = tl.arange(0, BD)
        hm = h < H
        lse = tl.load(lse_ptr + r * stride_lr + h, mask=hm, other=0.0).to(tl.float32)
        s = tl.load(sink_ptr + h, mask=hm, other=0.0).to(tl.float32)
        f = 1.0 / (1.0 + tl.exp2(s * _LOG2E_C - lse))
        m = hm[:, None] & (d[None, :] < D)
        o = tl.load(out_ptr + r * stride_or + h[:, None] * stride_oh + d[None, :], mask=m,
                    other=0.0).to(tl.float32)
        tl.store(res_ptr + r * stride_rr + h[:, None] * stride_rh + d[None, :],
                 (o * f[:, None]).to(res_ptr.dtype.element_ty), mask=m)


def sink_correct(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """``out`` with the sink applied, in a new tensor of ``out``'s dtype: one launch when
    `fused_ok`, `sink_reference` otherwise. Graph-capturable: no host read of a device value."""
    if not fused_ok(out, lse, sink):
        global _FALLBACK_LOGGED
        if out.is_cuda and not _FALLBACK_LOGGED:
            _FALLBACK_LOGGED = True
            _LOG.warning("attention sink: the one-launch kernel does not take out %s %s (strides %s), "
                         "lse %s (strides %s), sink %s %s; the 8-kernel torch formula serves (Triton %s)",
                         tuple(out.shape), out.dtype, tuple(out.stride()), tuple(lse.shape),
                         tuple(lse.stride()), tuple(sink.shape), sink.dtype,
                         "present" if _HAS_TRITON else "absent")
        return sink_reference(out, lse, sink)
    res = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    rows, heads, dim = out.shape
    if rows == 0:
        return res
    _sink_correct_kernel[(rows,)](
        out, lse, sink, res, out.stride(0), out.stride(1), lse.stride(0), res.stride(0), res.stride(1),
        H=heads, D=dim, BH=triton.next_power_of_2(heads), BD=triton.next_power_of_2(dim),
        num_warps=_NUM_WARPS)
    return res
