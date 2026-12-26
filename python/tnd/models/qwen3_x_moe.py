"""Qwen3.5-MoE / Qwen3.6-MoE (``qwen3_5_moe``): a hybrid of linear and full attention, on one GPU.

Plan: ````.

What the checkpoint is (``Qwen/Qwen3.6-35B-A3B``, config.json read 2026-12-08):

- ``Qwen3_5MoeForConditionalGeneration``: a text tower under ``model.language_model.``, a
  vision tower under ``model.visual.`` (333 tensors) and one multi-token-prediction layer under
  ``mtp.``. This module serves the text tower; the other two are dropped with a count.
- 40 decoder layers. ``layer_types`` repeats three ``linear_attention`` layers then one
  ``full_attention`` layer, so 30 layers are linear and 10 are full.
- A **linear attention layer** is a Gated DeltaNet: one projection to q, k, v (16 key heads of
  128, 32 value heads of 128), a causal depthwise conv of width 4 over them, then the gated
  delta rule. Its memory of the past is a fixed state per request, not a KV cache: the conv
  state (the last 3 inputs, 8,192 channels) and the recurrent state (32 x 128 x 128 fp32).
- A **full attention layer** is grouped-query attention (16 query heads, 2 KV heads, head_dim
  256) with three changes from Qwen3: q_proj also emits a per-head output gate, and the output
  is multiplied by ``sigmoid(gate)`` before ``o_proj``; RoPE turns only the first 64 of the 256
  dims (``partial_rotary_factor`` 0.25); the q/k norms are zero-centred (below).
- Every layer's MLP is a mixture of experts: 256 routed experts of width 512, 8 per token,
  float32 softmax and renormalised top-k (DeepSeek-V2-Lite's routing), plus one shared expert
  of width 512 scaled by ``sigmoid(shared_expert_gate(x))``.
- Every RMSNorm except the gated one in the linear layers is **zero-centred**: the checkpoint
  stores ``w`` and the norm multiplies by ``1 + w``, in float32.

How the engine keeps the linear layers' state. The KV pool holds the 10 full layers only. The
30 linear layers keep their state in `LinearStateStore`, one row per request slot plus a trash
row, allocated once at start (`allocate_request_state`) so every memory measurement sees it.
The engine hands each admitted request a slot (``req_slots``, `set_request_slots`); before
each step the runner calls `bind_request_slots`, which records which slot owns which request's
first KV block. The forward finds each row's slot by its first block, so the lookup needs no
per-row tensor and survives the dual-stream split of a mixed step and the decode CUDA graph. A
row whose first position is 0 starts from a zero state, which is also how a slot is reset.

Not built, and refused rather than run wrong: tensor and expert parallelism, prefix caching
unless state checkpoints are on (a cache hit would start a request past position 0 with no
state: `prefix_caching_refusal`, `state_checkpoints_requested`),
speculative decoding, FP8 KV, the vision tower and the MTP layer. On CUDA the linear-attention
layers run the Triton Gated DeltaNet kernels (`tnd.kernels.gdn`, `_gdn_kernels`): one
depthwise conv and one varlen chunk-kernel launch for all prompt rows of a step (`_prompt_varlen`;
a padded prompt-graph row keeps its own call) and, for decode rows, the fused recurrent kernel. A
decode-only step runs one merged input GEMM and two kernels (`_forward_decode_fused`). The torch
operations (prefill: the chunked algorithm per request; decode: one recurrent step) are the CPU
path and the test reference.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.kernels.rmsnorm import add_rmsnorm, cuda_rmsnorm_present, rmsnorm
from tnd.models.deepseek import DeepseekMoE, DeepseekV2MLP
from tnd.models.kimi_k25 import TextTowerUnwrap, _cfg_get, _cfg_set
from tnd.models.llama import (LlamaAttention, TndLlamaForCausalLM, _qkv_fusion_enabled,
                              _tp_geometry)
from tnd.rotary_embedding import RotaryEmbedding, resolve_rope_theta

logger = logging.getLogger(__name__)

WRAPPER_ARCH = "Qwen3_5MoeForConditionalGeneration"
# The text tower's own architecture. Hugging Face registers it for a text-only checkpoint
# (``model.layers.*`` keys); the wrapper is unwrapped to it.
TEXT_ARCH = "Qwen3_5MoeForCausalLM"
LINEAR, FULL = "linear_attention", "full_attention"
# Towers a text-only load drops with a count (`model_loader._classify_deliberate_skip`).
NON_TEXT_PREFIXES = ("model.visual.", "mtp.")
_CARRY_DOWN = ("_name_or_path", "tie_word_embeddings", "dtype", "torch_dtype")


# ----------------------------------------------------------------------------- config

def layer_kinds(config) -> list[str]:
    """``linear_attention`` / ``full_attention`` per layer, from ``layer_types`` or, when a
    config lacks it, from ``full_attention_interval`` (Hugging Face's default rule: every
    fourth layer is full)."""
    n = int(_cfg_get(config, "num_hidden_layers", 0) or 0)
    types = _cfg_get(config, "layer_types")
    if types:
        kinds = list(types)[:n]
    else:
        every = int(_cfg_get(config, "full_attention_interval", 4) or 4)
        kinds = [FULL if (i + 1) % every == 0 else LINEAR for i in range(n)]
    bad = sorted(set(kinds) - {LINEAR, FULL})
    if bad or len(kinds) != n:
        raise ValueError(f"Qwen3.5-MoE layer_types {bad or kinds!r} is not a list of {n} "
                         f"'{LINEAR}' / '{FULL}' entries")
    return kinds


def is_hybrid_config(config) -> bool:
    """True for a Qwen3.5/3.6-MoE text config (the one `TndQwen3XMoeForCausalLM` serves)."""
    return (str(_cfg_get(config, "model_type", "") or "") in ("qwen3_5_moe_text", "qwen3_5_moe")
            and _cfg_get(config, "linear_num_value_heads") is not None)


def linear_state_bytes_per_request(config, conv_dtype_bytes: int = 2) -> int:
    """Bytes one request slot holds across every linear layer: the conv window
    (``conv_dim x kernel`` in the model dtype: the last ``kernel`` inputs, one more than the
    conv needs, so a retried step can recompute its output, `LinearStateStore`), the recurrent
    state (``value_heads x key_dim x value_dim``, also in the model dtype) and the int32
    position the layer last applied. Qwen3.6-35B-A3B: 30 x (8,192 x 4 x 2 + 32 x 128 x 128 x 2
    + 4) = 33,423,480 B (31.9 MiB); the fp32 state it replaced made 64,880,760 B (61.9 MiB)."""
    kinds = layer_kinds(config)
    n_lin = kinds.count(LINEAR)
    conv = _conv_dim(config) * int(config.linear_conv_kernel_dim) * int(conv_dtype_bytes)
    return n_lin * (conv + _ssm_bytes_per_layer(config, conv_dtype_bytes) + 4)


def linear_state_store_rows(slots: int) -> int:
    """Rows `LinearStateStore` allocates for `slots` request slots.

    Three parts: the slots asked for, at least two of them (the start-up memory probe runs a
    two-prompt step whose rows take slots 0 and 1, so a one-row server still needs two), and
    one trash row that padded graph rows write to. Qwen3.6-35B-A3B at ``--max-num-seqs 1``:
    3 rows = 95.6 MiB, where pricing one slot would count 31.9 MiB."""
    return max(int(slots), 2) + 1


#: Why a saved plane holds the recurrent state in bf16 (`state_plane_dtype`). The live
#: `LinearStateStore.ssm` is in the model dtype, bf16 in a served model, so a save and a restore
#: are exact copies there. SGLang stores its recurrent checkpoints in int8. The bf16 plane is
#: 32,931,840 B on Qwen3.6-35B-A3B (31.4 MiB), half the fp32 plane it replaced.
STATE_PLANE_SSM_REASON = (
    "bf16 recurrent state in a saved plane, the dtype of a served model's live state (vLLM's "
    "default too; SGLang keeps int8 recurrent checkpoints)")


def state_plane_dtype(config) -> torch.dtype:
    """The dtype of the recurrent state (``ssm``) inside one state checkpoint plane, with the
    reason in `STATE_PLANE_SSM_REASON`. One value for every model of this family today, so
    ``config`` is not read; a model whose measured accuracy needs fp32 returns it here, and
    `_state_checkpoint_cache_spec` (the price) and `StateCheckpointPlanes` (the allocation) both
    follow."""
    return torch.bfloat16


def _state_checkpoint_cache_spec(config, conv_dtype):
    """The cache spec of one state checkpoint plane, from the config alone: the two
    `linear_state_checkpoint_lanes` of every linear layer, the recurrent state in
    `state_plane_dtype`. `state_checkpoint_plane_bytes` and
    `TndQwen3XMoeForCausalLM.state_checkpoint_spec` both build it here, so the plane the
    start-up estimate prices is the plane the model allocates."""
    from tnd.kv_spec import CacheSpec, linear_state_checkpoint_lanes
    return CacheSpec("dense", linear_state_checkpoint_lanes(
        num_linear_layers=layer_kinds(config).count(LINEAR), conv_dim=_conv_dim(config),
        conv_kernel=int(config.linear_conv_kernel_dim),
        num_v_heads=int(config.linear_num_value_heads),
        head_k_dim=int(config.linear_key_head_dim),
        head_v_dim=int(config.linear_value_head_dim), conv_dtype=conv_dtype,
        ssm_dtype=state_plane_dtype(config)))


def state_checkpoint_plane_bytes(config, conv_dtype_bytes: int = 2) -> int:
    """Bytes of ONE state checkpoint plane, before any model exists: the conv window
    (``kernel - 1`` columns of ``conv_dim``, in the model dtype) and the recurrent state in
    `state_plane_dtype` (bf16) of every linear layer. Equals `tnd.kv_spec.plane_bytes` of
    `state_checkpoint_spec`, the number that sizes the plane pool
    (`derive_state_checkpoint_planes`). Qwen3.6-35B-A3B: 30 x (8,192 x 3 x 2 + 32 x 128 x 128
    x 2) = 32,931,840 B (31.4 MiB); the fp32 state it replaced made 64,389,120 B (61.4 MiB).
    ``conv_dtype_bytes`` is the model dtype's width: 2 (bf16, fp16) or 4 (fp32), like
    `linear_state_bytes_per_request`."""
    from tnd.kv_spec import plane_bytes
    dtypes = {2: torch.bfloat16, 4: torch.float32}
    if int(conv_dtype_bytes) not in dtypes:
        raise ValueError(f"state_checkpoint_plane_bytes: conv_dtype_bytes must be 2 or 4, got "
                         f"{conv_dtype_bytes!r}")
    return plane_bytes(_state_checkpoint_cache_spec(config, dtypes[int(conv_dtype_bytes)]), 1)


def _conv_dim(config) -> int:
    """Channels of the linear layers' conv: q, k (key heads x key dim each) and v."""
    kd = int(config.linear_key_head_dim) * int(config.linear_num_key_heads)
    vd = int(config.linear_value_head_dim) * int(config.linear_num_value_heads)
    return 2 * kd + vd


def _ssm_bytes_per_layer(config, dtype_bytes: int = 2) -> int:
    """One request's stored recurrent state in one linear layer (1 MiB on Qwen3.6 in bf16)."""
    return (int(config.linear_num_value_heads) * int(config.linear_key_head_dim)
            * int(config.linear_value_head_dim) * int(dtype_bytes))


def full_attention_layers(config) -> int:
    """How many layers keep KV in the block pool."""
    return layer_kinds(config).count(FULL)


def is_block_fp8_config(config) -> bool:
    """True when the config carries a block-FP8 ``quantization_config``: ``quant_method`` "fp8"
    and a ``weight_block_size`` of two ints (``Qwen/Qwen3.6-35B-A3B-FP8``: [128, 128])."""
    qc = _cfg_get(config, "quantization_config")
    if qc is None or str(_cfg_get(qc, "quant_method", "") or "") != "fp8":
        return False
    block = _cfg_get(qc, "weight_block_size")
    return (isinstance(block, (list, tuple)) and len(block) == 2
            and all(isinstance(b, int) and not isinstance(b, bool) and b > 0 for b in block))


def qwen3_x_moe_config_view(config) -> Any:
    """Give the text config the field names `DeepseekMoE` and the loader read, in place.

    Hugging Face's router (`Qwen3_5MoeTopKRouter`) always divides the top-k weights by their
    sum, so ``norm_topk_prob`` is set true whatever the config says.

    A ``quantization_config`` is accepted only as block-FP8 (`is_block_fp8_config`): the FP8
    checkpoint stores each routed expert as its own block-FP8 tensors, and
    `Qwen3XSparseMoeBlock` then keeps `DeepseekMoE`'s per-expert layout. Any other method
    raises `NotImplementedError`."""
    if int(_cfg_get(config, "num_experts", 0) or 0) <= 0:
        raise ValueError("Qwen3.5-MoE config has no `num_experts`")
    qc = _cfg_get(config, "quantization_config")
    if qc is not None and not is_block_fp8_config(config):
        raise NotImplementedError(
            f"Qwen3.5-MoE with quantization_config {_cfg_get(qc, 'quant_method')!r} "
            f"(weight_block_size {_cfg_get(qc, 'weight_block_size')!r}) is not built: only "
            "block-FP8 ('fp8' with a two-int weight_block_size, Qwen/Qwen3.6-35B-A3B-FP8) "
            "and the unquantized checkpoint (Qwen/Qwen3.6-35B-A3B) load")
    defaults = dict(n_routed_experts=int(config.num_experts), n_shared_experts=0,
                    scoring_func="softmax", topk_method="greedy", n_group=1,
                    routed_scaling_factor=1.0)
    for name, value in defaults.items():
        if getattr(config, name, None) is None:
            setattr(config, name, value)
    config.norm_topk_prob = True
    if getattr(config, "intermediate_size", None) is None:
        # `DeepseekMoE` reads it as the fallback of `moe_intermediate_size`; this model has no
        # dense MLP, so the expert width stands in.
        config.intermediate_size = int(config.moe_intermediate_size)
    if not getattr(config, "architectures", None):
        config.architectures = [TEXT_ARCH]
    layer_kinds(config)
    return config


def unwrap_text_config(config) -> TextTowerUnwrap:
    """The text tower of ``Qwen3_5MoeForConditionalGeneration`` (`models.WRAPPER_ARCHITECTURES`).

    The text tensors are ``model.language_model.*`` and ``lm_head.weight``; the loader maps the
    first to the plain layout (`model_loader._HF_TO_TND_PREFIX`), so no prefix is stripped.
    ``model.visual.*`` and ``mtp.*`` are dropped with a count. A quantization config is read
    from the wrapper or the text config, whichever states it."""
    text = _cfg_get(config, "text_config")
    if text is None:
        raise ValueError(f"{WRAPPER_ARCH} config has no text_config")
    for key in _CARRY_DOWN:
        if _cfg_get(text, key) is None and _cfg_get(config, key) is not None:
            _cfg_set(text, key, _cfg_get(config, key))
    qc = _cfg_get(config, "quantization_config")
    if qc is not None and _cfg_get(text, "quantization_config") is None:
        _cfg_set(text, "quantization_config", qc)
    _cfg_set(text, "architectures", [TEXT_ARCH])
    return TextTowerUnwrap(text, TEXT_ARCH, None, NON_TEXT_PREFIXES)


# ----------------------------------------------------------------------------- norms

# The activation dtypes the CUDA RMSNorm ops take (`csrc/norm/rmsnorm.cu`).
_NORM_OP_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _norm_op_applies(x: torch.Tensor, residual: torch.Tensor | None) -> bool:
    """True when `ZeroCenteredRMSNorm` can run as the CUDA RMSNorm ops: CUDA tensors of a dtype
    the ops take, a residual of x's shape and dtype, and a build that has the ops."""
    return (x.is_cuda and x.numel() > 0 and x.dtype in _NORM_OP_DTYPES
            and (residual is None or (residual.is_cuda and residual.shape == x.shape
                                      and residual.dtype == x.dtype))
            and cuda_rmsnorm_present())

class ZeroCenteredRMSNorm(nn.Module):
    """`Qwen3_5MoeRMSNorm`: ``rmsnorm(x) * (1 + w)`` in float32, cast back to x's dtype.

    With ``residual`` it is the fused form the decoder layers thread: returns
    ``(norm(x + residual), x + residual)``. The add is in x's dtype, as Hugging Face's
    ``residual + hidden_states``.

    On CUDA, when the build has the norm ops (`tnd.kernels.rmsnorm`), the norm runs as the
    CUDA RMSNorm with the float32 weight ``1 + w`` (`_unit_weight`), as vLLM's
    `GemmaRMSNorm` does: one launch without a residual plus a cast back to x's dtype, and one
    `fused_add_rmsnorm` launch with a residual, in place of about 10 eager launches. The fused
    add normalises the float32 sum, where the eager path normalises the sum rounded to x's
    dtype; the two differ by one rounding of x's dtype. Elsewhere the eager ops run."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps
        self._unit = None         # float32 ``1 + weight`` (`_unit_weight`)
        self._unit_key = None     # (weight object, data_ptr, version) it was made from

    def _unit_weight(self) -> torch.Tensor:
        """``1 + weight`` in float32, made once and remade when the weight changes. The key is
        host-only (the Parameter object, its data pointer, its version counter), so the check
        adds no launch and no device sync. The loader replaces the Parameter
        (`model_loader._set_parameter`), which changes the key."""
        w = self.weight
        key = (id(w), w.data_ptr(), w._version)
        if self._unit is None or self._unit_key != key:
            self._unit = w.detach().float() + 1.0
            self._unit_key = key
        return self._unit

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).to(x.dtype)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if _norm_op_applies(x, residual):
            if residual is None:
                return rmsnorm(x, self._unit_weight(), self.eps).to(x.dtype)
            out, new_residual = add_rmsnorm(x, residual, self._unit_weight(), self.eps)
            return out.to(x.dtype), new_residual       # `.to` is a no-op on the CUDA op
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


class GatedRMSNorm(nn.Module):
    """`Qwen3_5MoeRMSNormGated`: ``w * rmsnorm(x)`` in x's dtype, times ``silu(gate)`` in
    float32, cast back. ``w`` is stored as is (initialised to ones, not zero-centred).

    ``kernel`` is the vendored Triton `rmsnorm_gated` (`tnd.kernels.gdn`), passed by
    `Qwen3XGatedDeltaNet.forward` on its kernel branch: one launch in place of about 11 eager
    ones, as vLLM's `RMSNormGated(norm_before_gate=True)`. It keeps the whole row in float32
    and rounds once at the end, where the eager path also rounds ``rmsnorm(x)`` to x's dtype
    before the weight."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor, kernel=None) -> torch.Tensor:
        if kernel is not None and x.numel() > 0:
            return kernel(x, self.weight, gate, eps=self.eps, norm_before_gate=True)
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * xf.to(dtype)
        return (out * F.silu(gate.float())).to(dtype)


# ----------------------------------------------------------------------------- state

class _VerifySlotSnapshot(NamedTuple):
    """Per-position GDN linear-attention state snapshots for one speculative verify slot.

    Index ``0`` holds the pre-draft state captured before verify token 0 (position ``c - 1``).
    Index ``a`` (``1 <= a <= num_tokens``) holds the exact state after committing the first
    ``a`` tokens of the verify window (positions ``c .. c + a - 1``). Rolling back after
    accepting ``a`` tokens restores ``(conv[:, a], ssm[:, a], applied[:, a])`` bit-exact.
    """

    conv: torch.Tensor       # [layers, num_tokens + 1, conv_dim, conv_k]
    ssm: torch.Tensor        # [layers, num_tokens + 1, value_heads, key_dim, value_dim]
    applied: torch.Tensor    # [layers, num_tokens + 1] int32
    num_tokens: int


class _CpuPagedVerifyRunner:
    """Exact CPU paged-prefill causal attention runner for Qwen3.5/3.6 full-attention verify.

    Used only on CPU when ``kv_cache._flashinfer_prefill_runner`` is ``None`` so CPU tests
    exercise both full-attention and GDN linear-attention speculative verify end-to-end.
    On CUDA, speculative verify always requires a prepared FlashInfer paged-prefill runner.
    """

    def __init__(self, block_table: torch.Tensor, seq_lens: torch.Tensor,
                 verify_rows: list[tuple[int, int]]):
        # verify_rows: list of (batch_row_idx, q_len) in packed verify order
        self._block_table = block_table
        self._seq_lens = seq_lens
        self._verify_rows = verify_rows
        self._plan_valid = True

    def run_only(self, q_verify: torch.Tensor, kv_cache, layer_idx: int) -> torch.Tensor:
        out = q_verify.new_empty(q_verify.shape)
        kc = kv_cache.key_cache(layer_idx)   # [num_blocks, num_kv_heads, block_size, head_dim]
        vc = kv_cache.value_cache(layer_idx)
        block_size = int(kv_cache.block_size)
        num_heads = int(q_verify.shape[1])
        head_dim = int(q_verify.shape[2])
        num_kv_heads = int(kc.shape[1])
        rep = num_heads // num_kv_heads
        scale = head_dim ** -0.5
        offset = 0
        for row_idx, q_len in self._verify_rows:
            kv_len = int(self._seq_lens[row_idx].item())
            if kv_len < q_len:
                raise RuntimeError(
                    f"Qwen3.5-MoE CPU paged verify (row {row_idx}): "
                    f"seq_len={kv_len} < q_len={q_len}"
                )
            pos = torch.arange(kv_len, dtype=torch.long, device=kc.device)
            blk = self._block_table[row_idx, pos // block_size].to(torch.long)
            off = pos % block_size
            k_seq = kc[blk, :, off, :]          # [kv_len, num_kv_heads, head_dim]
            v_seq = vc[blk, :, off, :]
            if rep > 1:
                k_seq = k_seq.repeat_interleave(rep, dim=1)
                v_seq = v_seq.repeat_interleave(rep, dim=1)
            q_i = q_verify[offset:offset + q_len].transpose(0, 1).float()   # [H, q_len, D]
            k_i = k_seq.transpose(0, 1).float()                              # [H, kv_len, D]
            v_i = v_seq.transpose(0, 1).float()
            scores = torch.matmul(q_i, k_i.transpose(-1, -2)) * scale
            prefix_len = kv_len - q_len
            q_pos = torch.arange(q_len, dtype=torch.long, device=scores.device).unsqueeze(-1) + prefix_len
            k_pos = torch.arange(kv_len, dtype=torch.long, device=scores.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out[offset:offset + q_len] = torch.matmul(attn, v_i).transpose(0, 1).to(q_verify.dtype)
            offset += q_len
        return out


#: `FlatVerify.pending` value of a slot whose verify ran and whose accepted count the caller has
#: not reported yet (`TndQwen3XMoeForCausalLM.note_spec_accepted`).
PENDING_UNKNOWN = -2


class FlatRows(NamedTuple):
    """One forward's flat-verify inputs, views of `FlatVerify`'s static device tensors cut to the
    forward's ``nd`` decode rows (a CUDA graph reads the same views at every replay).

    Per flat row: ``dst`` = ``slot * T + offset`` (the row's place in the slot-major tuple layout),
    ``slot`` and ``off``. Per request ``r < nd`` (requests first, pad requests name the trash
    slot): ``req`` its slot, ``steps`` the positions to fold in at this step's head (-1: none),
    ``base`` the ``applied`` value the slot must hold for that fold to run. ``vslots``
    ``[slots + 1]``: ``s`` for a slot this forward verifies, else -1 (the kernel's pad rule).

    The fused path (`Qwen3XGatedDeltaNet._forward_flat_fused`) reads the per-request entries
    ``req, steps, base`` with ``first`` (the entry's first flat row) and ``lens`` (its rows): pad
    entries ``r >= R`` name the trash slot with ``first = M + (r - R)`` and ``lens = 1``, so every
    pad row of a graph bucket is an entry of its own. ``fold`` ``[rows]`` int32 is that path's
    scratch: the conv launch's fold decision, read by the recurrent launch."""

    dst: torch.Tensor
    slot: torch.Tensor
    off: torch.Tensor
    req: torch.Tensor
    steps: torch.Tensor
    base: torch.Tensor
    vslots: torch.Tensor
    commit: bool
    first: torch.Tensor
    lens: torch.Tensor
    fold: torch.Tensor


class FlatVerify:
    """The flattened speculative verify of the linear layers (plan 2026-12-15 section 4.1).

    A verify request with ``d`` drafts runs as ``d + 1`` one-token decode rows. Attention, MoE,
    norms and lm_head see only those rows. A linear layer groups them back by request: it runs
    `fused_recurrent_verify_tuples` from the slot's state, writes nothing to the state, and keeps
    each position's ``(u, k, g)`` tuple and conv input here, slot-major
    (``[layers, slots + 1, T, ...]``, ``T = K + 1``). The next forward that runs the request folds
    the accepted positions in at each layer's head (`flat_commit_rows`: one `replay_verify_tuples`
    launch, the conv window rebuilt from ``conv_in``, ``applied`` advanced).

    Host bookkeeping (``pending``, ``base``, one entry per slot): ``pending[s]`` is the last
    position index to fold in (-1: nothing, `PENDING_UNKNOWN`: the verify ran and its accepted
    count has not been reported), ``base[s]`` the ``applied`` value the slot holds before the
    fold. A fold runs only where ``applied == base``, so a forward run twice (an out-of-memory
    retry, a timing repeat) never folds twice.

    Static step tensors (``static``, one int64 buffer, one non-blocking upload a step): see
    `FlatRows`. Defaults name the trash slot with nothing to fold, so a warm-up, probe or capture
    forward reads and writes only the trash row."""

    def __init__(self, store: "LinearStateStore", spec_tokens: int, max_rows: int):
        k = int(spec_tokens)
        if k < 1:
            raise ValueError(f"FlatVerify: spec_tokens must be >= 1, got {spec_tokens!r}")
        layers, n, conv_dim, _kw = store.conv.shape
        hv, kd, vd = store.ssm.shape[2:]
        dev = store.ssm.device
        self.T = k + 1
        self.max_rows = max(int(max_rows), 1)
        self.n = int(n)
        self.trash = store.trash
        self.u = torch.zeros(layers, n, self.T, hv, vd, dtype=torch.float32, device=dev)
        self.k = torch.zeros(layers, n, self.T, hv, kd, dtype=torch.float32, device=dev)
        self.g = torch.zeros(layers, n, self.T, hv, dtype=torch.float32, device=dev)
        self.conv_in = torch.zeros(layers, n, self.T, conv_dim, dtype=store.conv.dtype,
                                   device=dev)
        m = self.max_rows
        self._parts = (m, m, m, m, m, m, m, m, self.n)
        self.static = torch.empty(sum(self._parts), dtype=torch.int64, device=dev)
        (self.dst, self.slot, self.off, self.req, self.steps, self.base, self.first, self.lens,
         self.vslots) = self.static.split(self._parts)
        self.fold = torch.full((m,), -1, dtype=torch.int32, device=dev)
        self.pending = np.full(self.n, -1, dtype=np.int64)
        self.base_host = np.full(self.n, -1, dtype=np.int64)
        self.any_commit = False
        self._undo = None
        self._upload(self._default_host())

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for t in (self.u, self.k, self.g, self.conv_in, self.static, self.fold))

    def _default_host(self) -> np.ndarray:
        m, tr, T = self.max_rows, self.trash, self.T
        vs = np.full(self.n, -1, dtype=np.int64)
        vs[tr] = tr
        return np.concatenate([np.full(m, tr * T), np.full(m, tr), np.zeros(m),
                               np.full(m, tr), np.full(m, -1), np.full(m, -2),
                               np.arange(m), np.ones(m), vs]).astype(np.int64)

    def _upload(self, host: np.ndarray) -> None:
        t = torch.from_numpy(host)
        if self.static.is_cuda:
            t = t.pin_memory()
        self.static.copy_(t, non_blocking=True)

    def rows(self, nd: int, capturing: bool) -> FlatRows:
        if nd > self.max_rows:
            raise ValueError(f"Qwen3.5/3.6 flat verify: {nd} decode rows, the static step "
                             f"tensors hold {self.max_rows}")
        return FlatRows(self.dst[:nd], self.slot[:nd], self.off[:nd], self.req[:nd],
                        self.steps[:nd], self.base[:nd], self.vslots,
                        bool(capturing or self.any_commit), self.first[:nd], self.lens[:nd],
                        self.fold[:nd])

    def set_step(self, slots, starts, lens, prompt_slots=()) -> None:
        """This step's rows, host arrays: ``slots``, ``starts`` (first position) and ``lens``
        (``1 + drafts``) of each decode row, in batch order, and the slots of the prompt rows.
        Uploads the static tensors, takes this step's folds out of ``pending`` and records the
        verify each row runs. Raises when a row's slot still waits for its accepted count."""
        slots = np.asarray(slots, dtype=np.int64).reshape(-1)
        starts = np.asarray(starts, dtype=np.int64).reshape(-1)
        lens = np.asarray(lens, dtype=np.int64).reshape(-1)
        self._undo = (self.pending.copy(), self.base_host.copy())
        R, T, tr = int(slots.size), self.T, self.trash
        M = int(lens.sum()) if R else 0
        if R and (lens.min() < 1 or lens.max() > T):
            raise ValueError(f"Qwen3.5/3.6 flat verify: a row carries {int(lens.max())} tokens, "
                             f"at most 1 + K = {T} fit")
        if M > self.max_rows:
            raise ValueError(f"Qwen3.5/3.6 flat verify: {M} flat rows, at most {self.max_rows}")
        live = slots[(slots >= 0) & (slots != tr)]
        if np.unique(live).size != live.size:
            raise ValueError("Qwen3.5/3.6 flat verify: two decode rows name one slot")
        unknown = live[self.pending[live] == PENDING_UNKNOWN]
        if unknown.size:
            raise RuntimeError(
                f"Qwen3.5/3.6 flat verify: slot(s) {unknown.tolist()} ran a verify whose accepted "
                "count was never reported (note_spec_accepted must run between two steps)")
        host = self._default_host()
        m = self.max_rows
        dst, slot_r, off_r, req, steps, base, first, ents = (host[i * m:(i + 1) * m]
                                                             for i in range(8))
        vs = host[8 * m:]
        s_eff = np.where((slots >= 0) & (slots < tr), slots, tr)
        row_s = np.repeat(s_eff, lens)
        row_t = (np.arange(M) - np.repeat(np.cumsum(lens) - lens, lens)) if M else np.zeros(0)
        dst[:M], slot_r[:M], off_r[:M] = row_s * T + row_t, row_s, row_t
        req[:R] = s_eff
        first[:R] = np.cumsum(lens) - lens
        ents[:R] = lens
        first[R:] = M + np.arange(m - R)           # pad entries, one a pad row (ents = 1)
        real = s_eff != tr
        steps[:R] = np.where(real, self.pending[s_eff], -1)
        base[:R] = np.where(real, self.base_host[s_eff], -2)
        vs[s_eff] = s_eff
        self.any_commit = bool((steps[:R] >= 0).any())
        self._upload(host)
        rs, st, ln = s_eff[real], starts[real], lens[real]
        self.pending[rs] = np.where(ln == 1, 0, PENDING_UNKNOWN)
        self.base_host[rs] = st - 1
        for s in np.asarray(prompt_slots, dtype=np.int64).reshape(-1):
            if 0 <= s < tr:
                self.pending[s] = -1

    def note_accepted(self, slots, accepted) -> int:
        """Record each verified slot's accepted count (``1 + accepted drafts``, as the serve
        loop's ``accepted_counts``). Rows that did not verify this way are ignored."""
        n = 0
        for s, a in zip(np.asarray(slots, dtype=np.int64).reshape(-1),
                        np.asarray(accepted, dtype=np.int64).reshape(-1)):
            if not 0 <= s < self.trash or self.pending[s] != PENDING_UNKNOWN:
                continue
            if not 1 <= a <= self.T:
                raise ValueError(f"Qwen3.5/3.6 flat verify: slot {int(s)} accepted {int(a)} "
                                 f"tokens, outside [1, {self.T}]")
            self.pending[s] = a - 1
            n += 1
        return n

    def undo_step(self) -> None:
        """An out-of-memory step: give back the folds and verifies `set_step` took."""
        if self._undo is not None:
            self.pending, self.base_host = self._undo
            self._undo = None


def flat_commit_rows(store: "LinearStateStore", li: int, req, steps, base) -> None:
    """Fold the pending verify positions of the slots ``req`` into layer ``li``'s state: the
    recurrent state by `replay_verify_tuples`, the conv window as the last ``kernel`` columns of
    the old window followed by the accepted conv inputs, and ``applied``. A slot is folded only
    where ``steps >= 0`` and ``applied == base``. Device ops only, no host read, so a CUDA graph
    captures it. Pad entries name the trash slot with ``steps = -1``."""
    from tnd.kernels.gdn.verify_tuples import replay_verify_tuples
    fv = store.flat
    conv, applied = store.conv[li], store.applied[li]
    old_app = applied.index_select(0, req)
    live = (steps >= 0) & (old_app.to(torch.int64) == base)
    st = torch.where(live, steps, torch.full_like(steps, -1))
    replay_verify_tuples(store.ssm[li], fv.u[li], fv.k[li], fv.g[li], req, req, st)
    kw = conv.shape[-1]
    old = conv.index_select(0, req)                                       # [R, C, Kw]
    ins = fv.conv_in[li].index_select(0, req).transpose(1, 2)            # [R, C, T]
    ext = torch.cat([old, ins], dim=-1)
    off = torch.where(live, steps + 1, torch.zeros_like(steps))
    idx = (off[:, None] + torch.arange(kw, device=off.device)[None, :])[:, None, :]
    conv.index_copy_(0, req, ext.gather(2, idx.expand(-1, ext.shape[1], -1)))
    applied.index_copy_(0, req, torch.where(live, base + steps + 1,
                                            old_app.to(torch.int64)).to(applied.dtype))


class LinearStateStore:
    """Per-request state of every linear-attention layer, plus the slot each request owns.

    ``conv``: ``[layers, slots + 1, conv_dim, kernel]`` in the model dtype: the last
    ``kernel`` conv inputs, the newest last.
    ``ssm``: ``[layers, slots + 1, value_heads, key_dim, value_dim]`` fp32.
    ``applied``: ``[layers, slots + 1]`` int32, the last position each layer folded into the
    slot's state (-1: none).
    Row ``slots`` is the trash row: a dead row of a padded CUDA-graph bucket writes there.

    A step that runs out of memory part-way is run again by the serve loop
    (`SchedulerCore::undo_failed_rows`): a row with output tokens stays running and recomputes
    the same positions; a row still in its prompt goes back to the queue. The linear layers
    that ran before the failure have already written their state, so the retry must not fold
    the same tokens in twice. Two mechanisms, chosen by row kind:

    * **Decode rows** (one token at position ``p``): each layer writes its conv window, its
      recurrent state and ``applied = p`` after its last allocation, so a failure leaves a
      layer either untouched or fully advanced. On the retry, a layer whose ``applied`` is
      already ``p`` keeps the stored state (its gate decay and write strength are set to 0:
      ``S * exp(0) + k (0 * ...)`` is ``S`` exactly) and reads its output from it; the conv
      keeps ``kernel`` inputs, so the stored window is the window of ``p``. No copy, no
      allocation beyond the step's own, and the same ops in and out of a CUDA graph (a graph
      replay allocates nothing and cannot run out of memory).
    * **Prompt rows that continue a state** (first position > 0: a later chunk): their slots
      are copied before the step's first forward (`save`; eager steps only, which already
      wait for the device) and copied back by `restore` on the failure path. A prompt row
      from position 0 needs nothing: it reads a zero state, so a rerun starts over.

    `begin_step` (the runner calls the model's `begin_served_step` first thing in every served step, before anything that
    can run out of memory) and `bind` end the previous step's saved copies, so a failure
    early in the next step cannot roll back a step that succeeded.

    ``owner[s]`` is the first KV block of the request that holds slot ``s`` (-1: none). The
    host keeps the authoritative copy (``owner_host``); `bind` changes it and copies it to the
    device only when it changed. Two slots never name the same block: binding a block to a
    slot clears it from any other slot, because a finished request's block can be the next
    request's block.

    **The key block is the block that holds the row's last token in the step**
    (``block_table[row, (start + len - 1) // block_size]``), not the row's first block. A
    prefix-cache hit shares the first blocks of the prompt with every live request that has
    the same prefix, so a first-block key gave two live requests one slot: both read and
    wrote it, and a checkpoint saved from it held a mix of the two (P3 fault, H100 screen
    2026-12-11: 0 of 12 hit outputs equal after a concurrent sweep). The block a row writes
    into is never shared: a hit covers whole blocks before the row's first position, and the
    blocks after it are the request's own. A decode row keeps its key for ``block_size``
    steps, so a decode-only step copies ``owner`` once per block crossed, not every step.
    ``key_collisions`` counts binds with positions where two rows gave the same key. A served
    step never adds one; the start-up probe and pricing batches, which put several rows on one
    block, can."""

    def __init__(self, *, layers: int, slots: int, conv_dim: int, conv_k: int,
                 value_heads: int, key_dim: int, value_dim: int, conv_dtype, device,
                 block_size: int):
        if int(block_size) <= 0:
            raise ValueError(f"LinearStateStore: block_size must be > 0, got {block_size!r}")
        self.block_size = int(block_size)
        self.key_collisions = 0
        self.slots = int(slots)
        self.trash = int(slots)
        n = self.slots + 1
        self.conv = torch.zeros(layers, n, conv_dim, conv_k, dtype=conv_dtype, device=device)
        # The recurrent state is in the model dtype too, as in vLLM 0.33.0
        # (`MambaStateDtypeCalculator`, `--mamba-ssm-cache-dtype auto`): bf16 when served. The
        # kernels compute in fp32 and round once, when they store. Against fp32 this halves the
        # bytes `fused_gdn_decode` moves for every row of every step: 155.2 -> 78.0 us a layer at
        # 64 rows, 431.7 -> 199.8 us at 186 (1x H100, `benchmarks/bench_gdn_state_dtype.py`,
        # 2026-12-23).
        self.ssm = torch.zeros(layers, n, value_heads, key_dim, value_dim,
                               dtype=conv_dtype, device=device)
        self.applied = torch.full((layers, n), -1, dtype=torch.int32, device=device)
        self.owner_host = np.full(self.slots, -1, dtype=np.int64)
        self.owner = torch.full((self.slots,), -1, dtype=torch.int64, device=device)
        self.binds_copied = 0
        # slot -> (conv, ssm, applied) as they were before this step (`save`, `restore`)
        self._saved: dict = {}
        # The same, saved by a device index tensor (`save` with a tensor: the host-rows path of
        # `StepRows`, which never reads a slot back to the host): [(idx, conv, ssm, applied)].
        self._saved_rows: list = []
        # True from `begin_step` (a served step started) until `bind`. `StepRows` on the
        # host-rows path raises while it is set: the runner skipped this step's bind, and the
        # rows would read the last step's owners. Starts False: warm-up, probe and capture
        # forwards never call `begin_step`.
        self.unbound = False
        # slot (int) -> _VerifySlotSnapshot for speculative verify rollback.
        self._verify_snapshots: dict[int, _VerifySlotSnapshot] = {}
        # Host row slots from the latest bind() call, so verify snapshots avoid a D2H read.
        self._bound_row_slots: list[int] | None = None
        # `FlatVerify` while flattened speculative verify is on (`enable_flat_spec_verify`).
        self.flat: FlatVerify | None = None

    def memory_bytes(self) -> int:
        own = sum(t.numel() * t.element_size() for t in (self.conv, self.ssm, self.applied))
        return own + (self.flat.memory_bytes() if self.flat is not None else 0)

    def flat_settle(self, slot: int) -> None:
        """Before ``slot``'s state is read outside a forward (a checkpoint save): fold its
        pending verify positions into every layer now. Eager, a few launches per layer."""
        fv = self.flat
        s = int(slot)
        if fv is None or not 0 <= s < self.trash or fv.pending[s] == -1:
            return
        if fv.pending[s] == PENDING_UNKNOWN:
            raise RuntimeError(f"Qwen3.5/3.6 flat verify: slot {s} is read while its accepted "
                               "count is unknown")
        dev = self.ssm.device
        req = torch.tensor([s], dtype=torch.int64, device=dev)
        steps = torch.tensor([int(fv.pending[s])], dtype=torch.int64, device=dev)
        base = torch.tensor([int(fv.base_host[s])], dtype=torch.int64, device=dev)
        for li in range(self.conv.shape[0]):
            flat_commit_rows(self, li, req, steps, base)
        fv.pending[s] = -1

    def flat_drop(self, slot: int) -> None:
        """``slot``'s state is replaced (a checkpoint restore): its pending fold is void."""
        if self.flat is not None and 0 <= int(slot) < self.trash:
            self.flat.pending[int(slot)] = -1

    def save(self, slots) -> None:
        """Copy the state of ``slots`` as it is before this step.

        ``slots`` host ints: once per slot per step, so a second forward of the same step (the
        split route's other half, or a timing repeat) keeps the first copy.

        ``slots`` a device index tensor (`StepRows` on the host-rows path): one gather, no
        device read, once per step. Only a prompt forward saves (decode rows never need it,
        see `recover_after_oom`), and a step has one prompt forward, so the second save of a
        step is a repeat of the first and keeps the first copy. Dead rows name the trash slot;
        saving and restoring it is harmless."""
        if isinstance(slots, torch.Tensor):
            if slots.numel() == 0 or self._saved_rows:
                return
            idx = slots.to(torch.int64)
            self._saved_rows.append((idx, self.conv.index_select(1, idx),
                                     self.ssm.index_select(1, idx),
                                     self.applied.index_select(1, idx)))
            return
        for s in slots:
            s = int(s)
            if s == self.trash or s in self._saved:
                continue
            self._saved[s] = (self.conv[:, s].clone(), self.ssm[:, s].clone(),
                              self.applied[:, s].clone())

    def begin_step(self) -> None:
        """A new step starts: the previous step succeeded, so its saved copies go. The step
        must `bind` before its forward (`unbound`).

        Refuses loudly if unconsumed speculative verify snapshots remain from the previous
        step so rejected draft tokens can never stay silently baked into GDN state."""
        if self._verify_snapshots:
            pending = tuple(sorted(self._verify_snapshots))
            raise RuntimeError(
                f"LinearStateStore.begin_step: unconsumed speculative verify snapshot(s) "
                f"remain for slot(s) {pending}; caller must call rollback_spec_verify "
                f"(or clear_verify_snapshots) before starting the next step"
            )
        self._saved = {}
        self._saved_rows = []
        self._bound_row_slots = None
        self.unbound = True

    def begin_verify_snapshot(self, slot: int, num_tokens: int) -> None:
        """Capture the pre-draft GDN state for ``slot`` and allocate per-position snapshot slots.

        Index ``0`` holds the untouched pre-draft state (position ``c - 1``); each linear layer
        records post-token states at indices ``1 .. num_tokens`` during the verify forward.
        """
        s = int(slot)
        L = int(num_tokens)
        if s < 0 or s == self.trash:
            return
        if s >= self.slots:
            raise ValueError(
                f"LinearStateStore.begin_verify_snapshot: slot {s} outside [0, {self.slots})"
            )
        if L < 1:
            raise ValueError(
                f"LinearStateStore.begin_verify_snapshot: num_tokens must be >= 1, got {L}"
            )
        layers = int(self.conv.shape[0])
        conv_dim, conv_k = int(self.conv.shape[2]), int(self.conv.shape[3])
        vh, kd, vd = int(self.ssm.shape[2]), int(self.ssm.shape[3]), int(self.ssm.shape[4])
        dev = self.ssm.device
        conv = torch.empty((layers, L + 1, conv_dim, conv_k), dtype=self.conv.dtype, device=dev)
        ssm = torch.empty((layers, L + 1, vh, kd, vd), dtype=self.ssm.dtype, device=dev)
        applied = torch.full((layers, L + 1), -1, dtype=self.applied.dtype, device=dev)
        conv[:, 0].copy_(self.conv[:, s])
        ssm[:, 0].copy_(self.ssm[:, s])
        applied[:, 0].copy_(self.applied[:, s])
        self._verify_snapshots[s] = _VerifySlotSnapshot(
            conv=conv, ssm=ssm, applied=applied, num_tokens=L,
        )

    def record_verify_state(self, layer_idx: int, slot: int, step_idx: int,
                            conv: torch.Tensor, ssm: torch.Tensor,
                            applied_pos: torch.Tensor) -> None:
        """Record one linear layer's post-token state at verify offset ``step_idx`` (1-based)."""
        snap = self._verify_snapshots.get(int(slot))
        if snap is None:
            return
        snap.conv[layer_idx, step_idx].copy_(conv)
        snap.ssm[layer_idx, step_idx].copy_(ssm)
        snap.applied[layer_idx, step_idx].copy_(applied_pos)

    def has_verify_snapshot(self, slot: int) -> bool:
        return int(slot) in self._verify_snapshots

    def verify_snapshot_slots(self) -> tuple[int, ...]:
        return tuple(sorted(self._verify_snapshots))

    def clear_verify_snapshots(self) -> None:
        self._verify_snapshots = {}

    def rollback_verify(self, slot: int, accepted_count: int = 0, *,
                        keep_snapshot: bool = False) -> bool:
        """Restore ``slot``'s GDN state to exact post-``accepted_count`` verify state.

        ``accepted_count == 0`` restores the pre-draft state before verify token 0 (``c - 1``).
        ``1 <= accepted_count <= num_tokens`` restores the exact state after committing the
        first ``accepted_count`` tokens of the verify window (dropping rejected drafts).
        """
        s = int(slot)
        a = int(accepted_count)
        snap = self._verify_snapshots.get(s)
        if snap is None:
            raise KeyError(
                f"LinearStateStore.rollback_verify: slot {s} has no speculative verify snapshot"
            )
        if a < 0 or a > snap.num_tokens:
            raise ValueError(
                f"LinearStateStore.rollback_verify: accepted_count={a} outside "
                f"[0, {snap.num_tokens}] for slot {s}"
            )
        self.conv[:, s].copy_(snap.conv[:, a])
        self.ssm[:, s].copy_(snap.ssm[:, a])
        self.applied[:, s].copy_(snap.applied[:, a])
        if not keep_snapshot:
            del self._verify_snapshots[s]
        return True

    def restore(self) -> int:
        """Put back every slot `save` copied this step and any pending speculative verify
        snapshots; returns how many slots were restored. Failure path only. Waits for the
        device first: the failed step's kernels (on either stream of a split step) must not
        write after the copy."""
        if not self._saved and not self._saved_rows and not self._verify_snapshots:
            self._verify_snapshots = {}
            return 0
        if self.ssm.is_cuda:
            torch.cuda.synchronize(self.ssm.device)
        n = 0
        for s, snap in self._verify_snapshots.items():
            self.conv[:, s].copy_(snap.conv[:, 0])
            self.ssm[:, s].copy_(snap.ssm[:, 0])
            self.applied[:, s].copy_(snap.applied[:, 0])
            if s not in self._saved:
                n += 1
        for s, (conv, ssm, applied) in self._saved.items():
            self.conv[:, s].copy_(conv)
            self.ssm[:, s].copy_(ssm)
            self.applied[:, s].copy_(applied)
        n += len(self._saved)
        for idx, conv, ssm, applied in reversed(self._saved_rows):
            self.conv.index_copy_(1, idx, conv)
            self.ssm.index_copy_(1, idx, ssm)
            self.applied.index_copy_(1, idx, applied)
            n += int(idx.numel())
        self._saved = {}
        self._saved_rows = []
        self._verify_snapshots = {}
        return n

    def key_columns(self, last_positions, width: int):
        """The block-table column of each row's key block: the block of its last token this
        step (`bind` on the host, `StepRows` on the device: the two must agree)."""
        return (last_positions // self.block_size).clip(0, int(width) - 1)

    def bind(self, block_table, req_slots, starts=None, lens=None, owner=None) -> None:
        """Record ``owner[req_slots[i]]`` = row ``i``'s key block (the block of its last token
        this step: ``starts[i] + lens[i] - 1``) for every row with a slot (-1 is a pad row).
        Host arrays, before the step's forward or graph replay. Without ``starts`` (the
        start-up probe and pricing batches) the key is the first block. A new step starts
        here, so the previous step's saved copies are dropped.

        ``owner`` is the engine's finished table for this step (``batch["slot_owner"]``,
        int32 per engine slot, `BatchAssembler::place_slot_owner`, same rule). With it, the
        table is taken as is and only compared and copied here; ``key_collisions`` is not
        counted. The comparison is against this store's own last table, not a flag from the
        engine: a batch the runner never binds (warm-up, probe, a dropped assemble) would
        make an engine-side "changed" flag wrong."""
        if self._verify_snapshots:
            pending = tuple(sorted(self._verify_snapshots))
            raise RuntimeError(
                f"LinearStateStore.bind: unconsumed speculative verify snapshot(s) "
                f"remain for slot(s) {pending}; caller must call rollback_spec_verify "
                f"(or clear_verify_snapshots) before binding the next step"
            )
        self._saved = {}
        self._saved_rows = []
        self._bound_row_slots = [int(s) for s in np.asarray(req_slots).reshape(-1)]
        self.unbound = False
        slots = np.asarray(req_slots).astype(np.int64).reshape(-1)
        rows = np.nonzero(slots >= 0)[0]
        if rows.size == 0:
            return
        slots = slots[rows]
        if int(slots.max()) >= self.slots:
            raise ValueError(
                f"Qwen3.5-MoE linear state: request slot {int(slots.max())} is outside the "
                f"{self.slots} slots allocated at start; the engine's max_num_seqs must not "
                f"exceed the runner's max batch size")
        if owner is not None:
            table = np.asarray(owner).reshape(-1)
            if table.size > self.slots:
                raise ValueError(
                    f"Qwen3.5-MoE linear state: the engine's slot owner table has {table.size} "
                    f"slots, more than the {self.slots} allocated at start")
            new = np.full(self.slots, -1, dtype=np.int64)
            new[:table.size] = table
            self._take_owner(new)
            return
        bt = np.asarray(block_table)
        if starts is None:
            cols = np.zeros(rows.size, dtype=np.int64)
        else:
            st = np.asarray(starts).astype(np.int64).reshape(-1)[rows]
            ln = (np.ones_like(st) if lens is None
                  else np.maximum(np.asarray(lens).astype(np.int64).reshape(-1)[rows], 1))
            cols = self.key_columns(st + ln - 1, bt.shape[1])
        first = bt[rows, cols].astype(np.int64)
        if starts is not None and np.unique(first).size != first.size:
            self.key_collisions += 1
        owner = self.owner_host
        # Clear every other slot that names one of these blocks, then bind. Not skipped when
        # this step's own slots already hold their blocks: the start-up probe and pricing
        # batches bind many slots to block 0, and a request that later gets block 0 on one of
        # them must not leave the others naming it too (the row would resolve to the lowest).
        new = owner.copy()
        new[np.isin(new, first)] = -1
        new[slots] = first
        self._take_owner(new)

    def _take_owner(self, new) -> None:
        """Make ``new`` (int64, one entry per slot, owned by the caller) the owner table and
        copy it to the device, unless it equals the current one."""
        if np.array_equal(new, self.owner_host):
            return
        self.owner_host = new
        host = torch.from_numpy(new.copy())
        if self.owner.is_cuda:
            host = host.pin_memory()
        self.owner.copy_(host, non_blocking=True)
        self.binds_copied += 1


# ----------------------------------------------------------------------------- checkpoint switch

#: The one line that turns Qwen3.5/3.6 state checkpoints (and with them prefix caching) on by
#: default. On since 2026-12-15: with it off (1x H200, build cf22512) cached
#: 0 % of prompt tokens against vLLM's 84 % at c32/c64, and the zero-flag
#: GPU screen (PLAN.md G6) can only measure prefix caching when it is the default. That screen's
#: logprobs probe is the gate: `logits identical with and without a prefix-cache hit`
#: (PLAN.md step 6). It is UNMEASURED until that screen runs. ``TND_QWEN36_STATE_CHECKPOINTS=0``
#: or ``=1`` overrides it for one run.
STATE_CHECKPOINTS_DEFAULT_ON = True
STATE_CHECKPOINTS_ENV = "TND_QWEN36_STATE_CHECKPOINTS"

#: Checkpoint planes per request slot. UNMEASURED. It sizes the plane pool only where no device
#: memory can be read (a CPU run: `derive_state_checkpoint_planes` with ``free_bytes`` None);
#: with a GPU the plane count comes from the memory left and `CHECKPOINT_SESSION_TOKENS`.
CHECKPOINT_PLANES_PER_SLOT = 2
#: Prompt tokens of one agent session: the length at which the plane rule sizes a session's KV
#: beside its one checkpoint plane. 21,654 is the p50 prompt of the first of the four
#: agent-session cells of (a pilot run: 1x H200, Qwen3.6-35B-A3B BF16, build
#: b96b61b, 2026-12-16; the four cells give 21,366 to 22,858). Every other workload is
#: UNMEASURED. Plan step W5.7 (one shared pool for KV blocks and planes) replaces this rule.
CHECKPOINT_SESSION_TOKENS = 21_654
#: Planes added on top of the sessions the pool holds: the prompt rows one step writes. No
#: auto-config value gives the prompt rows a step can carry (`max_prefill_seqs` is 0, no cap, on
#: this model), so it is one row. UNMEASURED.
CHECKPOINT_STEP_PROMPT_PLANES = 1


#: Draft tokens a row carries when the model being loaded serves flattened speculative verify
#: (`flat_verify_load`); 0 off. Read once by `allocate_request_state`.
_FLAT_VERIFY_LOAD = [0]


class flat_verify_load:
    """``with flat_verify_load(K): <load the model>``: `allocate_request_state` of a model loaded
    inside allocates the flat-verify buffers for K drafts a row (`enable_flat_spec_verify`). The
    runner wraps its model load in it; the state store is allocated inside that load."""

    def __init__(self, spec_tokens: int):
        self.k = max(0, int(spec_tokens or 0))

    def __enter__(self):
        self._prev = _FLAT_VERIFY_LOAD[0]
        _FLAT_VERIFY_LOAD[0] = self.k
        return self

    def __exit__(self, *exc):
        _FLAT_VERIFY_LOAD[0] = self._prev
        return False


def flat_verify_bytes_per_request(config, spec_tokens: int, conv_dtype_bytes: int = 2) -> int:
    """Bytes one request slot holds in the flat-verify tuple buffers (`FlatVerify`) for
    ``spec_tokens`` drafts a row: per linear layer and position ``u`` (fp32 ``[Hv, Dv]``), ``k``
    (fp32 ``[Hv, Dk]``), ``g`` (fp32 ``[Hv]``) and the conv input (``conv_dim`` in the model
    dtype). Qwen3.6-35B-A3B at K=3 (32 value heads, 128-dim heads, conv_dim 8,192, bf16):
    30 x 4 x (16,384 + 16,384 + 128 + 16,384) = 5,913,600 B."""
    if int(spec_tokens or 0) <= 0:
        return 0
    T = int(spec_tokens) + 1
    hv = int(config.linear_num_value_heads)
    per = (hv * int(config.linear_value_head_dim) * 4 + hv * int(config.linear_key_head_dim) * 4
           + hv * 4 + _conv_dim(config) * int(conv_dtype_bytes))
    return layer_kinds(config).count(LINEAR) * T * per


def state_checkpoints_requested(env=None) -> bool:
    """Whether this run keeps state checkpoints: `STATE_CHECKPOINTS_ENV`, else
    `STATE_CHECKPOINTS_DEFAULT_ON`. Off: nothing is allocated, `kv_cache_spec` is the
    plain hybrid spec and prefix caching stays refused."""
    raw = (os.environ if env is None else env).get(STATE_CHECKPOINTS_ENV)
    if raw is None or raw == "":
        return STATE_CHECKPOINTS_DEFAULT_ON
    return raw.strip().lower() not in ("0", "false", "off", "no")


def derive_state_checkpoint_planes(slots: int, plane_bytes: int, free_bytes: int | None,
                                   kv_bytes_per_token: int) -> tuple[int, str]:
    """The number of checkpoint planes C++ and the model both get, and the rule that chose it.

    A cached session holds its prompt's KV blocks and one plane (its state at the end of the
    prompt). ``free_bytes`` is what is left for KV and planes after the weights and the slot
    state, so the planes are the sessions that fit, plus the prompt rows a step writes::

        planes = min(floor(free / (CHECKPOINT_SESSION_TOKENS x kv_bytes_per_token + plane_bytes))
                     + CHECKPOINT_STEP_PROMPT_PLANES, floor(free / plane_bytes))

    The second term is the planes that fit at all. ``free_bytes`` is read before the pool's
    headroom is taken out, so the count is high by that headroom over one session's bytes (about
    5 planes on a 1x H200: 2.33 GiB over 484 MiB). ``free_bytes`` None (a CPU run, no memory to
    read) gives ``CHECKPOINT_PLANES_PER_SLOT x slots``. 0 means no plane fits."""
    if int(plane_bytes) <= 0:
        raise ValueError(f"derive_state_checkpoint_planes: plane_bytes must be > 0, got {plane_bytes!r}")
    if int(kv_bytes_per_token) <= 0:
        raise ValueError("derive_state_checkpoint_planes: kv_bytes_per_token must be > 0, got "
                         f"{kv_bytes_per_token!r}")
    if free_bytes is None:
        by_slots = CHECKPOINT_PLANES_PER_SLOT * int(slots)
        return by_slots, (f"{CHECKPOINT_PLANES_PER_SLOT} per request slot x {int(slots)} slots "
                          "(no device memory to read; the factor is UNMEASURED)")
    free = max(0, int(free_bytes))
    session = CHECKPOINT_SESSION_TOKENS * int(kv_bytes_per_token) + int(plane_bytes)
    sessions = free // session
    fit = free // int(plane_bytes)
    n = max(0, min(sessions + CHECKPOINT_STEP_PROMPT_PLANES, fit))
    return n, (f"min({sessions} sessions + {CHECKPOINT_STEP_PROMPT_PLANES} prompt row a step "
               f"writes, {fit} planes that fit): {free / 2**30:.2f} GiB free / "
               f"({CHECKPOINT_SESSION_TOKENS} tokens x {int(kv_bytes_per_token)} B of KV + "
               f"{int(plane_bytes) / 2**20:.1f} MiB a plane = {session / 2**20:.1f} MiB a "
               f"session); {CHECKPOINT_SESSION_TOKENS} tokens is the p50 prompt of the "
               "agent-session cells of the 2026-12-16 run (1x H200), other "
               "workloads are UNMEASURED, and the prompt-row term is UNMEASURED (no "
               "prompt-rows-per-step value exists); a planned shared pool replaces "
               "this rule")


class StateCheckpointPlanes:
    """The bytes of the state checkpoint planes (plan 2026-12-10 P2).

    C++ (`BlockManager::checkpoint_block` / `restore_checkpoint` / `release_checkpoint`)
    decides which plane belongs to which KV block; this class holds the planes and copies one
    request's linear state in and out of them. A plane is one request slot's state after the
    last token of a hash-aligned block, for every linear layer:

    * ``conv``: ``[layers, planes, conv_dim, kernel - 1]``, the last ``kernel - 1`` conv inputs
      (the lane `tnd.kv_spec.linear_state_checkpoint_lanes` prices). `LinearStateStore.conv`
      keeps one more column, the oldest; the conv never reads it, so a restore zeroes it.
    * ``ssm``: ``[layers, planes, value_heads, key_dim, value_dim]`` in ``ssm_dtype``
      (`state_plane_dtype`, bf16). `LinearStateStore.ssm` is in the model dtype: bf16 when
      served, so both copies are exact; `copy_out` rounds the state of an fp32 model.

    ``tokens[p]`` is the token count plane ``p`` was saved at (-1: none, or a copy that did
    not finish). `restore` accepts a plane only at the count it was saved for, so a plane that
    C++ handed to another block, and whose copy never ran, reads as a miss and never as state.
    The KV host tier copies ``conv`` and ``ssm`` to host RAM and back with each plane, and
    carries ``tokens[p]`` with it: it writes the tag at the spill and puts it back at the
    restore (`TndQwen3XMoeForCausalLM.host_tier_tags`), so a restored plane reads as the
    position its host copy was saved at.
    The copies are device tensor copies on the current stream, the stream of the forward; the
    host reads one ``applied`` row per `save` unless the caller passes ``check_applied=False``."""

    def __init__(self, store: LinearStateStore, num_planes: int, *, ssm_dtype: torch.dtype):
        if int(num_planes) <= 0:
            raise ValueError(f"StateCheckpointPlanes: num_planes must be > 0, got {num_planes!r}")
        layers, _slots, conv_dim, conv_k = store.conv.shape
        self.num_planes = int(num_planes)
        # One row past the planes C++ knows: a prompt graph writes every row's edge state
        # (`_save_edges_graph`), and a row that saves nothing writes this one. `conv` and `ssm`
        # leave it out, so the host tier, the plane count and `memory_bytes` never see it. The
        # KV pool is sized from the memory still free after this allocation, which includes it.
        self.trash = self.num_planes
        self.conv_rows = torch.zeros(layers, self.num_planes + 1, conv_dim, conv_k - 1,
                                     dtype=store.conv.dtype, device=store.conv.device)
        self.ssm_rows = torch.zeros(layers, self.num_planes + 1, *store.ssm.shape[2:],
                                    dtype=ssm_dtype, device=store.ssm.device)
        self.conv = self.conv_rows[:, :self.num_planes]
        self.ssm = self.ssm_rows[:, :self.num_planes]
        self.tokens = np.full(self.num_planes, -1, dtype=np.int64)
        self.saved = self.restored = self.misses = 0

    @property
    def bytes_per_plane(self) -> int:
        return (self.conv[:, 0].numel() * self.conv.element_size()
                + self.ssm[:, 0].numel() * self.ssm.element_size())

    def memory_bytes(self) -> int:
        return self.bytes_per_plane * self.num_planes

    def save(self, store: LinearStateStore, engine, req_idx: int, slot: int, num_tokens: int,
             turn_end: bool = False, check_applied: bool = True) -> int:
        """Checkpoint request ``req_idx``'s state, held in ``slot``, at ``num_tokens`` tokens.
        Returns the plane id, or -1 (nothing attached, nothing copied) when the slot is out of
        range, a linear layer's state is not exactly at ``num_tokens`` (``applied`` is not
        ``num_tokens - 1``: the request is past the boundary, or has not reached it), or C++
        refuses (checkpoints off, an unhashed block, no plane free).

        ``check_applied=False`` skips the ``applied`` read, the one host sync of a save.

        Not on the served step path: there the scheduler attaches the plane and the step hook
        copies with `copy_out` (`copy_state_checkpoints_for_batch`). This call and `restore`
        are the direct engine-calling API (tests, tools)."""
        slot, num_tokens = int(slot), int(num_tokens)
        if not 0 <= slot < store.slots or num_tokens <= 0:
            self.misses += 1
            return -1
        if check_applied:
            applied = store.applied[:, slot]
            if int(applied.min()) != num_tokens - 1 or int(applied.max()) != num_tokens - 1:
                self.misses += 1
                return -1
        plane = int(engine.checkpoint_block(int(req_idx), num_tokens, bool(turn_end)))
        if plane < 0:
            self.misses += 1
            return -1
        if plane >= self.num_planes:
            raise RuntimeError(
                f"Qwen3.5-MoE state checkpoint: C++ named plane {plane} but {self.num_planes} "
                "planes are allocated; enable_state_checkpoints and allocate_state_checkpoints "
                "must get the same count")
        self.copy_out(store, plane, slot, num_tokens)
        return plane

    def copy_out(self, store: LinearStateStore, plane: int, slot: int, num_tokens: int) -> None:
        """Copy ``slot`` into plane ``plane`` and mark it saved at ``num_tokens``. C++ chose
        the plane (`checkpoint_block`, in `SchedulerCore::hand_restore_planes_`, which
        `schedule_impl_` runs before it takes the host copy lists; the batch carries it as
        ``ckpt_save_plane``); the caller knows the slot holds the state after exactly
        ``num_tokens`` tokens. A plane id out of range raises: C++ and this class disagree on
        the plane count.

        With the KV host tier on, the runner copies the step's spills before this call
        (`GenerationModelRunner._step_copies`). A plane that C++ took from an older block
        is then spilled with its old bytes and its old ``tokens`` tag, and only after that
        overwritten here."""
        plane, slot = int(plane), int(slot)
        if not 0 <= plane < self.num_planes:
            raise RuntimeError(
                f"Qwen3.5-MoE state checkpoint: C++ named plane {plane} but {self.num_planes} "
                "planes are allocated; enable_state_checkpoints and allocate_state_checkpoints "
                "must get the same count")
        self.tokens[plane] = -1                # a copy that fails leaves the plane unreadable
        self.conv[:, plane].copy_(store.conv[:, slot, :, 1:])
        self.ssm[:, plane].copy_(store.ssm[:, slot])   # exact for a bf16 model
        self.tokens[plane] = int(num_tokens)
        self.saved += 1

    def restore(self, store: LinearStateStore, engine, req_idx: int, slot: int,
                num_tokens: int) -> bool:
        """Copy the checkpoint at ``num_tokens`` into ``slot``, then give back C++'s hold
        (`release_checkpoint`). Returns False and leaves the slot untouched on a miss: the slot
        is out of range, C++ has no plane for the block, or the plane was not saved at this
        token count. The slot's ``applied`` becomes ``num_tokens - 1``, so the next prompt
        chunk continues from the restored state."""
        slot, num_tokens = int(slot), int(num_tokens)
        if not 0 <= slot < store.slots or num_tokens <= 0:
            self.misses += 1
            return False
        plane = int(engine.restore_checkpoint(int(req_idx), num_tokens))
        if plane < 0:
            self.misses += 1
            return False
        try:
            return self.copy_in(store, plane, slot, num_tokens)
        finally:
            engine.release_checkpoint(int(req_idx), num_tokens)

    def copy_in(self, store: LinearStateStore, plane: int, slot: int, num_tokens: int) -> bool:
        """Copy plane ``plane`` into ``slot`` when it was saved at ``num_tokens``; the caller
        holds the plane (C++ `restore_checkpoint`, at admission when the batch carries
        ``ckpt_restore_plane``). False, slot untouched, when the plane is out of range or holds
        another token count. The slot's ``applied`` becomes ``num_tokens - 1``."""
        plane, slot, num_tokens = int(plane), int(slot), int(num_tokens)
        if (not 0 <= plane < self.num_planes or not 0 <= slot < store.slots
                or num_tokens <= 0 or self.tokens[plane] != num_tokens):
            self.misses += 1
            return False
        store.conv[:, slot, :, 1:].copy_(self.conv[:, plane])
        store.conv[:, slot, :, 0].zero_()
        store.ssm[:, slot].copy_(self.ssm[:, plane])   # exact
        store.applied[:, slot].fill_(num_tokens - 1)
        self.restored += 1
        return True


class EdgeSave(NamedTuple):
    """One state save inside a prompt row (``ckpt_edge_plane``, ``ckpt_edge_tokens``): the
    state after the row's first ``tokens`` tokens goes into plane ``plane`` while the row runs.
    ``from_end`` is the row's place counted from the step's last row (1: the last), which is
    the same in the whole step and in its prompt half. ``start`` and ``length`` are the row's
    first position and token count; a forward takes the save only for a row that matches."""

    from_end: int
    plane: int
    tokens: int
    start: int
    length: int


class StepRows:
    """One forward's per-row facts every linear layer reads, computed once per step.

    Rows are the batch's requests, decodes first. ``read`` is each row's slot (the trash row
    when the row's key block has no owner), ``write`` the same with dead rows sent to the
    trash row (a dead row is a CUDA-graph pad row: ``slot_mapping < 0``), ``fresh`` is 1.0
    where the row continues a state (first position > 0) and 0.0 where it starts one.
    ``start_pos`` is each row's first position, ``end_pos`` each prefill row's last (what the
    layers record in ``LinearStateStore.applied``). ``prefill_bounds`` (host) are the token
    ranges of the prefill rows. ``continuing`` are the write slots of the prefill rows that
    continue a state, the slots the model saves before the step (`LinearStateStore.save`).

    Two paths compute the same values.

    - Host rows (``host_rows``, the runner's numpy ``(query_start_loc, positions)`` of this
      forward's batch, `GenerationModelRunner._hand_host_inputs`, `takes_host_rows`): the row
      ranges and positions come from the host. The step reads nothing back from the device.
      The positions it needs on the device go up in one non-blocking copy, and
      ``continuing`` is a device index tensor. The binding check is host-side
      (`LinearStateStore.unbound`).
    - No host rows (a warm-up, probe or capture forward, a test, a model call outside the
      runner): a decode-only step reads nothing back either, so the decode CUDA graph can
      capture it. A step with prompt rows reads ``query_start_loc``, the binding check and
      ``continuing`` back from the device. Before H5 ( lane G) the served path also
      took this path: four device reads per step with a prompt row, each of which waits for
      every kernel queued before it.

    The key-block lookup (``read``) stays on the device on both paths: the decode graph
    replays it with each step's owner table.

    A third path serves the prompt CUDA graph (`PrefillCUDAGraphRunner`, ``graph_rows``, plan
    W2.5). The forward has no decode rows and a fixed number of prompt rows ``n``: the real
    rows first, then zero-length filler rows, then one pad row that holds the bucket's unused
    tokens (``slot_mapping = -1``). ``query_start_loc[:n + 1]`` gives the row bounds on the
    device and ends at the bucket. Everything here is computed on the device from it, so one
    replay serves any split of the bucket's tokens into up to ``n - 1`` real rows, and a real
    row can continue a state (a later chunk, or a prefix-cache hit). Filler and pad rows are
    dead: they write to the trash row. ``prefill_bounds`` is ``None`` (the host does not know
    the bounds); ``qsl`` holds them on the device. ``continuing`` is empty: the runner saves
    the continuing rows before the replay (`TndQwen3XMoeForCausalLM.before_prompt_graph`)."""

    def __init__(self, store: LinearStateStore, positions, slot_mapping, block_table,
                 query_start_loc, num_decodes: int, num_prefills: int, host_rows=None,
                 graph_rows: bool = False, verify_prefill_mask=None,
                 verify_prefill_slots=None):
        nd, npf = int(num_decodes), int(num_prefills)
        r = nd + npf
        dev = positions.device
        self.num_decodes = nd
        self.end_pos = None
        self.graph = bool(graph_rows)
        self.qsl = None
        self.verify_prefill_mask = verify_prefill_mask
        self.verify_prefill_slots = verify_prefill_slots
        # State saves inside prompt rows (`TndQwen3XMoeForCausalLM._hand_edge_saves`): the
        # planes, then the eager step's [(prompt row, plane, tokens)] or the prompt graph's
        # device tensors (plane of each row, tokens of each row).
        self.edge_planes = None
        self.edge_rows: list = []
        self.edge_graph = None
        # Flattened verify (`FlatVerify`): the decode rows find their slot through these
        # explicit inputs, never through the owner lookup (a flat row past a block edge has
        # no owner entry).
        self.flat = None
        if store.flat is not None and nd > 0:
            self.flat = store.flat.rows(
                nd, positions.is_cuda and torch.cuda.is_current_stream_capturing())
        if graph_rows:
            if nd != 0 or npf < 1:
                raise ValueError(
                    "Qwen3.5/3.6-MoE: a prompt graph runs prompt rows and no decode rows, got "
                    f"{nd} decode and {npf} prompt rows")
            self._graph_rows(store, positions, slot_mapping, block_table, query_start_loc, npf)
        elif host_rows is not None:
            first, last_pos, start_h = self._host_facts(store, host_rows, positions, r)
            qsl_h = np.asarray(host_rows[0]).astype(np.int64)
            self.prefill_bounds = [(int(qsl_h[i]), int(qsl_h[i + 1])) for i in range(nd, r)]
            cont = np.nonzero(start_h[nd:] > 0)[0].astype(np.int64) + nd
            packed = np.concatenate([first, last_pos, start_h, cont]).astype(np.int64)
            up = torch.from_numpy(packed)
            if dev.type == "cuda":
                up = up.pin_memory().to(dev, non_blocking=True)
            first_d, last_d = up[:r], up[r:2 * r]
            start_d, cont_d = up[2 * r:3 * r], up[3 * r:]
            self._lookup(store, block_table, slot_mapping, first_d, last_d, r)
            self.start_pos = start_d
            if npf > 0:
                self.end_pos = last_d[nd:].to(torch.int32)
            self.continuing = self.write.index_select(0, cont_d)
        else:
            if npf > 0:
                qsl = query_start_loc[:r + 1].tolist()
                self.prefill_bounds = [(int(qsl[i]), int(qsl[i + 1])) for i in range(nd, r)]
                starts = torch.cat([torch.arange(nd, device=dev),
                                    torch.tensor([a for a, _ in self.prefill_bounds],
                                                 device=dev)])
                lasts = torch.cat([torch.arange(nd, device=dev),
                                   torch.tensor([b - 1 for _, b in self.prefill_bounds],
                                                device=dev)])
            else:
                self.prefill_bounds = []
                starts = torch.arange(nd, device=dev)
                lasts = starts
            found, live = self._lookup(store, block_table, slot_mapping, starts,
                                       positions[lasts].to(torch.int64), r)
            if npf > 0 or not positions.is_cuda:
                # Eager step that already synced (or a CPU step): a live row with no slot
                # means the runner never bound this request; its state would go to the
                # trash row.
                unbound = live & ~found
                if self.flat is not None:
                    unbound = unbound[nd:]
                if bool(unbound.any()):
                    raise RuntimeError(
                        "Qwen3.5-MoE: a live row has no request slot bound to its key KV block. "
                        "The runner must call bind_request_slots before every step "
                        "(GenerationModelRunner._bind_request_slots, needs_request_slots)")
            self.start_pos = positions[starts]
            self.continuing: list = []
            if npf > 0:
                self.end_pos = positions[torch.tensor([t1 - 1 for _, t1 in self.prefill_bounds],
                                                      device=dev)].to(torch.int32)
                w = self.write[nd:].tolist()
                self.continuing = [w[j] for j, p in enumerate(self.start_pos[nd:].tolist())
                                   if p > 0 and w[j] != store.trash]
        self.fresh = (self.start_pos > 0).to(torch.float32)

    def _graph_rows(self, store, positions, slot_mapping, block_table, query_start_loc,
                    n: int) -> None:
        """The rows of a prompt graph (see the class docstring), from device tensors only: a
        capture refuses a read back, and a replay has no host to read it. At capture every
        token is a pad (the seed ``slot_mapping`` is -1), so every row is dead there; each
        index is clamped so it stays valid for any bounds."""
        dev = positions.device
        total = int(positions.shape[0])
        qsl = query_start_loc[:n + 1].to(torch.int64)
        has_tokens = qsl[1:] > qsl[:-1]
        first = qsl[:-1].clamp(max=total - 1)
        last_tok = (qsl[1:] - 1).clamp(min=0, max=total - 1)
        last_pos = positions[last_tok].to(torch.int64)
        self._lookup(store, block_table, slot_mapping, first, last_pos, n,
                     has_tokens=has_tokens)
        self.qsl = qsl
        self.prefill_bounds = None
        self.start_pos = positions[first].to(torch.int64)
        self.end_pos = last_pos.to(torch.int32)
        self.continuing = []

    def host_bounds(self) -> list:
        """The prompt rows' token ranges on the host: ``prefill_bounds``, or for a prompt
        graph's rows the device bounds read back. Only the torch path of the linear layers
        reads them, and a prompt graph on CUDA never takes it (`Qwen3XGatedDeltaNet.forward`)."""
        if not self.graph:
            return self.prefill_bounds
        if self.qsl.is_cuda:
            raise RuntimeError(
                "Qwen3.5/3.6-MoE: a prompt graph on CUDA needs the GDN Triton kernels; the "
                "torch path reads the row bounds back, which a graph cannot")
        q = self.qsl.tolist()
        return [(q[i], q[i + 1]) for i in range(len(q) - 1)]

    @staticmethod
    def _host_facts(store, host_rows, positions, r: int):
        """Each row's first token index, last position and first position, from the host
        rows. Raises when the host rows describe another batch (row or token count differs),
        or when a served step reached its forward without `bind`."""
        qsl_h, pos_h = np.asarray(host_rows[0]), np.asarray(host_rows[1])
        if qsl_h.shape[0] != r + 1 or pos_h.shape[0] != int(positions.shape[0]):
            raise ValueError(
                f"Qwen3.5-MoE: host rows describe another batch: {qsl_h.shape[0] - 1} rows and "
                f"{pos_h.shape[0]} tokens, the forward got {r} rows and "
                f"{int(positions.shape[0])} tokens")
        if store.unbound:
            raise RuntimeError(
                "Qwen3.5-MoE: a served step reached its forward without bind_request_slots. "
                "The runner must bind the step's rows before every forward "
                "(GenerationModelRunner._bind_request_slots, needs_request_slots)")
        qsl_h = qsl_h.astype(np.int64)
        pos_h = pos_h.astype(np.int64)
        first = qsl_h[:r]
        return first, pos_h[qsl_h[1:] - 1], pos_h[first]

    def _lookup(self, store, block_table, slot_mapping, first_tok, last_pos, r: int,
                has_tokens=None):
        """``read`` and ``write`` from each row's key block (the block of its last token this
        step: the first block is shared by prefix-cache hits, `LinearStateStore`). Device only.
        ``has_tokens`` (``[r]`` bool, prompt graph rows): a row without tokens is dead.
        Returns ``(found, live)``."""
        cols = store.key_columns(last_pos, block_table.shape[1])
        key = block_table[:r].gather(1, cols[:, None].to(torch.int64))[:, 0].to(torch.int64)
        match = key[:, None] == store.owner[None, :]
        found = match.any(dim=1)
        idx = match.to(torch.int32).argmax(dim=1).to(torch.int64)
        trash = torch.full_like(idx, store.trash)
        self.read = torch.where(found, idx, trash)
        live = slot_mapping[first_tok] >= 0
        if has_tokens is not None:
            live = live & has_tokens
        self.write = torch.where(live, self.read, trash)
        return found, live


# ----------------------------------------------------------------------------- delta rule

def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


#: Tokens per chunk of `chunk_gated_delta_rule` (transformers' ``torch_chunk_gated_delta_rule``
#: default, kept so the port is line-for-line).
DELTA_CHUNK = 64


def chunk_gated_delta_rule(q, k, v, g, beta, initial_state, chunk_size: int = DELTA_CHUNK):
    """The gated delta rule over one sequence, chunk by chunk, in float32.

    Ported from Hugging Face transformers ``torch_chunk_gated_delta_rule``
    (``models/qwen3_5_moe/modeling_qwen3_5_moe.py``, Apache-2.0), for batch 1, with q/k
    already L2-normalised and repeated to the value heads, and ``q`` already scaled.

    ``q, k``: ``[L, H, Dk]``; ``v``: ``[L, H, Dv]``; ``g, beta``: ``[L, H]``;
    ``initial_state``: ``[H, Dk, Dv]`` fp32. Returns ``(out [L, H, Dv] fp32, state [H, Dk, Dv])``.
    """
    L = q.shape[0]
    q, k, v = (x.transpose(0, 1).float() for x in (q, k, v))     # [H, L, D]
    beta, g = beta.transpose(0, 1).float(), g.transpose(0, 1).float()
    pad = (chunk_size - L % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    H, Lp = q.shape[0], q.shape[1]
    n = Lp // chunk_size
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(H, n, chunk_size, x.shape[-1])
                            for x in (q, k, k_beta, v_beta))
    g = g.reshape(H, n, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=-1)
    decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * decay
    intra = (q @ k.transpose(-1, -2)) * decay
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    state = initial_state.float()
    out = torch.empty_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n):
        v_new = new_v[:, i] - k_cum[:, i] @ state
        out[:, i] = q[:, i] @ state + intra[:, i] @ v_new
        state = state * chunk_decay[:, i] + k[:, i].transpose(-1, -2) @ v_new
    out = out.reshape(H, Lp, -1)[:, :L].transpose(0, 1)
    return out, state



_GDN_KERNELS: Any = False      # False: not looked up yet; None: unavailable; else the kernel tuple
# False: the kernel branch runs on CUDA tensors only. A test sets it True to run the branch on
# CPU tensors under `TRITON_INTERPRET=1` (tests/test_gdn_kernels.py); nothing else sets it.
_GDN_KERNELS_ON_CPU = False

#: Whether a decode-only step of a Gated DeltaNet layer runs the merged projection and the two-kernel
#: path (`Qwen3XGatedDeltaNet._forward_decode_fused`). On by default. ``TND_GDN_FUSED_DECODE=0``
#: selects the earlier four-GEMM path, for the A/B of plan W11 D2 only: no measured run picks either
#: path yet (UNMEASURED; the gate is the D0 kernel split and a c32 serving A/B on 1x H100). Read once.
_GDN_FUSED_DECODE = os.environ.get("TND_GDN_FUSED_DECODE", "1") != "0"


def _gdn_kernels():
    """The Triton Gated DeltaNet kernels (`tnd.kernels.gdn`), or ``None`` where Triton is not
    importable (macOS, a CPU-only host). Looked up once per process; the choice is automatic and
    has no switch. `Qwen3XGatedDeltaNet.forward` uses them on CUDA tensors only. The tuple is
    ``(chunk, recurrent, rmsnorm_gated, conv_decode_update, fused_gdn_decode, conv_prompt_qkv,
    conv_prompt_window)``."""
    global _GDN_KERNELS
    if _GDN_KERNELS is False:
        try:
            from tnd.kernels.gdn import chunk_gated_delta_rule as chunk
            from tnd.kernels.gdn import fused_recurrent_gated_delta_rule as recurrent
            from tnd.kernels.gdn import rmsnorm_gated
            from tnd.kernels.gdn import conv_decode_update
            from tnd.kernels.gdn.fused_decode import fused_gdn_decode
            from tnd.kernels.gdn.conv_prompt import conv_prompt_qkv, conv_prompt_window
            _GDN_KERNELS = (chunk, recurrent, rmsnorm_gated, conv_decode_update, fused_gdn_decode,
                            conv_prompt_qkv, conv_prompt_window)
        except ImportError as exc:  # no Triton, or a build without the kernels
            # On a GPU host the torch path is a large slowdown, so say so loudly; a CPU-only
            # host (macOS, CI) never wanted the kernels.
            level = logging.WARNING if torch.cuda.is_available() else logging.INFO
            logging.getLogger(__name__).log(
                level, "GDN Triton kernels unavailable (%s); Qwen3.5/3.6 linear-attention "
                "layers run the slower torch path", exc)
            _GDN_KERNELS = None
    return _GDN_KERNELS


class _PromptVarlen(NamedTuple):
    """The index tensors of one step's prompt rows on the kernel branch, shared by every
    linear layer (`_prompt_varlen_plan`). ``start``..``end`` are the prompt tokens (the decode
    rows' tokens come before ``start``), ``rows`` the prompt row count, ``kc`` the conv columns
    a row carries between steps.

    - ``row_of``: ``[tokens]`` each prompt token's row.
    - ``cu_seqlens``: ``[rows + 1]`` row bounds in the prompt tokens, from 0.
    - ``chunk_indices``: ``[chunks, 2]`` (row, chunk of the row), the chunk kernel's work list;
      ``None`` for a prompt graph (`_prompt_graph_plan`): the kernel then builds a fixed-size
      list on the device (``use_graph``)."""

    kc: int
    start: int
    end: int
    rows: int
    row_of: torch.Tensor
    cu_seqlens: torch.Tensor
    chunk_indices: torch.Tensor | None


def _prompt_varlen_plan(rows: StepRows, kc: int, device: torch.device) -> _PromptVarlen:
    """`_PromptVarlen` of this step, built once from ``rows.prefill_bounds`` (host) and kept on
    ``rows``: every linear layer of a step reads the same tensors. One non-blocking upload,
    no device read, as `StepRows`' host path does."""
    plan = getattr(rows, "_prompt_varlen", None)
    if plan is not None and plan.kc == kc:
        return plan
    from tnd.kernels.gdn.index import prepare_chunk_indices

    bounds = rows.prefill_bounds
    n = len(bounds)
    lens = np.array([t1 - t0 for t0, t1 in bounds], dtype=np.int64)
    if (lens <= 0).any() or any(bounds[j][0] != bounds[j - 1][1] for j in range(1, n)):
        raise ValueError(
            f"Qwen3.5/3.6-MoE: the prompt rows must be non-empty and follow one another, got "
            f"token ranges {bounds}")
    start, total = bounds[0][0], int(lens.sum())
    cu = np.concatenate([[0], np.cumsum(lens)])                      # [n + 1]
    row_of = np.repeat(np.arange(n), lens)                          # [total]
    chunks = prepare_chunk_indices(torch.from_numpy(cu), DELTA_CHUNK).numpy()        # host only
    parts = [row_of, cu, chunks.reshape(-1)]
    up = torch.from_numpy(np.concatenate(parts).astype(np.int64))
    up = up.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else up.to(device)
    row_d, cu_d, chunk_d = up.split([p.size for p in parts])
    plan = _PromptVarlen(kc=kc, start=start, end=start + total, rows=n, row_of=row_d,
                         cu_seqlens=cu_d,
                         chunk_indices=chunk_d.view(-1, 2))
    rows._prompt_varlen = plan
    return plan


def _prompt_graph_plan(rows: StepRows, kc: int, total: int) -> _PromptVarlen:
    """`_PromptVarlen` of a prompt graph's rows (`StepRows._graph_rows`), built on the device
    from ``rows.qsl``: the same arrays `_prompt_varlen_plan` builds on the host, at shapes fixed
    by the row count and the bucket, so a capture records the build and a replay redoes it for
    the replay's bounds. Every token belongs to a row (the pad row ends at the bucket)."""
    plan = getattr(rows, "_prompt_varlen", None)
    if plan is not None and plan.kc == kc:
        return plan
    qsl = rows.qsl
    dev = qsl.device
    n = int(qsl.shape[0]) - 1
    tok = torch.arange(total, device=dev, dtype=torch.int64)
    row_of = torch.searchsorted(qsl[1:].contiguous(), tok, right=True).clamp(max=n - 1)
    plan = _PromptVarlen(kc=kc, start=0, end=total, rows=n, row_of=row_of, cu_seqlens=qsl,
                         chunk_indices=None)
    rows._prompt_varlen = plan
    return plan


def _save_edge(planes: StateCheckpointPlanes, li: int, plane: int, tokens: int,
               h: torch.Tensor, inputs: torch.Tensor) -> None:
    """Write linear layer ``li``'s state after a prompt row's first ``tokens`` tokens into
    ``plane``. ``h``: the row's states entering each `DELTA_CHUNK` chunk, from its first chunk
    on (`chunk_gated_delta_rule`, ``return_intermediate_states``), so entry ``tokens /
    DELTA_CHUNK`` is the state after ``tokens`` tokens. The kernel holds the state in fp32 and
    stores ``h`` in the model dtype, bf16 in a served model, which is the plane's dtype: the
    same rounding `StateCheckpointPlanes.copy_out` does. ``inputs``: ``[row tokens, C]``, the
    row's conv inputs; its first ``tokens`` cover a whole window. Two copies, no allocation."""
    kc = planes.conv.shape[-1]
    planes.ssm[li, plane].copy_(h[tokens // DELTA_CHUNK])
    planes.conv[li, plane].copy_(inputs[tokens - kc:tokens].t())


def _save_edges_graph(rows: StepRows, plan: _PromptVarlen, li: int, h: torch.Tensor,
                      inputs: torch.Tensor) -> None:
    """`_save_edge` for every row of a prompt graph, from device tensors only, so a replay
    follows that replay's rows. A row that saves nothing names the spare plane
    (`StateCheckpointPlanes.trash`) and 0 tokens. The indices are clamped so they stay valid
    for a filler row, whose write goes to the spare plane too."""
    planes, (plane_ids, tokens) = rows.edge_planes, rows.edge_graph
    index = getattr(rows, "_edge_index", None)
    if index is None:                          # the same for every layer of the step
        qsl, kc = plan.cu_seqlens, plan.kc
        chunks = (qsl[1:] - qsl[:-1] + DELTA_CHUNK - 1) // DELTA_CHUNK
        chunk = (chunks.cumsum(0) - chunks + tokens // DELTA_CHUNK).clamp(max=h.shape[0] - 1)
        first = qsl[:-1] + tokens - kc
        token = (first[:, None] + torch.arange(kc, device=qsl.device, dtype=torch.int64)
                 ).clamp(min=0, max=inputs.shape[0] - 1).reshape(-1)
        index = rows._edge_index = (chunk, token)
    chunk, token = index
    planes.ssm_rows[li].index_copy_(0, plane_ids, h.index_select(0, chunk).to(planes.ssm.dtype))
    planes.conv_rows[li].index_copy_(0, plane_ids, inputs.index_select(0, token).reshape(
        plan.rows, plan.kc, inputs.shape[1]).transpose(1, 2).contiguous())


# ----------------------------------------------------------------------------- dense FP8

# A dense FP8 layer runs W8A8 at every row count: the input is quantised to e4m3 (one
# power-of-two scale per 128 values) and DeepGEMM runs one FP8 GEMM. One weight copy stays on
# the GPU, the FP8 one. Measured on one H100 80 GB HBM3 (2026-12-24, `benchmarks/
# bench_dense_fp8.py`), us a call with the quantiser, bf16 / FP8:
#   in_proj_qkvz 12288x2048: 19.1/15.7 at 1 row, 21.6/17.9 at 128, 529.7/329.4 at 8,192
#   out_proj, o_proj 2048x4096: 10.5/13.2 at 1 row, 10.0/12.8 at 128, 175.0/136.8 at 8,192
#   qkv_proj 9216x2048: 15.0/13.9 at 1 row, 16.6/15.5 at 128, 400.3/252.5 at 8,192
# Up to 128 rows a GDN layer's out_proj loses about 2.5 us and its in_proj_qkvz wins about 3.7,
# so an answer step is about even, and a prompt step wins. The W8A16 route (FP8 weight, bf16
# input, `fp8_linear_triton.blockfp8_linear`) was 2x to 5x slower than both at every size, so
# no row count takes it.
#
# UP TO 256 ROWS FLASHINFER'S KERNEL RUNS THE LAYER. `flashinfer.gemm.fp8_blockscale_gemm_sm90`
# (the kernel vLLM 0.33.0 runs below 32 rows) quantises the input inside its call and reads
# the checkpoint's fp32 block scales as they are. Our pair launches 4 kernels a call on sm_90:
# `act_quant_fp8`, two torch ops that turn the scale bytes into fp32, and DeepGEMM. Measured on
# the same H100 (2026-12-24, FlashInfer 0.6.13, each call replayed from a CUDA graph as an
# answer step runs it, us our pair / FlashInfer):
#   in_proj_qkvz 12288x2048: 12.7/8.5 at 1 row, 13.2/9.1 at 30, 12.7/11.0 at 32, 13.0/8.6 at 64,
#                            18.7/17.4 at 256
#   out_proj, o_proj 2048x4096: 13.0/9.1 at 1 row, 12.5/9.8 at 30, 12.3/11.7 at 32, 12.3/7.8 at
#                            64, 14.4/10.7 at 256
#   qkv_proj 5120x2048: 11.1/7.4 at 1 row, 11.3/7.7 at 30, 11.1/8.6 at 32, 10.8/6.6 at 64,
#                            14.0/10.0 at 256
# An answer step has 80 such calls (2 a layer), so 30 rows save about 0.3 ms of a 12 ms step.
# Both routes are 2.6 to 2.8 % from the fp32 product (e4m3's rounding of the input). Above 256
# rows FlashInfer's kernel is UNMEASURED, so a prompt step keeps the DeepGEMM pair.
_FP8_BLOCK = 128
_FI_DENSE_ROWS = 256      # the largest row count the FlashInfer kernel was timed at (above)
_FI_DENSE_REL = 0.1       # FlashInfer against our pair: two 2.7 % errors differ by about 4 %;
                          # a wrong scale layout differs by more than 100 %

# (tail after ``layers.<i>.``, loader fuse role) -> (module the FP8 layer replaces, part, parts
# in row order). The GDN's qkv and z share one input, so they become ONE layer
# (``in_proj_qkvz``): the input is quantised once and one GEMM runs, as vLLM's
# ``in_proj_qkvz``. ``in_proj_b`` / ``in_proj_a`` (32 rows each), ``shared_expert_gate`` and the
# router stay bf16: 32 rows are a quarter of a 128-row scale block.
# The shared expert's ``gate_up_proj`` and ``down_proj`` stay bf16 (the loader dequantises
# them): FP8 was slower at every size on one H100 (2026-12-24, us bf16 / FP8: gate_up 1024x2048
# 5.5/9.3 at 1 row, 46.6/53.0 at 8,192; down 2048x512 3.5/7.8 at 1 row, 30.8/31.1 at 8,192).
_DENSE_FP8_TAILS = {
    ("linear_attn.in_proj_qkv.weight", None): ("linear_attn.in_proj_qkvz", "qkv", ("qkv", "z")),
    ("linear_attn.in_proj_z.weight", None): ("linear_attn.in_proj_qkvz", "z", ("qkv", "z")),
    ("linear_attn.out_proj.weight", None): ("linear_attn.out_proj", "w", ("w",)),
    ("self_attn.qkv_proj.weight", "q"): ("self_attn.qkv_proj", "q", ("q", "k", "v")),
    ("self_attn.qkv_proj.weight", "k"): ("self_attn.qkv_proj", "k", ("q", "k", "v")),
    ("self_attn.qkv_proj.weight", "v"): ("self_attn.qkv_proj", "v", ("q", "k", "v")),
    ("self_attn.o_proj.weight", None): ("self_attn.o_proj", "w", ("w",)),
}


@functools.cache
def _fi_dense_kernel() -> tuple[Any, str]:
    """``(flashinfer.gemm.fp8_blockscale_gemm_sm90, "")``, or ``(None, why)``. FlashInfer
    compiles a kernel config with ``nvcc`` from PATH the first time it meets one; a host with
    the toolkit outside PATH gets its ``bin`` folder added (DeepGEMM finds it by ``CUDA_HOME``)."""
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90
    except Exception as e:  # noqa: BLE001 -- any import failure is a reason, not a crash
        return None, ("flashinfer.gemm.fp8_blockscale_gemm_sm90 does not import "
                      f"({type(e).__name__}: {e})")
    import shutil
    if shutil.which("nvcc") is None:
        homes = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
        found = next((os.path.join(h, "bin") for h in homes
                      if h and os.path.isfile(os.path.join(h, "bin", "nvcc"))), None)
        if found is None:
            return None, ("no nvcc on PATH, in $CUDA_HOME, in $CUDA_PATH or in /usr/local/cuda; "
                          "FlashInfer compiles its FP8 GEMM at first use")
        os.environ["PATH"] = found + os.pathsep + os.environ.get("PATH", "")
    return fp8_blockscale_gemm_sm90, ""


def _fi_dense_verify(layer: "Fp8DenseLinear", rows: int) -> str:
    """``""`` when FlashInfer's kernel ran ``layer``'s ``[N, K]`` at every row count 1 ..
    ``rows``, matched our DeepGEMM pair and mapped an all-zero row to zeros, else why not. Runs
    eagerly at load, so each kernel config FlashInfer picks for a row count compiles here and
    not inside a capture or a step."""
    fn, why = _fi_dense_kernel()
    if fn is None:
        return why
    from tnd.kernels.deepgemm_ops import fp8_block_linear_dg
    N, K = layer.out_features, layer.in_features
    dev = layer.weight.device
    try:
        g = torch.Generator(device=dev).manual_seed(0)
        x = torch.randn(rows, K, device=dev, generator=g).to(torch.bfloat16)
        w, s, dg = layer.weight_fp8, layer.scale_fp32, layer.dg_scale()
        worst, at = 0.0, 0
        for t in range(1, rows + 1):
            got = fn(x[:t], w, None, s, out_dtype=torch.bfloat16)
            if t in (1, 31, 32, rows) or t % 64 == 0:     # 31 | 32: where its kernel changes
                want = fp8_block_linear_dg(x[:t], w, dg, out_dtype=torch.bfloat16).float()
                if tuple(got.shape) != (t, N) or not bool(torch.isfinite(got).all()):
                    return f"FlashInfer's FP8 GEMM gave a bad [{N}, {K}] output at {t} rows"
                rel = float((got.float() - want).norm() / want.norm().clamp_min(1e-30))
                if rel > worst:
                    worst, at = rel, t
        # A padded graph bucket's filler rows can be all zero: their scale is 0, and a
        # quantiser that divides by it would write NaN into the step.
        x[0].zero_()
        zero = fn(x[:2], w, None, s, out_dtype=torch.bfloat16)
        zero_ok = bool(torch.isfinite(zero).all()) and not bool(zero[0].any())
        torch.cuda.synchronize(dev)
    except Exception as e:  # noqa: BLE001 -- a kernel that cannot compile or run is a reason
        return f"FlashInfer's FP8 GEMM raised at [{N}, {K}] ({type(e).__name__}: {e})"
    if not zero_ok:
        return f"FlashInfer's FP8 GEMM does not map an all-zero row to zeros at [{N}, {K}]"
    if worst > _FI_DENSE_REL:
        return (f"FlashInfer's FP8 GEMM differs from the DeepGEMM pair at [{N}, {K}], {at} "
                f"rows: rel {worst:.3f} > {_FI_DENSE_REL:g}")
    return ""


def dense_fp8_decision(config, device) -> tuple[bool, str]:
    """Whether this load keeps the dense layers in the checkpoint's FP8 and runs them on
    DeepGEMM, and why. On only for a block-FP8 128 x 128 e4m3 checkpoint on a cc 9.0 GPU where
    DeepGEMM imports and its probe GEMM matches the torch reference
    (`deepgemm_ops.unavailable_reason`). Every other GPU and the bf16 checkpoint keep today's
    path: the loader dequantises the dense weights to bf16."""
    if not is_block_fp8_config(config):
        return False, "the checkpoint is not block-FP8"
    qc = _cfg_get(config, "quantization_config")
    block = [int(b) for b in _cfg_get(qc, "weight_block_size")]
    fmt = str(_cfg_get(qc, "fmt", None) or "e4m3")
    if block != [_FP8_BLOCK, _FP8_BLOCK] or fmt != "e4m3":
        return False, f"block {block} {fmt}; the DeepGEMM route reads 128x128 e4m3 blocks"
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False, f"device {dev} is not a CUDA GPU"
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    if (major, minor) != (9, 0):
        return False, f"sm_{major}{minor}: the dense FP8 route is on for sm_90 only"
    from tnd.kernels import deepgemm_ops as dgo
    reason = dgo.unavailable_reason(torch.device("cuda", index))
    if reason:
        return False, f"DeepGEMM is not usable ({reason})"
    return True, "sm_90 and DeepGEMM's FP8 probe passed"


class Fp8DenseLinear(nn.Module):
    """A dense projection in the checkpoint's block-FP8 form, run on DeepGEMM's FP8 GEMM.

    ``weight`` holds the e4m3 bytes ``[N, K]`` as uint8 and ``weight_scale_inv`` the fp32 scale
    of each 128 x 128 block, stored as its int32 bits. Neither is a floating-point tensor, so
    the loader's ``model._apply`` dtype cast moves them and never rounds them.

    `forward` has two GPU routes, both W8A8. Up to `_FI_DENSE_ROWS` rows it calls FlashInfer's
    sm_90 kernel (``fi``, set by `DenseFp8Residency.finalize` once `_fi_dense_verify` passed for
    this shape), which quantises ``x`` inside its call. Above that, and on a host where the
    FlashInfer kernel did not pass, it quantises ``x`` once (`act_quant_fp8`, one launch) and
    runs one DeepGEMM GEMM (`deepgemm_ops.fp8_block_linear_dg`). The measurements are above
    `_FP8_BLOCK`. On the CPU it computes the W8A8 arithmetic in torch (tests). DeepGEMM
    compiles a kernel the first time it meets a config, so the runner warms every row count a
    step can bring before serving (`TndQwen3XMoeForCausalLM.warm_dense_fp8`)."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        if weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"Fp8DenseLinear wants an e4m3 [N, K] weight, got {weight.dtype} "
                             f"{tuple(weight.shape)}")
        N, K = weight.shape
        grid = (-(-N // _FP8_BLOCK), -(-K // _FP8_BLOCK))
        if tuple(scale.shape) != grid:
            raise ValueError(f"scale grid {tuple(scale.shape)} does not cover a [{N}, {K}] "
                             f"weight in {_FP8_BLOCK}x{_FP8_BLOCK} blocks")
        self.out_features, self.in_features = N, K
        self.register_buffer("weight", weight.contiguous().view(torch.uint8))
        self.register_buffer("weight_scale_inv",
                             scale.to(torch.float32).contiguous().view(torch.int32))
        self._dg_scale = None
        self._dg_key = None
        self.fi = None            # FlashInfer's FP8 GEMM, once verified for this [N, K]

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"fp8 e4m3, fp32 block {_FP8_BLOCK}x{_FP8_BLOCK}, W8A8")

    @property
    def weight_fp8(self) -> torch.Tensor:
        return self.weight.view(torch.float8_e4m3fn)

    @property
    def scale_fp32(self) -> torch.Tensor:
        return self.weight_scale_inv.view(torch.float32)

    def dequantised(self) -> torch.Tensor:
        """The weight in fp32, ``weight * scale`` per block."""
        N, K = self.weight.shape
        s = self.scale_fp32.repeat_interleave(_FP8_BLOCK, 0).repeat_interleave(_FP8_BLOCK, 1)
        return self.weight_fp8.float() * s[:N, :K]

    def dg_scale(self) -> torch.Tensor:
        """The weight scales in DeepGEMM's layout (`deepgemm_ops.fp8_weight_scales`: the fp32
        grid on sm_90). Built once, eagerly (the loader's `DenseFp8Residency.finalize`), and
        again only when ``weight_scale_inv`` becomes another tensor."""
        s = self.weight_scale_inv
        key = (s.data_ptr(), s.device)
        if self._dg_key != key:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Fp8DenseLinear: the DeepGEMM scale layout must be built "
                                   "before a CUDA-graph capture (the load builds it)")
            from tnd.kernels.deepgemm_ops import fp8_weight_scales
            self._dg_scale = fp8_weight_scales(self.scale_fp32, self.out_features,
                                               self.in_features)
            self._dg_key = key
        return self._dg_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.in_features
        if not x.is_cuda:
            from tnd.kernels.deepgemm_ops import e8m0_to_fp32
            from tnd.kernels.v4_fp8_linear import act_quant_fp8_torch
            q, s = act_quant_fp8_torch(x.reshape(-1, K), _FP8_BLOCK)
            xf = (q.float().reshape(-1, K // _FP8_BLOCK, _FP8_BLOCK)
                  * e8m0_to_fp32(s).reshape(-1, K // _FP8_BLOCK, 1)).reshape(-1, K)
            y = xf @ self.dequantised().t()
            return y.to(x.dtype).reshape(*x.shape[:-1], self.out_features)
        fi = self.fi
        if fi is not None and x.dtype == torch.bfloat16:
            x2 = x.reshape(-1, K)
            if 0 < x2.shape[0] <= _FI_DENSE_ROWS:
                y = fi(x2, self.weight_fp8, None, self.scale_fp32, out_dtype=torch.bfloat16)
                return y.reshape(*x.shape[:-1], self.out_features)
        from tnd.kernels.deepgemm_ops import fp8_block_linear_dg
        return fp8_block_linear_dg(x, self.weight_fp8, self.dg_scale(), out_dtype=x.dtype)


def _dense_fp8_slot(tnd_key: str, fuse_role: str | None):
    """``(group, part, parts)`` for a checkpoint tensor the dense FP8 route keeps, else None.
    ``group`` is the module path the FP8 layer replaces (``layers.3.self_attn.qkv_proj``)."""
    head, _, rest = tnd_key.partition(".")
    idx, _, tail = rest.partition(".")
    if head != "layers" or not idx.isdigit():
        return None
    hit = _DENSE_FP8_TAILS.get((tail, fuse_role))
    if hit is None:
        return None
    group, part, parts = hit
    return f"layers.{idx}.{group}", part, parts


def _project(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """``mod``'s FP8 layer (``mod.fp8``, set by `DenseFp8Residency`) on ``x``, else its bf16
    weight. For a projection whose module also does other work (`_GatedOProj`)."""
    fp8 = mod._modules.get("fp8")
    return fp8(x) if fp8 is not None else F.linear(x, mod.weight)


def _dense_fp8_warm_layers(model, cuda_only: bool = True) -> list:
    """One `Fp8DenseLinear` per distinct ``[N, K]`` of ``model``: DeepGEMM's kernel depends on
    the shape and the row count, not on which layer holds the weight."""
    layers, seen = [], set()
    for m in model.modules():
        if isinstance(m, Fp8DenseLinear) and (m.weight.is_cuda or not cuda_only):
            key = (m.out_features, m.in_features)
            if key not in seen:
                seen.add(key)
                layers.append(m)
    return layers


def _dense_fp8_shape_refusal(model) -> str:
    """``""`` when every part the dense FP8 route keeps (`_DENSE_FP8_TAILS`) is whole 128 x 128
    blocks in rows and columns, else the first layer where one is not (a toy config)."""
    for i, layer in enumerate(model.layers):
        dims = [model.hidden_size]
        gdn = getattr(layer, "linear_attn", None)
        att = getattr(layer, "self_attn", None)
        if gdn is not None:
            dims += [gdn.conv_dim, gdn.value_dim]
        if att is not None:
            dims += [2 * att.q_size, att.kv_size]
        bad = [d for d in dims if d % _FP8_BLOCK]
        if bad:
            return f"layer {i}: dims {bad} are not whole {_FP8_BLOCK}-blocks"
    return ""


class DenseFp8Residency:
    """The loader's sink for the dense block-FP8 tensors of a Qwen3.5/3.6 model
    (`TndQwen3XMoeForCausalLM.dense_fp8_residency`, `model_loader._dense_fp8_residency`).

    `fill` takes a checkpoint tensor that `_DENSE_FP8_TAILS` names. A group of parts (q, k, v;
    qkv, z) waits until every part has arrived, then its e4m3 rows and scale rows are
    concatenated (each part's row count is a whole number of 128-row blocks, so each scale row
    stays with its rows) and one `Fp8DenseLinear` replaces the bf16 module. The first part of a
    group decides: an e4m3 tensor joins the FP8 group; a tensor the checkpoint stores in bf16
    leaves the whole group to the loader's bf16 path (`fill` returns False). A group whose parts
    disagree raises. `finalize` raises on a group left incomplete and builds each layer's
    DeepGEMM scale layout, outside any capture."""

    def __init__(self, model: nn.Module, device):
        self.model = model
        self.device = device
        self._fp8: dict[str, bool] = {}
        self._frags: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        self.installed = 0

    def fill(self, tnd_key: str, fuse_role: str | None, store, hf_key: str, where: str) -> bool:
        slot = _dense_fp8_slot(tnd_key, fuse_role)
        if slot is None:
            return False
        group, part, parts = slot
        payload = store[hf_key]
        fp8 = payload.dtype == torch.float8_e4m3fn
        if self._fp8.setdefault(group, fp8) != fp8:
            raise RuntimeError(f"dense FP8: the parts of {group} are stored in different dtypes "
                               f"({hf_key} is {payload.dtype}) in {where}")
        if not fp8:
            return False
        scale = store.get(hf_key + "_scale_inv")
        if scale is None:
            raise RuntimeError(f"dense FP8: {hf_key!r} is e4m3 but {hf_key}_scale_inv is "
                               f"missing from {where}")
        if len(parts) > 1 and payload.shape[0] % _FP8_BLOCK:
            raise RuntimeError(f"dense FP8: {hf_key} has {payload.shape[0]} rows, not whole "
                               f"{_FP8_BLOCK}-row blocks, so it cannot join {group}")
        frags = self._frags.setdefault(group, {})
        frags[part] = (payload, scale.to(torch.float32))
        if len(frags) == len(parts):
            self._install(group, [frags[p] for p in parts])
            del self._frags[group]
        return True

    def _install(self, group: str, frags) -> None:
        w = torch.cat([p.view(torch.uint8) for p, _ in frags]).view(torch.float8_e4m3fn)
        s = torch.cat([s for _, s in frags])
        lin = Fp8DenseLinear(w.to(self.device), s.to(self.device))
        parent_path, _, attr = group.rpartition(".")
        parent = self.model.get_submodule(parent_path)
        if attr == "in_proj_qkvz":
            parent.in_proj_qkv = None
            parent.in_proj_z = None
            parent.in_proj_qkvz = lin
        elif attr == "o_proj":
            parent.o_proj.weight = None
            parent.o_proj.fp8 = lin
        else:
            setattr(parent, attr, lin)
        self.installed += 1

    def finalize(self) -> None:
        if self._frags:
            raise RuntimeError("dense FP8: groups left incomplete: "
                               + ", ".join(f"{g} ({sorted(f)})" for g, f in sorted(self._frags.items())))
        for m in self.model.modules():
            if isinstance(m, Fp8DenseLinear) and m.weight.is_cuda:
                m.dg_scale()
        self.model._dense_fp8 = self.installed > 0
        bf16 = sorted(g for g, on in self._fp8.items() if not on)
        logger.info("Qwen3.5/3.6 dense FP8: %d layers keep the checkpoint's e4m3 bytes (W8A8 "
                    "at every row count); %d groups are bf16 in the checkpoint%s; the shared "
                    "expert runs bf16", self.installed, len(bf16),
                    f" (first {bf16[0]})" if bf16 else "")
        self._route_small_steps()

    def _route_small_steps(self) -> None:
        """Give every dense FP8 layer FlashInfer's kernel for steps of up to `_FI_DENSE_ROWS`
        rows, when that kernel passes `_fi_dense_verify` for every layer shape of the model.
        One shape that fails leaves every layer on the DeepGEMM pair: a model on two routes
        would have no measurement behind it. The log line says which route serves."""
        shapes = _dense_fp8_warm_layers(self.model)
        if not shapes:
            return
        import time
        t0 = time.perf_counter()
        with torch.inference_mode():
            why = next((w for w in (_fi_dense_verify(m, _FI_DENSE_ROWS) for m in shapes) if w), "")
        if why:
            logger.warning("Qwen3.5/3.6 dense FP8: steps of 1..%d rows stay on the DeepGEMM "
                           "pair (%s)", _FI_DENSE_ROWS, why)
            return
        fn = _fi_dense_kernel()[0]
        for m in self.model.modules():
            if isinstance(m, Fp8DenseLinear) and m.weight.is_cuda:
                m.fi = fn
        logger.info("Qwen3.5/3.6 dense FP8: steps of 1..%d rows run FlashInfer's sm_90 FP8 "
                    "GEMM (%d shapes %s verified against the DeepGEMM pair at every row count, "
                    "%.1f s); longer steps run the DeepGEMM pair", _FI_DENSE_ROWS, len(shapes),
                    [(m.out_features, m.in_features) for m in shapes], time.perf_counter() - t0)


# ----------------------------------------------------------------------------- layers

class Qwen3XGatedDeltaNet(nn.Module):
    """`Qwen3_5MoeGatedDeltaNet` over TND's batch layout and `LinearStateStore`.

    Parameter names are Hugging Face's, so the loader maps every tensor 1:1."""

    def __init__(self, config, layer_idx: int, state_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.state_index = state_index
        self.hidden_size = config.hidden_size
        self.num_v_heads = int(config.linear_num_value_heads)
        self.num_k_heads = int(config.linear_num_key_heads)
        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel_size,
                                groups=self.conv_dim, bias=False,
                                padding=self.conv_kernel_size - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        # The four projections above as one weight, built on the first decode-only step that
        # runs the kernels (`_merged_in_proj`). Not a parameter: the state dict is unchanged.
        self._in_proj_all: torch.Tensor | None = None
        self._in_proj_refused = False
        # On the dense FP8 route (`DenseFp8Residency`): qkv and z as one `Fp8DenseLinear`, and
        # ``in_proj_qkv`` / ``in_proj_z`` are None.
        self.in_proj_qkvz = None

    def _merged_in_proj(self) -> torch.Tensor | None:
        """The weights of ``in_proj_qkv``, ``in_proj_z``, ``in_proj_b`` and ``in_proj_a`` as one
        ``[conv_dim + value_dim + 2 * num_v_heads, hidden]`` tensor, so a decode-only step runs
        one GEMM where it ran four. Its rows are, in order: qkv (``conv_dim``), z (``value_dim``),
        b (``num_v_heads``), a (``num_v_heads``).

        Built once, on the first call, by `concat_linears` (`kernels/v4_decode_fused.py`, the
        helper V4's joint input projection uses): it copies the four weights into the joint tensor
        and re-points each module's ``weight`` to its row slice, so no weight bytes are held twice
        and the prompt path's four `nn.Linear` calls read the same memory. The loader has written
        the checkpoint into the four modules by then; it has no hook to run this earlier. One
        layer's weights (50.6 MB at Qwen3.6 bf16) are live twice during the call. The joint tensor
        is a plain attribute, so a ``.to()`` or ``.half()`` on the layer after this call would
        leave it behind the modules' weights: nothing in the serve path does that.

        Returns None, and keeps returning None, when a module is not a plain bias-free
        `nn.Linear` of one dtype (a quantised linear): the layer then runs the four-GEMM path.
        Raises inside a CUDA-graph capture: the joint tensor would live in the graph's private
        pool and be overwritten by a later capture. The graph warm-up runs every shape eagerly
        first, so the call happens there.

        On the dense FP8 route (``in_proj_qkvz`` set) only b and a are merged (``[2 Hv,
        hidden]`` bf16): qkv and z are already one FP8 GEMM, and 32-row b and a do not fill a
        128-row FP8 scale block. `_forward_decode_fused` then joins the two outputs."""
        if self._in_proj_all is not None:
            return self._in_proj_all
        if self._in_proj_refused:
            return None
        if self.in_proj_b.weight.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.5/3.6 Gated DeltaNet: the merged input projection must be built before "
                "graph capture (run one eager decode-only step first)")
        from tnd.kernels.v4_decode_fused import concat_linears

        mods = [self.in_proj_b, self.in_proj_a]
        if self.in_proj_qkvz is None:
            mods = [self.in_proj_qkv, self.in_proj_z] + mods
        merged = concat_linears(mods)
        if merged is None:
            self._in_proj_refused = True
            logging.getLogger(__name__).warning(
                "Gated DeltaNet layer %d: the input projections are not plain nn.Linear weights "
                "of one dtype; decode steps run four GEMMs and the unfused kernels",
                self.layer_idx)
            return None
        self._in_proj_all = merged
        return merged

    def _qkv_heads(self, mixed: torch.Tensor):
        """Split the conv output into q, k ``[T, Hv, Dk]`` (L2-normalised, repeated to the value
        heads, q scaled by ``Dk ** -0.5``) and v ``[T, Hv, Dv]``, all float32."""
        T = mixed.shape[0]
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        rep = self.num_v_heads // self.num_k_heads
        q = q.reshape(T, self.num_k_heads, self.head_k_dim).float()
        k = k.reshape(T, self.num_k_heads, self.head_k_dim).float()
        if rep > 1:
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
        q = _l2norm(q) * (self.head_k_dim ** -0.5)
        k = _l2norm(k)
        v = v.reshape(T, self.num_v_heads, self.head_v_dim).float()
        return q, k, v

    def forward(self, hidden_states: torch.Tensor, store: LinearStateStore,
                rows: StepRows, *, fused_decode: bool | None = None) -> torch.Tensor:
        """``fused_decode=False`` runs a decode-only step on the earlier path (four GEMMs,
        `_decode_fused`, the cast and the gated norm as their own launches). ``None`` (the layer
        call in `Qwen3XDecoderLayer`) takes `_GDN_FUSED_DECODE`; the tests pass it to compare
        the two paths."""
        if fused_decode is None:
            fused_decode = _GDN_FUSED_DECODE
        T = hidden_states.shape[0]
        dtype = hidden_states.dtype
        li = self.state_index
        nd = rows.num_decodes
        kernels = _gdn_kernels() if (hidden_states.is_cuda or _GDN_KERNELS_ON_CPU) else None
        flat = getattr(rows, "flat", None)      # a hand-built rows namespace has none
        if fused_decode and kernels is not None and nd > 0 and T == nd:
            merged = self._merged_in_proj()
            if merged is not None and flat is not None:
                return self._forward_flat_fused(hidden_states, merged, store, flat)
            if merged is not None:
                return self._forward_decode_fused(hidden_states, merged, store, rows, kernels)
        if self.in_proj_qkvz is not None:                            # one FP8 GEMM, one quantiser
            mixed_qkv, z = self.in_proj_qkvz(hidden_states).split(
                [self.conv_dim, self.value_dim], dim=-1)             # row-strided views
        else:
            mixed_qkv = self.in_proj_qkv(hidden_states)             # [T, C]
            z = self.in_proj_z(hidden_states)
        b_raw = self.in_proj_b(hidden_states)                       # [T, Hv]
        a_raw = self.in_proj_a(hidden_states)
        w = self.conv1d.weight[:, 0, :]                             # [C, K]
        conv_state, ssm_state = store.conv[li], store.ssm[li]
        applied = store.applied[li]
        kc = self.conv_kernel_size - 1
        has_verify = bool(rows.verify_prefill_mask and any(rows.verify_prefill_mask))
        # On the kernel branch all prompt rows of the step run in one conv and one chunk launch
        # (`_prompt_varlen`): from host bounds on an eager step, from device bounds in a prompt
        # graph (`_prompt_graph_plan`). Speculative verify rows take `_verify_linear_row` so
        # every verify position's intermediate (conv, ssm, applied) state is recorded for
        # bit-exact rollback upon partial or full draft rejection.
        varlen = (not has_verify) and kernels is not None and (rows.graph or bool(rows.prefill_bounds))
        # The kernels round their fp32 result to the model dtype themselves, once, so `core`
        # holds that dtype on their branch and fp32 on the torch branch.
        core = torch.empty(T, self.num_v_heads, self.head_v_dim, device=hidden_states.device,
                           dtype=dtype if kernels is not None else torch.float32)
        # The fused decode (`_decode_fused`) and `_prompt_varlen` take the raw gate inputs; the
        # gates are computed here only when another path reads them.
        fused = nd > 0 and kernels is not None and flat is None
        if (fused or nd == 0 or flat is not None) and (varlen or T == nd):
            g = beta = None
        else:
            beta = b_raw.float().sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
        # Every write to the store comes after the layer's last allocation (see
        # `LinearStateStore`): a forward that runs out of memory leaves this layer either
        # untouched or fully advanced, never half.
        if flat is not None:
            if flat.commit:
                flat_commit_rows(store, li, flat.req, flat.steps, flat.base)
            self._flat_verify(nd, mixed_qkv, a_raw, b_raw, w, store, li, flat, core, dtype)
        elif fused:
            self._decode_fused(nd, mixed_qkv, a_raw, b_raw, w, store, li, rows, core, kernels)
        elif nd > 0:
            # The torch path (CPU, and the reference the kernel tests compare against).
            fresh = rows.fresh[:nd]
            pos = rows.start_pos[:nd].to(torch.int32)
            # This layer already folded position `pos` into the slot: a step that failed
            # after this layer ran, now run again. Keep the stored state; read the output.
            done = (applied.index_select(0, rows.read[:nd]) == pos) & (fresh > 0)
            stored = conv_state.index_select(0, rows.read[:nd]) * fresh[:, None, None].to(
                conv_state.dtype)                                    # [D, C, K]
            shifted = torch.cat([stored[:, :, 1:], mixed_qkv[:nd, :, None].to(conv_state.dtype)],
                                dim=-1)
            win = torch.where(done[:, None, None], stored, shifted)
            x = F.silu((win.to(w.dtype).float() * w.float()).sum(-1)).to(dtype)
            g_d = torch.where(done[:, None], torch.zeros_like(g[:nd]), g[:nd])
            beta_d = torch.where(done[:, None], torch.zeros_like(beta[:nd]), beta[:nd])
            S = ssm_state.index_select(0, rows.read[:nd]).float() * fresh[:, None, None, None]
            q, k, v = self._qkv_heads(x)
            S = S * g_d.exp()[..., None, None]
            kv_mem = (S * k[..., None]).sum(dim=-2)
            delta = (v - kv_mem) * beta_d[:, :, None]
            S = S + k[..., None] * delta[..., None, :]
            core[:nd] = (S * q[..., None]).sum(dim=-2)
            ssm_state.index_copy_(0, rows.write[:nd], S.to(ssm_state.dtype))
            conv_state.index_copy_(0, rows.write[:nd], win)
            applied.index_copy_(0, rows.write[:nd], pos)
        if varlen:
            plan = (_prompt_graph_plan(rows, kc, T) if rows.graph
                    else _prompt_varlen_plan(rows, kc, mixed_qkv.device))
            self._prompt_varlen(plan, rows, nd, mixed_qkv, a_raw, b_raw, w, store, li, core,
                                kernels)
        for j, (t0, t1) in enumerate(() if varlen else rows.host_bounds()):
            if t1 == t0:
                continue                       # a prompt graph's filler row
            r = nd + j
            if has_verify and rows.verify_prefill_mask[j]:
                self._verify_linear_row(
                    r, j, t0, t1, mixed_qkv, g, beta, w, store, li, rows, core, dtype,
                )
                continue
            slot_r, slot_w = rows.read[r:r + 1], rows.write[r:r + 1]
            keep = rows.fresh[r]
            prev = conv_state.index_select(0, slot_r)[0, :, 1:] * keep.to(conv_state.dtype)
            full = torch.cat([prev, mixed_qkv[t0:t1].t().to(conv_state.dtype)], dim=-1)
            last = full[None, :, -(kc + 1):].contiguous()
            g_row, beta_row = g[t0:t1], beta[t0:t1]
            x = F.conv1d(full[None].to(w.dtype), w[:, None, :], groups=self.conv_dim)[0]
            x = F.silu(x).to(dtype).t()                              # [L, C]
            S0 = ssm_state.index_select(0, slot_r)[0].float() * keep
            if kernels is not None:
                # The chunked kernel starts from S0 and returns the state at the row's last
                # token, so a prompt continued in a later chunk keeps its state.
                L = t1 - t0
                save = next((e for e in rows.edge_rows if e[0] == j), None)
                with torch.no_grad():
                    out, S, *h = kernels[0](
                        q=x[:, :self.key_dim].reshape(1, L, self.num_k_heads, self.head_k_dim),
                        k=x[:, self.key_dim:2 * self.key_dim].reshape(
                            1, L, self.num_k_heads, self.head_k_dim),
                        v=x[:, 2 * self.key_dim:].reshape(1, L, self.num_v_heads, self.head_v_dim),
                        g=g_row[None], beta=beta_row[None], scale=self.head_k_dim ** -0.5,
                        initial_state=S0[None], output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        **({"return_intermediate_states": True} if save else {}))
                core[t0:t1] = out[0]
                S = S[0]
                if save:
                    _save_edge(rows.edge_planes, li, save[1], save[2], h[0][0],
                               mixed_qkv[t0:t1])
            else:
                q, k, v = self._qkv_heads(x)
                out, S = chunk_gated_delta_rule(q, k, v, g_row, beta_row, S0)
                core[t0:t1] = out
            end = rows.end_pos[j:j + 1]
            conv_state.index_copy_(0, slot_w, last)
            ssm_state.index_copy_(0, slot_w, S[None].to(ssm_state.dtype))
            applied.index_copy_(0, slot_w, end)
        core = core.to(dtype).reshape(-1, self.head_v_dim)
        core = self.norm(core, z.reshape(-1, self.head_v_dim),
                         kernel=kernels[2] if kernels is not None else None).reshape(T, -1)
        return self.out_proj(core)

    def _forward_decode_fused(self, hidden_states: torch.Tensor, merged: torch.Tensor,
                              store: LinearStateStore, rows: StepRows, kernels) -> torch.Tensor:
        """A decode-only step (every row is one decode token) in one GEMM and two kernels. The
        branch of `forward` that this replaces runs ten launches before ``out_proj``: four GEMMs,
        the position cast, `_decode_fused` (the conv and recurrent kernels), the ``applied``
        ``index_copy_``, ``core.to(dtype)`` and the gated norm kernel. Here there are three
        (plan W3.6a/b, ``).

        - One GEMM of ``merged`` (`_merged_in_proj`) gives ``proj`` ``[T, conv_dim + value_dim +
          2 * num_v_heads]``: qkv, z, b, a side by side in each row.
        - `conv_decode_update` reads the qkv span of ``proj`` in place (a strided view, no
          copy), runs the conv and SiLU, updates each row's window in the pool, and writes q, k
          and v as three contiguous blocks, as in `_decode_fused`.
        - `fused_gdn_decode` reads z, b and a from ``proj`` in place, applies the gates, the
          delta rule and the state update to the pool in place, rounds the result to the model
          dtype, applies the gated RMSNorm and sets ``applied``. Its output is ``out_proj``'s
          input. A ``done`` row (the step is run again) keeps its window and state.

        ``rows.start_pos`` goes to both kernels as it is (int64): they compare it with
        ``applied`` and store it there, and Triton converts, so the step needs no cast launch.

        Every allocation (``proj``, ``out``, and the conv launch's ``qkv`` and ``done``) comes
        before the first store write, as `LinearStateStore` requires. No device read, so the
        decode CUDA graph captures it."""
        T = hidden_states.shape[0]
        dtype = hidden_states.dtype
        li = self.state_index
        conv_k, fused_k = kernels[3], kernels[4]
        proj = self._decode_proj(hidden_states, merged)
        fresh, pos = rows.fresh[:T], rows.start_pos[:T]
        read, write = rows.read[:T], rows.write[:T]
        applied = store.applied[li]
        out = torch.empty(T, self.value_dim, dtype=dtype, device=hidden_states.device)
        qkv, done = conv_k(proj[:, :self.conv_dim], T, store.conv[li],
                           self.conv1d.weight[:, 0, :], read, write, fresh, applied, pos,
                           self.key_dim, dtype)
        fused_k(qkv, proj, store.ssm[li], read, write, fresh, applied, pos, done, self.A_log,
                self.dt_bias, self.norm.weight, out, n=T, num_k_heads=self.num_k_heads,
                z_offset=self.conv_dim, b_offset=self.conv_dim + self.value_dim,
                a_offset=self.conv_dim + self.value_dim + self.num_v_heads,
                scale=self.head_k_dim ** -0.5, eps=self.norm.eps)
        return self.out_proj(out)

    def _decode_proj(self, hidden_states: torch.Tensor, merged: torch.Tensor) -> torch.Tensor:
        """The merged input projection of a decode-only step, ``[T, conv_dim + value_dim + 2 *
        num_v_heads]`` (qkv, z, b, a), as `_forward_decode_fused` and `_forward_flat_fused` run
        it: one GEMM, or the FP8 qkv|z GEMM beside the bf16 b|a GEMM, joined."""
        if self.in_proj_qkvz is not None:
            # FP8 qkv|z beside bf16 b|a, joined so the kernels read one row (`_merged_in_proj`).
            # With a side stream (`_side_stream`) the bf16 b|a GEMM runs there while the FP8
            # GEMM runs on ``main``; ``main`` waits for it before the join. Only the bf16 GEMM
            # moves: two FP8 GEMMs that overlap can share one library workspace (vLLM PR
            # #64425 saw wrong output from two overlapping `bmm_fp8` calls). Without a side
            # stream the launches and their order are the ones before this change.
            main = torch.cuda.current_stream(hidden_states.device) if hidden_states.is_cuda \
                else None
            side = _side_stream(hidden_states, main)
            if side is not None:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    ba = F.linear(hidden_states, merged)
            qkvz = self.in_proj_qkvz(hidden_states)
            if side is None:
                ba = F.linear(hidden_states, merged)
            else:
                main.wait_stream(side)
            proj = torch.cat((qkvz, ba), dim=1)
        else:
            proj = F.linear(hidden_states, merged)                  # [T, C + value_dim + 2 Hv]
        return proj

    def _forward_flat_fused(self, hidden_states: torch.Tensor, merged: torch.Tensor,
                            store: LinearStateStore, flat: FlatRows) -> torch.Tensor:
        """A decode-only flat verify step (every row one position of a request, `FlatVerify`) in
        the launches of `_forward_decode_fused`: the projection (`_decode_proj`), two kernels,
        ``out_proj``.

        - `flat_verify_conv` folds each entry's accepted conv inputs into its window (when
          ``steps >= 0`` and ``applied == base``), runs the conv of each of its rows from that
          window, stores the rows' inputs at ``conv_in[slot, t]`` and writes the fold decision
          to ``flat.fold``.
        - `flat_verify_recurrent` folds the accepted tuples into the state (one state read, one
          state write a request), sets ``applied``, then runs each row's gates, delta rule and
          gated RMSNorm from the folded state, storing its tuples at ``[slot, t]``.

        It does the work of `flat_commit_rows` plus `_flat_verify` with the same buffers, so a
        step on either path can follow a step on the other. Every input is a view of the static
        step buffer; every allocation (``proj``, ``qkv``, ``out``) comes before the first store
        write. No device read, so the decode CUDA graph captures it."""
        from tnd.kernels.gdn.verify_tuples import flat_verify_conv, flat_verify_recurrent
        T = hidden_states.shape[0]
        dtype = hidden_states.dtype
        li = self.state_index
        fv = store.flat
        proj = self._decode_proj(hidden_states, merged)
        out = torch.empty(T, self.value_dim, dtype=dtype, device=hidden_states.device)
        applied = store.applied[li]
        qkv = flat_verify_conv(proj[:, :self.conv_dim], T, store.conv[li], fv.conv_in[li],
                               self.conv1d.weight[:, 0, :], flat.req, flat.first, flat.lens,
                               flat.steps, flat.base, applied, flat.fold, self.key_dim, dtype)
        flat_verify_recurrent(qkv, proj, store.ssm[li], fv.u[li], fv.k[li], fv.g[li], flat.req,
                              flat.first, flat.lens, flat.base, flat.fold, applied, self.A_log,
                              self.dt_bias, self.norm.weight, out, n=T,
                              num_k_heads=self.num_k_heads, z_offset=self.conv_dim,
                              b_offset=self.conv_dim + self.value_dim,
                              a_offset=self.conv_dim + self.value_dim + self.num_v_heads,
                              scale=self.head_k_dim ** -0.5, eps=self.norm.eps)
        return self.out_proj(out)

    def _flat_verify(self, nd: int, mixed_qkv: torch.Tensor, a_raw: torch.Tensor,
                     b_raw: torch.Tensor, w: torch.Tensor, store: LinearStateStore, li: int,
                     flat: FlatRows, core: torch.Tensor, dtype) -> None:
        """The decode rows of a flat-verify step (`FlatVerify`): each row is one position of a
        request. Writes ``core[:nd]`` and this layer's tuples and conv inputs; never the state.

        The conv window of flat row ``(s, t)`` is the last ``kernel - 1`` columns of slot ``s``'s
        stored window followed by the request's inputs ``0..t``: the window ``t + 1`` decode steps
        would see. The recurrence is `fused_recurrent_verify_tuples` over the slot-major layout
        ``[slots + 1, T]`` (pad positions are computed and ignored), from ``ssm[s]``."""
        from tnd.kernels.gdn.verify_tuples import fused_recurrent_verify_tuples
        fv = store.flat
        T, n = fv.T, fv.n
        conv_state = store.conv[li]
        C, kw = conv_state.shape[1], conv_state.shape[2]
        conv_in = fv.conv_in[li]
        conv_in.view(-1, C).index_copy_(0, flat.dst, mixed_qkv[:nd].to(conv_in.dtype))
        old = conv_state.index_select(0, flat.slot)                        # [nd, C, Kw]
        ins = conv_in.index_select(0, flat.slot).transpose(1, 2)           # [nd, C, T]
        ext = torch.cat([old[:, :, 1:], ins], dim=-1)                      # [nd, C, Kw-1+T]
        idx = (flat.off[:, None] + torch.arange(kw, device=flat.off.device)[None, :])[:, None, :]
        win = ext.gather(2, idx.expand(-1, C, -1))
        x = F.silu((win.to(w.dtype).float() * w.float()).sum(-1)).to(dtype)   # [nd, C]
        q, k, v = x.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        hk, dk, hv, dv = self.num_k_heads, self.head_k_dim, self.num_v_heads, self.head_v_dim

        def slot_major(t, *shape):
            out = t.new_empty(n * T, *shape)
            out.index_copy_(0, flat.dst, t.reshape(nd, *shape))
            return out.view(n, T, *shape)

        o = fused_recurrent_verify_tuples(
            slot_major(q, hk, dk), slot_major(k, hk, dk), slot_major(v, hv, dv),
            slot_major(a_raw[:nd], hv), slot_major(b_raw[:nd], hv), dk ** -0.5,
            store.ssm[li], flat.vslots, fv.u[li], fv.k[li], fv.g[li],
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=self.A_log,
            dt_bias=self.dt_bias, use_beta_sigmoid_in_kernel=True)
        core[:nd] = o.view(n * T, hv, dv).index_select(0, flat.dst)

    def _decode_fused(self, nd: int, mixed_qkv: torch.Tensor, a_raw: torch.Tensor,
                      b_raw: torch.Tensor, w: torch.Tensor, store: LinearStateStore, li: int,
                      rows: StepRows, core: torch.Tensor, kernels) -> None:
        """The decode rows of the step in two kernels and one index copy, where the torch-op
        branch of `forward` runs about 25 launches (plan W3.6a/b,
        ``).

        - `conv_decode_update` reads each row's window from slot ``rows.read``, appends this
          step's column, applies the conv and SiLU, writes the window to slot ``rows.write``, and
          writes q, k and v contiguously, so the recurrent kernel's input guard copies nothing.
          A row whose slot already holds its position (``done``: the step is run again) keeps
          its window.
        - The recurrent kernel takes the raw gate inputs (``use_gate_in_kernel``,
          ``use_beta_sigmoid_in_kernel``), L2-normalises q and k, updates the state in place,
          and writes its output straight into ``core``. A ``done`` row is ``row_frozen``: decay 0
          and beta 0, so its state is stored back unchanged.

        Every allocation (the conv kernel's ``qkv`` and ``done``) comes before the first store
        write, as `LinearStateStore` requires."""
        conv_k, recurrent = kernels[3], kernels[1]
        fresh = rows.fresh[:nd]
        pos = rows.start_pos[:nd].to(torch.int32)
        read, write = rows.read[:nd], rows.write[:nd]
        kd, hk, dk = self.key_dim, self.num_k_heads, self.head_k_dim
        qkv, done = conv_k(mixed_qkv, nd, store.conv[li], w.contiguous(), read, write, fresh,
                           store.applied[li], pos, kd, mixed_qkv.dtype)
        with torch.no_grad():
            recurrent(
                q=qkv[:nd * kd].view(nd, 1, hk, dk),
                k=qkv[nd * kd:2 * nd * kd].view(nd, 1, hk, dk),
                v=qkv[2 * nd * kd:].view(nd, 1, self.num_v_heads, self.head_v_dim),
                g=a_raw[:nd].view(nd, 1, self.num_v_heads), use_gate_in_kernel=True,
                A_log=self.A_log, dt_bias=self.dt_bias,
                beta=b_raw[:nd].view(nd, 1, self.num_v_heads), use_beta_sigmoid_in_kernel=True,
                scale=self.head_k_dim ** -0.5, initial_state=store.ssm[li],
                state_read_indices=read, state_write_indices=write, state_keep=fresh,
                inplace_final_state=True, use_qk_l2norm_in_kernel=True, row_frozen=done,
                out=core[:nd].view(nd, 1, self.num_v_heads, self.head_v_dim))
        store.applied[li].index_copy_(0, write, pos)

    def _prompt_varlen(self, plan: _PromptVarlen, rows: StepRows, nd: int,
                       mixed_qkv: torch.Tensor, a_raw: torch.Tensor, b_raw: torch.Tensor,
                       w: torch.Tensor, store: LinearStateStore, li: int,
                       core: torch.Tensor, kernels) -> None:
        """All prompt rows of the step in one depthwise conv and one chunk-kernel launch, equal
        to running each row alone (the loop in `forward`). Writes ``core`` for the prompt
        tokens and each row's conv window, recurrent state and ``applied`` in the store.

        `conv_prompt_qkv` reads the projected tokens in place and each row's stored window (zero
        where the row starts a prompt), and writes q, k and v contiguously with q and k already
        L2-normalised, so the chunk kernel's input guard copies nothing. The chunk kernel gets
        the rows as ``cu_seqlens``, the raw gate inputs ``a_raw`` and ``b_raw`` and each row's
        stored state as ``initial_state``, and returns each row's state at its last token.
        `conv_prompt_window` then stores each row's window.

        A prompt graph's plan has no host chunk list: the kernel builds one of fixed size on the
        device (``use_graph``, ``max_num_seqs`` = the graph's row count), where a zero-length row
        owns no chunk.

        Every allocation comes before the first store write, as in `forward`'s other branches."""
        conv_state, ssm_state, applied = store.conv[li], store.ssm[li], store.applied[li]
        n, t0, t1 = plan.rows, plan.start, plan.end
        L = t1 - t0
        slot_r, slot_w = rows.read[nd:], rows.write[nd:]
        keep = rows.fresh[nd:]
        inputs = mixed_qkv[t0:t1]                                     # [L, C]
        q, k, v = kernels[5](inputs, conv_state, w.contiguous(), plan.row_of, plan.cu_seqlens,
                             slot_r, keep, self.key_dim, self.head_k_dim, mixed_qkv.dtype)
        S0 = ssm_state.index_select(0, slot_r).float() * keep[:, None, None, None]
        edges = bool(rows.edge_rows) or rows.edge_graph is not None
        with torch.no_grad():
            out, S, *h = kernels[0](
                q=q.view(1, L, self.num_k_heads, self.head_k_dim),
                k=k.view(1, L, self.num_k_heads, self.head_k_dim),
                v=v.view(1, L, self.num_v_heads, self.head_v_dim),
                g=a_raw[None, t0:t1], use_gate_in_kernel=True, A_log=self.A_log,
                dt_bias=self.dt_bias, beta=b_raw[None, t0:t1], use_beta_sigmoid_in_kernel=True,
                scale=self.head_k_dim ** -0.5, initial_state=S0, output_final_state=True,
                cu_seqlens=plan.cu_seqlens,
                **({"return_intermediate_states": True} if edges else {}),
                **({"chunk_indices": plan.chunk_indices} if plan.chunk_indices is not None
                   else {"use_graph": True, "max_num_seqs": n}))
        core[t0:t1] = out[0]
        if rows.edge_graph is not None:
            _save_edges_graph(rows, plan, li, h[0][0], inputs)
        elif rows.edge_rows:
            chunk0 = 0
            saves = {j: (plane, tokens) for j, plane, tokens in rows.edge_rows}
            for j, (a, b) in enumerate(rows.prefill_bounds):
                if j in saves:
                    _save_edge(rows.edge_planes, li, *saves[j], h[0][0][chunk0:],
                               mixed_qkv[a:b])
                chunk0 += -((a - b) // DELTA_CHUNK)
        ssm_state.index_copy_(0, slot_w, S.to(ssm_state.dtype))
        kernels[6](inputs, conv_state, plan.cu_seqlens, slot_r, slot_w, keep)
        applied.index_copy_(0, slot_w, rows.end_pos)

    def _verify_linear_row(self, r: int, j: int, t0: int, t1: int,
                           mixed_qkv: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                           w: torch.Tensor, store: LinearStateStore, li: int,
                           rows: StepRows, core: torch.Tensor, dtype) -> None:
        """Run one speculative verify row token-by-token using the exact decode recurrence,
        recording every intermediate (conv, ssm, applied) state into ``store`` so rejected
        draft tokens roll back bit-exact to any accepted prefix ``0 .. L``."""
        conv_state, ssm_state, applied = store.conv[li], store.ssm[li], store.applied[li]
        slot_r, slot_w = rows.read[r:r + 1], rows.write[r:r + 1]
        keep = rows.fresh[r]
        win = conv_state.index_select(0, slot_r)[0] * keep.to(conv_state.dtype)   # [C, K]
        S = ssm_state.index_select(0, slot_r)[0].float() * keep                   # [Hv, Dk, Dv]
        start_pos = rows.start_pos[r].to(torch.int32)
        slot_int = rows.verify_prefill_slots[j] if rows.verify_prefill_slots is not None else -1
        for step in range(t1 - t0):
            tok = t0 + step
            win = torch.cat(
                [win[:, 1:], mixed_qkv[tok, :, None].to(conv_state.dtype)],
                dim=-1,
            )
            x_step = F.silu((win.to(w.dtype).float() * w.float()).sum(-1)).to(dtype)
            q_s, k_s, v_s = self._qkv_heads(x_step.unsqueeze(0))
            g_s = g[tok]
            beta_s = beta[tok]
            S = S * g_s.exp()[..., None, None]
            kv_mem = (S * k_s[0][..., None]).sum(dim=-2)
            delta = (v_s[0] - kv_mem) * beta_s[:, None]
            S = S + k_s[0][..., None] * delta[..., None, :]
            core[tok] = (S * q_s[0][..., None]).sum(dim=-2)
            # A decode step stores its state in the store's dtype and the next one reads that.
            S = S.to(ssm_state.dtype).float()
            if slot_int >= 0 and slot_int != store.trash:
                store.record_verify_state(li, slot_int, step + 1, win, S, start_pos + step)
        conv_state.index_copy_(0, slot_w, win.unsqueeze(0))
        ssm_state.index_copy_(0, slot_w, S.unsqueeze(0).to(ssm_state.dtype))
        applied.index_copy_(0, slot_w, rows.end_pos[j:j + 1])


#: The two gated-attention Triton kernels (`_gated_attn_kernel`): None until the first CUDA
#: call probes Triton, then True, or False for the rest of the process.
_GATED_ATTN_FUSED: bool | None = None


def _gated_attn_kernel(name: str, *args):
    """``tnd.kernels.triton_kernels.<name>(*args)``, or None to run the torch ops.

    Applies when the first argument is a CUDA fp16 or bf16 tensor and a Triton compile works
    here (`tnd.models.llama._try_triton`); CPU and fp32 keep the torch ops. A ``ValueError``
    (a shape the kernel does not cover) falls back for that call only. Any other failure
    turns both kernels off for the process with one warning. ``TND_QKNORM_ROPE_FUSE=0``, the
    A/B switch of the Qwen3 fused q/k norm + RoPE kernel, forces the torch ops here too.
    The checks read host values only, so the call stays inside a CUDA graph capture."""
    global _GATED_ATTN_FUSED
    t = args[0]
    if (_GATED_ATTN_FUSED is False or not t.is_cuda
            or t.dtype not in (torch.float16, torch.bfloat16)):
        return None
    if _GATED_ATTN_FUSED is None:
        from tnd.models.llama import _try_triton
        _GATED_ATTN_FUSED = (os.environ.get("TND_QKNORM_ROPE_FUSE", "1") != "0"
                             and _try_triton())
        if not _GATED_ATTN_FUSED:
            return None
    try:
        from tnd.kernels import triton_kernels
        return getattr(triton_kernels, name)(*args)
    except ValueError as exc:
        logger.debug("gated attention kernel %s not applicable: %s", name, exc)
        return None
    except Exception as exc:
        logger.warning("gated attention kernel %s failed (%s: %s); using the torch ops for the "
                       "rest of the process. This is a slower path, not a wrong one.",
                       name, type(exc).__name__, exc)
        _GATED_ATTN_FUSED = False
        return None


class _GatedOProj(nn.Linear):
    """``o_proj`` of a full-attention layer: ``o_proj(attn * sigmoid(gate))``. The gate comes
    from the same layer's q_proj in this forward (`Qwen3XGatedAttention._project_qkv` sets
    ``_gate``); the weight keeps Hugging Face's key ``self_attn.o_proj.weight``."""

    _gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, self._gate = self._gate, None
        if gate is None:
            raise RuntimeError("Qwen3.5-MoE o_proj ran without its gate")
        # ``gate`` is ``[T, heads, head_dim]``, a view of the joint projection row. On CUDA
        # fp16/bf16 one Triton launch (`sigmoid_gate_mul`) reads it in place of a copy, a
        # sigmoid and a multiply.
        gated = _gated_attn_kernel("sigmoid_gate_mul", x, gate)
        if gated is None:
            gated = x * torch.sigmoid(gate.reshape(x.shape))
        return _project(self, gated)


class Qwen3XGatedAttention(LlamaAttention):
    """`Qwen3_5MoeAttention` on `LlamaAttention`'s paged-KV forward.

    q_proj emits ``[heads, 2 * head_dim]``: per head the query then its output gate. The loader
    fuses q/k/v into ``qkv_proj`` (``[2 * q_size + 2 * kv_size, hidden]``). ``layer_idx`` here
    is the layer's index among the full-attention layers: it indexes the KV pool, which holds
    only those layers."""

    def __init__(self, config, layer_idx: int, kv_index: int):
        nn.Module.__init__(self)
        self.layer_idx = kv_index
        self.model_layer = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_heads = int(getattr(config, "num_key_value_heads", self.num_heads))
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_fused = True
        if not _qkv_fusion_enabled():
            # The loader would then map q/k/v_proj 1:1 to keys this module does not have and
            # leave qkv_proj zero-filled, with no error.
            raise RuntimeError("Qwen3.5-MoE needs the fused QKV load; unset "
                               "TND_DISABLE_QKV_FUSION")
        bias = bool(getattr(config, "attention_bias", False))
        if bias:
            raise NotImplementedError("Qwen3.5-MoE with attention_bias is not built")
        self.qkv_proj = nn.Linear(self.hidden_size, 2 * self.q_size + 2 * self.kv_size,
                                  bias=False)
        self.o_proj = _GatedOProj(self.q_size, self.hidden_size, bias=False)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=eps)
        self.qk_norm = False
        self.rotary_dim = rotary_dim_of(config)

    def _project_qkv(self, hidden_states, positions, rotary):
        """Returns contiguous q ``[T, heads, D]``, k and v ``[T, kv_heads, D]``, and hands
        ``o_proj`` the gate, a ``[T, heads, D]`` view of the projection row. On CUDA fp16/bf16
        one Triton launch (`fused_gated_qkv_norm_rope_split`) does the split, both zero-centred
        norms, the partial RoPE and the v copy; elsewhere the torch ops below run."""
        T = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        if qkv.is_cuda and isinstance(rotary, RotaryEmbedding):
            fused = _gated_attn_kernel(
                "fused_gated_qkv_norm_rope_split", qkv, self.num_heads, self.num_kv_heads,
                self.head_dim, self.rotary_dim, self.q_norm._unit_weight(),
                self.k_norm._unit_weight(), self.q_norm.eps, self.k_norm.eps,
                rotary.cos_cached, rotary.sin_cached, positions)
            if fused is not None:
                q, k, v, self.o_proj._gate = fused
                return q, k, v
        qg, k, v = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, self.o_proj._gate = qg.reshape(T, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(T, self.num_heads, self.head_dim)
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(T, self.num_kv_heads, self.head_dim)
        rd = self.rotary_dim
        q_rot, k_rot = rotary(q[..., :rd].contiguous(), k[..., :rd].contiguous(), positions)
        q = torch.cat([q_rot, q[..., rd:]], dim=-1)
        k = torch.cat([k_rot, k[..., rd:]], dim=-1)
        v = v.reshape(T, self.num_kv_heads, self.head_dim).contiguous()
        return q, k, v


class _StackedExperts(nn.Module):
    """The bf16 checkpoint's experts as stored: ``gate_up_proj [E, 2I, H]`` (gate rows then up
    rows) and ``down_proj [E, H, I]``. That is the layout `fused_experts` reads as ``w1`` /
    ``w2``, so stacking copies nothing."""

    def __init__(self, num_experts: int, inter: int, hidden: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))


# THE SHARED EXPERT RUNS BESIDE THE ROUTED EXPERTS. A layer's MoE is the routed experts (router,
# align, two FP8 GEMMs) and the shared expert (two bf16 GEMMs, SiLU, a gate). Both read the same
# input and neither reads the other. On one stream the shared expert's launches wait behind the
# routed ones. On a second stream they run while the routed GEMMs read their weights, which is
# what bounds those GEMMs at an answer step (the routed call reads 1.9 to 2.3 TB/s of expert
# weights from 8 rows up, the same for every tile). vLLM 0.33.0 runs the shared expert on a
# second stream too.
# Measured on one H100 80 GB HBM3 (2026-12-24): 40 MoE blocks (256 FP8 experts of width 512,
# top 8, bf16 shared expert of width 512) in one CUDA graph, ms a replay, one stream / two:
#   1 row 2.79/2.31 (-17.2 %), 8 rows 5.96/5.43 (-8.8 %), 16 rows 7.85/7.43 (-5.4 %),
#   30 rows 10.63/10.24 (-3.7 %), 64 rows 14.39/13.87 (-3.6 %), 128 rows 17.17/16.84 (-1.9 %),
#   256 rows 15.99/15.82 (-1.1 %)
# The outputs are bit-equal, in the graph and eagerly. The shared expert alone is 0.89 ms of the
# 30-row replay, so the second stream hides 44 % of it. Above 256 rows it is UNMEASURED and a
# prompt step keeps one stream. Every other GPU family is UNMEASURED and keeps one stream.
# (capability major, minor) -> the largest row count the two-stream layer was timed faster at.
_SHARED_SIDE_ROWS: dict[tuple[int, int], int] = {(9, 0): 256}


@functools.cache
def _shared_side_rows_at(index: int) -> int:
    return _SHARED_SIDE_ROWS.get(tuple(torch.cuda.get_device_capability(index)), 0)


def _shared_side_rows(device) -> int:
    """The largest step, in rows, whose shared expert runs on a second stream on ``device``;
    0 on a GPU family with no measurement (`_SHARED_SIDE_ROWS`)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _shared_side_rows_at(index)


def _side_stream(x: torch.Tensor, main):
    """A layer's second CUDA stream, or None when this step runs on ``main`` alone.

    Two parts of a layer use it, at different points: the GDN layer's bf16 ``b|a`` projection
    (`Qwen3XGatedDeltaNet._forward_decode_fused`) and the shared expert
    (`Qwen3XSparseMoeBlock.forward`). Both take the same stream, so they never overlap each
    other, and ``main`` waits for the stream before it reads either result. The row limit and
    the per-family table are the shared expert's (`_shared_side_rows`); the ``b|a`` overlap
    under that limit is UNMEASURED alone."""
    if not x.is_cuda or not 0 < x.shape[0] <= _shared_side_rows(x.device):
        return None
    from tnd.graph_pool import stable_stream
    side = stable_stream("qwen3x_shared_expert", x.device)
    return None if side.cuda_stream == main.cuda_stream else side


class Qwen3XSparseMoeBlock(DeepseekMoE):
    """`Qwen3_5MoeSparseMoeBlock`: DeepSeek-V2-Lite routing over 256 routed experts, plus a
    shared expert scaled by ``sigmoid(shared_expert_gate(x))``.

    ``_expert_layout`` is chosen at construction from the config:

    - ``"stacked"``: the unquantized checkpoint's ``mlp.experts.gate_up_proj [E, 2I, H]`` and
      ``mlp.experts.down_proj [E, H, I]`` (`_StackedExperts`).
    - ``"per_expert"``: the block-FP8 checkpoint's ``mlp.experts.N.{gate,up,down}_proj.weight``,
      one `DeepseekV2MLP` per expert as `DeepseekMoE` builds them. The loader dequantizes each
      to bf16, or `Fp8ExpertResidency` keeps them FP8 and frees ``experts`` (``_fp8_resident``)."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        if self.ep_world > 1:
            raise RuntimeError("Qwen3.5-MoE under expert parallelism is not built; serve it on "
                               "one GPU")
        if is_block_fp8_config(config):
            self._expert_layout = "per_expert"
        else:
            self._expert_layout = "stacked"
            self.experts = _StackedExperts(self.n_routed, self.moe_inter, self.hidden_size)
        self.shared_expert = DeepseekV2MLP(
            config, intermediate_size=int(config.shared_expert_intermediate_size))
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False)

    def process_weights_after_loading(self, free_experts: bool = False) -> None:
        if self._stacked:
            return
        if self._expert_layout == "per_expert":
            self._process_per_expert(free_experts)
            return
        if not bool(self.experts.gate_up_proj.any()) or not bool(self.experts.down_proj.any()):
            # The loader fills a parameter it has no tensor for with zeros. A checkpoint that
            # stores each expert separately (`mlp.experts.N.gate_proj.weight`: the FP8 release
            # and transformers' re-saved layout) maps to no parameter here.
            raise RuntimeError(
                "Qwen3.5-MoE: the routed experts were not loaded (all zero). This class reads "
                "the stacked layout `mlp.experts.gate_up_proj [E, 2I, H]` / "
                "`mlp.experts.down_proj [E, H, I]` of the released bf16 checkpoint")
        self.register_buffer("w1", self.experts.gate_up_proj.data, persistent=False)
        self.register_buffer("w2", self.experts.down_proj.data, persistent=False)
        self._stacked = True
        if free_experts:
            self.experts = None

    def _process_per_expert(self, free_experts: bool) -> None:
        """Stack the per-expert Linears (`DeepseekMoE`), after proving each one loaded.

        The loader fills a parameter it has no tensor for with zeros, so an expert whose
        ``gate_proj`` / ``up_proj`` / ``down_proj`` key matched nothing is an all-zero Linear.
        One reduction over every expert (one host read) finds it."""
        if self._fp8_resident or self._int4_resident:
            super().process_weights_after_loading(free_experts)
            return
        if self.experts is None:
            raise RuntimeError("Qwen3.5-MoE: the per-expert weights were freed before they "
                               "were stacked")
        loaded = torch.stack([(e.gate_up_proj.weight != 0).any() & (e.down_proj.weight != 0).any()
                              for e in self.experts])
        if not bool(loaded.all()):
            missing = (~loaded).nonzero().flatten().tolist()
            raise RuntimeError(
                f"Qwen3.5-MoE: {len(missing)} routed experts were not loaded (all zero), first "
                f"{missing[:8]}. This class reads `mlp.experts.N.{{gate,up,down}}_proj.weight` "
                "of the block-FP8 checkpoint")
        super().process_weights_after_loading(free_experts)

    def _forward_naive(self, x, topk_w, topk_idx) -> torch.Tensor:
        if self._expert_layout == "per_expert":
            return super()._forward_naive(x, topk_w, topk_idx)
        w1 = self.w1 if self._stacked else self.experts.gate_up_proj
        w2 = self.w2 if self._stacked else self.experts.down_proj
        out = torch.zeros_like(x)
        inter = self.moe_inter
        for e in torch.unique(topk_idx).tolist():
            rows, slot = torch.where(topk_idx == e)
            gate, up = F.linear(x[rows], w1[e]).split(inter, dim=-1)
            h = F.linear(F.silu(gate) * up, w2[e])
            out.index_add_(0, rows, h * topk_w[rows, slot, None])
        return out

    def _shared_side(self, x: torch.Tensor, main):
        """The CUDA stream the shared expert runs on beside the routed experts, or None when
        this step runs them one after the other (`_side_stream`)."""
        return _side_stream(x, main)

    def _gate_weight_to_fold(self, x: torch.Tensor):
        """The shared expert gate's ``[1, hidden]`` weight when the routed reduce adds the
        gated shared expert in its own launch (`DeepseekMoE.folds_gated_shared`,
        `fused_moe_triton._reduce_topk_into`), else None. The gate must be a bias-free
        `nn.Linear` in ``x``'s dtype: the kernel computes its dot product itself. Only a GPU
        family in `_SHARED_SIDE_ROWS` folds, at any row count; every other family keeps the
        separate launches until the kernel is measured there."""
        g = self.shared_expert_gate
        if (not x.is_cuda or type(g) is not nn.Linear or g.bias is not None
                or g.weight.dtype != x.dtype or tuple(g.weight.shape) != (1, self.hidden_size)
                or _shared_side_rows(x.device) <= 0 or not self.folds_gated_shared(x)):
            return None
        return g.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = torch.cuda.current_stream(x.device) if x.is_cuda else None
        side = self._shared_side(x, main)
        gate_w = self._gate_weight_to_fold(x)
        if gate_w is not None:
            # FP8 experts on one GPU: the top-k sum, the gate's dot product, the sigmoid and
            # the gated add run as one kernel inside the routed call, five launches made one
            # (the gate Linear alone is two cuBLAS kernels). On ``side`` the shared expert
            # runs beside the routed GEMMs, and ``main`` waits for ``side`` before that kernel.
            if side is not None:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    shared = self.shared_expert(x)
            else:
                shared = self.shared_expert(x)
            return super().forward(x, gated_shared=(shared, gate_w, side))
        if side is None:
            out = super().forward(x)
            shared = self.shared_expert(x)
            gate = torch.sigmoid(self.shared_expert_gate(x))
        else:
            # The shared expert and its gate read only ``x``. They run on ``side`` while the
            # routed experts run on ``main``; ``main`` waits for ``side`` before the add.
            # Inside a CUDA-graph capture the wait puts ``side`` into the same capture.
            side.wait_stream(main)
            with torch.cuda.stream(side):
                shared = self.shared_expert(x)
                gate = torch.sigmoid(self.shared_expert_gate(x))
            out = super().forward(x)
            main.wait_stream(side)
        # One `addcmul` launch for the gated add, in place of a `mul` and an `add`.
        return torch.addcmul(out, gate, shared)


class Qwen3XDecoderLayer(nn.Module):
    """One layer: linear or full attention, then the MoE, each behind a zero-centred norm."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        kinds = layer_kinds(config)
        self.kind = kinds[layer_idx]
        if self.kind == FULL:
            self.self_attn = Qwen3XGatedAttention(config, layer_idx,
                                                  kv_index=kinds[:layer_idx].count(FULL))
        else:
            self.linear_attn = Qwen3XGatedDeltaNet(config, layer_idx,
                                                   state_index=kinds[:layer_idx].count(LINEAR))
        self.mlp = Qwen3XSparseMoeBlock(config, layer_idx)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=eps)

    def forward(self, hidden_states, residual, positions, kv_cache, slot_mapping, block_table,
                seq_lens, query_start_loc, num_decodes, num_prefills, rotary, max_seq_len,
                store, rows, spec_verify_mask=None, num_verify=0, verify_split_plan=None):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.kind == FULL:
            attn_kw = (
                {"verify_split_plan": verify_split_plan}
                if verify_split_plan is not None else {}
            )
            hidden_states = self.self_attn(hidden_states, positions, kv_cache, slot_mapping,
                                           block_table, seq_lens, query_start_loc,
                                           num_decodes, num_prefills, rotary, max_seq_len,
                                           spec_verify_mask, num_verify, **attn_kw)
        else:
            hidden_states = self.linear_attn(hidden_states, store, rows)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


def rotary_dim_of(config) -> int:
    """Dims RoPE turns: ``head_dim * partial_rotary_factor`` (64 of 256 on Qwen3.6)."""
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    rp = getattr(config, "rope_parameters", None) or {}
    factor = rp.get("partial_rotary_factor") if isinstance(rp, dict) else None
    factor = factor if factor is not None else getattr(config, "partial_rotary_factor", 1.0)
    return int(head_dim * float(factor or 1.0))


def _check_rope(config) -> None:
    """Text-only positions make the three mRoPE sections turn by the same position, which is
    plain 1-D RoPE; anything but the default rope type is not built."""
    rp = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    rope_type = rp.get("rope_type", rp.get("type", "default")) if isinstance(rp, dict) else "default"
    if rope_type not in ("default", "mrope"):
        raise NotImplementedError(f"Qwen3.5-MoE rope_type {rope_type!r} is not built")


# ----------------------------------------------------------------------------- model

class TndQwen3XMoeForCausalLM(TndLlamaForCausalLM):
    """The Qwen3.5/3.6-MoE text tower on one GPU (see the module docstring).

    Embedding, final norm placement, lm_head, ``compute_logits`` and ``sample_indices`` are
    `TndLlamaForCausalLM`'s. The KV pool holds the full-attention layers only
    (``kv_pool_layers``); the linear layers' state lives in `LinearStateStore`."""

    #: The engine must hand out request slots (`GenerationModelRunner.needs_request_slots`).
    keeps_request_state = True
    #: The runner hands each eager forward its batch's host ``(query_start_loc, positions)``
    #: (`GenerationModelRunner._hand_host_inputs` sets ``_host_rows``, clears it after), so
    #: `StepRows` reads nothing back from the device (H5). None: `StepRows` reads them.
    takes_host_rows = True
    _host_rows = None
    _host_verify_mask = None
    #: True while `PrefillCUDAGraphRunner` runs its warm-up and capture forwards: the prompt
    #: rows are in the prompt graph's layout (`StepRows._graph_rows`). The runner sets it on
    #: any model; only this one reads it.
    prompt_graph_rows = False
    #: The engine builds each step's slot owner table (`BatchAssembler::place_slot_owner`,
    #: ``batch["slot_owner"]``) and `bind_request_slots` takes it as is (H6a). The runner turns
    #: the table on (`GenerationModelRunner.needs_slot_owner_table`).
    takes_slot_owner = True
    #: Fail-closed gate for speculative verify admission: a caller must explicitly call
    #: `enable_spec_verify_rollback(True)` once it wires `rollback_spec_verify` after
    #: every verify step; otherwise `forward` refuses verify rows so rejected draft tokens
    #: can never stay silently baked into GDN conv/recurrent state.
    _spec_verify_rollback_wired = False
    #: Why prefix caching is off for this model (`prefix_caching_refusal`).
    _PREFIX_REFUSAL = (
        "the linear-attention layers keep a per-request state that a prefix-cache hit cannot "
        "restore: a request starting past position 0 would run from a zero state")

    @property
    def prefix_caching_refusal(self) -> str | None:
        """Why prefix caching is off for this model (serve.py and llm.py read it), or None.
        None only when state checkpoints are on, their planes are allocated and an entry
        point has handed the model the engine that saves and restores them
        (`attach_state_checkpoint_engine`, `declare_state_checkpoint_entry`). Any other
        state refuses: a hit would start a request past position 0 from a zero state."""
        if self._checkpoints is not None and self._checkpoint_entry_ready:
            return None
        return self._PREFIX_REFUSAL

    def __init__(self, config):
        nn.Module.__init__(self)
        qwen3_x_moe_config_view(config)
        _check_rope(config)
        if _tp_geometry(config) is not None:
            raise RuntimeError("Qwen3.5-MoE under tensor parallelism is not built; serve it on "
                               "one GPU")
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.tp = None
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_heads = int(getattr(config, "num_key_value_heads", self.num_heads))
        self.kinds = layer_kinds(config)
        self.kv_pool_layers = self.kinds.count(FULL)
        self.num_linear_layers = self.kinds.count(LINEAR)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList([Qwen3XDecoderLayer(config, i)
                                     for i in range(self.num_layers)])
        self.norm = ZeroCenteredRMSNorm(self.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        self.rotary = RotaryEmbedding(rotary_dim_of(config),
                                      int(getattr(config, "max_position_embeddings", 131072)),
                                      resolve_rope_theta(config))
        self._state: LinearStateStore | None = None
        self._checkpoints: StateCheckpointPlanes | None = None
        self._edge_saves: list = []               # this step's `EdgeSave`s not yet handed out
        self._edge_static = None                  # a prompt graph's (plane, tokens) per row
        self._edge_static_set = False             # the last replay's tensors named a save
        #: Planes allocated; the count C++ gets from `set_state_checkpoints` (0: checkpoints off).
        self.state_checkpoint_planes = 0
        self._checkpoint_entry_ready = False      # `declare_state_checkpoint_entry`
        self._checkpoints_wired = False           # `attach_state_checkpoint_engine`
        self._checkpoint_engine = None            # the engine `undo_missed_restores` calls
        self._spec_verify_rollback_wired = False  # `enable_spec_verify_rollback`
        self._dense_fp8 = False                   # `DenseFp8Residency.finalize` installed layers

    def dense_fp8_residency(self, device, fp8q=None):
        """``(DenseFp8Residency or None, reason)`` for this load (`model_loader` calls it once,
        before the weight walk). The rule is `dense_fp8_decision`; a model whose dense shapes are
        not whole 128 x 128 blocks also stays bf16."""
        on, reason = dense_fp8_decision(self.config, device)
        refusal = _dense_fp8_shape_refusal(self) if on else ""
        if refusal:
            on, reason = False, refusal
        if not on:
            return None, reason
        return DenseFp8Residency(self, device), f"{reason}; W8A8 at every row count"

    def warm_dense_fp8(self, max_rows: int) -> str | None:
        """Run every dense FP8 layer shape at the row counts a step can bring, 1 .. ``max_rows``
        (the runner's step token cap), before the server is ready. Returns the log line, or None
        when there is nothing to warm.

        DeepGEMM chooses a kernel config from the row count and compiles it the first time the
        process meets it, so a served step at a new row count would stall on a compile. The rule
        is `tnd.startup_cache.warmed_rows`: on a cache miss every row count runs once, with
        DeepGEMM printing its configs, and the row counts that brought a config not met earlier
        are kept; a hit runs only those. So the compile count is one per distinct (shape, config,
        quantiser Triton class), read from DeepGEMM, not a list. The decode graph buckets lie in
        1 .. ``max_rows`` and their graph warm-up already ran them eagerly. Rank-local: no
        collective. A failure is logged and the first eager call compiles that config."""
        if not getattr(self, "_dense_fp8", False) or not torch.cuda.is_available():
            return None
        layers = _dense_fp8_warm_layers(self)
        rows = int(max_rows)
        if not layers or rows < 1:
            return None
        import time

        from tnd import startup_cache as sc
        dev = layers[0].weight.device
        if torch.cuda.is_current_stream_capturing():
            logger.warning("Qwen3.5/3.6 dense FP8 warm-up: called inside a CUDA-graph capture; "
                           "skipped, so a served step may compile a DeepGEMM config")
            return None
        t0 = time.perf_counter()
        calls = kept = 0
        try:
            with torch.inference_mode():
                kmax = max(m.in_features for m in layers)
                x = torch.zeros(rows, kmax, dtype=torch.bfloat16, device=dev)
                for lay in layers:
                    xs = x[:, :lay.in_features]

                    def call(t, xs=xs, lay=lay):
                        lay(xs[:t])
                    got = sc.warmed_rows(
                        "qwen3x_dense_fp8_warm",
                        {"N": lay.out_features, "K": lay.in_features, "rows": [1, rows]},
                        range(1, rows + 1), call,
                        code=[__file__, "tnd.startup_cache", "tnd.kernels.deepgemm_ops",
                              "tnd.kernels.v4_fp8_linear"],
                        device=dev, describe=f"[{lay.out_features}, {lay.in_features}]")
                    calls += got["called"]
                    kept += len(got["rows"])
                del x
            torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001 -- each config then compiles on its first call
            logger.warning("Qwen3.5/3.6 dense FP8 warm-up: stopped (%s: %s); a served step may "
                           "compile a DeepGEMM config", type(e).__name__, e)
            return None
        line = (f"Qwen3.5/3.6 dense FP8 warm-up (DeepGEMM): {len(layers)} shapes "
                f"{[(m.out_features, m.in_features) for m in layers]}, rows 1..{rows}, "
                f"{kept} row counts bring a distinct kernel config, {calls} calls, "
                f"{time.perf_counter() - t0:.1f} s")
        logger.info("%s", line)
        return line

    def attach_tp_group(self, group) -> None:
        raise RuntimeError("Qwen3.5-MoE under tensor parallelism is not built")

    def kv_cache_spec(self, block_size: int, *, dtype, kv_dtype=None, num_kv_heads=None,
                      head_dim=None, num_layers=None, **_unused):
        """Keys and values of the full-attention layers in the block pool, and the linear
        layers' conv and recurrent state per request (`hybrid_linear_cache_spec`). FP8 KV is
        refused here, at runner start."""
        if kv_dtype is not None and kv_dtype not in (torch.float16, torch.bfloat16,
                                                     torch.float32):
            raise ValueError(
                "--kv-cache-dtype fp8_e4m3fn does not serve Qwen3.5/3.6-MoE: the pool holds the "
                "full-attention layers only and no parity test covers their calibrated fp8 "
                "scales. Serve it with --kv-cache-dtype auto.")
        spec = hybrid_linear_cache_spec(self.config, num_kv_heads=num_kv_heads or self.num_kv_heads,
                                        head_dim=head_dim or self.head_dim, dtype=dtype,
                                        kv_dtype=kv_dtype)
        if state_checkpoints_requested():
            # The checkpoint plane's lanes (``planes`` space, 0 bytes a block): the plane pool
            # the spec prices (`plane_bytes`) is the one `allocate_request_state` allocates.
            from tnd.kv_spec import CacheSpec
            spec = CacheSpec(spec.family, spec.lanes + self.state_checkpoint_spec(dtype).lanes)
        return spec

    def allocate_request_state(self, slots: int, device, *, block_size: int) -> LinearStateStore:
        """Allocate the linear layers' state for ``slots`` request slots (the runner's max
        batch size), once, before the KV pool is sized, so the sizing sees it as used.
        ``block_size`` is the KV block size: a row finds its slot by the block of its last
        token (`LinearStateStore`)."""
        cfg = self.config
        dtype = self.embed_tokens.weight.dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.bfloat16
        # The start-up memory probe runs a two-prompt step whose rows take slots 0 and 1
        # (`req_indices`), so a one-row server still needs two.
        slots = max(int(slots), 2)
        need = linear_state_store_rows(slots) * linear_state_bytes_per_request(
            cfg, torch.empty((), dtype=dtype).element_size())
        if str(device).startswith("cuda") and torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(torch.device(device))
            if need > free:
                raise RuntimeError(
                    f"Qwen3.5-MoE: the linear-attention state for {slots} request slots and a trash row needs "
                    f"{need / 2**30:.1f} GiB ({linear_state_bytes_per_request(cfg) / 2**20:.1f} "
                    f"MiB a slot) and the GPU has {free / 2**30:.1f} GiB free after the weights. "
                    "Lower --max-num-seqs, or let auto-config choose it (it prices the state per "
                    "row)")
        kd = int(cfg.linear_key_head_dim) * int(cfg.linear_num_key_heads)
        vd = int(cfg.linear_value_head_dim) * int(cfg.linear_num_value_heads)
        self._state = LinearStateStore(
            layers=self.num_linear_layers, slots=slots, conv_dim=2 * kd + vd,
            conv_k=int(cfg.linear_conv_kernel_dim), value_heads=int(cfg.linear_num_value_heads),
            key_dim=int(cfg.linear_key_head_dim), value_dim=int(cfg.linear_value_head_dim),
            conv_dtype=dtype, device=device, block_size=block_size)
        if state_checkpoints_requested():
            # Planes are allocated here, before the KV pool is sized, so the sizing sees them
            # as used memory; the count is the one `attach_state_checkpoint_engine` gives C++.
            from tnd.kv_spec import plane_bytes
            free = None
            if str(device).startswith("cuda") and torch.cuda.is_available():
                free = torch.cuda.mem_get_info(torch.device(device))[0]
            per_plane = plane_bytes(self.state_checkpoint_spec(dtype), 1)
            # The KV bytes one token holds in the block pool: the full-attention layers only,
            # the number every pool sizer divides by (`CacheSpec.bytes_per_block`).
            kv_per_token = hybrid_linear_cache_spec(
                cfg, num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
                dtype=dtype).bytes_per_block(block_size) // int(block_size)
            planes, why = derive_state_checkpoint_planes(slots, per_plane, free, kv_per_token)
            if planes > 0:
                self.allocate_state_checkpoints(planes)
                logger.info("Qwen3.5-MoE state checkpoints: %d planes x %.1f MiB = %.2f GiB "
                            "outside the KV pool (%s)", planes, per_plane / 2**20,
                            planes * per_plane / 2**30, why)
            else:
                logger.warning("Qwen3.5-MoE state checkpoints requested (%s=1) but no plane fits "
                               "(%s): prefix caching stays refused", STATE_CHECKPOINTS_ENV, why)
        if _FLAT_VERIFY_LOAD[0] > 0:
            # The runner asked for flattened speculative verify (`flat_verify_load`): the tuple
            # buffers are allocated here, before the KV pool is sized, so the sizing sees them.
            self.enable_flat_spec_verify(_FLAT_VERIFY_LOAD[0])
        self._merge_gdn_projections()
        return self._state

    def _merge_gdn_projections(self) -> None:
        """Build every Gated DeltaNet layer's merged input projection now, before the KV pool is
        sized. Each merge holds one layer's four weights twice for the length of the copy (50.6 MB
        at Qwen3.6 bf16), and the memory pricer does not count that; done here, the transient
        comes and goes before the pool takes the free memory. It also keeps the merge out of graph
        capture, where `_merged_in_proj` raises. A no-op when the fused decode is off or the layers
        are not on a GPU."""
        if not _GDN_FUSED_DECODE:
            return
        merged = 0
        for layer in self.layers:
            attn = getattr(layer, "linear_attn", None)
            if attn is None or not attn.in_proj_b.weight.is_cuda:
                continue
            if attn._merged_in_proj() is not None:
                merged += 1
        if not merged:
            return
        fp8 = sum(1 for layer in self.layers
                  if getattr(getattr(layer, "linear_attn", None), "in_proj_qkvz", None) is not None)
        if fp8:
            logger.info("Qwen3.5-MoE: %d Gated DeltaNet layers run two input GEMMs per decode "
                        "step: qkv|z in FP8 (in_proj_qkvz) and b|a merged in bf16 "
                        "(TND_GDN_FUSED_DECODE=0 keeps three)", merged)
        else:
            logger.info("Qwen3.5-MoE: merged the input projections of %d Gated DeltaNet layers "
                        "(one GEMM per decode step; TND_GDN_FUSED_DECODE=0 keeps four)", merged)

    def state_checkpoint_spec(self, dtype=None):
        """The cache spec of one state checkpoint plane (`linear_state_checkpoint_lanes`):
        `tnd.kv_spec.plane_kind` of it is ``state_checkpoint`` and `plane_bytes` prices one
        plane, the number that sizes the plane pool."""
        if dtype is None:
            dtype = self.embed_tokens.weight.dtype
            if dtype not in (torch.float16, torch.bfloat16, torch.float32):
                dtype = torch.bfloat16
        return _state_checkpoint_cache_spec(self.config, dtype)

    def allocate_state_checkpoints(self, num_planes: int) -> StateCheckpointPlanes | None:
        """Allocate ``num_planes`` checkpoint planes on the state store's device, once, after
        `allocate_request_state` and with the count C++ got from `set_state_checkpoints`.
        0 keeps checkpoints off: nothing is allocated and the save and restore calls return
        at once."""
        if self._state is None:
            raise RuntimeError("Qwen3.5-MoE: allocate_state_checkpoints before "
                               "allocate_request_state")
        self._checkpoints = (StateCheckpointPlanes(self._state, int(num_planes),
                                                   ssm_dtype=state_plane_dtype(self.config))
                             if int(num_planes) > 0 else None)
        self.state_checkpoint_planes = self._checkpoints.num_planes if self._checkpoints else 0
        return self._checkpoints

    def declare_state_checkpoint_entry(self) -> None:
        """An entry point (`tnd.serve`) that will call `attach_state_checkpoint_engine` and the
        step hook (`copy_state_checkpoints_for_batch`) says so before it decides prefix caching, so
        `prefix_caching_refusal` lifts. An entry that never calls it keeps prefix caching
        refused, whatever the switch says."""
        self._checkpoint_entry_ready = True

    def attach_state_checkpoint_engine(self, engine, block_size: int) -> bool:
        """Give C++ the plane count (``engine.set_state_checkpoints``), after which every batch
        the engine builds names its saves and restores (``ckpt_save_plane``,
        ``ckpt_restore_plane``) and the step hook copies them. The engine is kept for one call
        only: `undo_missed_restores` rewinds a request whose restore missed
        (``engine.undo_failed_rows``). Before any request is added. False (nothing done) with checkpoints off.
        ``block_size`` is checked only."""
        if self._checkpoints is None:
            return False
        if int(block_size) <= 0:
            raise ValueError(f"attach_state_checkpoint_engine: block_size must be > 0, "
                             f"got {block_size!r}")
        engine.set_state_checkpoints(self.state_checkpoint_planes)
        self._checkpoint_engine = engine
        self._checkpoints_wired = True
        why = self._edge_saves_refusal(engine, int(block_size))
        if why is None:
            engine.set_state_edge_saves(DELTA_CHUNK)
        logger.info("state checkpoints: a prompt's last tokens %s", (
            "run in one step, and the step saves the state inside the row" if why is None
            else f"run as a step of their own, so the state can be saved before it ({why})"))
        return True

    def _edge_saves_refusal(self, engine, block_size: int) -> str | None:
        """Why a prompt row cannot save its state part-way (`EdgeSave`), or None when it can.
        C++ then keeps cutting the prompt's end into a step of its own."""
        if not hasattr(engine, "set_state_edge_saves"):
            return "this engine build has no set_state_edge_saves"
        if DELTA_CHUNK % block_size:
            return f"a {block_size}-token block does not divide the {DELTA_CHUNK}-token chunk"
        on_kernels = self._state.ssm.is_cuda or _GDN_KERNELS_ON_CPU
        if not on_kernels or _gdn_kernels() is None:
            return "the linear layers do not run the GDN kernels"
        if self._state.conv.dtype == torch.float16:
            return "the kernels return part-way states in fp16, a plane holds bf16"
        return None

    def _host_tier_planes(self) -> StateCheckpointPlanes | None:
        """The planes the KV host tier copies: the allocated ones, once an entry point has
        declared it wires them (`declare_state_checkpoint_entry`, which runs before the tier
        is built). Planes no entry wires get no host slots, so no host RAM is pinned for them."""
        return self._checkpoints if self._checkpoint_entry_ready else None

    def host_tier_tensors(self) -> dict:
        """The tensors the KV host tier copies besides the block pool, by index space
        (`tnd.kv_host_tier.pool_tensors_for`): ``{"planes": [conv, ssm]}``, one plane per
        row of the block axis (axis 1 of both). ``{}`` with checkpoints off or unwired. The
        host tier gives them its own host slots, so a state checkpoint outlives its device
        plane."""
        planes = self._host_tier_planes()
        if planes is None:
            return {}
        from tnd.kv_host_tier import PoolTensor
        return {"planes": [PoolTensor("state_checkpoint.conv", lambda: planes.conv, axis=1),
                           PoolTensor("state_checkpoint.ssm", lambda: planes.ssm, axis=1)]}

    def host_tier_tags(self) -> dict:
        """The tag the host tier carries with each plane, by index space: ``{"planes":
        StateCheckpointPlanes.tokens}``, the live array. The tier reads it when it spills a
        plane (the host slot keeps the plane's token count) and writes it when it restores
        one (the plane reads as saved at that count), so `copy_in` accepts a restored plane
        only at the position its host copy was saved at. ``{}`` as `host_tier_tensors`."""
        planes = self._host_tier_planes()
        return {} if planes is None else {"planes": planes.tokens}

    def host_tier_plane_session(self) -> tuple[int, str]:
        """``(tokens, why)``: the length of one session the host tier sizes its plane slots
        for, one plane per session its blocks hold (`CHECKPOINT_SESSION_TOKENS`, and where
        that number came from)."""
        return CHECKPOINT_SESSION_TOKENS, (
            f"{CHECKPOINT_SESSION_TOKENS} tokens is the p50 prompt of the agent-session cells "
            "of the 2026-12-16 run (1x H200); other workloads are UNMEASURED")

    def host_tier_spec(self, kv_cache):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for Qwen3.5/3.6 hybrid models.

        Combines the dense full-attention block pool with wired linear-state
        checkpoint planes and their token-count tags (`StateCheckpointPolicy`).
        Preserves `host_tier_tensors`, `host_tier_tags`, and
        `host_tier_plane_session` for existing callers."""
        if kv_cache is None or getattr(kv_cache, "cache", None) is None:
            raise ValueError(
                "TndQwen3XMoeForCausalLM.host_tier_spec requires a live kv_cache with a block pool"
            )
        from tnd.kv_host_tier import HostTierSpec, StateCheckpointPolicy, dense_pool_tensors
        spaces = {"blocks": dense_pool_tensors(kv_cache)}
        extra = self.host_tier_tensors()
        plane_policy = None
        if extra.get("planes"):
            spaces["planes"] = list(extra["planes"])
            tags = self.host_tier_tags()
            toks, why = self.host_tier_plane_session()
            plane_policy = StateCheckpointPolicy(
                tags=tags["planes"],
                session_tokens=int(toks),
                session_why=why,
            )
        space = getattr(kv_cache, "space", None)
        mapped = (lambda: space.blocks) if getattr(space, "blocks", None) is not None else None
        logical = int(kv_cache.num_blocks) if getattr(kv_cache, "num_blocks", None) else None
        return HostTierSpec(
            family="dense",
            spaces=spaces,
            logical_gpu_blocks=logical,
            mapped_blocks=mapped,
            plane_policy=plane_policy,
        )

    def copy_state_checkpoints_for_batch(self, batch: dict,
                                         misses: list | None = None) -> tuple[int, int]:
        """Before a served step's forward, after `bind_request_slots`: copy the state
        checkpoints the scheduler named in the batch. Returns ``(saved, restored)``.

        The scheduler decides both, and this calls no engine method (H6 lane G):

        * ``ckpt_save_plane[row] >= 0`` (H6c): the request's last prompt row ended on a block
          edge, this row starts there, and C++ attached the plane (`checkpoint_block`). Before
          this forward the row's slot holds the state after exactly that many tokens, so it
          is copied into the plane.
        * ``ckpt_restore_plane[row] >= 0`` (H6b): the row is a prefix hit's first step, and
          C++ holds the plane from admission until the step folds. The plane is copied into
          the row's slot. A plane saved at another token count is a miss: the cached prefix is
          already skipped, and a zero state would give wrong tokens. With ``misses`` a list,
          the hook appends ``(req_id, scheduled_tokens)`` for each missed row and goes on (the
          runner then rewinds those rows, `undo_missed_restores`); without it, a miss raises.

        Saves run before restores, so a plane saved and restored in one batch reads the saved
        state. Only rows that name a plane are visited. A served batch of a wired model
        without the two fields raises: a hit would otherwise run from a stale slot."""
        if self._checkpoints is None or not self._checkpoints_wired:
            return 0, 0
        n = int(batch.get("num_reqs", 0) or 0)
        if n == 0:
            return 0, 0
        saves, restores = batch.get("ckpt_save_plane"), batch.get("ckpt_restore_plane")
        if saves is None or restores is None:
            raise RuntimeError(
                "Qwen3.5-MoE state checkpoints are wired, but the served batch carries no "
                "ckpt_save_plane / ckpt_restore_plane: the engine that built it has state "
                "checkpoints off, so its hits and saves would not match the model's planes")
        saves, restores = np.asarray(saves[:n]), np.asarray(restores[:n])
        save_rows, restore_rows = np.flatnonzero(saves >= 0), np.flatnonzero(restores >= 0)
        self._edge_saves = self._edge_saves_of(batch, n)
        if len(save_rows) == 0 and len(restore_rows) == 0:
            return 0, 0
        qsl, pos = np.asarray(batch["query_start_loc"]), np.asarray(batch["positions"])
        slots, ids = np.asarray(batch["req_slots"]), batch["req_ids"]
        planes = self._checkpoints
        with torch.inference_mode():
            for i in save_rows:
                self._state.flat_settle(int(slots[i]))   # a pending verify fold first
                planes.copy_out(self._state, int(saves[i]), int(slots[i]), int(pos[qsl[i]]))
            for i in restore_rows:
                start = int(pos[qsl[i]])
                self._state.flat_drop(int(slots[i]))
                if not planes.copy_in(self._state, int(restores[i]), int(slots[i]), start):
                    if misses is not None:
                        misses.append((int(ids[i]), int(qsl[i + 1] - qsl[i])))
                        # The row runs on a state nobody reads: it must not reach a plane.
                        self._edge_saves = [e for e in self._edge_saves if e.from_end != n - i]
                        continue
                    raise RuntimeError(
                        f"Qwen3.5-MoE: request {int(ids[i])} hit the prefix cache at token "
                        f"{start} and the scheduler named plane {int(restores[i])}, but that "
                        f"plane does not hold the state at token {start}; the hit skipped "
                        "those tokens, so the request cannot run")
        return len(save_rows), len(restore_rows) - (len(misses) if misses else 0)

    def _edge_saves_of(self, batch: dict, n: int) -> list:
        """The saves the scheduler placed inside this step's prompt rows (`EdgeSave`), from
        ``ckpt_edge_plane`` and ``ckpt_edge_tokens``. Each named plane reads as empty until
        the forward has written it (``tokens[plane] = -1``)."""
        named = batch.get("ckpt_edge_plane")
        if named is None:
            return []
        named = np.asarray(named[:n])
        found = np.flatnonzero(named >= 0)
        if len(found) == 0:
            return []
        tokens = np.asarray(batch["ckpt_edge_tokens"][:n])
        qsl, pos = np.asarray(batch["query_start_loc"]), np.asarray(batch["positions"])
        out = []
        for i in found:
            plane, tok, length = int(named[i]), int(tokens[i]), int(qsl[i + 1] - qsl[i])
            if (plane >= self._checkpoints.num_planes or tok <= 0 or tok >= length
                    or tok % DELTA_CHUNK):
                raise RuntimeError(
                    f"Qwen3.5-MoE: the scheduler asked for the state after {tok} of a row's "
                    f"{length} tokens in plane {plane}; a save needs a multiple of "
                    f"{DELTA_CHUNK} below the row's length and one of "
                    f"{self._checkpoints.num_planes} planes")
            self._checkpoints.tokens[plane] = -1
            out.append(EdgeSave(n - int(i), plane, tok, int(pos[qsl[i]]), length))
        return out

    def _take_edge_saves(self, host_rows) -> list:
        """The step's saves whose row is in this forward, as ``(EdgeSave, row)``. They are
        handed out once. ``host_rows``: the forward's ``(query_start_loc, positions)``."""
        if not self._edge_saves:
            return []
        qsl, pos = np.asarray(host_rows[0]), np.asarray(host_rows[1])
        r = int(qsl.shape[0]) - 1
        taken, left = [], []
        for e in self._edge_saves:
            i = r - e.from_end
            here = (i >= 0 and int(qsl[i + 1] - qsl[i]) == e.length
                    and int(pos[qsl[i]]) == e.start)
            (taken if here else left).append((e, i) if here else e)
        self._edge_saves = left
        return taken

    def _hand_edge_saves(self, rows: StepRows, taken: list) -> None:
        """Give ``rows`` the saves of this forward: the eager step's list, or a prompt graph's
        static device tensors, which `before_prompt_graph` rewrites for each replay."""
        if self._checkpoints is None:
            return
        rows.edge_planes = self._checkpoints
        if not rows.graph:
            rows.edge_rows = [(i - rows.num_decodes, e.plane, e.tokens) for e, i in taken]
        elif rows.start_pos.is_cuda or _GDN_KERNELS_ON_CPU:
            n = int(rows.start_pos.shape[0])
            if self._edge_static is None or self._edge_static[0].shape[0] != n:
                dev = rows.start_pos.device
                self._edge_static = (
                    torch.full((n,), self._checkpoints.trash, dtype=torch.int64, device=dev),
                    torch.zeros(n, dtype=torch.int64, device=dev))
                self._edge_static_set = False
            rows.edge_graph = self._edge_static

    def _set_graph_edge_saves(self, taken: list) -> None:
        """Before a replay: write this step's saves into the graph's static tensors. A step
        with no save writes only when the replay before it had one."""
        if self._edge_static is None or not (taken or self._edge_static_set):
            return
        n = int(self._edge_static[0].shape[0])
        host = torch.zeros(2, n, dtype=torch.int64)
        host[0] = self._checkpoints.trash
        for e, i in taken:
            host[0, i], host[1, i] = e.plane, e.tokens
        if self._edge_static[0].is_cuda:
            host = host.pin_memory()
        for static, row in zip(self._edge_static, host):
            static.copy_(row, non_blocking=True)
        self._edge_static_set = bool(taken)

    def _mark_edge_saves(self, taken: list) -> None:
        """The forward that writes these planes is queued: they now read as saved."""
        for e, _ in taken:
            self._checkpoints.tokens[e.plane] = e.start + e.tokens
            self._checkpoints.saved += 1

    def undo_missed_restores(self, misses: list) -> None:
        """Rewind the rows whose restore missed (`copy_state_checkpoints_for_batch`) through
        ``engine.undo_failed_rows(ids, scheduled_tokens, requeue=2)`` (2 = a restore missed, 
        `SchedulerCore::kUndoRestoreMiss`): C++ takes the step's tokens back, removes only
        these rows from the step, and the request recomputes from token 0. An out-of-memory
        retry uses 1, which keeps a good restore plane.
        Raises when the attached engine has no ``undo_failed_rows``: nothing else can rewind
        the request."""
        engine = getattr(self, "_checkpoint_engine", None)
        undo = getattr(engine, "undo_failed_rows", None)
        if undo is None:
            raise RuntimeError(
                f"Qwen3.5-MoE: {len(misses)} state restore(s) missed (request ids "
                f"{[m[0] for m in misses]}) and the attached engine has no undo_failed_rows "
                "to rewind them")
        undo(np.asarray([m[0] for m in misses], dtype=np.uint64),
             np.asarray([m[1] for m in misses], dtype=np.int32),
             np.full(len(misses), 2, dtype=np.uint8))

    def save_state_checkpoint(self, engine, req_idx: int, slot: int, num_tokens: int,
                              turn_end: bool = False) -> int:
        """Checkpoint the request's linear state at the hash-aligned boundary ``num_tokens``
        (`StateCheckpointPlanes.save`). Returns the plane id, or -1 on a miss or with
        checkpoints off. Call it after the step that ended at ``num_tokens``."""
        if self._checkpoints is None:
            return -1
        with torch.inference_mode():
            return self._checkpoints.save(self._state, engine, req_idx, slot, num_tokens,
                                          turn_end)

    def restore_state_checkpoint(self, engine, req_idx: int, slot: int, num_tokens: int) -> bool:
        """Put the checkpoint at ``num_tokens`` back into the request's slot and release
        C++'s hold (`StateCheckpointPlanes.restore`). False: a miss, the slot is untouched
        (or checkpoints are off). Call it before the request's first step, after its slot is
        bound."""
        if self._checkpoints is None:
            return False
        with torch.inference_mode():
            return self._checkpoints.restore(self._state, engine, req_idx, slot, num_tokens)

    def step_transient_bytes(self, decode_rows: int, prefill_lens=(),
                             continuing_prefills: int = 0) -> int:
        """`step_transient_bytes` for this model's dtype and MoE tile (the start-up
        mixed-route pricer's budget)."""
        dtype = self.embed_tokens.weight.dtype
        T = int(decode_rows) + sum(int(x) for x in prefill_lens)
        cfg = self.config
        block_m = 1
        # Only the SDPA math path (a CPU run, fp32) allocates the prompt's L x L scores. On CUDA
        # at fp16 or bf16 the prompt attention is FlashInfer's paged prefill (fa3 on sm_90 in
        #), else `flash_attn_varlen_func`, else torch's fused SDPA kernel
        # for a causal call with no mask. None of them allocates the scores, so the model
        # needs no backend flag. The third is read from torch's source, not run on a GPU.
        weight = self.embed_tokens.weight
        cuda_half = weight.is_cuda and dtype in (torch.float16, torch.bfloat16)
        scores = not cuda_half
        # The linear layers' kernel branch (`Qwen3XGatedDeltaNet.forward`) runs on CUDA tensors
        # when Triton imports (`_gdn_kernels`). Then a layer allocates what the kernels do, not
        # the torch path's temporaries (`_gdn_triton_bytes`). fp32 keeps the torch path's bound.
        gdn_triton = cuda_half and _gdn_kernels() is not None
        if weight.is_cuda:
            from tnd.kernels.fused_moe_triton import get_default_config
            block_m = int(get_default_config(
                max(1, T), int(cfg.num_experts), int(cfg.moe_intermediate_size),
                int(cfg.hidden_size), int(cfg.num_experts_per_tok))["BLOCK_SIZE_M"])
        return step_transient_bytes(
            cfg, decode_rows=decode_rows, prefill_lens=prefill_lens,
            continuing_prefills=continuing_prefills,
            dtype_bytes=torch.empty((), dtype=dtype).element_size(),
            moe_block_m=block_m, attention_scores=scores, gdn_triton=gdn_triton,
            dense_fp8=self._dense_fp8)["total"]

    def bind_request_slots(self, block_table, req_slots, starts=None, lens=None,
                           moved=None, owner=None) -> None:
        """`GenerationModelRunner._bind_request_slots`: record each row's slot by the KV block
        of its last token this step (``starts + lens - 1``; `LinearStateStore`). A row starting
        at position 0 is reset in the forward. ``owner`` is the engine's slot owner table
        (``batch["slot_owner"]``, `takes_slot_owner`), when the batch carries one."""
        if self._state is None:
            raise RuntimeError("Qwen3.5-MoE: bind_request_slots before allocate_request_state")
        self._state.bind(block_table, req_slots, starts, lens, owner=owner)

    def before_prompt_graph(self, positions, slot_mapping, block_table, host_rows) -> None:
        """`PrefillCUDAGraphRunner.run` calls this before each replay, with the real rows only
        (the leading tokens and rows of its static buffers, and their host bounds and
        positions). A replay allocates nothing and cannot fail part-way, but a later part of
        the step can run out of memory (the decode half, the sampler). `recover_after_oom`
        then puts back the state of every prompt row that continued one, so the graph's real
        rows that continue a state are saved here, as an eager prompt forward saves them
        (`LinearStateStore.save`). Skipped when no row continues: one host test."""
        store = self._state
        if store is None:
            return
        # A replay allocates nothing and cannot fail part-way, so the planes read as saved here.
        taken = self._take_edge_saves(host_rows)
        self._set_graph_edge_saves(taken)
        self._mark_edge_saves(taken)
        qsl_h, pos_h = np.asarray(host_rows[0]), np.asarray(host_rows[1])
        if not (pos_h[qsl_h[:-1]] > 0).any():
            return
        n = int(qsl_h.shape[0]) - 1
        rows = StepRows(store, positions, slot_mapping, block_table, None, 0, n,
                        host_rows=host_rows)
        store.save(rows.continuing)

    def begin_served_step(self) -> None:
        """`GenerationModelRunner.forward` / `forward_launch` call this before anything in the
        step can allocate: the previous step's saved slots are no longer needed."""
        self._edge_saves = []
        if self._state is not None:
            self._state.begin_step()

    #: The model verifies drafts as flat one-token decode rows (`FlatVerify`), once
    #: `enable_flat_spec_verify` ran. Not `handles_spec_verify`: that also gates MTP drafting.
    flat_spec_verify = True

    def enable_flat_spec_verify(self, spec_tokens: int, max_rows: int | None = None) -> int:
        """Allocate the flat-verify tuple buffers for ``spec_tokens`` drafts a row, once,
        before any graph capture (`allocate_request_state` calls it when the runner asked,
        `flat_verify_load`). ``max_rows``: the decode rows a step can carry, default
        ``slots x (spec_tokens + 1)``. Returns the bytes allocated."""
        store = self._state
        if store is None:
            raise RuntimeError("Qwen3.5-MoE: enable_flat_spec_verify before allocate_request_state")
        if store.flat is None:
            rows = max_rows if max_rows is not None else store.slots * (int(spec_tokens) + 1)
            store.flat = FlatVerify(store, spec_tokens, rows)
            logger.info("Qwen3.5-MoE flat speculative verify: K=%d, %d flat rows, %.2f GiB "
                        "of tuple buffers (%.2f MiB a slot)", int(spec_tokens), store.flat.max_rows,
                        store.flat.memory_bytes() / 2**30,
                        store.flat.memory_bytes() / max(1, store.slots + 1) / 2**20)
        return store.flat.memory_bytes()

    @property
    def flat_spec_verify_on(self) -> bool:
        return self._state is not None and self._state.flat is not None

    def set_flat_verify_rows(self, slots, starts, lens, prompt_slots=()) -> None:
        """`FlatVerify.set_step`: the runner calls it once per served step, before the forward."""
        self._state.flat.set_step(slots, starts, lens, prompt_slots)

    def undo_flat_verify_rows(self) -> None:
        """`FlatVerify.undo_step`: the forward after `set_flat_verify_rows` raised."""
        if self.flat_spec_verify_on:
            self._state.flat.undo_step()

    def note_spec_accepted(self, slots, accepted) -> int:
        """`FlatVerify.note_accepted`: each verified slot's accepted count, before the next step."""
        if not self.flat_spec_verify_on:
            return 0
        return self._state.flat.note_accepted(slots, accepted)

    def enable_spec_verify_rollback(self, enabled: bool = True) -> None:
        """Opt in to speculative verify once the caller wires ``rollback_spec_verify``.

        Fail-closed by default (``_spec_verify_rollback_wired = False``): calling
        ``forward(..., spec_verify_mask=...)`` with any verify row raises ``RuntimeError``
        until a caller that invokes ``rollback_spec_verify`` after every verify step calls
        ``enable_spec_verify_rollback(True)``.
        """
        self._spec_verify_rollback_wired = bool(enabled)

    @property
    def verify_snapshot_slots(self) -> tuple[int, ...]:
        """Request slots currently holding speculative verify snapshots in ``LinearStateStore``."""
        if self._state is None:
            return ()
        return self._state.verify_snapshot_slots()

    def snapshot_spec_verify(self, slots, num_tokens: int = 1) -> int:
        """Explicitly snapshot the pre-draft GDN state for ``slots`` before a verify step."""
        if self._state is None:
            raise RuntimeError("Qwen3.5-MoE: snapshot_spec_verify before allocate_request_state")
        slot_list = [int(slots)] if isinstance(slots, (int, np.integer)) else [int(s) for s in slots]
        count = 0
        with torch.inference_mode():
            for s in slot_list:
                if s >= 0 and s != self._state.trash:
                    self._state.begin_verify_snapshot(s, int(num_tokens))
                    count += 1
        return count

    def rollback_spec_verify(self, slots, accepted_counts=0, *,
                             keep_snapshot: bool = False) -> int:
        """Roll back GDN linear-attention state after a speculative verify step.

        ``slots``: one slot int or a sequence of slot ints.
        ``accepted_counts``: one int (broadcast) or a sequence matching ``slots``;
        ``0`` restores the exact pre-draft state before verify token 0 (``c - 1``), and
        ``1 <= a <= K + 1`` restores the exact state after committing the first ``a`` tokens
        of the verify window (discarding rejected draft tokens). ``None`` entries in
        ``accepted_counts`` and invalid/trash slots (``s < 0`` or ``s == store.trash``)
        are skipped (for mixed-batch and warmup/pad callers).
        """
        if self._state is None:
            raise RuntimeError("Qwen3.5-MoE: rollback_spec_verify before allocate_request_state")
        if isinstance(slots, (int, np.integer)):
            if accepted_counts is None:
                return 0
            if not isinstance(accepted_counts, (int, np.integer)):
                raise TypeError("accepted_counts must be an int when slots is an int")
            s = int(slots)
            if s < 0 or s == self._state.trash:
                return 0
            with torch.inference_mode():
                self._state.rollback_verify(s, int(accepted_counts),
                                            keep_snapshot=keep_snapshot)
            return 1
        slot_list = [int(s) for s in slots]
        if isinstance(accepted_counts, (int, np.integer)):
            acc_list = [int(accepted_counts)] * len(slot_list)
        else:
            acc_list = list(accepted_counts)
            if len(acc_list) != len(slot_list):
                raise ValueError(
                    f"rollback_spec_verify: {len(slot_list)} slots but "
                    f"{len(acc_list)} accepted_counts"
                )
        rolled = 0
        with torch.inference_mode():
            for s, a in zip(slot_list, acc_list):
                if a is None or s < 0 or s == self._state.trash:
                    continue
                self._state.rollback_verify(s, int(a), keep_snapshot=keep_snapshot)
                rolled += 1
        return rolled

    def recover_after_oom(self) -> None:
        """`GenerationModelRunner.recover_after_oom`: a forward ran out of memory part-way.
        Put back the saved state of the prompt rows that continued one and any pending
        speculative verify snapshots (decode rows need nothing: a layer that already ran keeps
        its state on the retry, `LinearStateStore`)."""
        if self._state is not None:
            with torch.inference_mode():
                self._state.restore()
            if self._state.flat is not None:
                # Verify wrote no state; folds that ran are guarded by `applied == base`.
                self._state.flat.undo_step()

    @torch.inference_mode()
    def forward(self, token_ids, positions, kv_cache, slot_mapping, block_table, seq_lens,
                query_start_loc, num_decodes, num_prefills, max_seq_len=0, *,
                return_hidden_states=False, skip_lm_head=False, spec_verify_mask=None,
                num_verify=0, sample_indices=None):
        store = self._state
        if store is None:
            raise RuntimeError("Qwen3.5-MoE: allocate_request_state was not called")
        # Never the host-rows path under graph capture: its one host-to-device copy reads a
        # pinned buffer freed after the step, which a replay would read again.
        host_rows = self._host_rows
        capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
        # A forward with prompt rows in the prompt graph's layout (`PrefillCUDAGraphRunner`
        # sets `prompt_graph_rows` around its warm-up and capture forwards): real rows, filler
        # rows, one pad row. A decode graph has no prompt row.
        graph_rows = bool(self.prompt_graph_rows) and int(num_prefills) > 0
        if capturing and int(num_prefills) > 0 and not graph_rows:
            raise RuntimeError(
                "Qwen3.5/3.6-MoE: a graph capture with prompt rows must use the prompt graph's "
                "row layout (PrefillCUDAGraphRunner sets prompt_graph_rows)")
        if capturing or graph_rows:
            host_rows = None

        nd, npf = int(num_decodes), int(num_prefills)
        num_reqs = nd + npf
        verify_prefill_mask = None
        verify_prefill_slots = None
        eff_verify = 0
        cpu_verify_runner = None
        if spec_verify_mask is not None:
            if capturing or graph_rows:
                raise RuntimeError(
                    "Qwen3.5/3.6-MoE speculative verify cannot run inside CUDA graph capture "
                    "or prompt_graph_rows mode"
                )
            if self._host_verify_mask is not None:
                if len(self._host_verify_mask) != int(spec_verify_mask.shape[0]):
                    raise ValueError(
                        f"Qwen3.5-MoE: host verify mask has {len(self._host_verify_mask)} rows, "
                        f"forward got {int(spec_verify_mask.shape[0])}"
                    )
                full_mask = [bool(v) for v in self._host_verify_mask]
            else:
                full_mask = [bool(v) for v in spec_verify_mask.tolist()]
            n_verify_rows = sum(1 for v in full_mask[:num_reqs] if v)
            eff_verify = int(num_verify) if int(num_verify) > 0 else n_verify_rows
            if int(num_verify) > 0 and n_verify_rows != int(num_verify):
                raise RuntimeError(
                    f"Qwen3.5-MoE speculative verify row mismatch: spec_verify_mask marks "
                    f"{n_verify_rows} rows in [0:{num_reqs}] but num_verify={num_verify}"
                )
            if eff_verify > 0 and store.flat is not None:
                raise RuntimeError(
                    "Qwen3.5/3.6-MoE: flat speculative verify is on; verify rows arrive as "
                    "flat decode rows (GenerationModelRunner flattens them), not as a verify mask")
            if eff_verify > 0:
                if not self._spec_verify_rollback_wired:
                    raise RuntimeError(
                        "Qwen3.5/3.6-MoE speculative verify refused (fail-closed): "
                        "caller has not wired rollback_spec_verify; call "
                        "enable_spec_verify_rollback(True) only when every verify step "
                        "invokes rollback_spec_verify before the next step"
                    )
                if npf <= 0 or any(full_mask[i] for i in range(nd)):
                    raise RuntimeError(
                        "Qwen3.5-MoE speculative verify requires verify rows in the prefill "
                        f"segment (num_verify={eff_verify}, num_decodes={nd}, num_prefills={npf})"
                    )
                prefill_runner = getattr(kv_cache, "_flashinfer_prefill_runner", None)
                if prefill_runner is not None:
                    if not getattr(prefill_runner, "_plan_valid", False):
                        raise RuntimeError(
                            "Qwen3.5-MoE speculative verify requires a prepared paged-prefill "
                            "runner on kv_cache (_flashinfer_prefill_runner._plan_valid)"
                        )
                elif token_ids.is_cuda:
                    raise RuntimeError(
                        "Qwen3.5-MoE speculative verify on CUDA requires a prepared "
                        "kv_cache._flashinfer_prefill_runner; refusing prefix-blind fallback"
                    )
                verify_prefill_mask = full_mask[nd:num_reqs]

        rows = StepRows(store, positions, slot_mapping, block_table, query_start_loc,
                        nd, npf, host_rows=host_rows, graph_rows=graph_rows,
                        verify_prefill_mask=verify_prefill_mask)
        edge_saves = (self._take_edge_saves(host_rows) if npf > 0 and host_rows is not None
                      else [])
        if npf > 0:
            self._hand_edge_saves(rows, edge_saves)
        created_verify_slots: list[int] = []
        try:
            if verify_prefill_mask is not None:
                # On the served host-rows path, bind() already encoded pad/dead rows as -1
                # in store._bound_row_slots -> zero device reads (zero blocking D2H sync).
                # On non-host / warmup calls, read authoritative rows.write[nd:].tolist()
                # so verify_prefill_slots matches StepRows._lookup's live definition
                # (slot_mapping[first_tok] >= 0) 1:1 and ignores any stale _bound_row_slots.
                if (host_rows is not None
                        and store._bound_row_slots is not None
                        and len(store._bound_row_slots) == num_reqs):
                    verify_prefill_slots = [
                        (store.trash if store._bound_row_slots[nd + j] < 0
                         else store._bound_row_slots[nd + j])
                        for j in range(npf)
                    ]
                else:
                    verify_prefill_slots = [int(s) for s in rows.write[nd:].tolist()]
                for j, (t0, t1) in enumerate(rows.prefill_bounds):
                    if verify_prefill_mask[j] and t1 <= t0:
                        verify_prefill_slots[j] = store.trash
                rows.verify_prefill_slots = verify_prefill_slots
                verify_cpu_rows = []
                for j, (t0, t1) in enumerate(rows.prefill_bounds):
                    if verify_prefill_mask[j]:
                        slot_j = verify_prefill_slots[j]
                        if slot_j >= 0 and slot_j != store.trash and t1 > t0:
                            store.begin_verify_snapshot(slot_j, t1 - t0)
                            created_verify_slots.append(slot_j)
                        verify_cpu_rows.append((nd + j, t1 - t0))
                if (not token_ids.is_cuda
                        and getattr(kv_cache, "_flashinfer_prefill_runner", None) is None):
                    cpu_verify_runner = _CpuPagedVerifyRunner(block_table, seq_lens, verify_cpu_rows)

            if len(rows.continuing):
                store.save(rows.continuing)
            hidden_states = self.embed_tokens(token_ids)
            residual = None

            orig_prefill_runner = getattr(kv_cache, "_flashinfer_prefill_runner", None)
            if cpu_verify_runner is not None:
                kv_cache._flashinfer_prefill_runner = cpu_verify_runner
            try:
                verify_plan = self._resolve_verify_split_plan(
                    query_start_loc, spec_verify_mask, nd, npf, eff_verify,
                    kv_cache, positions, int(token_ids.shape[0]),
                ) if eff_verify > 0 else None
                layer_kw = (
                    {"spec_verify_mask": spec_verify_mask, "num_verify": eff_verify,
                     "verify_split_plan": verify_plan}
                    if eff_verify > 0 else {}
                )
                for layer in self.layers:
                    hidden_states, residual = layer(hidden_states, residual, positions, kv_cache,
                                                    slot_mapping, block_table, seq_lens,
                                                    query_start_loc, num_decodes, num_prefills,
                                                    self.rotary, max_seq_len, store, rows,
                                                    **layer_kw)
            finally:
                if cpu_verify_runner is not None:
                    kv_cache._flashinfer_prefill_runner = orig_prefill_runner

            self._mark_edge_saves(edge_saves)
            hidden_states, _ = self.norm(hidden_states, residual)
            if skip_lm_head:
                return None, hidden_states
            logits = self.compute_logits(
                hidden_states if sample_indices is None
                else hidden_states.index_select(0, sample_indices))
            if return_hidden_states:
                return logits, hidden_states
            return logits
        except Exception:
            if created_verify_slots:
                if store.ssm.is_cuda:
                    torch.cuda.synchronize(store.ssm.device)
                for s in created_verify_slots:
                    if store.has_verify_snapshot(s):
                        store.rollback_verify(s, 0)
            raise


def hybrid_linear_cache_spec(config, *, num_kv_heads: int, head_dim: int, dtype, kv_dtype=None):
    """The cache spec (`tnd.kv_spec.CacheSpec`): keys and values of the full-attention layers
    in the block pool (``blocks``), and the linear layers' conv state (model dtype) and
    recurrent state (fp32) per request (``requests``: 0 bytes per block). So
    `bytes_per_block`, the number every pool sizer divides by, counts the full layers only."""
    from tnd.kv_spec import FP32, CacheSpec, LaneSpec, dense_cache_spec
    kinds = layer_kinds(config)
    base = dense_cache_spec(num_layers=kinds.count(FULL), num_kv_heads=num_kv_heads,
                            head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype)
    conv_w = _conv_dim(config) * int(config.linear_conv_kernel_dim)
    ssm_w = (int(config.linear_num_value_heads) * int(config.linear_key_head_dim)
             * int(config.linear_value_head_dim))
    n_lin = kinds.count(LINEAR)
    state = (LaneSpec("linear_conv_state", n_lin, conv_w, space="requests", ratio=0,
                      fixed_entries=1, dtype=dtype),
             LaneSpec("linear_recurrent_state", n_lin, ssm_w, format=FP32, space="requests",
                      ratio=0, fixed_entries=1))
    return CacheSpec("dense", base.lanes + state)


def _gdn_triton_bytes(config, *, decode_rows: int, prefill_lens, dtype_bytes: int) -> dict:
    """What one `Qwen3XGatedDeltaNet.forward` allocates beyond ``proj`` and ``norm`` when
    its decode and prompt rows run the vendored Triton kernels (`tnd.kernels.gdn`, CUDA fp16
    or bf16), counted tensor by tensor in the order they live. ``db`` is the model dtype's
    width, ``f`` = 4 (fp32), ``C`` the conv channels, ``K`` the conv width, ``Hk`` the key
    heads, ``Hv`` the value heads, ``BT`` = `DELTA_CHUNK`, ``win`` = ``C K db`` (one conv
    window).

    * Decode rows (`Qwen3XGatedDeltaNet._decode_fused`, 2026-12-17), per row: the conv
      kernel's ``qkv`` output (``C db``, `kernels/gdn/conv_decode.py`), its ``done`` flag and
      the int32 position (4 B each). The conv window and the fp32 state are read and written
      in place in the pool; the recurrent kernel writes its output into ``core`` (``out=``),
      and its input guard copies nothing (q, k, v are contiguous blocks of ``qkv``). The
      locals are freed when `_decode_fused` returns, so the gated norm sees none of them. A
      decode-only step takes `_forward_decode_fused` instead and holds the merged projection
      ``proj`` (``(C + Hv Dv + 2 Hv) db``), ``qkv``, ``out`` (``Hv Dv db``) and ``done``: 49,284 B
      a row at bf16 on Qwen3.6, under the 57,608 B a row this model prices for the step
      (`step_transient_bytes`: ``proj`` and ``core`` plus the term above), so the price stands.
    * Prompt rows. The terms below count the torch conv that `_prompt_varlen` ran until
      2026-12-23. `kernels/gdn/conv_prompt.py` replaced it and allocates one ``C L db`` buffer
      for q, k and v, so the price is an upper bound for that path.
      Two or more run in one launch (`Qwen3XGatedDeltaNet._prompt_varlen`), so
      every prompt token is live at once: with ``R`` rows, ``L`` tokens and ``kc`` = ``K - 1``,
      the conv buffer ``full`` (``C (R kc + L) db``, after its `order` gather; the gather
      briefly holds two), ``prev`` and ``carried`` (``C R kc db`` each), then either the conv
      output over every column (``C (R kc + L - kc) db``) with its token gather and silu
      (``C L db`` each), or ``x`` (``C L db``), ``S0`` (``R`` fp32 states) and the chunk kernel
      over ``L`` tokens with one ``h`` per chunk of each row and ``R`` final states. Its locals
      are freed when it returns, so the gated norm sees none of them. A single row is priced
      as the larger of that and the per-row loop below (the loop runs it when it is a padded
      prompt-graph row, and its locals stay bound through the norm).
    * One prompt row of ``n`` tokens in the loop (`Qwen3XGatedDeltaNet.forward`): ``full``
      (``C (K - 1 + n) db``), the conv output and its silu (``C n db`` each; the first is
      freed when ``x`` rebinds), ``prev`` and ``last`` (a few KiB), ``S0`` (the fp32 state).
      The chunk kernel (`kernels/gdn/chunk.py:104-148`) holds at its last stage: the guard's
      copies of q, k, v (``(2 Hk Dk + Hv Dv) n db``), the two `l2norm_fwd` outputs and the
      kept rstd (`l2norm.py:62,73`: ``2 Hk Dk n db + Hk n f``), the gate cumsum
      (``Hv n f``, `cumsum.py:95`), ``A`` (``Hv BT n db``, `chunk_fwd_intra.py:542`), ``w``
      and ``u`` (``Hv (Dk + Dv) n db``, `chunk_fwd_intra.py:544-545`), ``h``
      (``ceil(n / BT) Hv Dk Dv db``, `chunk_delta_h.py:340`), ``v_new`` and ``o``
      (``2 Hv Dv n db``, `chunk_delta_h.py:343`, `chunk_o.py:156`) and the final state
      (``Hv Dk Dv f``, `chunk_delta_h.py:341`). The intra stage's ``Ai`` (``Hv 2 BC n f``,
      ``BC`` = 16, `chunk_fwd_intra.py:539,543`) is freed before ``h`` exists, so that stage
      peaks lower and is not counted. No ``[Hv, n, Dk]`` fp32 tensor exists: the torch path's
      12 of them and its decay tensors are not allocated.
    * Not counted: the depthwise conv1d's own workspace (UNMEASURED: a CPU trace shows none,
      and no GPU run has shown what PyTorch's CUDA conv1d allocates) and the O(rows) index
      tensors.

    Returns ``decode`` and ``prefill`` (the peak each phase adds over the layer's
    projections) and ``decode_left`` and ``prefill_left`` (what each phase's Python locals
    still hold when the layer goes on to the gated norm)."""
    db, f = int(dtype_bytes), 4
    C, K = _conv_dim(config), int(config.linear_conv_kernel_dim)
    Hk, Hv = int(config.linear_num_key_heads), int(config.linear_num_value_heads)
    Dk, Dv = int(config.linear_key_head_dim), int(config.linear_value_head_dim)
    BT = DELTA_CHUNK
    state = Hv * Dk * Dv * f
    D = int(decode_rows)
    lens = sorted((int(x) for x in prefill_lens), reverse=True)

    decode = D * C * db + 2 * D * 4     # qkv, then `done` and the int32 position
    decode_left = 0                     # `_decode_fused`'s locals are gone before the norm

    def conv_full(n):
        return C * (K - 1 + n) * db

    def conv_x(n):
        return C * n * db

    small = C * (K - 1) * db + C * K * db            # prev, last

    def chunk_alloc(n, chunks=None, finals=1):
        chunks = -(-n // BT) if chunks is None else chunks
        return ((2 * Hk * Dk + Hv * Dv) * n * db
                + 2 * Hk * Dk * n * db + Hk * n * f
                + Hv * n * f
                + Hv * BT * n * db
                + Hv * (Dk + Dv) * n * db
                + chunks * Hv * Dk * Dv * db
                + 2 * Hv * Dv * n * db
                + finals * state)

    def row(n):
        # `full`, the conv output and its silu; then `full`, x, S0 and the chunk kernel
        return max(conv_full(n) + 2 * conv_x(n) + small,
                   conv_full(n) + conv_x(n) + state + small + chunk_alloc(n))

    def varlen(lens):
        # `_prompt_varlen`: the conv buffer, `prev` and `carried` stay bound throughout; then the
        # conv stage or the kernel stage, whichever is higher.
        R, L, kc = len(lens), sum(lens), K - 1
        full = C * (R * kc + L) * db
        held = full + 2 * C * R * kc * db
        conv = max(full, C * (R * kc + L - kc) * db + 2 * C * L * db)
        kernel = (C * L * db + R * state
                  + chunk_alloc(L, chunks=sum(-(-n // BT) for n in lens), finals=R))
        return held + max(conv, kernel)

    prefill = prefill_left = 0
    if len(lens) == 1:
        # One row: the varlen launch, or the loop when it is a padded prompt-graph row.
        prefill = max(varlen(lens), row(lens[0]))
        prefill_left = (conv_full(lens[0]) + conv_x(lens[0]) + Hv * Dv * lens[0] * db
                        + 2 * state + small)
    elif lens:
        prefill = varlen(lens)
    return dict(decode=decode, decode_left=decode_left, prefill=prefill,
                prefill_left=prefill_left)


def step_transient_bytes(config, *, decode_rows: int, prefill_lens=(),
                         continuing_prefills: int = 0, sampled_rows: int | None = None,
                         dtype_bytes: int = 2, moe_block_m: int = 1,
                         attention_scores: bool = True, gdn_triton: bool = False,
                         dense_fp8: bool = False) -> dict:
    """Device bytes one eager forward of this model allocates on top of what is resident
    (weights, KV pool, `LinearStateStore`), counted from the code of this module, an upper
    bound by construction: every tensor a phase creates is counted live at once, and each
    phase's peak is the largest of its parts. the start-up mixed-route pricer
    (`GenerationModelRunner.price_mixed_routes`) reads it so that it never runs a step that
    cannot fit beside the grown KV pool.

    ``decode_rows``: one-token rows; ``prefill_lens``: the prompt rows' token counts;
    ``continuing_prefills``: prompt rows from a position > 0, whose slot state the model
    copies before the step (`LinearStateStore.save`); ``sampled_rows``: rows whose logits are
    computed (default: every row); ``moe_block_m``: the grouped GEMM's row tile
    (`fused_moe_triton.get_default_config`; 1 = the CPU path, which pads nothing);
    ``attention_scores``: the prompt attention allocates ``heads x L^2`` fp32 scores (the SDPA
    math path). False for FlashInfer, FlashAttention and torch's fused SDPA kernels, which
    allocate none. True (an upper bound) when the caller does not say.
    ``gdn_triton``: the linear layers run the vendored Triton Gated DeltaNet kernels (CUDA,
    fp16 or bf16: the kernel branch of `Qwen3XGatedDeltaNet.forward`) and the ``linear``
    count follows what they allocate (`_gdn_triton_bytes`). False (the torch path's upper
    bound, which a CPU run and fp32 take) when the caller does not say.
    ``dense_fp8``: the dense layers run W8A8 (`Fp8DenseLinear`). Each such GEMM first holds its
    input's e4m3 copy and scales (``T K`` bytes, plus 9 bytes per 128 values: the E8M0 bytes,
    their fp32 copy and DeepGEMM's re-laid-out fp32 copy, counted as an upper bound), and the
    linear layer holds one more ``T (C + Vd)`` model-dtype tensor (the decode step's joined
    ``proj``, or the prompt path's copy of the strided ``z``).

    Returns the parts and ``total`` = saved + stream + the largest of (linear layer, full
    layer, MoE, logits): the layers run one after another, so their transients do not add.

    * ``stream``: the hidden states, the residual and the normed copy, ``3 T H`` in the model
      dtype.
    * ``linear`` (a Gated DeltaNet layer), torch path: its projections and fp32 output for
      every token, plus three phases that stay live together, because a phase's Python locals
      are freed only when the layer returns (and a prompt row's locals only when the next row
      rebinds them, so the two largest prompt rows count). Decode rows gather each row's conv window and fp32
      recurrent state out of the store; ``3 x rows x (Hv x Dk x Dv x 4)`` is the state's
      working set (the gathered state, the decayed state, the outer-product update), 2 MiB a
      row on Qwen3.6, so 113 decode rows hold 678 MiB per layer. The largest prompt row
      runs `chunk_gated_delta_rule`: about 12 fp32 ``[Hv, L, Dk]`` tensors and 4
      ``[Hv, L, chunk]`` decay tensors. The gated norm holds 5 fp32 ``[T, Hv x Dv]``.
      With ``gdn_triton`` the layer's peak is the largest of three points, each counted with
      what the earlier phases' locals still hold: the decode rows' kernel launch, the last
      prompt row's chunk kernel, and the gated norm.
    * ``full`` (a gated attention layer): the fused q/gate/k/v projection, fp32 q/k norms,
      the RoPE halves and the output, plus, only when ``attention_scores``, ``heads x L^2``
      fp32 scores of the largest prompt row (the SDPA math path). FlashInfer and FlashAttention
      need none: at L = 8,192 the term is 4 GiB on Qwen3.6, which the served step never held.
    * ``moe`` (every layer, 256 experts top-8 on Qwen3.6): the router logits ``T x E`` and
      their fp32 softmax, the aligner's padded index buffers ``(T k + E (block_m - 1))``, the
      grouped GEMM's three caches ``T k (2I + I + H)`` (the first is skipped when GEMM1 and
      SiLU are fused; counted anyway), the reduced output, and the shared expert.
    * ``logits``: ``sampled_rows x vocab`` in the model dtype and fp32.
    * ``saved``: ``continuing_prefills x`` the state of one slot (`linear_state_bytes_per_request`).
    """
    db, f = int(dtype_bytes), 4
    H = int(config.hidden_size)
    C, K = _conv_dim(config), int(config.linear_conv_kernel_dim)
    Hv, Dk = int(config.linear_num_value_heads), int(config.linear_key_head_dim)
    Dv = int(config.linear_value_head_dim)
    Vd = Hv * Dv
    Hq = int(config.num_attention_heads)
    hd = int(getattr(config, "head_dim", H // Hq))
    Hkv = int(getattr(config, "num_key_value_heads", Hq))
    E, k = int(config.num_experts), int(config.num_experts_per_tok)
    inter, ish = int(config.moe_intermediate_size), int(config.shared_expert_intermediate_size)
    vocab = int(config.vocab_size)
    lens = [int(x) for x in prefill_lens]
    D = int(decode_rows)
    T = D + sum(lens)
    L = max(lens, default=0)
    rows = D + len(lens)
    sampled = rows if sampled_rows is None else int(sampled_rows)
    state = Hv * Dk * Dv * f

    stream = 3 * T * H * db
    proj_in = T * (C + Vd) * db + 2 * T * Hv * f     # mixed_qkv, z, beta and g

    def act8(width):                                 # one W8A8 GEMM's quantised input
        return T * width + 9 * T * (width // 128) if dense_fp8 else 0
    if dense_fp8:
        proj_in += act8(H) + T * (C + Vd) * db + act8(Vd)
    proj = proj_in + T * Vd * f                      # and the fp32 ``core`` the layer fills
    norm = 5 * T * Vd * f
    if gdn_triton:
        g = _gdn_triton_bytes(config, decode_rows=D, prefill_lens=lens, dtype_bytes=db)
        decode, prefill = g["decode"], g["prefill"]
        # The layer's three high points. A phase's locals stay bound after it ends, so each
        # point also holds what the phases before it left: the decode rows' launch, the last
        # prompt row's chunk kernel, and the gated norm. ``core`` is bf16 by the norm and
        # sits inside its 5 fp32 tensors: 4 fp32 and 1 bf16 live at most, 18 B an element
        # against 20.
        linear = max(proj + decode,
                     proj + g["decode_left"] + prefill,
                     proj_in + norm + g["decode_left"] + g["prefill_left"])
    else:
        decode = D * (4 * C * K * db + 2 * C * K * f + C * (f + db) + 8 * Hv * Dk * f
                      + 3 * state)

        def one_row(n):
            n_p = -(-n // DELTA_CHUNK) * DELTA_CHUNK
            return (3 * C * (K + n) * db + 2 * C * n * db + 4 * n * Hv * Dk * f
                    + 4 * n * Hv * Dv * f + 6 * Hv * n_p * (Dk + Dv) * f
                    + 4 * Hv * n_p * DELTA_CHUNK * f + 2 * state)
        two = sorted(lens, reverse=True)[:2]
        prefill = sum(one_row(n) for n in two)
        linear = proj + decode + prefill + norm
    full = (T * (2 * Hq + 2 * Hkv) * hd * db + 2 * T * (Hq + Hkv) * hd * f
            + 2 * T * (Hq + Hkv) * hd * db + 2 * T * Hq * hd * db
            + (Hq * L * L * f if attention_scores else 0))
    moe = (T * E * (db + 2 * f) + T * k * 12 + 2 * (T * k + E * (max(1, int(moe_block_m)) - 1)) * 4
           + T * k * (2 * inter + inter + H) * db + T * H * db + T * (3 * ish + 3 * H) * db)
    full += act8(H) + act8(Hq * hd)
    moe += act8(H) + act8(ish)
    logits = sampled * vocab * (db + f)
    saved = int(continuing_prefills) * linear_state_bytes_per_request(config, db)
    total = saved + stream + max(linear, full, moe, logits)
    return dict(stream=stream, linear=linear, linear_decode=decode, linear_prefill=prefill,
                full=full, moe=moe, logits=logits, saved=saved, total=total)


def state_budget_line(config, rows: int) -> str:
    """One log line: what the linear state costs at ``rows`` request slots."""
    per = linear_state_bytes_per_request(config)
    return (f"linear-attention state: {layer_kinds(config).count(LINEAR)} layers, "
            f"{per / 2**20:.1f} MiB per request slot, {rows} slots = "
            f"{rows * per / 2**30:.2f} GiB (held outside the KV block pool)")


__all__ = [
    "WRAPPER_ARCH", "TEXT_ARCH", "layer_kinds", "is_hybrid_config", "unwrap_text_config",
    "linear_state_bytes_per_request", "full_attention_layers", "TndQwen3XMoeForCausalLM",
    "LinearStateStore", "chunk_gated_delta_rule", "state_budget_line", "hybrid_linear_cache_spec",
    "step_transient_bytes",
]
