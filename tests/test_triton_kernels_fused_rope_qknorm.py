"""Fused Qwen3 split + q/k RMSNorm + RoPE kernel against the eager path it replaces.

`fused_qkv_norm_rope_split` (`python/tnd/kernels/triton_kernels.py`) does in one launch what
`LlamaAttention._project_qkv` does eagerly for a q/k-norm model: split the fused QKV row,
RMS-normalise every q and k head over head_dim with its learned weight, apply NeoX RoPE to q
and k, and copy v contiguous.

Runs on CPU tensors under the Triton interpreter (``TRITON_INTERPRET=1``, the
`/kernel-preflight` container), or on a CUDA device when one is present.

Tolerance. fp32: 1e-5 (only the sum-of-squares order and the sqrt differ). bf16: 2e-2, the
same bound `tests/test_fused_rope.py` uses for bf16 RoPE; the eager torch norm rounds twice
(normalised value, then times weight) where the kernel and the CUDA norm op round once, so a
value can move by one bf16 step. v must be bit-equal: it is a copy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERP else "cpu"
pytestmark = pytest.mark.skipif(
    DEVICE == "cpu" and not INTERP,
    reason="needs a CUDA device, or TRITON_INTERPRET=1 to run the kernel on CPU tensors",
)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_fused_qkv_norm_rope_matches_eager(dtype, tol):
    from tnd.kernels.rmsnorm import rmsnorm_torch
    from tnd.kernels.triton_kernels import fused_qkv_norm_rope_split
    from tnd.rotary_embedding import RotaryEmbedding

    # Qwen3-30B-A3B geometry per layer: 32 q heads, 4 kv heads, head_dim 128. Five tokens at
    # scattered positions; the qkv row is a slice of a wider buffer, so its token stride is not
    # its width (the kernel must read the stride, as it does for a GEMM output with padding).
    hq, hk, d, t, eps = 32, 4, 128, 5, 1e-6
    gen = torch.Generator().manual_seed(0)
    width = (hq + 2 * hk) * d
    qkv = (torch.randn(t, width + 64, generator=gen) * 3.0).to(dtype)[:, :width].to(DEVICE)
    qw = (torch.rand(d, generator=gen) + 0.5).to(dtype).to(DEVICE)
    kw = (torch.rand(d, generator=gen) + 0.5).to(dtype).to(DEVICE)
    positions = torch.tensor([0, 1, 37, 1000, 4095], dtype=torch.long, device=DEVICE)
    rope = RotaryEmbedding(d, max_position=4096, base=1_000_000.0).to(DEVICE)

    # The eager path of LlamaAttention._project_qkv for a q/k-norm model.
    q, k, v = qkv.split([hq * d, hk * d, hk * d], dim=-1)
    q = rmsnorm_torch(q.reshape(-1, d), qw, eps).view(t, hq, d)
    k = rmsnorm_torch(k.reshape(-1, d), kw, eps).view(t, hk, d)
    want_q, want_k = rope(q, k, positions)
    want_v = v.reshape(t, hk, d)

    got_q, got_k, got_v = fused_qkv_norm_rope_split(
        qkv, hq, hk, d, qw, kw, eps, rope.cos_cached, rope.sin_cached, positions)

    for got in (got_q, got_k, got_v):
        assert got.dtype == dtype and got.is_contiguous()
    torch.testing.assert_close(got_q, want_q, atol=tol, rtol=tol)
    torch.testing.assert_close(got_k, want_k, atol=tol, rtol=tol)
    assert torch.equal(got_v, want_v)


def _gated_eager(qkv, hq, hk, d, rd, qw, kw, eps, rope, positions):
    """The eager path of `Qwen3XGatedAttention._project_qkv` (qwen3_x_moe.py) before the
    fused kernel: split the q/gate pairs, zero-centred norms (``1 + w`` in fp32, rounded
    once), RoPE on the first ``rd`` dims of every head, the rest passed through."""
    t = qkv.shape[0]
    qg, k, v = qkv.split([2 * hq * d, hk * d, hk * d], dim=-1)
    q, gate = qg.reshape(t, hq, 2 * d).chunk(2, dim=-1)

    def norm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                * (1.0 + w.float())).to(x.dtype)

    q = norm(q.reshape(-1, d), qw).view(t, hq, d)
    k = norm(k.reshape(-1, d), kw).view(t, hk, d)
    q_rot, k_rot = rope(q[..., :rd].contiguous(), k[..., :rd].contiguous(), positions)
    q = torch.cat([q_rot, q[..., rd:]], dim=-1)
    k = torch.cat([k_rot, k[..., rd:]], dim=-1)
    return q, k, v.reshape(t, hk, d), gate.reshape(t, hq * d)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_fused_gated_qkv_norm_partial_rope_matches_eager(dtype, tol):
    """Qwen3.6-35B-A3B full-attention geometry: 16 q heads with their gates, 2 KV heads,
    head_dim 256, RoPE on 64 dims. Tolerance as the Qwen3 test above; v and the gate are
    bit-equal (a copy and a view)."""
    from tnd.kernels.triton_kernels import fused_gated_qkv_norm_rope_split
    from tnd.rotary_embedding import RotaryEmbedding

    hq, hk, d, rd, t, eps = 16, 2, 256, 64, 5, 1e-6
    gen = torch.Generator().manual_seed(1)
    width = (2 * hq + 2 * hk) * d
    qkv = (torch.randn(t, width + 64, generator=gen) * 3.0).to(dtype)[:, :width].to(DEVICE)
    # The checkpoint stores w and the norm multiplies by 1 + w; the kernel takes 1 + w.
    qw = (torch.rand(d, generator=gen) - 0.5).to(dtype).to(DEVICE)
    kw = (torch.rand(d, generator=gen) - 0.5).to(dtype).to(DEVICE)
    positions = torch.tensor([0, 1, 37, 1000, 4095], dtype=torch.long, device=DEVICE)
    rope = RotaryEmbedding(rd, max_position=4096, base=10_000_000.0).to(DEVICE)

    want_q, want_k, want_v, want_g = _gated_eager(qkv, hq, hk, d, rd, qw, kw, eps, rope,
                                                  positions)
    got_q, got_k, got_v, got_g = fused_gated_qkv_norm_rope_split(
        qkv, hq, hk, d, rd, qw.float() + 1.0, kw.float() + 1.0, eps, eps,
        rope.cos_cached, rope.sin_cached, positions)

    for got in (got_q, got_k, got_v):
        assert got.dtype == dtype and got.is_contiguous()
    torch.testing.assert_close(got_q, want_q, atol=tol, rtol=tol)
    torch.testing.assert_close(got_k, want_k, atol=tol, rtol=tol)
    # The pass-through dims carry the rounded norm: the same rounding as eager, up to the
    # sum-of-squares order.
    torch.testing.assert_close(got_q[..., rd:], want_q[..., rd:], atol=tol, rtol=tol)
    assert torch.equal(got_v, want_v)
    assert got_g.shape == (t, hq, d) and got_g.data_ptr() == qkv.data_ptr() + d * qkv.element_size()
    assert torch.equal(got_g.reshape(t, hq * d), want_g)
    with pytest.raises(ValueError):     # a rotary dim wider than the head: the eager path runs
        fused_gated_qkv_norm_rope_split(qkv, hq, hk, d, 2 * d, qw.float() + 1.0,
                                        kw.float() + 1.0, eps, eps, rope.cos_cached,
                                        rope.sin_cached, positions)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_sigmoid_gate_mul_reads_the_strided_gate_view(dtype, tol):
    """The output gate on the strided ``[T, heads, D]`` view of the projection row equals
    eager ``x * torch.sigmoid(gate)`` on its contiguous copy, within one rounding of the
    storage dtype (``tl.sigmoid`` and torch's sigmoid may differ in the last bit)."""
    from tnd.kernels.triton_kernels import sigmoid_gate_mul

    hq, hk, d, t = 16, 2, 256, 3
    gen = torch.Generator().manual_seed(2)
    qkv = (torch.randn(t, (2 * hq + 2 * hk) * d, generator=gen) * 4.0).to(dtype).to(DEVICE)
    gate = qkv[:, : 2 * hq * d].unflatten(-1, (hq, 2, d))[:, :, 1]
    x = torch.randn(t, hq * d, generator=gen).to(dtype).to(DEVICE)

    got = sigmoid_gate_mul(x, gate)
    want = x * torch.sigmoid(gate.reshape(t, hq * d))
    assert got.dtype == dtype and got.is_contiguous() and got.shape == (t, hq * d)
    torch.testing.assert_close(got, want, atol=tol, rtol=tol)
    with pytest.raises(ValueError):     # a gate of another shape: the eager ops run
        sigmoid_gate_mul(x, gate[:, :-1])
