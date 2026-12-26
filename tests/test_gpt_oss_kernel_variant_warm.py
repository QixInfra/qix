"""gpt-oss's start-up kernel warm, CPU only.

The warm lists the Triton variants a served step can reach. Each list must equal a brute force over every
token count (routing) and every row count (argmax).

    python -m pytest tests/test_gpt_oss_kernel_variant_warm.py -q
"""
from __future__ import annotations

import inspect
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from tnd.kernels import argmax_rows as am  # noqa: E402
from tnd.kernels import gpt_oss_moe_fused as fused  # noqa: E402
from tnd.models.gpt_oss import TndGptOssForCausalLM  # noqa: E402


def _pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


@pytest.mark.parametrize("one_launch", [False, True])
def test_route_variants_equal_brute_force_over_token_counts(monkeypatch, one_launch):
    # The one-launch path is an A/B arm (TND_GPTOSS_ROUTE_ONE_LAUNCH=1); off, every size takes four launches.
    monkeypatch.setattr(fused, "ROUTE_ONE_LAUNCH_SLOTS",
                        fused.ROUTE_ONE_LAUNCH_MAX_SLOTS if one_launch else 0)
    want: dict = {}
    for tokens in range(1, 8193):
        rows = tokens * 4
        if rows <= fused.ROUTE_ONE_LAUNCH_SLOTS:
            want.setdefault(("one", _pow2(rows)), tokens)
        else:
            blocks = (rows + fused.ROUTE_BLOCK_R - 1) // fused.ROUTE_BLOCK_R
            want.setdefault(("four", _pow2(blocks), rows % 16 == 0, blocks % 16 == 0, blocks == 1),
                            tokens)
    got = fused.route_variants(8192, 4)
    assert got == want                     # the same variants, each at its smallest token count
    if one_launch:
        assert {k[1] for k in got if k[0] == "one"} == {4, 8, 16, 32, 64, 128, 256, 512, 1024}
        assert {k[1] for k in got if k[0] == "four"} == {16, 32, 64, 128, 256}
    else:
        assert not [k for k in got if k[0] == "one"]
        assert {k[1] for k in got if k[0] == "four"} == {1, 2, 4, 8, 16, 32, 64, 128, 256}


def test_argmax_variants_equal_brute_force_over_row_counts():
    want = set()
    for rows in range(1, 129):
        width = am.chunk_for(201088, am.parts_for(rows, 201088, 132))
        want.add((width, _pow2((201088 + width - 1) // width)))
    got = am.argmax_variants(128, 201088, 132)
    assert set(got) == want
    assert {4, 8, 16, 32} <= {np2 for _, np2 in got}


def test_the_model_has_the_hook_the_runner_calls():
    params = inspect.signature(TndGptOssForCausalLM.warm_kernel_variants).parameters
    assert list(params) == ["self", "device", "block_size", "max_blocks_per_seq", "max_rows", "max_tokens"]
    model = SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace(
            top_k=4, num_experts=8, experts=SimpleNamespace(hidden_size=40)))],
        embed_tokens=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        lm_head=torch.nn.Linear(40, am.MIN_VOCAB, bias=False))
    line = TndGptOssForCausalLM.warm_kernel_variants(
        model, torch.device("cpu"), block_size=16, max_blocks_per_seq=8, max_rows=4, max_tokens=64)
    # a CPU keeps torch.argmax, so no argmax variant runs; the routing runs its torch ops
    assert f"{len(fused.route_variants(64, 4))} route_permute and 0 argmax_rows variants" in line
