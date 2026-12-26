#!/usr/bin/env python3
"""The late grammar mask of the async serve loop (JSON mode).

A decode step can be launched before the previous step's tokens reach the host. A
grammar row's mask needs that token, so the step is launched with an open (all-ones)
mask for the row (`mask_deferred_rows`), and `GenerationModelRunner.forward_apply_mask`
picks the row's token again from the same logits with the real mask, before the
last-token store and the pinned copies read the step's tokens.

These tests run the real `_hold_late_step`, `forward_apply_mask`, `forward_collect`,
`_store_last_tokens`, `greedy_pick` and `CUDAGraphRunner._bitmask_to_copy` on CPU.
Stubbed, because they need a GPU: `torch.cuda.Event` (an event whose `synchronize`
returns at once) and the token-mask kernel `apply_grammar_penalty` (a torch twin that
sets the logits of disallowed tokens to -inf). What only a GPU shows is not here: the
graph's logits view (`tnd.cuda_graph._logits_view`) and the replay order.
"""

import os
import sys
import threading
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd import _cuda_ops  # noqa: E402
from tnd.cuda_graph import CUDAGraphRunner, greedy_pick  # noqa: E402
from tnd.model_runner import GenerationModelRunner, _prompt_mask_refusal  # noqa: E402

V = 40                      # vocab size
WORDS = (V + 31) // 32
EOS = 7


class _Event:
    def record(self):
        pass

    def synchronize(self):
        pass


def _mask_kernel(logits, bitmasks):
    """CPU twin of the CUDA `apply_grammar_penalty`: bit 1 = allowed."""
    m = bitmasks.to(torch.int64).unsqueeze(-1) >> torch.arange(32)
    allowed = (m & 1).reshape(bitmasks.shape[0], -1)[:, :logits.shape[1]].bool()
    logits.masked_fill_(~allowed, float("-inf"))


@pytest.fixture(autouse=True)
def _cpu_kernels(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(_cuda_ops, "available", lambda op: op == "apply_grammar_penalty")
    monkeypatch.setattr(_cuda_ops, "apply_grammar_penalty", _mask_kernel)


def _runner():
    r = types.SimpleNamespace(device=torch.device("cpu"), eos_token_ids=[EOS],
                              _forward_lock=threading.Lock(), model=None,
                              _async_pending={})
    for name in ("_ensure_last_token_store", "_store_last_tokens", "_copy_step_to_pins",
                 "_hold_late_step", "_late_eos", "forward_apply_mask", "forward_collect"):
        setattr(r, name, types.MethodType(getattr(GenerationModelRunner, name), r))
    r._ensure_last_token_store(0)
    return r


def _allow(*tokens):
    """One mask row that allows only ``tokens``."""
    row = np.zeros(WORDS, np.uint32)
    for t in tokens:
        row[t // 32] |= np.uint32(1 << (t % 32))
    return row


def _launch(r, slot, logits, ignore_eos=False):
    """What `forward_launch` leaves for a step with deferred rows: the first pick over
    the open-mask logits, held (`_hold_late_step`), and a pending entry with no event."""
    n = logits.shape[0]
    req_ids = np.arange(100, 100 + n, dtype=np.uint64)
    req_idx = np.arange(n, dtype=np.int64)
    tokens = torch.empty(n, dtype=torch.int32)
    finished = torch.empty(n, dtype=torch.int32)
    greedy_pick(logits.clone(), torch.full((n, WORDS), -1, dtype=torch.int32),
                torch.tensor([EOS], dtype=torch.int32), True, tokens, finished)
    r._late_logits = logits
    r._hold_late_step(slot, req_ids, req_idx, tokens, finished, req_ids, ignore_eos)
    r._async_pending[slot] = (req_ids, n, None, 0, False, False, None, None)
    return tokens.clone()


def _logits(*argmax_and_runner_up):
    """One row per (first choice, second choice): 9.0 at the first, 5.0 at the second."""
    out = torch.zeros(len(argmax_and_runner_up), V)
    for i, (a, b) in enumerate(argmax_and_runner_up):
        out[i, a], out[i, b] = 9.0, 5.0
    return out


def test_the_masked_choice_is_stored_and_collected_and_other_rows_keep_theirs():
    r = _runner()
    logits = _logits((3, 11), (4, 12), (5, 13))
    first = _launch(r, 0, logits)
    assert first.tolist() == [3, 4, 5]
    with pytest.raises(RuntimeError, match="before apply_mask"):
        r.forward_collect(0)                     # nothing read before the second pick
    r._async_pending[0] = (np.arange(100, 103, dtype=np.uint64), 3, None, 0, False, False,
                           None, None)
    # Row 1 is the only deferred row; its grammar allows token 12, not 4.
    r.forward_apply_mask(0, np.array([1], np.int32), _allow(12, 30)[None, :])
    store = r._last_token_store
    assert [int(store[i]) for i in range(3)] == [3, 12, 5]
    out = r.forward_collect(0)
    assert out["tokens"].tolist() == [3, 12, 5]
    assert out["finished"].tolist() == [False, False, False]
    assert not r._late_steps


def test_the_finished_flag_follows_the_second_choice():
    r = _runner()
    # Row 0 first picks EOS, the mask forbids it; row 1 first picks 2, the mask allows only EOS.
    _launch(r, 1, _logits((EOS, 20), (2, 21)))
    r.forward_apply_mask(1, np.array([0, 1], np.int32),
                         np.stack([_allow(20), _allow(EOS)]))
    out = r.forward_collect(1)
    assert out["tokens"].tolist() == [20, EOS]
    assert out["finished"].tolist() == [False, True]


def _prompt_rows(masks, **kw):
    return {"num_reqs": len(masks), "grammar_rows": 1, "logit_bitmasks": np.stack(masks), **kw}


def test_a_prompt_row_with_a_grammar_picks_under_its_mask_from_the_graph_logits():
    r = _runner()
    r._sample_pf_graph_logits = types.MethodType(GenerationModelRunner._sample_pf_graph_logits, r)
    params = types.SimpleNamespace(temperature=0.0, ignore_eos=False)
    open_row = np.full(WORDS, 0xFFFFFFFF, np.uint32)
    # Row 0 has a grammar that allows 11 only, row 1 one that allows EOS only, row 2 has none.
    logits, sub = _logits((3, 11), (4, EOS), (5, 13)), _prompt_rows(
        [_allow(11), _allow(EOS), open_row])
    tok, fin = r._sample_pf_graph_logits(logits.clone(), sub, params, greedy=True)
    assert tok.tolist() == [11, EOS, 5] and tok.dtype == torch.int32
    assert fin.tolist() == [False, True, False]
    params.ignore_eos = True
    _, fin = r._sample_pf_graph_logits(logits.clone(), sub, params, greedy=True)
    assert fin.tolist() == [False, False, False]


def test_a_grammar_row_leaves_the_prompt_graph_only_without_a_mask_or_a_kernel(monkeypatch):
    params = types.SimpleNamespace(temperature=0.0)
    sub = _prompt_rows([_allow(11)])
    assert _prompt_mask_refusal(sub, params) is None
    assert _prompt_mask_refusal({**sub, "logit_bitmasks": None}, params) == "grammar"
    monkeypatch.setattr(_cuda_ops, "available", lambda op: False)
    assert _prompt_mask_refusal(sub, params) == "grammar"
    assert _prompt_mask_refusal({**sub, "grammar_rows": 0}, params) is None


def test_the_next_plain_step_is_not_masked():
    # The second pick masks a copy of the late rows' logits and never writes the decode
    # graph's device mask, so `_bitmask_clean` keeps describing that buffer.
    gr = CUDAGraphRunner.__new__(CUDAGraphRunner)
    gr._u32_logit_bitmasks = torch.full((4, WORDS), -1, dtype=torch.int32)
    gr._bitmask_clean = True
    ones = np.full((2, WORDS), 0xFFFFFFFF, np.uint32)
    # The deferred step: its only grammar row is deferred, so `grammar_rows` is 0.
    assert gr._bitmask_to_copy(ones, grammar_active=False) is None
    r = _runner()
    logits = _logits((3, 11), (4, 12))
    _launch(r, 0, logits)
    r.forward_apply_mask(0, np.array([0], np.int32), _allow(11)[None, :])
    assert r.forward_collect(0)["tokens"].tolist() == [11, 4]
    assert bool((logits[0] == 9.0).any())                    # the kept logits are unmasked
    # The next plain step: no copy, and the device mask still allows every token.
    assert gr._bitmask_to_copy(ones, grammar_active=False) is None
    assert bool((gr._u32_logit_bitmasks == -1).all())
    tok = torch.empty(2, dtype=torch.int32)
    fin = torch.empty(2, dtype=torch.int32)
    greedy_pick(_logits((3, 11), (4, 12)), gr._u32_logit_bitmasks[:2],
                torch.tensor([EOS], dtype=torch.int32), True, tok, fin)
    assert tok.tolist() == [3, 4]
