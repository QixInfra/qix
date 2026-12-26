"""Flattened speculative verify of Qwen3.5/3.6-MoE (`tnd.models.qwen3_x_moe.FlatVerify`).

A verify request with ``d`` drafts runs as ``d + 1`` one-token decode rows. The linear layers
group them back by request, run `fused_recurrent_verify_tuples` without writing the state, and
fold the accepted positions in at the head of the next forward (`flat_commit_rows`).

The reference is the plain model: one decode step per token. CPU only, fp32, so the GDN layers
run the pure-torch reference of the tuple kernels. The two paths add in a different order (the
tuple reference emulates one fma rounding, the decode path rounds twice), so states and logits
are compared with ``assert_close`` (1e-5 / 1e-4), not bit for bit; ``applied`` and every greedy
token must be equal.

Run: ``python3 -m pytest -q tests/test_qwen3_x_spec_verify.py``.
"""
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch = pytest.importorskip("torch")

from test_spec_model_families import (  # noqa: E402  (after the path insert)
    _dense_kv_cache, _init_qwen3_x_model, _run_qwen3_x_step)

PAGE, BPR, K = 4, 8, 3


def _flat_model(seed=55, slots=4):
    model = _init_qwen3_x_model(seed=seed, slots=slots, page=PAGE)
    model.enable_flat_spec_verify(K)
    return model, _dense_kv_cache(model, num_blocks=slots * BPR, block_size=PAGE)


def _plain_model(seed=55, slots=4):
    model = _init_qwen3_x_model(seed=seed, slots=slots, page=PAGE)
    return model, _dense_kv_cache(model, num_blocks=slots * BPR, block_size=PAGE)


def _prompt(model, kv, slot, tokens):
    if model.flat_spec_verify_on:
        model.set_flat_verify_rows([], [], [], prompt_slots=[slot])
    return _run_qwen3_x_step(model, kv, [(slot, tokens, 0)], [slot], bpr=BPR)


def _flat_step(model, kv, rows):
    """One flat step: ``rows`` = [(slot, tokens, start)], every row a decode row of
    ``1 + drafts`` tokens. Returns the logits of every flat row ``[sum(len), vocab]``."""
    slots = [s for s, _, _ in rows]
    starts = [st for _, _, st in rows]
    lens = [len(t) for _, t, _ in rows]
    tables = [list(range(s * BPR, (s + 1) * BPR)) for s in slots]
    model.bind_request_slots(np.asarray(tables, dtype=np.int64), slots, starts, lens)
    model.set_flat_verify_rows(slots, starts, lens)
    tok, pos, smap, ftab, fsl = [], [], [], [], []
    for (s, toks, st), tab in zip(rows, tables):
        for t, x in enumerate(toks):
            p = st + t
            tok.append(x)
            pos.append(p)
            smap.append(tab[p // PAGE] * PAGE + p % PAGE)
            ftab.append(tab)
            fsl.append(p + 1)
    m = len(tok)
    return model(
        token_ids=torch.tensor(tok), positions=torch.tensor(pos), kv_cache=kv,
        slot_mapping=torch.tensor(smap), block_table=torch.tensor(ftab),
        seq_lens=torch.tensor(fsl), query_start_loc=torch.arange(m + 1),
        num_decodes=m, num_prefills=0, max_seq_len=max(fsl))


def _state(model, slot):
    st = model._state
    return st.conv[:, slot].clone(), st.ssm[:, slot].clone(), st.applied[:, slot].clone()


def test_verify_then_commit_equals_plain_decode_steps_across_a_block_edge():
    """A 4-token verify row at positions 5..8 (it crosses the block edge at 8): its logits
    equal four plain decode steps, the verify writes no state, and accepting ``a`` drafts
    then folding gives the state of ``a + 1`` plain steps, for every ``a``."""
    prompt, window = [4, 11, 22, 33, 44], [55, 66, 77, 88]
    ref, ref_kv = _plain_model()
    _prompt(ref, ref_kv, 0, prompt)
    ref_states, ref_logits = [_state(ref, 0)], []
    for j, x in enumerate(window):
        ref_logits.append(_run_qwen3_x_step(ref, ref_kv, [(0, [x], len(prompt) + j)], [0],
                                            bpr=BPR)[0])
        ref_states.append(_state(ref, 0))

    for accepted in range(len(window)):
        model, kv = _flat_model()
        _prompt(model, kv, 0, prompt)
        before = _state(model, 0)
        got = _flat_step(model, kv, [(0, window, len(prompt))])
        torch.testing.assert_close(got, torch.stack(ref_logits), rtol=1e-4, atol=1e-4)
        for a, b in zip(_state(model, 0), before):
            assert torch.equal(a, b)                 # verify reads the state, never writes it
        with pytest.raises(RuntimeError, match="accepted count"):
            model._state.flat_settle(0)
        assert model.note_spec_accepted([0], [accepted + 1]) == 1
        model._state.flat_settle(0)
        conv, ssm, applied = _state(model, 0)
        want = ref_states[accepted + 1]
        assert torch.equal(applied, want[2])
        torch.testing.assert_close(conv, want[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ssm, want[1], rtol=1e-5, atol=1e-5)
        model._state.flat_settle(0)                  # nothing left: a second settle is a no-op
        assert torch.equal(_state(model, 0)[2], want[2])


def test_next_step_folds_in_its_head_and_a_missing_count_refuses():
    """The fold of a verify runs at the head of the request's next forward: after a rejected
    draft (2 of 3 drafts accepted) the next row continues at position p+3 and its logits equal
    the plain run's. A step started before the accepted count arrived refuses."""
    prompt, window, nxt = [4, 11, 22, 33, 44], [55, 66, 77, 88], 91
    ref, ref_kv = _plain_model()
    _prompt(ref, ref_kv, 0, prompt)
    for j, x in enumerate(window[:3]):
        _run_qwen3_x_step(ref, ref_kv, [(0, [x], 5 + j)], [0], bpr=BPR)
    want = _run_qwen3_x_step(ref, ref_kv, [(0, [nxt], 8)], [0], bpr=BPR)

    model, kv = _flat_model()
    _prompt(model, kv, 0, prompt)
    _flat_step(model, kv, [(0, window, 5)])
    with pytest.raises(RuntimeError, match="never reported"):
        _flat_step(model, kv, [(0, [nxt], 8)])
    model._state.flat.undo_step()
    model.note_spec_accepted([0], [3])
    got = _flat_step(model, kv, [(0, [nxt], 8)])
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    model._state.flat_settle(0)                      # the 1-token row folds as one step
    torch.testing.assert_close(model._state.ssm[:, 0], ref._state.ssm[:, 0], rtol=1e-5, atol=1e-5)
    assert torch.equal(model._state.applied[:, 0], ref._state.applied[:, 0])


def test_greedy_output_with_ragged_drafts_equals_plain_greedy_decode():
    """Three requests decode greedily in one batch, with ragged drafts per step (0 to 3, some
    wrong, some right). The emitted tokens equal each request's plain greedy decode."""
    prompts = {0: [4, 11, 22, 33, 44], 1: [7, 8, 9], 2: [60, 61, 62, 63, 64, 65, 66]}
    steps = 12
    ref, ref_kv = _plain_model(seed=57)
    want = {}
    for s, pr in prompts.items():
        out = [int(_prompt(ref, ref_kv, s, pr)[-1].argmax())]
        while len(out) < steps:
            pos = len(pr) + len(out) - 1
            out.append(int(_run_qwen3_x_step(ref, ref_kv, [(s, [out[-1]], pos)], [s],
                                             bpr=BPR)[0].argmax()))
        want[s] = out

    model, kv = _flat_model(seed=57)
    got = {}
    for s, pr in prompts.items():
        got[s] = [int(_prompt(model, kv, s, pr)[-1].argmax())]
    plan = {0: [3, 1, 0, 2, 3, 3], 1: [0, 2, 3, 1, 0, 3], 2: [1, 3, 2, 0, 3, 1]}
    it = 0
    while any(len(got[s]) < steps for s in prompts):
        rows, drafts = [], {}
        for s, pr in prompts.items():
            if len(got[s]) >= steps:
                continue
            d = min(plan[s][it % len(plan[s])], K)
            n = len(got[s])
            future = want[s][n:n + d]
            dr = list(future) + [1] * (d - len(future))
            if d >= 2 and (it + s) % 2:
                dr[d - 1] = (dr[d - 1] + 5) % 96        # a wrong draft: rejected
            drafts[s] = dr
            rows.append((s, [got[s][-1]] + dr, len(pr) + n - 1))
        logits = _flat_step(model, kv, rows)
        argmax = logits.argmax(-1).tolist()
        off, slots, acc = 0, [], []
        for s, toks, _ in rows:
            t = argmax[off:off + len(toks)]
            off += len(toks)
            a = 0
            while a < len(drafts[s]) and drafts[s][a] == t[a]:
                a += 1
            got[s].extend(t[:a + 1])
            slots.append(s)
            acc.append(a + 1)
        model.note_spec_accepted(slots, acc)
        it += 1
    for s in prompts:
        assert got[s][:steps] == want[s], f"request {s}"


def test_runner_flattens_verify_rows_and_drops_missed_rows_positionally():
    """`flat_verify_batch` cuts a 3-token verify row into three decode rows (block table
    repeated, seq_len = position + 1, greedy), keeps the 1-token row and the prompt row, and
    `flat_verify_outputs` maps the tokens back. `_drop_missed_rows` then drops a missed
    request from every positional verify output instead of refusing."""
    from tnd.model_runner import ModelRunner, flat_verify_batch, flat_verify_outputs
    batch = dict(
        num_reqs=3, num_decodes=2, num_tokens=7,
        token_ids=np.array([5, 6, 7, 8, 1, 2, 3]), positions=np.array([9, 10, 11, 4, 0, 1, 2]),
        query_start_loc=np.array([0, 3, 4, 7]), seq_lens=np.array([12, 5, 3]),
        sample_indices=np.array([2, 3, 6]), spec_k=np.array([2, 0, 0]), num_spec_rows=1,
        block_table=np.array([[1, 2, 3], [4, 0, 0], [5, 0, 0]]),
        req_ids=np.array([70, 71, 72]), req_slots=np.array([0, 1, 2]),
        temperature=np.array([0.8, 0.8, 0.8], dtype=np.float32))
    step = flat_verify_batch(batch)
    fb = step.batch
    assert step.flat and fb["num_decodes"] == 4 and fb["num_reqs"] == 5
    assert fb["seq_lens"].tolist() == [10, 11, 12, 5, 3]
    assert fb["query_start_loc"].tolist() == [0, 1, 2, 3, 4, 7]
    assert fb["sample_indices"].tolist() == [0, 1, 2, 3, 6]
    assert fb["block_table"][:3].tolist() == [[1, 2, 3]] * 3
    assert fb["req_ids"].tolist() == [70, 70, 70, 71, 72]
    assert fb["temperature"].tolist() == pytest.approx([0, 0, 0, 0.8, 0.8])
    out = flat_verify_outputs(step, {"req_ids": fb["req_ids"], "tokens": np.array([9, 8, 7, 6, 5]),
                                     "finished": np.zeros(5, dtype=bool)})
    assert out["tokens"].tolist() == [9, 6, 5] and out["req_ids"].tolist() == [70, 71, 72]
    assert out["per_position_argmax"][0].tolist() == [9, 8, 7]
    assert out["per_position_argmax"][1] is None

    out.update(accepted_counts=np.array([3, 1, 1]), spec_verify=np.array([1, 0, 0], dtype=bool),
               spec_hit_eos=np.array([False]))
    kept = ModelRunner._drop_missed_rows(out, frozenset({70}))
    assert kept["req_ids"].tolist() == [71, 72] and kept["tokens"].tolist() == [6, 5]
    assert kept["per_position_argmax"] == [None, None]
    assert kept["accepted_counts"].tolist() == [1, 1]
    assert kept["spec_hit_eos"].size == 0
    with pytest.raises(RuntimeError, match="accept decision"):
        ModelRunner._drop_missed_rows(dict(out, spec_accept=np.ones(1)), frozenset({70}))


def test_a_kv_only_model_takes_the_flat_route_with_the_capability_alone():
    """The runner's flat route needs only ``flat_spec_verify_on``: a KV-only model (no
    recurrent state, no grouping hooks, as gpt-oss would be) gets the flattened batch, its
    accepted counts are a no-op, and the launch path refuses a step with drafts."""
    import types
    from tnd.model_runner import GenerationModelRunner
    kv_only = types.SimpleNamespace(flat_spec_verify_on=True)
    runner = types.SimpleNamespace(model=kv_only,
                                   _request_slots=GenerationModelRunner._request_slots)
    batch = dict(
        num_reqs=2, num_decodes=2, num_tokens=3, token_ids=np.array([5, 6, 8]),
        positions=np.array([9, 10, 4]), query_start_loc=np.array([0, 2, 3]),
        seq_lens=np.array([11, 5]), sample_indices=np.array([1, 2]), spec_k=np.array([1, 0]),
        num_spec_rows=1, block_table=np.array([[1, 2, 3], [4, 0, 0]]),
        req_ids=np.array([70, 71]), req_slots=np.array([0, 1]))
    step = GenerationModelRunner._flat_verify_begin(runner, batch, None)
    assert step.flat and step.batch["num_decodes"] == 3
    assert step.batch["seq_lens"].tolist() == [10, 11, 5]
    assert GenerationModelRunner.note_spec_accepted(runner, [70], [2]) == 0
    with pytest.raises(RuntimeError, match="synchronous serve loop"):
        GenerationModelRunner._flat_verify_begin(runner, batch, None, launch=True)
    plain = types.SimpleNamespace(model=types.SimpleNamespace(),
                                  _request_slots=GenerationModelRunner._request_slots)
    assert GenerationModelRunner._flat_verify_begin(plain, batch, None) is None


def test_fused_flat_steps_and_eager_flat_steps_interleave_to_plain_greedy_decode(monkeypatch):
    """A decode-only flat step runs the fused route (`_forward_flat_fused`: projection, two
    kernels, out_proj; on CPU the kernels' torch references) when the GDN kernels are present.
    Steps alternate between it and the eager route (`_flat_verify` plus `flat_commit_rows`),
    which share the buffers and the meaning of pending, base and applied: the greedy tokens
    equal plain greedy decode, and the folded state matches plain decode."""
    import tnd.models.qwen3_x_moe as qx
    prompts = {0: [4, 11, 22, 33, 44], 1: [7, 8, 9]}
    steps = 10
    ref, ref_kv = _plain_model(seed=58)
    want = {}
    for s, pr in prompts.items():
        out = [int(_prompt(ref, ref_kv, s, pr)[-1].argmax())]
        while len(out) < steps:
            pos = len(pr) + len(out) - 1
            out.append(int(_run_qwen3_x_step(ref, ref_kv, [(s, [out[-1]], pos)], [s],
                                             bpr=BPR)[0].argmax()))
        want[s] = out

    model, kv = _flat_model(seed=58)
    got = {s: [int(_prompt(model, kv, s, pr)[-1].argmax())] for s, pr in prompts.items()}
    calls = []
    real = qx.Qwen3XGatedDeltaNet._forward_flat_fused

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(qx.Qwen3XGatedDeltaNet, "_forward_flat_fused", spy)
    plan = {0: [3, 2, 0, 3, 1], 1: [1, 3, 2, 0, 3]}
    it = 0
    while any(len(got[s]) < steps for s in prompts):
        fused = it % 2 == 0
        monkeypatch.setattr(qx, "_GDN_KERNELS_ON_CPU", fused)
        monkeypatch.setattr(qx, "_gdn_kernels", (lambda: (None,) * 5) if fused else (lambda: None))
        rows, drafts = [], {}
        for s, pr in prompts.items():
            if len(got[s]) >= steps:
                continue
            n = len(got[s])
            d = plan[s][it % len(plan[s])]
            dr = list(want[s][n:n + d]) + [1] * max(0, d - len(want[s][n:n + d]))
            if d >= 2 and it % 3 == 1:
                dr[1] = (dr[1] + 3) % 96                            # a rejected draft
            drafts[s] = dr
            rows.append((s, [got[s][-1]] + dr, len(pr) + n - 1))
        before = len(calls)
        argmax = _flat_step(model, kv, rows).argmax(-1).tolist()
        assert (len(calls) > before) == fused
        off, slots, acc = 0, [], []
        for s, toks, _ in rows:
            t = argmax[off:off + len(toks)]
            off += len(toks)
            a = 0
            while a < len(drafts[s]) and drafts[s][a] == t[a]:
                a += 1
            got[s].extend(t[:a + 1])
            slots.append(s)
            acc.append(a + 1)
        model.note_spec_accepted(slots, acc)
        it += 1
    for s in prompts:
        assert got[s][:steps] == want[s], f"request {s}"
