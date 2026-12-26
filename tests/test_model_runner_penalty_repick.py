"""The penalised decode step on the graph path, off a GPU.

`GenerationModelRunner._forward_impl` replays the decode graph with ``late_mask=True`` for a
step with penalised rows, penalises the logits the graph left behind (``late_logits``),
picks again with ``CUDAGraphRunner.repick`` and adds the tokens to the PenaltyState. These
tests drive the real `_forward_impl` over a tiny random Llama on CPU with a stub graph
runner, and check:

- the replay is asked for its logits, ``repick`` runs once, the eager forward and the eager
  sampler never run, and each penalised row's count rises by exactly one;
- a failure in the repick raises: it must not fall back to an eager forward, which would run
  the step twice per penalised step and still return correct tokens (the failure would only
  show as ITL);
- a token the grammar forbids never wins, whatever penalty the server accepts, on the two
  picks that run outside a decode graph (the eager step and the prompt rows' pick).
"""

import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
if _PY in sys.path:
    sys.path.remove(_PY)
sys.path.insert(0, _PY)

from tnd import _cuda_ops  # noqa: E402
from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.models.llama import TndLlamaForCausalLM  # noqa: E402
from tnd.sampler import PenaltyState, Sampler, SamplingParams  # noqa: E402

BLOCK = 16
VOCAB = 256


def _model():
    from transformers import LlamaConfig
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
        rms_norm_eps=1e-6, tie_word_embeddings=False)
    torch.manual_seed(0)
    return TndLlamaForCausalLM(cfg).to(torch.float32).eval(), cfg


class StubGraphRunner:
    """What `_forward_impl` reads of a CUDAGraphRunner on the decode path: `run` returns
    views of static outputs and leaves the step's logits in ``late_logits`` when asked."""

    _plan_fam = None
    _collective_forward = False
    last_route = None

    def __init__(self, n, logits, fail_repick=False):
        self.static_tok = torch.full((n,), -1, dtype=torch.int32)
        self.static_fin = torch.zeros((n,), dtype=torch.int32)
        self.logits = logits
        self.late_logits = None
        self.run_calls = []
        self.repick_calls = []
        self.fail_repick = fail_repick

    def run(self, **kw):
        self.run_calls.append(kw)
        n = len(kw["seq_lens_cpu"])
        # The graph's own pick, on raw logits.
        self.static_tok[:n] = self.logits[:n].argmax(dim=1).to(torch.int32)
        if kw.get("late_mask"):
            self.late_logits = self.logits[:n]
        return self.static_tok[:n], self.static_fin[:n]

    def repick(self, logits, num_reqs, sampling_cohort):
        self.repick_calls.append((logits.clone(), num_reqs, sampling_cohort))
        if self.fail_repick:
            raise RuntimeError("repick refused the logits")
        self.static_tok[:num_reqs] = logits[:num_reqs].argmax(dim=1).to(torch.int32)


class NoSampler(Sampler):
    def sample(self, *a, **k):
        raise AssertionError("the eager sampler ran on a graphed penalised step")

    def sample_rows(self, *a, **k):
        raise AssertionError("the eager sampler ran on a graphed penalised step")


def _runner(graph):
    model, cfg = _model()
    kv = PagedKVCache(num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
                      head_dim=cfg.hidden_size // cfg.num_attention_heads, num_blocks=16,
                      block_size=BLOCK, dtype=torch.float32, device="cpu")
    kv._flashinfer_runner = None
    forwards = []
    model.register_forward_hook(lambda m, i, o: forwards.append(1))
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    for k, v in dict(
            model=model, kv_cache=kv, device="cpu", sampler=NoSampler(), config=cfg,
            max_batch_size=8, max_blocks_per_seq=16, _use_cuda_graph=True, _graph_runner=graph,
            _step_plan=None, eos_token_ids=[], _last_token_store=None, _launch_split=None,
            _engine_vocab_size=VOCAB).items():
        setattr(r, k, v)
    return r, forwards


def _decode_batch(n, pen_slots):
    """n decode rows (one token each, seq len 4); ``pen_slots[i]`` -1 = not penalised."""
    return {
        "num_reqs": n, "num_tokens": n, "num_decodes": n, "num_prefills": 0,
        "token_ids": np.arange(1, n + 1, dtype=np.int64),
        "positions": np.full(n, 3, dtype=np.int64),
        "slot_mapping": (np.arange(n) * BLOCK + 3).astype(np.int64),
        "block_table": np.arange(n, dtype=np.int64).reshape(n, 1),
        "seq_lens": np.full(n, 4, dtype=np.int64),
        "query_start_loc": np.arange(n + 1, dtype=np.int64),
        "sample_indices": np.arange(n, dtype=np.int64),
        "req_ids": np.arange(10, 10 + n, dtype=np.uint64),
        "req_indices": np.arange(n, dtype=np.int32),
        "max_seq_len": 4,
        "penalty_slots": np.asarray(pen_slots, dtype=np.int32),
        "repetition_penalty": np.where(np.asarray(pen_slots) >= 0, 5.0, 1.0).astype(np.float32),
        "frequency_penalty": np.zeros(n, dtype=np.float32),
        "presence_penalty": np.zeros(n, dtype=np.float32),
    }


def _state_with_history(slot_hist):
    st = PenaltyState(VOCAB, "cpu", 4)
    slots, plen, offs, toks = [], [], [0], []
    for s, (p, o) in slot_hist.items():
        slots.append(s)
        plen.append(len(p))
        toks += list(p) + list(o)
        offs.append(len(toks))
    st.seed(np.array(slots), np.array(plen), np.array(offs), np.array(toks, dtype=np.int32))
    return st


def test_a_penalised_graph_step_repicks_once_and_counts_each_penalised_row_once():
    n = 3
    logits = torch.randn(n, VOCAB) * 0.1
    logits[0, 7] = 5.0            # row 0 (penalised, 7 in its prompt) would pick 7
    logits[0, 9] = 4.0
    logits[1, 7] = 5.0            # row 1 is not penalised: keeps 7
    logits[2, 11] = 5.0           # row 2 (penalised, 11 not in its history) keeps 11
    graph = StubGraphRunner(n, logits)
    r, forwards = _runner(graph)
    r._penalty_state = _state_with_history({0: ([7], []), 2: ([3], [])})
    before = r._penalty_state.count.clone()
    with torch.inference_mode():
        out = r._forward_impl(_decode_batch(n, [0, -1, 2]), SamplingParams(temperature=0))
    assert len(graph.run_calls) == 1 and graph.run_calls[0]["late_mask"] is True
    assert len(graph.repick_calls) == 1
    pen_logits, num_reqs, _ = graph.repick_calls[0]
    assert num_reqs == n
    assert float(pen_logits[0, 7]) == pytest.approx(1.0)   # 5.0 / 5
    assert torch.equal(pen_logits[1], logits[1])            # unpenalised row untouched
    assert forwards == [], "the eager forward ran on a graphed step"
    assert out["tokens"].tolist()[:n] == [9, 7, 11]
    diff = r._penalty_state.count.long() - before.long()
    assert int(diff.sum()) == 2
    assert int(diff[0, 9]) == 1 and int(diff[2, 11]) == 1


def test_a_repick_failure_raises_instead_of_running_the_step_again_eagerly():
    n = 2
    graph = StubGraphRunner(n, torch.randn(n, VOCAB), fail_repick=True)
    r, forwards = _runner(graph)
    r._penalty_state = _state_with_history({0: ([1], []), 1: ([2], [])})
    with torch.inference_mode(), pytest.raises(RuntimeError, match="repick refused"):
        r._forward_impl(_decode_batch(n, [0, 1]), SamplingParams(temperature=0))
    assert forwards == []


#: What the CUDA `apply_grammar_penalty` writes into a forbidden entry, per logit dtype
#: (`mask_sentinel` in csrc/sampling/apply_grammar_penalty.cu).
MASKED = {torch.float16: -65504.0, torch.bfloat16: -3.38953e38, torch.float32: -1e38}


def _mask_kernel(logits, bitmasks):
    """CPU twin of the CUDA `apply_grammar_penalty`: bit 1 = allowed, writes in place."""
    bits = bitmasks.to(torch.int64).unsqueeze(-1) >> torch.arange(32)
    allowed = (bits & 1).reshape(bitmasks.shape[0], -1)[:, :logits.shape[1]].bool()
    logits.masked_fill_(~allowed, MASKED[logits.dtype])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pick", ["greedy", "sampled", "per-row"])
def test_a_token_the_grammar_forbids_never_wins_under_an_extreme_penalty(monkeypatch, dtype, pick):
    # Each row's grammar allows only token 9, at logit -20. A small repetition penalty lifts a
    # forbidden token of the history (row 0) toward 0; a large one pushes an allowed token of
    # the history (rows 1 and 2) below the value a masked entry holds.
    monkeypatch.setattr(_cuda_ops, "available", lambda op: op == "apply_grammar_penalty")
    monkeypatch.setattr(_cuda_ops, "apply_grammar_penalty", _mask_kernel)
    n = 3
    logits = torch.zeros(n, VOCAB, dtype=dtype)
    logits[:, 9] = -20.0
    batch = _decode_batch(n, [0, 1, 2])
    batch["repetition_penalty"] = np.array([1e-4, 4e3, 1e30], dtype=np.float32)
    batch["grammar_rows"] = n
    batch["logit_bitmasks"] = np.zeros((n, VOCAB // 32), dtype=np.uint32)
    batch["logit_bitmasks"][:, 0] = 1 << 9
    params = SamplingParams(temperature=0 if pick == "greedy" else 1.0)
    if pick == "per-row":
        batch.update(sampling_uniform=0, temperature=np.ones(n, dtype=np.float32),
                     top_p=np.ones(n, dtype=np.float32), top_k=np.full(n, -1, dtype=np.int32),
                     min_p=np.zeros(n, dtype=np.float32))
    hist = {0: ([7], []), 1: ([9, 7], []), 2: ([9, 7], [])}

    r, _ = _runner(None)
    r._use_cuda_graph, r.sampler = False, Sampler()
    r.model.register_forward_hook(lambda m, i, o: logits.clone())
    r._penalty_state = _state_with_history(hist)
    with torch.inference_mode():
        out = r._forward_impl(batch, params)
    assert out["tokens"].tolist() == [9] * n
    assert r._penalty_state.count[:n, 9].tolist() == [1] * n

    r._penalty_state = _state_with_history(hist)
    with torch.inference_mode():
        tok, _ = r._sample_pf_graph_logits(logits.clone(), batch, params, greedy=pick == "greedy")
    assert tok.tolist() == [9] * n
