"""Served-path penalties: tnd.sampler.PenaltyState and the sampler's `penalty=` argument.

CPU only. The reference formulas are Hugging Face's RepetitionPenaltyLogitsProcessor (repetition
over prompt and output) and vLLM's apply_penalties (frequency and presence over output only).
"""

import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from tnd.sampler import COUNT_MAX, PenaltyState, penalised_step_bytes, penalty_step
from tnd.sampler import RowSampling, Sampler, SamplingParams, TokenHistory, _apply_penalties

V = 64


def _reference(logits, prompt, output, rep, freq, pres):
    """vLLM's formula on one row, fp32, from a full history."""
    x = logits.float().clone()
    counts = torch.bincount(torch.tensor(output, dtype=torch.long), minlength=V).float() \
        if output else torch.zeros(V)
    seen = counts > 0
    if prompt:
        seen[torch.tensor(prompt, dtype=torch.long)] = True
    scaled = torch.where(x > 0, x / rep, x * rep)
    x = torch.where(seen, scaled, x)
    x = x - freq * counts
    x = x - pres * (counts > 0).float()
    return x


def _batch(slots, rep, freq, pres, seeds=None):
    b = {"penalty_slots": np.asarray(slots, dtype=np.int32),
         "repetition_penalty": np.asarray(rep, dtype=np.float32),
         "frequency_penalty": np.asarray(freq, dtype=np.float32),
         "presence_penalty": np.asarray(pres, dtype=np.float32)}
    return b


def _seed(st, histories):
    """histories: {slot: (prompt, output)}"""
    slots, plen, offs, toks = [], [], [0], []
    for s, (p, o) in histories.items():
        slots.append(s)
        plen.append(len(p))
        toks += list(p) + list(o)
        offs.append(len(toks))
    st.seed(np.array(slots), np.array(plen), np.array(offs), np.array(toks, dtype=np.int32))


def test_repetition_matches_hf_processor():
    torch.manual_seed(0)
    prompt, output = [3, 5, 7, 7], [9, 3, 11]
    for p in (1.1, 1.3, 0.8):
        logits = torch.randn(1, V) * 4
        st = PenaltyState(V, "cpu", 4)
        _seed(st, {2: (prompt, output)})
        step = penalty_step(_batch([2], [p], [0.0], [0.0]), 1, "cpu")
        got = st.apply(logits, step)
        try:
            from transformers import RepetitionPenaltyLogitsProcessor
            ids = torch.tensor([prompt + output])
            want = RepetitionPenaltyLogitsProcessor(penalty=p)(ids, logits.clone())
        except ImportError:
            want = _reference(logits[0], prompt, output, p, 0.0, 0.0).unsqueeze(0)
        assert torch.allclose(got, want, rtol=1e-6, atol=0)
        assert int(got.argmax()) == int(want.argmax())


def test_all_three_match_vllm_formula_exactly_and_prompt_only_token_gets_repetition_only():
    torch.manual_seed(1)
    logits = torch.randn(1, V) * 3
    prompt, output = [1, 2, 2], [4, 4, 4, 2]
    st = PenaltyState(V, "cpu", 2)
    _seed(st, {0: (prompt, output)})
    got = st.apply(logits, penalty_step(_batch([0], [1.2], [0.5], [0.25]), 1, "cpu"))[0]
    want = _reference(logits[0], prompt, output, 1.2, 0.5, 0.25)
    assert torch.equal(got, want)
    # token 1 is only in the prompt: repetition only, no frequency or presence
    x = float(logits[0, 1])
    assert float(got[1]) == pytest.approx(x / 1.2 if x > 0 else x * 1.2, rel=1e-6)


def test_neutral_and_unpenalised_rows_are_bit_identical():
    torch.manual_seed(2)
    logits = torch.randn(3, V)
    st = PenaltyState(V, "cpu", 4)
    _seed(st, {0: ([1, 2], [3]), 1: ([4], [])})
    # row 0 penalised, row 1 neutral values on a slot, row 2 slot -1
    got = st.apply(logits, penalty_step(_batch([0, 1, -1], [1.3, 1.0, 1.0], [0.2, 0.0, 0.0],
                                                [0.0, 0.0, 0.0]), 3, "cpu"))
    assert torch.equal(got[1], logits[1])
    assert torch.equal(got[2], logits[2])
    assert not torch.equal(got[0], logits[0])
    assert penalty_step(_batch([-1, -1], [1, 1], [0, 0], [0, 0]), 2, "cpu") is None
    assert penalty_step({}, 2, "cpu") is None


def test_update_then_apply_matches_reference_over_twenty_steps():
    torch.manual_seed(3)
    prompt = [5, 6, 7]
    out = []
    st = PenaltyState(V, "cpu", 4)
    _seed(st, {3: (prompt, [])})
    step = penalty_step(_batch([-1, 3], [1.0, 1.15], [0.0, 0.3], [0.0, 0.1]), 2, "cpu")
    for _ in range(20):
        logits = torch.randn(2, V)
        got = st.apply(logits, step)
        assert torch.equal(got[1], _reference(logits[1], prompt, out, 1.15, 0.3, 0.1))
        tok = torch.tensor([0, int(got[1].argmax())])
        st.update(step, tok)
        out.append(int(tok[1]))


def test_the_output_count_stops_at_its_maximum():
    # The count is int16. A token generated once more than that must stay at 32,767: a wrap to
    # -32,768 would turn the penalty into a bonus and drop the token from the output history.
    st = PenaltyState(V, "cpu", 1)
    _seed(st, {0: ([], [3] * (COUNT_MAX - 1))})
    step = penalty_step(_batch([0], [1.0], [1.0], [0.5]), 1, "cpu")
    for _ in range(3):
        st.update(step, torch.tensor([3]))
        assert int(st.count[0, 3]) == COUNT_MAX
    got = st.apply(torch.zeros(1, V), step)
    assert float(got[0, 3]) == -(COUNT_MAX + 0.5)


def test_reseed_wipes_previous_owner():
    st = PenaltyState(V, "cpu", 4)
    _seed(st, {1: ([1, 2, 3], [4, 4])})
    _seed(st, {1: ([9], [])})
    assert int(st.count[1].sum()) == 0
    assert st.prompt_seen[1].nonzero().flatten().tolist() == [9]


def test_state_takes_its_final_size_at_the_first_seed_and_refuses_slots_past_it():
    # One allocation at penalty_num_slots: a doubling in the middle of serving would hold
    # the old and new tables at once, which the start-up memory probe never priced.
    st = PenaltyState(V, "cpu", 20)
    _seed(st, {0: ([1], [2])})
    assert st.slots == 20
    t = st.count
    _seed(st, {12: ([3], [])})
    assert st.count is t and int(st.count[0, 2]) == 1
    with pytest.raises(ValueError):
        _seed(st, {20: ([3], [])})


def test_sample_rows_greedy_with_penalty_and_history_still_refused():
    torch.manual_seed(4)
    logits = torch.randn(2, V)
    logits[0, 7] = 10.0          # would win, but it is penalised hard
    logits[0, 8] = 9.0
    st = PenaltyState(V, "cpu", 2)
    _seed(st, {0: ([7], [])})
    step = penalty_step(_batch([0, -1], [3.0, 1.0], [0.0, 0.0], [0.0, 0.0]), 2, "cpu")
    rows = RowSampling(torch.zeros(2), torch.ones(2), torch.full((2,), -1), torch.zeros(2),
                       all_greedy=True)
    tok, _ = Sampler.sample_rows(logits, rows, penalty=(st, step))
    assert int(tok[0]) == 8
    assert int(tok[1]) == int(logits[1].argmax())
    assert int(st.count[0, 8]) == 1      # the sampled token was counted
    with pytest.raises(NotImplementedError):
        Sampler.sample_rows(logits, rows, [[1], [2]])


def test_scalar_sample_greedy_with_penalty():
    logits = torch.zeros(1, V)
    logits[0, 3] = 5.0
    logits[0, 4] = 4.9
    st = PenaltyState(V, "cpu", 1)
    _seed(st, {0: ([], [3])})
    step = penalty_step(_batch([0], [1.0], [0.5], [0.0]), 1, "cpu")
    tok, _ = Sampler.sample(logits, SamplingParams(temperature=0.0), penalty=(st, step))
    assert int(tok[0]) == 4


def test_in_process_repetition_covers_the_prompt():
    logits = torch.zeros(1, V)
    logits[0, 10] = 2.0
    hist = [TokenHistory([], [10])]
    out = _apply_penalties(logits, hist, 2.0, 0.0, 0.0)
    assert float(out[0, 10]) == pytest.approx(1.0)
    # a plain list keeps output-only repetition
    out = _apply_penalties(logits, [[]], 2.0, 0.0, 0.0)
    assert float(out[0, 10]) == pytest.approx(2.0)


def test_logits_wider_than_the_state_vocabulary():
    torch.manual_seed(5)
    logits = torch.randn(2, V + 6)
    st = PenaltyState(V, "cpu", 2)
    _seed(st, {0: ([1], [2, 2])})
    step = penalty_step(_batch([-1, 0], [1.0, 1.4], [0.0, 0.1], [0.0, 0.2]), 2, "cpu")
    got = st.apply(logits, step)
    assert got.shape == logits.shape
    assert torch.equal(got[0], logits[0])
    assert torch.equal(got[1, V:], logits[1, V:])
    assert torch.equal(got[1, :V], _reference(logits[1, :V], [1], [2, 2], 1.4, 0.1, 0.2))
    st.update(step, torch.tensor([0, V + 3]))     # a padded entry is clamped, never out of range


def test_unpenalised_rows_are_the_plain_fp32_cast_and_nan_is_guarded_on_penalised_rows():
    # apply works on the penalised rows only: the other rows are logits.float() untouched
    # (their NaN stays for the pick's own guard), a penalised row's NaN becomes 0.
    logits = torch.randn(3, V, dtype=torch.bfloat16)
    logits[0, 5] = float("nan")
    logits[1, 6] = float("nan")
    st = PenaltyState(V, "cpu", 4)
    _seed(st, {1: ([2], [3])})
    step = penalty_step(_batch([-1, 1, -1], [1.0, 1.2, 1.0], [0.0, 0.5, 0.0],
                               [0.0, 0.1, 0.0]), 3, "cpu")
    got = st.apply(logits, step)
    assert got.dtype == torch.float32
    ref0 = logits[0].float()
    assert torch.equal(got[0].isnan(), ref0.isnan())
    assert torch.equal(torch.nan_to_num(got[0]), torch.nan_to_num(ref0))
    assert torch.equal(got[2], logits[2].float())
    assert not got[1].isnan().any() and float(got[1, 6]) == 0.0
    clean = torch.nan_to_num(logits[1:2].float(), nan=0.0)
    want = _reference(clean[0], [2], [3], 1.2, 0.5, 0.1)
    assert torch.allclose(got[1], want, atol=0, rtol=0)
    assert logits[1, 6].isnan()          # the input is never written


class _LiveBytes(TorchDispatchMode):
    """The most bytes of tensor storage alive at once, over every op run inside."""

    def __init__(self):
        super().__init__()
        self.sizes, self.now, self.peak = {}, 0, 0

    def _dead(self, key):
        self.now -= self.sizes.pop(key)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if not isinstance(t, torch.Tensor):
                continue
            st = t.untyped_storage()
            if st._cdata not in self.sizes:
                self.sizes[st._cdata] = st.nbytes()
                self.now += st.nbytes()
                weakref.finalize(st, self._dead, st._cdata)
        self.peak = max(self.peak, self.now)
        return out


def test_a_penalised_step_holds_the_bytes_the_start_up_probe_counts():
    # The start-up probe keeps `penalised_step_bytes` free when it cannot measure. One neutral
    # row makes the step's worst case: the penalised rows are then a copy. The slot arrays
    # (rows x 4 bytes) are the slack below.
    rows, vocab = 64, 4096
    for dtype in (torch.bfloat16, torch.float32):
        peak = {}
        for neutral in (0, 1):
            slots = np.arange(rows)
            slots[rows - neutral:] = -1
            st = PenaltyState(vocab, "cpu", rows)
            st._grow(1)
            step = penalty_step(_batch(slots, [1.1] * rows, [0.1] * rows, [0.1] * rows), rows, "cpu")
            with torch.inference_mode(), _LiveBytes() as live:
                Sampler.sample(torch.zeros((rows, vocab), dtype=dtype), SamplingParams(),
                               penalty=(st, step))
            peak[neutral] = live.peak
        counted = penalised_step_bytes(rows, vocab, logits_bytes=dtype.itemsize)
        assert peak[0] < peak[1] <= counted + 64 * rows
        assert peak[1] > 0.95 * counted
