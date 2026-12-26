"""Sampling at the row cap is kept out of the KV pool.

Qwen2.5-0.5B-Instruct (vocab 151,936) on one 16 GB RTX 5080 (2026-12-17):
auto-config chose max_num_seqs=905 from the whole pool, and the start-up pool was priced with a
0.60 GiB prefill reserve measured by greedy steps. The serving-step check then captured a
sampling graph for 905 rows (its pool kept 1.57 GiB), and the next eager sample asked for
526 MiB with 0.33 GiB free. These tests check the arithmetic on the CPU with those numbers.

    PYTHONPATH=python python3 -m pytest tests/test_serve_sampler_row_reserve.py -q
"""
from __future__ import annotations

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import memory_probe as mp  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2
VOCAB = 151_936          # Qwen2.5-0.5B-Instruct
ROWS = 905               # what auto-config chose on the 16 GB cards


def test_one_fp32_copy_matches_the_failed_allocation():
    # The failed request was one fp32 [905, vocab] tensor: 526 MiB in the log (allocator rounding).
    one = ROWS * VOCAB * 4
    assert 524 * MIB < one <= 526 * MIB


def test_sampler_bytes_covers_what_the_5080_start_needed():
    eager = mp.sampler_bytes(ROWS, VOCAB, logits_bytes=2, graph=False)
    both = mp.sampler_bytes(ROWS, VOCAB, logits_bytes=2, graph=True)
    assert both == 2 * eager
    # The serving check needed the graph's 1.57 GiB plus an eager sample that had taken
    # 2.20 - 0.33 - 1.57 = 0.30 GiB before its 526 MiB request failed.
    assert both >= int((1.57 + 0.30) * GIB) + 526 * MIB
    # and no more than 2x what the 5060 Ti starts measured per row (3.59 fp32 copies eager)
    assert both <= 2 * int(3.6 * ROWS * VOCAB * 4)


def test_sampler_bytes_zero_without_rows_or_vocab():
    assert mp.sampler_bytes(0, VOCAB) == 0
    assert mp.sampler_bytes(ROWS, 0) == 0


def test_sampler_reserve_adds_eager_above_prefill_and_the_graph_whole():
    prefill = int(0.60 * GIB)
    eager = int(1.8 * GIB)
    graph = int(1.57 * GIB)
    assert mp.sampler_reserve(prefill, eager, graph) == eager - prefill + graph
    # an eager sample smaller than the prefill reserve fits inside it; the graph still adds
    assert mp.sampler_reserve(prefill, int(0.2 * GIB), graph) == graph
    # no graph (collective forward, graphs off): only the eager excess
    assert mp.sampler_reserve(prefill, eager, 0) == eager - prefill


def test_5080_start_has_room_for_the_serving_check():
    # Free at the serving check was 2.20 GiB. The fix keeps the reserve on top of it.
    prefill = int(0.60 * GIB)
    eager = mp.sampler_bytes(ROWS, VOCAB, graph=False)
    free_then = int(2.20 * GIB) + mp.sampler_reserve(prefill, eager, eager)
    need = int(1.57 * GIB) + eager      # the graph's pool, then one eager sample
    assert free_then > need


def test_probe_line_names_the_sampling_reserve():
    p = mp.MemoryProbe(rows=1024, fit_points=[(1024, 1)], other_peaks=[], walk=[],
                       reserved_growth=0, prefill_bytes=1, setup_bytes=1,
                       sampler_bytes=int(2.5 * GIB))
    assert "sampling at the row cap 2.50 GiB" in p.line()
    p.sampler_bytes = 0
    assert "sampling at the row cap" not in p.line()


def test_auto_config_prices_sampling_from_config_json():
    from tnd.serve import _sampler_bytes_for
    bf16 = types.SimpleNamespace(vocab_size=VOCAB, torch_dtype="bfloat16")
    fp32 = types.SimpleNamespace(vocab_size=VOCAB, torch_dtype="float32")
    assert _sampler_bytes_for(bf16, ROWS) == mp.sampler_bytes(ROWS, VOCAB, logits_bytes=2)
    assert _sampler_bytes_for(fp32, ROWS) == mp.sampler_bytes(ROWS, VOCAB, logits_bytes=4)
    assert _sampler_bytes_for(types.SimpleNamespace(), ROWS) == 0


def test_auto_config_rows_on_the_16gb_card():
    # est pool 1,108,659 tokens x 12,288 B/token at 1,225 tokens a row gave 905 rows. With the
    # sampling at 905 rows held back from the same bytes, the pool holds fewer rows.
    from tnd.serve import _sampler_bytes_for, _sustainable_max_num_seqs
    kv_per_tok, exp_len = 12_288, 1_225
    pool_bytes = 1_108_659 * kv_per_tok
    assert _sustainable_max_num_seqs(pool_bytes // kv_per_tok, exp_len) == ROWS
    held = _sampler_bytes_for(types.SimpleNamespace(vocab_size=VOCAB, torch_dtype="bfloat16"),
                              ROWS)
    rows = _sustainable_max_num_seqs((pool_bytes - held) // kv_per_tok, exp_len)
    assert 600 < rows < ROWS


def test_sampling_graph_possible():
    try:
        from tnd.model_runner import sampling_graph_possible
    except ImportError:  # torch missing
        import pytest
        pytest.skip("tnd.model_runner needs torch")

    plain = types.SimpleNamespace()
    assert sampling_graph_possible(plain, True, False)
    assert not sampling_graph_possible(plain, False, False)
    assert not sampling_graph_possible(plain, True, True)
    assert not sampling_graph_possible(types.SimpleNamespace(supports_cuda_graph=False), True,
                                       False)
    own = types.SimpleNamespace(plain_decode_graphs_skip=lambda: "records its own graphs")
    assert not sampling_graph_possible(own, True, False)
    none = types.SimpleNamespace(plain_decode_graphs_skip=lambda: None)
    assert sampling_graph_possible(none, True, False)
