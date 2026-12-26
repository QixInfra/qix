"""tnd.serve tells the runner when the server's default penalties are active, and the
runner then holds their memory before the KV pool takes it."""

import types

import pytest

torch = pytest.importorskip("torch")

from test_kv_growth import MIB, FakeLib, probe  # noqa: E402

from tnd import kv_growth as kg  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.sampler import Sampler, penalised_step_bytes, seed_from_batch  # noqa: E402
from tnd.serve import served_default_penalties  # noqa: E402


def test_only_a_default_repetition_penalty_other_than_one_counts():
    assert served_default_penalties({}) is False
    assert served_default_penalties({"default_temperature": 0.7}) is False
    assert served_default_penalties({"default_repetition_penalty": 1.0}) is False
    assert served_default_penalties({"default_repetition_penalty": 1.1}) is True
    assert served_default_penalties({"default_repetition_penalty": 0.9}) is True


def test_the_kv_growth_leaves_a_penalised_step_and_the_tables_exist_before_it():
    """The pool's growth after the captures maps every free byte beyond ``Grower.keep``, so the
    tables must be allocated by then and ``keep`` must hold a penalised step."""
    rows, vocab = 8, 4096
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.device, r.dtype, r.sampler = "cpu", torch.bfloat16, Sampler()
    r.config, r._engine_vocab_size = types.SimpleNamespace(vocab_size=vocab), None
    assert r._allocate_penalty_tables(2 * rows) == 0
    tables = r._penalty_state
    assert tables.slots == 2 * rows
    # No CUDA device: the measurement fails and the count from the code stands in.
    need = r._penalised_step_bytes = r._measure_penalised_sampler(rows, vocab)
    assert need == penalised_step_bytes(rows, vocab)

    lib = FakeLib()
    sp = kg.KvSpace(capacity=8192, blocks=1024, device="cpu", lib=lib)
    sp.tensor((2, 8192, 1024), 1, torch.uint8)            # 2 KiB a block
    mem = types.SimpleNamespace(free=8 * MIB, blocks=1024)

    def grow(n):
        mem.free -= (n - mem.blocks) * 2 * 1024
        mem.blocks = n
        return True
    margin, left = MIB // 4, MIB // 8
    r._kv_grower = kg.Grower(sp, probe(rows=4096, reserve=margin), 0.9, set_blocks=lambda n: None,
                             mem=lambda release: (mem.free, 128 * MIB, 0))
    r._kv_grower.measured_serve_step([(margin, left)])     # steps without a penalised row
    assert r._kv_grower.keep == margin + left < need
    r._keep_penalised_step()
    r._kv_grower.attach(grow, keep_util_share=False, why="test")
    assert mem.blocks > 1024, "the pool grew"
    assert need + left <= mem.free < need + left + MIB // 4
    # The loop's first seed uses those tables; it allocates nothing.
    seed_from_batch(r, {"penalty_seed_slots": [3], "penalty_num_slots": 2 * rows,
                        "penalty_seed_prompt_len": [2], "penalty_seed_offsets": [0, 3],
                        "penalty_seed_tokens": [5, 6, 7]}, vocab, "cpu")
    assert r._penalty_state is tables and int(tables.count[3, 7]) == 1
