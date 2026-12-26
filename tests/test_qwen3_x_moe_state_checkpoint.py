"""Save and restore of the Qwen3.5/3.6 linear-attention state at a block boundary (P2).

Plan: (lane P).

C++ (`BlockManager`) names the plane; `TndQwen3XMoeForCausalLM.save_state_checkpoint` and
`restore_state_checkpoint` copy the state. Everything runs on a CPU with the same tensor
copies the GPU path uses. Cases:

  1. save at a block boundary, wipe the slot, restore into another slot: conv window (the
     newest `kernel - 1` columns), recurrent state and `applied` come back bit-equal (the
     plane holds the recurrent state in bf16, so the test fills it with bf16-exact values;
     case 8 measures the rounding of a general fp32 state);
  2. misses leave the slot untouched and report False: no plane, a plane saved at another
     token count, a slot out of range; a save with the state not at the boundary attaches
     nothing; the engine's hold is released on every path that took it;
  3. with checkpoints off nothing is allocated and both calls return a miss at once;
  4. the plane layout is the one `linear_state_checkpoint_lanes` prices;
  5. the same round trip through the compiled `EngineCore` bindings (skipped when
     `_paged_core` is not built);
  6. the step hook (H6): it copies only what the scheduler names in the batch
     (``ckpt_save_plane``, ``ckpt_restore_plane``), saves before restores, calls no engine
     method, and refuses a served batch without the fields; with the switch off nothing is
     allocated and `kv_cache_spec` is unchanged;
  7. the KV host tier (W5.4): a state checkpoint plane is copied to host RAM and
     back with its token tag, the step's tier copies run before its checkpoint copies, the
     host plane slots follow the sessions the blocks hold, the restore price counts the
     plane, and the KV host tier no longer turns checkpoints off;
  8. the plane holds the recurrent state in bf16 (`state_plane_dtype`): the allocated bytes
     are the priced bytes, and a round trip of an fp32 state errs by at most 2**-8 of its
     largest value.

The last section covers the same model's dense layers in the checkpoint's block FP8
(`qwen3_x_moe.DenseFp8Residency`): where the route is on, the W8A8 arithmetic of the joined
layers, and the warm-up of every step row count outside a CUDA-graph capture.

No transformers needed: the model is built from a plain config namespace.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.kv_spec import PLANE_STATE_CHECKPOINT, plane_bytes, plane_kind  # noqa: E402
from tnd.models import qwen3_x_moe as q3  # noqa: E402
from tnd.models.qwen3_x_moe import (STATE_CHECKPOINTS_ENV, TndQwen3XMoeForCausalLM,  # noqa: E402
                                    hybrid_linear_cache_spec)

SLOTS, BLOCK = 4, 4
CFG = dict(
    model_type="qwen3_5_moe_text", vocab_size=128, hidden_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4,
    linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
    linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    num_experts=8, num_experts_per_tok=2, rms_norm_eps=1e-6, max_position_embeddings=4096,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    rope_parameters=dict(rope_type="default", rope_theta=10_000_000.0,
                         partial_rotary_factor=0.25))


class StubEngine:
    """The four `EngineCore` calls the model makes, with C++'s answers set by the test."""

    def __init__(self, plane=0):
        self.plane = plane            # what checkpoint_block and restore_checkpoint answer
        self.held = []                # restore_checkpoint holds not yet released
        self.attached = []
        self.restores = []            # every restore_checkpoint call
        self.planes = None            # what set_state_checkpoints was given

    def set_state_checkpoints(self, num_planes):
        self.planes = num_planes

    def undo_failed_rows(self, ids, num_tokens, requeue):
        self.undone = (ids.tolist(), num_tokens.tolist(), requeue.tolist())

    def checkpoint_block(self, req_idx, num_tokens, turn_end=False):
        self.attached.append((req_idx, num_tokens, turn_end))
        return self.plane

    def restore_checkpoint(self, req_idx, num_tokens):
        self.restores.append((req_idx, num_tokens))
        if self.plane >= 0:
            self.held.append((req_idx, num_tokens))
        return self.plane

    def release_checkpoint(self, req_idx, num_tokens):
        if (req_idx, num_tokens) not in self.held:
            return False
        self.held.remove((req_idx, num_tokens))
        return True


@pytest.fixture(autouse=True)
def _checkpoints_off_unless_a_test_turns_them_on(monkeypatch):
    """The served default is on (`STATE_CHECKPOINTS_DEFAULT_ON`). These tests allocate their
    planes by hand (`make_model`), so the switch starts at ``0`` here; a test that needs the
    model to allocate them itself sets ``1``."""
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "0")


def make_model(planes=2):
    model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    store = model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    if planes:
        model.allocate_state_checkpoints(planes)
    return model, store


def fill_slot(store, slot, applied, seed=0):
    """Random state in ``slot``. The recurrent state is bf16-exact: a plane holds it in bf16,
    so only such values round-trip bit-equal (`test_a_plane_holds_the_state_in_bf16...`
    covers a general fp32 state)."""
    g = torch.Generator().manual_seed(seed)
    store.conv[:, slot] = torch.randn(store.conv[:, slot].shape, generator=g).to(store.conv.dtype)
    store.ssm[:, slot] = torch.randn(store.ssm[:, slot].shape, generator=g).to(torch.bfloat16)
    store.applied[:, slot] = applied


def test_round_trip_is_bit_equal_and_releases_the_hold():
    model, store = make_model()
    fill_slot(store, 0, applied=2 * BLOCK - 1)
    engine = StubEngine(plane=1)
    assert model.save_state_checkpoint(engine, req_idx=7, slot=0, num_tokens=2 * BLOCK,
                                       turn_end=True) == 1
    assert engine.attached == [(7, 2 * BLOCK, True)]
    # a new request, on another slot, restores the same boundary
    assert model.restore_state_checkpoint(engine, req_idx=9, slot=2, num_tokens=2 * BLOCK)
    assert engine.held == []                       # release_checkpoint ran
    assert torch.equal(store.conv[:, 2, :, 1:], store.conv[:, 0, :, 1:])
    assert torch.equal(store.conv[:, 2, :, 0], torch.zeros_like(store.conv[:, 2, :, 0]))
    assert torch.equal(store.ssm[:, 2], store.ssm[:, 0])
    assert bool((store.applied[:, 2] == 2 * BLOCK - 1).all())
    # the other slots are untouched
    assert bool((store.applied[:, 1] == -1).all()) and not store.ssm[:, 1].any()


def test_misses_leave_the_slot_untouched():
    model, store = make_model()
    fill_slot(store, 0, applied=BLOCK - 1)
    engine = StubEngine(plane=0)
    # the state is not at the boundary: nothing attached, nothing copied
    assert model.save_state_checkpoint(engine, 1, 0, 2 * BLOCK) == -1
    assert model.save_state_checkpoint(engine, 1, SLOTS, BLOCK) == -1      # slot out of range
    assert model.save_state_checkpoint(engine, 1, 0, 0) == -1
    assert engine.attached == []
    assert model.save_state_checkpoint(StubEngine(plane=-1), 1, 0, BLOCK) == -1   # C++ refuses
    assert model.save_state_checkpoint(engine, 1, 0, BLOCK) == 0

    fill_slot(store, 3, applied=5, seed=3)
    before = (store.conv[:, 3].clone(), store.ssm[:, 3].clone(), store.applied[:, 3].clone())

    def untouched():
        assert torch.equal(store.conv[:, 3], before[0])
        assert torch.equal(store.ssm[:, 3], before[1])
        assert torch.equal(store.applied[:, 3], before[2])

    assert not model.restore_state_checkpoint(StubEngine(plane=-1), 2, 3, BLOCK)   # no plane
    untouched()
    assert not model.restore_state_checkpoint(engine, 2, 3, 2 * BLOCK)  # saved at BLOCK, not 8
    assert engine.held == []                                            # the hold was released
    untouched()
    assert not model.restore_state_checkpoint(engine, 2, SLOTS, BLOCK)  # slot out of range
    assert engine.held == []
    untouched()
    assert not model.restore_state_checkpoint(StubEngine(plane=5), 2, 3, BLOCK)   # past the pool
    untouched()
    assert model._checkpoints.misses >= 6


def test_checkpoints_off_allocate_nothing_and_miss_at_once():
    model, store = make_model(planes=0)
    assert model._checkpoints is None
    engine = StubEngine(plane=0)
    assert model.save_state_checkpoint(engine, 1, 0, BLOCK) == -1
    assert not model.restore_state_checkpoint(engine, 1, 0, BLOCK)
    assert engine.attached == [] and engine.held == []
    assert model.allocate_state_checkpoints(0) is None


def test_plane_layout_matches_the_spec_lanes():
    model, _ = make_model(planes=3)
    spec = model.state_checkpoint_spec()
    assert plane_kind(spec) == PLANE_STATE_CHECKPOINT
    planes = model._checkpoints
    assert plane_bytes(spec, BLOCK) == planes.bytes_per_plane
    assert planes.memory_bytes() == 3 * planes.bytes_per_plane
    # 3 linear layers x (conv 128 x 3 x 4 B + recurrent 4 x 16 x 16 x 2 B: bf16 in a plane)
    assert planes.bytes_per_plane == 3 * (128 * 3 * 4 + 4 * 16 * 16 * 2)


def test_a_plane_holds_the_state_in_bf16_and_its_bytes_are_the_priced_bytes():
    """Case 8 ( lane WI-6). The planes object allocates exactly the bytes
    `state_checkpoint_plane_bytes` prices from the config alone, with the recurrent state in
    `state_plane_dtype` (bf16) while the live store of this fp32 model stays fp32. On Qwen3.6-35B-A3B the plane is
    32,931,840 B, 51.1 % of the 64,389,120 B an fp32 plane took."""
    from tnd.models.qwen3_x_moe import state_checkpoint_plane_bytes, state_plane_dtype
    config = SimpleNamespace(**CFG)
    model, store = make_model(planes=3)
    planes = model._checkpoints
    assert state_plane_dtype(config) == torch.bfloat16
    assert planes.ssm.dtype == torch.bfloat16 and store.ssm.dtype == torch.float32
    width = store.conv.element_size()
    assert planes.bytes_per_plane == state_checkpoint_plane_bytes(config, width)
    assert planes.memory_bytes() == 3 * state_checkpoint_plane_bytes(config, width)
    assert plane_bytes(model.state_checkpoint_spec(), 1) == planes.bytes_per_plane
    # the shipped model: 30 x (8,192 x 3 x 2 + 32 x 128 x 128 x 2) B
    q36 = SimpleNamespace(
        model_type="qwen3_5_moe_text", num_hidden_layers=40,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
        linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32)
    assert state_checkpoint_plane_bytes(q36) == 30 * (8192 * 3 * 2 + 32 * 128 * 128 * 2) == 32_931_840


def test_a_saved_fp32_state_comes_back_within_one_bf16_rounding_and_the_rest_is_exact():
    """Case 8. An fp32 state (not bf16-exact) saved into a plane and restored into another slot
    errs by at most 2**-8 of the state's largest value (bf16 keeps 8 bits of significand). The
    conv window, `applied` and the plane's token tag are not rounded: they come back exactly."""
    model, store = make_model()
    g = torch.Generator().manual_seed(11)
    store.conv[:, 0] = torch.randn(store.conv[:, 0].shape, generator=g)
    store.ssm[:, 0] = torch.randn(store.ssm[:, 0].shape, generator=g)        # fp32, not bf16-exact
    store.applied[:, 0] = 2 * BLOCK - 1
    assert not torch.equal(store.ssm[:, 0].to(torch.bfloat16).float(), store.ssm[:, 0])
    engine = StubEngine(plane=1)
    assert model.save_state_checkpoint(engine, req_idx=7, slot=0, num_tokens=2 * BLOCK) == 1
    assert int(model._checkpoints.tokens[1]) == 2 * BLOCK
    assert model.restore_state_checkpoint(engine, req_idx=9, slot=2, num_tokens=2 * BLOCK)
    err = (store.ssm[:, 2] - store.ssm[:, 0]).abs().max().item()
    assert 0.0 < err <= 2 ** -8 * store.ssm[:, 0].abs().max().item()
    assert torch.equal(store.conv[:, 2, :, 1:], store.conv[:, 0, :, 1:])
    assert bool((store.applied[:, 2] == 2 * BLOCK - 1).all())
    assert int(model._checkpoints.tokens[1]) == 2 * BLOCK


def _real_engine():
    try:
        from tnd._paged_core import EngineCore
    except ImportError:
        pytest.skip("_paged_core module not built")
    return EngineCore(32, BLOCK, SLOTS, 64, 16, True)


def test_round_trip_through_the_compiled_engine():
    import numpy as np
    core = _real_engine()
    assert not core.state_checkpoints_enabled()
    core.set_state_checkpoints(2)
    assert core.planes_enabled() and core.state_checkpoints_enabled()
    core.add_request(1, list(range(10)), 4)
    core.step_initial()
    # blocks are hashed once the step's output is applied
    core.step(np.array([1], dtype=np.uint64), np.array([5], dtype=np.int32),
              np.array([False]))
    model, store = make_model(planes=2)
    fill_slot(store, 0, applied=2 * BLOCK - 1)
    plane = model.save_state_checkpoint(core, 0, 0, 2 * BLOCK)
    assert plane in (0, 1)
    assert model.save_state_checkpoint(core, 0, 0, 3 * BLOCK) == -1       # past the prompt
    assert model.restore_state_checkpoint(core, 0, 1, 2 * BLOCK)
    assert torch.equal(store.ssm[:, 1], store.ssm[:, 0])
    assert not core.release_checkpoint(0, 2 * BLOCK)       # the restore already released it
    assert core.restore_checkpoint(0, 2 * BLOCK) == plane  # the plane is still attached
    assert core.release_checkpoint(0, 2 * BLOCK)


def _prompt_batch(rows):
    """A served batch of prompt rows ``(req_id, req_idx, slot, start, end)`` (no decode rows)."""
    import numpy as np
    qsl, pos, ends = [0], [], []
    for _rid, _idx, _slot, start, end in rows:
        pos.extend(range(start, end))
        qsl.append(len(pos))
        ends.append(end)
    return {"num_reqs": len(rows), "num_decodes": 0,
            "query_start_loc": np.array(qsl, dtype=np.int32),
            "positions": np.array(pos, dtype=np.int32),
            "seq_lens": np.array(ends, dtype=np.int32),
            "req_ids": np.array([r[0] for r in rows], dtype=np.uint64),
            "req_indices": np.array([r[1] for r in rows], dtype=np.int32),
            "req_slots": np.array([r[2] for r in rows], dtype=np.int32)}


def _named(batch, saves, restores):
    """``batch`` with the two fields the scheduler writes (H6b, H6c), one entry per row."""
    import numpy as np
    return dict(batch, ckpt_save_plane=np.array(saves, dtype=np.int32),
                ckpt_restore_plane=np.array(restores, dtype=np.int32))


def test_the_step_hook_is_wired_by_the_entry_and_refuses_a_batch_without_the_fields(
        monkeypatch):
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    # the one derived count: allocated by the model, then handed to C++
    assert model.state_checkpoint_planes == model._checkpoints.num_planes == 2 * SLOTS
    batch = _prompt_batch([(11, 5, 1, 0, 2 * BLOCK)])
    assert model.copy_state_checkpoints_for_batch(batch) == (0, 0)   # not wired: nothing
    # prefix caching stays refused until an entry point declares it wires the engine
    assert model.prefix_caching_refusal is not None
    engine = StubEngine(plane=0)
    model.declare_state_checkpoint_entry()
    assert model.prefix_caching_refusal is None
    assert model.attach_state_checkpoint_engine(engine, BLOCK)
    assert engine.planes == model.state_checkpoint_planes
    # wired: a served batch must say what to copy, or a hit would run from a stale slot
    with pytest.raises(RuntimeError, match="carries no ckpt_save_plane"):
        model.copy_state_checkpoints_for_batch(batch)
    assert model.copy_state_checkpoints_for_batch({"num_reqs": 0}) == (0, 0)
    assert model.copy_state_checkpoints_for_batch(_named(batch, [-1], [-1])) == (0, 0)
    assert engine.attached == [] and engine.restores == []


def test_switch_off_allocates_nothing_and_leaves_the_spec_alone(monkeypatch):
    # The default is on (`STATE_CHECKPOINTS_DEFAULT_ON`, 2026-12-15); `=0` turns it off.
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "0")
    model, store = make_model(planes=0)
    assert model._checkpoints is None and model.state_checkpoint_planes == 0
    want = hybrid_linear_cache_spec(model.config, num_kv_heads=model.num_kv_heads,
                                    head_dim=model.head_dim, dtype=torch.float32)
    assert model.kv_cache_spec(BLOCK, dtype=torch.float32).lanes == want.lanes
    assert model.prefix_caching_refusal is not None
    model.declare_state_checkpoint_entry()
    assert model.prefix_caching_refusal is not None           # no planes: still refused
    engine = StubEngine()
    assert not model.attach_state_checkpoint_engine(engine, BLOCK) and engine.planes is None
    batch = _named(_prompt_batch([(1, 0, 0, BLOCK, 2 * BLOCK)]), [0], [0])
    assert model.copy_state_checkpoints_for_batch(batch) == (0, 0)

    # on: the spec carries the plane lanes, the block cost is the same, the plane is priced
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    on = model.kv_cache_spec(BLOCK, dtype=torch.float32)
    assert plane_kind(on) == PLANE_STATE_CHECKPOINT
    assert on.lanes[:len(want.lanes)] == want.lanes
    assert on.bytes_per_block(BLOCK) == want.bytes_per_block(BLOCK)
    on_model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    on_model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    assert plane_bytes(on, BLOCK) == on_model._checkpoints.bytes_per_plane

    # the serve entry: a server class without the engine calls keeps the refusal
    try:
        from tnd import serve
    except ImportError:
        return
    calls = ("set_state_checkpoints", "checkpoint_block", "restore_checkpoint",
             "release_checkpoint")
    new = {c: None for c in calls}
    new["state_checkpoint_batch_fields"] = True
    assert serve.declare_state_checkpoint_entry(on_model, type("Old", (), {})) is not None
    assert on_model.prefix_caching_refusal is not None
    # wave 5: the engine calls, but batches without ckpt_save_plane / ckpt_restore_plane
    why = serve.declare_state_checkpoint_entry(on_model, type("Wave5", (), {c: None for c in calls}))
    assert why is not None and "state_checkpoint_batch_fields" in why
    assert on_model.prefix_caching_refusal is not None
    # the KV host tier is not a reason to refuse: it copies the planes (W5.4)
    assert serve.declare_state_checkpoint_entry(on_model, type("New", (), new)) is None
    assert on_model.prefix_caching_refusal is None


def test_rows_that_share_a_first_block_find_their_own_slots():
    """P3 fault (H100 screen 2026-12-11). A prefix-cache hit shares the first KV block with
    the request it hit. Each live row finds its slot by the block of its last token this step,
    which only that request writes, so a decode row and a hit's prompt row that start on the
    same block read and write different slots."""
    from tnd.models.qwen3_x_moe import LinearStateStore, StepRows
    store = LinearStateStore(layers=1, slots=4, conv_dim=4, conv_k=4, value_heads=1, key_dim=2,
                             value_dim=2, conv_dtype=torch.float32, device="cpu", block_size=2)
    tables = torch.tensor([[10, 11, 12], [10, 20, 21]])   # row 1 hit row 0's block 10
    # row 0: decode at position 2 (block 11); row 1: prompt tail at positions 2-3 (block 20)
    store.bind(tables.numpy(), [0, 1], [2, 2], [1, 2])
    assert list(store.owner_host) == [11, 20, -1, -1] and store.key_collisions == 0
    rows = StepRows(store, torch.tensor([2, 2, 3]), torch.tensor([22, 40, 41]), tables,
                    torch.tensor([0, 1, 3]), 1, 1)
    assert rows.read.tolist() == [0, 1] and rows.write.tolist() == [0, 1]
    # the next decode step of both rows: row 1 crossed into block 21, row 0 stays in 11
    store.bind(tables.numpy(), [0, 1], [3, 4], [1, 1])
    assert list(store.owner_host) == [11, 21, -1, -1]
    rows = StepRows(store, torch.tensor([3, 4]), torch.tensor([23, 42]), tables,
                    torch.tensor([0, 1, 2]), 2, 0)
    assert rows.read.tolist() == [0, 1]


def _engine_module():
    """The compiled `EngineCore` module: from the installed `tnd` package, else from a build
    directory (``TND_BUILD_DIR``, ``build``, ``build-core``). Skips when none is built."""
    try:
        from tnd import _paged_core
        return _paged_core
    except ImportError:
        pass
    import glob
    import importlib
    import os
    root = Path(__file__).resolve().parents[1]
    for cand in (os.environ.get("TND_BUILD_DIR"), "build", "build-core"):
        if not cand:
            continue
        d = Path(cand) if Path(cand).is_absolute() else root / cand
        if glob.glob(str(d / "_paged_core*.so")):
            sys.path.insert(0, str(d))
            try:
                return importlib.import_module("_paged_core")
            finally:
                sys.path.remove(str(d))
    pytest.skip("_paged_core module not built")


def test_the_engines_slot_owner_table_equals_the_python_rule_every_step():
    """H6a. The C++ batch assembler builds the slot owner table
    (`BatchAssembler::place_slot_owner`) by the rule `LinearStateStore.bind` uses. Over a run
    with requests finishing and new ones taking their freed blocks and slots, a store that
    takes the engine's table and a store that builds its own hold the same table after every
    step. The run must clear at least one finished slot whose block another slot took, or it
    did not test the rule that matters."""
    import random
    import numpy as np
    from tnd.models.qwen3_x_moe import LinearStateStore
    pc = _engine_module()
    if not hasattr(pc.EngineCore, "set_slot_owner_table"):
        pytest.skip("the built _paged_core predates the slot owner table")
    core = pc.EngineCore(12, BLOCK, SLOTS, 16, 8, False)
    core.set_request_slots(True)
    core.set_slot_owner_table(True)

    def store():
        return LinearStateStore(layers=1, slots=SLOTS, conv_dim=4, conv_k=4, value_heads=1,
                                key_dim=2, value_dim=2, conv_dtype=torch.float32,
                                device="cpu", block_size=BLOCK)

    engine_side, python_side = store(), store()
    rng = random.Random(7)
    waiting = [(i, rng.randint(3, 14), rng.randint(1, 6)) for i in range(1, 31)]
    batch, steps, clears = core.step_initial(), 0, 0
    while steps < 400 and (waiting or int(batch["num_reqs"]) > 0):
        if steps % 3 == 0:
            for rid, plen, out in waiting[:2]:
                core.add_request(rid, [rid] * plen, out)
            waiting = waiting[2:]
        n = int(batch["num_reqs"])
        if n:
            assert "slot_owner" in batch and len(batch["slot_owner"]) == SLOTS
            qsl = np.asarray(batch["query_start_loc"][:n + 1])
            starts = np.asarray(batch["positions"])[qsl[:-1]]
            bt = np.asarray(batch["block_table"]).reshape(-1, 8)[:n]
            args = (bt, np.asarray(batch["req_slots"][:n]), starts,
                    np.asarray(batch["seq_lens"][:n]) - starts)
            before = python_side.owner_host.copy()
            engine_side.bind(*args, owner=batch["slot_owner"])
            python_side.bind(*args)
            assert np.array_equal(engine_side.owner_host, python_side.owner_host), steps
            bound = set(int(s) for s in args[1] if s >= 0)
            clears += sum(1 for s in range(SLOTS) if s not in bound
                          and before[s] >= 0 and python_side.owner_host[s] == -1)
        ids = (np.asarray(batch["req_ids"][:n], dtype=np.uint64) if n
               else np.zeros(0, dtype=np.uint64))
        batch = core.step(ids, np.full(n, 7, dtype=np.int32), np.zeros(n, dtype=bool))
        steps += 1
    assert not waiting and int(batch["num_reqs"]) == 0, "the run did not drain"
    assert clears > 0, "no finished slot lost its block to another slot"


def test_the_engines_table_replaces_what_start_up_batches_bound():
    """H6a. Start-up probe and pricing batches never pass through the engine, and they bind
    many slots to block 0 by the Python rule. The first served step's engine table then
    replaces the whole table, so no slot keeps naming block 0 for a probe row."""
    import numpy as np
    from tnd.models.qwen3_x_moe import LinearStateStore
    store = LinearStateStore(layers=1, slots=SLOTS, conv_dim=4, conv_k=4, value_heads=1,
                             key_dim=2, value_dim=2, conv_dtype=torch.float32, device="cpu",
                             block_size=BLOCK)
    store.bind(np.zeros((3, 2), dtype=np.int32), [0, 1, 2])     # probe rows, no starts
    assert store.owner_host.tolist() == [0, 0, 0, -1]            # three slots on one block
    store.bind(np.array([[0, 5]], dtype=np.int32), [3], [4], [1],
               owner=np.array([-1, -1, -1, 5], dtype=np.int32))
    assert store.owner_host.tolist() == [-1, -1, -1, 5]
    copied = store.binds_copied
    store.bind(np.array([[0, 5]], dtype=np.int32), [3], [5], [1],
               owner=np.array([-1, -1, -1, 5], dtype=np.int32))
    assert store.binds_copied == copied, "an unchanged table is not copied again"


def test_a_hit_named_by_the_scheduler_is_copied_with_no_engine_call(monkeypatch):
    """H6b. The scheduler chose and holds the plane (``ckpt_restore_plane``), so the
    step hook only copies: no engine call. A retried step copies again (the hold lasts until
    the step folds), and a plane saved at another token count raises."""
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    store = model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    engine = StubEngine(plane=0)
    model.declare_state_checkpoint_entry()
    assert model.attach_state_checkpoint_engine(engine, BLOCK)

    def refuse(*_a, **_k):
        raise AssertionError("the step hook called the engine")
    engine.checkpoint_block = engine.restore_checkpoint = engine.release_checkpoint = refuse
    fill_slot(store, 1, applied=2 * BLOCK - 1)
    # request 11's next row starts at 2 blocks and saves slot 1 into plane 0
    after = _named(_prompt_batch([(11, 5, 1, 2 * BLOCK, 2 * BLOCK + 1)]), [0], [-1])
    assert model.copy_state_checkpoints_for_batch(after) == (1, 0)
    hit = _named(_prompt_batch([(12, 6, 2, 2 * BLOCK, 2 * BLOCK + 2)]), [-1], [0])
    assert model.copy_state_checkpoints_for_batch(hit) == (0, 1)
    assert torch.equal(store.ssm[:, 2], store.ssm[:, 1])
    assert torch.equal(store.conv[:, 2, :, 1:], store.conv[:, 1, :, 1:])
    assert bool((store.applied[:, 2] == 2 * BLOCK - 1).all())
    store.ssm[:, 2].zero_()
    assert model.copy_state_checkpoints_for_batch(hit) == (0, 1)   # a retried step
    assert torch.equal(store.ssm[:, 2], store.ssm[:, 1])

    wrong = _named(_prompt_batch([(13, 7, 3, BLOCK, BLOCK + 1)]), [-1], [0])  # saved at 2 blocks
    with pytest.raises(RuntimeError, match="does not hold the state"):
        model.copy_state_checkpoints_for_batch(wrong)
    assert not store.ssm[:, 3].any()


def test_a_missed_restore_is_returned_not_raised_and_rewinds_through_undo_failed_rows(
        monkeypatch):
    """A plane saved at another token count is a miss. With ``misses`` the hook returns the
    request id and its scheduled tokens instead of raising, leaves the slot untouched, and
    `undo_missed_restores` hands them to the engine as a requeue."""
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    store = model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    engine = StubEngine(plane=0)
    model.declare_state_checkpoint_entry()
    assert model.attach_state_checkpoint_engine(engine, BLOCK)
    fill_slot(store, 1, applied=2 * BLOCK - 1)
    model.copy_state_checkpoints_for_batch(
        _named(_prompt_batch([(11, 5, 1, 2 * BLOCK, 2 * BLOCK + 1)]), [0], [-1]))
    wrong = _named(_prompt_batch([(13, 7, 3, BLOCK, BLOCK + 1)]), [-1], [0])  # saved at 2 blocks
    misses = []
    assert model.copy_state_checkpoints_for_batch(wrong, misses) == (0, 0)
    assert misses == [(13, 1)]
    assert not store.ssm[:, 3].any()
    model.undo_missed_restores(misses)
    assert engine.undone == ([13], [1], [2])


def test_a_save_named_by_the_scheduler_is_copied_before_the_forward_with_no_engine_call(
        monkeypatch):
    """H6c. The scheduler attached the plane (``ckpt_save_plane``), so the hook
    makes no `checkpoint_block` call: the step after the aligned prompt end copies the slot
    into the plane before its forward. A hit restored in the same batch from that plane gets
    the saved state (saves run before restores)."""
    import numpy as np
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    model = TndQwen3XMoeForCausalLM(SimpleNamespace(**CFG))
    store = model.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    engine = StubEngine(plane=0)
    model.declare_state_checkpoint_entry()
    assert model.attach_state_checkpoint_engine(engine, BLOCK)

    def refuse(*_a, **_k):
        raise AssertionError("the step hook called the engine")
    engine.checkpoint_block = engine.restore_checkpoint = engine.release_checkpoint = refuse

    # step 1: request 11's prompt ends on a block edge; nothing is copied before it runs
    first = _named(_prompt_batch([(11, 5, 1, 0, 2 * BLOCK)]), [-1], [-1])
    assert model.copy_state_checkpoints_for_batch(first) == (0, 0)
    fill_slot(store, 1, applied=2 * BLOCK - 1)            # what the forward left in slot 1

    # step 2: request 11's decode row (at 2 blocks) names plane 3; request 12, a hit at
    # 2 blocks on slot 2, names the same plane as its restore
    both = _prompt_batch([(12, 6, 2, 2 * BLOCK, 2 * BLOCK + 2)])
    both.update(
        num_reqs=2, num_decodes=1,
        query_start_loc=np.array([0, 1, 3], dtype=np.int32),
        positions=np.array([2 * BLOCK, 2 * BLOCK, 2 * BLOCK + 1], dtype=np.int32),
        seq_lens=np.array([2 * BLOCK + 1, 2 * BLOCK + 2], dtype=np.int32),
        req_ids=np.array([11, 12], dtype=np.uint64),
        req_indices=np.array([5, 6], dtype=np.int32),
        req_slots=np.array([1, 2], dtype=np.int32),
        ckpt_save_plane=np.array([3, -1], dtype=np.int32),
        ckpt_restore_plane=np.array([-1, 3], dtype=np.int32))
    assert model.copy_state_checkpoints_for_batch(both) == (1, 1)
    planes = model._checkpoints
    assert int(planes.tokens[3]) == 2 * BLOCK
    assert torch.equal(planes.ssm[:, 3].float(), store.ssm[:, 1])
    assert torch.equal(store.ssm[:, 2], store.ssm[:, 1])
    assert torch.equal(store.conv[:, 2, :, 1:], store.conv[:, 1, :, 1:])
    assert bool((store.applied[:, 2] == 2 * BLOCK - 1).all())


def test_the_compiled_engine_names_a_hits_plane_in_the_batch():
    """H6b and H6c through the real `EngineCore`. Request 1's prompt ends on a block edge
    (3 blocks), so its first decode batch names a save plane (H6c) and no batch before or
    after it does. Request 2 shares the prompt, starts at 3 blocks, and its first batch names
    that plane as its restore (H6b); the batch after it names none."""
    import numpy as np
    pc = _engine_module()
    if not hasattr(pc.EngineCore, "set_slot_owner_table"):
        pytest.skip("the built _paged_core predates H6")
    core = pc.EngineCore(64, BLOCK, SLOTS, 64, 16, True)
    core.set_request_slots(True)
    core.set_state_checkpoints(4)
    prompt = list(range(100, 100 + 3 * BLOCK))

    def step(batch, finished=False):
        n = int(batch["num_reqs"])
        ids = (np.asarray(batch["req_ids"][:n], dtype=np.uint64) if n
               else np.zeros(0, dtype=np.uint64))
        return core.step(ids, np.full(n, 7, dtype=np.int32), np.full(n, finished, dtype=bool))

    core.add_request(1, prompt, 2)
    batch = core.step_initial()
    assert list(batch["ckpt_restore_plane"][:1]) == [-1]
    assert list(batch["ckpt_save_plane"][:1]) == [-1], "nothing to save before the prompt ran"
    batch = step(batch)                                   # folds the prompt: blocks hashed
    assert int(np.asarray(batch["positions"])[0]) == 3 * BLOCK
    plane = int(batch["ckpt_save_plane"][0])
    assert plane >= 0, "the decode row after an aligned prompt end saves"
    batch = step(batch, finished=True)                    # request 1 ends

    core.add_request(2, prompt + [1, 2, 3, 4], 2)
    while int(batch["num_reqs"]) == 0 or 2 not in set(int(r) for r in batch["req_ids"]):
        batch = step(batch)
    row = [int(r) for r in batch["req_ids"][:int(batch["num_reqs"])]].index(2)
    qsl = np.asarray(batch["query_start_loc"])
    assert int(np.asarray(batch["positions"])[qsl[row]]) == 3 * BLOCK
    assert int(batch["ckpt_restore_plane"][row]) == plane
    batch = step(batch)
    assert int(batch["ckpt_restore_plane"][0]) == -1


def test_the_built_server_declares_its_batches_carry_the_checkpoint_fields():
    """The flag `declare_state_checkpoint_entry` checks is set by the compiled `_tnd_server`
    (skipped when it is not built)."""
    import importlib
    build = Path(__file__).resolve().parents[1]
    for d in ("TND_BUILD_DIR", "build", "build-core"):
        p = Path(os.environ.get(d, "")) if d == "TND_BUILD_DIR" else build / d
        if d == "TND_BUILD_DIR" and not os.environ.get(d):
            continue
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        ts = importlib.import_module("_tnd_server")
    except ImportError:
        pytest.skip("_tnd_server is not built")
    assert ts.Server.state_checkpoint_batch_fields is True


def test_dropping_missed_rows_filters_every_per_row_output_array():
    """`_drop_missed_rows` removes a missed request from each per-row key, the logprob
    arrays included, so the output stays row-aligned."""
    import numpy as np
    from tnd.model_runner import GenerationModelRunner
    out = {"req_ids": np.array([1, 2, 3], dtype=np.uint64),
           "req_indices": np.array([0, 1, 2], dtype=np.int32),
           "tokens": np.array([10, 20, 30], dtype=np.int32),
           "finished": np.array([False, False, True]),
           "logprob_token_ids": np.arange(6).reshape(3, 2),
           "logprobs": np.arange(6, dtype=np.float32).reshape(3, 2),
           "logprob_ranks": np.array([5, 6, 7])}
    res = GenerationModelRunner._drop_missed_rows(out, frozenset({2}))
    assert res["req_ids"].tolist() == [1, 3]
    assert res["tokens"].tolist() == [10, 30]
    assert res["logprob_token_ids"].tolist() == [[0, 1], [4, 5]]
    assert res["logprobs"].shape == (2, 2)
    assert res["logprob_ranks"].tolist() == [5, 7]
    assert out["logprobs"].shape == (3, 2)


def test_dropping_missed_rows_filters_materialized_verify_outputs():
    """A step whose verify outputs were materialized (`accepted_counts`) loses the missed
    row there too, so the serve loop reads every kept row at its own index. Only the
    on-device accept decision (`spec_accept`) still refuses."""
    import numpy as np
    from tnd.model_runner import GenerationModelRunner
    out = {"req_ids": np.array([1, 2], dtype=np.uint64),
           "tokens": np.array([10, 20], dtype=np.int32),
           "accepted_counts": np.array([1, 2], dtype=np.int32)}
    res = GenerationModelRunner._drop_missed_rows(out, frozenset({2}))
    assert res["req_ids"].tolist() == [1] and res["accepted_counts"].tolist() == [1]
    with pytest.raises(RuntimeError, match="accept decision"):
        GenerationModelRunner._drop_missed_rows(dict(out, spec_accept=np.ones(1)),
                                                frozenset({2}))


def test_a_server_that_will_not_wire_checkpoints_turns_them_off_before_the_runner(monkeypatch):
    """`serve.state_checkpoints_off_where_unwired`: planes a server never wires go to the KV pool."""
    from types import SimpleNamespace as NS
    from tnd.serve import _STATE_CHECKPOINT_ENGINE_CALLS, state_checkpoints_off_where_unwired

    capable = type("Server", (), {n: None for n in _STATE_CHECKPOINT_ENGINE_CALLS}
                   | {"state_checkpoint_batch_fields": True})
    env = {}
    assert state_checkpoints_off_where_unwired(NS(prefix_caching=True), capable, env) is None
    assert env == {}                                     # a wiring server keeps the default
    env = {}
    assert state_checkpoints_off_where_unwired(NS(prefix_caching=False), capable, env)
    assert env[STATE_CHECKPOINTS_ENV] == "0"
    env = {}
    assert state_checkpoints_off_where_unwired(NS(prefix_caching=True), object, env)
    assert env[STATE_CHECKPOINTS_ENV] == "0"             # an older _tnd_server build
    env = {STATE_CHECKPOINTS_ENV: "1"}
    assert state_checkpoints_off_where_unwired(NS(prefix_caching=False), capable, env) is None
    assert env[STATE_CHECKPOINTS_ENV] == "1"             # the operator's value wins
    # W5.4: the KV host tier copies a checkpoint's plane, so an explicit tier size keeps them on
    for gib in ("auto", "64"):
        env = {}
        assert state_checkpoints_off_where_unwired(
            NS(prefix_caching=True, kv_host_tier_gib=gib), capable, env) is None
        assert env == {}


def test_the_host_plane_slots_follow_the_sessions_the_blocks_hold_and_the_restore_price_counts_the_plane(
        monkeypatch):
    """W5.4 sizing. 1x H200 (plan): 8 pools of blocks hold 18.1 M tokens, a session is
    21,654 tokens, so 834 planes (50 GiB) go beside 345 GiB of blocks. The room bounds it by whole
    sessions (a plane without its blocks restores nothing). The dense restore-against-recompute
    rule prices a token at its KV bytes plus its share of the plane: 23,453 B on Qwen3.6-35B-A3B."""
    import types
    from tnd.kv_cache import PagedKVCache
    from tnd.kv_host_tier import (AUTO_POOL_MULTIPLE, host_state_plane_slots, session_blocks,
                                  wanted_state_planes)
    from tnd.models.qwen3_x_moe import CHECKPOINT_SESSION_TOKENS

    GIB, bs = 1 << 30, 16
    # Qwen3.6-35B-A3B: KV 10 layers x 2 x 2 x 256 x 2 B. The plane is the fp32 one (bf16 now:
    # 32,931,840 B) the plan's 1x H200 sizing used; these functions take its bytes as an argument.
    per_token, plane = 20_480, 64_389_120
    per_block, gpu_blocks = per_token * bs, 141_250   # 2.26 M tokens, the 1x H200 pool
    assert session_blocks(CHECKPOINT_SESSION_TOKENS, bs) == 1_354
    assert wanted_state_planes(CHECKPOINT_SESSION_TOKENS, bs, gpu_blocks) == 834
    slots, wanted, bound = host_state_plane_slots(CHECKPOINT_SESSION_TOKENS, bs, gpu_blocks,
                                                  2_342 * GIB, plane, per_block)
    assert (slots, wanted) == (834, 834) and bound > wanted          # the aim fits the room
    assert round(834 * plane / GIB) == 50                             # "834 planes (50 GiB)"
    assert round(AUTO_POOL_MULTIPLE * gpu_blocks * per_block / GIB) == 345  # "345 GiB of blocks"
    # a small room: whole sessions only, each its blocks plus its plane
    session = 1_354 * per_block + plane
    slots, wanted, bound = host_state_plane_slots(CHECKPOINT_SESSION_TOKENS, bs, gpu_blocks,
                                                  100 * GIB, plane, per_block)
    assert (slots, bound) == (100 * GIB // session, 100 * GIB // session) and slots < wanted
    # never below one plane, whatever the room
    assert host_state_plane_slots(CHECKPOINT_SESSION_TOKENS, bs, gpu_blocks, 1, plane,
                                  per_block)[0] == 1

    # The dense rule's price of a token, through the model's own hooks: KV bytes + plane / session.
    serve = pytest.importorskip("tnd.serve")
    model, _store = make_model(planes=3)
    model.declare_state_checkpoint_entry()
    cache = PagedKVCache(num_layers=model.kv_pool_layers, num_kv_heads=model.num_kv_heads,
                         head_dim=model.head_dim, num_blocks=2, block_size=BLOCK,
                         dtype=torch.float32, device="cpu")
    runner = types.SimpleNamespace(
        kv_cache=cache, model=model, device="cpu",
        _graph_runner=types.SimpleNamespace(_replay_cost={1: 1.0, 128: 2.0}))
    _on, why = serve.measure_dense_host_tier(runner, 32_768, link=lambda dev=None: 50.0)
    kv_token = cache.cache[:, :, 0].numel() * cache.cache.element_size() / BLOCK
    want = kv_token + model._checkpoints.bytes_per_plane / CHECKPOINT_SESSION_TOKENS
    assert f"{want:,.0f} B/token" in why and want > kv_token
    # Zero flags (2026-12-16): wired planes get the measured rule with no flag, and here restore
    # wins; a dense cache with no planes stays off until DENSE_HOST_TIER_DEFAULT.
    args = types.SimpleNamespace(prefix_caching=True)
    def measure():
        return serve.measure_dense_host_tier(runner, 32_768, link=lambda dev=None: 50.0)
    assert model.host_tier_tensors().get("planes")
    gib, why = serve.default_kv_host_tier(args, cache, measure=measure, checkpoints=True)
    assert gib is None and "state checkpoints" in why
    gib, why = serve.default_kv_host_tier(args, cache, measure=measure)
    assert gib == 0.0 and "its A/B has not run" in why
    # with checkpoints unwired the hook lists nothing and the price is the KV alone
    assert make_model(planes=3)[0].host_tier_tensors() == {}
    _on, why = serve.measure_dense_host_tier(
        types.SimpleNamespace(kv_cache=cache, model=make_model(planes=3)[0], device="cpu",
                              _graph_runner=runner._graph_runner), 32_768,
        link=lambda dev=None: 50.0)
    assert f"{kv_token:,.0f} B/token" in why


def test_a_state_plane_goes_to_the_host_and_back_with_its_tag_and_the_tier_copies_come_first():
    """W5.4 copy path, the real `KVHostTier` and the runner's `_step_copies` on CPU
    tensors. Step 1 saves into plane 1 while the tier spills plane 1's older state to host slot 0:
    the host slot must hold the OLD bytes and the OLD token tag, so the tier's copies run before
    the checkpoint copies. Step 2 restores host slot 0 into plane 2 and a prefix hit copies plane 2
    into a slot: the plane reads as saved at the position its host copy was saved at."""
    import types
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_model_runner_kv_host_tier_copy import FakeGpu
    from tnd.kv_cache import PagedKVCache
    from tnd.kv_host_tier import KVHostTier, pool_tensors_for
    from tnd.model_runner import GenerationModelRunner

    model, store = make_model(planes=3)
    assert model.host_tier_tensors() == {} and model.host_tier_tags() == {}   # not declared yet
    model.declare_state_checkpoint_entry()
    assert model.attach_state_checkpoint_engine(StubEngine(), BLOCK)
    planes = model._checkpoints
    cache = PagedKVCache(num_layers=model.kv_pool_layers, num_kv_heads=model.num_kv_heads,
                         head_dim=model.head_dim, num_blocks=4, block_size=BLOCK,
                         dtype=torch.float32, device="cpu")
    spaces = pool_tensors_for(cache, model)
    assert [t.name for t in spaces["planes"]] == ["state_checkpoint.conv", "state_checkpoint.ssm"]
    tier = KVHostTier(spaces, {"blocks": 2, "planes": 2}, max_copy_per_step={"blocks": 1, "planes": 1},
                      device="cpu", gpu=FakeGpu(), register=lambda ptr, n: 0, check=True,
                      tags=model.host_tier_tags())
    for s in tier.spaces:
        s.lazy.ensure(s.host_slots)
        s.map_tried = True
    runner = types.SimpleNamespace(kv_host_tier=tier, model=model)
    runner._copy_state_checkpoints = lambda b: GenerationModelRunner._copy_state_checkpoints(runner, b)

    def lists(**kw):
        return {k: np.array(v, dtype=np.int32) for k, v in kw.items()}

    # plane 1 holds the state saved at 2 blocks
    fill_slot(store, 0, applied=2 * BLOCK - 1, seed=1)
    planes.copy_out(store, 1, 0, 2 * BLOCK)
    old_conv, old_ssm = planes.conv[:, 1].clone(), planes.ssm[:, 1].clone()

    # step 1: a save at 3 blocks takes plane 1 from its old block, and the tier spills it first
    fill_slot(store, 2, applied=3 * BLOCK - 1, seed=2)
    step1 = _named(_prompt_batch([(21, 3, 2, 3 * BLOCK, 4 * BLOCK)]), [1], [-1])
    step1.update(lists(spill_planes=[1], spill_plane_slots=[0]))
    assert GenerationModelRunner._step_copies(runner, step1) == frozenset()
    space = tier.space("planes")
    assert int(space.tag[0]) == 2 * BLOCK                        # the old tag went to the host
    assert int(planes.tokens[1]) == 3 * BLOCK                    # the save set the new one
    assert torch.equal(space.host[0][0], old_conv) and torch.equal(space.host[1][0], old_ssm)
    assert torch.equal(planes.ssm[:, 1].float(), store.ssm[:, 2])   # plane 1 holds the new state

    # step 2: host slot 0 comes back into plane 2; the hit at 2 blocks copies it into slot 3
    step2 = _named(_prompt_batch([(22, 4, 3, 2 * BLOCK, 3 * BLOCK)]), [-1], [2])
    step2.update(lists(restore_plane_slots=[0], restore_planes=[2]))
    assert int(planes.tokens[2]) == -1
    assert GenerationModelRunner._step_copies(runner, step2) == frozenset()   # no restore miss
    assert int(planes.tokens[2]) == 2 * BLOCK                    # the tag came back
    assert torch.equal(planes.conv[:, 2], old_conv) and torch.equal(planes.ssm[:, 2], old_ssm)
    assert torch.equal(store.ssm[:, 3], old_ssm.float())
    assert torch.equal(store.conv[:, 3, :, 1:], old_conv)
    assert bool((store.applied[:, 3] == 2 * BLOCK - 1).all())
    tier.close()



def _conv_qkv_in_torch(mixed, conv_state, weight, row_of, cu_seqlens, read_idx, fresh, key_dim,
                       head_k_dim, out_dtype):
    """`tnd.kernels.gdn.conv_prompt.conv_prompt_qkv` in torch, one row at a time."""
    from tnd.models.qwen3_x_moe import _l2norm
    out = []
    for r, (a, b) in enumerate(zip(cu_seqlens.tolist(), cu_seqlens.tolist()[1:])):
        if a == b:
            continue                            # a prompt graph's filler row
        kept = conv_state[read_idx[r], :, 1:] if fresh[r] else conv_state.new_zeros(
            conv_state.shape[1], conv_state.shape[2] - 1)
        x = torch.cat([kept, mixed[a:b].t()], dim=1).unfold(1, conv_state.shape[2], 1)
        out.append(torch.nn.functional.silu((x * weight[:, None, :]).sum(-1)).t())
    x = torch.cat(out).to(out_dtype)
    q, k = (_l2norm(p.reshape(len(x), -1, head_k_dim)).reshape(len(x), -1)
            for p in (x[:, :key_dim], x[:, key_dim:2 * key_dim]))
    return q, k, x[:, 2 * key_dim:].contiguous()


def _conv_window_in_torch(mixed, conv_state, cu_seqlens, read_idx, write_idx, fresh):
    """`tnd.kernels.gdn.conv_prompt.conv_prompt_window` in torch."""
    K = conv_state.shape[2]
    for r, (a, b) in enumerate(zip(cu_seqlens.tolist(), cu_seqlens.tolist()[1:])):
        kept = conv_state[read_idx[r]] * (fresh[r] != 0)
        conv_state[write_idx[r]] = torch.cat([kept, mixed[a:b].t()], dim=1)[:, -K:].clone()


def _chunk_kernel_in_torch(q, k, v, g, beta, scale, initial_state, A_log, dt_bias,
                           cu_seqlens=None, return_intermediate_states=False, **_):
    """`tnd.kernels.gdn.chunk_gated_delta_rule` token by token in torch, with the raw gate
    inputs and the normalised q and k the prompt path hands it. ``h`` lists every row's state
    entering each 64-token chunk, rows in order."""
    from tnd.models.qwen3_x_moe import DELTA_CHUNK
    rep = v.shape[2] // q.shape[2]
    q = q[0].float().repeat_interleave(rep, dim=1) * scale
    k = k[0].float().repeat_interleave(rep, dim=1)
    v, beta = v[0].float(), beta[0].float().sigmoid()
    g = -A_log.float().exp() * torch.nn.functional.softplus(g[0].float() + dt_bias.float())
    bounds = [0, q.shape[0]] if cu_seqlens is None else cu_seqlens.tolist()
    out, last, h = torch.zeros_like(v), [], []
    for r, (a, b) in enumerate(zip(bounds, bounds[1:])):
        S = initial_state[r].clone()
        for t in range(a, b):
            if (t - a) % DELTA_CHUNK == 0:
                h.append(S)
            S = S * g[t].exp()[:, None, None]
            delta = (v[t] - (S * k[t][..., None]).sum(-2)) * beta[t][:, None]
            S = S + k[t][..., None] * delta[:, None, :]
            out[t] = (S * q[t][..., None]).sum(-2)
        last.append(S)
    got = (out[None], torch.stack(last))
    return got + (torch.stack(h)[None],) if return_intermediate_states else got


@pytest.mark.parametrize("graph", [False, True])
def test_a_state_saved_inside_a_prompt_row_equals_the_state_of_a_step_that_stops_there(
        monkeypatch, graph):
    """The scheduler names a plane and 128 tokens for a 150-token prompt row that continues a
    state (``ckpt_edge_plane``, ``ckpt_edge_tokens``). The plane then holds what `copy_out`
    saves after a step that ends at those 128 tokens, and the row beside it, which saves
    nothing, changes no plane. ``graph``: the prompt graph's row layout (a filler row and a pad
    row behind the real ones), filled in by `before_prompt_graph` as before a replay."""
    import copy
    import numpy as np
    from tnd.models import qwen3_x_moe as mod

    monkeypatch.setattr(mod, "_GDN_KERNELS", (_chunk_kernel_in_torch, None, None, None, None,
                                               _conv_qkv_in_torch, _conv_window_in_torch))
    monkeypatch.setattr(mod, "_GDN_KERNELS_ON_CPU", True)
    # the one helper the eager plan takes from the Triton package, which has no macOS build
    index = SimpleNamespace(prepare_chunk_indices=lambda cu, chunk: torch.tensor(
        [[r, c] for r, n in enumerate((cu[1:] - cu[:-1]).tolist())
         for c in range(-(-n // chunk))]))
    monkeypatch.setitem(sys.modules, "tnd.kernels.gdn", SimpleNamespace(index=index))
    monkeypatch.setitem(sys.modules, "tnd.kernels.gdn.index", index)
    model, store = make_model(planes=3)
    engine = StubEngine()
    engine.set_state_edge_saves = lambda tokens: setattr(engine, "edge_chunk", tokens)
    assert model.attach_state_checkpoint_engine(engine, BLOCK)
    assert engine.edge_chunk == mod.DELTA_CHUNK == 64
    torch.manual_seed(5)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.1)
    layers = [m for m in model.modules() if isinstance(m, mod.Qwen3XGatedDeltaNet)]
    assert len(layers) == 3
    fill_slot(store, 0, applied=2 * BLOCK - 1)
    x = torch.randn(70 + 150, CFG["hidden_size"])
    start = 2 * BLOCK

    def run(st, tokens, rows, pad_to=0, hand=None):
        """The three linear layers over ``rows`` = [(slot, first position, length)]."""
        slots, starts, lens = (list(c) for c in zip(*rows))
        real = sum(lens)
        if pad_to:                              # a filler row, then the pad row
            slots, starts, lens = slots + [-1, -1], starts + [0, 0], lens + [0, pad_to - real]
            tokens = torch.cat([tokens, torch.zeros(pad_to - real, tokens.shape[1])])
        pos = torch.cat([torch.arange(s, s + n) for s, n in zip(starts, lens)])
        slot_map = torch.where(torch.arange(len(pos)) < real, torch.arange(len(pos)), -1)
        table = torch.arange(len(rows) * 64).view(len(rows), 64)
        if pad_to:
            table = torch.cat([table, torch.full((2, 64), 999)])
        qsl = torch.tensor([0] + lens).cumsum(0)
        st.bind(table.numpy(), slots, starts, [max(n, 1) for n in lens])
        info = mod.StepRows(st, pos, slot_map, table, qsl, 0, len(lens), graph_rows=bool(pad_to))
        if hand is not None:
            hand(info)
        with torch.no_grad():
            for layer in layers:
                layer(tokens, st, info)

    # what a step that ends after the 128th token leaves in the slot
    stops, want = copy.deepcopy(store), mod.StateCheckpointPlanes(store, 1,
                                                                 ssm_dtype=torch.bfloat16)
    run(stops, x[70:70 + 128], [(0, start, 128)])
    want.copy_out(stops, 0, 0, start + 128)

    # the served step: a decode row, a fresh 70-token prompt, the 150-token row with the save
    full = _named(_prompt_batch([(1, 1, 3, 9, 10), (2, 2, 1, 0, 70), (3, 3, 0, start, start + 150)]),
                  [-1] * 3, [-1] * 3)
    full.update(num_decodes=1, ckpt_edge_plane=np.array([-1, -1, 2], dtype=np.int32),
                ckpt_edge_tokens=np.array([0, 0, 128], dtype=np.int32))
    model._checkpoints.tokens[2] = 77
    assert model.copy_state_checkpoints_for_batch(full) == (0, 0)
    assert model._checkpoints.tokens[2] == -1, "a plane reads as empty until it is written"
    half = (np.array([0, 70, 220]), np.concatenate([np.arange(70), np.arange(start, start + 150)]))

    def hand(info):
        if graph:                               # capture built the tensors; a replay fills them
            model._hand_edge_saves(info, [])
            model.before_prompt_graph(torch.from_numpy(half[1]), torch.arange(220),
                                      torch.arange(128).view(2, 64), half)
        else:
            taken = model._take_edge_saves(half)
            model._hand_edge_saves(info, taken)
            model._mark_edge_saves(taken)

    before = model._checkpoints.ssm[:, :2].clone()
    run(store, x, [(1, 0, 70), (0, start, 150)], pad_to=256 if graph else 0, hand=hand)
    got = model._checkpoints
    assert got.tokens[2] == start + 128 and model._edge_saves == []
    torch.testing.assert_close(got.ssm[:, 2], want.ssm[:, 0], rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(got.conv[:, 2], want.conv[:, 0], rtol=1e-5, atol=1e-6)
    assert float(got.ssm[:, 2].abs().max()) > 0 and torch.equal(got.ssm[:, :2], before)


def test_the_compiled_engine_and_the_model_agree_on_a_save_inside_a_prompt_row(monkeypatch):
    """The real `EngineCore` runs a 150-token prompt as one row and names the save the model then
    reads: 128 tokens (the last multiple of 64) into one plane. A second request with the same
    first 130 tokens starts at token 128 and restores that plane."""
    import numpy as np
    from tnd.models import qwen3_x_moe as mod
    pc = _engine_module()
    if not hasattr(pc.EngineCore, "set_state_edge_saves"):
        pytest.skip("the built _paged_core predates set_state_edge_saves")
    monkeypatch.setattr(mod, "_GDN_KERNELS", (None,) * 7)       # never called: no layer runs
    monkeypatch.setattr(mod, "_GDN_KERNELS_ON_CPU", True)
    model, _ = make_model(planes=4)
    core = pc.EngineCore(256, BLOCK, SLOTS, 512, 16, True)
    core.set_request_slots(True)
    assert model.attach_state_checkpoint_engine(core, BLOCK)
    assert core.state_edge_chunk_tokens() == mod.DELTA_CHUNK

    prompt = list(range(1000, 1150))
    core.add_request(1, prompt, 1)
    batch = core.step_initial()
    assert list(np.asarray(batch["query_start_loc"])[:2]) == [0, 150], "the prompt is not cut"
    model.copy_state_checkpoints_for_batch(batch)
    (save,) = model._edge_saves
    assert (save.start, save.length, save.tokens) == (0, 150, 128)
    model._mark_edge_saves(model._take_edge_saves((batch["query_start_loc"], batch["positions"])))
    assert int(model._checkpoints.tokens[save.plane]) == 128

    ids, done = np.array([1], dtype=np.uint64), np.array([True])
    core.add_request(2, prompt[:130] + [7] * 9, 1)
    batch = core.step(ids, np.array([5], dtype=np.int32), done)
    assert [int(r) for r in batch["req_ids"][:int(batch["num_reqs"])]] == [2]
    assert int(np.asarray(batch["positions"])[0]) == 128, "the hit starts at the saved edge"
    assert int(batch["ckpt_restore_plane"][0]) == save.plane
    assert model.copy_state_checkpoints_for_batch(batch) == (0, 1)


# ------------------------------------------------- dense layers in block FP8 (CPU arithmetic)

FP8_CFG = dict(quant_method="fp8", fmt="e4m3", activation_scheme="dynamic",
               weight_block_size=[128, 128])


def _quant(w: torch.Tensor):
    """Hugging Face block FP8: e4m3 and a free (not power-of-two) fp32 scale per 128x128."""
    N, K = w.shape
    blocks = w.reshape(N // 128, 128, K // 128, 128)
    s = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-8) / 448.0
    q = (blocks / s[:, None, :, None]).reshape(N, K).to(torch.float8_e4m3fn)
    return q, s.to(torch.bfloat16)          # the Qwen3.6 FP8 checkpoint stores bf16 scales


def _w8a8(x, q, s):
    from tnd.kernels.deepgemm_ops import e8m0_to_fp32
    from tnd.kernels.v4_fp8_linear import act_quant_fp8_torch
    K = x.shape[-1]
    xq, xs = act_quant_fp8_torch(x, 128)
    xf = (xq.float().reshape(-1, K // 128, 128) * e8m0_to_fp32(xs).reshape(-1, K // 128, 1))
    wf = q.float() * s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return xf.reshape(-1, K) @ wf.t(), x.float() @ wf.t()


def test_the_rule_is_on_only_on_sm90_with_a_passing_deepgemm(monkeypatch):
    from tnd.kernels import deepgemm_ops as dgo
    cfg = types.SimpleNamespace(quantization_config=dict(FP8_CFG))
    on, why = q3.dense_fp8_decision(cfg, "cpu")
    assert not on and "not a CUDA GPU" in why
    on, why = q3.dense_fp8_decision(types.SimpleNamespace(quantization_config=None), "cuda:0")
    assert not on and "not block-FP8" in why

    cc = {"v": (9, 0)}
    probe = {"v": ""}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: cc["v"])
    monkeypatch.setattr(dgo, "unavailable_reason", lambda *_a: probe["v"])
    on, why = q3.dense_fp8_decision(cfg, "cuda:0")
    assert on and "sm_90" in why
    for other in ((8, 9), (10, 0), (12, 0), (9, 1)):
        cc["v"] = other
        on, why = q3.dense_fp8_decision(cfg, "cuda:0")
        assert not on and f"sm_{other[0]}{other[1]}" in why
    cc["v"], probe["v"] = (9, 0), "import deep_gemm failed"
    on, why = q3.dense_fp8_decision(cfg, "cuda:0")
    assert not on and "import deep_gemm failed" in why
    probe["v"] = ""
    block64 = types.SimpleNamespace(quantization_config=dict(FP8_CFG, weight_block_size=[64, 64]))
    assert not q3.dense_fp8_decision(block64, "cuda:0")[0]


def test_the_residency_joins_parts_and_the_layers_compute_w8a8():
    torch.manual_seed(0)
    H = 256
    gdn_cfg = types.SimpleNamespace(hidden_size=H, linear_num_value_heads=2,
                                    linear_num_key_heads=1, linear_key_head_dim=128,
                                    linear_value_head_dim=128, linear_conv_kernel_dim=4,
                                    rms_norm_eps=1e-6)
    gdn = q3.Qwen3XGatedDeltaNet(gdn_cfg, layer_idx=0, state_index=0)
    attn = nn.Module()
    attn.qkv_proj = nn.Linear(H, 512, bias=False)
    attn.o_proj = q3._GatedOProj(256, H, bias=False)
    mlp = nn.Module()
    mlp.shared_expert = nn.Module()
    mlp.shared_expert.gate_up_proj = nn.Linear(H, 256, bias=False)
    mlp.shared_expert.down_proj = nn.Linear(128, H, bias=False)
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Module(), nn.Module()])
    root.layers[0].linear_attn = gdn
    root.layers[1].self_attn = attn
    root.layers[1].mlp = mlp

    parts = {  # (tnd key, role, hf key, rows, cols)
        "qkv": ("layers.0.linear_attn.in_proj_qkv.weight", None, 512, H),
        "z": ("layers.0.linear_attn.in_proj_z.weight", None, 256, H),
        "out": ("layers.0.linear_attn.out_proj.weight", None, H, 256),
        "q": ("layers.1.self_attn.qkv_proj.weight", "q", 256, H),
        "k": ("layers.1.self_attn.qkv_proj.weight", "k", 128, H),
        "v": ("layers.1.self_attn.qkv_proj.weight", "v", 128, H),
        "o": ("layers.1.self_attn.o_proj.weight", None, H, 256),
        "gate": ("layers.1.mlp.shared_expert.gate_up_proj.weight", "gate", 128, H),
        "up": ("layers.1.mlp.shared_expert.gate_up_proj.weight", "up", 128, H),
    }
    store, qs = {}, {}
    for name, (_key, _role, n, k) in parts.items():
        qs[name] = _quant(torch.randn(n, k) * 0.05)
        store[f"hf.{name}"], store[f"hf.{name}_scale_inv"] = qs[name]
    store["hf.down"] = torch.randn(H, 128).to(torch.bfloat16)        # stored bf16: not claimed

    res = q3.DenseFp8Residency(root, "cpu")
    order = ["qkv", "q", "o", "k", "gate", "z", "out", "up", "v"]    # shards arrive in any order
    for name in order:
        key, role, _n, _k = parts[name]
        assert res.fill(key, role, store, f"hf.{name}", "shard") == (name not in ("gate", "up"))
    assert not res.fill("layers.1.mlp.shared_expert.down_proj.weight", None, store, "hf.down",
                        "shard")
    assert not res.fill("layers.1.mlp.gate.weight", None, store, "hf.down", "shard")
    res.finalize()
    assert root._dense_fp8 and res.installed == 4

    assert gdn.in_proj_qkv is None and gdn.in_proj_z is None
    assert isinstance(gdn.in_proj_qkvz, q3.Fp8DenseLinear)
    assert isinstance(mlp.shared_expert.down_proj, nn.Linear)          # left to the loader
    assert isinstance(mlp.shared_expert.gate_up_proj, nn.Linear)       # bf16: FP8 measured slower
    assert "weight" not in dict(attn.o_proj.named_parameters(recurse=False))
    merged = gdn._merged_in_proj()                                      # b|a only, bf16
    assert merged.shape == (2 * gdn.num_v_heads, H)

    x = torch.randn(5, H)

    def joined(*names):
        return (torch.cat([qs[n][0].view(torch.uint8) for n in names]).view(torch.float8_e4m3fn),
                torch.cat([qs[n][1] for n in names]))

    for mod, names in ((gdn.in_proj_qkvz, ("qkv", "z")), (attn.qkv_proj, ("q", "k", "v"))):
        assert isinstance(mod, q3.Fp8DenseLinear)
        want, bf16 = _w8a8(x, *joined(*names))
        got = mod(x)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        # FP8 activation rounding only: a few percent from the unquantised product
        assert float((got - bf16).norm() / bf16.norm()) < 0.05

    gate = torch.randn(5, 256)
    attn.o_proj._gate = gate
    y = x[:, :256] * torch.sigmoid(gate)
    torch.testing.assert_close(attn.o_proj(x[:, :256]), _w8a8(y, *qs["o"])[0], rtol=1e-5,
                               atol=1e-5)

    # parts in different dtypes, and an incomplete group, fail loud
    bad = q3.DenseFp8Residency(root, "cpu")
    assert bad.fill(*parts["q"][:2], store, "hf.q", "s")
    store["hf.k16"] = torch.randn(128, H).to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="different dtypes"):
        bad.fill(*parts["k"][:2], store, "hf.k16", "s")
    with pytest.raises(RuntimeError, match="incomplete"):
        bad.finalize()


def test_the_warm_up_runs_each_shape_at_every_step_row_count_outside_capture(monkeypatch):
    from tnd import startup_cache as sc
    torch.manual_seed(0)
    root = nn.Module()
    root.a = q3.Fp8DenseLinear(*_quant(torch.randn(256, 256) * 0.05))
    root.b = q3.Fp8DenseLinear(*_quant(torch.randn(256, 256) * 0.05))   # same shape as a
    root.c = q3.Fp8DenseLinear(*_quant(torch.randn(512, 256) * 0.05))
    root._dense_fp8 = True
    seen = []

    def fake_warmed_rows(name, inputs, rows, call, **_kw):
        rows = list(rows)
        for t in rows:
            assert tuple(call(t) or ()) == ()                # the call returns no config pairs
        seen.append((inputs["N"], inputs["K"], rows))
        return {"rows": rows[:2], "swept": len(rows), "called": len(rows), "hit": False}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    layers = q3._dense_fp8_warm_layers
    monkeypatch.setattr(q3, "_dense_fp8_warm_layers", lambda m: layers(m, cuda_only=False))
    monkeypatch.setattr(sc, "warmed_rows", fake_warmed_rows)
    warm = q3.TndQwen3XMoeForCausalLM.warm_dense_fp8
    line = warm(root, 5)
    assert seen == [(256, 256, [1, 2, 3, 4, 5]), (512, 256, [1, 2, 3, 4, 5])]
    assert "2 shapes" in line and "4 row counts bring a distinct kernel config" in line

    # the helper keeps one layer per [N, K]
    assert [(m.out_features, m.in_features) for m in layers(root, cuda_only=False)] == [
        (256, 256), (512, 256)]
    assert layers(root) == []                                # CPU weights: nothing to warm

    # inside a capture nothing runs (a compile there would break the graph)
    seen.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert warm(root, 5) is None and not seen
    # a failure is logged and the start goes on
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(sc, "warmed_rows", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("x")))
    assert warm(root, 5) is None
    root._dense_fp8 = False
    assert warm(root, 5) is None
