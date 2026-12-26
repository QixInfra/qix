"""The small-card plan table: what the memory planner decides for each small model on each small card.

Most small-card defects so far were planning mistakes, found only after a GPU was rented: an 8B model
that ran out of memory on a 16 GB card, and a KV pool left at its floor on a 12 GB card. This test runs
the planner's own arithmetic on CPU for every row of `tests/fixtures/small_card_plan/table.tsv`, so such
a mistake fails before any rental.

A start is planned three times. The table has a column for the first and the last, and this file also
runs the middle one for every cell:

* `launcher`: `tnd-serve` checks, before any weight loads, that the weights, a headroom and the smallest
  KV pool fit the card (`csrc/serve_auto/serving_profile.cpp:check_fit`). That column is checked by the
  C++ test `ServeAutoSmallCards.EveryRowGetsItsLauncherVerdict` (`tests/test_serve_auto.cpp`).
* auto-config: `tnd.serve` then picks the settings no flag gave, still before any weight loads
  (`serve._apply_auto_config`): it refuses what cannot fit, caps a sequence's context to the KV pool it
  estimates, and picks the row count. This file runs it on CPU for every cell, with the card's memory and
  the model's weight size, and checks three things: it refuses exactly the cells the `launcher` column
  refuses; the context cap is never above the pool estimate; and the rows it picks still fit once their
  sampling memory is counted.
* `runtime`: after the weights load and the start-up probe has measured its reserves, the runner prices
  the KV pool from the memory that is left (`GenerationModelRunner._measure_memory`, step "5. the pool").
  This file checks that column. `runtime_plan` below repeats that step's calls to `tnd.config` in the
  same order. It is a copy of the order, not the runner itself (the runner needs a GPU): when the step
  changes, change `runtime_plan` with it.

The runtime's inputs are the bytes a real start logged ("measured"), the bytes of the same model on the
nearest card we did run ("carried"), or the weights alone ("lower bound"). The `source` column of each row
says which. A KV block is 16 tokens; the floor is the 512 blocks the engine never starts below.

A row whose `launcher` column says `wrongly-fits` is a known finding, not an expected result: the launcher
accepts the start and a run of ours shows it cannot work. `test_no_start_is_accepted_and_then_refused`
lists them, and fails when a row says `fits` while its `runtime` column says `refuse`.

To add a cell, add a row to `table.tsv`. To add a card, add it to `cards.tsv` and to `assumed_node`.

    PYTHONPATH=python python3 -m pytest tests/test_small_card_plan_table.py -q
"""
from __future__ import annotations

import csv
import json
import os
import re
import struct
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE.parent / "python"))

from tnd import config  # noqa: E402

FIXTURES = _HERE / "fixtures" / "small_card_plan"
GIB = 1024 ** 3
BLOCK_TOKENS = 16
FLOOR = config._AUTO_BLOCKS_FLOOR
# A measured row repeats the block count its start logged. The log prints `used` to 0.1 GiB and the
# reserves to 0.01 GiB, so the repeat is not exact. The worst of the measured rows is 3.9 % away
# (Qwen3-0.6B on the RTX 5090), the rest within 3 %.
LOGGED_TOLERANCE = 0.05
# The shortest sequence auto-config plans a row for when no flag says otherwise (`serve._DEFAULT_EXPECTED_SEQ_LEN`).
ROW_TOKENS = 1225
# Device bytes the default request's sampling holds per logit (one row x one vocabulary entry): the bf16
# logits and 3 fp32 copies, once in the eager sampler and once more in the sampling graph a decode step
# captures. Measured on 1x RTX 5060 Ti, 2026-12-17 (`tnd.memory_probe.sampler_bytes` has the readings).
# Written out here so the check does not lean on the engine's own price.
SAMPLING_BYTES_PER_LOGIT = 2 * (2 + 3 * 4)

# The two start-up rules that keep a small card's pool off its floor. A tree from before them has
# neither function: `runtime_plan` then prices the pool as that tree did, and the rows that need the
# rules fail on their outcome (pool at the floor, or no refusal), not on an import.
_start_pool_refusal = getattr(config, "start_pool_refusal", None)
_util_share_starves_pool = getattr(config, "util_share_starves_pool", None)


def _tsv(name: str) -> list[dict[str, str]]:
    lines = [ln for ln in (FIXTURES / name).read_text().splitlines() if ln and not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


_MODELS_FILE = json.loads((FIXTURES / "models.json").read_text())
MODELS = {k: v for k, v in _MODELS_FILE.items() if not k.startswith("_")}
# GiB of weights per model, as our starts logged it (models.json says where each figure comes from).
WEIGHTS_GIB = {k: v for k, v in _MODELS_FILE.get("_weights_gib", {}).items() if not k.startswith("_")}
CARDS = {row["card"]: row for row in _tsv("cards.tsv")}
ROWS = _tsv("table.tsv")
RUNTIME_ROWS = [r for r in ROWS if r["runtime"] != "-"]
# One entry per model x card: (model, card, whether the launcher column refuses it).
CELLS = sorted({(r["model"], r["card"], r["launcher"] == "refuse") for r in ROWS})
# The known findings: the launcher accepts the start, and a run of ours shows it cannot work.
KNOWN_WRONGLY_ACCEPTED = {("Qwen/Qwen3-14B", "rtx5090")}


def block_bytes(cfg: dict) -> int:
    """Bytes of one KV block of a dense bf16 model: keys and values, per layer and KV head."""
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return cfg["num_hidden_layers"] * 2 * cfg["num_key_value_heads"] * head_dim * BLOCK_TOKENS * 2


def runtime_plan(*, total: int, used: int, reserve: int, cfg: dict) -> tuple[str, int]:
    """("refuse", 0) or ("pool", blocks) for one GPU with no `--gpu-memory-utilization` given: the calls
    of `GenerationModelRunner._measure_memory` step 5, in its order."""
    per_block = block_bytes(cfg)
    util = config.default_gpu_memory_utilization(total)
    if _start_pool_refusal is not None and _start_pool_refusal(
            total_bytes=total, used_bytes=used, reserve_bytes=reserve, per_block_bytes=per_block,
            block_size=BLOCK_TOKENS, keeps_util_share=False) is not None:
        return "refuse", 0
    lift = {}
    if _util_share_starves_pool is not None:
        lift["util_starves"] = _util_share_starves_pool(
            total_bytes=total, used_bytes=used, reserve_bytes=reserve, per_block_bytes=per_block,
            util=util)
    pool_util = config.start_pool_utilization(util, holds_request_state=False,
                                              keeps_util_share=False, **lift)
    blocks = config.compute_auto_num_gpu_blocks(
        types.SimpleNamespace(**cfg), block_size=BLOCK_TOKENS, dtype="bfloat16",
        free_bytes=total - used, total_bytes=total, used_bytes=used,
        gpu_memory_utilization=pool_util, per_block_bytes=per_block, reserve_bytes=reserve)
    return "pool", blocks


def _row_id(row: dict) -> str:
    return f"{row['model'].split('/')[-1]}@{row['card']}"


def test_the_start_rules_this_table_pins_exist():
    assert _start_pool_refusal is not None, "tnd.config.start_pool_refusal is gone"
    assert _util_share_starves_pool is not None, "tnd.config.util_share_starves_pool is gone"


def test_the_table_is_well_formed():
    assert len(ROWS) >= 80
    for row in ROWS:
        where = f"table.tsv row {_row_id(row)}"
        assert row["model"] in MODELS, f"{where}: no such model in models.json"
        assert row["card"] in CARDS, f"{where}: no such card in cards.tsv"
        assert row["launcher"] in ("fits", "refuse", "wrongly-fits"), where
        assert row["runtime"] in ("pool", "refuse", "-"), where
        assert row["source"], f"{where}: say where the numbers come from"
        # the launcher stops a start before the runtime prices anything: the two may not disagree
        assert not (row["launcher"] == "refuse" and row["runtime"] == "pool"), where
        if row["runtime"] != "-":
            assert float(row["used_gib"]) > 0 and float(row["reserve_gib"]) >= 0, where
        if row["logged_blocks"]:
            assert row["runtime"] == "pool" and row["source"].startswith("measured"), where
    # every card meets every model at least once
    assert {(r["model"], r["card"]) for r in ROWS} == {(m, c) for m in MODELS for c in CARDS}
    assert set(WEIGHTS_GIB) == set(MODELS), "models.json: _weights_gib names every model once"
    for card in CARDS.values():
        assert int(card["nvidia_smi_mib"]) > 0 and float(card["torch_total_gib"]) > 0
        assert float(card["torch_total_gib"]) * 1024 < int(card["nvidia_smi_mib"]), card["card"]
        assert card["source"].startswith(("measured", "nominal", "torch measured", "nvidia-smi measured")), card


def test_no_start_is_accepted_and_then_refused():
    """A start the launcher accepts and the runtime then refuses loads all its weights for nothing: the
    planning mistake this table exists to catch. The table may hold such a cell only as a named finding
    (`wrongly-fits`), never as a row that says `fits`."""
    by_cell = {}
    for r in ROWS:
        by_cell.setdefault((r["model"], r["card"]), []).append(r)
    disagree = {cell for cell, rows in by_cell.items()
                if any(r["launcher"] != "refuse" for r in rows) and any(r["runtime"] == "refuse" for r in rows)}
    marked = {(r["model"], r["card"]) for r in ROWS if r["launcher"] == "wrongly-fits"}
    assert disagree == marked, (
        f"accepted by the launcher but refused after the load: {sorted(disagree - marked)}; marked "
        f"wrongly-fits without a refusing runtime row: {sorted(marked - disagree)}")
    for cell in marked:
        assert all(r["launcher"] == "wrongly-fits" for r in by_cell[cell]), cell
    # A new finding is a decision, not a table edit: name it here and in the docs when you add one.
    assert marked == KNOWN_WRONGLY_ACCEPTED


def _auto_config(model: str, card: str):
    """`(args, hf)` after the server's auto-config for one GPU of `card` and no flags, or `(None, message)`
    when it refuses. The checkpoint is a header-only file of the model's weight size, and the card's memory
    is the total torch reads (cards.tsv), as on a real start."""
    import tnd.serve as serve
    hf = types.SimpleNamespace(**MODELS[model])
    total = int(float(CARDS[card]["torch_total_gib"]) * GIB)
    weights = int(WEIGHTS_GIB[model] * GIB)
    # bandwidth and SM count only set the prompt chunk size; they do not enter the pool, the cap or the rows.
    profile = {"name": CARDS[card]["gpu_name"], "vram_gb": total / 1e9, "bandwidth_gbs": 900.0, "sms": 80,
               "cc": CARDS[card]["compute"]}
    env = {k: v for k, v in os.environ.items() if not k.startswith("TND_")}
    with TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
            mock.patch.object(serve, "_device_profile", return_value=profile), \
            mock.patch.object(serve, "_v41_hf_config", return_value=hf):
        header = {"__metadata__": {"format": "pt"},
                  "model.embed_tokens.weight": {"dtype": "U8", "shape": [weights],
                                                "data_offsets": [0, weights]}}
        blob = json.dumps(header).encode()
        (Path(d) / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)
        args = types.SimpleNamespace(
            model=d, model_revision=None, expert_parallel_size=1, tensor_parallel_size=1,
            gpu_memory_utilization=None, max_num_seqs=64, expected_seq_len=0, max_prefill_tokens=None,
            quantization="skip", trust_remote_code=False, block_size=None, max_blocks_per_seq=None,
            kv_cache_dtype="auto")
        try:
            serve._apply_auto_config(args, explicit_max_num_seqs=False)
        except SystemExit as stop:
            return None, str(stop)
    return args, hf


@pytest.mark.parametrize("model,card,launcher_refuses", CELLS,
                         ids=[f"{m.split('/')[-1]}@{c}" for m, c, _ in CELLS])
def test_auto_config_plans_each_cell(model, card, launcher_refuses):
    import tnd.serve as serve
    cell = f"{model} on {card} ({CARDS[card]['torch_total_gib']} GiB, weights {WEIGHTS_GIB[model]} GiB)"
    args, hf = _auto_config(model, card)
    # 1. tnd.serve and tnd-serve refuse the same starts
    if launcher_refuses:
        assert args is None, cell + ": the launcher column refuses, auto-config accepts"
        assert "does not fit" in hf, cell + ": " + hf
        return
    assert args is not None, cell + ": the launcher column accepts, auto-config refuses: " + str(hf)
    cfg = MODELS[model]
    window = cfg["max_position_embeddings"]
    pool = getattr(args, "_auto_pool_tokens", None)
    assert pool, cell + ": auto-config hands the context cap no pool estimate"
    cap = serve.per_seq_cap_blocks(args, hf, BLOCK_TOKENS) * BLOCK_TOKENS
    said = cell + f": pool estimate {pool} tokens, context cap {cap}, window {window}, rows {args.max_num_seqs}"
    # 2. the context cap: never above the model's window, never above the pool the estimate prices
    #    (the engine's floor pool when the estimate is below it), and the whole window when the pool holds it
    assert 0 < cap <= window, said
    assert cap <= max(pool, FLOOR * BLOCK_TOKENS), said + ": the cap is above the pool"
    if pool >= window:
        assert cap == window, said
    else:
        assert cap > max(pool, FLOOR * BLOCK_TOKENS) - BLOCK_TOKENS, said + ": the cap is lower than the pool"
    # 3. the rows: each holds at least the shortest sequence auto-config plans for, and the default
    #    request's sampling at that row count is memory the KV pool does not get. Both must fit the card
    #    beside the weights.
    rows = int(args.max_num_seqs)
    assert rows >= 1, said
    row_tokens = min(ROW_TOKENS, cap)
    kv = rows * row_tokens * (block_bytes(cfg) // BLOCK_TOKENS)
    sampling = rows * cfg["vocab_size"] * SAMPLING_BYTES_PER_LOGIT
    total = int(float(CARDS[card]["torch_total_gib"]) * GIB)
    weights = int(WEIGHTS_GIB[model] * GIB)
    assert weights + kv + sampling <= total, (
        said + f": {rows} rows of {row_tokens} tokens need {kv / GIB:.2f} GiB of KV and "
        f"{sampling / GIB:.2f} GiB of sampling beside the weights, more than the card")


@pytest.mark.parametrize("row", RUNTIME_ROWS, ids=_row_id)
def test_the_runtime_prices_each_row_as_the_table_says(row, caplog):
    total_gib = float(row["torch_total_gib"] or CARDS[row["card"]]["torch_total_gib"])
    total, used = int(total_gib * GIB), int(float(row["used_gib"]) * GIB)
    reserve = int(float(row["reserve_gib"]) * GIB)
    verdict, blocks = runtime_plan(total=total, used=used, reserve=reserve, cfg=MODELS[row["model"]])
    said = (f"{row['model']} on {row['card']} ({total_gib:.2f} GiB, used {row['used_gib']} GiB, reserves "
            f"{row['reserve_gib']} GiB; {row['source']}): the planner says {verdict}"
            + (f" with {blocks} blocks ({blocks * BLOCK_TOKENS} tokens)" if verdict == "pool" else ""))
    assert verdict == row["runtime"], said + f"; the table says {row['runtime']}"
    if verdict != "pool":
        return
    assert blocks > FLOOR, said + f"; a pool at the floor of {FLOOR} blocks is the 12 GB defect"
    # the pool never takes more than what is free beside the reserves
    assert blocks * block_bytes(MODELS[row["model"]]) <= total - used - reserve, said
    assert "KV pool at the floor" not in caplog.text, said
    if row["logged_blocks"]:
        logged = int(row["logged_blocks"])
        assert abs(blocks - logged) <= LOGGED_TOLERANCE * logged, (
            said + f"; that start logged {logged} blocks, more than {LOGGED_TOLERANCE:.0%} away")


def test_the_known_defects_are_rows():
    """The defects this table exists for stay in it."""
    by_cell = {}
    for r in ROWS:
        by_cell.setdefault((r["model"], r["card"]), []).append(r)
    # the 12 GB pool at its floor: Qwen3-4B on one RTX 5070, with the bytes of the start that showed it
    assert any(r["runtime"] == "pool" and r["used_gib"] == "9.3"
               for r in by_cell[("Qwen/Qwen3-4B", "rtx5070")])
    # 8B on 16 GB: refused by the launcher and by the runtime
    for card in ("rtx5080", "rtx5070ti"):
        for model in ("Qwen/Qwen3-8B", "unsloth/Meta-Llama-3.1-8B-Instruct"):
            assert [(r["launcher"], r["runtime"]) for r in by_cell[(model, card)]] == [("refuse", "refuse")]
    # the sampler ran out of memory: Qwen2.5-0.5B on a 16 GB card, where auto-config once picked 905 rows
    for card in ("rtx5080", "rtx5070ti"):
        args, _ = _auto_config("Qwen/Qwen2.5-0.5B-Instruct", card)
        assert 1 <= args.max_num_seqs < 905, card
    # the context cap stayed at the model's window: Qwen3-4B and Llama-3.2-3B on the 12 GB RTX 5070
    import tnd.serve as serve
    for model in ("Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"):
        args, hf = _auto_config(model, "rtx5070")
        cap = serve.per_seq_cap_blocks(args, hf, BLOCK_TOKENS) * BLOCK_TOKENS
        assert cap < MODELS[model]["max_position_embeddings"], model
    # accepted by the launcher, out of memory at start: Qwen3-14B on one RTX 5090, kept as a finding
    assert [(r["launcher"], r["runtime"]) for r in by_cell[("Qwen/Qwen3-14B", "rtx5090")]] == [
        ("wrongly-fits", "refuse")]


def test_the_runner_still_prices_the_pool_in_this_order():
    """`runtime_plan` repeats the order of the runner's pool step by hand, because the runner needs a GPU.
    This reads the runner's source and fails when that step no longer makes the same four calls in the same
    order, so the copy cannot go stale unnoticed. It does not compare the arguments."""
    source = (_HERE.parent / "python" / "tnd" / "model_runner.py").read_text()
    start = source.index("    def _measure_memory(self)")
    marker = re.compile(r"# \d+\. the pool").search(source, start)
    assert marker, "model_runner.py:_measure_memory has no `# N. the pool` step: find the step and fix this test"
    step = source[marker.start():]
    step = step[:re.search(r"\n    def ", step).start()]
    names = ["start_pool_refusal", "util_share_starves_pool", "start_pool_utilization",
             "compute_auto_num_gpu_blocks"]
    first = {name: step.find(name + "(") for name in names}
    assert all(at >= 0 for at in first.values()), first
    order = sorted(names, key=first.get)
    assert order == names, order
