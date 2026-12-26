"""Small-card start pool: the default util must not push a dense model's pool to the floor.

Qwen3-4B (8.04e9 B bf16) on one 12 GB RTX 5070 (2026-12-17):

    KV pool at the floor: the budget fits 0 blocks ... budget 9.5 GiB (total 11.5 GiB x util 0.82)
    - used 9.3 GiB - headroom 0.8 GiB = -0.6 GiB for KV at 2.25 MiB per block

The pre-load fit check had accepted the model on the whole card. The floor pool was mapped over the
captures' memory, the decode graphs ran out of memory, and 0 of 2,029 decode steps replayed a graph.
These tests call the start-pool rules in `tnd.config` on CPU with that start's bytes.

    PYTHONPATH=python python3 -m pytest tests/test_config_small_card_start_blocks.py -q
"""
from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.config import (_AUTO_BLOCKS_FLOOR, compute_auto_num_gpu_blocks,  # noqa: E402
                        default_gpu_memory_utilization, first_map_keeps_captures,
                        start_pool_refusal, start_pool_utilization, util_share_starves_pool)

GIB = 1024 ** 3
TOTAL = int(11.50 * GIB)               # torch's total on the RTX 5070
USED = int(9.3 * GIB)                  # `used` in the floor warning (weights 7.49 GiB + start-up state)
RESERVE = int((0.62 + 0.14) * GIB)     # graphs and buffers 0.62 + prefill reserve 0.14, same log
PER_BLOCK = 2_359_296                  # "2359296 B/block": 36 layers x 2 x 8 KV heads x 128 x 16 x 2 B
CFG = types.SimpleNamespace(num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
                            head_dim=128, hidden_size=2560)
PROFILE_H = Path(_HERE).parent / "csrc" / "serve_auto" / "serving_profile.h"


def _pool(util, used=USED):
    return compute_auto_num_gpu_blocks(
        CFG, block_size=16, dtype="bfloat16", free_bytes=TOTAL - used, total_bytes=TOTAL,
        used_bytes=used, gpu_memory_utilization=util, per_block_bytes=PER_BLOCK,
        reserve_bytes=RESERVE)


def _starved(util, used=USED):
    return util_share_starves_pool(total_bytes=TOTAL, used_bytes=used, reserve_bytes=RESERVE,
                                   per_block_bytes=PER_BLOCK, util=util)


def test_the_run_reproduces_the_floor_at_the_default_util():
    util = default_gpu_memory_utilization(TOTAL)
    assert 0.81 < util < 0.83
    assert _starved(util)
    assert _pool(util) == _AUTO_BLOCKS_FLOOR


def test_a_starved_dense_start_is_priced_at_the_whole_card_above_the_floor():
    util = default_gpu_memory_utilization(TOTAL)
    pool_util = start_pool_utilization(util, holds_request_state=False, keeps_util_share=False,
                                       util_starves=_starved(util))
    assert pool_util == 1.0
    n = _pool(pool_util)
    assert n > _AUTO_BLOCKS_FLOOR                              # about 650 blocks, 10,400 tokens
    assert n * PER_BLOCK <= TOTAL - USED - RESERVE             # never beyond free less the reserves
    assert first_map_keeps_captures(util, pool_util, False)    # the captures' price stays unmapped


def test_a_start_the_util_budget_pays_keeps_its_util():
    util = default_gpu_memory_utilization(TOTAL)
    small_used = int(4.6 * GIB)                                # Qwen2.5-1.5B on the same card
    assert not _starved(util, small_used)
    assert start_pool_utilization(util, holds_request_state=False, keeps_util_share=False,
                                  util_starves=False) == util
    # an operator's util is a cap and stays, starved or not
    assert start_pool_utilization(0.6, holds_request_state=False, keeps_util_share=True,
                                  util_starves=True) == 0.6


def test_no_refusal_when_the_whole_card_holds_the_floor():
    assert start_pool_refusal(total_bytes=TOTAL, used_bytes=USED, reserve_bytes=RESERVE,
                              per_block_bytes=PER_BLOCK, block_size=16,
                              keeps_util_share=False) is None


def test_the_runtime_refuses_where_the_whole_card_cannot_hold_the_floor():
    used = TOTAL - RESERVE - (_AUTO_BLOCKS_FLOOR - 1) * PER_BLOCK
    msg = start_pool_refusal(total_bytes=TOTAL, used_bytes=used, reserve_bytes=RESERVE,
                             per_block_bytes=PER_BLOCK, block_size=16, keeps_util_share=False)
    assert msg is not None and "512 blocks x 16 tokens" in msg
    # a kept share keeps the old contract: raise to the floor and start
    assert start_pool_refusal(total_bytes=TOTAL, used_bytes=used, reserve_bytes=RESERVE,
                              per_block_bytes=PER_BLOCK, block_size=16,
                              keeps_util_share=True) is None


def test_the_fit_check_and_the_runtime_agree_on_this_start():
    """`check_fit` (csrc/serve_auto/serving_profile.cpp) on NVML's 12,227 MiB: weights + headroom +
    512 blocks fit, so it accepts. The runtime, on the measured bytes, must accept too and price a
    pool at or above that same floor."""
    text = PROFILE_H.read_text()

    def const(name):
        m = re.search(rf"{name}\s*=\s*([0-9.e]+)", text)
        assert m, name
        return float(m.group(1).rstrip("ul"))

    nvml = 12_227 * 2**20
    headroom = max(const("kFitHeadroomFloorBytes"), const("kFitHeadroomFraction") * nvml)
    need = 8.04e9 + headroom + const("kFitMinKvBlocks") * PER_BLOCK
    assert need <= nvml                                        # the launcher accepted it
    util = default_gpu_memory_utilization(TOTAL)
    assert start_pool_refusal(total_bytes=TOTAL, used_bytes=USED, reserve_bytes=RESERVE,
                              per_block_bytes=PER_BLOCK, block_size=16,
                              keeps_util_share=False) is None
    pool_util = start_pool_utilization(util, holds_request_state=False, keeps_util_share=False,
                                       util_starves=_starved(util))
    assert _pool(pool_util) >= const("kFitMinKvBlocks")
