"""Fixed launch configurations for the vendored Gated DeltaNet kernels.

Why this file exists. Upstream wraps seven of these kernels in `triton.autotune` or its own
`fla_cache_autotune`. An autotuner benchmarks every candidate config the first time it sees a new
key. If that first call happens while a CUDA graph is being captured, the benchmark launches are
recorded into the graph, or the capture fails. TND captures decode graphs today and prefill buckets
from L2/L3 on. So no kernel here autotunes: each launch takes one config, chosen below from the GPU
family and the head sizes. The choice is a pure function of values that are fixed for the life of a
process (device, head dims), so capture and replay always launch the same compiled kernel.

Every config below is one that upstream's own candidate list holds for that GPU class, at commit
fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5. Each is UNMEASURED unless its docstring names a run: the
values to measure, per GPU family (sm_90, sm_100/103, sm_120), are listed in `README.md` section "Values to
measure". A measured best replaces the value here, with the run named in the comment.

"The 2026-12-24 H100 trace" below is a torch-profiler trace of one Qwen3.6-35B-A3B prompt step on
one H100 (1 row x 8,192 tokens, Triton 3.4.0). Its per-layer kernel times say where a value was
slow; they do not measure the value that replaced it. `benchmarks/bench_gdn_prompt.py` times both.
"""

from __future__ import annotations

import functools

import torch

from tnd.kernels.gdn._utils import (
    IS_NVIDIA,
    SMEM_ADA,
    SMEM_AMPERE,
    SMEM_HOPPER,
    TRITON_ABOVE_3_8_0,
    device_capability,
    max_shared_mem,
)


def _index(device: torch.device | None) -> int | None:
    if device is None or device.type != 'cuda':
        return None
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def _facts(index: int | None) -> tuple[int, int]:
    """``(capability major, opt-in shared memory bytes)``.

    Off NVIDIA (CPU tensors, the interpreter) this returns Hopper-class facts, so the interpreter
    tests run the same branch of each kernel that an H100 runs.
    """
    if not IS_NVIDIA or index is None:
        return (9, SMEM_HOPPER)
    return (device_capability(index)[0], max_shared_mem(index))


def l2norm(device, D: int) -> dict:
    """`l2norm_fwd_kernel` (D <= 512): rows per program and warps.

    Upstream candidates: BT in {8, 16, 32, 64, 128} x num_warps in {1, 2, 4, 8, 16}.
    UNMEASURED: BT=16, num_warps=4.
    """
    del device, D
    return {'BT': 16, 'num_warps': 4}


def l2norm_row(device, D: int) -> dict:
    """`l2norm_fwd_kernel_row` (D > 512). Upstream candidates: num_warps in {1..32}. UNMEASURED: 8."""
    del device, D
    return {'num_warps': 8}


def cumsum_scalar(device) -> dict:
    """`chunk_local_cumsum_scalar_kernel` and `chunk_gate_cumsum_fwd_scalar_kernel`.

    One program holds one 64-token chunk of one head. Upstream candidates: num_warps in {1, 2, 4, 8}.
    UNMEASURED: num_warps=1.
    """
    del device
    return {'num_warps': 1}


def intra_sub_chunk(device) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk`.

    Upstream candidates: BK in {32, 64} x num_stages in {2, 3}, always num_warps=1.
    UNMEASURED: BK=64, num_stages=2.
    """
    del device
    return {'BK': 64, 'num_warps': 1, 'num_stages': 2}


def inter_solve(device, K: int, V: int) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_inter_solve`.

    Upstream candidates: (BK, BV) in {(64, 64), (128, 64), (64, 128)} with Ampere-class shared memory,
    else {(32, 32), (64, 64)}; num_warps in {2, 4}; num_stages in {2, 3}.
    (64, 64), 4 warps, 2 stages with >= Ampere shared memory. Measured on 1x H100 (2026-12-24,
    `benchmarks/bench_gdn_prompt.py`) together with the sub-chunk kernel, A not stored, 1 x 8,192
    tokens: 210.8 us; BK=128 costs 260.5 (4 warps) and 379.6 (8 warps). Storing A costs 229.8.
    UNMEASURED: (32, 32), 2 warps, 2 stages below Ampere shared memory.
    """
    _, smem = _facts(_index(device))
    del K, V
    if smem >= SMEM_AMPERE:
        return {'BK': 64, 'BV': 64, 'num_warps': 4, 'num_stages': 2}
    return {'BK': 32, 'BV': 32, 'num_warps': 2, 'num_stages': 2}


def fwd_h(device, K: int, V: int) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`: the state recurrence across chunks.

    Upstream candidates: BV in {16, 32, 64} (Ada+ shared memory) or {16, 32}; num_stages in
    {2, 3, 4} (Ampere+) or {2, 1}; num_warps in {2, 4, 8}. On Blackwell with Triton < 3.8 upstream
    allows only num_warps=2: a `tl.dot` recurrence race (fla #945, triton #10590). TND ships
    Triton 3.4.0, so that rule applies to every sm_100/sm_103/sm_120 run.
    BV=32, num_stages=2, num_warps=4 (2 on Blackwell with Triton < 3.8, UNMEASURED there).

    ``PREFETCH`` (TND, 2026-12-24) loads each chunk's u and g one chunk ahead. One program walks
    a row's chunks in order, so this kernel is bound by the latency of each chunk's serial path:
    275 us a layer in the 2026-12-24 H100 trace, 2.1 us for each of the row's 128 chunks, with
    128 programs on 132 SMs. Upstream loads u and g where they are used, after a `tl.dot` and a
    store, so each costs one memory round trip a chunk. Measured on 1x H100 (2026-12-24,
    `benchmarks/bench_gdn_prompt.py`), off -> on: 273.6 -> 240.8 us at 1 x 8,192 tokens, 175.2 ->
    177.4 at 4 x 2,048, 15.7 -> 15.3 at 1 x 512. UNMEASURED: every other GPU.
    """
    major, _ = _facts(_index(device))
    blackwell = major in (10, 12)
    num_warps = 2 if (blackwell and not TRITON_ABOVE_3_8_0) else 4
    del K, V
    return {'BV': 32, 'num_warps': num_warps, 'num_stages': 2, 'PREFETCH': True}


def fwd_o(device, K: int, V: int) -> dict:
    """`chunk_fwd_kernel_o`: the output of each chunk from q, k, the new values and the state.

    Upstream candidates (NVIDIA): (BK, BV, warps, stages) in {(128, 128, 8, 3) when no Blackwell
    8-warp race, (64, 64, 4, 3), (32, 32, 2, 3)}.
    On Hopper with V <= 128, (64, 128, 4, 3): 144.6 -> 129.3 us at 8,192 tokens and 10.1 -> 7.4 at
    512 on 1x H100 (2026-12-24, `benchmarks/bench_gdn_prompt.py`), the best of seven. Each program reads its chunk's whole q
    and k tile for every V block, so BV = V reads them once a value head instead of V / 64 times:
    at 8,192 tokens that is 134 MB fewer q and k reads a layer (L2 or HBM; the split is
    unmeasured). vLLM's Hopper list for this kernel holds BV=128 with 2 or 4 warps (`chunk_o.py`,
    vLLM 0.33.0). Shared memory: 3 stages of (64 x 64 q + 64 x 64 k + 64 x 128 h) bf16 = 96 KiB.
    Until 2026-12-24 Hopper ran (64, 64, 4, 3): 150 us a layer in the 2026-12-24 H100 trace.
    Other GPUs keep (64, 64, 4, 3) with >= Ada shared memory and (32, 32, 2, 3) below.
    """
    major, smem = _facts(_index(device))
    del K
    if major == 9 and V <= 128:
        return {'BK': 64, 'BV': 128, 'num_warps': 4, 'num_stages': 3}
    if smem >= SMEM_ADA:
        return {'BK': 64, 'BV': 64, 'num_warps': 4, 'num_stages': 3}
    return {'BK': 32, 'BV': 32, 'num_warps': 2, 'num_stages': 3}


def fused_recurrent(device, K: int, V: int, state_v_first: bool, has_gk: bool, has_gv: bool) -> dict:
    """`fused_recurrent_gated_delta_rule_fwd_kernel`. Upstream does not autotune this kernel; its
    BV rule is kept as written: BV=16 on Hopper with a [K, V] state and no gk/gv, else 8; num_warps=1,
    num_stages=3. Upstream measured BV=16 faster on H100/H200 decode shapes; TND has not."""
    import triton

    major, _ = _facts(_index(device))
    if has_gv:
        BV = triton.next_power_of_2(V)
    elif major == 9 and not has_gk and not state_v_first:
        BV = min(16, triton.next_power_of_2(V))
    else:
        BV = min(8, triton.next_power_of_2(V))
    del K
    return {'BV': BV, 'num_warps': 1, 'num_stages': 3}


def conv_prompt(device, C: int, D: int) -> dict:
    """`_conv_prompt_kernel` (`conv_prompt.py`, TND's own): tokens a program and warps.

    One program holds ``BLOCK_T`` tokens of one head's ``D`` channels (128 for Qwen3.6). The rule
    keeps a tile at 2,048 values, 16 a thread at 4 warps: BLOCK_T = 2048 // next_pow2(D) clamped to
    [16, 64], 16 at D = 128. Measured on 1x H100 (2026-12-24, `benchmarks/bench_gdn_prompt.py`),
    1 x 8,192 tokens: 494.1 us for the old kernel (64 tokens, scalar loads); 177.9 at 16 tokens,
    237.7 at 32, 242.6 at 64; 8 warps are slower at each. UNMEASURED: fewer than 16 tokens, other D.
    """
    import triton

    del device, C
    return {'BLOCK_T': max(16, min(64, 2048 // triton.next_power_of_2(D))), 'num_warps': 4}


def layer_norm_group(device, BD: int) -> dict:
    """`layer_norm_fwd_kernel_group` (`layernorm_gated.py`): rows a program and warps.

    Upstream runs one row a program with ``num_warps = clamp(BD // 256, 1, 8)``: one warp of 128
    lanes at Qwen3.6's 128-wide value heads, 262,144 programs at 8,192 tokens, 50 % achieved
    occupancy and 160 us a layer in the 2026-12-24 H100 trace.
    Here a program holds ``ROWS`` rows, 1,024 values at most, so each thread keeps 8
    values at 4 warps: ROWS = clamp(1024 // BD, 1, 8), 8 at BD = 128. Measured on 1x H100
    (2026-12-24, `benchmarks/bench_gdn_prompt.py`) at 8,192 tokens: 159.5 -> 67.7 us, the best of
    six (69.7 at 16 rows). UNMEASURED: other BD, and upstream's warp rule when ROWS is 1.
    """
    del device
    rows = max(1, min(8, 1024 // BD))
    num_warps = 4 if rows > 1 else min(max(BD // 256, 1), 8)
    return {'ROWS': rows, 'num_warps': num_warps}
