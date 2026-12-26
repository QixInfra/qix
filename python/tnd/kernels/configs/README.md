# Tuned fused-MoE tile configs

Lookup: `_config_filename` and `_load_tuned_configs` in `python/tnd/kernels/fused_moe_triton.py`. The file name is `E=<E>,N=<N>,device_name=<device>[,dtype=<tag>].json`. Keys are token counts `M`. Each value is a tile config.

## Vendored from vLLM

Source: https://github.com/vllm-project/vllm, commit `47d4570354e18c0fa9bd70234eed4ee2eca67a4c`, directory `vllm/model_executor/layers/fused_moe/configs/`. License: Apache-2.0, Copyright contributors to the vLLM project. Shape: Qwen3.6-35B-A3B, E=256 routed experts, N=512 (per-expert intermediate size).

| qix file | vLLM file | Change |
|---|---|---|
| `triton_3_6_0/E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3.json` | `E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3.json` | none (byte for byte) |

A measured FP8 table for H100 and H200 waits for qix's own tuner (`benchmarks/tune_moe.py --weight-dtype fp8`), run on a GPU. vLLM's H200 table was tuned for the native fp8 x fp8 kernel (w8a8). qix's `fp8_w8a16` tag feeds the weight-FP8 arm (bf16 activations), so that table is not vendored.

## Seeded from SGLang (UNMEASURED on qix)

`triton_3_6_0/E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a16.json` and `triton_3_6_0/E=256,N=512,device_name=NVIDIA_H200,dtype=fp8_w8a16.json` are the same table: M=256, 512 and 1024 come from SGLang's H200 `dtype=fp8_w8a8,block_shape=[128, 128]` table (sgl-project/sglang, Apache-2.0, last change `dc1048359243f1d7a451e5e5047d6b176aaf5e51`), and every other M is the fp8-eligible row of the bf16 H100 table above; M=128, 3072 and 4096 have no eligible row, so they snap to the nearest key. No qix GPU run has timed these rows.

## Measured by qix

`triton_3_6_0/E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json`: FP8 weights and FP8 activations, the default on sm_90. Timed with `benchmarks/bench_moe_act_fp8.py --acts 1 --tiles ...` (both GEMMs, aligner and reduce; K=2048, top_k=8) on 1x H100 80 GB, Triton 3.4.0, 2026-12-24. It is a candidate list, not the full `tune_moe.py` sweep. An H200 reads this table too, before its own `fp8_w8a16` one: UNMEASURED there.

| M | W8A16 table's row (us) | this table's row (us) |
|---|---|---|
| 64 | 316.6 | 310.8 |
| 128 | 390.4 | 386.3 |
| 512 | 410.2 | 395.4 |
| 1,024 | 439.3 | 435.4 |
| 2,048 | 835.2 | 536.2 |
| 4,096 | 1,188.3 | 793.1 |
| 8,192 | 1,984.9 | 1,335.3 |

Below M=128 the candidates differ by less than the spread of one tile timed twice (up to 6 %), so one tile covers M=1 to 128.

## Not in vLLM at that commit (not invented here)

- E=256, N=512, NVIDIA_H200, bf16.
- E=256, N=512, NVIDIA_H100_80GB_HBM3, fp8 (w8a8 or w8a16).
- E=256, N=512, NVIDIA_H200, fp8_w8a16 (vLLM has only the w8a8 table; qix's tuner makes this one).
- E=256, N=1024, any NVIDIA device. vLLM has N=1024 only for AMD MI325.

vLLM's `E=256,N=512,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128]_down.json` is not vendored: qix has no separate down-projection table.
