# Configuration

qix chooses its own run configuration. You start it with the model, and optionally the host and
port. Everything else is derived at start from the machine and the checkpoint, and every choice is
logged with its reason. This page says what is derived, by which program, from what; how serving
profiles work; and which flags exist to override a choice.

A flag that you must set to get the fastest run on a supported model and GPU is a defect in
auto-configuration. Report it.

Two programs make decisions, in this order:

1. **`qix-serve`** (C++, `csrc/serve_auto/`) decides the **layout**: how many processes, on which
   GPUs, behind which router.
2. **The rank**, `python3 -m tnd.serve` (`python/tnd/serve.py`, `python/tnd/config.py`), decides
   everything inside one process: KV-cache size, batch size, prompt-token budget per step, KV
   storage type, kernels.

## One set of settings: the `QIX_` variables

Five environment variables stand in for flags where typing flags is awkward. `qix-serve` (also
installed as `qix-serve`), `python3 -m tnd.serve` and `tnd-serve-launch` read them. A flag on the
command line always wins over the environment.

The `.deb` system service (`tnd-server.service`, `tnd-server-tp.service`) passes `--model`,
`--host` and `--port` as flags from `TND_MODEL`, `TND_HOST` and `TND_PORT` in
`/etc/tnd-server/tnd-server.conf`, so under that service `QIX_MODEL`, `QIX_HOST` and `QIX_PORT`
have no effect: set the `TND_` keys there. `QIX_CACHE_DIR` and `QIX_ARGS` do apply under it.

| Variable | Stands in for | Default when neither is set | Notes |
|---|---|---|---|
| `QIX_MODEL` | `--model` | none | A Hugging Face id or a local path |
| `QIX_HOST` | `--host` | `127.0.0.1` (loopback only) | `0.0.0.0` listens on every interface. The server has no authentication and no TLS: see [trusted-network.md](trusted-network.md) before you open the port. |
| `QIX_PORT` | `--port` | `8000` | A number from 1 to 65535; any other value stops the launch with exit code `2` |
| `QIX_CACHE_DIR` | `--cache-dir` | `${XDG_CACHE_HOME:-~/.cache}/qix` | The parent of every compile and start-up cache (the table below). A cache whose own variable is set keeps that value. Every process the launch starts gets `QIX_CACHE_DIR` set to the resolved directory. |
| `QIX_ARGS` | any other flags | none | Split with shell quoting rules (Python's `shlex.split`): `'...'` and `"..."` group words. Nothing expands it in a shell, so `$HOME` or `*` inside it stays as typed. The words go **before** the command line, so a flag on the command line wins. A flag inside `QIX_ARGS` beats the dedicated variable (`QIX_ARGS="--port 9000"` with `QIX_PORT=9001` gives 9000). An unclosed quote stops the launch with exit code `2`. |

`QIX_PREBUILT_KERNELS=0` stops `qix-serve` from installing FlashInfer's prebuilt kernels when the environment
lacks them and the machine cannot compile them ([installation.md](installation.md#install-the-wheel)). `false`, `no`
and `off` (any case) do the same. It has no flag; any other value, or none, leaves the install on.

### The cache directory

`QIX_CACHE_DIR` (or `--cache-dir`) holds one subdirectory per cache. Each subdirectory is used only
when that cache's own variable is unset:

| Subdirectory | Variable it sets | What it holds |
|---|---|---|
| `startup/` | `TND_STARTUP_CACHE_DIR` | The start-up cache (`python/tnd/startup_cache.py`) |
| `flashinfer/` | `FLASHINFER_WORKSPACE_BASE` | FlashInfer's JIT kernels and workspace; the CuTe-DSL cache follows it (`flashinfer/cute_dsl_cache`) |
| `triton/` | `TRITON_CACHE_DIR` | Triton's compiled kernels |
| `inductor/` | `TORCHINDUCTOR_CACHE_DIR` | `torch.compile` (Inductor) output |
| `cuda-home/` | `TND_CUDA_HOME_CACHE` | The CUDA toolkit that `tnd-cuda-env` assembles on a driver-only host |

`tnd-serve-launch` sets up CUDA before `tnd.serve` reads the settings, so it points `cuda-home/` at
the directory itself: the last `--cache-dir` on its own command line, else `QIX_CACHE_DIR`, else the
default. It does not look inside `QIX_ARGS`.

The default suits one user on one machine. A deployment that runs as a service or in a container
sets `QIX_CACHE_DIR` itself:

| Where the server runs | `QIX_CACHE_DIR` | `HF_HOME` |
|---|---|---|
| A shell, as your own user | `${XDG_CACHE_HOME:-~/.cache}/qix` (the default) | `~/.cache/huggingface` (Hugging Face's default) |
| A container or a Kubernetes pod | `/cache/qix` | `/cache/huggingface` |
| A native system install (install script, Linux package, cloud image) | `/var/lib/qix/qix` | `/var/lib/qix/huggingface` |

The container and native-install values are the convention those channels follow; each channel's
own page says where it sets them.

Two Hugging Face variables pass through unchanged to the `config.json` read and to every process
started: `HF_TOKEN` (for gated models) and `HF_HOME` (where models are cached).

The start-up log prints one `settings:` line per value and where it came from: `flag`,
`env QIX_ARGS`, `env QIX_<NAME>` or `default`, then one line per cache variable the cache directory
filled, then `HF_TOKEN` (whether it is set, never its value) and `HF_HOME`:

```text
[tnd-serve] settings: model = Qwen/Qwen3-8B (env QIX_MODEL)
[tnd-serve] settings: host = 0.0.0.0 (env QIX_HOST)
[tnd-serve] settings: port = 8000 (default)
[tnd-serve] settings: cache-dir = /srv/qix-cache (env QIX_CACHE_DIR)
[tnd-serve] settings: extra args = --max-num-seqs 64 (env QIX_ARGS)
[tnd-serve] settings: FLASHINFER_WORKSPACE_BASE = /srv/qix-cache/flashinfer (from cache-dir)
[tnd-serve] settings: TND_CUDA_HOME_CACHE = /srv/qix-cache/cuda-home (from cache-dir)
[tnd-serve] settings: TND_STARTUP_CACHE_DIR = /srv/qix-cache/startup (from cache-dir)
[tnd-serve] settings: TORCHINDUCTOR_CACHE_DIR = /srv/qix-cache/inductor (from cache-dir)
[tnd-serve] settings: TRITON_CACHE_DIR = /srv/qix-cache/triton (from cache-dir)
[tnd-serve] settings: HF_TOKEN set (value not printed); passed through unchanged
[tnd-serve] settings: HF_HOME = not set (~/.cache/huggingface); passed through unchanged
```

`qix-serve` resolves these first, before the plan, so `--dry-run`, `--no-auto-config`, an operator's
`--layout` and every rank of a multi-GPU layout see the same flags
(`csrc/serve_auto/qix_settings.cpp`). `python3 -m tnd.serve` resolves them the same way when it serves
without `qix-serve` (`python/tnd/qix_settings.py`).

## What `qix-serve` reads

| Input | How | Code |
|---|---|---|
| The GPUs | NVML, loaded with `dlopen` at run time: count, name, compute capability, memory, active NVLink links, driver and CUDA driver version. `CUDA_VISIBLE_DEVICES` narrows the set. | `csrc/serve_auto/node_probe.cpp` |
| Host memory | Available memory, logged in the `node` line | `csrc/serve_auto/node_probe.cpp` |
| The checkpoint's `config.json` | A local directory; else the Hugging Face cache; else a `curl` fetch from `HF_ENDPOINT` (default `https://huggingface.co`), unless the offline switch is on (`--offline`, `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE`) | `csrc/serve_auto/model_config.cpp:101-150` |

From `config.json` it takes the `model_type`, the `architectures` list, the routed-expert count
(`n_routed_experts`, `num_local_experts` or `num_experts`), whether the model has
`compress_ratios`, the weight-quantization method, and an estimate of the weight bytes
(`csrc/serve_auto/serve_plan.h`, `ModelFacts`).

The GPU family is `b300`, `b200`, `h200`, `h100`, `other` or `none` (`csrc/serve_auto/serve_plan.cpp:14-36`).
The name decides first; compute capability 10.3 alone also means `b300`, and 10.0 means `b200`.
A compute-capability-9 card whose name says neither H100 nor H200 is split by memory at 100 GiB.
A GH200 is `other`.

`qix-serve` refuses to start, with exit code `2`, when the checkpoint declares a weight
quantization the loader cannot read (`csrc/serve_auto/serving_profile.cpp:240-250`). The loader
reads unquantized bf16 and fp16, fp8, compressed-tensors pack-quantized 4-bit (symmetric, group),
and mxfp4 for gpt-oss only.

## Serving profiles

A serving profile is one JSON file in the profile directory. `qix-serve` loads every `*.json` file
there in name order (`csrc/serve_auto/serving_profile.cpp:479`), and the first profile whose
`match` block fits the checkpoint is used (`:504`). With none, the profile is `default`: one
process, layout unchanged.

The profile directory is chosen in this order (`profile_dir()` in `csrc/serve_auto/tnd_serve_main.cpp`). The
first two are used as given; of the last three, the first that exists wins:

1. `--profile-dir DIR`
2. `$TND_SERVING_PROFILE_DIR`
3. `<prefix>/share/tnd/serving-profiles`, next to the installed binary
4. `/usr/share/tnd/serving-profiles`
5. `csrc/serve_auto/profiles/` in the source tree the binary was built from

### `match`

| Key | Matches when |
|---|---|
| `model_type_prefix` | `model_type` starts with one of the strings |
| `architecture_contains` | an entry of `architectures` contains one of the strings |
| `exclude_model_type`, `exclude_architecture` | never, when one of these is present |
| `requires_compress_ratios` | `config.json` has `compress_ratios` |
| `n_routed_experts` | the routed-expert count equals this number |

A profile matches when `model_type_prefix` or `architecture_contains` names the checkpoint (either
one is enough) and every other key holds (`csrc/serve_auto/serving_profile.cpp:394-413`). A
checkpoint whose `config.json` could not be read matches no profile and runs under `default`.

### `rules`

Rules are tried in order, and the first whose `when` holds decides
(`csrc/serve_auto/serving_profile.cpp:423-477`).

| Key | Meaning |
|---|---|
| `when.gpu_family` | the node's GPU family is in this list |
| `when.gpus` | exactly this many GPUs |
| `when.gpus_min` | at least this many GPUs |
| `when.weights_max_gpu_share` | the estimated weights are at most this share of one GPU's memory |
| `layout` | `single` (one process), `replicas` (one whole copy per GPU, behind `tnd-node-router`), or `ep` (expert-parallel groups) |
| `max_group` | with `ep`: the widest group; the group is the widest width up to this that divides the expert count |
| `refuse` | no layout: `qix-serve` logs the text and exits with code `2` |
| `reason` | why the rule holds, one sentence printed in the `layout` line |
| `evidence` | optional, beside any `reason` or `refuse`: the runs and numbers behind it, printed after the text only when `TND_AUTOCONFIG_EVIDENCE=1` |
| `args` | `tnd.serve` flags the rule adds. A flag you pass yourself wins, and the log prints an `override` line. |
| `env` | environment variables the rule sets for the rank |
| `decisions` | more `key = value -- reason` lines to log |

Set `TND_AUTOCONFIG_REPORT_FILE` to export the resolved auto-config report as JSON.
A single process writes to the configured path. Multi-rank launches use the launcher's
unique slot, so `report.json` becomes `report.rank0.json`, `report.rank1.json`, and so on.
Each file is replaced atomically. A failed export logs a warning and serving continues.

A profile may also carry `refuse_without_gpu` (the text used when no GPU is visible), `notes`
(log lines with their own `when`), and `extra_checkpoint_quant`.

[supported-models.md](supported-models.md) lists the profiles in this tree and what their rules
cover.

## What the rank derives

`python3 -m tnd.serve` runs its own auto-configuration, on by default (`--auto-config`). From the
GPU (memory, memory bandwidth, SM count, compute capability) and the model's KV and weight sizes it
sets:

- the KV-cache pool, sized after the weights load (`--num-gpu-blocks 0`, the default);
- the batch cap, `max_num_seqs`;
- the prompt-token budget per step for chunked prefill;
- the per-sequence block budget (`--max-blocks-per-seq`), from the model's context window and the
  pool;
- the KV block size (16 tokens, or 128 for DeepSeek-V4 and DeepSeek-V4.1; `python/tnd/serve.py:5130-5142`);
- the sampling defaults, from the checkpoint's `generation_config.json` (`--generation-config auto`).

Each choice is logged as an `auto-config:` line with its reason. A flag you pass always wins over
the derived value. `--no-auto-config` turns auto-config off in both places. `qix-serve` skips the
profile, logs `auto-config: off (--no-auto-config); layout unchanged` and starts one process
(the `--no-auto-config` branch of `main()` in `csrc/serve_auto/tnd_serve_main.cpp`). The rank then skips its own derivation and uses the
raw defaults and your flags.

## Start-up cache

Before a rank serves, it measures. It times the candidate kernels for each shape and keeps the
fastest, it finds the row count where one decode kernel overtakes another, and it probes how much
memory the CUDA graphs and a prompt step need. The compilers it uses (Triton, FlashInfer, torch
inductor) also compile kernels on first use. The result of each measurement depends only on the GPU
model, the software and the shapes, so the rank keeps it on disk and reuses it on the next start
(`python/tnd/startup_cache.py`).

### Where it lives

Everything goes under one directory, the cache root:

| Setting | Meaning |
|---|---|
| `QIX_CACHE_DIR` | The cache root. Default: `${XDG_CACHE_HOME:-~/.cache}/qix`. `HF_HOME` does not change it. |
| `<root>/startup` | The kept measurements, one JSON file per entry. `TND_STARTUP_CACHE_DIR` moves this one directory. |
| `<root>/triton` | `TRITON_CACHE_DIR`, Triton's compiled kernels |
| `<root>/flashinfer` | `FLASHINFER_WORKSPACE_BASE`, FlashInfer's JIT kernels; the CuTe-DSL cache and the MoE tactic tables follow it |
| `<root>/inductor` | `TORCHINDUCTOR_CACHE_DIR`, torch inductor's compiled code |

A compiler variable you set yourself is kept as it is. When the root cannot be created or written,
the rank leaves the compiler variables unset, so each compiler uses its own default, and the
measurements are taken again on every start. Each choice is one `auto-config:` line, for example
`auto-config: TRITON_CACHE_DIR = /cache/qix/triton (qix cache)`.

The root does not follow `HF_HOME`. On a rented node the home directory is often a small boot disk:
set `QIX_CACHE_DIR` to a directory on the large disk, or the MoE tactic tables (under
`FLASHINFER_WORKSPACE_BASE`) are written to the boot disk, and once took 2,903 s to tune again on a
B300 when they were lost.

In a container, keep the cache on a volume at `/cache`, with `QIX_CACHE_DIR=/cache/qix` and
`HF_HOME=/cache/huggingface`, for example
`-v qix-cache:/cache -e QIX_CACHE_DIR=/cache/qix -e HF_HOME=/cache/huggingface`.

**After an upgrade from a version without the cache root, the first start measures and compiles
again.** The entries move from `~/.cache/tnd/startup`, FlashInfer's JIT from `~/.cache/flashinfer`,
Triton's kernels from `~/.triton/cache`, and the MoE tactic tables from `$HF_HOME/tnd_autotune`, and
every key now names the engine version. You can delete those old directories.

### When an entry is reused

An entry is reused only when its whole key matches. The key holds:

- the GPU model (name, SM count, compute capability, memory) and the NVIDIA driver version;
- torch and its CUDA version, the CUDA toolkit, and the Triton, FlashInfer and DeepGEMM versions;
- the installed engine package and its version;
- a SHA-256 of each source file that does the measuring, and the `TND_*` settings those files read;
- the shapes and sizes being measured. For the memory probe this includes the model's `config.json`.

The key holds the shapes rather than the model name. So two checkpoints with the same layer shapes
share the kernel timings. A changed driver, library, engine version or source file means a new key,
and the rank measures again.

An entry that is missing, cannot be read, is cut short, or holds another key is measured again and
rewritten. A broken entry never stops a start. Each write goes to a temporary file in the same
directory, then is renamed over the old one, so a reader sees either the whole old entry or the
whole new one. When several ranks start together, one measures and the others wait for its entry.

### The start-up line

Near the end of start-up the rank logs one line that says what the cache gave this start:

```text
auto-config: start-up cache = reused 3 of 4 entries (v4_mhc_tiled x2, v4_fi_sparse_decode); measured memory_probe (absent); the previous start of this GPU, driver, model and version (2026-12-02T10:14:03Z) reused 0 -- /cache/qix/startup
```

The rank also keeps one record per run identity in `<root>/startup/runs/`. The run identity is the GPU
names and count, the driver version, the model (a Hugging Face id and its revision, or a local path
and the digest of its `config.json`), the engine version, and torch with its CUDA version. The line
says whether this identity started on this machine before and how many entries that start reused.
The record is for you to read. Whether an entry is reused depends only on the entry's own key.

### Switches

| Setting | Effect |
|---|---|
| `TND_STARTUP_CACHE=0` | Measure on every start and write nothing |
| `TND_STARTUP_CACHE=refresh` | Measure on every start and overwrite the entries |
| `TND_STARTUP_CACHE_WAIT_S` | How long a rank waits for another rank's measurement before it measures itself (default 900) |

Deleting the root is always safe. The next start measures and compiles again.

**How much faster a second start is with this cache root has not been measured.** The one earlier
measurement of the kept measurements alone, on one B200 with DeepSeek-V4 and warm compiler caches,
went from 290 s to ready on the first start to 105 s on the second. That number does not carry over
to other GPUs or models, and moving the compiler caches under the root is not measured at all.

## `qix-serve` flags

From the usage text (`usage()` in `csrc/serve_auto/tnd_serve_main.cpp`):

```text
usage: qix-serve [--dry-run [--assume-node <family>x<count>]] [--layout single|ep|replicas --group-size N [--groups N]] [--profile-dir DIR] [--rank-python PATH] [--plugin-config FILE] [--cache-dir DIR] [--] <tnd.serve flags>
```

| Flag | Meaning |
|---|---|
| `--dry-run` | Print the plan and the commands; start nothing |
| `--assume-node <family>x<count>` | With `--dry-run` only: plan for another node, for example `b200x4`. Families: `b300`, `b200`, `h200`, `h100`, and the small cards `rtx5090`, `rtx5080`, `rtx5070ti`, `rtx5070`, `rtx5060ti8`, `rtx4090`, `l4`, `a100-40`, `a100-80`. No GPU is probed. |
| `--layout single\|ep\|replicas` | Skip the profile's layout and use this one |
| `--group-size N` | With `--layout`: ranks per EP group, or the number of copies (`replicas`) |
| `--groups N` | With `--layout ep`: number of groups (default 1). With `--layout replicas`: the number of copies, like `--group-size`; each copy is one GPU, so `--group-size` and `--groups` cannot both be above 1 |
| `--profile-dir DIR` | Where the serving profiles are |
| `--rank-python PATH` | Start ranks as `PATH -m tnd.serve` |
| `--cache-dir DIR` | The parent of the start-up, FlashInfer, Triton and CUDA-home caches (default `$QIX_CACHE_DIR`; see above) |
| `--plugin-config FILE` | The plugin configuration file ([plugins.md](plugins.md)). `qix-serve` prints the provider table and hands the file to every rank and to the router in `TND_PLUGIN_CONFIG`. A file it refuses stops the launch with exit code `2`. Without the flag and the variable, no file is read. |
| `-h`, `--help` | Print the usage line |

Every other argument goes to each rank unchanged. `--` separates the two sets when needed.

Passing a layout flag of `tnd.serve` (`--tensor-parallel-size`, `--expert-parallel-size`,
`--tp-rank`, `--ep-rank`) with any value other than a size of 1 or a rank of 0 also skips the profile: `qix-serve` logs
`layout left as set` and starts one process (`csrc/serve_auto/launch.cpp:25-26`, `:126-133`). The
layout environment variables do the same (`csrc/serve_auto/launch.cpp:27-29`): `TND_EP_WORLD_SIZE`
or `TND_TP_WORLD_SIZE` other than 1, `TND_EP_RANK` or `TND_TP_RANK` other than 0, and any value of
`TND_AUTOCONFIG_CHILD` or `TND_DISTRIBUTED_MANIFEST`.

When the server runs tensor-parallel on one node, rank 0 checks each pair of its GPUs. If a pair has no
peer-to-peer (P2P) access, or `nvidia-smi topo -m` shows it linked across CPU sockets (`SYS`), it logs one warning:

```
auto-config: tensor parallel TP=2: GPU 0 <-> GPU 1 has no P2P access, link SYS. Every all-reduce goes through host memory (NCCL shared-memory transport), so decode slows as the batch grows. ...
```

The layout is not changed. The same reason is in the `auto-config: resolved` line under `notes.tp_topology`. On such a
node, compare against one server per GPU, or serve on GPUs that share a socket.

### Environment read by `qix-serve`

| Variable | Meaning |
|---|---|
| `TND_SERVING_PROFILE_DIR` | The profile directory, when `--profile-dir` is not given |
| `TND_SERVE_LOG_DIR` | Where rank logs go in a multi-rank layout (default `/var/log/tnd`, else `/tmp`) |
| `TND_SERVE_RANK_PORT` | The first rank's port behind the router (default `--port` + 10000) |
| `TND_SERVE_MASTER_PORT` | The rendezvous port of an EP group (default `$MASTER_PORT`, else 29500) |
| `TND_ROUTE_KEY` | The router's placement key: `session` (default), `load` or `pending`. `qix-serve` refuses any other value (`csrc/serve_auto/launch.cpp:277-279`). `tnd-node-router` run by hand also takes `prefix`, through `--route-key` or this variable (`csrc/distributed/node_router_main.cpp:97-104`). |
| `TND_NODE_ROUTER` | Path of `tnd-node-router`, when it is not on `PATH` or next to `qix-serve` |
| `TND_SERVE_RANK_CMD` | The command that starts a rank. Default: `tnd-serve-launch --` when that wrapper is on `PATH` (it ships with the `.deb` package only), else `python3 -m tnd.serve` (`rank_command()` in `csrc/serve_auto/tnd_serve_main.cpp`) |
| `TND_PLUGIN_CONFIG` | The plugin configuration file, when `--plugin-config` is not given |
| `CUDA_VISIBLE_DEVICES` | The GPUs `qix-serve` may use |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | The offline switch: model files come from the local folder or the Hugging Face cache only. Unlike `--offline`, it does not stop FlashInfer's own kernel-file download ([trusted-network.md](trusted-network.md), "Offline: no outbound call") |
| `HF_ENDPOINT` | Where `config.json` is fetched from when the switch is off (above) |
| `TND_ALLOW_PICKLE_WEIGHTS` | Same as `--allow-pickle-weights`: read pickle weight files, which are refused by default ([trusted-network.md](trusted-network.md), "File formats that can run code") |
| `HF_TOKEN`, `HF_HOME` | The token for a gated model and the Hugging Face cache; passed to every process unchanged |
| `QIX_MODEL`, `QIX_HOST`, `QIX_PORT`, `QIX_CACHE_DIR`, `QIX_ARGS` | The shared settings (above) |

`TND_ROUTE_KEY` changes which copy a request lands on, and so how often a prompt hits the prefix
cache. `CUDA_VISIBLE_DEVICES` changes the GPU count, and so the layout. The rest say where things
are.

## `tnd.serve` flags

`python3 -m tnd.serve --help` prints the full list (`build_arg_parser`, `python/tnd/serve.py:1649`). The ones most
users meet:

| Flag | Meaning |
|---|---|
| `--model` | Hugging Face id or local path. Required, here or in `QIX_MODEL`. |
| `--model-revision` | The exact commit to read config, tokenizer and weights from |
| `--host`, `--port` | Bind address. Default `127.0.0.1` and `8000`. |
| `--dtype` | `auto`, `float16`, `bfloat16` or `float32` |
| `--trust-remote-code` | Pass `trust_remote_code=True` to the Hugging Face loaders |
| `--generation-config auto\|off` | Use the checkpoint's sampling defaults, or the OpenAI constants |
| `--no-auto-config` | Turn off auto-config: `qix-serve` skips the profile and starts one process, and the rank skips its own derivation |
| `--no-prefix-caching` | Turn off prefix caching (on by default) |
| `--kv-cache-dtype auto\|fp8_e4m3fn` | KV storage type. Unset: auto-config decides. `fp8_e4m3fn` is lossy. |
| `--quantization` | Weight quantization of the linear layers: `fp8_e4m3fn`, `w4a16` or `int8_w8a8`. Lossy. |
| `--gpu-memory-utilization`, `--num-gpu-blocks`, `--max-num-seqs`, `--max-num-batched-tokens`, `--max-blocks-per-seq`, `--block-size` | Override a value auto-config derives |
| `--tensor-parallel-size`, `--expert-parallel-size` | Set the layout yourself (see above) |
| `--reasoning-parser auto\|think\|qwen3\|deepseek_r1\|none` | How `/v1/chat/completions` splits a reply's `<think>...</think>` block into `reasoning_content` and `content` ([openai-server.md](openai-server.md#reasoning-text)). `auto` (default): split when the chat template holds `</think>`. `think` (`qwen3` and `deepseek_r1` are vLLM's names for it): always. `none`: never. DeepSeek-V4 and gpt-oss keep their own split. |
| `--sleep-remote` | Let peers that are not loopback call `/sleep`, `/wake_up` and `/is_sleeping` ([operations.md](operations.md#sleep-and-wake)). Default off. |
| `--plugin-config` | The plugin configuration file ([plugins.md](plugins.md)). Default none. |

## Limits on structured-output requests

The server refuses a regular expression, a JSON-schema `pattern` or an EBNF grammar that would take too long to
compile, and a request that would wait behind too many other compiles ([openai-server.md](openai-server.md), the
table of refused requests). Six environment variables of the rank process (`python3 -m tnd.serve`, or any launcher
that starts it) move the limits. They say what a client may ask of the server; they do not change speed, so
auto-configuration does not choose them.

| Variable | Default | Meaning |
|---|---:|---|
| `TND_GRAMMAR_MAX_RUN_COST` | `2000` | The highest estimated cost of the rows of optional items in one constraint. One unit is about 1 ms of a one-thread compile against a 152,064-token vocabulary. Sixteen `.?` in a row are about 1,700. |
| `TND_GRAMMAR_MAX_COMPILE_COST` | `25000` | The highest estimated cost of the whole constraint, counted repeats of wide classes included. `^.{1,280}$` is about 6,300. |
| `TND_GRAMMAR_MAX_TEXT_BYTES` | `262144` | The longest regular expression, EBNF grammar or single schema `pattern` the server reads, in bytes. A longer one is a `400` before anything reads it. |
| `TND_GRAMMAR_MAX_SCHEMA_BYTES` | `2097152` | The longest JSON schema the server reads, in bytes: `response_format`, `structured_outputs.json` and the schema a forced `tool_choice` builds from `tools`. A longer one is a `400` before anything parses it. The default is not measured on a server; on one laptop a 2 MiB schema took 18 to 85 ms of CPU to check. |
| `TND_GRAMMAR_MAX_WAITING_SHORT` | the HTTP threads (`TND_SERVER_HTTP_THREADS`): 264 or more under `python3 -m tnd.serve` | How many quick compiles may wait for a slot. The next one is a `503` with `Retry-After` at once. |
| `TND_GRAMMAR_MAX_WAITING_LONG` | the HTTP threads (`TND_SERVER_HTTP_THREADS`): 264 or more under `python3 -m tnd.serve` | How many compiles estimated as slow may wait for a slot. The next one is a `503` with `Retry-After` at once. Past half of the HTTP workers a slow compile also waits at most 1 s for a slot (below). |

`python3 -m tnd.serve` sets `TND_SERVER_HTTP_THREADS` itself when you leave it unset (`http_pool_threads` in
`python/tnd/serve.py`): the largest of 256, twice `--max-num-seqs`, and `--max-num-seqs` plus the sessions memory can
hold, plus 8 control workers. That is 264 threads or more. It is fewer only when the container limits how many threads
the process may start. A C++ server started with the variable unset has 256 threads, so 256 quick and 256 slow compiles
may wait there.

Requests that send the same constraint while it is being compiled wait for that one compile.

A request that waits for a compile holds one HTTP worker, and so does a request that waits for another one's. The
HTTP workers are `TND_SERVER_HTTP_THREADS` minus the 8 kept for `/health` and `/metrics`. These rules keep slow
compiles from holding all of them:

- A compile that can start at once never waits, so the waiting bound of its row does not refuse it.
- Slow requests share half of the HTTP workers with no time limit. A slow request waits for a compile estimated as
  slow, runs one, or waits for another request's slow compile. Quick requests are bounded only by
  `TND_GRAMMAR_MAX_WAITING_SHORT` and by the pool itself.
- A new slow compile past that half is not refused at once. It waits at most 1 s for a slot. If no slot frees in that
  time, it is a `503` with `Retry-After`, and so is every request that sent the same constraint and waits for it. So a
  burst of many different slow constraints is served as far as the server compiles them within 1 s each past the half;
  the rest get a `503`. While such a request waits it holds its HTTP worker, so during a large burst other requests,
  also those with no grammar, may wait up to about that long for a worker.
- A request that sends the same constraint as a slow compile waits for that compile, even past the half, while the
  compile has had its place in the queue for less than 1 s: it adds no compile, and it waits at most for that one. It
  still counts toward the half for the requests after it. So a burst of one new slow constraint gets no `503`.

A value you set yourself replaces only the bound of its row. `0` turns that limit off:

- `0` for one of the four size and cost limits: the server reads and compiles a text of any size or cost.
- `0` for `TND_GRAMMAR_MAX_WAITING_SHORT`: any number of quick compiles may wait. The pool itself still bounds them.
- `0` for `TND_GRAMMAR_MAX_WAITING_LONG`: any number of slow compiles may wait, and the half-of-the-workers rule above
  is off too, with its 1 s wait limit. Slow compiles can then hold every HTTP worker but the 8 kept for `/health` and
  `/metrics`, so requests with no grammar wait behind them.

A value that is not a number of 0 or more is ignored, and the server prints a warning that names the variable and the
value. The start-up line `structured output ON` prints the values in use.

The `/metrics` page shows what the limits did; [metrics.md](metrics.md#grammar-compile-counters) lists the seven
families and their labels.

## Two settings that change output

Auto-configuration only chooses settings that rearrange work. Two settings change the tokens the
model produces, and qix does not turn them on unless a rule names its measurement:

- `--kv-cache-dtype fp8_e4m3fn` (KV stored in 8 bits);
- `--quantization` (weights in 8 or 4 bits).

The `auto-config: kv_cache_dtype=` and `auto-config: quantization=` lines say what was chosen and
why.
