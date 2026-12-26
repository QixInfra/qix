# qix on RunPod

A RunPod pod runs the image `ghcr.io/iturainfra/qix:0.1.5-cu12` on one GPU and serves the OpenAI API on port 8000.
[`qix-template.json`](qix-template.json) is the pod template. It uses the image's own entry point, so the
container start command stays empty; every setting is an environment variable.

The image is public, so the pod needs no registry credentials.

## Settings

| Setting | Value | What it does |
|---|---|---|
| Container image | `ghcr.io/iturainfra/qix:0.1.5-cu12` | the qix image, release 0.1.5 |
| Container start command | empty | the image's entry point starts `qix-serve` |
| Expose HTTP ports | `8000` | the OpenAI API and `GET /health` |
| Volume mount path | `/cache` | weights and qix's start-up cache survive a pod restart. The image runs as uid 1000, so the volume must be writable by that uid; if it is not, the container stops with exit 73 and says so |
| Volume disk | 200 GB | room for the weights of a 70B model in BF16 is about 140 GB; size it to the model |
| `QIX_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | a Hugging Face id, or a path under `/cache` |
| `QIX_HOST` | `0.0.0.0` | listen on the pod's network, so RunPod's proxy reaches it |
| `QIX_PORT` | `8000` | the port; keep it equal to the exposed port |
| `QIX_ARGS` | empty | extra engine flags, split like a shell command line |
| `QIX_CACHE_DIR` | `/cache/qix` | qix's plan and kernel cache |
| `HF_HOME` | `/cache/huggingface` | where the weights download to |
| `HF_TOKEN` | empty | a Hugging Face token, needed only for a gated model |

Pick a GPU qix has code for, compute capability 8.0, 8.9, 9.0, 10.0 or 10.3: A100, L4, L40S, H100, H200, B200 or
B300 (see the [installation page](../../../docs/user/installation.md)).

## Create the template and a pod

In the console: **Templates → New Template**, and copy the table above.

The REST commands use RunPod's REST API v2 (`https://api.runpod.io/v2`). RunPod retired v1 (`rest.runpod.io`) on
2026-11-15. [`qix-template.json`](qix-template.json) and the pod request below pass RunPod's published v2 schema
(`https://api.runpod.io/v2/openapi.json`, checked 2026-12-16). Neither has been sent to RunPod yet. The key needs the
`templates:write` and `pods:write` scopes.

```bash
API=https://api.runpod.io/v2
AUTH="Authorization: Bearer $RUNPOD_API_KEY"

# 1. the template; the answer carries its id
curl -s $API/templates -H "$AUTH" -H 'Content-Type: application/json' \
  -d @deploy/recipes/runpod/qix-template.json

# 2. a pod from it, on one L40S. A v2 pod takes one GPU type; list the ids with: curl -s "$API/catalog/gpus" -H "$AUTH"
#    minCudaVersion keeps the pod off hosts whose driver is older than the image's CUDA 12.9 needs.
#    env merges per key with the template's, so this sets the model for this pod only.
curl -s $API/pods -H "$AUTH" -H 'Content-Type: application/json' -d '{
  "name": "qix", "templateId": "<template id>",
  "gpu": {"id": "NVIDIA L40S", "count": 1, "minCudaVersion": "12.9"},
  "env": {"QIX_MODEL": "Qwen/Qwen2.5-7B-Instruct"}
}'

# 3. its state: "status" goes PROVISIONING, STARTING, RUNNING
curl -s $API/pods/<pod id> -H "$AUTH"

# 4. remove it; this also deletes the template's persistent volume on that host
curl -s -X DELETE $API/pods/<pod id> -H "$AUTH"
```

v1 field names are refused: v2 answers 422 for an unknown field such as `imageName` or `volumeInGb`. The template has
no `readme` field in v2. RunPod Spot (interruptible) pods have no v2 equivalent.

To serve another model, set `QIX_MODEL` on the pod (the `env` of step 2, or **Edit Pod** in the console), not in the
template.

## Reach the server

RunPod's proxy serves the port at `https://<pod id>-8000.proxy.runpod.net`. RunPod's documentation says the proxy
closes any request that runs longer than 100 seconds, with HTTP 524; use `"stream": true` for long generations.
The first start downloads the
weights and tunes kernels for the GPU; `GET /health` answers `200` when the model is loaded.

```bash
curl https://<pod id>-8000.proxy.runpod.net/health
curl https://<pod id>-8000.proxy.runpod.net/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

**Anyone who has the proxy address can send requests.** qix has no authentication. Do not put the address
anywhere public, stop the pod when you are done, and read the [trusted-network page](../../../docs/user/trusted-network.md).
