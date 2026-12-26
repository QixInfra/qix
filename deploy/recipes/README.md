# Cloud recipes

One recipe per GPU cloud. Each runs the image `ghcr.io/iturainfra/qix:0.1.4-cu12` on one GPU and serves the OpenAI API on
port 8000. That tag is not published yet: use `0.1.3-cu12` in its place until it is. [docs/user/cloud-recipes.md](../../docs/user/cloud-recipes.md) says how to start each one, the
settings they share, and who can reach the server.

The image is public, so no registry login is needed. It is about 10.1 GB compressed. Only the Vast.ai recipe has run on a GPU:
in entry-point mode on 2026-12-16 with image `0.1.3-cu12`, one L4, `Qwen/Qwen2.5-0.5B-Instruct`, `/health` answered 200 on the mapped public
port 160 s after `vastai create instance`, and a chat request answered. The others have not. RunPod's REST commands
use RunPod's REST API v2 and pass its published schema; they have not been sent to RunPod.

| Directory | Cloud |
|---|---|
| [skypilot/](skypilot/qix.yaml) | a VM cloud SkyPilot reaches (not RunPod or Kubernetes) |
| [runpod/](runpod/README.md) | RunPod |
| [vast/](vast/README.md) | Vast.ai |
| [modal/](modal/qix_modal.py) | Modal |
| [hf-endpoints/](hf-endpoints/README.md) | Hugging Face Inference Endpoints |
