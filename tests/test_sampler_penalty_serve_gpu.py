"""GPU: the served path applies repetition, frequency and presence penalties.

Skips without CUDA. Starts `python -m tnd.serve` on Qwen/Qwen2.5-0.5B-Instruct (override with
TND_PENALTY_GPU_MODEL) and checks, at temperature 0:

1. served text matches Hugging Face `generate(do_sample=False, repetition_penalty=p)` for
   p in {1.1, 1.3} over 8 prompts; a prompt that differs passes only when HF's own top-2
   penalised logits at the first differing step are a near tie: at most one bf16 step at the
   top logit, and at least TIE_GAP;
2. a penalty changes the output (1.3 against 1.0 on at least one prompt);
3. a request with no penalty field takes the checkpoint's default (generation_config 1.1 on
   Qwen2.5) and matches an explicit 1.1;
4. with --ngram-speculative --spec-tokens 4, a request at repetition 1.0 drafts (vllm:spec_decode_num_drafts_total
   rises), and a default (1.1) request drafts nothing and matches the non-speculative server;
5. no server log holds "CUDA graph replay failed": a penalised decode step replays its graph
   and repicks (model_runner `_repick_penalised`). A failure there raises since 2026-12-25, but
   a failure inside the replay still falls back to an eager forward, which returns the same
   tokens at about twice the step time, so the parity checks alone cannot see it. (No /metrics
   counter shows it; the shutdown line [TND_GRAPH_HITS] counts it only as an eager decode step,
   without the cause.)

Run on the GPU node (TND built into build-gpu):
    PYTHONPATH=build-gpu:python python -m pytest -q tests/test_sampler_penalty_serve_gpu.py -s
"""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

MODEL = os.environ.get("TND_PENALTY_GPU_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_TOKENS = 64
# A divergence from HF is excused at a near tie: HF's top-2 penalised logit gap is at most one bf16
# step at the top logit (both engines compute the logits in bf16, so a smaller gap is not
# resolved by either), and never below TIE_GAP. First GPU run (RTX 4090, 2026-12-26): with
# TIE_GAP 1e-2 alone the served text left HF's at gaps of 0.091 (rep 1.1) and 0.125 (rep 1.3).
TIE_GAP = 1e-2
SPEC_TOKENS = 4     # --ngram-speculative alone leaves K = 0 (no spec metrics family, no drafts)


def _bf16_step(x: float) -> float:
    """The spacing of bf16 values at |x| (8 significant bits)."""
    import math
    return 2.0 ** (math.floor(math.log2(abs(x))) - 7) if x else 2.0 ** -133
PROMPTS = [
    "List the planets of the solar system, one per line, and repeat the list twice.",
    "Write a short poem about the sea where every line starts with 'The sea'.",
    "Count from one to thirty in words.",
    "Explain what a hash table is, then explain it again in simpler words.",
    "Give me ten names for a cat.",
    "Describe the water cycle step by step.",
    "Repeat the word 'hello' as many times as you can.",
    "What is the capital of France? Answer, then list three facts about it.",
]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _metric(port, name):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        text = r.read().decode()
    m = re.search(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+([0-9.e+]+)$", text, re.M)
    return float(m.group(1)) if m else 0.0


class _Server:
    def __init__(self, *extra):
        self.port = _free_port()
        self.log = tempfile.NamedTemporaryFile(
            "w+", prefix="tnd-penalty-serve-", suffix=".log", delete=False)
        print(f"tnd.serve {' '.join(extra)} log: {self.log.name}", file=sys.stderr)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "tnd.serve", "--model", MODEL, "--port", str(self.port), *extra],
            stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"tnd.serve exited with {self.proc.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5)
                return
            except Exception:
                time.sleep(3)
        raise RuntimeError("tnd.serve did not become healthy")

    def complete(self, ids, **sampling):
        body = {"model": MODEL, "prompt": ids, "max_tokens": MAX_TOKENS, "temperature": 0.0}
        body.update(sampling)
        return _post(self.port, "/v1/completions", body)["choices"][0]["text"]

    def graph_fallbacks(self):
        """The server log's 'CUDA graph replay failed' lines so far."""
        with open(self.log.name, errors="replace") as f:
            return [ln.rstrip() for ln in f if "CUDA graph replay failed" in ln]

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.fixture(scope="module")
def hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    return tok, model


@pytest.fixture(scope="module")
def prompt_ids(hf):
    tok, _ = hf
    out = []
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
        if not isinstance(ids, list):   # transformers 5 returns a BatchEncoding (5.24 on the GPU node)
            ids = ids["input_ids"]
        out.append(list(ids))
    return out


@pytest.fixture(scope="module")
def server():
    s = _Server()
    yield s
    s.close()


def _hf_generate(hf, ids, rep):
    tok, model = hf
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        out = model.generate(x, do_sample=False, repetition_penalty=rep, max_new_tokens=MAX_TOKENS,
                             output_scores=True, return_dict_in_generate=True, top_k=None,
                             top_p=None, temperature=None)
    new = out.sequences[0, len(ids):].tolist()
    gaps = []
    for sc in out.scores:            # processed (penalised) scores per step
        top2 = torch.topk(sc[0].float(), 2).values
        gaps.append((float(top2[0] - top2[1]), float(top2[0])))
    return tok.decode(new, skip_special_tokens=True), new, gaps


@pytest.mark.parametrize("rep", [1.1, 1.3])
def test_served_repetition_matches_hf(hf, prompt_ids, server, rep):
    tok, _ = hf
    report, bad = [], []
    for ids in prompt_ids:
        got = server.complete(ids, repetition_penalty=rep)
        want, new, gaps = _hf_generate(hf, ids, rep)
        if got == want:
            report.append("same")
            continue
        # first differing token: decode HF's prefix by prefix
        k = next((i for i in range(len(new))
                  if not got.startswith(tok.decode(new[:i + 1], skip_special_tokens=True))),
                 len(new) - 1)
        # The text test finds the first HF token whose text the served text does not continue. The
        # served engine may have left one token earlier with a longer token that starts with the same
        # text: HF '.' then ' This', served '.\n\n' (RTX 4090, 2026-12-26: an exact tie at token 53,
        # 21.25 against 21.25, reported as token 54 with gap 3.125). So token k-1 is a candidate too
        # when the served text continues past HF's token k-1 text; the smaller gap is the one judged.
        cands = [k] + ([k - 1] if k > 0 else [])
        k = min(cands, key=lambda i: gaps[i][0] - max(TIE_GAP, _bf16_step(gaps[i][1])))
        gap, top = gaps[k]
        tie = max(TIE_GAP, _bf16_step(top))
        report.append(f"diverge@{k} gap={gap:.4g} top={top:.4g} tie<={tie:.4g}")
        if gap > tie:
            bad.append(f"token {k}: HF's top-2 gap {gap:.4g} at top logit {top:.4g} (tie up to {tie:.4g})"
                       f"\n  served: {got!r}\n  HF:     {want!r}")
    print(f"rep {rep}: {report}")
    assert not bad, f"rep {rep}: served text left HF's outside a near tie:\n" + "\n".join(bad)


def test_penalty_changes_output(prompt_ids, server):
    differs = [server.complete(ids, repetition_penalty=1.3) != server.complete(
        ids, repetition_penalty=1.0) for ids in prompt_ids]
    assert any(differs), "repetition_penalty 1.3 changed no prompt's output"


def test_default_takes_generation_config_penalty(prompt_ids, server):
    for ids in prompt_ids[:4]:
        default = server.complete(ids)
        assert default == server.complete(ids, repetition_penalty=1.1)


def test_no_penalised_step_fell_back_to_eager(server):
    # Runs after the parity tests above (file order), on the same server.
    bad = server.graph_fallbacks()
    assert not bad, f"{len(bad)} graph replays fell back to eager, first: {bad[0]}"


def test_ngram_speculation_drafts_only_unpenalised_rows(prompt_ids, server):
    ids = prompt_ids[2]       # counting: n-gram friendly
    want = server.complete(ids)
    # One server at a time: auto-config gives a server most of the card, so a second one next to
    # it refuses to start (RTX 4090 24 GB, 2026-12-26: KVPoolStarved, 23.26 of 23.52 GiB in use).
    # This is the file's last test, so the shared server can stop here; its fixture's close()
    # after an exited process does nothing.
    server.close()
    spec = _Server("--ngram-speculative", "--spec-tokens", str(SPEC_TOKENS))
    try:
        d0 = _metric(spec.port, "vllm:spec_decode_num_drafts_total")
        assert spec.complete(ids) == want, "spec changed a penalised output"
        d1 = _metric(spec.port, "vllm:spec_decode_num_drafts_total")
        assert d1 == d0, "a penalised (default 1.1) request drafted"
        spec.complete(ids, repetition_penalty=1.0)
        d2 = _metric(spec.port, "vllm:spec_decode_num_drafts_total")
        assert d2 > d1, "a repetition 1.0 request drafted nothing"
        bad = spec.graph_fallbacks()
        assert not bad, f"{len(bad)} graph replays fell back to eager, first: {bad[0]}"
    finally:
        spec.close()
