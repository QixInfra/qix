#!/usr/bin/env python3
"""Count the engine's outbound connection attempts with the offline switch on.

Runs the engine's start inside a Linux network namespace that has no route out,
under ``strace``, and counts every ``connect`` / ``sendto`` / ``sendmsg`` to an
address that is not loopback, plus every one to port 53 (a name lookup through a
resolver on loopback is still a call out). The count must be zero. A control
with the switch off must be counted, so a zero means something.

What runs, each under the counter:

1. ``tnd-serve --dry-run`` for a model that is not in the hub cache, with
   ``--offline`` and with the variable spellings (``HF_HUB_OFFLINE=True``;
   ``HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1``). It must name the missing
   ``config.json`` and run no fetch.
2. ``python -m tnd.serve`` for a model that is in a planted hub cache. On a host
   with no GPU it runs twice: as typed (it hands off to ``tnd-serve``, which
   refuses a node with no GPU), and as ``tnd-serve`` starts a rank
   (``TND_AUTOCONFIG_CHILD=1``), which goes on through the settings, the
   FlashInfer check, the tokenizer folder and the weight folder until it needs
   the GPU. With ``--expect-answer`` (a GPU host and a real ``--model``) the
   launch as typed must come up and answer one completion over loopback.
3. The same rank start for a model that is NOT in the cache: it must stop
   within the time limit and name the missing file.
4. ``tests/test_offline_no_outbound.py`` and ``tests/test_offline_switch.py``.

Needs Linux, ``strace``, ``unshare`` (as root, or through ``sudo -n``), and the
Python packages the two test files need. Usage::

    python3 scripts/offline_netns_check.py --build-dir build
    python3 scripts/offline_netns_check.py --build-dir build --model /models/x --expect-answer

Exit status 0 when every count is zero and every step did what it must; 1
otherwise, with the offending lines. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Optional, Sequence

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ID = "org/name"
COMMIT = "b" * 40
#: An address in TEST-NET-1 (RFC 5737): never routed, so the control harms nothing.
UNROUTED = "192.0.2.1"

#: What tnd-serve sets in a rank it starts: `tnd.serve` then serves in this process instead of
#: handing the launch back to tnd-serve (python/tnd/serve.py `_auto_config_layout`).
RANK_ENV = {"TND_AUTOCONFIG_CHILD": "1"}

_ADDR = re.compile(r"sa_family=AF_INET6?,.*?(?:sin6?_port=htons\((\d+)\)).*?"
                   r"(?:inet_addr\(\"([^\"]+)\"\)|inet_pton\(AF_INET6, \"([^\"]+)\")")
_CALL = re.compile(r"\b(connect|sendto|sendmsg|sendmmsg)\(")


def _loopback(address: str) -> bool:
    return address.startswith("127.") or address in ("::1", "0.0.0.0", "::") \
        or address.startswith("::ffff:127.")


def outbound_attempts(strace_log: str) -> list[str]:
    """The lines of an ``strace -f`` log that are a call out: a connect or a send to an
    address that is not loopback, or to port 53 anywhere."""
    out = []
    for line in strace_log.splitlines():
        if not _CALL.search(line):
            continue
        m = _ADDR.search(line)
        if not m:
            continue
        port, address = int(m.group(1)), (m.group(2) or m.group(3) or "")
        if port == 53 or not _loopback(address):
            out.append(line.strip())
    return out


class Step:
    def __init__(self, name: str, code: Optional[int], output: str, attempts: list[str], seconds: float):
        self.name, self.code, self.output = name, code, output
        self.attempts, self.seconds = attempts, seconds


def traced(name: str, argv: Sequence[str], env: dict, work: str, timeout: float,
           until=None) -> Step:
    """Run ``argv`` under strace and return what it printed and every call out it made.
    ``until(output_so_far)`` true ends the run early (the server is stopped)."""
    log = os.path.join(work, re.sub(r"\W+", "_", name) + ".strace")
    out_path = log + ".out"
    start = time.monotonic()
    with open(out_path, "wb") as out:
        proc = subprocess.Popen(
            ["strace", "-f", "-qq", "-s", "0", "-e", "trace=connect,sendto,sendmsg,sendmmsg",
             "-o", log, *argv],
            env=env, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        code: Optional[int] = None
        while True:
            try:
                code = proc.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                pass
            if until is not None or time.monotonic() - start > timeout:
                with open(out_path, "r", errors="replace") as fh:
                    done = until(fh.read()) if until is not None else False
                if done or time.monotonic() - start > timeout:
                    _stop(proc)
                    code = None if not done else 0
                    break
    with open(out_path, "r", errors="replace") as fh:
        output = fh.read()
    try:
        with open(log, "r", errors="replace") as fh:
            attempts = outbound_attempts(fh.read())
    except OSError:
        attempts = ["(no strace log was written)"]
    return Step(name, code, output, attempts, time.monotonic() - start)


def _stop(proc: subprocess.Popen) -> None:
    import signal
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            return
        try:
            proc.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            continue


def plant_cache(hub: str) -> str:
    """A hub cache holding `REPO_ID`: config, tokenizer, generation config, one weight file."""
    storage = os.path.join(hub, "models--" + REPO_ID.replace("/", "--"))
    snap = os.path.join(storage, "snapshots", COMMIT)
    os.makedirs(os.path.join(storage, "refs"))
    os.makedirs(snap)
    with open(os.path.join(storage, "refs", "main"), "w") as fh:
        fh.write(COMMIT)

    def put(name: str, value) -> None:
        with open(os.path.join(snap, name), "w") as fh:
            json.dump(value, fh)

    # An architecture the engine serves, so the start goes on past the model-class lookup to
    # the weight folder. The weight file holds no tensors: no host gets an answer from it.
    put("config.json", {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "vocab_size": 3,
                        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
                        "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 16,
                        "rms_norm_eps": 1e-5, "hidden_act": "silu", "bos_token_id": 0, "eos_token_id": 1,
                        "torch_dtype": "float16"})
    put("generation_config.json", {"temperature": 0.7})
    put("tokenizer.json", {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"a": 0, "b": 1, "[UNK]": 2}, "unk_token": "[UNK]"}})
    put("tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast",
                                  "unk_token": "[UNK]", "eos_token": "b"})
    with open(os.path.join(snap, "model.safetensors"), "wb") as fh:
        header = b"{}"
        fh.write(len(header).to_bytes(8, "little") + header)      # a valid file with no tensors
    return snap


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _answer(port: int, model: str) -> Optional[str]:
    """One completion over loopback; the text, or None while the server is not up."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status != 200:
                return None
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({"model": model, "prompt": "Hello", "max_tokens": 4}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["choices"][0]["text"]
    except Exception:  # noqa: BLE001 -- not up yet
        return None


def inside(args) -> int:
    """The checks themselves; this process is already in the namespace (or told not to be)."""
    failures: list[str] = []
    notes: list[str] = []

    def record(step: Step, *, must_be_zero: bool = True) -> None:
        notes.append(f"  {step.name}: {len(step.attempts)} outbound attempt(s), exit {step.code}, "
                     f"{step.seconds:.1f}s")
        if must_be_zero and step.attempts:
            failures.append(f"{step.name}: {len(step.attempts)} outbound attempt(s):\n    "
                            + "\n    ".join(step.attempts[:20]))

    def expect(step: Step, ok: bool, what: str) -> None:
        if not ok:
            failures.append(f"{step.name}: {what}. Output (last 2000 characters):\n{step.output[-2000:]}")

    if not args.no_netns:
        subprocess.run(["ip", "link", "set", "lo", "up"], check=False, capture_output=True)
        probe = socket.socket()
        probe.settimeout(3)
        try:
            probe.connect((UNROUTED, 9))
            failures.append("the namespace has a route out; the check would not prove an offline host")
        except OSError:
            pass
        finally:
            probe.close()

    build = os.path.abspath(args.build_dir)
    work = tempfile.mkdtemp(prefix="tnd_offline_check_")
    try:
        hub, empty = os.path.join(work, "hub"), os.path.join(work, "empty_hub")
        os.makedirs(empty)
        plant_cache(hub)
        base = {k: v for k, v in os.environ.items()
                if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_ENDPOINT", "HF_HOME",
                             "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                             "all_proxy", "QIX_ARGS")}
        base.update({"PYTHONPATH": os.pathsep.join([os.path.join(REPO, "python"), build]),
                     "PYTHONDONTWRITEBYTECODE": "1", "HOME": work,
                     "QIX_CACHE_DIR": os.path.join(work, "qix_cache")})
        py = sys.executable

        # The control: the counter must see a real attempt, or a zero below proves nothing.
        control = traced("control: a connect and a name lookup, no switch", [
            py, "-c",
            "import socket\n"
            "for f in (lambda: socket.create_connection((%r, 443), timeout=2),\n"
            "          lambda: socket.getaddrinfo('huggingface.co', 443)):\n"
            "    try: f()\n"
            "    except OSError: pass\n" % UNROUTED], base, work, 60)
        record(control, must_be_zero=False)
        if not control.attempts:
            failures.append("control: the counter saw no attempt from a plain connect, so it cannot "
                            "vouch for the zero counts below")

        # 1. tnd-serve: the launcher's own config fetch.
        tnd_serve = os.path.join(build, "tnd-serve")
        if not os.path.isfile(tnd_serve):
            failures.append(f"{tnd_serve} is not built (cmake --build {args.build_dir} --target tnd-serve)")
        else:
            dry = [tnd_serve, "--dry-run", "--assume-node", "b300x4", "--", "--model", "org/absent"]
            launcher_env = dict(base, HF_HUB_CACHE=empty)
            if shutil.which("curl"):
                step = traced("control: tnd-serve, switch off (curl runs)", dry, launcher_env, work, 120)
                record(step, must_be_zero=False)
                if not step.attempts:
                    failures.append("control: tnd-serve with the switch off made no attempt; the "
                                    "counter does not see the launcher's curl")
            for label, extra_argv, extra_env in (
                    ("--offline", ["--offline"], {}),
                    ("HF_HUB_OFFLINE=True", [], {"HF_HUB_OFFLINE": "True"}),
                    ("TRANSFORMERS_OFFLINE=yes", [], {"TRANSFORMERS_OFFLINE": "yes"}),
                    ("HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1", [],
                     {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"})):
                step = traced(f"tnd-serve --dry-run, {label}", dry + extra_argv,
                              dict(launcher_env, **extra_env), work, 120)
                record(step)
                expect(step, "offline = on" in step.output, "did not print 'settings: offline = on'")
                expect(step, "config.json" in step.output and "models--org--absent" in step.output,
                       "did not name the missing config.json")

        # 2. The serving process, model in the cache (or the operator's model on a GPU host).
        port = _free_port()
        model = args.model or REPO_ID
        serve_env = dict(base, HF_HUB_CACHE=hub) if not args.model else dict(base)
        serve = [py, "-m", "tnd.serve", "--model", model, "--port", str(port), "--host", "127.0.0.1"]
        answered: list[str] = []

        def up(_output: str) -> bool:
            text = _answer(port, model)
            if text is not None:
                answered.append(text)
            return text is not None

        if args.expect_answer:
            # The whole launch as an operator runs it: tnd.serve hands off to tnd-serve, which
            # starts the ranks; one completion must come back.
            step = traced("tnd.serve --offline, to the first answer", serve + ["--offline"], serve_env,
                          work, args.serve_timeout, until=up)
            record(step)
            expect(step, bool(answered), "the server did not answer one completion")
        else:
            # No GPU: the launcher refuses the node, so the two halves are counted apart. First the
            # launch as typed (tnd.serve hands off to tnd-serve when it is built). Then the serving
            # process as tnd-serve starts a rank (RANK_ENV), which goes on through the settings, the
            # FlashInfer check, the tokenizer folder and the weight folder until it needs the GPU.
            step = traced("tnd.serve --offline, as typed (the launcher)", serve + ["--offline"],
                          serve_env, work, args.serve_timeout)
            record(step)
            # Zero attempts from a process that died at import would prove nothing: the
            # launcher must have got as far as reading the switch.
            expect(step, "offline" in step.output.lower(),
                   "the launcher printed nothing about the offline switch (did it start?)")
            step = traced("tnd.serve --offline, as a rank, model on disk", serve + ["--offline"],
                          dict(serve_env, **RANK_ENV), work, args.serve_timeout)
            record(step)
            expect(step, "(offline)" in step.output,
                   "did not reach the offline model resolution (is _tnd_server built in --build-dir?)")
            notes.append("    (no GPU answer asked for: the start is counted up to where this host stops it)")

        # 3. The serving process, model not on the machine, in every spelling.
        if not args.model:
            for label, extra_argv, extra_env in (
                    ("--offline", ["--offline"], {}),
                    ("HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1", [],
                     {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}),
                    ("HF_HUB_OFFLINE=True", [], {"HF_HUB_OFFLINE": "True"})):
                step = traced(f"tnd.serve as a rank, model absent, {label}",
                              [py, "-m", "tnd.serve", "--model", "org/absent", "--port", str(port)] + extra_argv,
                              dict(base, HF_HUB_CACHE=empty, **RANK_ENV, **extra_env), work,
                              args.serve_timeout)
                record(step)
                expect(step, step.code not in (0, None), "did not stop with an error")
                expect(step, "models--org--absent" in step.output and "config.json" in step.output,
                       "did not name the missing file")

            # 4. The Python tests, in the same namespace and under the same counter.
            step = traced("pytest tests/test_offline_no_outbound.py tests/test_offline_switch.py", [
                py, "-m", "pytest", "-q", "-rsf", "-p", "no:cacheprovider",
                "tests/test_offline_no_outbound.py", "tests/test_offline_switch.py"],
                dict(base), work, 900)
            record(step)
            expect(step, step.code == 0, "the tests failed")
            expect(step, not re.search(r"\b\d+ skipped\b", step.output), "a test was skipped")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    where = "no network namespace (--no-netns)" if args.no_netns else "a network namespace with no route out"
    print(f"offline check, in {where}:")
    print("\n".join(notes))
    if failures:
        print("\nFAILED:\n" + "\n\n".join(failures), file=sys.stderr)
        return 1
    print("offline check: zero outbound connection attempts with the switch on.")
    return 0


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build-dir", default="build", help="the CMake build folder (tnd-serve, _tnd_server)")
    ap.add_argument("--model", help="serve this model in step 2 instead of the planted one "
                                    "(a local folder, or a repo id already in the hub cache)")
    ap.add_argument("--expect-answer", action="store_true",
                    help="step 2 must answer one completion (needs a GPU)")
    ap.add_argument("--serve-timeout", type=float, default=300.0,
                    help="seconds a tnd.serve start may run before it is stopped")
    ap.add_argument("--no-netns", action="store_true",
                    help="count in the current network namespace (a container started with no network)")
    ap.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if not sys.platform.startswith("linux"):
        print("offline_netns_check: needs Linux (network namespaces and strace)", file=sys.stderr)
        return 2
    for tool in ("strace",) + (() if args.no_netns else ("unshare",)):
        if not shutil.which(tool):
            print(f"offline_netns_check: {tool} is not installed", file=sys.stderr)
            return 2
    if args.inside or args.no_netns:
        return inside(args)
    again = ["unshare", "-n", "--", sys.executable, os.path.abspath(__file__), "--inside", *argv]
    if os.geteuid() != 0:
        again = ["sudo", "-n", "env", f"PATH={os.environ.get('PATH', '')}"] + again
    return subprocess.run(again, cwd=REPO).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
