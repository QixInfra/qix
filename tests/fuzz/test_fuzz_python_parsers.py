"""Fuzz smoke test for the Python parsers that read bytes from outside the process.

The C++ parsers have libFuzzer targets beside this file (``fuzz_*.cpp``). These are the Python ones
that import without torch:

* the safetensors header reader that sizes the KV pool (``tnd.serve._checkpoint_weight_bytes``)
* ``generation_config.json`` (``tnd.generation_config``)
* the sampling profile registry, a YAML file an operator edits (``tnd.sampling_profiles``)
* the output of ``nvidia-smi topo -m`` (``tnd.tp_topology.parse_topo_matrix``)
* ``QIX_ARGS`` and the ``QIX_*`` variables (``tnd.qix_settings.resolve``)

Python cannot corrupt memory, so the rule is each parser's own contract: it returns, or it raises
the one error type it documents. Any other exception (a KeyError or TypeError from a shape the
parser did not expect) fails the test and prints the input as a Python literal.

The mutator is the standard library's ``random`` with a fixed seed: no new dependency, and a
failure reproduces. ``TND_FUZZ_RUNS`` sets the inputs per parser (default 1500, a few seconds).

    python3 -m pytest tests/fuzz/test_fuzz_python_parsers.py -q
"""
from __future__ import annotations

import json
import os
import random
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

RUNS = int(os.environ.get("TND_FUZZ_RUNS", "1500"))
SEED = int(os.environ.get("TND_FUZZ_SEED", "1"))

_TOKENS = [b"{", b"}", b"[", b"]", b'"', b"\\", b"null", b"true", b"-1", b"0", b"1e999", b"NaN",
           b"9223372036854775808", b"\xff", b"\xed\xa0\x80", b"\x00", b":", b",", b"\n", b"- ", b"&a", b"*a",
           b"!!python/object/apply:os.system", b"GPU0", b"GPU1", b"Legend", b"\x1b[4m", b"'", b" ",
           b'"data_offsets"', b'"dtype"', b'"shape"', b'"__metadata__"', b".experts.0.", b"_scale_inv"]


def _mutate(rng: random.Random, data: bytes, corpus: list[bytes], max_len: int = 4096) -> bytes:
    b = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        op = rng.randrange(8)
        if op == 0 and b:
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif op == 1 and b:
            b[rng.randrange(len(b))] = rng.randrange(256)
        elif op == 2 and b:
            at = rng.randrange(len(b))
            del b[at:at + rng.randint(1, 32)]
        elif op == 3:
            at = rng.randint(0, len(b))
            b[at:at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        elif op == 4:
            other = rng.choice(corpus)
            b = b[:rng.randint(0, len(b))] + bytearray(other[rng.randint(0, len(other)):])
        elif op in (5, 6):
            at = rng.randint(0, len(b))
            b[at:at] = rng.choice(_TOKENS)
        elif b:
            at = rng.randrange(len(b))
            b[at:at] = bytes(b[at:at + rng.randint(1, 4)]) * rng.randint(1, 400)
    return bytes(b[:max_len])


def _fuzz(seeds: list[bytes], run_one, allowed: tuple = ()) -> None:
    """Run every seed, then RUNS mutated inputs. ``run_one`` raising outside ``allowed`` fails."""
    rng = random.Random(SEED)
    cur = b""
    for i in range(len(seeds) + RUNS):
        if i < len(seeds):
            cur = seeds[i]
        else:
            base = cur if (cur and rng.randrange(4) == 0) else rng.choice(seeds)
            cur = _mutate(rng, base, seeds)
        try:
            run_one(cur)
        except allowed:
            pass
        except Exception as exc:  # noqa: BLE001 -- the finding
            pytest.fail(f"input {i} (seed {SEED}) raised {type(exc).__name__}: {exc}\ninput = {cur!r}")


def _safetensors(header: dict, data: bytes = b"\0" * 16) -> bytes:
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


_SAFETENSORS_SEEDS = [
    _safetensors({"__metadata__": {"format": "pt"},
                  "model.layers.0.w": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}}),
    _safetensors({"model.layers.0.mlp.experts.3.w": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]},
                  "model.layers.0.mlp.experts.3.w_scale_inv": {"dtype": "F32", "shape": [1], "data_offsets": [16, 20]},
                  "mtp.0.w": {"dtype": "F16", "shape": [1], "data_offsets": [20, 22]}}),
    _safetensors({}),
    struct.pack("<Q", 2 ** 64 - 1) + b"{}",       # a header length past the end of the file
    struct.pack("<Q", 2) + b"[]",                 # a header that is not an object
    _safetensors({"w": {"dtype": "F32"}}),        # a tensor with no data_offsets
    _safetensors({"w": {"dtype": "F32", "shape": [1], "data_offsets": ["a", None]}}),
    _safetensors({"w": 7}),
    b"",
]


def test_fuzz_safetensors_header(tmp_path, monkeypatch):
    """`_checkpoint_weight_bytes` reads only the headers and is "an estimate, never a reason to stop
    serving": it returns an int or None for any file."""
    from tnd import serve

    monkeypatch.delenv("TND_V4_MTP", raising=False)
    shard = tmp_path / "model-00001-of-00001.safetensors"

    def run_one(data: bytes) -> None:
        shard.write_bytes(data)
        for ep in (1, 0, 8):
            got = serve._checkpoint_weight_bytes(str(tmp_path), None, ep_size=ep, drop_prefixes=("model.visual.",))
            assert got is None or isinstance(got, int), got

    _fuzz(_SAFETENSORS_SEEDS, run_one)


_GENERATION_CONFIG_SEEDS = [
    b'{"do_sample": true, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05, '
    b'"eos_token_id": [151645, 151643], "pad_token_id": 151643}',
    b'{"eos_token_id": 2}',
    b'{"eos_token_id": [true, -1, 1.5, "2", null, [3], 4]}',
    b'{"temperature": "hot", "top_k": -5, "top_p": 1e999}',
    b"[]",
    b"",
    b'{"eos_token_id": 99999999999999999999999999}',
]


def test_fuzz_generation_config(tmp_path):
    """Both readers say "never raises". The ids that come back are non-negative ints."""
    from tnd import generation_config as gc

    path = tmp_path / gc.GENERATION_CONFIG_FILENAME

    def run_one(data: bytes) -> None:
        path.write_bytes(data)
        ids = gc.read_checkpoint_eos_ids(str(tmp_path))
        assert isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), ids
        got = gc.read_checkpoint_sampling_defaults(str(tmp_path))
        assert isinstance(got, gc.SamplingDefaults), got

    _fuzz(_GENERATION_CONFIG_SEEDS, run_one)


def test_fuzz_sampling_profile_registry(tmp_path):
    """The registry is YAML an operator edits. A bad file raises RegistryError and nothing else, and
    the loader uses safe_load, so a `!!python/object` tag never builds an object."""
    pytest.importorskip("yaml")
    from tnd import sampling_profiles as sp

    with open(sp.registry_path(), "rb") as f:
        shipped = f.read()
    seeds = [shipped, shipped[:600], b"models: []\n", b"- a\n- b\n", b"{}", b"",
             b"a: &a [*a]\n", b"x: !!python/object/apply:os.system ['true']\n", b"\xff\xfe"]
    path = tmp_path / "registry.yaml"

    def run_one(data: bytes) -> None:
        path.write_bytes(data)
        reg = sp.load_registry(str(path))
        sp.selectable(reg)

    _fuzz(seeds, run_one, allowed=(sp.RegistryError,))


_TOPO_SEEDS = [
    b"\tGPU0\tGPU1\tNIC0\tCPU Affinity\nGPU0\t X \tNV18\tNODE\t0-31\nGPU1\tNV18\t X \tSYS\t0-31\n"
    b"NIC0\tNODE\tSYS\t X \n\nLegend:\n\n  X    = Self\n",
    b"\x1b[4m\tGPU0\tGPU1\x1b[0m\nGPU0\t X \tPHB\nGPU1\tPHB\t X \n",
    b"GPU\nGPU0\n",
    b"",
    "\tGPU\u00b2\tGPU1\nGPU\u00b2\tX\n".encode(),   # a digit that is not ASCII
]


def test_fuzz_nvidia_smi_topology():
    """`nvidia-smi topo -m` output: "an unreadable table gives {}", so no input raises."""
    from tnd import tp_topology

    def run_one(data: bytes) -> None:
        got = tp_topology.parse_topo_matrix(data.decode("utf-8", errors="replace"))
        assert isinstance(got, dict)

    _fuzz(_TOPO_SEEDS, run_one)


_QIX_SEEDS = [b"--port 8001 --host 0.0.0.0", b"--model 'a b' --cache-dir /x", b'--port "80', b"--port", b"",
              b"--cache-dir=/tmp/q --max-num-seqs 4 --port 99999"]


def test_fuzz_qix_settings():
    """QIX_ARGS and the QIX_* variables: a value that cannot be used comes back as `error`."""
    from tnd import qix_settings

    def run_one(data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        for env in ({"QIX_ARGS": text}, {"QIX_PORT": text, "QIX_MODEL": text, "QIX_HOST": text,
                                         "QIX_CACHE_DIR": text, "HOME": "/home/u"}):
            r = qix_settings.resolve(["--model", "m"], env)
            assert isinstance(r.error, (str, type(None)))
            qix_settings.lines(r, env)
        qix_settings.resolve(text.split(), {})

    _fuzz(_QIX_SEEDS, run_one)
