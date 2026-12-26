"""`scripts/check_unsafe_load.py` fails on a read of a format that can run code.

The check parses Python source and never imports it. These tests pin the three
things it must do: pass on the engine as shipped, fail on a planted
`pickle.loads`, and tell `torch.load(..., weights_only=True)` from the rest.
Standard library only.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "check_unsafe_load.py")

_spec = importlib.util.spec_from_file_location("check_unsafe_load", SCRIPT)
lint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lint)


def _messages(source: str) -> list[str]:
    return [m for _, m in lint.findings(source)]


def test_the_shipped_engine_has_no_unsafe_read():
    roots = [os.path.join(REPO, r) for r in lint.DEFAULT_ROOTS
             if os.path.isdir(os.path.join(REPO, r))]
    assert os.path.join(REPO, "python") in roots
    assert lint.check(roots) == []


def test_a_planted_pickle_loads_fails_the_check(tmp_path):
    planted = tmp_path / "planted.py"
    planted.write_text("import pickle\n\ndef read(blob):\n    return pickle.loads(blob)\n")
    run = subprocess.run([sys.executable, SCRIPT, str(tmp_path)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 1, run.stdout + run.stderr
    assert f"{planted}:4:" in run.stdout and "pickle.loads" in run.stdout
    planted.write_text("import json\n\ndef read(blob):\n    return json.loads(blob)\n")
    run = subprocess.run([sys.executable, SCRIPT, str(tmp_path)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


def test_every_pickle_spelling_is_seen():
    assert _messages("import pickle\npickle.load(f)\n")
    assert _messages("import pickle as p\np.Unpickler(f).load()\n")
    assert _messages("from pickle import loads\nloads(b)\n")
    assert _messages("from pickle import loads as unpack\nunpack(b)\n")
    assert _messages("import dill\ndill.load(f)\n")
    assert _messages("import joblib\njoblib.load(path)\n")
    assert _messages("import marshal\nmarshal.loads(b)\n")
    # A write is not a read, and json is not pickle.
    assert not _messages("import pickle\npickle.dump(obj, f)\n")
    assert not _messages("import json\njson.load(f)\njson.loads(s)\n")


def test_torch_load_needs_the_literal_weights_only_true():
    assert _messages("import torch\ntorch.load(p)\n")
    assert _messages("import torch\ntorch.load(p, map_location='cpu')\n")
    assert _messages("import torch\ntorch.load(p, weights_only=False)\n")
    assert _messages("import torch\ntorch.load(p, weights_only=flag)\n")
    assert _messages("from torch import load\nload(p)\n")
    assert not _messages("import torch\ntorch.load(p, map_location='cpu', weights_only=True)\n")
    assert not _messages("import torch\ntorch.load(\n    p,\n    weights_only=True,\n)\n")


def test_torch_load_under_its_other_names_and_readers_with_no_safe_mode():
    assert _messages("import torch\ntorch.serialization.load(p)\n")
    assert _messages("from torch.serialization import load\nload(p)\n")
    assert not _messages("import torch\ntorch.serialization.load(p, weights_only=True)\n")
    assert _messages("import torch\ntorch.jit.load(p)\n")
    assert _messages("import pandas as pd\npd.read_pickle(p)\n")
    assert _messages("from pandas import read_pickle\nread_pickle(p)\n")


def test_numpy_allow_pickle_and_the_marker():
    assert _messages("import numpy as np\nnp.load(p, allow_pickle=True)\n")
    assert not _messages("import numpy as np\nnp.load(p)\nnp.load(p, allow_pickle=False)\n")
    # A marked line is let through only with a reason.
    assert not _messages("import pickle\npickle.load(f)  # unsafe-load: ok -- our own file\n")
    assert _messages("import pickle\npickle.load(f)  # unsafe-load: ok\n")
    # A file that does not parse cannot be shown clean.
    assert _messages("def broken(:\n")
