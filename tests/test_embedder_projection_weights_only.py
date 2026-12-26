"""`Embedder._attach_pooler` reads the projection file without running it.

The file is read with `weights_only=True`, so a pickle that names any other
object is refused.
Needs transformers (`tnd.embedder` imports it), so this is
not a core test; `tests/test_load_policy_pickle_refused.py` holds the torch-only part.
"""
from __future__ import annotations

import os
import pickle
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

pytest.importorskip("transformers")


class _Boom:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_a_planted_projection_file_is_refused_and_not_run(tmp_path):
    from tnd.embedder import Embedder
    marker = tmp_path / "ran"
    planted = tmp_path / "projection.pt"
    with open(planted, "wb") as fh:
        pickle.dump({"weight": _Boom(str(marker))}, fh)
    me = types.SimpleNamespace(runner=types.SimpleNamespace(
        config=types.SimpleNamespace(hidden_size=4)))
    cfg = types.SimpleNamespace(projection_path=str(planted), embed_dim=2)
    with pytest.raises(pickle.UnpicklingError):
        Embedder._attach_pooler(me, cfg)
    assert not marker.exists()
