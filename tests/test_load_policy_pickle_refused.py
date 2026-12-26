"""A model file that would run code on load is not executed by default.

Each test plants a pickle whose load would create a marker file. The default
path must refuse it, name the file and the flag, and leave no marker. Needs
torch only (CPU); the loader refuses before it imports transformers.
"""
from __future__ import annotations

import os
import pickle
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

from tnd import load_policy  # noqa: E402


class _Boom:
    """Pickles to a call that creates ``marker`` when the stream is loaded."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _plant(path, marker) -> None:
    with open(path, "wb") as fh:
        pickle.dump({"weight": _Boom(str(marker))}, fh)


def test_the_planted_file_does_run_code_when_unpickled(tmp_path):
    # The probe itself: without this, "no marker" below would prove nothing.
    marker = tmp_path / "ran"
    _plant(tmp_path / "pytorch_model.bin", marker)
    with open(tmp_path / "pytorch_model.bin", "rb") as fh:
        pickle.load(fh)  # unsafe-load: ok -- the test's own planted file
    assert marker.exists()


def test_bin_fallback_is_refused_by_name_and_nothing_runs(tmp_path, monkeypatch):
    import tnd.model_loader as ml
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    marker = tmp_path / "ran"
    (tmp_path / "config.json").write_text("{}")
    planted = tmp_path / "pytorch_model.bin"
    _plant(planted, marker)
    with pytest.raises(load_policy.UnsafeFormatRefused) as err:
        # The fallback `_load_weights` takes for a folder with no safetensors.
        ml._load_via_hf(None, str(tmp_path), None, "cpu", False, None, model_path=str(tmp_path))
    text = str(err.value)
    assert str(planted) in text
    assert load_policy.ALLOW_PICKLE_FLAG in text and load_policy.ALLOW_PICKLE_ENV in text
    assert not marker.exists()


def test_the_opt_in_lets_the_fallback_go_on(tmp_path, monkeypatch):
    import tnd.model_loader as ml
    _plant(tmp_path / "pytorch_model.bin", tmp_path / "ran")
    reached = []
    monkeypatch.setattr(ml, "_gpt_oss_mxfp4_residency",
                        lambda *a, **k: reached.append("past the refusal") or (_ for _ in ()).throw(
                            RuntimeError("stop here")))
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoModelForCausalLM=object))
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "")   # so the loader's own write is undone
    with pytest.raises(RuntimeError, match="stop here"):
        ml._load_via_hf(None, str(tmp_path), None, "cpu", False, None, model_path=str(tmp_path))
    assert reached == ["past the refusal"]
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV)
    with pytest.raises(load_policy.UnsafeFormatRefused):
        ml._load_via_hf(None, str(tmp_path), None, "cpu", False, None, model_path=str(tmp_path))
    assert reached == ["past the refusal"]


def test_a_stray_pickle_beside_safetensors_does_not_refuse_the_folder(tmp_path, monkeypatch):
    """Safetensors under a name the loader does not probe, plus `training_args.bin`: the
    fallback goes on with `use_safetensors=True`, which keeps the pickle file unread."""
    import tnd.model_loader as ml
    marker = tmp_path / "ran"
    _plant(tmp_path / "training_args.bin", marker)
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 16)
    seen = {}

    class _Auto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

    monkeypatch.setattr(ml, "_gpt_oss_mxfp4_residency", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForCausalLM=_Auto))
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "")   # so the loader's own write is undone
    with pytest.raises(RuntimeError, match="stop here"):
        ml._load_via_hf(None, str(tmp_path), None, "cpu", False, None, model_path=str(tmp_path))
    assert seen["use_safetensors"] is True
    assert not marker.exists()
    assert load_policy.has_safetensors(str(tmp_path))
    assert not load_policy.has_safetensors(str(tmp_path / "absent"))


def test_weights_only_refuses_the_planted_file_without_running_it(tmp_path):
    # What `Embedder._attach_pooler` now passes for the projection file
    # (tests/test_embedder_projection_weights_only.py drives the method itself).
    import torch
    marker = tmp_path / "ran"
    planted = tmp_path / "projection.pt"
    _plant(planted, marker)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(planted, map_location="cpu", weights_only=True)
    assert not marker.exists()
    good = tmp_path / "good.pt"
    torch.save({"weight": torch.zeros(2, 4)}, good)
    state = torch.load(good, map_location="cpu", weights_only=True)
    assert tuple(state["weight"].shape) == (2, 4)


def test_formats_and_the_report(tmp_path, monkeypatch):
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    for name in ("config.json", "tokenizer.json", "model.safetensors", "pytorch_model.bin",
                 "modeling_x.py", "chat_template.jinja", "README"):
        (tmp_path / name).write_text("x")
    assert load_policy.file_format("model-00001-of-00002.safetensors") == "safetensors"
    assert load_policy.file_format("weights.PT") == "pickle"
    assert load_policy.pickle_files(str(tmp_path)) == [str(tmp_path / "pytorch_model.bin")]
    rep = load_policy.report(str(tmp_path), trust_remote_code=False)
    monkeypatch.setattr(load_policy, "_READ", [])
    rep = load_policy.report(str(tmp_path), trust_remote_code=False)
    assert rep == {
        "model_files": {"json": 2, "other": 1, "pickle": 1, "python": 1, "safetensors": 1, "text": 1},
        "weight_files_read": [],
        "pickle_weights": "refused",
        "trust_remote_code": False,
    }
    assert load_policy.report(None, True, {load_policy.ALLOW_PICKLE_ENV: "1"}) == {
        "model_files": {}, "weight_files_read": [], "pickle_weights": "allowed",
        "trust_remote_code": True}


def test_each_weight_file_the_loader_opens_is_recorded_with_its_format(tmp_path, monkeypatch, caplog):
    """The report names the files that were read, not just what sits in the folder: a
    single-file load records that file; an unread pickle beside it is not listed."""
    import logging
    import torch
    import tnd.model_loader as ml
    monkeypatch.setattr(load_policy, "_READ", [])
    assert load_policy.read_line() == "loading: no weight file read yet"
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"\0" * 16)
    # The core set installs torch only, so the safetensors reader is a stand-in here: the
    # test is about which file the loader opens, not about the file's bytes.
    opened = []
    reader = types.SimpleNamespace(
        load_file=lambda path, device="cpu": opened.append(str(path)) or {"weight": torch.ones(2, 3)})
    monkeypatch.setitem(sys.modules, "safetensors", types.SimpleNamespace(torch=reader))
    monkeypatch.setitem(sys.modules, "safetensors.torch", reader)
    _plant(tmp_path / "training_args.bin", tmp_path / "ran")
    (tmp_path / "config.json").write_text("{}")
    model = torch.nn.Linear(3, 2, bias=False)
    with caplog.at_level(logging.INFO, logger=ml.logger.name):
        ml._load_weights(model, str(tmp_path), torch.float32, "cpu", False, None)
    assert load_policy.files_read() == [{"file": str(weights), "format": "safetensors"}]
    assert opened == [str(weights)]
    assert "loading: weight files read: 1 safetensors -- model.safetensors (safetensors)" in caplog.text
    assert not (tmp_path / "ran").exists()
    ml._load_weights(model, str(tmp_path), torch.float32, "cpu", False, None)   # kept once
    rep = load_policy.report(str(tmp_path), trust_remote_code=False)
    assert rep["weight_files_read"] == [{"file": str(weights), "format": "safetensors"}]
    assert rep["model_files"] == {"json": 1, "pickle": 1, "safetensors": 1}
    load_policy.note_read("org/name", "safetensors, read by Hugging Face")
    assert "1 safetensors, 1 safetensors, read by Hugging Face" in load_policy.read_line()


@pytest.mark.parametrize("message, refused", [
    # transformers' two "no safetensors" wordings (modeling_utils.py): a folder, a hub repo.
    ("Error no file named model.safetensors found in directory /models/x.", True),
    ("org/name does not appear to have a file named model.safetensors or it was not possible "
     "to load it.", True),
    # Other OSErrors from the same call keep their own text.
    ("You are trying to access a gated repo.\nMake sure to have access to it at "
     "https://huggingface.co/org/name.\n401 Client Error. Cannot access gated repo for url "
     "https://huggingface.co/org/name/resolve/main/model.safetensors.", False),
    ("We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find "
     "them in the cached files.", False),
    ("org/name is not a local folder and is not a valid model identifier", False),
])
def test_only_a_missing_safetensors_file_becomes_the_pickle_refusal(monkeypatch, message, refused):
    """A hub repo id through the fallback: a gated repo or a failed connection must reach the
    operator as itself, not as 'no safetensors weights were found'."""
    import tnd.model_loader as ml

    class _Auto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            assert kwargs["use_safetensors"] is True
            # Else transformers would load a copy that safetensors-convert.hf.space made of the .bin.
            assert os.environ.get("DISABLE_SAFETENSORS_CONVERSION") == "1"
            raise OSError(message)

    monkeypatch.setattr(ml, "_gpt_oss_mxfp4_residency", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForCausalLM=_Auto))
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "")   # so the loader's own write is undone
    assert ml._is_no_safetensors_error(OSError(message)) is refused
    with pytest.raises((OSError, load_policy.UnsafeFormatRefused)) as err:
        ml._load_via_hf(None, "org/name", None, "cpu", False, None)
    assert isinstance(err.value, load_policy.UnsafeFormatRefused) is refused
    if refused:
        assert load_policy.ALLOW_PICKLE_FLAG in str(err.value) and message in str(err.value)
    else:
        assert str(err.value) == message
