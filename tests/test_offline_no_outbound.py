"""With the offline switch on, the engine attempts no outbound connection.

The `net` fixture replaces every way a Python process opens a connection
(`socket.socket.connect` / `connect_ex`, `socket.create_connection`,
`socket.getaddrinfo`) with a recorder that refuses anything but loopback. So no
test here reaches the network, and an attempt is a list entry, not a timeout.

`test_the_probe_sees_a_hub_call_with_the_switch_off` proves the recorder works:
the same call that is silent offline is caught when the switch is off.

Needs huggingface_hub and transformers (the libraries whose calls are gated).
The core-set run does not install them, so this is not a core-set file.
`scripts/offline_netns_check.py` runs this file inside a network namespace with
no route out, where the kernel counts connection attempts too.
The switch itself, without
the two libraries, is tests/test_offline_switch.py in the core set.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

pytest.importorskip("huggingface_hub")
pytest.importorskip("transformers")
from huggingface_hub import constants  # noqa: E402

from tnd import offline  # noqa: E402
import tnd.model_loader as ml  # noqa: E402

REPO = "org/name"
COMMIT = "b" * 40
_LOOPBACK = ("127.0.0.1", "::1", "localhost")


@pytest.fixture
def net(monkeypatch):
    """Every outbound attempt of this process, as ``(how, target)``; each is refused."""
    attempts: list[tuple[str, str]] = []

    def _local(address) -> bool:
        if isinstance(address, (str, bytes)):      # a unix socket path
            return True
        return bool(address) and str(address[0]) in _LOOPBACK

    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def connect(self, address, *a, **k):
        if _local(address):
            return real_connect(self, address, *a, **k)
        attempts.append(("connect", repr(address)))
        raise OSError("outbound connection refused by the test")

    def connect_ex(self, address, *a, **k):
        if _local(address):
            return socket.socket.__dict__["connect_ex"](self, address, *a, **k)
        attempts.append(("connect_ex", repr(address)))
        return 111

    def getaddrinfo(host, *a, **k):
        if host is None or str(host) in _LOOPBACK:
            return real_getaddrinfo(host, *a, **k)
        attempts.append(("getaddrinfo", str(host)))
        raise socket.gaierror("name lookup refused by the test")

    def create_connection(address, *a, **k):
        attempts.append(("create_connection", repr(address)))
        raise OSError("outbound connection refused by the test")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    # No proxy: a proxy on loopback would hide the real target from the recorder.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    return attempts


def _switch(monkeypatch, on: bool) -> None:
    """Put the switch on through `offline.apply` (as `--offline` does), or fully off;
    either way the environment and the libraries' copies are restored after the test."""
    import transformers.utils.hub as thub
    for name in offline.OFFLINE_ENV + ("HF_HUB_DISABLE_TELEMETRY", offline.FLASHINFER_NO_DOWNLOAD_ENV):
        # setenv, not delenv: monkeypatch records an undo only for a name it wrote, and
        # `offline.apply` below writes os.environ itself. An empty value is "off".
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", True)
    if hasattr(thub, "_is_offline_mode"):
        monkeypatch.setattr(thub, "_is_offline_mode", False)
    if on:
        offline.apply(flag=True)


def _cache(tmp_path, monkeypatch, weights=True) -> str:
    """A hub cache holding `REPO`: config, a real tokenizer, generation config, weights."""
    from tokenizers import Tokenizer as RawTokenizer
    from tokenizers.models import WordLevel
    hub = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    storage = hub / "models--org--name"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "main").write_text(COMMIT)
    snap = storage / "snapshots" / COMMIT
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(
        {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "vocab_size": 3}))
    (snap / "generation_config.json").write_text(json.dumps({"temperature": 0.7}))
    RawTokenizer(WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]")).save(
        str(snap / "tokenizer.json"))
    (snap / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "eos_token": "b"}))
    if weights:
        (snap / "model.safetensors").write_bytes(b"\0" * 16)
    return str(snap)


def test_the_probe_sees_a_hub_call_with_the_switch_off(tmp_path, monkeypatch, net):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    _switch(monkeypatch, on=False)
    assert not offline.is_offline()
    with pytest.raises(Exception):
        ml._resolve_model_path("org/absent")
    assert net, "the recorder saw no attempt, so it cannot vouch for the offline tests"


def test_offline_every_fetch_path_reads_the_cache_and_attempts_nothing(
        tmp_path, monkeypatch, net):
    snap = _cache(tmp_path, monkeypatch)
    _switch(monkeypatch, on=True)
    assert offline.is_offline()

    # Weights and the checkpoint folder (model_loader).
    assert ml._resolve_model_path(REPO) == snap
    assert ml._resolve_model_path(REPO, revision=COMMIT) == snap
    # config.json before torch, the config class, the tokenizer, generation defaults (serve.py,
    # model_loader.load_model, tnd.tokenizer, tnd.generation_config).
    import tnd.serve as serve
    from transformers import AutoConfig, PretrainedConfig
    from tnd.tokenizer import Tokenizer
    assert serve._read_config_json(REPO)["model_type"] == "gpt2"
    assert PretrainedConfig.get_config_dict(REPO)[0]["vocab_size"] == 3
    assert AutoConfig.from_pretrained(REPO).model_type == "gpt2"
    assert Tokenizer(REPO).hf_tokenizer.convert_tokens_to_ids("b") == 1
    # The start-up report lists no address.
    rep = serve._loading_report(serve.build_arg_parser().parse_args(["--model", REPO, "--offline"]))
    assert rep["offline"] is True and rep["outbound"] == []
    assert rep["model_files"] == {"json": 4, "safetensors": 1}
    # The tools that ask the hub for a checkpoint size carry no gate of their own: they call
    # huggingface_hub, which obeys the same switch. They give up without an attempt.
    from tnd.harness.sizing import HarnessError, weight_bytes
    with pytest.raises(HarnessError):
        weight_bytes("org/absent", None, None)
    import qix_doctor
    size, _why = qix_doctor.hub_weights_bytes("org/absent")
    assert size is None

    assert net == []


def test_offline_a_missing_file_is_named_at_once_with_no_attempt(tmp_path, monkeypatch, net):
    _switch(monkeypatch, on=True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    start = time.monotonic()
    with pytest.raises(offline.OfflineFileMissing) as err:
        ml._resolve_model_path("org/absent")
    assert time.monotonic() - start < 1.0
    assert "models--org--absent" in str(err.value) and "config.json" in str(err.value)
    assert offline.OFFLINE_FLAG in str(err.value)

    snap = _cache(tmp_path, monkeypatch, weights=False)
    start = time.monotonic()
    with pytest.raises(offline.OfflineFileMissing) as err:
        ml._resolve_model_path(REPO)
    assert time.monotonic() - start < 1.0
    assert os.path.join(snap, "model.safetensors") in str(err.value)
    assert isinstance(err.value, FileNotFoundError)
    assert net == []


def test_the_flag_turns_the_switch_on_after_the_libraries_were_imported(monkeypatch):
    import transformers.utils.hub as thub
    _switch(monkeypatch, on=False)
    assert not offline.is_offline() and constants.HF_HUB_OFFLINE is False
    offline.enable()
    assert offline.is_offline()
    assert all(os.environ[n] == "1" for n in offline.OFFLINE_ENV)   # a child process inherits it
    assert constants.HF_HUB_OFFLINE is True
    if hasattr(thub, "_is_offline_mode"):
        assert thub._is_offline_mode is True
    assert offline.hub_kwargs() == {"local_files_only": True}


def test_the_older_variable_wins_over_a_false_hub_variable_and_the_libraries_follow(
        tmp_path, monkeypatch, net):
    """HF_HUB_OFFLINE=0 with TRANSFORMERS_OFFLINE=1: huggingface_hub alone reads this as
    online (a set HF_HUB_OFFLINE hides the other name) and would call the hub with
    retries. The engine reads it as offline, and `offline.apply` makes the libraries agree."""
    import transformers.utils.hub as thub
    from transformers import AutoConfig
    _switch(monkeypatch, on=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert offline.is_offline() and constants.HF_HUB_OFFLINE is False   # the disagreement
    start = time.monotonic()
    with pytest.raises(offline.OfflineFileMissing):
        ml._resolve_model_path("org/absent")       # the loader's first hub touch applies the switch
    assert constants.HF_HUB_OFFLINE is True
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    if hasattr(thub, "_is_offline_mode"):
        assert thub._is_offline_mode is True
    with pytest.raises(Exception):
        AutoConfig.from_pretrained("org/absent")
    assert time.monotonic() - start < 5.0          # no retry loop
    assert net == []


def test_the_report_lists_the_kernel_install_addresses_only_when_the_install_ran(
        tmp_path, monkeypatch):
    import tnd.serve as serve
    from tnd import flashinfer_toolchain as fi
    args = serve.build_arg_parser().parse_args(["--model", str(tmp_path)])
    _switch(monkeypatch, on=False)
    monkeypatch.setattr(fi, "FETCHED_FROM", [])
    monkeypatch.setattr(fi, "cubin_download_address", lambda env=None: None)
    assert serve._loading_report(args)["outbound"] == []
    monkeypatch.setattr(fi, "FETCHED_FROM", ["https://pypi.org (the package index, for FlashInfer's prebuilt kernels)"])
    assert serve._loading_report(args)["outbound"] == fi.FETCHED_FROM


def test_the_report_never_says_outbound_none_while_flashinfer_can_still_download(
        tmp_path, monkeypatch, caplog):
    """flashinfer-cubin missing: FlashInfer downloads its kernel files at first use. The
    switch stops a FlashInfer that reads FLASHINFER_NO_DOWNLOAD (0.6.8 and later); for an
    older one the report lists the host, offline or not, and warns."""
    import logging
    import tnd.serve as serve
    from tnd import autoconfig_report, flashinfer_toolchain as fi
    args = serve.build_arg_parser().parse_args(["--model", str(tmp_path), "--offline"])
    monkeypatch.setattr(fi, "FETCHED_FROM", [])
    real = fi.importlib.util.find_spec
    monkeypatch.setattr(fi.importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "flashinfer" else
                        None if name == "flashinfer_cubin" else real(name, *a, **k))
    version = {"flashinfer-python": "0.6.7"}
    monkeypatch.setattr(fi, "_dist_version", version.get)

    _switch(monkeypatch, on=True)
    assert os.environ[fi.NO_DOWNLOAD_ENV] == "1"
    with caplog.at_level(logging.WARNING, logger="tnd.serve"):
        rep = serve._loading_report(args)
    assert rep["offline"] is True
    assert len(rep["outbound"]) == 1 and rep["outbound"][0].startswith(fi.CUBIN_REPOSITORY_DEFAULT)
    line = autoconfig_report.loading_line(rep)
    assert "outbound=none" not in line and "edge.urm.nvidia.com" in line
    assert "FlashInfer can still download" in caplog.text
    assert "Install FlashInfer 0.6.8 or later" in caplog.text

    version["flashinfer-python"] = "0.6.18+cu130"      # reads the switch: nothing to list
    rep = serve._loading_report(args)
    assert rep["outbound"] == []
    assert "outbound=none" in autoconfig_report.loading_line(rep)

    monkeypatch.setenv(fi.NO_DOWNLOAD_ENV, "")           # HF_HUB_OFFLINE=1 alone: still listed
    with caplog.at_level(logging.WARNING, logger="tnd.serve"):
        rep = serve._loading_report(args)
    assert rep["offline"] is True and rep["outbound"][0].startswith(fi.CUBIN_REPOSITORY_DEFAULT)
    assert "Pass --offline to stop it" in caplog.text
    caplog.clear()                                       # a FlashInfer that ignores the flag: say so
    version["flashinfer-python"] = "0.6.7"
    with caplog.at_level(logging.WARNING, logger="tnd.serve"):
        serve._loading_report(args)
    assert "Install FlashInfer 0.6.8 or later" in caplog.text and "to stop it" not in caplog.text

    _switch(monkeypatch, on=False)                      # online: FlashInfer may download
    assert not os.environ.get(fi.NO_DOWNLOAD_ENV)
    assert serve._loading_report(args)["outbound"][0].startswith(fi.CUBIN_REPOSITORY_DEFAULT)


def test_either_variable_is_the_switch_and_off_changes_nothing(tmp_path):
    assert offline.is_offline({"HF_HUB_OFFLINE": "1"})
    assert offline.is_offline({"TRANSFORMERS_OFFLINE": "true"})
    assert not offline.is_offline({})
    assert not offline.is_offline({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": ""})
    assert offline.hub_kwargs({}) == {}
    assert offline.outbound_addresses("org/name", {"HF_HUB_OFFLINE": "1"}) == []
    assert offline.outbound_addresses(str(tmp_path), {}) == []           # a local folder
    assert offline.outbound_addresses("org/name", {})[0].startswith("https://huggingface.co ")
    assert offline.outbound_addresses("org/name", {"HF_ENDPOINT": "https://mirror.example/"})[0] \
        .startswith("https://mirror.example ")
    env: dict = {}
    offline.enable(env)
    assert env == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
