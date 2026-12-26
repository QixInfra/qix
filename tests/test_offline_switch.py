"""The offline switch is read one way by every part of the engine, and with it on the
engine's own start-up installs nothing from the network.

Standard library and `tnd` only (no huggingface_hub, no transformers), so this file runs
in the core set. The hub paths themselves are in tests/test_offline_no_outbound.py, and
the kernel-level count of connection attempts is scripts/offline_netns_check.py.
"""
from __future__ import annotations

import logging
import os
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

from tnd import flashinfer_toolchain as fi  # noqa: E402
from tnd import offline  # noqa: E402

_NAMES = offline.OFFLINE_ENV + ("HF_HUB_DISABLE_TELEMETRY", offline.FLASHINFER_NO_DOWNLOAD_ENV)


@pytest.fixture
def clean_env(monkeypatch):
    """The switch off, and whatever `offline.enable` writes undone after the test."""
    for name in _NAMES:
        monkeypatch.setenv(name, "")     # setenv records the undo; "" reads as off
    for module, attr in (("huggingface_hub.constants", "HF_HUB_OFFLINE"),
                         ("huggingface_hub.constants", "HF_HUB_DISABLE_TELEMETRY"),
                         ("transformers.utils.hub", "_is_offline_mode")):
        mod = sys.modules.get(module)
        if mod is not None and hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, getattr(mod, attr))
    return monkeypatch


@pytest.mark.parametrize("value", ["1", "true", "True", "TRUE", "yes", "Yes", "on", "On", "ON", " 1 "])
def test_every_true_spelling_of_either_variable_is_the_switch(value):
    for name in offline.OFFLINE_ENV:
        assert offline.is_offline({name: value}), (name, value)


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "2"])
def test_other_values_leave_the_switch_off(value):
    assert not offline.is_offline({n: value for n in offline.OFFLINE_ENV})


def test_one_true_variable_wins_over_a_false_one():
    # huggingface_hub alone reads this pair as online (its HF_HUB_OFFLINE hides the other name).
    assert offline.is_offline({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"})
    assert offline.is_offline({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "0"})


@pytest.mark.parametrize("env", [
    {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"},
    {"HF_HUB_OFFLINE": "True"},
    {"TRANSFORMERS_OFFLINE": "yes"},
])
def test_apply_rewrites_any_spelling_to_the_one_every_reader_agrees_on(clean_env, env):
    for name, value in env.items():
        clean_env.setenv(name, value)
    # A stand-in for the copy huggingface_hub took at import, when it read the pair as online.
    constants = types.SimpleNamespace(HF_HUB_OFFLINE=False, HF_HUB_DISABLE_TELEMETRY=False)
    clean_env.setitem(sys.modules, "huggingface_hub.constants", constants)
    assert offline.apply() is True
    want = dict.fromkeys(_NAMES, "1") | {offline.FLASHINFER_NO_DOWNLOAD_ENV: ""}   # the flag's alone
    assert {n: os.environ[n] or "" for n in _NAMES} == want
    assert constants.HF_HUB_OFFLINE is True and constants.HF_HUB_DISABLE_TELEMETRY is True


def test_apply_with_the_switch_off_writes_nothing(clean_env):
    before = {n: os.environ.get(n) for n in _NAMES}
    assert offline.apply() is False
    assert {n: os.environ.get(n) for n in _NAMES} == before
    assert offline.apply(flag=True) is True          # --offline
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_serve_main_applies_the_switch_for_the_variable_only_spellings():
    """`tnd.serve.main` normalises whenever the switch is on, not only for --offline."""
    with open(os.path.join(REPO_ROOT, "python", "tnd", "serve.py"), encoding="utf-8") as fh:
        source = fh.read()
    assert "_offline.apply(args.offline)" in source
    assert "_offline.enable()" not in source


# ------------------------------------------------------------- FlashInfer's prebuilt kernels

class _Ran:
    """Stands in for `subprocess.run`: records each command and reports success."""

    def __init__(self):
        self.commands: list[list[str]] = []

    def __call__(self, argv, **_kwargs):
        self.commands.append(list(argv))
        return types.SimpleNamespace(returncode=0)


@pytest.fixture
def needs_kernels(monkeypatch, tmp_path):
    """A host that would install the prebuilt kernels: a GPU, FlashInfer, no nvcc, no jit-cache."""
    monkeypatch.setattr(fi, "fetch_reason", lambda env=None: "no nvcc to compile FlashInfer's kernels")
    monkeypatch.setattr(fi, "gpu_caps", lambda: [(9, 0)])
    monkeypatch.setattr(fi, "torch_cuda_variant", lambda: 128)
    monkeypatch.setattr(fi, "_dist_version",
                        lambda dist: "0.6.17" if dist == "flashinfer-python" else None)
    monkeypatch.setattr(fi, "pip_install", lambda python, **_k: ([], f"{python} -m pip install"))
    monkeypatch.setattr(fi, "FETCHED_FROM", [])
    monkeypatch.setattr(fi.sys, "prefix", str(tmp_path))     # the lock and marker files go here
    return monkeypatch


def test_offline_the_prebuilt_kernel_install_runs_no_command(needs_kernels, caplog):
    for env in ({"HF_HUB_OFFLINE": "1"}, {"TRANSFORMERS_OFFLINE": "True"},
                {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}):
        ran = _Ran()
        with caplog.at_level(logging.WARNING, logger="tnd.flashinfer_toolchain"):
            assert fi.fetch_prebuilt(dict(env), run=ran) is False
        assert ran.commands == [], env
        assert fi.FETCHED_FROM == []
        assert "NOT installed" in caplog.text and offline.OFFLINE_FLAG in caplog.text
        caplog.clear()


def test_online_the_install_runs_and_its_addresses_reach_the_report(needs_kernels):
    """The same host with the switch off: the commands run (so the offline test above
    proves something), and the report can name where they downloaded from."""
    ran = _Ran()
    fi.fetch_prebuilt({}, run=ran)
    flat = [" ".join(c) for c in ran.commands]
    assert any("flashinfer-python==" in c for c in flat), flat
    assert any("flashinfer-jit-cache==" in c and "--find-links" in c for c in flat), flat
    assert len(fi.FETCHED_FROM) == 2
    assert fi.FETCHED_FROM[0].startswith("https://pypi.org ")
    assert fi.FETCHED_FROM[1].startswith("https://flashinfer.ai/whl/cu")


def test_install_sources_follow_the_operators_index():
    cmds = ['py -m pip install "flashinfer-python==0.6.17"',
            'py -m pip install "flashinfer-jit-cache==0.6.17" --no-index --find-links https://x.example/whl/',
            "export FLASHINFER_DISABLE_VERSION_CHECK=1"]
    got = fi._install_sources(cmds, {"PIP_INDEX_URL": "https://mirror.example/simple/"})
    assert [g.split(" ")[0] for g in got] == ["https://mirror.example/simple", "https://x.example/whl"]


def test_offline_no_kernel_install_is_needed_says_nothing(monkeypatch, caplog):
    monkeypatch.setattr(fi, "fetch_reason", lambda env=None: None)
    ran = _Ran()
    with caplog.at_level(logging.WARNING, logger="tnd.flashinfer_toolchain"):
        assert fi.fetch_prebuilt({"HF_HUB_OFFLINE": "1"}, run=ran) is False
    assert ran.commands == [] and caplog.text == ""


def _flashinfer(monkeypatch, *, version, cubin):
    """A host with FlashInfer ``version`` installed (None: not installed) and flashinfer-cubin
    release ``cubin`` (False: not installed)."""
    present = {"flashinfer": version is not None, "flashinfer_cubin": cubin is not False}
    real = fi.importlib.util.find_spec
    monkeypatch.setattr(fi.importlib.util, "find_spec",
                        lambda name, *a, **k: (object() if present[name] else None)
                        if name in present else real(name, *a, **k))
    monkeypatch.setattr(fi, "_dist_version",
                        {"flashinfer-python": version, "flashinfer-cubin": cubin or None}.get)


def test_only_the_flag_sets_flashinfers_own_no_download_variable(clean_env):
    """HF_HUB_OFFLINE=1 alone leaves FlashInfer's download on: Blackwell hosts set it already, and
    DeepSeek-V4's expert kernel raises at every request without the files it downloads."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    assert offline.apply() is True
    assert not os.environ.get(offline.FLASHINFER_NO_DOWNLOAD_ENV)
    assert offline.apply(flag=True) is True
    assert os.environ[offline.FLASHINFER_NO_DOWNLOAD_ENV] == "1"
    assert offline.FLASHINFER_NO_DOWNLOAD_ENV == fi.NO_DOWNLOAD_ENV


def test_flashinfers_kernel_download_host_is_named_when_nothing_stops_it(monkeypatch):
    """Without flashinfer-cubin FlashInfer downloads kernel files at first use. The address
    is reported unless FlashInfer's own switch is set AND this FlashInfer reads it."""
    blocked = {fi.NO_DOWNLOAD_ENV: "1"}
    # No FlashInfer, or the kernel files are installed: nothing to download.
    _flashinfer(monkeypatch, version=None, cubin=False)
    assert fi.cubin_download_address({}) is None
    for cubin in ("0.6.13", None):          # the same release, or one that cannot be read
        _flashinfer(monkeypatch, version="0.6.13+cu128", cubin=cubin)
        assert fi.cubin_download_address({}) is None
    # Another release holds other files (the DEB's CUDA 13 pair): FlashInfer downloads its own.
    _flashinfer(monkeypatch, version="0.6.18", cubin="0.6.13")
    assert "flashinfer-cubin 0.6.13 is another release" in fi.cubin_download_address({})
    assert fi.cubin_download_address(blocked) is None
    # No flashinfer-cubin, switch off: the default host, or the operator's own.
    _flashinfer(monkeypatch, version="0.6.13+cu128", cubin=False)
    assert fi.cubin_download_address({}).startswith(fi.CUBIN_REPOSITORY_DEFAULT + " (")
    assert fi.cubin_download_address({fi.CUBIN_REPOSITORY_ENV: "https://mirror.example/k/"}) \
        .startswith("https://mirror.example/k (")
    # Switch on and a FlashInfer that reads it (0.6.8 and later): no download.
    assert fi.cubin_download_address(blocked) is None
    _flashinfer(monkeypatch, version="0.6.8", cubin=False)
    assert fi.cubin_download_address(blocked) is None
    # Switch on, but an older or unreadable FlashInfer ignores it: still reported.
    for old in ("0.6.7", "0.5.3", "unknown"):
        _flashinfer(monkeypatch, version=old, cubin=False)
        got = fi.cubin_download_address(blocked)
        assert got and fi.NO_DOWNLOAD_ENV in got, old
        assert ("older than" in got) is (old != "unknown"), old   # no claim about a release it cannot read
