"""The TP topology warning. The probes are mocked; no GPU is needed."""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd import autoconfig_report as acr  # noqa: E402
from tnd import tp_topology as tpt  # noqa: E402

# `nvidia-smi topo -m` on a node with 2x RTX 5070 Ti (2026-12-19), trimmed: an
# underlined header, then a second `-p2p`-style table whose CNS cells must not be read as links.
_TOPO_SYS = (
    "\t\x1b[4mGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tSYS\t0-31,64-95\t0\t\tN/A\n"
    "GPU1\tSYS\t X \t32-63,96-127\t1\t\tN/A\n"
    "\nLegend:\n\n  X    = Self\n  SYS  = Connection traversing PCIe as well as the SMP interconnect\n"
    " \t\x1b[4mGPU0\tGPU1\t\x1b[0m\n GPU0\tX\tCNS\t\n GPU1\tCNS\tX\t\n"
)


def _log():
    return logging.getLogger("test_tp_topology")


def test_warns_once_when_pair_has_no_p2p(caplog):
    caplog.set_level(logging.WARNING, logger="test_tp_topology")
    rec = tpt.check(2, log=_log(), can_access=lambda a, b: False,
                    topo=tpt.parse_topo_matrix(_TOPO_SYS), env={})
    assert rec is not None and rec["tp_size"] == 2
    assert rec["pairs"] == [{"gpus": [0, 1], "p2p": False, "link": "SYS"}]
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "GPU 0 <-> GPU 1" in msg and "no P2P access" in msg and "SYS" in msg
    assert "host memory" in msg and "batch" in msg


def test_parse_reads_the_first_table_only():
    assert tpt.parse_topo_matrix(_TOPO_SYS) == {(0, 1): "SYS", (1, 0): "SYS"}


def test_silent_when_p2p(caplog):
    caplog.set_level(logging.WARNING, logger="test_tp_topology")
    assert tpt.check(2, log=_log(), can_access=lambda a, b: True,
                     topo={(0, 1): "PHB", (1, 0): "PHB"}, env={}) is None
    assert not caplog.records


def test_silent_when_tp1(caplog):
    caplog.set_level(logging.WARNING, logger="test_tp_topology")
    assert tpt.check(1, log=_log(), can_access=lambda a, b: False, topo={}, env={}) is None
    assert not caplog.records


def test_no_crash_when_probe_unavailable(caplog, monkeypatch):
    caplog.set_level(logging.WARNING, logger="test_tp_topology")
    # The default probes report "missing" whatever host runs the test (a 2-GPU SYS host would warn).
    monkeypatch.setattr(tpt, "_torch_can_access", lambda: None)
    monkeypatch.setattr(tpt, "_nvidia_smi_topo", lambda: {})

    def boom(a, b):
        raise RuntimeError("no CUDA")
    assert tpt.check(2, log=_log(), can_access=boom, topo={}, env={}) is None
    # The default probes, both missing: nothing to say, no raise.
    assert tpt.check(2, log=_log()) is None
    assert not caplog.records


def test_cross_socket_link_maps_visible_ordinals():
    # Visible ordinals 0,1 are physical GPUs 2,3; P2P unknown, topology says SYS.
    topo = {(2, 3): "SYS", (3, 2): "SYS", (0, 1): "NV4"}
    pairs = tpt.slow_pairs(2, can_access=None, topo=topo, env={"CUDA_VISIBLE_DEVICES": "2,3"})
    assert pairs == [{"gpus": [0, 1], "p2p": None, "link": "SYS"}]


def test_resolved_line_carries_the_note():
    rec = tpt.check(2, log=_log(), can_access=lambda a, b: False, topo={}, env={})
    line = acr.resolved_line(object(), {}, [], None, {"tp_topology": rec})
    obj = json.loads(line.split("auto-config: resolved ", 1)[1])
    assert obj["notes"]["tp_topology"]["pairs"][0]["p2p"] is False
    assert "notes" not in json.loads(
        acr.resolved_line(object(), {}, [], None, None).split("resolved ", 1)[1])


def test_cross_socket_with_p2p_names_the_socket_link():
    msg = tpt.warning_text(2, [{"gpus": [0, 1], "p2p": True, "link": "SYS"}])
    assert "P2P on" in msg and "socket interconnect" in msg and "host memory" not in msg
    assert "UNMEASURED" in msg and "slows" not in msg


def test_notes_reach_log_line_and_report_file(tmp_path, caplog):
    rec = {"tp_size": 2, "pairs": [{"gpus": [0, 1], "p2p": False, "link": "SYS"}], "reason": "r"}
    path = tmp_path / "report.json"
    with caplog.at_level(logging.INFO, logger=acr.logger.name):
        acr.log_report(object(), {}, {}, [], None, {"tp_topology": rec}, report_path=str(path))
    line = [r.getMessage() for r in caplog.records if "resolved " in r.getMessage()][0]
    logged = json.loads(line.split("auto-config: resolved ", 1)[1])
    assert logged["notes"]["tp_topology"] == rec
    assert json.loads(path.read_text()) == logged
