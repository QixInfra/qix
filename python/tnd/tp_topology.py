"""Say out loud when a tensor-parallel group's GPUs cannot reach each other directly.

A TP group whose GPUs have no peer-to-peer access (different CPU sockets, `nvidia-smi topo -m`
showing ``SYS``, or a consumer board with P2P off) still runs: NCCL falls back to staging every
all-reduce through host shared memory. Nothing fails, the decode step simply pays a host round trip
per layer, and the cost grows with the batch. A pair with P2P on that still
crosses sockets gets the same warning, but its cost is UNMEASURED. Rank 0 logs one warning naming
the pair and the link, and the start-up report (`tnd.autoconfig_report`) carries the same reason.

Purely diagnostic: the layout is not changed. Every probe degrades to "nothing to say" when torch,
CUDA, or `nvidia-smi` is missing, and nothing here raises.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Callable, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

#: `nvidia-smi topo -m` link names that cross the CPU interconnect between sockets.
_CROSS_SOCKET = frozenset({"SYS"})

#: Terminal escape codes; `nvidia-smi` underlines the header row with them.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _torch_can_access() -> Optional[Callable[[int, int], bool]]:
    """`torch.cuda.can_device_access_peer`, or None without torch or CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.cuda.can_device_access_peer
    except Exception:
        return None


def _physical_ids(n: int, env: Mapping[str, str]) -> Optional[list[int]]:
    """The `nvidia-smi` index of each of the first ``n`` visible ordinals: CUDA_VISIBLE_DEVICES
    when it is a list of integers, the identity when it is unset, else None (UUIDs: no mapping).
    This assumes CUDA ordinals follow the PCI bus order `nvidia-smi` uses
    (`CUDA_DEVICE_ORDER=PCI_BUS_ID`). CUDA's default order, FASTEST_FIRST, matches it on a
    node of one GPU model; on mixed nodes the link may be read from the wrong pair (the P2P
    half is unaffected). The rest of the repo makes the same assumption (kv_host_tier.py)."""
    raw = env.get("CUDA_VISIBLE_DEVICES")
    if raw is None or raw.strip() == "":
        return list(range(n))
    try:
        ids = [int(t) for t in raw.split(",") if t.strip()]
    except ValueError:
        return None
    return ids[:n] if len(ids) >= n else None


def parse_topo_matrix(text: str) -> dict[tuple[int, int], str]:
    """``{(i, j): link}`` for the GPU-to-GPU cells of `nvidia-smi topo -m` output (``i != j``).
    The header's terminal underline codes are stripped. Rows that are not ``GPU<n>`` (NICs) are
    skipped, and reading stops at the first legend; an unreadable table gives {}."""
    out: dict[tuple[int, int], str] = {}
    lines = [_ANSI.sub("", ln) for ln in text.splitlines() if ln.strip()]
    header = None
    for ln in lines:
        toks = ln.split()
        if header is not None and ln.strip().startswith("Legend"):
            break  # the first table only: later ones (`-p2p`) hold status codes, not links
        if header is None:
            if toks and toks[0].startswith("GPU"):
                # isdecimal, not isdigit: "²".isdigit() is True and int("²") raises.
                header = [t for t in toks if t.startswith("GPU") and t[3:].isdecimal()]
            continue
        if not toks or not toks[0].startswith("GPU") or not toks[0][3:].isdecimal():
            continue
        i = int(toks[0][3:])
        for col, cell in zip(header, toks[1:]):
            j = int(col[3:])
            if i != j:
                out[(i, j)] = cell
    return out


def _nvidia_smi_topo() -> dict[tuple[int, int], str]:
    """`parse_topo_matrix` of `nvidia-smi topo -m`, or {} when it is missing or fails."""
    try:
        res = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True,
                             timeout=3, check=False)  # rank 0 only; others wait at NCCL init
    except Exception:
        return {}
    if res.returncode != 0:
        return {}
    return parse_topo_matrix(res.stdout)


def slow_pairs(tp_size: int, *, can_access: Optional[Callable[[int, int], bool]] = None,
               topo: Optional[Mapping[tuple[int, int], str]] = None,
               env: Optional[Mapping[str, str]] = None) -> list[dict]:
    """The pairs of the TP group (visible ordinals ``0..tp_size-1``) that lack P2P access or are
    linked across sockets. Each entry: ``{"gpus": [a, b], "p2p": bool|None, "link": str|None}``.
    A probe that is missing or raises leaves its field None; a pair with neither finding is
    dropped."""
    if tp_size <= 1:
        return []
    env = os.environ if env is None else env
    phys = _physical_ids(tp_size, env)
    out = []
    for a in range(tp_size):
        for b in range(a + 1, tp_size):
            p2p = None
            if can_access is not None:
                try:
                    p2p = bool(can_access(a, b)) and bool(can_access(b, a))
                except Exception:
                    p2p = None
            link = None
            if topo and phys is not None:
                link = topo.get((phys[a], phys[b])) or topo.get((phys[b], phys[a]))
            if p2p is False or (link in _CROSS_SOCKET):
                out.append({"gpus": [a, b], "p2p": p2p, "link": link})
    return out


def warning_text(tp_size: int, pairs: Sequence[dict]) -> str:
    """The one warning line for ``pairs`` (`slow_pairs`), or "" when there are none."""
    if not pairs:
        return ""
    first = pairs[0]
    p2p = {True: "P2P on", False: "no P2P access", None: "P2P unknown"}[first["p2p"]]
    link = first["link"] or "link type unknown"
    more = f" (and {len(pairs) - 1} more pair(s))" if len(pairs) > 1 else ""
    if first["p2p"] is True:
        cost = ("Every all-reduce crosses the CPU socket interconnect. Its cost with P2P on is "
                "UNMEASURED; only the no-P2P case is measured.")
    else:
        cost = ("Every all-reduce goes through host memory (NCCL shared-memory transport), so "
                "decode slows as the batch grows.")
    return (f"tensor parallel TP={tp_size}: GPU {first['gpus'][0]} <-> GPU {first['gpus'][1]} "
            f"has {p2p}, link {link}{more}. {cost} The layout is "
            f"kept; compare TP=1 replicas (one server per GPU) on this node, or serve on GPUs "
            f"`nvidia-smi topo -m` shows on one socket.")


def check(tp_size: int, *, log: Optional[logging.Logger] = None,
          can_access: Optional[Callable[[int, int], bool]] = None,
          topo: Optional[Mapping[tuple[int, int], str]] = None,
          env: Optional[Mapping[str, str]] = None) -> Optional[dict]:
    """Probe the TP group, log one warning when a pair is slow, and return the record for the
    start-up report (``{"tp_size", "pairs", "reason"}``), or None when there is nothing to say.
    ``can_access`` / ``topo`` default to torch and `nvidia-smi`; never raises."""
    try:
        if tp_size <= 1:
            return None
        env = os.environ if env is None else env
        if can_access is None:
            can_access = _torch_can_access()
        if topo is None:
            topo = _nvidia_smi_topo()
        pairs = slow_pairs(tp_size, can_access=can_access, topo=topo, env=env)
        msg = warning_text(tp_size, pairs)
        if not msg:
            return None
        (log or logger).warning("auto-config: %s", msg)
        return {"tp_size": int(tp_size), "pairs": pairs, "reason": msg}
    except Exception as exc:  # a diagnostic must never stop a launch
        (log or logger).debug("tp topology probe skipped: %s: %s", type(exc).__name__, exc)
        return None
