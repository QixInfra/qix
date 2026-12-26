"""The offline switch: with it on, the engine makes no outbound network call.

One switch, three spellings:

- ``--offline`` on ``tnd-serve`` / ``python -m tnd.serve``;
- ``HF_HUB_OFFLINE=1`` (the Hugging Face variable vLLM and SGLang lean on);
- ``TRANSFORMERS_OFFLINE=1`` (its older spelling).

They differ in one thing. ``--offline`` also stops FlashInfer's own kernel-file
download (`FLASHINFER_NO_DOWNLOAD_ENV`). A variable alone does not: hosts that
only wanted the model hub closed set it already, and on Blackwell FlashInfer
0.6.18 needs files that no ``flashinfer-cubin`` release holds. Without them
DeepSeek-V4's expert kernel raises at every request. The start-up report then
lists the download host under ``outbound``.

Either variable set to a true value (``1``, ``true``, ``yes``, ``on``, in any
letter case) is the switch, whatever the other one says. ``huggingface_hub``
reads the pair differently (a set ``HF_HUB_OFFLINE`` hides
``TRANSFORMERS_OFFLINE``, so ``HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1`` leaves
it online), and older ``transformers`` read only the second. So the engine
never leaves the libraries to their own reading: `apply`, which
``tnd.serve.main`` and the weight loader call, runs `enable` whenever the
switch is on in any spelling.

`enable` writes both variables into the environment as ``1``, so every process
started afterwards inherits the switch in the one form every reader agrees on,
and flips the copy ``huggingface_hub`` and ``transformers`` took at import when
they were imported first. With the switch
on, every fetch path reads the local folder or the Hugging Face cache only; a
file that is absent stops the start with `OfflineFileMissing`, which names the
file. Nothing here retries and nothing here opens a socket.

This is the plain offline mode other engines have, not a security mechanism:
it does not stop a plugin or a library the operator added from calling out.

The switch off changes nothing: `is_offline` is two dictionary reads, and no
call site does extra work. No torch import.
"""
from __future__ import annotations

import os
import sys
from typing import Mapping, MutableMapping, Optional

#: The environment spellings of the switch. `enable` sets every one of them.
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

#: The command-line spelling.
OFFLINE_FLAG = "--offline"

#: The Hugging Face endpoint used when `HF_ENDPOINT` is unset.
DEFAULT_HUB_ENDPOINT = "https://huggingface.co"

#: FlashInfer's own switch (flashinfer/jit/cubin_loader.py `get_artifact`, release 0.6.8 and
#: later): when set, a kernel file that is not on disk raises instead of being downloaded.
#: FlashInfer reads it at each use, so setting it after `import flashinfer` still counts.
#: An older FlashInfer ignores it; `tnd.flashinfer_toolchain.cubin_download_address` then
#: keeps the download host in the start-up report.
FLASHINFER_NO_DOWNLOAD_ENV = "FLASHINFER_NO_DOWNLOAD"

# The values huggingface_hub reads as true (`constants._is_true`).
_TRUE = frozenset({"1", "ON", "YES", "TRUE"})


class OfflineFileMissing(FileNotFoundError):
    """A file the engine needs is not on this machine and the offline switch is on."""


def is_offline(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the offline switch is on in ``env`` (default: the process environment)."""
    env = os.environ if env is None else env
    return any(str(env.get(name, "")).strip().upper() in _TRUE for name in OFFLINE_ENV)


def apply(flag: bool = False) -> bool:
    """Turn the switch on everywhere when it is on anywhere; say whether it is on.

    ``flag`` is ``--offline``. With the flag, or with either variable true, this
    runs `enable`, so the environment and the Hugging Face libraries agree with
    `is_offline` whichever spelling the operator used. Only the flag also sets
    FlashInfer's no-download switch (`FLASHINFER_NO_DOWNLOAD_ENV`); the module
    text says why. With the switch off it is two dictionary reads and writes
    nothing."""
    if not (flag or is_offline()):
        return False
    enable()
    if flag:
        os.environ[FLASHINFER_NO_DOWNLOAD_ENV] = "1"
    return True


def enable(env: Optional[MutableMapping[str, str]] = None) -> None:
    """Turn the switch on for this process and everything it starts.

    Sets every `OFFLINE_ENV` name, turns off the Hugging Face usage ping, and,
    when ``huggingface_hub`` or ``transformers`` is already imported, flips the
    value each copied from the environment at import. Safe to call twice."""
    target = os.environ if env is None else env
    for name in OFFLINE_ENV:
        target[name] = "1"
    target["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if env is not None and env is not os.environ:
        return
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_OFFLINE = True
        constants.HF_HUB_DISABLE_TELEMETRY = True
    hub = sys.modules.get("transformers.utils.hub")
    if hub is not None and hasattr(hub, "_is_offline_mode"):
        hub._is_offline_mode = True


def missing(path: str, what: str) -> OfflineFileMissing:
    """The error for ``path`` (``what`` says which file it is) when the switch is on."""
    return OfflineFileMissing(
        f"{path}: {what} is not on this machine, and the offline switch is on "
        f"({OFFLINE_FLAG}, or {' / '.join(n + '=1' for n in OFFLINE_ENV)}), so it was not "
        f"fetched. Put the file there, or start without the switch on a host that may "
        f"reach the model hub.")


def hub_kwargs(env: Optional[Mapping[str, str]] = None) -> dict:
    """``{"local_files_only": True}`` with the switch on, else ``{}``.

    For the ``huggingface_hub`` / ``transformers`` calls the engine makes itself:
    the call then never builds a request, whatever the library's own copy of the
    switch says."""
    return {"local_files_only": True} if is_offline(env) else {}


def outbound_addresses(model: Optional[str] = None,
                       env: Optional[Mapping[str, str]] = None) -> list[str]:
    """The addresses this process may call out to, for the start-up report.

    Empty with the switch on (FlashInfer's own kernel-file host is reported by
    `tnd.flashinfer_toolchain.cubin_download_address`). Otherwise the model hub (``HF_ENDPOINT``, default
    `DEFAULT_HUB_ENDPOINT`) and the hosts it redirects downloads to, unless
    ``model`` is a local directory, which is read from disk. Addresses the
    operator configured (rank sockets, router back ends, a plugin's own calls)
    are not listed: they are not the engine's choice."""
    env = os.environ if env is None else env
    if is_offline(env):
        return []
    if model and os.path.isdir(model):
        return []
    endpoint = str(env.get("HF_ENDPOINT") or DEFAULT_HUB_ENDPOINT).rstrip("/")
    return [endpoint + " (the model hub, and the download hosts it redirects to)"]
