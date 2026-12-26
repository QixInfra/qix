"""Which model-file formats the engine reads, and which it refuses unless asked.

A pickle file (``pytorch_model*.bin``, ``*.pt``, ``*.pth``, ``*.ckpt``,
``*.pkl``) can run code when it is loaded. The engine reads safetensors and
plain JSON / text by default and refuses a pickle weight file with
`UnsafeFormatRefused`, which names the file and the flag that allows it:

- ``--allow-pickle-weights`` on ``tnd-serve`` / ``python -m tnd.serve``;
- ``TND_ALLOW_PICKLE_WEIGHTS=1`` for a library caller (``tnd.LLM``,
  ``tnd.Embedder``).

Python files in a model folder run only with ``--trust-remote-code``, which is
off by default and is Hugging Face's own switch. `folder_formats` and
`report` feed the start-up report; `note_read` keeps the name and format of
each weight file a loader opens, and `read_line` logs them after the load. No torch import; nothing here runs unless
a loader reaches a pickle file or the report is written.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

#: The opt-in, as a flag and as a variable.
ALLOW_PICKLE_FLAG = "--allow-pickle-weights"
ALLOW_PICKLE_ENV = "TND_ALLOW_PICKLE_WEIGHTS"

#: File endings that are (or wrap) a pickle stream.
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

_FORMAT_BY_SUFFIX = {
    ".safetensors": "safetensors",
    ".json": "json",
    ".jsonl": "json",
    ".py": "python",
    ".txt": "text",
    ".jinja": "text",
    ".md": "text",
    ".model": "tokenizer-binary",   # sentencepiece protobuf
    ".tiktoken": "text",
}


class UnsafeFormatRefused(RuntimeError):
    """A model file in a format that can run code, read without the opt-in."""


def pickle_allowed(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the operator asked for pickle weight files to be read."""
    env = os.environ if env is None else env
    return str(env.get(ALLOW_PICKLE_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


def file_format(name: str) -> str:
    """The format class of a model-folder file name: ``safetensors``, ``json``,
    ``text``, ``tokenizer-binary``, ``python``, ``pickle`` or ``other``."""
    lower = name.lower()
    if lower.endswith(PICKLE_SUFFIXES):
        return "pickle"
    return _FORMAT_BY_SUFFIX.get(os.path.splitext(lower)[1], "other")


def pickle_files(folder: str) -> list[str]:
    """Sorted paths of the pickle-format files directly in ``folder`` ([] when unreadable)."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if file_format(n) == "pickle" and os.path.isfile(os.path.join(folder, n))]


def has_safetensors(folder: str) -> bool:
    """True when a ``*.safetensors`` file sits directly in ``folder``."""
    try:
        return any(n.lower().endswith(".safetensors") for n in os.listdir(folder))
    except OSError:
        return False


def refuse_pickle(path: str, env: Optional[Mapping[str, str]] = None) -> None:
    """Raise `UnsafeFormatRefused` naming ``path`` unless the opt-in is set."""
    if pickle_allowed(env):
        return
    raise UnsafeFormatRefused(
        f"{path}: this is a pickle file, a format that can run code when it is loaded, "
        f"so it was not read. qix reads safetensors by default. Convert the checkpoint to "
        f"safetensors, or, if you trust the file, pass {ALLOW_PICKLE_FLAG} "
        f"(or set {ALLOW_PICKLE_ENV}=1) to read it.")


#: The weight files this process's loaders opened, in order, as ``(path, format)``. The
#: format is `file_format` of the name, or what the caller passed (the Hugging Face
#: fallback opens the files itself, so it records the folder or repo id and which
#: formats it was allowed to read). Config and tokenizer files are JSON or text read by
#: the Hugging Face libraries and are not recorded here.
_READ: list[tuple[str, str]] = []


def note_read(path: str, fmt: Optional[str] = None) -> None:
    """Record that a loader opened the weight file ``path``. Each path is kept once."""
    entry = (str(path), fmt or file_format(os.path.basename(str(path))))
    if entry not in _READ:
        _READ.append(entry)


def files_read() -> list[dict[str, str]]:
    """The weight files read so far, as ``[{"file": ..., "format": ...}]``."""
    return [{"file": path, "format": fmt} for path, fmt in _READ]


def read_line() -> str:
    """One log line naming the format of every weight file read so far."""
    if not _READ:
        return "loading: no weight file read yet"
    counts: dict[str, int] = {}
    for _path, fmt in _READ:
        counts[fmt] = counts.get(fmt, 0) + 1
    return ("loading: weight files read: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
            + " -- " + ", ".join(f"{os.path.basename(p) or p} ({fmt})" for p, fmt in _READ))


def folder_formats(folder: str) -> dict[str, int]:
    """How many files of each format class sit directly in ``folder``."""
    counts: dict[str, int] = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return counts
    for name in names:
        if os.path.isfile(os.path.join(folder, name)):
            kind = file_format(name)
            counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def report(model_dir: Optional[str], trust_remote_code: bool,
           env: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """The loading part of the start-up report.

    ``model_files`` counts the files in the model folder by format class;
    ``weight_files_read`` lists each weight file a loader in this process has
    opened by the time the report is built, with its format (`note_read`; empty
    in a process that has not loaded weights yet); ``pickle_weights`` and
    ``trust_remote_code`` say whether the two formats that can run code are read
    (``refused`` / ``allowed``, and a bool)."""
    return {
        "model_files": folder_formats(model_dir) if model_dir else {},
        "weight_files_read": files_read(),
        "pickle_weights": "allowed" if pickle_allowed(env) else "refused",
        "trust_remote_code": bool(trust_remote_code),
    }
