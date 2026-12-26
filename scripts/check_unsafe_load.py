#!/usr/bin/env python3
"""Fail when engine code reads a format that can run code.

A pickle stream runs whatever its author put in it when it is loaded. The open
engine reads safetensors and JSON; this check keeps a new pickle read from
arriving unnoticed. It parses each Python file (no import, no
execution) and reports:

- ``pickle.load`` / ``pickle.loads`` / ``pickle.Unpickler`` (also ``cPickle``,
  ``dill``, ``cloudpickle``), ``joblib.load``, ``marshal.load(s)``,
  ``shelve.open``, and ``from pickle import load``-style imports of them;
- ``torch.load(...)`` (also ``torch.serialization.load``) without the literal
  keyword ``weights_only=True``; ``torch.jit.load`` and ``pandas.read_pickle``;
- ``numpy.load(..., allow_pickle=<anything but False>)``.

Writing a pickle (``pickle.dump``) is not a read and is not reported.

A line that must stay carries ``# unsafe-load: ok -- <reason>``; the reason is
required. Usage::

    python3 scripts/check_unsafe_load.py            # the shipped trees
    python3 scripts/check_unsafe_load.py PATH ...   # these files / folders

Exit status 0 when clean, 1 with one ``path:line: message`` per finding.
Standard library only.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from typing import Iterable, Iterator

#: The trees that ship in the engine, relative to the repo root.
DEFAULT_ROOTS = ("python", "plugins", "integrations")

_PICKLE_MODULES = {"pickle", "cPickle", "_pickle", "dill", "cloudpickle"}
_PICKLE_READS = {"load", "loads", "Unpickler"}
_OTHER_READS = {("joblib", "load"), ("marshal", "load"), ("marshal", "loads"), ("shelve", "open")}
#: torch's pickle reader under both of its names.
_TORCH_LOADS = {"torch.load", "torch.serialization.load"}
#: Readers with no safe mode: a TorchScript archive runs its code, and pandas unpickles.
_ALWAYS_CODE = {"torch.jit.load", "pandas.read_pickle", "pd.read_pickle"}
_ALLOW = re.compile(r"#\s*unsafe-load:\s*ok\s*--\s*\S")


def _dotted(node: ast.AST) -> str:
    """``a.b.c`` for a Name/Attribute chain, else ''."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _is_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_false(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def findings(source: str, path: str = "<string>") -> list[tuple[int, str]]:
    """``(line, message)`` for each unsafe read in ``source``. A file that does
    not parse is one finding: it cannot be shown clean."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [(exc.lineno or 1, f"not parsed ({exc.msg}), so not checked")]
    lines = source.splitlines()
    # Local names bound to a module or function this check watches.
    alias: dict[str, str] = {}
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                alias[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        if not name:
            continue
        head, _, rest = name.partition(".")
        full = (alias.get(head, head) + ("." + rest if rest else ""))
        module, _, func = full.rpartition(".")
        root = module.split(".")[0] if module else ""
        message = None
        if root in _PICKLE_MODULES and func in _PICKLE_READS:
            message = f"{full}() reads a pickle stream, which can run code"
        elif (root, func) in _OTHER_READS:
            message = f"{full}() reads a format that can run code"
        elif full in _TORCH_LOADS:
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if not ("weights_only" in kw and _is_true(kw["weights_only"])):
                message = f"{full}() without weights_only=True can run code from the file"
        elif full in _ALWAYS_CODE:
            message = f"{full}() reads a format that can run code"
        elif full in ("numpy.load", "np.load"):
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if "allow_pickle" in kw and not _is_false(kw["allow_pickle"]):
                message = "numpy.load(allow_pickle=...) can run code from the file"
        if message is None:
            continue
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        if any(_ALLOW.search(lines[i - 1]) for i in range(node.lineno, end + 1) if i <= len(lines)):
            continue
        out.append((node.lineno, message))
    return sorted(set(out))


def python_files(paths: Iterable[str]) -> Iterator[str]:
    for path in paths:
        if os.path.isfile(path):
            yield path
            continue
        for folder, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git", "node_modules"))
            for name in sorted(names):
                if name.endswith(".py"):
                    yield os.path.join(folder, name)


def check(paths: Iterable[str]) -> list[str]:
    """``path:line: message`` for every finding under ``paths``."""
    out = []
    for path in python_files(paths):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                source = fh.read()
        except OSError as exc:
            out.append(f"{path}:1: not read ({exc}), so not checked")
            continue
        out.extend(f"{path}:{line}: {message}" for line, message in findings(source, path))
    return out


def main(argv: list[str]) -> int:
    if argv:
        paths = argv
    else:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        paths = [os.path.join(repo, r) for r in DEFAULT_ROOTS if os.path.isdir(os.path.join(repo, r))]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("check_unsafe_load: no such path: " + ", ".join(missing), file=sys.stderr)
        return 2
    found = check(paths)
    for line in found:
        print(line)
    if found:
        print(f"check_unsafe_load: {len(found)} unsafe read(s). Read safetensors or JSON, pass "
              f"weights_only=True to torch.load, or mark a line that must stay with "
              f"'# unsafe-load: ok -- <reason>'.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
