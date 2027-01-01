"""Inventory complete dependency records before and after each supported build."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from typing import Any

from foundry_build.assembly import SOURCES, canonical, read_json
from foundry_build.git import AssemblyError

RETIRED = frozenset(
    {"lightgbm", "catboost", "streamlit", "pillow", "seaborn", "matplotlib", "plotly"}
)
PYTHON = ("pyproject.toml", "uv.lock")
CONSOLE = ("web/package.json", "web/package-lock.json")
Graph = dict[str, list[dict[str, Any]]]


def inputs(source: str) -> tuple[str, ...]:
    """Dependency review must see full manifests and locks in their native formats."""
    if source not in SOURCES:
        raise AssemblyError("unknown-source")
    return PYTHON + (CONSOLE if source == "signalattice" else ())


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def bounded(path: Path) -> bytes:
    """Read a bounded build input from a trusted parent. Reject final symlinks."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8 << 20:
        raise AssemblyError("invalid-worker-input")
    return path.read_bytes()


def _check_distribution(row: dict[str, Any], name: str) -> None:
    if row["source"] == {"editable": "."} and row["name"] == name:
        return
    files = list(row.get("wheels", []))
    if "sdist" in row:
        files.append(row["sdist"])
    if (
        row["name"].casefold() in RETIRED
        or not files
        or row["source"] != {"registry": "https://pypi.org/simple"}
        or any(
            not f["url"].startswith("https://files.pythonhosted.org/packages/")
            or not re.fullmatch("sha256:[0-9a-f]{64}", f["hash"])
            for f in files
        )
    ):
        raise AssemblyError("unexpected-worker-distribution")


def _graph(directory: Path, source: str, *, active: bool) -> Graph:
    graph: Graph = {}
    lock = tomllib.loads(bounded(directory / "uv.lock").decode())
    for row in lock.pop("package"):
        if active:
            _check_distribution(row, source)
        graph.setdefault("python/" + row["name"], []).append(row)
    graph["metadata/python"] = [lock]
    if source == "signalattice":
        node = read_json(directory / "web/package-lock.json", 8 << 20)
        for path, package in node.pop("packages").items():
            if (
                active
                and path
                and (
                    not package.get("resolved", "").startswith(
                        "https://registry.npmjs.org/"
                    )
                    or not re.fullmatch(
                        "sha512-[A-Za-z0-9+/]{86}==", package.get("integrity", "")
                    )
                )
            ):
                raise AssemblyError("unexpected-console-distribution")
            graph["npm/" + (path or ".")] = [package]
        graph["metadata/npm"] = [node]
    return graph


def _summary(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    return {
        "versions": [str(row.get("version", "")) for row in records],
        "sha256": digest(canonical(records)),
    }


def delta(original: Path, candidate: Path, source: str) -> bytes:
    """Bind every change, including same-version edges, markers and wheel hashes.

    The full records live in the two visible lock files. Keep every fork of a
    name, including platform-specific variants. The comparison requires no index.
    """
    before = _graph(original, source, active=False)
    after = _graph(candidate, source, active=True)
    changes = {}
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key, []), after.get(key, [])
        if old != new:
            changes[key] = {"before": _summary(old), "after": _summary(new)}
    return canonical(changes)
