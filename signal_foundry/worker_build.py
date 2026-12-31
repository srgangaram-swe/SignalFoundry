"""Check a supported worker's import surface, environment and release identity."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import sys
import sysconfig
import tomllib
from importlib import metadata, util
from pathlib import Path
from typing import Any

from signal_foundry.boundary import FoundryError, decode, private_directory, read_file

MODULES = {"alphaforge": "alphaforge", "signalattice": "src/quant_platform"}
MAX_FILE = 8 << 20


def surface(package: Path, source: str) -> str:
    """Bind Python and native sources plus both Python inputs in stable order.

    The worker tree is a trusted, single-writer local build. Bound traversal
    and bytes and reject symlinked source children or unreadable directories.
    """
    digest = hashlib.sha256()
    files = [package / "pyproject.toml", package / "uv.lock"]
    code = private_directory(package / MODULES[source])
    count = 0
    try:
        pending = [code]
        while pending:
            current = pending.pop()
            with os.scandir(current) as entries:
                for entry in entries:
                    count += 1
                    if count > 2048 or entry.is_symlink():
                        raise FoundryError("worker_tree", "Invalid worker source.", 503)
                    if entry.is_dir():
                        pending.append(Path(entry.path))
                    elif entry.name.endswith((".py", ".so", ".pyd", ".dylib")):
                        files.append(Path(entry.path))
    except OSError as exc:
        raise FoundryError("worker_tree", "Unreadable worker source.", 503) from exc
    if not 3 <= len(files) <= 512:
        raise FoundryError("worker_tree", "Invalid worker file inventory.", 503)
    size = 0
    for path in sorted(files):
        payload = read_file(path, MAX_FILE)
        size += len(payload)
        if size > 64 << 20:
            raise FoundryError("worker_tree", "Worker exceeds its byte limit.", 503)
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(payload).digest())
    return digest.hexdigest()


def identity(root: Path, source: str) -> str:
    """Match the source and lock to a reviewed manifest even without invoking Git."""
    from signal_foundry.worker_pins import MANIFESTS

    if source not in MODULES:
        raise FoundryError("unknown_package", "Unregistered package identity.")
    folder = private_directory(root / "provenance/workers" / source)
    payload = read_file(folder / "manifest.json", 8192)
    release = hashlib.sha256(payload).hexdigest()
    if release != MANIFESTS[source]:
        raise FoundryError("worker_release", "Worker manifest does not match.", 503)
    expected = decode(payload)
    package = private_directory(root / "workers" / source)
    if surface(package, source) != expected["runtime"]:
        raise FoundryError("worker_changed", "Worker source or lock changed.", 503)
    return release


def _name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _markers() -> dict[str, bool]:
    """Truth table for the finite set of expressions in both pinned locks.

    Compare each expression with the packaging implementation in the tests.
    A different lock needs review before introducing another expression.
    """
    system = sys.platform
    return {
        "": True,
        "implementation_name != 'PyPy'": sys.implementation.name != "PyPy",
        "os_name == 'nt'": os.name == "nt",
        "platform_python_implementation != 'PyPy'": (
            platform.python_implementation() != "PyPy"
        ),
        "platform_machine == 'aarch64' or platform_machine == 'x86_64'": (
            platform.machine() in {"aarch64", "x86_64"}
        ),
        "python_full_version < '3.13'": sys.version_info[:2] < (3, 13),
        "python_full_version < '3.15' and sys_platform == 'linux'": (
            sys.version_info[:2] < (3, 15) and system == "linux"
        ),
        "sys_platform == 'emscripten' or sys_platform == 'win32'": (
            system in {"emscripten", "win32"}
        ),
        "sys_platform == 'linux'": system == "linux",
        "sys_platform == 'win32'": system == "win32",
    }


def _satisfied(lock: dict[str, dict[str, Any]], seen: set[str], source: str) -> bool:
    """Check installed roots, the required data extra and nested extras once.

    Only the installer selects optional profiles. Every installed parent must
    have its active children, including any extras requested on those edges.
    Processing each (name, extra) once bounds cycles and shared dependencies.
    """
    if source not in seen:
        return False
    markers = _markers()
    pending = [(name, "") for name in seen]
    if source == "alphaforge":
        pending.append((source, "data"))
    checked: set[tuple[str, str]] = set()
    while pending:
        key = pending.pop()
        if key in checked:
            continue
        checked.add(key)
        name, extra = key
        row = lock[name]
        if extra:
            edges = row.get("optional-dependencies", {}).get(extra)
            if not edges:
                return False
        else:
            edges = row.get("dependencies", [])
        for edge in edges:
            active = markers.get(edge.get("marker", ""))
            if active is None:
                return False
            if active:
                child = _name(edge["name"])
                if child not in seen:
                    return False
                pending.extend((child, group) for group in edge.get("extra", []))
    return True


def _installed(package: Path, source: str) -> bool:
    """Check one version per name without importing or installing the packages."""
    rows = tomllib.loads(read_file(package / "uv.lock", MAX_FILE).decode())["package"]
    locked = {_name(row["name"]): row for row in rows}
    if len(locked) != len(rows):
        return False
    seen: set[str] = set()
    # The editable checkout and the control plane may each have an egg-info.
    # Only installed distributions in this interpreter's own site count.
    paths = sorted({sysconfig.get_path(key) for key in ("purelib", "platlib")})
    for dist in metadata.distributions(path=paths):
        name = _name(dist.name)
        if (
            name in seen
            or len(seen) >= 512
            or name not in locked
            or dist.version != locked[name]["version"]
            or not Path(str(dist.locate_file("")))
            .resolve()
            .is_relative_to(package / ".venv")
        ):
            return False
        seen.add(name)
    return _satisfied(locked, seen, source)


def verify_environment(root: Path, source: str) -> None:
    """Verify the interpreter actually running and locate the module before import."""
    identity(root, source)
    package = root / "workers" / source
    environment = private_directory(package / ".venv")
    module = package / MODULES[source]
    try:
        spec = util.find_spec(module.name)
        if (
            Path.cwd() == package
            and Path(sys.prefix) == environment
            and Path(sys.executable).parent == environment / "bin"
            and sys.flags.isolated
            and spec is not None
            and spec.origin == str(module / "__init__.py")
            and _installed(package, source)
        ):
            return
    except (
        ImportError,
        OSError,
        TypeError,
        AttributeError,
        ValueError,
        KeyError,
    ) as exc:
        raise FoundryError("worker_metadata", "Invalid worker metadata.", 503) from exc
    raise FoundryError(
        "worker_environment", "Rebuild this worker with its locked environment.", 503
    )
