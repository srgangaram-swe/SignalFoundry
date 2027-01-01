"""Build or verify an isolated, pinned worker from the original offline import."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

from foundry_build.assembly import SOURCES, read_json
from foundry_build.context import prepare
from foundry_build.git import AssemblyError, git, oid, resolve
from foundry_build.worker_locks import bounded, delta, digest, inputs
from signal_foundry.boundary import FoundryError
from signal_foundry.worker_build import surface

SERVICE_BASE = "c6985e55aae222d206f5cd321bfe07cff9718b09"
SERVICE_PATCH = "46504e3bff0bc4aa956977130136d7599c5f4eb5042601d9e97e32afe3b7d985"
PATCH = "source.patch"
CHANGES = "dependency-changes.json"


def recipe(root: Path, source: str) -> dict[str, Any]:
    """Check every input before running Git. No path comes from a manifest."""
    from signal_foundry.worker_pins import MANIFESTS

    names = (*inputs(source), PATCH, CHANGES)
    folder = root / "provenance/workers" / source
    if folder.resolve() != folder or (folder / "web").is_symlink():
        raise AssemblyError("unsafe-worker-recipe")
    path = folder / "manifest.json"
    if digest(bounded(path)) != MANIFESTS[source]:
        raise AssemblyError("unexpected-worker-manifest")
    record: dict[str, Any] = read_json(path, 8192)
    original = read_json(root / "provenance/assembly.json")["sources"][source]
    if (
        record["schema"] != 1
        or record["source"] != source
        or record["original"] != original["dev"]
        or record["original_tree"] != original["tree"]
        or record["parent"]
        != (SERVICE_BASE if source == "signalattice" else original["dev"])
        or record["inputs"] != {key: digest(bounded(folder / key)) for key in names}
        or bounded(folder / CHANGES)
        != delta(root / "packages" / source, folder, source)
    ):
        raise AssemblyError("worker-recipe-drift")
    return record


def parent_checkout(root: Path, package: Path, output: Path, source: str) -> str:
    """Copy objects locally without links. Rebuild the audited service parent."""
    git(
        root, "clone", "--quiet", "--local", "--no-hardlinks", str(package), str(output)
    )
    git(output, "config", "protocol.allow", "never")
    git(
        output,
        "remote",
        "set-url",
        "origin",
        f"https://github.com/srgangaram-swe/{SOURCES[source]}.git",
    )
    git(output, "remote", "set-url", "--push", "origin", "disabled://offline")
    if source == "signalattice":
        patch = root / "foundry_build/signalattice-service.patch"
        if digest(bounded(patch)) != SERVICE_PATCH:
            raise AssemblyError("worker-service-patch-drift")
        git(
            output,
            "am",
            "--committer-date-is-author-date",
            "--no-3way",
            str(patch),
            worker_object=True,
        )
        if resolve(output, "HEAD") != SERVICE_BASE:
            raise AssemblyError("worker-service-parent-drift")
    return resolve(output, "HEAD")


def snapshot(folder: Path, parent: str, source: str) -> tuple[str, str]:
    """Create a reproducible local build object. No upstream ref is touched."""
    tree = oid(git(folder, "write-tree").decode().strip())
    revision = oid(
        git(
            folder,
            "commit-tree",
            tree,
            "-p",
            oid(parent),
            "-m",
            f"build: derive the supported {SOURCES[source]} worker",
            worker_object=True,
        )
        .decode()
        .strip()
    )
    git(folder, "update-ref", "HEAD", revision, parent)
    return tree, revision


def verify(folder: Path, source: str, record: dict[str, Any]) -> None:
    """Refuse stale, dirty or foreign output without replacing a single file."""
    if (
        folder.resolve() != folder
        or not (folder / ".git").is_dir()
        or (folder / ".git").is_symlink()
        or resolve(folder, "HEAD") != record["revision"]
        or resolve(folder, "HEAD^{tree}") != record["tree"]
        or resolve(folder, "HEAD^") != record["parent"]
        or git(folder, "status", "--porcelain", "--untracked-files=all")
        or surface(folder, source) != record["runtime"]
    ):
        raise AssemblyError("worker-checkout-drift")


def build(root: Path, source: str) -> Path:
    """Publish atomically under a private reservation, or check an existing worker.

    Assumes a trusted checkout and cooperating writers. A stale destination or
    interrupted reservation needs explicit recovery. Never install or execute
    the source as a side effect of checking it.
    """
    root = root.resolve(strict=True)
    record = recipe(root, source)
    package = prepare(root, source, read_json(root / "provenance/assembly.json"))
    container = root / "workers"
    container.mkdir(mode=0o700, exist_ok=True)
    if container.is_symlink():
        raise AssemblyError("unsafe-worker-root")
    output = container / source
    if output.exists() or output.is_symlink():
        verify(output, source, record)
        return output
    reservation = container / f".{source}.reservation"
    try:
        reservation.mkdir(mode=0o700)
    except OSError as exc:
        raise AssemblyError("worker-reserved") from exc
    try:
        with tempfile.TemporaryDirectory(dir=container, prefix=".build-") as stage:
            worker = Path(stage) / source
            parent = parent_checkout(root, package, worker, source)
            if parent != record["parent"]:
                raise AssemblyError("worker-parent-drift")
            folder = root / "provenance/workers" / source
            git(
                worker,
                "apply",
                "--index",
                "--whitespace=error-all",
                str(folder / PATCH),
            )
            for name in inputs(source):
                target = worker / name
                if target.resolve() != target or not target.is_file():
                    raise AssemblyError("invalid-worker-lock-target")
                target.write_bytes(bounded(folder / name))
            git(worker, "add", "--", *inputs(source))
            snapshot(worker, parent, source)
            verify(worker, source, record)
            if output.exists() or output.is_symlink():
                raise AssemblyError("worker-destination-occupied")
            os.rename(worker, output)
    finally:
        reservation.rmdir()
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=tuple(SOURCES))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        worker = build(root, args.source)
        print(args.source, resolve(worker, "HEAD"), "offline build verified")
    except (OSError, KeyError, TypeError, ValueError, FoundryError) as exc:
        reason = str(exc) if isinstance(exc, AssemblyError) else type(exc).__name__
        parser.exit(2, f"worker build refused ({reason})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
