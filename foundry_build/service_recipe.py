"""Derive the image Dockerfile in a fresh local clone of the verified worker."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from foundry_build.assembly import read_json
from foundry_build.git import AssemblyError, git, oid, resolve
from foundry_build.worker_locks import bounded, digest
from foundry_build.workers import recipe, verify

PATCH = "9163f3a95898ea7eee6d3809315feb1244f99c1fbaf540f70cc491c5bca6de2e"
BEFORE = "bf6360b9821c877304a3adeda744e194bdcfa154b57fd7f83c051f3d16994a56"
AFTER = "96140b38934df57c97fe44b79ae8df86ce64fcc6d9c5a46c668dbb42dfa3652d"
TREE = "1feb20dc37536bd5a83340cf5411a709dece1d0d"
REVISION = "8d793c4d6e36ea081fede07c2f06e66dd8e34a8a"
BRANCH = "build/service-image"
MANIFEST = "sha256:9d999cb66fa610c51a11edb1ade4093717323f9dcc73244670fc13467784b72b"


def _clone(worker: Path, source: Path, parent: str) -> None:
    """Keep the scan branch local to the new copy, with all transfers disabled."""
    git(
        worker,
        "-c",
        "protocol.file.allow=always",
        "clone",
        "--quiet",
        "--no-local",
        "--no-tags",
        "--single-branch",
        ".",
        str(source),
    )
    upstream = "https://github.com/srgangaram-swe/SignalFoundry.git"
    git(source, "remote", "set-url", "origin", upstream)
    git(source, "remote", "set-url", "--push", "origin", "disabled://offline")
    git(source, "config", "protocol.allow", "never")
    if resolve(source, "HEAD") != parent:
        raise AssemblyError("unexpected-service-parent")
    # Trivy omits Branch for a detached checkout. Keep the worker ref fixed.
    git(source, "switch", "--no-track", "--create", BRANCH, parent)


def _snapshot(source: Path, parent: str) -> None:
    """A different tree or build timestamp invalidates the image identity."""
    if git(source, "write-tree").strip() != TREE.encode():
        raise AssemblyError("unexpected-service-tree")
    revision = git(
        source,
        "commit-tree",
        TREE,
        "-p",
        parent,
        "-m",
        "build: bind service account dates to the worker source time",
        worker_object=True,
    )
    if revision.strip() != REVISION.encode():
        raise AssemblyError("unexpected-service-revision")
    ref = f"refs/heads/{BRANCH}"
    git(source, "update-ref", "--no-deref", ref, REVISION, parent)
    if (
        git(source, "symbolic-ref", "HEAD").strip() != ref.encode()
        or resolve(source, "HEAD") != REVISION
        or resolve(source, "HEAD^") != parent
        or resolve(source, "HEAD^{tree}") != TREE
        or git(source, "status", "--porcelain", "--untracked-files=all", "--ignored")
    ):
        raise AssemblyError("service-source-drift")


def build(root: Path, scratch: Path) -> None:
    """Reserve scratch/service-source and produce only the pinned Dockerfile delta.

    Requires trusted private scratch space and a cooperating writer. A failed
    checkout stays there for inspection. Never reuse a path or touch a worker
    ref. The inputs are bounded and Git runs offline with a per-call deadline.
    """
    worker = root / "workers/signalattice"
    record = recipe(root, "signalattice")
    verify(worker, "signalattice", record)
    parent = oid(record["revision"])
    patch = root / "foundry_build/service-calendar.patch"
    if digest(bounded(patch)) != PATCH:
        raise AssemblyError("unexpected-service-patch")
    source = scratch / "service-source"
    if scratch.resolve() != scratch or not scratch.is_dir():
        raise AssemblyError("unsafe-service-scratch")
    try:
        source.mkdir(mode=0o700)
    except OSError as exc:
        raise AssemblyError("service-source-unavailable") from exc
    _clone(worker, source, parent)
    dockerfile = source / "Dockerfile"
    if digest(bounded(dockerfile)) != BEFORE:
        raise AssemblyError("unexpected-service-input")
    git(source, "apply", "--index", "--whitespace=error", str(patch))
    if (
        digest(bounded(dockerfile)) != AFTER
        or git(source, "diff", "--cached", "--name-only", "-z") != b"Dockerfile\0"
    ):
        raise AssemblyError("unexpected-service-output")
    _snapshot(source, parent)


def check_image(summary: Path) -> None:
    """Compare the already verified pair to an independent two-date build.

    The OCI manifest binds the config and the eight ordered layer descriptors.
    Two matching builds on one day alone would miss a shared wall-clock input.
    """
    evidence = read_json(summary, 256 << 10)
    if (
        not isinstance(evidence, dict)
        or evidence.get("result") != "passed"
        or evidence.get("source_revision") != REVISION
    ):
        raise AssemblyError("service-calendar-drift")
    actual = evidence.get("oci_manifest_digest")
    if actual != MANIFEST:
        error = AssemblyError("service-calendar-drift")
        # Show only complete public digests. Never echo arbitrary report text.
        if not isinstance(actual, str) or not re.fullmatch(
            "sha256:[0-9a-f]{64}", actual
        ):
            actual = "missing or invalid"
        error.add_note(f"Expected manifest {MANIFEST}, received {actual}.")
        raise error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build-in", type=Path, metavar="PRIVATE_DIRECTORY")
    actions.add_argument("--check-image", type=Path, metavar="CONTAINER_SUMMARY")
    args = parser.parse_args()
    if args.build_in is not None:
        build(Path(__file__).resolve().parents[1], args.build_in)
    else:
        check_image(args.check_image)


if __name__ == "__main__":
    main()
