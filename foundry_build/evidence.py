"""Reproducible assembly counts from verified Git identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from foundry_build.assembly import canonical, read_json, verify
from foundry_build.git import AssemblyError, git


def measurements(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify before measuring; count identities, never infer runtime correctness."""
    verified = verify(root, manifest)
    for source, result in verified.items():
        files = git(root, "ls-tree", "-rz", manifest["sources"][source]["tree"])
        result["tracked_files"] = len([entry for entry in files.split(b"\0") if entry])
    return {
        "schema_version": 1,
        "scope": "Git preservation counts; not performance or trading evidence",
        "manifest_sha256": hashlib.sha256(canonical(manifest)).hexdigest(),
        "sources": verified,
        "runtime_parity": "reported separately by source tests and CI",
        "source_container_limitation": "srgangaram-swe/Signalattice#67 remains open",
    }


def publish(report: dict[str, Any], destination: Path) -> None:
    """Publish a new directory atomically; never overwrite reviewed evidence."""
    destination = destination.parent.resolve() / destination.name
    if destination.exists() or destination.is_symlink():
        raise AssemblyError("evidence-already-exists")
    reservation = destination.with_name(f".{destination.name}.reservation")
    try:
        reservation.mkdir()
    except OSError as exc:
        raise AssemblyError("evidence-unavailable") from exc
    stage = None
    try:
        stage = Path(
            tempfile.mkdtemp(prefix=".assembly-evidence-", dir=destination.parent)
        )
        (stage / "summary.json").write_bytes(canonical(report))
        hashes = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(stage.iterdir())
        }
        (stage / "manifest.json").write_bytes(canonical(hashes))
        if destination.exists() or destination.is_symlink():
            raise AssemblyError("evidence-destination-race")
        os.rename(stage, destination)
        stage = None
    except OSError as exc:
        raise AssemblyError("evidence-publication-failed") from exc
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        reservation.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        report = measurements(root, read_json(root / "provenance/assembly.json"))
        publish(report, args.output)
    except (AssemblyError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"assembly evidence refused ({type(exc).__name__})\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
