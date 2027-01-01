"""Measure bounded local workers and publish the observations with a digest.

Only synthetic, redistributable aggregates enter this harness. Timing samples
vary by run. Repackaging a saved report preserves its measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil

from signal_foundry.boundary import (
    MAX_EVIDENCE_BYTES,
    FoundryError,
    decode,
    encode,
    read_file,
)
from signal_foundry.contracts import ResearchEvidence, ResearchRequest
from signal_foundry.runner import Runner


def measure(operation: str, phase: str, action: Callable[[], Any]) -> dict[str, Any]:
    """Measure wall latency and sampled parent/descendant RSS at 20 ms cadence."""
    stop = threading.Event()
    samples: list[int] = []
    failures: list[psutil.Error | OSError] = []
    parent = psutil.Process()

    def snapshot() -> int:
        resident = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                resident += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return resident

    # Establish the baseline before invoking even a zero-duration action. Thread
    # scheduling must not decide whether an admission rejection has RSS evidence.
    samples.append(snapshot())

    def sample() -> None:
        try:
            while not stop.wait(0.02):
                samples.append(snapshot())
        except (psutil.Error, OSError) as exc:
            failures.append(exc)

    sampler = threading.Thread(target=sample, name="evidence-rss")
    sampler.start()
    start = time.perf_counter()
    status = "completed"
    try:
        action()
    except FoundryError as exc:
        if exc.code != "workers_busy":
            raise
        status = "capacity_rejected"
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        sampler.join(timeout=2)
    if sampler.is_alive() or not samples:
        raise RuntimeError("resource sampler failed to terminate or record evidence")
    if failures:
        raise RuntimeError(
            "resource sampler could not read process evidence"
        ) from failures[0]
    return {
        "operation": operation,
        "phase": phase,
        "status": status,
        "wall_seconds": elapsed,
        "peak_tree_rss_mib": max(samples) / 2**20,
        "rss_samples": len(samples),
    }


def benchmark(root: Path, state: Path) -> dict[str, Any]:
    request = ResearchRequest()
    runner = Runner(root, state)
    records = []
    for _ in range(3):
        records.append(
            measure("catalog", "fresh_runner", lambda: Runner(root, state).catalog())
        )
    for _ in range(5):
        records.append(measure("catalog", "reused_runner", runner.catalog))
    for _ in range(3):
        records.append(
            measure("validate", "reused_runner", lambda: runner.validate(request))
        )
    evidence: list[ResearchEvidence] = []
    for _ in range(3):
        records.append(
            measure(
                "research",
                "reused_runner",
                lambda: evidence.append(runner.run(request, threading.Event())),
            )
        )
    if len({item.digest() for item in evidence}) != 1:
        raise RuntimeError("identical synthetic requests did not reproduce")
    barrier = threading.Barrier(8)

    def saturated() -> dict[str, Any]:
        barrier.wait(timeout=5)
        return measure("validate", "saturated_8", lambda: runner.validate(request))

    batch_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        saturation = list(pool.map(lambda _: saturated(), range(8)))
    batch_seconds = time.perf_counter() - batch_start
    records.extend(saturation)
    completed = sum(item["status"] == "completed" for item in saturation)
    return {
        "schema_version": "1.0.0",
        "kind": "measured_local_development_simulation",
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "logical_cpus": psutil.cpu_count(),
            "physical_cpus": psutil.cpu_count(logical=False),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        },
        "method": {
            "seed": 42,
            "rss_sample_seconds": 0.02,
            "saturation_clients": 8,
            "worker_slots": 2,
            "warmup": "none; all samples retained",
            "cold_definition": (
                "fresh Runner; subprocesses always cold; filesystem caches uncontrolled"
            ),
            "memory_scope": (
                "process tree, including concurrent work and sampler threads"
            ),
            "limitations": (
                "Small laptop sample; no live-order, market latency or performance"
                " improvement claim."
            ),
        },
        "samples": records,
        "saturation": {
            "batch_wall_seconds": batch_seconds,
            "completed": completed,
            "rejected": 8 - completed,
            "completed_per_second": completed / batch_seconds,
            "scope": (
                "Eight-client burst including thread startup/sampling; not sustained"
                " throughput."
            ),
        },
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "repeatable_research_hash": evidence[0].digest(),
        "research": evidence[0].model_dump(mode="json"),
    }


def publish(report: dict[str, Any], destination: Path) -> None:
    """Publish checked inputs and hashes atomically, without replacing evidence."""
    result = ResearchEvidence.model_validate_json(encode(report["research"]))
    expected = {
        "equity_" + name
        for name in (result.request.model.name, *result.request.baselines)
    }
    if not expected <= {table.name for table in result.tables}:
        raise FoundryError("evidence_missing", "An equity curve is missing.", 422)
    publish_samples(report, destination)


def publish_samples(report: dict[str, Any], destination: Path) -> None:
    """Atomically publish a bounded JSON measurement and its exact byte hash."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FoundryError(
            "evidence_exists", "Reviewed evidence cannot be overwritten.", 409
        )
    reservation = destination.with_name("." + destination.name + ".reservation")
    try:
        reservation.mkdir()
    except OSError as exc:
        raise FoundryError(
            "evidence_reserved",
            "Another publisher owns this evidence destination.",
            409,
        ) from exc
    try:
        with tempfile.TemporaryDirectory(
            prefix=".research-evidence-", dir=destination.parent
        ) as temporary:
            stage = Path(temporary) / "published"
            stage.mkdir()
            (stage / "measurements.json").write_bytes(encode(report) + b"\n")
            manifest = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(stage.iterdir())
            }
            (stage / "manifest.json").write_bytes(encode(manifest) + b"\n")
            if destination.exists() or destination.is_symlink():
                raise FoundryError(
                    "evidence_race",
                    "Evidence destination changed during publication.",
                    409,
                )
            os.rename(stage, destination)
    except OSError as exc:
        raise FoundryError(
            "publication_io",
            "Evidence publication failed; no completed artifact is implied.",
            503,
        ) from exc
    finally:
        reservation.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--state", type=Path, default=Path("var/benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, help="Package saved measurements without rerunning work"
    )
    args = parser.parse_args()
    report = (
        decode(read_file(args.input), MAX_EVIDENCE_BYTES)
        if args.input
        else benchmark(args.root, args.state)
    )
    publish(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
