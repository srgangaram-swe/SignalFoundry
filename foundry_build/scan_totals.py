"""Emit fixed-label counts for a failed scan, never report contents or paths.

Diagnostic only. The original verifier decides the outcome before this runs.
Read one bounded scanner document at a time without following links or pipes.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

_MAX_BYTES = 64 * 1024 * 1024


def _read(report: Path) -> list[dict[str, Any]]:
    fd = os.open(report, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError
    doc = json.loads(raw)
    rows = doc["Results"]
    if (
        doc.get("SchemaVersion") != 2
        or not isinstance(rows, list)
        or not rows
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError
    return rows


def _entries(row: dict[str, Any], key: str) -> list[dict[str, Any]]:
    items = row.get(key, [])
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError
    return items


def counts(report: Path) -> dict[str, int]:
    """Group by the public scanner vocabulary. O(bytes) time and space."""
    totals = dict.fromkeys(
        (
            "critical",
            "high",
            "with_fix",
            "config_high_or_critical",
            "secrets",
            "license_notices",
            "modified",
            "exceptions",
        ),
        0,
    )
    for row in _read(report):
        totals["secrets"] += len(_entries(row, "Secrets"))
        totals["license_notices"] += len(_entries(row, "Licenses"))
        totals["modified"] += len(_entries(row, "ExperimentalModifiedFindings"))
        totals["exceptions"] += len(_entries(row, "Exceptions"))
        for item in _entries(row, "Vulnerabilities"):
            severity = item["Severity"]
            if severity in ("HIGH", "CRITICAL"):
                totals[severity.lower()] += 1
                totals["with_fix"] += int(bool(item.get("FixedVersion")))
        for item in _entries(row, "Misconfigurations"):
            if item["Severity"] in ("HIGH", "CRITICAL") and item.get(
                "Status", "FAIL"
            ) not in ("PASS", "SKIP"):
                totals["config_high_or_critical"] += 1
    return totals


def describe(directory: Path) -> None:
    for target in ("repository", "image", "image-license", "image-full-license"):
        try:
            summary = counts(directory / f"trivy-{target}.json")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RecursionError,
        ):
            print(f"Scan counts unavailable for {target}")
        else:
            print(f"Scan counts for {target} {json.dumps(summary, sort_keys=True)}")


if __name__ == "__main__":
    describe(Path(os.environ["EVIDENCE_DIR"]))
