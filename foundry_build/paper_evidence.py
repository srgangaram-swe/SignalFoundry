"""Collect paper software checks on synthetic inputs in a fresh directory.

Timings measure the local test runner. No broker credentials are read.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs/evidence/paper"
TESTS = [
    f"tests/test_paper_{name}.py"
    for name in ("core", "transport", "integration", "guards", "stop")
]


def collect() -> dict[str, Any]:
    """Run only the paper slice, retaining every result and per-module coverage."""
    with tempfile.TemporaryDirectory(prefix="paper-evidence-") as temporary:
        directory = Path(temporary)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                *TESTS,
                "--cov=signal_foundry.trading",
                "--cov-branch",
                "--cov-fail-under=90",
                f"--cov-report=json:{directory / 'coverage.json'}",
                f"--junitxml={directory / 'tests.xml'}",
            ],
            cwd=ROOT,
            check=True,
            timeout=180,
        )
        coverage = json.loads((directory / "coverage.json").read_text())
        tests = [
            {
                "case": row.attrib["name"],
                "group": row.attrib["classname"].rsplit("_", 1)[-1],
                "seconds": float(row.attrib["time"]),
                "passed": not any(
                    child.tag in {"failure", "error", "skipped"} for child in row
                ),
            }
            for row in ET.parse(directory / "tests.xml").iter("testcase")
        ]
        modules = []
        for name, value in coverage["files"].items():
            summary = value["summary"]
            if summary["num_branches"]:
                modules.append(
                    {
                        "module": Path(name).stem,
                        "covered_branches": summary["covered_branches"],
                        "branches": summary["num_branches"],
                    }
                )
        return {
            "schema_version": 1,
            "evidence_class": "software_fixture",
            "broker_requests": 0,
            "live_orders": 0,
            "environment": {
                "python": platform.python_version(),
                "system": platform.system(),
                "machine": platform.machine(),
            },
            "tests": tests,
            "modules": modules,
            "coverage": coverage["totals"],
            "limitations": (
                "One local test run; fixture transports, "
                "no broker acceptance or strategy evidence."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The collector never overwrites the committed reference.
    from foundry_build.research_evidence import publish_samples

    publish_samples(collect(), args.output)


if __name__ == "__main__":
    main()
