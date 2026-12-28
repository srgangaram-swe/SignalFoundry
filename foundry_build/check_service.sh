#!/bin/bash
# The archived tests use fixed September filenames for all evidence. Feed
# December inputs in a fresh test directory. Never overwrite the source files.
set -euo pipefail
: "${SERVICE_SOURCE:?missing verified service checkout}"
: "${GITHUB_WORKSPACE:?missing assembly root}"
: "${RUNNER_TEMP:?missing private scratch directory}"
stage="$(mktemp -d "$RUNNER_TEMP/service-tests.XXXXXXXX")"
evidence="$GITHUB_WORKSPACE/docs/evidence/qualification"
json=docs/benchmarks/service_operability_2026-09-06_patch1.json
plot=docs/assets/service_operability_2026-09-06_patch1.png
doc=docs/service_operations.md
git -C "$SERVICE_SOURCE" archive HEAD -- . \
  ":(exclude)$json" ":(exclude)$plot" ":(exclude)$doc" | tar -x -C "$stage"
cd "$stage"
echo "Testing the derived service with the 2026-12-28 aggregate and figure"
mkdir -p docs/benchmarks docs/assets
cp "$evidence/service.json" "$json"
cp "$evidence/service.png" "$plot"
cp "$GITHUB_WORKSPACE/docs/qualification.md" "$doc"
uv run --locked --extra dev python -m pytest -q --tb=short \
  tests/test_service_*.py tests/test_tracking_read_ports.py tests/test_registry*.py
