#!/bin/bash
# Run the worker checks on the real archive. Verify the older aggregates
# separately, with their own dates, names and recorded identities.
set -euo pipefail
: "${SERVICE_SOURCE:?missing verified service checkout}"
: "${GITHUB_WORKSPACE:?missing assembly root}"
: "${RUNNER_TEMP:?missing private scratch directory}"
stage="$(mktemp -d "$RUNNER_TEMP/service-tests.XXXXXXXX")"
evidence="$GITHUB_WORKSPACE/docs/evidence/qualification"
git -C "$SERVICE_SOURCE" archive HEAD | tar -x -C "$stage"
cd "$stage"
uv run --locked --extra dev python -m scripts.verify_service_operability \
  --input "$evidence/service.json"
uv run --locked --extra dev python -m pytest -q --tb=short \
  tests/test_service_*.py tests/test_tracking_read_ports.py tests/test_registry*.py
