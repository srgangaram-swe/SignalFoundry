# Contributing

The maintained branches are `dev` (integration), `prod` (release candidate) and
`main` (released history). Create a scoped work branch from current `origin/dev`,
test it, and open a PR targeting `dev`. Never push implementation directly to a
protected branch, force-push protected history, or bypass a required check.

Ordinary work uses squash merges. Source-history assembly uses a merge commit so
original objects remain ancestors; promotions use `dev → prod → main` merge commits.
New authored commits belong to `srgangaram-swe`, without coauthor trailers. Original
historical authors, timestamps and signed objects are preserved, not rewritten to
change a contributor display. GitHub may use its standard web-flow committer for
server-generated merges.

Leave the original source trees and tags intact. Use the
[worker recipes](docs/worker-compatibility.md) for supported code, locks
and test changes. Review the source diff, dependency changes, test
inventory and expected tree together. Each worker has its own interpreter.
A local worker commit identifies a build inside that checkout. It has no
remote release status.

Run these checks at the root. Start with the installed command in an
isolated environment. The command imports NumPy at startup, and a
development install can hide missing runtime dependencies.

```bash
uv run --locked --isolated --no-dev --no-editable signal-foundry --help
uv run --locked --isolated --no-dev --no-editable signal-foundry crypto-paper --help
uv run --locked --isolated --no-dev --no-editable python -I foundry_build/check_installed.py
uv sync --python 3.13 --locked --extra dev
uv run --locked --extra dev python -m foundry_build.assembly verify
uv run --locked --extra dev python -m foundry_build.workers alphaforge
uv run --locked --extra dev python -m foundry_build.workers signalattice
uv sync --project workers/alphaforge --python 3.13 --locked --extra dev --extra data --compile-bytecode
uv sync --project workers/signalattice --python 3.13 --locked --extra dev --compile-bytecode
uv run black --check foundry_build signal_foundry tests
uv run ruff check foundry_build signal_foundry tests
uv run mypy foundry_build signal_foundry
FOUNDRY_TEST_COVERAGE=1 uv run pytest -n 4 --dist=loadfile --max-worker-restart=0 \
  --durations=12 --cov=foundry_build --cov=signal_foundry --cov-branch \
  --cov-report=term-missing --cov-fail-under=90
uv run python -m foundry_build.contracts --check
npm --prefix contracts ci --ignore-scripts
npm --prefix contracts run generate
npm --prefix contracts run check
git diff --exit-code -- contracts
uv run python -m foundry_build.workflows --check
uv run python -m foundry_build.assembly verify
```

The crypto tests enumerate 8,192 combinations of holds and exercise
ledger recovery across simulated weeks. Four local pytest processes
divide the suite by file so each module builds its fixtures once.
Coverage combines all workers. A worker crash fails the run. Local
debugging can use `-n 0` to run the same tests serially. Keep paper
credentials and campaign files out of every test environment.

The root workflow generator starts with the original jobs. Review its
changes against the [control inventory](docs/worker-compatibility.md#control-inventory). Keep both
dependency reviews, the browser tests, the dry run, the independent audits
and the image checks. The workflow never publishes the worker images.
[Service verification](docs/qualification.md#checking-two-utc-dates) takes
one extra step in a disposable copy of Signalattice. Only the Dockerfile
changes there. Keep the original patch, worker changes and image recipe
separately reviewable. Check the pinned manifest against two build dates
before proposing a new image identity.

Research integration tests instrument the real isolated package workers when
`FOUNDRY_TEST_COVERAGE=1`; this is a test-only boundary, not a runtime feature or
inherited provider environment. There is no skipped stand-in for these tests.
Resolve the two worker locks independently.
Optional source model backends are catalogued as unavailable until explicitly
installed through their own locked extras. Root typing treats these independently
installed packages as external dependencies; typed wire validation and actual
cross-package tests qualify their composition.

PRs must map acceptance criteria to evidence, explain trust boundaries, algorithms,
complexity, errors, tests, compatibility, resource limits, measured outcomes,
limitations and rollback. Do not claim test coverage or remote CI success without
observing it. After merge, explicitly close resolved source issues as Completed,
record the merge/evidence mapping, verify Project Done and milestone counts, and
remove the merged work branch after verifying `dev`.

Never commit local credentials, raw market data, model binaries, environments,
private run artifacts or `ai.md`. Safe reference plots require reproducible
machine-readable evidence and visual inspection. Backtests and synthetic fixtures
must be labelled honestly; no trading-profit or production-readiness claim follows
from a software gate.
