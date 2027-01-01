# How to verify the research workers

Use the [checkout instructions](../README.md#verify-a-checkout) before
running an experiment. They build two local checkouts under `workers/`.
Install each environment there. Leave `packages/` alone. It preserves
the exact code, history and dependency lists behind the original results.

The distinction matters when a study changes models. The supported
workers keep histogram boosting and XGBoost. LightGBM, CatBoost, the
Streamlit dashboard and the Python chart commands have retired. The
workstation and Signalattice web console still run. Old labels, numbers
and figures describe the versions that produced them. For example,
removing a row from an old table would change how many comparisons the
study made.

## What the build checks

1. [Assembly verification](assembly.md) checks the imported objects, refs
   and source trees. Editing an import would lose that comparison point.
2. The [builder](../foundry_build/workers.py) checks the manifest against
   [the expected digests](../signal_foundry/worker_pins.py), recomputes
   the dependency changes and makes a local copy with independent objects.
   Signalattice first applies the [service fix](qualification.md#which-source-runs).
   Both builds apply a source patch and install the manifest and lock
   files from the recipe. Git refuses whitespace errors. No dependency
   installation or upstream write happens during this step.
3. The builder checks the resulting revision, tree, parent, Git status
   and runtime file hashes. It reserves the name and publishes the
   directory by rename. Running the command again verifies the existing
   checkout. A different checkout fails in place.
4. After the locked sync, the [runtime check](../signal_foundry/worker_build.py)
   verifies the interpreter, module location, project inputs and Python
   and native source files. It compares installed names and versions with
   the lock. AlphaForge needs both PyArrow and yfinance from the data extra.
   Each installed package needs its dependencies for this platform and
   Python version, including any extras it requests. An unfamiliar marker
   on an active path stops the check. The installer selects other optional
   profiles. The runtime never installs a missing package.

The AlphaForge research package loads each study when a caller first
asks for it. Reading the qualification checklist needs NumPy and no
study engine. The type stub preserves the previous public imports.
Tests compare every export with its original module, exercise concurrent
reads and check that an import failure reaches the caller. The first
study still pays its own import cost. A fast checklist read tells us
nothing about how long training takes.

The runtime checks at most 2,048 directory entries and 512 files, with
an 8 MiB limit per file and 64 MiB total. They assume a trusted checkout,
interpreter and local account. Installed metadata alone cannot authenticate
every byte in a virtual environment. Keep the checkout private and use
one writer. Stop the service before changing a build or environment.

## Control inventory

| Worker | Build inputs | Compare dependencies |
| --- | --- | --- |
| AlphaForge | [Manifest](../provenance/workers/alphaforge/manifest.json), [source patch](../provenance/workers/alphaforge/source.patch) | [Python records](../provenance/workers/alphaforge/dependency-changes.json) |
| Signalattice | [Manifest](../provenance/workers/signalattice/manifest.json), [source patch](../provenance/workers/signalattice/source.patch) | [Python and npm records](../provenance/workers/signalattice/dependency-changes.json) |

Open a recipe next to its imported project. Compare whole lock records,
including hashes, markers and the files available for each platform.
Compare versions and capabilities separately. A package can change its
published files without changing the version number.

The [job inventory](worker-jobs.csv) covers 29 jobs and 35 runs after
matrix expansion. The AlphaForge container test prepares its own worker.
The integration job runs the installed command before it installs the
development packages, which can hide missing runtime imports. The service
job checks the full runtime license inventory as well as the application.
It builds a [disposable copy](../foundry_build/service_recipe.py) with a
single Dockerfile change. The normal worker keeps its original identity.
The [two-date comparison](qualification.md#checking-two-utc-dates)
explains how we checked the image against the earlier build.
The [test inventory](worker-tests.csv) records each removed,
moved or replaced test and parameter and explains why. Read the referenced
assertions alongside the diff. Keep the coverage floors at 90% for
integration, 78% for AlphaForge and 80% for Signalattice. A passing test
suite still needs the separate [release checks](qualification.md).

For a change to a recipe, review each input in a clean disposable checkout,
recalculate the dependency inventory and compare the resulting tree and
runtime hashes before updating the pins. Keep the patch, locks, manifest,
pins, job inventory and generated workflows together. Run these checks
from the repository root after following the checkout instructions.

```sh
uv run --locked --extra dev python -m foundry_build.workflows --check
uv run --locked --extra dev python -m foundry_build.contracts --check
uv run --locked --extra dev python -m pytest tests/test_worker_build.py \
  tests/test_service_image.py tests/test_service_recipe.py
```

## Reading earlier results

Keep `rolling-1` with its original model list. New output uses `rolling-2`.
The [paired summary](../foundry_build/rolling_reference.py) rejects
mixed report versions, workers, builds, available models or unavailable
model lists, even between groups without a common symbol. The earlier
schema remains readable. A new study needs its own plan, test dates and
output path. Preserve the original [study and limitations](paired-research.md).
A new dependency graph cannot qualify earlier measurements for deployment.

## Recovery

If a check fails, stop work in that checkout. Inspect `git status` in the
root and, if present, `git -C workers/alphaforge status` or
`git -C workers/signalattice status`. A reservation can mean another
build is running. Check with its owner before handling interrupted work.

Keep local inputs, evidence, ledgers and any changed files in place. Use a
fresh full clone at the reviewed revision and repeat the checkout steps
in empty directories. Verify both workers and their locked environments
before pointing any new research at them. For rollback, use the last
qualified root revision and its own recipes together. Keep any affected
release on hold until the [service checks](qualification.md) pass.
