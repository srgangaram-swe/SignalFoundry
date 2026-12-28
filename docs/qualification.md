# Service image and dependency checks

The release requires all four protected checks. The Signalattice check now
depends on the service image job as well as its original package checks.
[Issue 19](https://github.com/srgangaram-swe/SignalFoundry/issues/19)
tracks this work. This workflow builds, exercises and scans local images.
It runs the release rehearsal without credentials or publication.

The Linux integration suite and macOS browser suite run in parallel. If a
hosted Mac is unavailable, Linux still checks both research workers, coverage,
contracts, packaging and source history. The protected assembly check requires
success from both jobs. A cancelled or skipped job blocks the release.

Repeated [runner capacity failures](https://github.com/actions/runner-images/issues/15291)
prevented the hosted Apple Silicon job from starting. CI uses the Intel
macOS 15 pool with the same Chromium screenshots, tolerances, worker tests
and accessibility checks. The local reference machine runs Apple Silicon.
Recheck the [runner retirement schedule](https://github.com/actions/runner-images/issues/15456)
before moving to another macOS version.

## Which source runs?

The [reviewed service patch](../foundry_build/signalattice-service.patch)
applies only in an independent local clone. CI checks its SHA-256, the
preserved parent `c5b3d2ec3a1f3b585ee42a0a60638cdf7cc41768`, the derived
commit `c6985e55aae222d206f5cd321bfe07cff9718b09` and a clean checkout.
That second ID identifies a reproducible build input. It exists locally in
the runner. Neither imported repository acquires a commit. To inspect the
delta after [setting up the source contexts](../CONTRIBUTING.md), use

```bash
dest=$(mktemp -d)
git clone --quiet --no-local --no-tags --single-branch \
  packages/signalattice "$dest/service"
git -C "$dest/service" apply --check \
  "$PWD/foundry_build/signalattice-service.patch"
git -C "$dest/service" apply "$PWD/foundry_build/signalattice-service.patch"
git -C "$dest/service" diff --check
git -C "$dest/service" diff
```

The builder and runtime use the same [Python 3.13.18 Bookworm base](https://hub.docker.com/_/python).
On December 28 the 3.13 and 3.13.18 slim Bookworm tags resolved to the same
manifest. The recipe pins that digest. Recheck both tags and run the complete
scan on each update. A newer image can still have unfixed dependencies.

The patch grants directory search permission to UID 10001. Source files stay
read-only. It translates SQLite lock errors during the initial metadata query
to the same bounded busy error used during reads. On a normal foreground
SIGTERM, Uvicorn finishes draining and the socket owner removes its own socket.
Startup interruption, a forced exit and unexpected exceptions remain failures.

Two clean BuildKit builds export Docker-compatible archives with OCI layers
and normalized timestamps. Docker loads those archives. The original verifier
compares both actual image IDs, metadata, history, filesystem and inventory.
Both images must import the entry point as the service user with networking
disabled. The CLI, test runner, service, canary checks, SPDX and scans all use
the same derived revision. Scanning includes fixed, unfixed and suppressed
findings. The runner keeps the export directory private. Syft gets a read-only
bind of the archive. Trivy receives an empty ignore file and, for image scans,
the same archive. Missing inputs fail at mount time. Both scanners run as UID
65532 with no Docker socket. No scanner report or checksum is rewritten.

Syft caches uncompressed layers. Its 2 GiB container budget covers the
existing 1,280 MiB image ceiling, 64 MiB of other temporary files and a
704 MiB Go memory target. Trivy stages its database download in its own
cache. The offline scans and service keep their original resource limits.

If verification fails, the workflow prints category counts for each scan.
The fix count covers high and critical vulnerabilities with a reported fix.
License counts include all notices, even permitted ones. The counts help
locate the problem. Only the verifier decides whether evidence passes.
Failed reports stay on the runner. Logs exclude report text and paths.

The Compose test uses a disposable file-backed secret under an owner-only
temporary directory. The service checks its contents, owner and permissions.
The database starts in WAL mode with its sidecars present. A separate process
holds an exclusive lock. The load generator fills 24 data slots and submits
24 more while those are still outstanding. This avoids having every request
rejected at the 32-connection limit before a database read. It still requires
both 429 and 503, the expected response bodies, 26 to 60 tasks under a 64-task
limit, reserved probe latency bounds, recovery and exit code zero.

## December 28 service test

![Request percentiles and all status counts for seven local synthetic cases](evidence/qualification/service.png)

The [measurements](evidence/qualification/service.json) come from the derived
service on macOS 15.5 arm64, Python 3.13.11, ten logical CPUs and 16 GiB
memory. The preserved synthetic ASGI harness recorded seven cold starts and
64 steady requests per telemetry setting. Steady p95 was 0.426 ms with
telemetry disabled and 0.465 ms enabled. One short, local benchmark cannot
establish a latency objective. Cold-start and fault percentiles have very
few observations. The saturation row shows ordinary admission pressure.
The separate locked-database test deliberately forces admitted reads to
time out. Neither test accesses a broker or measures market execution.

[The original benchmark](../packages/signalattice/scripts/benchmark_service_operability.py)
records the source closure, software, seed, warmups, timing distribution,
responses, resource use and injected faults. The archived September record
belongs to the original tree. Its digest correctly fails against changed
service code. [The test adapter](../foundry_build/check_service.sh) stages
the derived Git archive in a fresh directory and supplies the December JSON,
plot and this page at the three fixture paths hardcoded in the source tests.
The test files and assertions stay byte-for-byte identical. The original
package workflow continues to check the September record against its own
source. Neither checkout is modified by the adapter.

Run the following after preparing the temporary service copy above.

```bash
(cd "$dest/service" && uv run --locked --extra dev python \
  scripts/benchmark_service_operability.py --output "$dest/new-measurement.json")
uv run python -m foundry_build.service_plot "$dest/december-reference.png"
```

The first command gathers fresh evidence. The second redraws the published
[Seaborn figure](../foundry_build/service_plot.py). Timings vary across runs.
The public service-operability plot SHA-256: `d348294ec226ba56ea7cd1698d7ff2d9644e49d2374a6d14b192e5a5a077c40c`.

## Dependency review on December 28, 2026

The two root JavaScript lockfiles passed `npm audit` after the dependency
updates. The root runtime export had 14 packages and no known findings in
the local audit. Adding the development tools brought in Pillow through
the plotting stack. That export still had one finding. The two preserved
package environments have their own audit failures. Counts vary by platform,
extras, advisory source and date. A clean result on one export gives no
assurance about another.

### What an upgrade would change

We also ran a separate compatibility test in disposable copies of the
two workers. The table counts package advisories reported by pip-audit
2.10.1 on Python 3.13.11, macOS arm64, on December 28. Each row uses the
same extras for both columns. Rows overlap. A single vulnerable library
can appear in several environments. Do not add these counts together.

| Locked inputs | As imported | Trial upgrade |
| --- | ---: | ---: |
| AlphaForge, data and ML | 54 | 2 |
| Signalattice, service and MLflow | 66 | 1 |
| AlphaForge, data and development | 117 | 1 |
| Signalattice, development | 113 | 1 |
| AlphaForge, all extras | 136 | 2 |
| Signalattice, all extras | 137 | 2 |
| Signalattice, 13 service runtime packages only | 0 | 0 |

The last row covers Python packages only. The container includes operating
system packages and a Python interpreter. Check the image scan separately.
Neither the trial locks nor the updated worker environments ship in this PR.
The [worker migration](https://github.com/srgangaram-swe/SignalFoundry/issues/23)
needs a compatibility review before either worker changes.

For example, reproduce the first two imported rows from a prepared checkout.
The source contexts, lockfiles and extras define the inputs. The advisory
database can change after the measurement date. Run each audit independently
so a failure in one cannot hide the other.

```bash
work=$(mktemp -d)
uv export --project packages/alphaforge --locked --no-dev --no-emit-project \
  --extra data --extra ml --output-file "$work/alpha.txt" >/dev/null
uv export --project packages/signalattice --locked --no-dev --no-emit-project \
  --extra service --extra mlflow --output-file "$work/lattice.txt" >/dev/null
uv run pip-audit --strict --require-hashes --disable-pip --progress-spinner=off \
  --requirement "$work/alpha.txt"
uv run pip-audit --strict --require-hashes --disable-pip --progress-spinner=off \
  --requirement "$work/lattice.txt"
```

Upgrading AlphaForge's optional app changed its dependency graph. Its
historical test permits only a pip change against that baseline. The test
rejected the new lock. Changing Signalattice's lock correctly invalidated
its historical service benchmark. Remeasuring the synthetic workload in a
fresh copy restored that check. These are reasons to version the evidence
and compare both workers before changing the research environment.

### Root checks

Use the same strict, hash-aware audits locally. The temporary directory
holds requirements for inspection.

```bash
audit_dir=$(mktemp -d)
uv export --locked --no-dev --no-emit-project --format requirements-txt \
  --output-file "$audit_dir/runtime.txt"
uv export --locked --no-dev --extra dev --no-emit-project --format requirements-txt \
  --output-file "$audit_dir/development.txt"
uv run pip-audit --strict --require-hashes --disable-pip \
  --progress-spinner=off --requirement "$audit_dir/runtime.txt"
uv run pip-audit --strict --require-hashes --disable-pip \
  --progress-spinner=off --requirement "$audit_dir/development.txt"
npm --prefix contracts audit
npm --prefix apps/nexus audit
```

[Pillow](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) and
[LightGBM](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5) had no
fixed package releases listed for these findings at review time. The
workstation accepts neither uploaded model binaries nor user-defined image
expressions. That limits reachability. It does not clear the audit.
Keep the service local and do not publish images or promote while a required
check fails. Review compatible fixes against the independent source contracts,
rerun both source suites and regenerate affected measurements before release.
If an upgrade changes outputs, retain both versions and investigate. Roll
back through a reviewed change while keeping the gates enforced.
