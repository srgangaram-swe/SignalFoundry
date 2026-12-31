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

Signalattice jobs use the [verified worker](worker-compatibility.md).
The [first patch](../foundry_build/signalattice-service.patch) takes the
original `c5b3d2ec` to `c6985e55`. The
[worker recipe](../provenance/workers/signalattice/manifest.json) then
pins the final source, tree and lockfiles. Both are local build steps.
Neither writes a change to the imported tree or to an upstream branch.
From a [full checkout](../README.md#verify-a-checkout), inspect both
changes before checking the final Dockerfile.

```bash
uv run --locked --extra dev python -m foundry_build.workers signalattice
git -C workers/signalattice log -3 --format='%H %T'
git -C workers/signalattice diff HEAD~2 HEAD~1 --stat
git -C workers/signalattice diff HEAD~1 HEAD --stat
git -C workers/signalattice diff HEAD~2 HEAD -- Dockerfile
```

The CLI and scientific tests use the pinned [Python](https://hub.docker.com/_/python)
3.13 slim Bookworm image. The service uses the pinned 3.13 Alpine 3.25
image on Linux amd64 for both its builder and its runtime. The build verifies
the downloaded APK digests and package signatures, then updates the runtime
without network access. It pins both musl packages to 1.2.6-r9, the revision
[Alpine lists for OVE-20261229-0001](https://raw.githubusercontent.com/alpinelinux/aports/f38c79623bcab99467ca6e99bc76a85f6bdd0ba7/main/musl/APKBUILD).
Replacing Python's temporary dependency group with its shared library
requirements must leave every concrete package and version intact.

The builder removes pip and the copy bundled with ensurepip before the first
runtime layer. Deleting them later would leave installer files in the image
archive. The runtime retains the Alpine inventory and licenses. The wheel and
ABI checks cover the native Pydantic module and its bundled runtime.

The first patch grants directory search permission to UID 10001. Source files stay
read-only. It translates SQLite lock errors during the initial metadata query
to the same bounded busy error used during reads. On a normal foreground
SIGTERM, Uvicorn finishes draining and the socket owner removes its own socket.
Startup interruption, a forced exit and unexpected exceptions remain failures.

Two clean BuildKit builds export Docker-compatible archives with OCI layers
and normalized timestamps. Docker loads those archives. The verifier compares
both builds, their loaded identities, history, file trees and inventories.
A classic store uses the config digest. For a containerd store, the verifier
also reads the saved OCI index and manifest, follows the single expected
platform to its exact config and checks compressed and uncompressed layers.
If Docker or the index supplies a platform, it must agree with the Linux
amd64 image. Missing optional annotations leave the config check in force.
The verifier rejects duplicate JSON keys and nonfinite numbers before it
reads a finding, even in fields the final summary omits.
Both images must import the entry point as the service user with networking
disabled. The CLI, test runner, service, canary checks, SPDX and scans all use
the same derived revision. Scanning includes fixed, unfixed and suppressed
findings.

### Why we keep the archive from the build

The classic Docker store unpacks the layers when it saves an image. On
that export, Trivy reported the right file contents and sizes but omitted
the compressed digests. The verifier rejected it. The same image passed
that check on the containerd store, which kept the compressed layers.

We now hash the first BuildKit archive before Docker loads it. The runner
checks a read-only copy against that hash in a private directory. Syft and
all three image scans read this copy as UID 65532 without a Docker socket.
Trivy gets an empty ignore file. Missing inputs fail at mount time.

The verifier follows the build descriptor through the OCI index to the
manifest and config. The Docker manifest must point to the same config
and ordered layer blobs under the tested tag. For every layer we compare
the compressed digest, the digest of the unpacked bytes and the unpacked
size against all three reports. A missing digest still fails the check.
If the views disagree, keep the original evidence and check how the
archive was exported before changing a scanner or a license decision.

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

The September benchmark and [December measurement](evidence/qualification/service.json)
belong to earlier inputs. [The service tests](../foundry_build/check_service.sh)
run on a clean archive of the current worker. They validate the December
aggregate separately. Keep each reference with its original provenance.
No archived latency or footprint measurement describes this Linux image.

To collect new local service timings, use a fresh output directory. The
benchmark uses synthetic data. Record the worker revision, machine, toolchain
and resolved dependencies with the output.

```bash
dest=$(mktemp -d)
(cd workers/signalattice && uv run --locked --extra dev python \
  scripts/benchmark_service_operability.py --output "$dest/new-measurement.json")
```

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
This table records the earlier trial. It predates the current workers.
To audit the supported versions, run each command independently after
[building both workers](../README.md#verify-a-checkout). Inspect every
profile used in CI, including the service runtime and development extras.

```bash
work=$(mktemp -d)
uv export --project workers/alphaforge --locked --no-dev --no-emit-project \
  --extra data --extra ml --output-file "$work/alpha.txt" >/dev/null
uv export --project workers/signalattice --locked --no-dev --no-emit-project \
  --extra service --extra mlflow --output-file "$work/lattice.txt" >/dev/null
uv run pip-audit --strict --require-hashes --disable-pip --progress-spinner=off \
  --requirement "$work/alpha.txt"
uv run pip-audit --strict --require-hashes --disable-pip --progress-spinner=off \
  --requirement "$work/lattice.txt"
```

The original optional app test and service benchmark depended on their
old graphs. Keep those inputs and dates with their recorded measurements.
Review each [dependency change](worker-compatibility.md#control-inventory)
before interpreting a new result. In particular, an advisory can affect
a native library bundled inside a Python wheel. The worker now uses
[PyArrow 26.0.1](https://arrow.apache.org/blog/2026/11/03/26.0.1-release/).
Run the repository scanner even when every Python export passes.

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
npm --prefix workers/signalattice/web audit
```

The supported locks exclude the old chart stack and the two retired
boosters. Keep dependency review on the entire change, including the new
lockfiles. Never use an archived environment to bypass a failed check.

### License review

The owner accepted [27 named findings](../provenance/service-image-licenses.json)
for internal builds and tests on December 30, 2026 and confirmed the scope
on December 31. That decision does not authorize publishing the image.
Keep the notices in the image. Review the distribution terms separately
before shipping any image or making a source offer.

| What the scanners reported | Findings | What the verifier checks |
| --- | ---: | --- |
| typing_extensions 4.16.0 | 4 | The wheel declares [PSF-2.0](https://spdx.org/licenses/PSF-2.0.html). Trivy also identifies three notices in the license file. |
| CPython 3.13.18 | 3 | The interpreter ships its own copy of the notices. It has a different path and file digest. |
| 18 Alpine packages | 20 | Each observation must match the package, version, declaration and scanner classification in the decision. |

The application scan keeps its original library scope. A second
[Trivy license scan](https://trivy.dev/docs/latest/scanner/license/)
includes the operating system and interpreter. Both use the same archive,
empty ignore file and full severity range. The verifier checks the image
identity and both file inventories before it applies the decision. It
compares all 41 dependency declarations in the SPDX report and the
packages and notices from each scan. The order can change. Adding,
losing or duplicating a record requires review.

Two Alpine entries need an extra comparison. Syft reports
LicenseRef-Public-Domain for tzdata 2026f-r0. For xz-libs 5.8.5-r0,
the APK lists GPL-2.0-or-later, 0BSD, Public-Domain and LGPL-2.1-or-later.
Syft also represents the AND separator as LicenseRef-AND. The decision
covers those exact expressions. The original reports retain both
NOASSERTION fields. The verification summary records the two reviewed
names and the digest of the decision.

To investigate a mismatch, compare the two clean builds and their
checksums for the APK inventory, wheel metadata and both license files.
Check the affected package in the original reports. Keep raw reports
private. A change to an approved dependency needs a new review before
updating the decision and its pin in the worker. The repository scan,
vulnerability and secret checks still apply. A failed check blocks release.
