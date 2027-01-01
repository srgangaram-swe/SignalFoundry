"""Export OCI layers in archives accepted by the classic Docker image store.

The service verifier compares BuildKit's metadata against Docker's *actual* image
IDs. Load those same archives, rather than building a separate test image or
rewriting a digest. Refuse a changed source workflow until it has been reviewed.
"""

from __future__ import annotations

from typing import Any

from foundry_build.git import oid
from foundry_build.service_recipe import BRANCH, REVISION, TREE

_CLEAN = "Build clean service image {} without cache"
_LOAD = "  --load \\\n  .\n"
# BuildKit 0.32 shares the image writer across both archive variants. The
# Docker variant also writes manifest.json, which classic docker load needs.
_EXPORT = (
    '  --output "type=docker,oci-mediatypes=true,'
    r"""dest=$archive,rewrite-timestamp=true" \
  .
docker image load --input "$archive"
docker image inspect --format '{{.Id}}' "$@TAG@"
docker run --rm --read-only --network none --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 32 --memory 256m --cpus 1 \
  --entrypoint python "$@TAG@" -c 'import quant_platform.service.entrypoint
import sys
if sys.version_info[:3] != (3, 13, 18):
    raise SystemExit("service interpreter needs a new license review")'
"""
)
_BIND = r"""service_parent="$RUNNER_TEMP/service-build"
source_dir="$service_parent/service-source"
patch="$GITHUB_WORKSPACE/foundry_build/signalattice-service.patch"
before=c5b3d2ec3a1f3b585ee42a0a60638cdf7cc41768
after=c6985e55aae222d206f5cd321bfe07cff9718b09
digest=46504e3bff0bc4aa956977130136d7599c5f4eb5042601d9e97e32afe3b7d985
[[ "$(sha256sum < "$patch" | cut -d' ' -f1)" == "$digest" ]] || exit 1
release=@REVISION@
tree=@TREE@
image=@IMAGE@
image_tree=@IMAGE_TREE@
export GIT_NO_REPLACE_OBJECTS=1 GIT_TERMINAL_PROMPT=0
mkdir -m 0700 "$service_parent" || exit 1
[[ "$(git rev-parse HEAD)" == "$release" ]] || exit 1
[[ "$(git rev-parse 'HEAD^{tree}')" == "$tree" ]] || exit 1
[[ "$(git rev-parse HEAD^)" == "$after" ]] || exit 1
[[ "$(git rev-parse HEAD^^)" == "$before" ]] || exit 1
changes="$(git status --porcelain --untracked-files=all)"
[[ -z "$changes" ]] || exit 1
(
  umask 022
  cd "$GITHUB_WORKSPACE"
  python -B -m foundry_build.service_recipe --build-in "$service_parent"
)
cd "$source_dir"
[[ "$(git rev-parse HEAD)" == "$image" ]] || exit 1
[[ "$(git rev-parse HEAD^)" == "$release" ]] || exit 1
[[ "$(git rev-parse 'HEAD^{tree}')" == "$image_tree" ]] || exit 1
[[ "$(git show -s --format=%ct HEAD)" == "$source_date_epoch" ]] || exit 1
[[ "$(git diff --name-only HEAD^ HEAD)" == Dockerfile ]] || exit 1
# A status refresh can replace the index with a private file under umask 077.
changes="$(git --no-optional-locks status --porcelain --untracked-files=all --ignored)"
[[ -z "$changes" ]] || exit 1
# Only the verified child is mounted read-only for the test and scanner UIDs.
chmod 0755 "$source_dir"
echo "Service source $before -> $after -> $release -> $image"
printf '%s\n' "SERVICE_SOURCE=$source_dir" "SERVICE_REVISION=$image" \
  "SERVICE_RECIPE=$source_dir/Dockerfile" >> "$GITHUB_ENV"
"""
_SCAN = r"""[[ "$(git rev-parse HEAD)" == "$SERVICE_REVISION" ]] || exit 1
[[ "$(git symbolic-ref HEAD)" == "refs/heads/@BRANCH@" ]] || exit 1
changes="$(git --no-optional-locks status --porcelain --untracked-files=all)"
[[ -z "$changes" ]] || exit 1
"""
_BURST = """    tasks = [
        asyncio.create_task(request("/api/v1/runs?page_size=1"))
        for _ in range(SUBMITTED)
    ]
    peak, maximum = current_pids()
    deadline = time.monotonic() + 1.0
"""
_SATURATE = """    # Fill the 24 data slots before contending for them. A single
    # simultaneous burst can trip the 32-connection cap on every request.
    def burst(count):
        return [asyncio.create_task(request("/api/v1/runs?page_size=1"))
                for _ in range(count)]

    deadline = time.monotonic() + 1.0
    tasks = burst(24)
    peak, maximum = current_pids()
    while time.monotonic() < deadline and peak < 26:
        await asyncio.sleep(0.001)
        peak = max(peak, current_pids()[0])
    if peak < 26 or any(task.done() for task in tasks):
        raise RuntimeError("data slots did not saturate under the lock", peak)
    tasks.extend(burst(SUBMITTED - len(tasks)))
"""
_SKELETON = r"""mkdir -p \
  "$runtime_root/registry" \
  "$runtime_root/cas"
chmod 0700 "$runtime_root" "$runtime_root/registry" "$runtime_root/cas"
"""
_FRESH = r"""mkdir -m 0700 "$runtime_root"
mkdir -m 0700 "$runtime_root/registry"
"""
_ENV = 'SIGNALATTICE_REGISTRY_DIGEST_KEY="$SERVICE_SECRET_CANARY"'
_FILE = 'SIGNALATTICE_DIGEST_FILE="$canary_dir/key"'
_PREPARE = r"""trap cleanup EXIT
(
  umask 077
  printf '%s' "$SERVICE_SECRET_CANARY" > "$canary_dir/key"
  sudo chown 10001:10001 "$canary_dir/key"
  sudo chmod 0400 "$canary_dir/key"
  cat > "$canary_dir/source.yml" <<'YAML'
secrets:
  registry-digest-key: !override
    file: ${SIGNALATTICE_DIGEST_FILE:?missing CI canary}
YAML
)
compose config --quiet
"""
_LOCK = """    mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    if mode != "delete":
        raise RuntimeError("unexpected journal mode")
    connection.execute("PRAGMA locking_mode=EXCLUSIVE")
    connection.execute("BEGIN EXCLUSIVE")
"""
_WAL_LOCK = """    connection.execute("PRAGMA locking_mode=EXCLUSIVE")
    if connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        raise RuntimeError("the service requires WAL")
    connection.execute("BEGIN EXCLUSIVE")
"""
_REOPEN = """    connection.close()
    probe = sqlite3.connect(
        (root / "registry" / "registry.sqlite3").as_uri() + "?mode=ro",
        uri=True, isolation_level=None, timeout=2.0,
    )
    try:
        if probe.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            raise RuntimeError("WAL recovery failed")
    finally:
        probe.close()
    ready.unlink(missing_ok=True)
"""
_OLD_DB = (
    "connection=sqlite3.connect('/registry/registry.sqlite3', "
    "isolation_level=None, timeout=2.0); "
    "mode=connection.execute('PRAGMA journal_mode=DELETE').fetchone()[0]; "
    "connection.close(); raise SystemExit(0 if mode == 'delete' else 1)"
)
_READ_DB = (
    "connection=sqlite3.connect('file:/registry/registry.sqlite3?mode=ro', "
    "uri=True, isolation_level=None, timeout=2.0); "
    "mode=connection.execute('PRAGMA journal_mode').fetchone()[0]; "
    "connection.close(); raise SystemExit(0 if mode == 'wal' else 1)"
)
_UP = "compose up --no-build --detach --wait --wait-timeout 35 service"
_DIAGNOSE = _UP + r""" || {
  # Never publish container logs. Classify common startup failures only.
  compose logs --no-log-prefix --tail 32 service 2>&1 | python -c '
import sys
log = sys.stdin.buffer.read(16384)
for category in ("ModuleNotFoundError", "PermissionError", "ImportError",
                 "FileNotFoundError", "OSError", "ValueError", "RuntimeError",
                 "signalattice-service", "Traceback"):
    if category.encode() in log:
        print("service startup failure category: " + category)
        break
'
  exit 1
}"""


def _compose(script: str) -> str:
    """Deliver the disposable test key via a read-only file bind.

    Compose cannot populate environment-backed secrets on a read-only root.
    A file bind takes ownership and mode from the host. The in-container test
    still checks uid, gid, mode, link count, value and environment absence.
    """
    cleanup = "  compose down --remove-orphans >/dev/null 2>&1 || true"
    edits = (
        (_SKELETON, _FRESH),
        # A read-only container cannot create WAL sidecars. A mode=ro reader
        # on the fixture host opens them before boot and after the lock holder
        # exits. Set EXCLUSIVE before the first WAL read to block other readers.
        (_OLD_DB, _READ_DB),
        # docker run drops the Python program on stdin without --interactive.
        (
            'docker run --rm --name "$lock_container"',
            'docker run --rm --interactive --name "$lock_container"',
        ),
        (_LOCK, _WAL_LOCK),
        (_BURST, _SATURATE),
        ("    connection.close()\n    ready.unlink(missing_ok=True)\n", _REOPEN),
        (_UP, _DIAGNOSE),
        (
            "[[ \"$(docker inspect --format '{{.State.ExitCode}}' "
            '"$container_id")" == 0 ]]',
            "exit_code=\"$(docker inspect --format '{{.State.ExitCode}}' "
            '"$container_id")"\n'
            'echo "Compose stop returned $exit_code after $elapsed seconds"\n'
            '[[ "$exit_code" == 0 ]]',
        ),
        (
            '        raise RuntimeError("container saturation or reserved '
            'probe contract failed")',
            '        raise RuntimeError("container saturation or reserved '
            'probe contract failed", dict(counts), '
            "live_status, ready_status, live_latency, ready_latency, peak)",
        ),
        (_ENV, _FILE),
        (
            "compose() {",
            'canary_dir="$(mktemp -d "$RUNNER_TEMP/key.XXXXXXXX")"\ncompose() {',
        ),
        (
            "docker compose --project-name",
            "docker compose -f docker-compose.yml "
            '-f "$canary_dir/source.yml" --project-name',
        ),
        (
            cleanup,
            cleanup
            + '\n  rm -f "$canary_dir/key" "$canary_dir/source.yml"'
            + '\n  rmdir "$canary_dir"',
        ),
        ("trap cleanup EXIT\n", _PREPARE),
    )
    for before, after in edits:
        if script.count(before) != 1:
            raise ValueError("unexpected service state initialization")
        script = script.replace(before, after)
    return script


def _clean(command: str, suffix: str) -> str:
    tag = f"SERVICE_IMAGE_{suffix}"
    expected = (
        "--pull",
        "--no-cache",
        '"SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH"',
        f'--tag "${tag}"',
        "--target service",
        "--metadata-file",
    )
    if command.count(_LOAD) != 1 or not all(part in command for part in expected):
        raise ValueError("unexpected clean service build contract")
    # The source comment describes the old Docker exporter. Keep all flags
    # (including provenance=false) except the export transport itself.
    preamble, invocation, rest = command.partition("docker buildx build")
    if not invocation or any(
        line.strip() and not line.startswith("#") and line != "set -euo pipefail"
        for line in preamble.splitlines()
    ):
        raise ValueError("unexpected service build preamble")
    # Use the recipe from the same immutable source revision as the scans.
    build = invocation + ' --file "$SERVICE_RECIPE"' + rest
    return (
        "set -euo pipefail\n"
        f'archive="$RUNNER_TEMP/service-{suffix.lower()}.tar"\n'
        + build.replace(_LOAD, _EXPORT.replace("@TAG@", tag))
    )


def _scanner_scratch(steps: dict[str, Any]) -> None:
    """Budget Syft's expanded layers separately from its Go working set.

    Docker charges tmpfs pages against the scanner cgroup. Stereoscope
    caches every uncompressed layer, up to the verified 1280 MiB image cap.
    Keep the original 64 MiB temp and 704 MiB working allowances on top.
    """
    sbom = steps["Generate source- and image-bound SPDX 2.3 SBOM"]
    db = steps["Acquire the pinned vulnerability database without daemon authority"]
    cache = '--volume "$RUNNER_TEMP/trivy-cache:/cache"'
    scratch = "--tmpfs /tmp:rw,noexec,nosuid,nodev,size=67108864,mode=1777"
    if (
        sbom["run"].count(scratch) != 1
        or sbom["run"].count("--memory 768m") != 1
        or db["run"].count(cache) != 1
        or "--download-db-only" not in db["run"]
    ):
        raise ValueError("unexpected scanner scratch storage")
    sbom["run"] = (
        sbom["run"]
        .replace("--memory 768m", "--memory 2048m --env GOMEMLIMIT=704MiB")
        .replace(scratch, scratch.replace("67108864", "1409286144"))
    )
    # Stage the compressed database beside the downloaded copy. Scans run
    # separately without a network or this temporary-directory override.
    db["run"] = db["run"].replace(cache, "--env TMPDIR=/cache " + cache)


_ARCHIVE_SEAL = r"""[[ -f "$archive" && ! -L "$archive" ]]
chmod 0400 "$archive"
archive_hash="$(sha256sum < "$archive" | cut -d' ' -f1)"
[[ "$archive_hash" =~ ^[a-f0-9]{64}$ ]]
echo "SERVICE_ARCHIVE_SHA256=$archive_hash" >> "$GITHUB_ENV"
"""
_SCAN_COPY = r"""mkdir -m 0700 "$scan_root"
chmod 0700 "$scan_root"
archive="$RUNNER_TEMP/service-a.tar"
[[ -f "$archive" && ! -L "$archive" ]]
install -m 0444 -- "$archive" "$scan_root/service-image.tar"
actual="$(sha256sum < "$scan_root/service-image.tar" | cut -d' ' -f1)"
[[ "$actual" == "$SERVICE_ARCHIVE_SHA256" ]]"""


def _preserve_scan_archive(steps: dict[str, Any]) -> None:
    """Keep the compressed layer digests that a classic Docker save drops."""
    build = steps[_CLEAN.format("A")]
    export = steps["Export one immutable scanner input without daemon delegation"]
    verify = steps["Fail closed on SBOM and scanner evidence"]
    load = 'docker image load --input "$archive"'
    save = (
        'mkdir -p "$scan_root"\nchmod 0700 "$scan_root"\n'
        'docker image save --output "$scan_root/service-image.tar" "$SERVICE_IMAGE_A"'
    )
    summary = '  --container-summary "$EVIDENCE_DIR/container-summary.json"'
    manifest = 'echo "SERVICE_MANIFEST_DIGEST=$manifest_digest" >> "$GITHUB_ENV"'
    for step, token in (
        (build, load),
        (export, save),
        (export, manifest),
        (verify, summary),
    ):
        if step["run"].count(token) != 1:
            raise ValueError("unexpected image archive handoff")
    build["run"] = build["run"].replace(load, _ARCHIVE_SEAL + load)
    # Require one complete hex digest before exporting its value to later steps.
    export["run"] = (
        export["run"]
        .replace(save, _SCAN_COPY)
        .replace(
            manifest,
            '[[ "$manifest_digest" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1\n' + manifest,
        )
    )
    verify["run"] = verify["run"].replace(
        summary,
        '  --scan-archive "$SCAN_ROOT/service-image.tar" \\\n'
        '  --scan-build "$EVIDENCE_DIR/build-a-metadata.json" \\\n' + summary,
    )


def _scanner_inputs(steps: dict[str, Any]) -> None:
    """Bind only the files each scanner can read below the 0700 host root.

    Docker resolves each source on the host. The scanner needs no search
    permission on the host directory, and --mount refuses a missing input.
    """
    parent = '--volume "$SCAN_ROOT:/scan:ro"'
    image = "service-image.tar"
    policy = "empty.trivyignore"
    expected = [(image,), (policy,), (image, policy), (image, policy)]
    scans = [step for step in steps.values() if parent in step["run"]]
    if len(scans) != len(expected):
        raise ValueError("unexpected service scanner count")
    for step, names in zip(scans, expected, strict=True):
        script = step["run"]
        used = tuple(n for n in (image, policy) if f"/scan/{n}" in script)
        if (
            used != names
            or script.count(parent) != 1
            or "--user 65532:65532" not in script
            or "--network none" not in script
            or "--read-only" not in script
        ):
            raise ValueError("unexpected service scanner inputs or isolation")
        mounts = " \\\n  ".join(
            f'--mount "type=bind,src=$SCAN_ROOT/{n},dst=/scan/{n},readonly"'
            for n in names
        )
        step["run"] = script.replace(parent, mounts)


def _full_license_scan(application: str) -> str:
    """Repeat the isolated scan with OS packages and interpreter files included."""
    opening = "--pkg-types library \\\n  --license-full \\\n"
    skipped = "".join(
        f"  --skip-dirs /{name} \\\n"
        for name in (
            "bin",
            "home",
            "lib",
            "lib64",
            "root",
            "run",
            "sbin",
            "tmp",
            "usr",
            "var",
        )
    )
    report = '"$EVIDENCE_DIR/trivy-image-license.json"'
    if application.count(opening + skipped) != 1 or application.count(report) != 1:
        raise ValueError("unexpected application license scanner settings")
    complete = application.replace(
        opening + skipped, "--pkg-types os,library \\\n  --license-full \\\n"
    )
    if "--skip-dirs" in complete:
        raise ValueError("the complete license scan must include every directory")
    return complete.replace(report, '"$EVIDENCE_DIR/trivy-image-full-license.json"')


def adapt_service(job: dict[str, Any], prefix: str, revision: str, tree: str) -> None:
    """Bind sources, build labels and scans to one reproducible service commit.

    Check the original import, service patch and supported worker in order.
    Build and scan one local child with only the Dockerfile changed.
    """
    for step in job["steps"]:
        if step.get("uses", "").startswith("docker/setup-buildx-action@"):
            # v4 removed the Docker CLI alias. All builds use buildx explicitly.
            step["with"].pop("install", None)
    steps = {step["name"]: step for step in job["steps"] if "run" in step}
    for suffix in ("A", "B"):
        step = steps[_CLEAN.format(suffix)]
        step["run"] = _clean(step["run"], suffix)
    for step in steps.values():
        step["run"] = step["run"].replace("$GITHUB_SHA", "$SERVICE_REVISION")
    bind = steps["Establish deterministic build and secret-canary inputs"]
    bind["run"] += (
        _BIND.replace("@REVISION@", oid(revision))
        .replace("@TREE@", oid(tree))
        .replace("@IMAGE@", oid(REVISION))
        .replace("@IMAGE_TREE@", oid(TREE))
    )
    # Only the CAS initializer can create its root and integrity marker.
    # A pre-existing empty root is correctly treated as an interrupted store.
    runtime = steps["Exercise the exact default Compose service profile"]
    runtime["name"] = "Exercise read-only Compose service with a mounted test key"
    runtime["run"] = _compose(runtime["run"])
    mount = "$GITHUB_WORKSPACE/" + prefix
    scan = steps["Scan repository including fixed, unfixed, and suppressed findings"]
    verify = steps["Fail closed on SBOM and scanner evidence"]
    verify["id"] = "verified_scans"
    job["steps"].insert(
        job["steps"].index(verify) + 1,
        {
            "name": "Count scanner findings without exposing report contents",
            "if": "failure() && steps.verified_scans.outcome == 'failure'",
            "shell": "bash",
            "timeout-minutes": 1,
            "run": (
                "set -euo pipefail\nulimit -v 1048576\n"
                'python -I -B "$GITHUB_WORKSPACE/foundry_build/scan_totals.py"\n'
            ),
        },
    )
    _preserve_scan_archive(steps)
    _scanner_inputs(steps)
    _scanner_scratch(steps)
    sbom = steps["Generate source- and image-bound SPDX 2.3 SBOM"]
    catalogers = "--select-catalogers dpkg,python"
    if sbom["run"].count(catalogers) != 1:
        raise ValueError("unexpected service SBOM catalogers")
    sbom["run"] = sbom["run"].replace(catalogers, "--select-catalogers dpkg,apk,python")
    # Trivy reads /etc/os-release to identify the image. The library scan
    # must carry the same OS identity as the image vulnerability scan.
    licenses = steps[
        "Scan the locked application dependency boundary for full licenses"
    ]
    exclusion = "  --skip-dirs /etc \\\n"
    if licenses["run"].count(exclusion) != 1:
        raise ValueError("unexpected service license scan scope")
    licenses["run"] = licenses["run"].replace(exclusion, "")
    job["steps"].insert(
        job["steps"].index(verify),
        {
            **licenses,
            "name": "Check the complete runtime license inventory",
            "run": _full_license_scan(licenses["run"]),
        },
    )
    # Keep the scoped application scan intact. The verifier compares both
    # original reports against the same image, file digests and SPDX inventory.
    license_arg = '  --image-license-scan "$EVIDENCE_DIR/trivy-image-license.json"'
    if verify["run"].count(license_arg) != 1:
        raise ValueError("unexpected license verification arguments")
    verify["run"] = verify["run"].replace(
        license_arg,
        license_arg + " \\\n  --image-full-license-scan "
        '"$EVIDENCE_DIR/trivy-image-full-license.json"'
        " \\\n  --internal-license-review "
        '"$GITHUB_WORKSPACE/provenance/service-image-licenses.json"',
    )
    # Check the historical identity after the complete, fresh pair and scans.
    verify["run"] += (
        '\ncd "$GITHUB_WORKSPACE"\n'
        "python -B -m foundry_build.service_recipe --check-image "
        '"$EVIDENCE_DIR/container-summary.json"\n'
    )
    if any(step["run"].count(mount) != 1 for step in (scan, verify)):
        raise ValueError("unexpected service scan root")
    scan["run"] = _SCAN.replace("@BRANCH@", BRANCH) + scan["run"].removeprefix(
        "set -euo pipefail\n"
    )
    # Run the verifier, test runner, canary checks and scanner over the same
    # derived files, leaving the original package checkout untouched.
    prepared = False
    for step in job["steps"]:
        if prepared and "run" in step:
            command = step["run"].removeprefix("set -euo pipefail\n")
            step["run"] = 'set -euo pipefail\ncd "$SERVICE_SOURCE"\n' + command.replace(
                mount, "$SERVICE_SOURCE"
            )
        if step is bind:
            prepared = True
    job["steps"].insert(
        job["steps"].index(bind) + 1,
        {
            "name": "Test the derived service and its source-bound measurements",
            "shell": "bash",
            "run": 'bash "$GITHUB_WORKSPACE/foundry_build/check_service.sh"',
        },
    )
