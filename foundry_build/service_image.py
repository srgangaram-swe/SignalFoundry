"""Export OCI layers in archives accepted by the classic Docker image store.

The service verifier compares BuildKit's metadata against Docker's *actual* image
IDs. Load those same archives, rather than building a separate test image or
rewriting a digest. Refuse a changed source workflow until it has been reviewed.
"""

from __future__ import annotations

from typing import Any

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
  --entrypoint python "$@TAG@" -c 'import quant_platform.service.entrypoint'
"""
)
_BIND = r"""revision="$(git rev-parse --verify HEAD)"
[[ "$revision" =~ ^[a-f0-9]{40}$ ]]
echo "SERVICE_REVISION=$revision" >> "$GITHUB_ENV"
recipe="$RUNNER_TEMP/Service.Dockerfile"
python3 -I - "$recipe" <<'PY'
import hashlib, pathlib, sys
source = pathlib.Path("Dockerfile").read_bytes()
before = "56dd78cb1bd8b1e05f3d3d911a80757642ecd8ed6965353e10a7c66abfbb20f3"
after = "2e40da36970cb66b9a3c4968afa77e16641919e353f7903381aee8e1702d0249"
last = b"    && chmod -R go-w /opt/venv /app/src"
fix = b" \\\n    && find /app/src -type d -exec chmod 0555 {} +"
recipe = source.replace(last, last + fix)
hashes = hashlib.sha256(source).hexdigest(), hashlib.sha256(recipe).hexdigest()
if hashes != (before, after):
    sys.exit("unreviewed service recipe")
with open(sys.argv[1], "xb") as file:
    file.write(recipe)
print("Upstream and assembly Dockerfile SHA256:", before, after)
PY
echo "SERVICE_RECIPE=$recipe" >> "$GITHUB_ENV"
"""
_SCAN = r"""scan_checkout="$RUNNER_TEMP/service-source"
git clone --quiet --no-local --no-tags --single-branch . "$scan_checkout"
git -C "$scan_checkout" remote set-url origin "$(git remote get-url origin)"
[[ "$(git -C "$scan_checkout" rev-parse HEAD)" == "$SERVICE_REVISION" ]]
[[ -z "$(git -C "$scan_checkout" status --porcelain --untracked-files=all)" ]]
echo "SERVICE_SOURCE=$scan_checkout" >> "$GITHUB_ENV"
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
    # The 0444 source COPY must leave parent directories searchable by UID
    # 10001. Bind both recipes and change directory permissions only.
    build = invocation + ' --file "$SERVICE_RECIPE"' + rest
    return (
        "set -euo pipefail\n"
        f'archive="$RUNNER_TEMP/service-{suffix.lower()}.tar"\n'
        + build.replace(_LOAD, _EXPORT.replace("@TAG@", tag))
    )


def adapt_service(job: dict[str, Any], prefix: str) -> None:
    """Bind sources, build labels and scans to the package's verified Git HEAD.

    A package-local .git file points outside a container's mount namespace.
    Scan a clean, independent clone of that commit, with its own object store.
    The original verifier still checks both scanner metadata and checkout state.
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
    bind["run"] += _BIND
    # Only the CAS initializer can create its root and integrity marker.
    # A pre-existing empty root is correctly treated as an interrupted store.
    runtime = steps["Exercise the exact default Compose service profile"]
    runtime["name"] = "Exercise read-only Compose service with a mounted test key"
    runtime["run"] = _compose(runtime["run"])
    mount = "$GITHUB_WORKSPACE/" + prefix
    scan = steps["Scan repository including fixed, unfixed, and suppressed findings"]
    verify = steps["Fail closed on SBOM and scanner evidence"]
    if any(step["run"].count(mount) != 1 for step in (scan, verify)):
        raise ValueError("unexpected service scan root")
    scan["run"] = (
        "set -euo pipefail\n" + _SCAN + scan["run"].replace(mount, "$scan_checkout")
    )
    verify["run"] = verify["run"].replace(mount, "$SERVICE_SOURCE")
