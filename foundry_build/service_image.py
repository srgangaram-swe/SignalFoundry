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
"""
)
_BIND = r"""revision="$(git rev-parse --verify HEAD)"
[[ "$revision" =~ ^[a-f0-9]{40}$ ]]
echo "SERVICE_REVISION=$revision" >> "$GITHUB_ENV"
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
    build = invocation + rest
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
    if runtime["run"].count(_SKELETON) != 1:
        raise ValueError("unexpected service state initialization")
    runtime["run"] = runtime["run"].replace(_SKELETON, _FRESH)
    mount = "$GITHUB_WORKSPACE/" + prefix
    scan = steps["Scan repository including fixed, unfixed, and suppressed findings"]
    verify = steps["Fail closed on SBOM and scanner evidence"]
    if any(step["run"].count(mount) != 1 for step in (scan, verify)):
        raise ValueError("unexpected service scan root")
    scan["run"] = (
        "set -euo pipefail\n" + _SCAN + scan["run"].replace(mount, "$scan_checkout")
    )
    verify["run"] = verify["run"].replace(mount, "$SERVICE_SOURCE")
