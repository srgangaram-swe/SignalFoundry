"""Keep the clean builds, runtime and scanner on one content identity."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from foundry_build.service_image import adapt_service
from foundry_build.workflows import generate, relocate

ROOT = Path(__file__).resolve().parents[1]


def test_archive_identity_and_full_verification() -> None:
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    scripts = {step["name"]: step["run"] for step in job["steps"] if "run" in step}
    for suffix in "AB":
        step = scripts[f"Build clean service image {suffix} without cache"]
        assert f"service-{suffix.lower()}.tar" in step
        assert f"build-{suffix.lower()}-metadata.json" in step
        assert "--no-cache" in step and "--pull" in step
        assert "--load" not in step
        assert "type=docker,oci-mediatypes=true,dest=$archive" in step
        assert "rewrite-timestamp=true" in step
        assert 'docker image load --input "$archive"' in step
        assert '--file "$SERVICE_RECIPE"' in step
        assert step.count(f"$SERVICE_IMAGE_{suffix}") == 3
        assert "import quant_platform.service.entrypoint" in step
    combined = "\n".join(scripts.values())
    assert "$GITHUB_SHA" not in combined
    assert combined.count('--source-revision "$SERVICE_REVISION"') == 2
    assert '--repository-root "$SERVICE_SOURCE"' in combined
    assert '"$scan_checkout:/workspace:ro"' in combined
    assert "docker image tag" in combined
    runtime = scripts["Exercise read-only Compose service with a mounted test key"]
    assert "registry-digest-key: !override" in runtime
    assert 'sudo chown 10001:10001 "$canary_dir/key"' in runtime
    assert 'sudo chmod 0400 "$canary_dir/key"' in runtime
    assert 'rm -f "$canary_dir/key" "$canary_dir/source.yml"' in runtime
    assert 'SIGNALATTICE_REGISTRY_DIGEST_KEY="$SERVICE_SECRET_CANARY"' not in runtime
    assert "hmac.compare_digest(secret,expected)" in runtime
    assert "PRAGMA journal_mode=DELETE" not in runtime
    assert runtime.count("?mode=ro") == 2
    assert 'connection.execute("BEGIN EXCLUSIVE")' in runtime
    assert "WAL recovery failed" in runtime
    assert (
        "raise RuntimeError" in runtime and 'ready_code != "registry_busy"' in runtime
    )
    assert "test -f" in runtime and "runtime-saturation.json" in runtime
    assert 'docker compose -f docker-compose.yml -f "$canary_dir/source.yml"' in runtime
    assert 'mkdir -m 0700 "$runtime_root/registry"' in runtime
    assert '"/state/cas"' in runtime or "'/state/cas'" in runtime
    assert "store.initialize()" in runtime
    assert '"$runtime_root/cas"' not in runtime.split("compose()")[0]
    for command in ("container", "runtime", "scans"):
        assert f"verify_service_container.py {command}" in combined
    assert "service.spdx.json" in combined
    assert "--show-suppressed" in combined


@pytest.mark.parametrize(
    "token", ["--pull", "--load", "docker buildx", "/workspace:ro", "trap cleanup EXIT"]
)
def test_unreviewed_recipe_or_mount_changes_fail(token: str) -> None:
    file = ROOT / "packages/signalattice/.github/workflows/service-security.yml"
    source = yaml.safe_load(file.read_text())["jobs"]["service-supply-chain"]
    job = relocate("signalattice", source)
    for step in job["steps"]:
        if "run" in step:
            replacement = "unexpected" if token != "/workspace:ro" else "$invalid"
            step["run"] = step["run"].replace(
                token if token != "/workspace:ro" else "$GITHUB_WORKSPACE", replacement
            )
    with pytest.raises(ValueError, match="unexpected"):
        adapt_service(job, "packages/signalattice")


def test_recipe_is_pinned_and_only_makes_source_directories_searchable(
    tmp_path: Path,
) -> None:
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    step = next(
        s["run"]
        for s in job["steps"]
        if s.get("name", "").startswith("Establish deterministic")
    )
    path = ROOT / "packages/signalattice/Dockerfile"
    fragment = step.split("<<'PY'\n")[-1].split("\nPY\n")[0]
    original = path.read_bytes()
    recipe = tmp_path / "Service.Dockerfile"
    command = [sys.executable, "-I", "-c", fragment, str(recipe)]
    subprocess.run(command, cwd=path.parent, check=True, timeout=5)
    derived = recipe.read_bytes()
    delta = b" \\\n    && find /app/src -type d -exec chmod 0555 {} +"
    assert derived.count(delta) == 1 and derived.replace(delta, b"") == original
    (tmp_path / "Dockerfile").write_bytes(original + b"\n")
    denied = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=5)
    assert denied.returncode != 0 and b"unreviewed service recipe" in denied.stderr
