"""Keep the clean builds, runtime and scanner on one content identity."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from foundry_build import scan_totals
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
        assert "sys.version_info[:3] != (3, 13, 18)" in step
    combined = "\n".join(scripts.values())
    assert "foundry_build/check_service.sh" in combined
    assert "$GITHUB_SHA" not in combined
    assert combined.count('--source-revision "$SERVICE_REVISION"') == 2
    assert '--repository-root "$SERVICE_SOURCE"' in combined
    assert combined.count('"$SERVICE_SOURCE:/workspace:ro"') == 3
    assert '"$(git rev-parse HEAD)" == "$SERVICE_REVISION"' in combined
    assert "git status --porcelain --untracked-files=all" in combined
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
    assert "tasks = burst(24)" in runtime and "SUBMITTED = 48" in runtime
    assert "tasks.extend(burst(SUBMITTED - len(tasks)))" in runtime
    assert "any(task.done() for task in tasks)" in runtime
    assert "peak < 26" in runtime and "peak > 60" in runtime
    assert 'set(counts) != {"429", "503"}' in runtime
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


def test_scan_counts_are_diagnostic_and_never_log_report_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]["steps"]
    verify = next(
        i for i, step in enumerate(steps) if step.get("id") == "verified_scans"
    )
    assert "verify_service_container.py scans" in steps[verify]["run"]
    assert "continue-on-error" not in steps[verify]
    assert (
        steps[verify + 1]["if"]
        == "failure() && steps.verified_scans.outcome == 'failure'"
    )
    assert "scan_totals.py" in steps[verify + 1]["run"]
    assert (
        "if" not in steps[verify + 2] and "upload-artifact" in steps[verify + 2]["uses"]
    )
    private = "never-echo-this"
    report = tmp_path / "trivy-repository.json"
    report.write_text(
        json.dumps(
            {
                "SchemaVersion": 2,
                "Results": [
                    {
                        "Target": private,
                        "Secrets": [{"Match": private}],
                        "Vulnerabilities": [
                            {"Severity": "HIGH", "FixedVersion": private},
                            {"Severity": "CRITICAL"},
                            {"Severity": "LOW", "FixedVersion": private},
                        ],
                        "Misconfigurations": [
                            {"Severity": "CRITICAL", "Status": "PASS"},
                            {"Severity": "HIGH", "Message": private},
                        ],
                        "ExperimentalModifiedFindings": [{}],
                        "Licenses": [{}],
                    }
                ],
            }
        )
    )
    assert scan_totals.counts(report) == {
        "high": 1,
        "critical": 1,
        "with_fix": 1,
        "secrets": 1,
        "config_high_or_critical": 1,
        "license_notices": 1,
        "exceptions": 0,
        "modified": 1,
    }
    (tmp_path / "trivy-image.json").symlink_to(report)
    (tmp_path / "trivy-image-license.json").write_text(private)
    (tmp_path / "trivy-image-full-license.json").write_bytes(report.read_bytes())
    scan_totals.describe(tmp_path)
    captured = capsys.readouterr()
    assert captured.out.count("unavailable") == 2
    assert "Scan counts for image-full-license" in captured.out
    assert private not in captured.out and captured.err == ""
    for invalid in (
        {},
        {"SchemaVersion": 1, "Results": [{}]},
        {"SchemaVersion": 2, "Results": [{"Secrets": private}]},
    ):
        report.write_text(json.dumps(invalid))
        with pytest.raises((ValueError, KeyError)):
            scan_totals.counts(report)
    monkeypatch.setattr(scan_totals, "_MAX_BYTES", 3)
    with pytest.raises(ValueError):
        scan_totals.counts(report)


def test_nonroot_scanners_receive_only_required_readonly_files() -> None:
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    scripts = [step["run"] for step in job["steps"] if "run" in step]
    export = next(s for s in scripts if "SCAN_ROOT=" in s)
    assert 'chmod 0700 "$scan_root"' in export
    assert (
        'chmod 0444 "$scan_root/service-image.tar" "$scan_root/empty.trivyignore"'
        in export
    )
    readers = [s for s in scripts if "$SCAN_ROOT" in s]
    assert len(readers) == 6
    *scans, check = readers
    assert len(scans) == 5
    assert "verify_service_container.py scans" in check
    assert '--scan-archive "$SCAN_ROOT/service-image.tar"' in check
    assert '--scan-build "$EVIDENCE_DIR/build-a-metadata.json"' in check
    assert "docker image save" not in export
    assert 'archive="$RUNNER_TEMP/service-a.tar"' in export
    assert '[[ "$actual" == "$SERVICE_ARCHIVE_SHA256" ]]' in export
    first = next(step for step in scripts if "dest=$archive" in step)
    assert first.index('sha256sum < "$archive"') < first.index("docker image load")
    assert first.count("SERVICE_ARCHIVE_SHA256=") == 1
    assert "--select-catalogers dpkg,apk,python" in scans[0]
    assert "--pkg-types library" in scans[3] and "--license-full" in scans[3]
    assert "--skip-dirs /etc" not in scans[3]
    assert "--skip-dirs /opt" not in scans[3]
    assert "--skip-dirs /" not in scans[2]
    assert "--skip-dirs /usr" in scans[3]
    assert "--skip-dirs" not in scans[4]
    assert "--pkg-types os,library" in scans[4]
    assert "--license-full" in scans[4]
    for command in scans[3:]:
        assert "--severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL" in command
        assert "--show-suppressed" in command and "--offline-scan" in command
    verify = next(s for s in scripts if "verify_service_container.py scans" in s)
    assert (
        "--image-full-license-scan "
        '"$EVIDENCE_DIR/trivy-image-full-license.json"' in verify
    )
    assert (
        "--internal-license-review "
        '"$GITHUB_WORKSPACE/provenance/service-image-licenses.json"' in verify
    )
    assert "--memory 2048m --env GOMEMLIMIT=704MiB" in scans[0]
    assert "--tmpfs /tmp:rw,noexec,nosuid,nodev,size=1409286144," in scans[0]
    fetch = next(s for s in scripts if "--download-db-only" in s)
    assert '--env TMPDIR=/cache --volume "$RUNNER_TEMP/trivy-cache:/cache"' in fetch
    assert all("TMPDIR=/cache" not in s and "--memory 1g" in s for s in scans[1:])
    for script in scans:
        assert '--volume "$SCAN_ROOT' not in script
        assert "--user 65532:65532" in script and "--network none" in script
        assert "--read-only" in script and "--cap-drop ALL" in script
        assert "docker.sock" not in script
        for name, required in (
            ("service-image.tar", "filesystem" not in script),
            ("empty.trivyignore", "TRIVY_IMAGE" in script),
        ):
            mount = (
                f'--mount "type=bind,src=$SCAN_ROOT/{name},dst=/scan/{name},readonly"'
            )
            assert script.count(mount) == int(required)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True, timeout=5)


@pytest.mark.parametrize(
    "token",
    [
        "--pull",
        "--load",
        "docker buildx",
        "/workspace:ro",
        "trap cleanup EXIT",
        "$SCAN_ROOT:/scan:ro",
        "--user 65532:65532",
        "/scan/empty.trivyignore",
        "--memory 768m",
        "--pkg-types library",
        "--skip-dirs /usr",
        "--image-license-scan",
        "docker image save",
        "--container-summary",
    ],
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
        adapt_service(job, "workers/signalattice", "d" * 40, "1" * 40)


def test_recipe_delta_and_both_service_fixes_are_pinned(
    tmp_path: Path,
) -> None:
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    step = next(
        s["run"]
        for s in job["steps"]
        if s.get("name", "").startswith("Establish deterministic")
    )
    patch = ROOT / "foundry_build/signalattice-service.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() in step
    assert patch.read_text().split()[1] in step
    files = {
        "Dockerfile": (
            "888803c0b8d9c5efa5c7403d0f99cc6d" "e6ab8afa1734e48b385d68809b197f4f"
        ),
        "src/quant_platform/service/server.py": (
            "7de21476f58c3de5eb1af92163093a3a" "e160f4a10be405afd6c4f3e648af5992"
        ),
        "src/quant_platform/tracking/registry.py": (
            "02589bd3c3b1f9220f77c1ae8b094f40" "2e487486211a2b94a5f006ea4d730272"
        ),
    }
    assert patch.read_text().count("diff --git ") == len(files)
    for name in files:
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / "packages/signalattice" / name, target)
    original = (tmp_path / "Dockerfile").read_bytes()
    command = ["git", "apply", "--no-index", "--whitespace=error", str(patch)]
    subprocess.run(command, cwd=tmp_path, check=True, timeout=5)
    for name, expected in files.items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == expected
    derived = (tmp_path / "Dockerfile").read_bytes()
    delta = b" \\\n    && find /app/src -type d -exec chmod 0555 {} +"
    old = b"67a1e1f215ccda113cfc024e8639049257e88f273898f595b61476d128d387e8"
    new = b"e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7"
    assert original.count(old) == derived.count(new) == 2
    expected = original.replace(old, new).replace(
        b"# Immutable references were resolved from the official Docker Hub and GHCR\n"
        b"# repositories on 2026-08-09. Tags remain only as human-readable provenance;",
        b"# Python 3.13.18 was verified on Docker Hub on 2026-12-28. Other references\n"
        b"# retain their 2026-08-09 provenance. Tags are for human review only and",
    )
    assert derived.count(delta) == 1 and derived.replace(delta, b"") == expected
    denied = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=5)
    assert denied.returncode != 0 and b"patch does not apply" in denied.stderr


def test_archived_service_measurement_and_image_are_pinned(
    tmp_path: Path,
) -> None:
    from foundry_build.archive_checks import EVIDENCE, service

    reference = EVIDENCE / "qualification"
    source = reference / "service.json"
    assert len(service(source)) == 7
    assert (reference / "service.png").stat().st_size > 20_000
    stale = tmp_path / "changed.json"
    stale.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError, match="measurement"):
        service(stale)
    actual = hashlib.sha256((reference / "service.png").read_bytes()).hexdigest()
    assert actual in (ROOT / "docs/qualification.md").read_text()
    subprocess.run(
        ["bash", "-n", ROOT / "foundry_build/check_service.sh"], check=True, timeout=5
    )
