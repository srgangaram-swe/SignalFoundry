"""A second build day must change neither the image inputs nor their identity."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from foundry_build import service_recipe
from foundry_build.git import AssemblyError, git, resolve
from foundry_build.workflows import generate

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "workers/signalattice"
EPOCH = "1798660800"
DAY = b"20817"


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("image inputs").resolve()
    service_recipe.build(ROOT, work)
    return work / "service-source"


@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_generated_job_reconstructs_the_local_scan_branch(
    source: Path, tmp_path: Path, mask: int
) -> None:
    work = tmp_path.resolve()
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    script = next(
        step["run"]
        for step in job["steps"]
        if step.get("name", "").startswith("Establish deterministic")
    )
    # Execute the actual checkout part of the job without creating its canary.
    start = script.index('service_parent="$RUNNER_TEMP/service-build"')
    output = work / "env"
    parent = resolve(WORKER, "HEAD")
    assert git(WORKER, "show", "-s", "--format=%ct").strip() == EPOCH.encode()
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script[start:]],
        cwd=WORKER,
        check=True,
        umask=mask,
        timeout=60,
        env={
            "PATH": (
                f"{Path(sys.executable).parent}:{os.defpath}"
                ":/sbin:/usr/local/bin:/opt/homebrew/bin"
            ),
            "HOME": str(work),
            "GITHUB_WORKSPACE": str(ROOT),
            "GITHUB_ENV": str(output),
            "RUNNER_TEMP": str(work),
            "source_date_epoch": EPOCH,
        },
    )
    other = work / "service-build/service-source"
    assert source.stat().st_mode & 0o777 == 0o700
    assert other.parent.stat().st_mode & 0o777 == 0o700
    assert other.stat().st_mode & 0o777 == 0o755
    # Force an index refresh opportunity without changing a tracked byte.
    os.utime(other / "Dockerfile", (1_700_000_000, 1_700_000_000))
    assert _can_scan(other)
    for name in ("HEAD", "config", "index", "refs/heads/build/service-image"):
        path = other / ".git" / name
        assert path.is_file() and path.stat().st_mode & 0o004
        while path.parent != other:
            path = path.parent
            assert path.stat().st_mode & 0o001
    # UID 65532 sees the read-only bind starting at the child, not its parent.
    for path in [other, *other.rglob("*")]:
        if ".git" in path.relative_to(other).parts:
            continue
        assert not path.is_symlink()
        need = 0o005 if path.is_dir() else 0o004
        assert path.stat().st_mode & (need | 0o022) == need, path
    assert output.read_text().splitlines() == [
        f"SERVICE_SOURCE={other}",
        f"SERVICE_REVISION={service_recipe.REVISION}",
        f"SERVICE_RECIPE={other}/Dockerfile",
    ]
    for folder in [source, other]:
        assert resolve(folder, "HEAD^") == parent
        assert resolve(folder, "HEAD^{tree}") == service_recipe.TREE
        assert resolve(folder, "HEAD") == service_recipe.REVISION
        assert git(folder, "branch", "--show-current") == b"build/service-image\n"
        assert resolve(folder, "refs/heads/dev") == parent
        assert resolve(folder, "refs/remotes/origin/dev") == parent
        assert git(folder, "diff", "--name-only", "HEAD^", "HEAD") == b"Dockerfile\n"
        assert git(folder, "config", "protocol.allow") == b"never\n"
        assert git(folder, "remote", "get-url", "--push", "origin") == (
            b"disabled://offline\n"
        )
        assert git(folder, "status", "--porcelain", "--ignored") == b""
    assert resolve(WORKER, "HEAD") == parent
    assert not git(WORKER, "diff", "HEAD", "--", "Dockerfile")
    # Skipping the optional index write must still reject a real change.
    (other / "Dockerfile").write_bytes(b"changed after the build\n")
    assert not _can_scan(other)


def _can_scan(folder: Path) -> bool:
    """Exercise the real scan checks up to the container boundary."""
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    scan = next(
        s["run"]
        for s in job["steps"]
        if s.get("name", "").startswith("Scan repository")
    )
    preflight, command = scan.split("docker run --rm", 1)
    assert '--volume "$SERVICE_SOURCE:/workspace:ro"' in command

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", preflight],
        env={
            "HOME": str(folder.parent),
            "PATH": f"{os.defpath}:/usr/local/bin:/opt/homebrew/bin",
            "SERVICE_SOURCE": str(folder),
            "SERVICE_REVISION": service_recipe.REVISION,
        },
        umask=0o077,
        capture_output=True,
        timeout=10,
    )
    return result.returncode == 0


def test_scan_requires_the_build_branch_even_with_the_right_commit(
    tmp_path: Path,
) -> None:
    work = tmp_path.resolve()
    service_recipe.build(ROOT, work)
    folder = work / "service-source"
    assert _can_scan(folder)
    git(folder, "branch", "-m", "other")
    assert resolve(folder, "HEAD") == service_recipe.REVISION
    assert not _can_scan(folder)
    git(folder, "switch", "--detach", "HEAD")
    assert not _can_scan(folder)


def test_refuse_existing_or_redirected_destination(tmp_path: Path) -> None:
    work = tmp_path.resolve()
    linked = work / "linked"
    linked.symlink_to(work, target_is_directory=True)
    with pytest.raises(AssemblyError, match="unsafe-service-scratch"):
        service_recipe.build(ROOT, linked)
    target = work / "service-source"
    target.mkdir()
    marker = target / "keep"
    marker.write_text("previous build")
    with pytest.raises(AssemblyError, match="service-source-unavailable"):
        service_recipe.build(ROOT, work)
    assert list(target.iterdir()) == [marker]
    assert marker.read_text() == "previous build"


@pytest.mark.parametrize(
    ("pin", "cause"),
    [
        ("PATCH", "unexpected-service-patch"),
        ("BEFORE", "unexpected-service-input"),
        ("AFTER", "unexpected-service-output"),
        ("TREE", "unexpected-service-tree"),
        ("REVISION", "unexpected-service-revision"),
    ],
)
def test_drift_cannot_publish_a_new_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str, cause: str
) -> None:
    work = tmp_path.resolve()
    parent = resolve(WORKER, "HEAD")
    monkeypatch.setattr(service_recipe, pin, "a" * len(getattr(service_recipe, pin)))
    with pytest.raises(AssemblyError, match=cause):
        service_recipe.build(ROOT, work)
    assert resolve(WORKER, "HEAD") == parent
    if pin == "PATCH":
        assert not (work / "service-source").exists()
    else:
        assert resolve(work / "service-source", "HEAD") == parent


def test_clone_rejects_an_unexpected_parent(tmp_path: Path) -> None:
    with pytest.raises(AssemblyError, match="unexpected-service-parent"):
        service_recipe._clone(WORKER, tmp_path.resolve() / "copy", "a" * 40)


def test_untracked_or_ignored_bytes_stop_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = service_recipe._snapshot

    def inject(folder: Path, parent: str) -> None:
        cache = folder / ".venv"
        cache.mkdir()
        (cache / "extra").write_text("outside tree")
        snapshot(folder, parent)

    monkeypatch.setattr(service_recipe, "_snapshot", inject)
    with pytest.raises(AssemblyError, match="service-source-drift"):
        service_recipe.build(ROOT, tmp_path.resolve())


@pytest.fixture
def day_tool(source: Path, tmp_path: Path):
    """Load the checked, build-only function. Never invoke its image entry point."""
    dockerfile = (source / "Dockerfile").read_text()
    tool = tmp_path / "fixture.py"
    start = dockerfile.split("COPY <<'PY' /source-day.py\n", 1)[1]
    tool.write_text(start.split("\nPY\n", 1)[0])
    return runpy.run_path(str(tool))


def test_normalize_before_copy_and_inside_the_user_layer(source: Path) -> None:
    dockerfile = (source / "Dockerfile").read_text()
    mount = "--mount=type=bind,from=service-updates,source=/source-day.py"
    assert dockerfile.count(mount + ",target=/source-day.py,ro") == 2
    base, runtime = dockerfile.split("COPY --from=service-python / /")
    assert base.index("apk_offline del") < base.index("/source-day.py klogd")
    assert base.index("/source-day.py klogd") < base.index("AS service-builder")
    command = runtime.split("# Match the non-login", 1)[1].split("\n\n", 1)[0]
    assert command.count("RUN ") == 1 and "RUN --network=none " + mount in command
    assert command.index("/usr/sbin/adduser") < command.index(
        "/source-day.py signalattice"
    )
    assert "-u 10001 -G signalattice" in command
    assert "/nonexistent -s /usr/sbin/nologin" in command


SYNTHETIC = b"fixture:!:18262:0:99999:7:::\n"


def _entry(name: str, day: bytes) -> bytes:
    return name.encode() + b":!:" + day + b":0:99999:7:::\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_four_day_fields_and_backup_across_midnight(
    day_tool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Substitute synthetic data and file handles. Only the two fixture files
    # below are opened. Exercise the exact code that writes five bytes.
    old = tmp_path / "before"
    table = tmp_path / "current"
    set_day = day_tool["set_day"]
    system = SYNTHETIC + _entry("klogd", DAY)
    service = system + _entry("signalattice", DAY)
    monkeypatch.setitem(
        set_day.__globals__,
        "STAGES",
        {
            "klogd": (_sha(SYNTHETIC), _sha(system)),
            "signalattice": (_sha(system), _sha(service)),
        },
    )

    def fixture(path: str, flags: int):
        if flags == os.O_RDONLY:
            assert path == "/etc/shadow-"
            return old.open("rb", buffering=0)
        assert flags == os.O_RDWR and path == "/etc/shadow"
        return table.open("r+b", buffering=0)

    monkeypatch.setitem(set_day.__globals__, "open_table", fixture)

    def layers(first: bytes, second: bytes, fix: bool):
        old.write_bytes(SYNTHETIC)
        table.write_bytes(SYNTHETIC + _entry("klogd", first))
        table.chmod(0o640)
        if fix:
            set_day("klogd", EPOCH)
        first_layer = table.read_bytes()
        old.write_bytes(first_layer)
        table.write_bytes(first_layer + _entry("signalattice", second))
        if fix:
            set_day("signalattice", EPOCH)
        assert table.stat().st_mode & 0o777 == 0o640
        return first_layer, old.read_bytes(), table.read_bytes()

    before, after = b"20819", b"20820"
    a, b = layers(before, before, False), layers(after, after, False)
    assert all(x != y for x, y in zip(a, b, strict=True))
    assert sum(data.count(before) for data in a) == 4
    for first, second in [(before, before), (after, after), (before, after)]:
        assert layers(first, second, True) == (system, system, service)

    old.write_bytes(SYNTHETIC)
    with pytest.raises(SystemExit, match="predecessor"):
        set_day("signalattice", EPOCH)
    assert table.read_bytes() == service


@pytest.mark.parametrize(
    "change",
    [
        b"",
        _entry("klogd", b"20820") * 2,
        _entry("klogd", b"20820").replace(b":!:", b"::"),
        _entry("klogd", b"20x20"),
        _entry("klogd", b"0820"),
        _entry("unexpected", b"20820"),
        _entry("klogd", b"20820").replace(b"99999", b"99998"),
        _entry("klogd", b"20820") + b"other\n",
    ],
)
def test_only_a_valid_day_can_change(day_tool, change: bytes) -> None:
    expected = _sha(SYNTHETIC + _entry("klogd", DAY))
    with pytest.raises(SystemExit, match="(locked system record|system records)"):
        day_tool["checked_day"](SYNTHETIC + change, "klogd", EPOCH, expected)


def test_refuse_different_stage_epoch_and_permissions(day_tool, tmp_path: Path) -> None:
    for user, epoch in [("klogd", "0"), ("other", EPOCH)]:
        with pytest.raises(SystemExit, match="stage or source time"):
            day_tool["checked_day"](SYNTHETIC, user, epoch, "")
    fixture = tmp_path / "table"
    fixture.write_bytes(SYNTHETIC)
    fixture.chmod(0o600)
    with pytest.raises(SystemExit, match="permissions or size"):
        day_tool["open_table"](fixture, os.O_RDWR)
    link = tmp_path / "link"
    link.symlink_to(fixture)
    with pytest.raises(OSError):
        day_tool["open_table"](link, os.O_RDWR)
    assert fixture.read_bytes() == SYNTHETIC


def test_manifest_pin_rejects_a_pair_that_agrees_on_the_wrong_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = ROOT / "docs/evidence/qualification/build-days.json"
    assert _sha(evidence.read_bytes()) == (
        "3f8ed8e7fe55b562dbdf2a4a81b48b966d890ee75f10915ba998d444ff6e59f4"
    )
    first, second, left, right, altered = json.loads(evidence.read_bytes())["builds"]

    def differences(a, b):
        pairs = zip(a["layers"], b["layers"], strict=True)
        return [i for i, (x, y) in enumerate(pairs, 1) if x != y]

    assert first["guest_utc"] == left["guest_utc"] == "2027-01-01"
    assert second["guest_utc"] == right["guest_utc"] == "2027-01-02"
    assert differences(first, second) == [1, 2]
    assert len(left["layers"]) == 8 and not differences(left, right)
    assert differences(left, altered) == [5]
    for key in ("manifest", "config", "archive"):
        assert left[key] == right[key] and first[key] != second[key]
    summary = tmp_path / "container-summary.json"
    good = {
        "result": "passed",
        "source_revision": left["recipe"],
        "oci_manifest_digest": left["manifest"],
    }
    summary.write_text(json.dumps(good))
    monkeypatch.setattr(sys, "argv", ["recipe", "--check-image", str(summary)])
    service_recipe.main()
    for record in [
        [],
        {},
        {**good, "result": "failed"},
        {**good, "source_revision": first["recipe"]},
        {**good, "oci_manifest_digest": first["manifest"]},
        {**good, "oci_manifest_digest": altered["manifest"]},
    ]:
        summary.write_text(json.dumps(record))
        with pytest.raises(AssemblyError, match="service-calendar-drift"):
            service_recipe.main()


def test_manifest_diagnostic_never_prints_unchecked_input(tmp_path: Path) -> None:
    other = "sha256:" + "f" * 64
    summary = tmp_path / "container-summary.json"
    base = {"result": "passed", "source_revision": service_recipe.REVISION}
    for fields in [
        {"oci_manifest_digest": other},
        {},
        {"oci_manifest_digest": [other]},
        {"oci_manifest_digest": other + "\n::warning::untrusted"},
    ]:
        summary.write_text(json.dumps({**base, **fields}))
        with pytest.raises(AssemblyError) as failure:
            service_recipe.check_image(summary)
        error = failure.value
        assert str(error) == "service-calendar-drift"
        actual = (
            other
            if fields.get("oci_manifest_digest") == other
            else "missing or invalid"
        )
        lines = traceback.format_exception_only(error)
        assert lines[-1] == (
            f"Expected manifest {service_recipe.MANIFEST}, received {actual}.\n"
        )
        assert "untrusted" not in "".join(lines)


def test_check_runs_after_both_clean_builds_and_the_full_scans() -> None:
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    token = 'service_recipe --check-image "$EVIDENCE_DIR/container-summary.json"'
    assert commands.count(token) == 1
    index = commands.index(token)
    prior = commands[:index]
    assert "service-a.tar" in prior and "service-b.tar" in prior
    assert "verify_service_container.py scans" in prior
    assert "--image-full-license-scan" in prior
    assert 'service_recipe --build-in "$service_parent"' in prior


def test_export_requires_the_whole_digest(tmp_path: Path) -> None:
    jobs = generate(ROOT)["jobs"]
    assert all(job.get("env") != {} for job in jobs.values())
    steps = jobs["signalattice-service-supply-chain"]["steps"]
    export = next(s["run"] for s in steps if "SCAN_ROOT=" in s.get("run", ""))
    part = export[export.index('[[ "$manifest_digest" =~') :]
    output = tmp_path / "checked"
    for candidate in ["", "sha256:" + "a" * 63, "sha256:" + "z" * 64, "bad\nvalue"]:
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", part],
            env={
                "manifest_digest": candidate,
                "GITHUB_ENV": str(output),
                "SERVICE_IMAGE_A": "service",
            },
            timeout=5,
        )
        assert result.returncode != 0 and not output.exists()
    value = service_recipe.MANIFEST
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", part],
        env={
            "manifest_digest": value,
            "GITHUB_ENV": str(output),
            "SERVICE_IMAGE_A": "service",
        },
        check=True,
        timeout=5,
    )
    assert output.read_text().splitlines() == [
        f"SERVICE_MANIFEST_DIGEST={value}",
        f"SERVICE_SBOM_IDENTITY=service@{value}",
    ]
