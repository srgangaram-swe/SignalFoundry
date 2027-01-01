"""Real offline builds and failure cases for the two supported worker identities."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.markers import Marker

from foundry_build import worker_locks as locks
from foundry_build import workers
from foundry_build.assembly import SOURCES
from foundry_build.git import AssemblyError, git, resolve
from signal_foundry import worker_build as runtime
from signal_foundry import worker_pins
from signal_foundry.boundary import FoundryError, package_identity
from signal_foundry.runner import Runner

ROOT = Path(__file__).resolve().parents[1]


def _inputs(root: Path, name: str) -> Path:
    dest = root / "provenance/workers" / name
    shutil.copytree(ROOT / "provenance/workers" / name, dest)
    shutil.copyfile(
        ROOT / "provenance/assembly.json", root / "provenance/assembly.json"
    )
    original = root / "packages" / name
    for file in locks.inputs(name):
        (original / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "packages" / name / file, original / file)
    return dest


@pytest.mark.parametrize("name", SOURCES)
def test_reconstruct_independently_and_reject_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Use the exact original Git objects. Only the disposable root and its
    # worker may change. No staged working tree or prior install is copied.
    root = tmp_path.resolve() / "clean"
    git(
        ROOT,
        "clone",
        "--quiet",
        "--local",
        "--no-hardlinks",
        "--no-checkout",
        str(ROOT),
        str(root),
    )
    git(
        root,
        "checkout",
        "HEAD",
        "--",
        "packages",
        "provenance/assembly.json",
        "foundry_build/signalattice-service.patch",
    )
    shutil.copytree(ROOT / "provenance/workers", root / "provenance/workers")
    expected = workers.recipe(root, name)
    with pytest.raises(FoundryError, match="storage_unavailable"):
        package_identity(root, name)
    with pytest.raises(FoundryError, match="storage_unavailable"):
        Runner(root, tmp_path.resolve() / "state").call(name, "catalog", {})
    worker = workers.build(root, name)
    assert worker == root / "workers" / name
    assert workers.build(root, name) == worker
    assert package_identity(root, name) == worker_pins.MANIFESTS[name]
    for ref, field in [
        ("HEAD", "revision"),
        ("HEAD^", "parent"),
        ("HEAD^{tree}", "tree"),
    ]:
        assert resolve(worker, ref) == expected[field]
    assert resolve(root / "packages" / name, "HEAD") == expected["original"]
    assert (
        git(worker, "remote", "get-url", "--push", "origin").strip()
        == b"disabled://offline"
    )
    assert git(worker, "config", "protocol.allow").strip() == b"never"
    assert not git(root, "diff", "HEAD", "--", "packages")
    assert git(worker, "diff", "--check", "HEAD^", "HEAD") == b""
    folder = root / "provenance/workers" / name
    for item in locks.inputs(name):
        assert (worker / item).read_bytes() == (folder / item).read_bytes()
    monkeypatch.setattr(workers, "__file__", str(root / "foundry_build/workers.py"))
    monkeypatch.setattr(sys, "argv", ["workers", name])
    assert workers.main() == 0
    edits = worker / "uv.lock"
    edits.write_text("# stale\n")
    with pytest.raises(FoundryError, match="worker_changed"):
        package_identity(root, name)
    with pytest.raises(AssemblyError, match="checkout-drift"):
        workers.build(root, name)
    with pytest.raises(SystemExit) as exc:
        workers.main()
    assert exc.value.code == 2
    assert edits.read_text() == "# stale\n"


@pytest.mark.parametrize(
    "file",
    [
        "source.patch",
        "pyproject.toml",
        "uv.lock",
        "web/package.json",
        "web/package-lock.json",
        "dependency-changes.json",
        "manifest.json",
    ],
)
def test_any_unreviewed_input_is_a_hard_failure(tmp_path: Path, file: str) -> None:
    root = tmp_path.resolve()
    directory = _inputs(root, "signalattice")
    with (directory / file).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(AssemblyError, match="worker-(recipe-drift|manifest)"):
        workers.recipe(root, "signalattice")
    if file == "manifest.json":
        with pytest.raises(FoundryError, match="worker_release"):
            package_identity(root, "signalattice")


@pytest.mark.parametrize("change", ["extra", "missing", "version", "hash"])
def test_dependency_delta_is_recomputed_even_if_its_hash_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    root = tmp_path.resolve()
    folder = _inputs(root, "alphaforge")
    changes = folder / workers.CHANGES
    content = json.loads(changes.read_bytes())
    if change == "missing":
        content.pop(next(iter(content)))
    elif change == "extra":
        content["python/unknown"] = {"before": None, "after": None}
    else:
        entry = next(v["before"] for v in content.values() if v["before"])
        if change == "version":
            entry["versions"] = ["999"]
        else:
            entry["sha256"] = "0" * 64
    changes.write_text(json.dumps(content))
    manifest = folder / "manifest.json"
    revised = json.loads(manifest.read_bytes())
    revised["inputs"][workers.CHANGES] = hashlib.sha256(
        changes.read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(revised))
    monkeypatch.setitem(
        worker_pins.MANIFESTS, "alphaforge", locks.digest(manifest.read_bytes())
    )
    with pytest.raises(AssemblyError, match="recipe-drift"):
        workers.recipe(root, "alphaforge")


def test_worker_recipe_rejects_symlinks_and_unsafe_build_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path.resolve()
    folder = _inputs(root, "alphaforge")
    (folder / "web").symlink_to(root)
    with pytest.raises(AssemblyError, match="unsafe-worker-recipe"):
        workers.recipe(root, "alphaforge")
    with pytest.raises(AssemblyError, match="invalid-worker-input"):
        locks.bounded(folder / "web")
    (folder / "web").unlink()
    monkeypatch.setattr(workers, "prepare", lambda *_: ROOT / "packages/alphaforge")
    target = root / "workers"
    target.symlink_to(root)
    with pytest.raises(AssemblyError, match="unsafe-worker-root"):
        workers.build(root, "alphaforge")
    target.unlink()
    held = target / ".alphaforge.reservation"
    held.mkdir(parents=True)
    with pytest.raises(AssemblyError, match="worker-reserved"):
        workers.build(root, "alphaforge")
    assert held.is_dir()
    held.rmdir()
    monkeypatch.setattr(workers, "parent_checkout", lambda *_: "f" * 40)
    with pytest.raises(AssemblyError, match="parent-drift"):
        workers.build(root, "alphaforge")
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("name", [*sorted(locks.RETIRED), "untrusted"])
def test_reject_unavailable_or_retired_distributions(name: str) -> None:
    item = {
        "name": name,
        "source": {"registry": "https://pypi.org/simple"},
        "wheels": [
            {
                "hash": "sha256:" + "1" * 64,
                "url": "https://files.pythonhosted.org/packages/x.whl",
            }
        ],
    }
    if name == "untrusted":
        item["source"] = {"registry": "https://example.invalid"}
    with pytest.raises(AssemblyError, match="unexpected-worker-distribution"):
        locks._check_distribution(item, "alphaforge")


def test_console_source_and_hash_are_bound(tmp_path: Path) -> None:
    directory = _inputs(tmp_path.resolve(), "signalattice")
    path = directory / "web/package-lock.json"
    data = json.loads(path.read_bytes())
    row = next(r for k, r in data["packages"].items() if k)
    row["integrity"] = "sha512-short"
    path.write_text(json.dumps(data))
    with pytest.raises(AssemblyError, match="unexpected-console"):
        locks.delta(ROOT / "packages/signalattice", directory, "signalattice")


def test_no_unregistered_git_identity_or_package(tmp_path: Path) -> None:
    with pytest.raises(AssemblyError, match="unexpected-worker-object"):
        git(tmp_path, "status", worker_object=True)
    with pytest.raises(AssemblyError, match="unknown-source"):
        locks.inputs("../alphaforge")
    with pytest.raises(FoundryError, match="unknown_package"):
        package_identity(tmp_path, "unregistered")


def test_surface_detects_extra_native_code_and_links(tmp_path: Path) -> None:
    package = tmp_path.resolve() / "test-worker"
    source = package / "alphaforge"
    source.mkdir(parents=True)
    for name in locks.PYTHON:
        (package / name).write_text("a = 1\n")
    with pytest.raises(FoundryError, match="worker_tree"):
        runtime.surface(package, "alphaforge")
    (source / "__init__.py").write_text("x = 0\n")
    expected = runtime.surface(package, "alphaforge")
    (source / "unregistered.so").write_bytes(b"x")
    assert runtime.surface(package, "alphaforge") != expected
    (source / "linked").symlink_to(source)
    with pytest.raises(FoundryError, match="worker_tree"):
        runtime.surface(package, "alphaforge")


@pytest.mark.parametrize("source", SOURCES)
def test_actual_worker_environment_must_be_separate(source: str) -> None:
    with pytest.raises(FoundryError, match="worker_environment"):
        runtime.verify_environment(ROOT, source)


def test_installed_inventory_refuses_duplicate_outside_or_unexpected_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path.resolve()
    (package / "uv.lock").write_text(
        '[[package]]\nname="alphaforge"\nversion="1"\n'
        'dependencies=[{name="a"}]\n[package.optional-dependencies]\n'
        'data=[{name="pyarrow"},{name="yfinance"}]\n'
        '[[package]]\nname="a"\nversion="2"\n'
        '[[package]]\nname="pyarrow"\nversion="26.0.1"\n'
        '[[package]]\nname="yfinance"\nversion="1.5.2"\n'
    )
    site = package / ".venv"

    def dist(name: str, version: str, where: Path = site) -> SimpleNamespace:
        return SimpleNamespace(name=name, version=version, locate_file=lambda _: where)

    good = [
        dist("alphaforge", "1"),
        dist("a", "2"),
        dist("pyarrow", "26.0.1"),
        dist("yfinance", "1.5.2"),
    ]
    actual = good.copy()
    monkeypatch.setattr(runtime.metadata, "distributions", lambda **_: actual)
    assert runtime._installed(package, "alphaforge")
    for invalid in [
        good[:-1],
        [*good[:2], good[-1]],
        [good[0], *good[2:]],
        good[1:],
        good + [good[1]],
        good + [dist("other", "9")],
        [*good[:2], dist("pyarrow", "25.0.0"), good[-1]],
        [*good[:2], dist("pyarrow", "26.0.1", package), good[-1]],
    ]:
        actual[:] = invalid
        assert not runtime._installed(package, "alphaforge")

    # A dependency of an optional package becomes mandatory when installed.
    table = package / "uv.lock"
    with table.open("a") as lock:
        lock.write(
            '[[package]]\nname="optional"\nversion="4"\n'
            'dependencies=[{name="required-child"}]\n'
            '[[package]]\nname="required-child"\nversion="3"\n'
        )
    actual[:] = good
    assert runtime._installed(package, "alphaforge")
    actual.append(dist("optional", "4"))
    assert not runtime._installed(package, "alphaforge")
    actual.insert(0, dist("required_child", "3"))
    assert runtime._installed(package, "alphaforge")
    with table.open("a") as lock:
        lock.write('[[package]]\nname="required-child"\nversion="3"\n')
    assert not runtime._installed(package, "alphaforge")


@pytest.mark.parametrize("minor", [12, 13, 14])
@pytest.mark.parametrize(
    ("system", "machine"), [("darwin", "arm64"), ("linux", "x86_64")]
)
def test_runtime_matches_packaging_for_both_locks(
    system: str, machine: str, minor: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    expressions = set()
    for source in SOURCES:
        lock = ROOT / "provenance" / "workers" / source / "uv.lock"
        for row in tomllib.loads(lock.read_text())["package"]:
            groups = row.get("optional-dependencies", {}).values()
            for edges in [row.get("dependencies", []), *groups]:
                expressions.update(edge["marker"] for edge in edges if "marker" in edge)
    target = {
        "sys_platform": system,
        "platform_machine": machine,
        "python_full_version": f"3.{minor}.1",
        "python_version": f"3.{minor}",
    }
    expected = {m: Marker(m).evaluate(target) for m in expressions}
    interpreter = SimpleNamespace(
        platform=system, version_info=(3, minor, 1), implementation=sys.implementation
    )
    monkeypatch.setattr(runtime, "sys", interpreter)
    monkeypatch.setattr(runtime.platform, "machine", lambda: machine)
    assert runtime._markers() == {"": True, **expected}


@pytest.mark.parametrize("source", SOURCES)
def test_every_runtime_dependency_is_required(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Independently walk both actual locks with packaging as the marker oracle."""
    package = tmp_path.resolve()
    lock = ROOT / "provenance" / "workers" / source / "uv.lock"
    shutil.copyfile(lock, package / "uv.lock")
    rows = {r["name"]: r for r in tomllib.loads(lock.read_text())["package"]}
    names: set[str] = set()
    todo = [source]
    if source == "alphaforge":
        todo.extend(("pyarrow", "yfinance"))
    while todo:
        name = todo.pop()
        if name in names:
            continue
        names.add(name)
        for edge in rows[name].get("dependencies", []):
            if "marker" not in edge or Marker(edge["marker"]).evaluate():
                todo.append(edge["name"])
    if source == "alphaforge":
        assert {"pyarrow", "yfinance", "pycparser"} <= names
    records = {
        name: SimpleNamespace(
            name=name,
            version=rows[name]["version"],
            locate_file=lambda _: package / ".venv",
        )
        for name in sorted(names)
    }
    monkeypatch.setattr(runtime.metadata, "distributions", lambda **_: records.values())
    assert runtime._installed(package, source)
    for name in sorted(names):
        removed = records.pop(name)
        assert not runtime._installed(package, source), name
        records[name] = removed


def test_missing_data_group_unknown_marker_and_nested_extra_fail_closed() -> None:
    row = {"name": "alphaforge"}
    lock = {"alphaforge": row, "transport": {}, "cache": {}}
    seen = set(lock)
    assert not runtime._satisfied(lock, seen, "alphaforge")
    data = [{"name": "transport", "extra": ["disk"]}]
    row["optional-dependencies"] = {"data": data}
    assert not runtime._satisfied(lock, seen, "alphaforge")
    cache = {"name": "cache", "marker": "new_platform == 'unknown'"}
    lock["transport"]["optional-dependencies"] = {"disk": [cache]}
    assert not runtime._satisfied(lock, seen, "alphaforge")
    del cache["marker"]
    assert not runtime._satisfied(lock, seen - {"cache"}, "alphaforge")
    # A second edge to a visited group must terminate without hiding a dependency.
    lock["cache"]["dependencies"] = data
    assert runtime._satisfied(lock, seen, "alphaforge")
