"""Keep one compressed archive from the first clean build through all scans."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import runpy
import subprocess
import tarfile
from pathlib import Path

import pytest

from foundry_build.service_image import _ARCHIVE_SEAL, _SCAN_COPY

ROOT = Path(__file__).resolve().parents[1]
TAG = "signalattice-service:clean-a"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"


@pytest.fixture(scope="module")
def gate():
    path = ROOT / "workers/signalattice/scripts/verify_service_container.py"
    return runpy.run_path(str(path))


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True).encode("ascii")


def example(tmp_path: Path, fault: str = ""):
    """Build the two manifest views independently, with a repeated final layer."""
    items = {"oci-layout": encode({"imageLayoutVersion": "1.0.0"})}

    def put(data, kind):
        key = digest(data)
        items["blobs/" + key.replace(":", "/")] = data
        return {"digest": key, "mediaType": kind, "size": len(data)}

    payloads = [b"one", b"a second layer", b"one"]
    layers, records = [], []
    for data in payloads:
        layer = put(
            gzip.compress(data, mtime=0), "application/vnd.oci.image.layer.v1.tar+gzip"
        )
        layers.append(layer)
        records.append(
            {"Digest": layer["digest"], "DiffID": digest(data), "Size": len(data)}
        )

    ids = [record["DiffID"] for record in records]
    config = put(
        encode(
            {
                "os": "linux",
                "architecture": "amd64",
                "rootfs": {"type": "layers", "diff_ids": ids},
            }
        ),
        "application/vnd.oci.image.config.v1+json",
    )
    manifest = put(
        encode(
            {
                "schemaVersion": 2,
                "mediaType": MANIFEST,
                "config": config,
                "layers": layers,
            }
        ),
        MANIFEST,
    )
    items["index.json"] = encode(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [manifest],
        }
    )
    layer_files = ["blobs/" + layer["digest"].replace(":", "/") for layer in layers]
    view = {
        "RepoTags": [TAG],
        "Config": "blobs/" + config["digest"].replace(":", "/"),
        "Layers": layer_files,
    }
    if fault == "tag":
        view["RepoTags"] = [TAG + "-other"]
    elif fault == "config":
        view["Config"] = layer_files[0]
    elif fault == "order":
        layer_files[0], layer_files[1] = layer_files[1], layer_files[0]
    elif fault == "extra":
        items["more"] = b"unreferenced"
    elif fault == "layout":
        items["oci-layout"] = encode({"imageLayoutVersion": "0.9.0"})
    elif fault == "uncompressed":
        items[layer_files[0]] = payloads[0]
    items["manifest.json"] = encode([view, view] if fault == "extra image" else [view])
    archive = tmp_path / "image.tar"
    with tarfile.open(archive, "x:") as output:
        for name in ("blobs", "blobs/sha256"):
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            output.addfile(info)
        for name, contents in items.items():
            info = tarfile.TarInfo(name)
            info.size = len(contents)
            output.addfile(info, io.BytesIO(contents))
    archive.chmod(0o444)
    summary = dict(
        image_name=TAG,
        layer_count=len(layers),
        oci_manifest_digest=manifest["digest"],
        oci_config_digest=config["digest"],
    )
    build = {
        "containerimage.descriptor": manifest,
        "containerimage.digest": manifest["digest"],
        "containerimage.config.digest": config["digest"],
    }
    meta = {"DiffIDs": ids, "Layers": records, "Size": sum(map(len, payloads))}
    reports = tuple({"Metadata": copy.deepcopy(meta)} for _ in range(3))
    return archive, build, summary, reports


@pytest.mark.parametrize("present", range(16))
def test_scan_cli_requires_the_archive_and_both_license_inputs(gate, present, capsys):
    """A caller cannot drop the policy and full scan to avoid archive checks."""
    required = [
        "--scan-archive",
        "--scan-build",
        "--internal-license-review",
        "--image-full-license-scan",
    ]
    other = [
        "--sbom",
        "--repository-scan",
        "--repository-root",
        "--image-scan",
        "--image-license-scan",
        "--container-summary",
        "--runtime-summary",
        "--benchmark-evidence",
        "--image-name",
        "--source-revision",
        "--canary-env",
        "--summary",
    ]
    supplied = [flag for bit, flag in enumerate(required) if present & (1 << bit)]
    argv = ["scans"]
    for name in other + supplied:
        argv.extend([name, "fixture"])
    parser = gate["_parser"]()
    if len(supplied) == len(required):
        assert parser.parse_args(argv).handler is gate["_scans_command"]
        return
    with pytest.raises(SystemExit) as refused:
        parser.parse_args(argv)
    assert refused.value.code == 2
    errors = capsys.readouterr().err
    assert all(name in errors for name in set(required) - set(supplied))


def test_same_blob_can_appear_twice_in_order(tmp_path, gate):
    gate["_verify_scan_export"](*example(tmp_path))


@pytest.mark.parametrize(
    "fault",
    ["tag", "config", "order", "extra", "extra image", "layout", "uncompressed"],
)
def test_docker_and_oci_views_must_agree(tmp_path, gate, fault):
    with pytest.raises(gate["VerificationError"]):
        gate["_verify_scan_export"](*example(tmp_path, fault))


@pytest.mark.parametrize(
    "field", ["Digest", "DiffID", "Size", "total", "missing", "count"]
)
@pytest.mark.parametrize("index", range(3))
def test_each_scan_must_match_the_bytes(tmp_path, gate, index, field):
    archive, build, summary, reports = example(tmp_path)
    meta = reports[index]["Metadata"]
    layer = meta["Layers"][1]
    if field == "missing":
        del layer["Digest"]
    elif field == "total":
        meta["Size"] += 1
    elif field == "count":
        meta["Layers"].pop()
    elif field == "Size":
        layer["Size"] += 1
        meta["Size"] += 1
    else:
        layer[field] = digest(b"unrelated")
    with pytest.raises(gate["VerificationError"]):
        gate["_verify_scan_export"](archive, build, summary, reports)


@pytest.mark.parametrize(
    "fault", ["build", "manifest", "config", "writable", "link", "count"]
)
def test_build_and_file_identity(tmp_path, gate, fault):
    archive, build, summary, reports = example(tmp_path)
    if fault == "build":
        build["containerimage.descriptor"]["size"] += 1
    elif fault == "manifest":
        build["containerimage.digest"] = digest(b"other")
    elif fault == "config":
        summary["oci_config_digest"] = digest(b"other")
    elif fault == "count":
        summary["layer_count"] -= 1
    elif fault == "writable":
        archive.chmod(0o600)
    else:
        link = tmp_path / "alias"
        link.symlink_to(archive)
        archive = link
    with pytest.raises(gate["VerificationError"]):
        gate["_verify_scan_export"](archive, build, summary, reports)


@pytest.mark.parametrize("replace", [True, False])
def test_scanners_receive_the_bytes_loaded_into_docker(tmp_path, replace):
    archive = tmp_path / "service-a.tar"
    archive.write_bytes(b"first build")
    command = (
        "set -euo pipefail\n"
        'RUNNER_TEMP="$1"\nGITHUB_ENV="$1/env"\n'
        'archive="$1/service-a.tar"\nscan_root="$1/scan"\n'
        + _ARCHIVE_SEAL
        + 'source "$GITHUB_ENV"\n'
        + ('mv "$archive" "$archive.old"; echo other > "$archive"\n' if replace else "")
        + _SCAN_COPY
    )
    result = subprocess.run(
        ["bash", "-c", command, "test", str(tmp_path)], timeout=5, capture_output=True
    )
    assert result.returncode == int(replace), result.stderr
    if not replace:
        staged = tmp_path / "scan/service-image.tar"
        assert staged.read_bytes() == b"first build"
        assert staged.stat().st_mode & 0o777 == 0o444
