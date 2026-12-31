"""The permission covers a known package set in the internal service build only."""

from __future__ import annotations

import hashlib
import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "provenance/service-image-licenses.json"
SCRIPT = ROOT / "workers/signalattice/scripts/verify_service_container.py"
IMAGE = {
    "name": "image",
    "licenseDeclared": "NOASSERTION",
    "licenseConcluded": "NOASSERTION",
}


@pytest.fixture(scope="module")
def verifier():
    """Load the reconstructed service verifier without running its CLI."""
    return runpy.run_path(str(SCRIPT))


def test_review_is_pinned_to_the_loaded_worker(verifier, tmp_path: Path) -> None:
    raw = POLICY.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == verifier["_INTERNAL_REVIEW_SHA256"]
    policy = json.loads(raw)
    assert policy["publication"] is False
    assert policy["confirmed"] == "2026-12-31"
    assert policy["unresolved_spdx"] == ["tzdata", "xz-libs"]
    assert set(policy["inventory"]["files"]) == verifier["_REVIEWED_FILES"]
    assert len(policy["exceptions"]) == 27
    assert all(
        row["version"] and row["declared"] and row["reason"]
        for row in policy["exceptions"]
    )
    assert {
        row["version"] for row in policy["exceptions"] if row["package"] == "CPython"
    } == {"3.13.18"}
    known = {(row["package"], row["version"]) for row in policy["exceptions"]}
    assert len(known) == 20
    assert ("xz-libs", "5.8.5-r0") in known
    assert ("tzdata", "2026f-r0") in known
    assert ("typing_extensions", "4.16.0") in known
    changed = tmp_path / "changed.json"
    policy["publication"] = True
    changed.write_text(json.dumps(policy))
    check = verifier["_internal_review"]
    error = verifier["VerificationError"]
    with pytest.raises(error, match="decision changed"):
        check(changed, {}, "image", {}, {}, {})
    with pytest.raises(error, match="incomplete"):
        check(POLICY, {}, "image", {}, {}, {})
    with pytest.raises(error, match="inventory needs review"):
        check(
            POLICY,
            {"packages": [IMAGE]},
            "image",
            {"Results": []},
            {"Results": []},
            {},
        )


def test_no_package_category_or_path_wildcards(verifier) -> None:
    policy = json.loads(POLICY.read_text())
    rows = [row["finding"] for row in policy["exceptions"]]
    fields = ("Target", "PkgName", "FilePath", "Name", "Category", "Severity")
    keys = frozenset(tuple(row[k] for k in fields) for row in rows)
    assert len(keys) == 27
    review = verifier["ImageReview"](keys, frozenset(policy["unresolved_spdx"]))
    check = verifier["_image_notice"]
    for row in rows:
        assert check(review, row["Target"], row) in keys
        for field in fields:
            other = {**row, field: row[field] + "-unreviewed"}
            assert check(review, other["Target"], other) is None
    assert sum(row["Target"] == "OS Packages" for row in rows) == 20
    assert all(
        check(None, row["Target"], row) is None for row in rows if row["PkgName"]
    )
    with pytest.raises(verifier["VerificationError"], match="fields"):
        check(review, "OS Packages", {"PkgName": []})


def test_benign_additions_and_repeated_licenses_need_review(verifier) -> None:
    package = {"Name": "example", "Version": "1.0", "Licenses": ["MIT"]}
    finding = {
        "Name": "MIT",
        "PkgName": "example",
        "Category": "notice",
        "Severity": "LOW",
    }
    part = {
        "Class": "license",
        "Target": "Python",
        "Packages": [package],
        "Licenses": [finding],
    }
    checked = verifier["_inventory"]
    initial = checked({"Results": [part]})
    for group, field in (("Packages", "Version"), ("Licenses", "Name")):
        changed = deepcopy(part)
        changed[group][0][field] = "other"
        assert checked({"Results": [changed]}) != initial
        extra = deepcopy(part)
        extra[group].append(extra[group][0])
        assert checked({"Results": [extra]}) != initial
    only = {
        "name": "example",
        "versionInfo": "1",
        "licenseConcluded": "NOASSERTION",
        "licenseDeclared": "MIT",
    }
    sbom = {"packages": [only, IMAGE]}
    declarations = verifier["_declarations"]
    receipt = declarations(sbom, "image")
    sbom["packages"].reverse()
    assert declarations(sbom, "image") == receipt
    only["licenseDeclared"] = "LicenseRef-AND"
    assert declarations(sbom, "image") != receipt
    with pytest.raises(verifier["VerificationError"], match="expected one image"):
        declarations(sbom, "other")


@pytest.mark.parametrize(
    "terms", [{"MIT": "unreviewed"}, "MIT", None, [], [""], ["  "], ["MIT", 42]]
)
def test_review_rejects_malformed_terms_before_sorting(verifier, terms) -> None:
    package = {"Name": "example", "Version": "1.0", "Licenses": terms}
    result = {"Class": "lang-pkgs", "Packages": [package]}
    with pytest.raises(verifier["VerificationError"], match="package license terms"):
        verifier["_inventory"]({"Results": [result]})


def test_inventory_checks_every_record_collection(verifier) -> None:
    check = verifier["_inventory"]
    error = verifier["VerificationError"]
    for malformed in ({}, "", None, [0]):
        with pytest.raises(error, match="array"):
            check({"Results": malformed})
        for field in ("Packages", "Licenses"):
            with pytest.raises(error, match="array"):
                check({"Results": [{field: malformed}]})
        for field in ("packages", "hasExtractedLicensingInfos"):
            sbom = {"packages": [IMAGE], field: malformed}
            with pytest.raises(error, match="array"):
                verifier["_declarations"](sbom, "image")


def test_terms_preserve_multiplicity_but_ignore_scanner_order(verifier) -> None:
    terms = verifier["_package_terms"]
    assert terms(["MIT", "BSD", "BSD"]) == ["BSD", "BSD", "MIT"]


def test_image_name_can_change_but_its_license_cannot(verifier) -> None:
    check = verifier["_declarations"]
    error = verifier["VerificationError"]
    file = {"licenseConcluded": "NOASSERTION", "licenseInfoInFiles": ["NOASSERTION"]}
    expected = check({"packages": [IMAGE], "files": [file]}, "image")
    assert (
        check({"packages": [{**IMAGE, "name": "next"}], "files": [file]}, "next")
        == expected
    )
    for field in ("licenseDeclared", "licenseConcluded"):
        for value in ("AGPL-3.0-only", "MIT", None):
            with pytest.raises(error, match="root license"):
                check({"packages": [{**IMAGE, field: value}]}, "image")
        missing = {k: v for k, v in IMAGE.items() if k != field}
        with pytest.raises(error, match="root license"):
            check({"packages": [missing]}, "image")
    with pytest.raises(error, match="package license"):
        check({"packages": [{**IMAGE, "licenseInfoFromFiles": ["MIT"]}]}, "image")
    for field in ("licenseConcluded", "licenseInfoInFiles"):
        with pytest.raises(error, match="file license"):
            check({"packages": [IMAGE], "files": [{**file, field: "MIT"}]}, "image")
