"""Preserve the original reference files and their pixel dimensions."""

import hashlib
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence"

# Hashes and dimensions come from the original release candidate, 89291cdc.
PRESERVED = {
    "assembly/preservation.png": (
        "8628689f3fa71801a3577ec9c572cf96bd63ceeffb07e783b1d2e0ae4af91c91",
        1950,
        660,
    ),
    "control-plane/local-resources.png": (
        "437e64e418567a6d07d7faf621b5ae6762d25e04a648788630e9838e4e5652e6",
        2400,
        750,
    ),
    "control-plane/research-diagnostics.png": (
        "bc320c2bc580bfabae76b9b1e5752f187123b75e53bd9ec2bfe7496731a9e75a",
        2550,
        1500,
    ),
    "intraday/forecast-errors.png": (
        "f91ce9b1287265f02f9c7df3f6f98929e448e3960c7b722499cd0f80f54ca840",
        2170,
        976,
    ),
    "nexus/four-series.png": (
        "19a8981a7321e93b9f2d691dd12b30683c70c8bd11fde1b68f045d5211eb8685",
        1280,
        4979,
    ),
    "nexus/resources.png": (
        "1a86e90efb911959cbf277c9c81e9e57a879f3a9c8e4872529483d2a8992cb58",
        2100,
        720,
    ),
    "paper/paper-1440.png": (
        "64dc32fcbb4f52f18ab598fe3e85e2e7ebbe292cecb80541936d66c75f91775e",
        1440,
        2479,
    ),
    "paper/paper-390.png": (
        "261ba3a34a709dd9c521797db022d5ce4e1bbf227ccae6e8be385b1993f8bde3",
        390,
        3830,
    ),
    "paper/software-checks.png": (
        "26127535d3fb8839f2afaeaeab43ffcc1ca037701c354a1d060f4ec9dbf7d9a9",
        2100,
        900,
    ),
    "qualification/service.png": (
        "d348294ec226ba56ea7cd1698d7ff2d9644e49d2374a6d14b192e5a5a077c40c",
        2240,
        992,
    ),
    "rehearsal/net-result.png": (
        "48f3ad1a0ec8aef54df20363cd9db26c23193896b094d54785b7739c8f18faeb",
        1914,
        990,
    ),
    "workstation/boosted.png": (
        "22c6908cca6ff83bc56f1a7c33bc6d336cce309ea529d8b54faf8c2e8d2bf984",
        1820,
        1098,
    ),
    "workstation/daily.png": (
        "6a5d4fb3781b5ee5ce9e0d4352f0811fd0336b46a6569662329b5fc170cfe927",
        1864,
        1310,
    ),
    "workstation/frequency.png": (
        "8da3e6a67538c8cffcfcf7636b9a1c1d956dea962731b4d65a967149be0825a4",
        1995,
        1064,
    ),
    "workstation/hindsight.png": (
        "66b29f52a35048d8eb536a156179198ef47fde6e714ed8477306e4f79fc1a129",
        1995,
        1064,
    ),
    "workstation/morning.png": (
        "636b6dc5a415f3b831338e38b87fe0ace9a95fc914dfbc63d7349f5c108c5bed",
        1995,
        1064,
    ),
    "workstation/policy.png": (
        "daf157d53d7e0bc5daaf9d6cd7bf44c1eb0ea1ad7acc2ae2e1e2cfd40e74c1d4",
        2146,
        1073,
    ),
    "workstation/returns.png": (
        "a8fc4711e4ad95995a105c2fbf8694d3db0b2b2b27df6ea9351adc418063c4f0",
        2059,
        1003,
    ),
    "workstation/rolling.png": (
        "1588fd04fb013620be6b580d90982e97255825c1a1ddd2b7d037ac368ee8f8c0",
        1820,
        1261,
    ),
    "workstation/session-check.png": (
        "6189a756ad20682978bd259714187cffc15ad2b5437629a92a8d5159e6edb7bb",
        2016,
        892,
    ),
}


@pytest.mark.parametrize("path", sorted(PRESERVED))
def test_reference_pixels_and_dimensions_are_unchanged(path):
    digest, width, height = PRESERVED[path]
    data = (ROOT / path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    assert struct.unpack(">II", data[16:24]) == (width, height)
    assert hashlib.sha256(data).hexdigest() == digest
