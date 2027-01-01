"""Offline news preprocessing for the historical comparison.

Run in a dedicated offline scoring environment. This module has no account,
broker, URL, remote model loader, cache or subprocess entry point. Pass in
validated associations and a local directory containing the pinned bytes.
"""

from __future__ import annotations

import hashlib
import re
import stat
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
WEIGHTS_SHA256 = "252cf7048af94a1599019fef35961b2bd3d6db13df0b0a4b032b92baeae31939"
VOCABULARY_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
SIZE = 128
BATCH = 16
ALIASES = {
    "BAC": ("bank of america", "bofa"),
    "F": ("ford",),
    "T": ("at&t",),
    "CCL": ("carnival",),
    "PFE": ("pfizer",),
    "VZ": ("verizon",),
    "HBAN": ("huntington bancshares", "huntington national bank"),
    "KEY": ("keycorp", "keybank"),
    "INTC": ("intel",),
    "AAL": ("american airlines",),
    "DAL": ("delta air lines", "delta airlines"),
    "OXY": ("occidental petroleum", "occidental"),
    "SOFI": ("sofi",),
    "RIVN": ("rivian",),
    "HPE": ("hewlett packard enterprise", "hpe"),
}


def eligible(symbol: str, single: bool, text: str) -> bool:
    """Apply a fixed salience screen. Do not ascribe market roundups to a firm."""
    if symbol not in ALIASES or not 0 < len(text) <= 4096 or not text.strip():
        raise ValueError("Invalid event association")
    if not single:
        return False
    words = " ".join(text.lower().split())
    return any(
        re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", words)
        for name in (*ALIASES[symbol], "$" + symbol.lower())
    )


def _verified(path: Path, digest: str, limit: int) -> bytes:
    """Hand the runtime verified bytes, never reopen by filename."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected local regular file")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected model bytes")
    return data


def _load(folder: Path) -> tuple[Any, Any]:
    pieces = _verified(folder / "tokenizer.json", VOCABULARY_SHA256, 1 << 20)
    weights = _verified(folder / "model.onnx", WEIGHTS_SHA256, 270_000_000)
    tokenizer = (
        import_module("tokenizers").Tokenizer.from_str(pieces.decode()).compile()
    )
    runtime = import_module("onnxruntime")
    settings = runtime.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    model = runtime.InferenceSession(
        weights, sess_options=settings, providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


def _vectors(tokenizer: Any, texts: list[str]) -> dict[str, NDArray[np.int64]]:
    rows = []
    for text in texts:
        if not 0 < len(text) <= 4096 or not text.strip():
            raise ValueError("Invalid text")
        ids = tokenizer.encode(text).ids
        if len(ids) < 3 or ids[0] != 101 or ids[-1] != 102:
            raise ValueError("Unexpected tokenizer framing")
        rows.append(ids[: SIZE - 1] + [102] if len(ids) > SIZE else ids)
    numbers = np.zeros((len(rows), SIZE), dtype=np.int64)
    for i, row in enumerate(rows):
        numbers[i, : len(row)] = row
    return {"input_ids": numbers, "attention_mask": (numbers != 0).astype(np.int64)}


def score(folder: Path, texts: Iterable[str]) -> list[float]:
    """P(positive) minus P(negative) for a bounded batch of inert text.

    SST-2 measures sentence tone. It has no price, return or ticker target.
    Empty event sets have no score. Batching uses no target or date metadata.
    """
    staged: list[str] = []
    for text in texts:
        if len(staged) >= 20_000:
            raise ValueError("Event budget exceeded")
        staged.append(text)
    if not staged:
        return []
    tokenizer, model = _load(folder)
    values: list[float] = []
    for i in range(0, len(staged), BATCH):
        part = staged[i : i + BATCH]
        inputs = _vectors(tokenizer, part)
        logits = np.asarray(model.run(["logits"], inputs)[0], dtype=float)
        if logits.shape != (len(part), 2) or not np.isfinite(logits).all():
            raise ValueError("Invalid classification")
        values.extend(map(float, np.tanh(0.5 * (logits[:, 1] - logits[:, 0]))))
    return values
