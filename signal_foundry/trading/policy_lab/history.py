"""Read a sealed collection of saved policy replays at server startup."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import (
    MAX_EVIDENCE_BYTES,
    FoundryError,
    code_identity,
    decode,
    encode,
    package_identity,
    private_directory,
    read_file,
)
from signal_foundry.trading.models import Record
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.plan import Plan

Purpose = Literal[
    "development", "reserved", "supplement", "opening", "technical", "example"
]
MAX_BLOCKS = 96
MAX_WINDOWS = 8


class StudyWindow(Record):
    """Equal-length blocks in time order. Preserve failures within each book."""

    purpose: Purpose
    blocks: tuple[PolicyReport, ...] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def verify(self) -> Self:
        ref = self.blocks[0]
        if (self.purpose == "example") != (ref.source == "fixture") or (
            ref.source == "historical"
            and (
                (self.purpose == "opening") != (ref.opening is not None)
                or (self.purpose == "technical") != (ref.technical is not None)
            )
        ):
            raise ValueError("Wrong label for this study design")
        if any(
            (r.events is None) != (ref.events is None)
            or (r.opening is None) != (ref.opening is None)
            or (r.technical is None) != (ref.technical is None)
            or len(r.days) != len(ref.days)
            for r in self.blocks
        ):
            raise ValueError("Mixed study designs")
        return self


class PolicyHistory(Record):
    """Only operator-selected numeric reports. No names, commands or filenames."""

    windows: tuple[StudyWindow, ...] = Field(min_length=1, max_length=MAX_WINDOWS)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ref = self.windows[0].blocks[0]
        last = ""
        seen: set[str] = set()
        for window in self.windows:
            for r in window.blocks:
                if (
                    r.days[0] <= last
                    or r.symbols != ref.symbols
                    or r.source != ref.source
                    or r.build != ref.build
                    or r.worker != ref.worker
                    or r.backend != ref.backend
                    or r.plan_digest in seen
                    or len(seen) >= MAX_BLOCKS
                ):
                    raise ValueError("Mixed identities or overlapping study dates")
                last = r.days[-1]
                seen.add(r.plan_digest)
        return self


def verified_archive(file: Path) -> bytes:
    """Check the private directory and full content digest before parsing."""
    parent = private_directory(file.parent)
    meta = parent.stat()
    if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise FoundryError("history_mode", "Use a private folder with mode 0700.")
    raw = read_file(file)
    if file.name != hashlib.sha256(raw).hexdigest() + ".jsonl":
        raise FoundryError("history_digest", "Verify the saved comparison checksum.")
    return raw


def load_history(root: Path, file: Path, plan: Plan) -> PolicyHistory:
    """One bounded pass. Reject duplicate keys, other builds and missing panels.

    The SHA-256 file name binds the bytes selected on the command line.
    Require a private parent. Keep the validated immutable snapshot for the
    lifetime of this server. The browser cannot select a file or start a job.
    """
    raw = verified_archive(file)
    try:
        lines = raw.split(b"\n", MAX_WINDOWS)
        if len(lines) > MAX_WINDOWS:
            raise ValueError("Too many windows")
        result = PolicyHistory(
            windows=tuple(
                StudyWindow.model_validate(decode(line, MAX_EVIDENCE_BYTES))
                for line in lines
            )
        )
    except ValueError as exc:
        raise FoundryError(
            "history_input", "Review the order, methods and dates of each panel.", 422
        ) from exc
    ref = result.windows[0].blocks[0]
    if (
        ref.build != code_identity(root)
        or ref.worker.package != package_identity(root, "alphaforge")
        or ref.symbols != plan.symbols
        or ref.source != plan.source
        or ref.backend != plan.backend
        or not any(
            r.plan_digest == plan.identity
            and r.days == plan.days[-plan.test_days :]
            and (r.events is None) == (plan.event_digest is None)
            and (r.opening is not None) == (plan.version == "selection-opening-1")
            and (r.technical is not None) == (plan.version == "selection-technical-1")
            for w in result.windows
            for r in w.blocks
        )
    ):
        raise FoundryError(
            "history_identity", "Use the original checkout, worker and panel.", 409
        )
    encode(result.wire())
    return result
