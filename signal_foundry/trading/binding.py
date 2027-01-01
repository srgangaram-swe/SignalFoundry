"""Bind a new read-only profile without copying account IDs into shell history."""

from __future__ import annotations

import getpass
import hashlib
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

from signal_foundry.boundary import FoundryError, encode, private_directory
from signal_foundry.trading.models import PaperConfig
from signal_foundry.trading.service import PaperService


def _prompt() -> str:
    """Ask only on a real TTY. Treat any inability to suppress echo as failure."""
    if not sys.stdin.isatty():
        raise FoundryError("paper_binding", "Use an interactive Terminal for binding.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            number = getpass.getpass(
                "Alpaca PAPER account number from dashboard (hidden, never a key): "
            ).strip()
    except (getpass.GetPassWarning, EOFError, OSError) as exc:
        raise FoundryError(
            "paper_binding", "Cannot verify the local input terminal."
        ) from exc
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", number):
        raise FoundryError("paper_binding", "Check the paper account number format.")
    return hashlib.sha256(number.encode()).hexdigest()


def _publish(output: Path, config: PaperConfig) -> None:
    """Publish a complete 0600 file, never replace an existing path or link."""
    try:
        fd, name = tempfile.mkstemp(dir=output.parent, prefix=".paper-pending-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encode(config.wire(), 16384))
                stream.flush()
                os.fsync(stream.fileno())
            os.link(name, output)
            directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            Path(name).unlink(missing_ok=True)
    except OSError as exc:
        raise FoundryError(
            "paper_binding",
            "Could not publish. Inspect the destination before another attempt.",
        ) from exc


def bind_disabled(service: PaperService, output: Path | None) -> None:
    """Match account number inside a fresh worker before binding its returned ID.

    The private comparison digest travels only over stdin. No browser request
    can select a destination, submit a number or change the source campaign.
    """
    if output is None or output.suffix != ".json" or os.path.lexists(output):
        raise FoundryError(
            "paper_binding", "Supply --file with a new JSON destination."
        )
    parent = private_directory(output.parent)
    if parent.stat().st_mode & 0o077 or parent.stat().st_uid != os.getuid():
        raise FoundryError(
            "paper_binding", "Use a private directory owned by your account."
        )
    config = service.config
    if (
        config.enabled
        or config.account_digest != "0" * 64
        or service.status().state != "initialized"
    ):
        raise FoundryError(
            "paper_binding", "Initialize a disabled unbound profile first."
        )
    result = service.check_account(_prompt())
    if (
        not result.account_digest
        or result.account_digest == "0" * 64
        or result.status.stopped
        or result.status.enabled
        or result.status.config_identity != config.identity
    ):
        raise FoundryError("paper_binding", "Paper verification refused.", 409)
    bound = PaperConfig.model_validate(
        {**config.wire(), "account_digest": result.account_digest, "enabled": False}
    )
    _publish(output, bound)
