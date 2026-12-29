"""Package private command-line reports in chronological windows."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from signal_foundry.boundary import (
    MAX_EVIDENCE_BYTES,
    decode,
    encode,
    private_directory,
    read_file,
)
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.history import (
    MAX_WINDOWS,
    PolicyHistory,
    StudyWindow,
)


def pack(destination: Path, windows: list[tuple[str, list[Path]]]) -> Path:
    """Validate every row and the worker identities before publishing anything."""
    if not 1 <= len(windows) <= MAX_WINDOWS:
        raise ValueError("Supply one to eight windows")
    sets = []
    for purpose, files in windows:
        if not 1 <= len(files) <= 24:
            raise ValueError("Supply one to 24 sequential reports per window")
        blocks = [
            PolicyReport.model_validate(decode(read_file(p, 512 << 10), 512 << 10))
            for p in files
        ]
        sets.append(StudyWindow.model_validate(dict(purpose=purpose, blocks=blocks)))
    data = PolicyHistory(windows=tuple(sets))
    encode(data.wire())
    lines = [encode(t.wire()) for t in sets]
    return publish(destination, lines)


def publish_files(files: dict[Path, bytes]) -> None:
    """Stage complete files and link in order, with the entry point last.

    Only intended for a single operator-owned local directory. Hard links
    give create-if-absent semantics. A failed batch removes just its own
    links, leaving a concurrent writer's files in place.
    """
    if not files or len({p.parent for p in files}) != 1:
        raise ValueError("Supply outputs in one folder")
    parent = next(iter(files)).parent
    with TemporaryDirectory(dir=parent) as temp:
        made = []
        try:
            for dest, data in files.items():
                staged = Path(temp) / dest.name
                with staged.open("xb") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(staged, dest)
                made.append((staged, dest))
        except OSError:
            for source, dest in made:
                if dest.exists() and source.samefile(dest):
                    dest.unlink()
            raise


def publish(
    destination: Path, lines: list[bytes], *, summary: bytes | None = None
) -> Path:
    """Atomically publish an already validated series without replacing a run."""
    for line in lines:
        decode(line, MAX_EVIDENCE_BYTES)
    body = b"\n".join(lines)
    location = private_directory(destination, create=True)
    if (
        not lines
        or len(body) > MAX_EVIDENCE_BYTES
        or location.stat().st_uid != os.getuid()
        or location.stat().st_mode & 0o077
    ):
        raise ValueError("Use a bounded study in a private destination directory")
    output = location / (hashlib.sha256(body).hexdigest() + ".jsonl")
    batch = {}
    if summary is not None:
        decode(summary, MAX_EVIDENCE_BYTES)
        batch[output.with_suffix(".json")] = summary
    batch[output] = body
    publish_files(batch)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--window", action="append", nargs="+", required=True, metavar="LABEL_OR_REPORT"
    )
    args = parser.parse_args(argv)
    reports = [(p[0], [Path(q) for q in p[1:]]) for p in args.window]
    print(pack(args.destination, reports))


if __name__ == "__main__":
    main()
