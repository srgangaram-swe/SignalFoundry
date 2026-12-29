"""Package private command-line reports in chronological windows."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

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
    for line in lines:
        decode(line, MAX_EVIDENCE_BYTES)
    body = b"\n".join(lines)
    location = private_directory(destination, create=True)
    output = location / (hashlib.sha256(body).hexdigest() + ".jsonl")
    with NamedTemporaryFile(dir=location) as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, output)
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
