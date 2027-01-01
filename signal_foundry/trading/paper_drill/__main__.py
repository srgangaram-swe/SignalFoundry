"""Run the fixed paper exercise. No profile, account or order arguments."""

import argparse
import json
import sys

from pydantic import ValidationError

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.paper_drill import run


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        result = run()
    except (FoundryError, ValidationError, OSError) as exc:
        code = exc.code if isinstance(exc, FoundryError) else "drill_invalid"
        print(
            f"Offline simulation failed ({code}). No evidence issued.", file=sys.stderr
        )
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
