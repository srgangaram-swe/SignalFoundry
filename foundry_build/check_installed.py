"""Check the installed campaign code against the checkout without opening a ledger.

Run the source file by path with Python's -I flag in a non-editable environment.
The installed runner and the checkout must resolve to different directories.
"""

from pathlib import Path

from signal_foundry.boundary import code_identity
from signal_foundry.trading.crypto_desk import RUNNING


def verify(checkout: Path, installed: Path) -> str:
    """Compare the same bounded source inventory a campaign uses at startup."""
    source = checkout.resolve(strict=True)
    wheel = installed.resolve(strict=True)
    if source.samefile(wheel) or (source / "signal_foundry").samefile(
        wheel / "signal_foundry"
    ):
        raise SystemExit("The paper runner resolved to the checkout. Install a wheel.")
    expected = code_identity(source)
    if code_identity(wheel) != expected:
        raise SystemExit("The installed paper runner differs from the checkout.")
    return expected


if __name__ == "__main__":
    print(verify(Path(__file__).resolve().parents[1], RUNNING))
