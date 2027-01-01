"""A successful help command can come from a stale or editable installation."""

import shutil
from pathlib import Path

import pytest

from foundry_build.check_installed import verify
from signal_foundry.boundary import code_identity


def example(tmp_path: Path) -> tuple[Path, Path]:
    checkout = tmp_path / "checkout"
    wheel = tmp_path / "wheel"
    source = checkout / "signal_foundry" / "trading"
    source.mkdir(parents=True)
    (source.parent / "cli.py").write_text("# Same CLI in both copies\n")
    (source / "rule.py").write_text("VALUE = 1\n")
    shutil.copytree(checkout, wheel)
    return checkout, wheel


def test_separate_install_has_the_exact_campaign_identity(tmp_path: Path) -> None:
    checkout, wheel = example(tmp_path)
    assert verify(checkout, wheel) == code_identity(checkout)


@pytest.mark.parametrize("change", ["edit", "delete", "add"])
def test_same_cli_cannot_hide_module_changes(tmp_path: Path, change: str) -> None:
    checkout, wheel = example(tmp_path)
    module = wheel / "signal_foundry" / "trading" / "rule.py"
    if change == "delete":
        module.unlink()
    elif change == "edit":
        module.write_text("VALUE = 0\n")
    else:
        module.with_name("extra.py").touch()
    with pytest.raises(SystemExit, match="differs"):
        verify(checkout, wheel)


def test_editable_install_does_not_check_a_wheel(tmp_path: Path) -> None:
    checkout, _ = example(tmp_path)
    with pytest.raises(SystemExit, match="resolved to the checkout"):
        verify(checkout, checkout)
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "signal_foundry").symlink_to(checkout / "signal_foundry")
    with pytest.raises(SystemExit, match="resolved to the checkout"):
        verify(checkout, alias)
