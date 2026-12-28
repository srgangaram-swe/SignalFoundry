"""Strict market times shared by downloaded history, local studies and previews."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Self
from zoneinfo import ZoneInfo

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.models import Record, StudyPlan

EASTERN = ZoneInfo("America/New_York")
MINUTE = timedelta(minutes=1)


class Session(Record, serialize_by_alias=True):
    """Exchange-supplied regular hours. The close is an exclusive boundary."""

    day: str = Field(alias="date", pattern=r"^\d{4}-\d{2}-\d{2}$")
    open: str = Field(pattern=r"^\d{2}:\d{2}$")
    close: str = Field(pattern=r"^\d{2}:\d{2}$")

    def _at(self, value: str) -> datetime:
        local = datetime.combine(
            date.fromisoformat(self.day), time.fromisoformat(value), tzinfo=EASTERN
        )
        return local.astimezone(UTC)

    @property
    def opening(self) -> datetime:
        return self._at(self.open)

    @property
    def closing(self) -> datetime:
        return self._at(self.close)

    @model_validator(mode="after")
    def regular(self) -> Self:
        if not (
            date.fromisoformat(self.day).weekday() < 5
            and "09:30" <= self.open < self.close <= "16:00"
            and self.opening < self.closing
        ):
            raise ValueError("Invalid regular exchange session")
        return self


def calendar(rows: object) -> tuple[Session, ...]:
    """Accept only distinct, ordered days. Alpaca also supplies settlement fields."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 366:
        raise FoundryError("calendar_contract", "Invalid exchange calendar.")
    try:
        result = tuple(
            Session.model_validate({k: row[k] for k in ("date", "open", "close")})
            for row in rows
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise FoundryError(
            "calendar_contract", "Invalid regular session in exchange calendar."
        ) from exc
    if any(a.day >= b.day for a, b in zip(result, result[1:], strict=False)):
        raise FoundryError("calendar_contract", "Duplicate or unordered market dates.")
    return result


def complete_days(
    plan: StudyPlan, sessions: tuple[Session, ...]
) -> tuple[Session, ...]:
    """Refuse a partial session at the selection boundary or insufficient dates."""
    if any(s.opening < plan.selection_end < s.closing for s in sessions):
        raise FoundryError("study_split", "Split between trading sessions.")
    full = tuple(
        s for s in sessions if plan.start <= s.opening and s.closing <= plan.end
    )
    n = sum(s.closing <= plan.selection_end for s in full)
    if n < 4 or n >= len(full):
        raise FoundryError(
            "study_split", "Provide at least four full training days and one test day."
        )
    return full
