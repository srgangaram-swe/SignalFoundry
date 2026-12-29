"""Map actual records to the unchanged seventeen-item capital decision.

Absence stays explicit. A paper campaign count, an offline rehearsal and a
passing portfolio test cannot stand in for independently reviewed evidence.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from signal_foundry.boundary import FoundryError, code_identity
from signal_foundry.capital.desk import now
from signal_foundry.capital.ticket import CHECKLIST, require
from signal_foundry.runner import Runner
from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import Account, Digest, Instant, Record, timestamp
from signal_foundry.trading.qualification import qualification
from signal_foundry.trading.service import PaperService, StudyService
from signal_foundry.trading.store import Journal


class ReviewItem(Record):
    key: str = Field(pattern="^[a-z_]{1,64}$")
    category: Literal[
        "evidence", "operational", "security", "reconciliation", "policy", "legal"
    ]
    requirement: str = Field(min_length=1, max_length=512)
    evidence: str = Field(min_length=1, max_length=512)
    measured_at: Instant | None
    reference: Digest | None
    met: bool = Field(strict=True)


class Period(Record):
    elapsed_days: int = Field(default=0, ge=0, le=366)
    scheduled: int = Field(default=0, ge=0, le=366)
    flat: int = Field(default=0, ge=0, le=366)
    missing: int = Field(default=0, ge=0, le=366)
    reported: Instant | None = None
    reference: Digest | None = None


class Review(Record):
    outcome: Literal["NO_GO"] = "NO_GO"
    approved_usd: Literal[0] = 0
    live_authorized: Literal[False] = False
    reviewed: Instant
    code_identity: Digest
    checklist: Digest
    context: Literal["offline", "unconfigured", "paper", "unbound"]
    items: tuple[ReviewItem, ...] = Field(min_length=17, max_length=17)
    period: Period
    qualification: Literal["absent", "verified", "invalid"]


def _period(j: Journal, s: PaperService, at: datetime) -> Period:
    ref = j.get("campaign")
    if ref is None:
        return Period()
    data = j.read_artifact(ref)
    reported = timestamp(data["reported_at"])
    created = timestamp(j.get("created"))
    days = data["scheduled_dates"]
    observed = data["observations"]
    require(
        data["schema_version"] == "paper-campaign-1"
        and data["decision"] == "NO_GO"
        and data["config_identity"] == s.config.identity
        and data["plan_identity"] == s.config.plan.identity
        and timestamp(data["created_at"]) == created
        and created <= reported <= at
        and type(data["elapsed_days"]) is int
        and data["elapsed_days"] == (reported - created).days
        and len(days) == len(observed) <= 366
        and sorted(set(days)) == days,
        "capital_period",
        "Inconsistent paper period.",
    )
    missing = []
    flat = 0
    for day, row in zip(days, observed, strict=True):
        require(
            date.fromisoformat(day).isoformat() == day
            and created.astimezone(EASTERN).date()
            <= date.fromisoformat(day)
            <= reported.astimezone(EASTERN).date()
            and row == j.get("session/" + day),
            "capital_period",
            "Paper date or session changed.",
        )
        if row is None:
            missing.append(day)
        else:
            require(
                row["date"] == day
                and row["source"] == "alpaca-paper"
                and created <= timestamp(row["at"]) <= reported
                and timestamp(row["at"]).astimezone(EASTERN).date().isoformat() == day
                and type(row["flat"]) is bool,
                "capital_period",
                "Invalid paper observation.",
            )
            flat += int(row["flat"])
    require(missing == data["missing_dates"], "capital_period", "Missing dates differ.")
    return Period(
        elapsed_days=data["elapsed_days"],
        scheduled=len(days),
        flat=flat,
        missing=len(missing),
        reported=reported,
        reference=ref,
    )


References = dict[str, tuple[str, datetime]]


def _evidence(s: PaperService, j: Journal, at: datetime) -> tuple[References, bool]:
    refs: References = {}
    invalid = False
    q = j.get("qualification_identity")
    if q is not None:
        try:
            qualification(s.root, j, s.config, at, record=False)
            submitted = j.read_artifact(q)["submitted"]
            refs["qualified_candidate"] = (
                q,
                timestamp(submitted["decision"]["decided_at"]),
            )
        except (FoundryError, TypeError, KeyError, ValueError):
            invalid = True
    snapshot = j.get("account")
    if (
        snapshot
        and j.get("state") == "ready"
        and not j.get("stopped")
        and not j.get("last_error")
    ):
        account = Account.model_validate(snapshot)
        if (
            j.get("last_action") == "reconcile"
            and not account.blocked
            and account.digest == s.config.account_digest
            and timedelta(0) <= at - account.observed_at < timedelta(seconds=15)
        ):
            refs["broker_state_known"] = (account.identity, account.observed_at)
    return refs, invalid


def _items(raw: dict[str, Any], refs: References) -> tuple[ReviewItem, ...]:
    source = raw["checklist"]
    judged = raw["verdict"]
    require(
        source["identity"] == judged["checklist_identity"] == CHECKLIST
        and judged["verdict"] == "NOT_READY"
        and judged["ready"] is False
        and len(source["items"]) == len(judged["results"]) == 17,
        "capital_checklist",
        "The locked checklist differs.",
    )
    items = []
    for item, outcome in zip(source["items"], judged["results"], strict=True):
        key = item["key"]
        proof = refs.get(key)
        require(
            outcome["key"] == key and outcome["satisfied"] is (proof is not None),
            "capital_checklist",
            "The evidence inventory differs.",
        )
        items.append(
            ReviewItem(
                key=key,
                category=item["category"],
                requirement=item["requirement"],
                evidence=item["verified_by"],
                measured_at=proof[1] if proof else None,
                reference=proof[0] if proof else None,
                met=proof is not None,
            )
        )
    require(
        len({row.key for row in items}) == 17,
        "capital_checklist",
        "Duplicate requirement.",
    )
    return tuple(items)


def review(
    root: Path, state: Path, service: PaperService | StudyService | None
) -> Review:
    """No HTTP broker reads. Preserve aggregate counts separately from decisions."""
    context: Literal["offline", "unconfigured", "paper", "unbound"] = "unconfigured"
    period = Period()
    refs: References = {}
    invalid = False
    code = code_identity(root)
    try:
        if isinstance(service, PaperService):
            with closing(Journal(service.state)) as j, j.exclusive():
                context = (
                    "unbound" if service.config.account_digest == "0" * 64 else "paper"
                )
                if j.get("config") is not None:
                    require(
                        j.get("config") == service.config.wire()
                        and j.get("code") == code,
                        "capital_binding",
                        "Open the original matching release.",
                    )
                    at = now()
                    period = _period(j, service, at)
                    if context == "paper":
                        refs, invalid = _evidence(service, j, at)
        elif service is not None:
            context = "offline"
        result = Runner(root, state).call(
            "alphaforge",
            "capital-review",
            {"request": {"verified": sorted(refs)}},
            timeout=8,
        )
        items = _items(result, refs)
        require(
            code_identity(root) == code,
            "capital_binding",
            "Code changed during review.",
        )
        return Review(
            reviewed=timestamp(result["verdict"]["decided_at"]),
            code_identity=code,
            context=context,
            period=period,
            checklist=CHECKLIST,
            items=items,
            qualification=(
                "invalid"
                if invalid
                else "verified" if "qualified_candidate" in refs else "absent"
            ),
        )
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise FoundryError(
            "capital_review", "Cannot verify this evidence.", 409
        ) from exc
