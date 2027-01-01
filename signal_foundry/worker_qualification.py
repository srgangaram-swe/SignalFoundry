"""Recompute the preserved AlphaForge rubric in its independently locked runtime."""

from __future__ import annotations

from typing import Any

from signal_foundry.boundary import FoundryError


def verify(payload: dict[str, Any]) -> dict[str, Any]:
    from alphaforge.broker.config import BrokerSessionConfig, authorize_paper_session
    from alphaforge.research.qualification import (
        EvidenceLink,
        QualificationError,
        qualify,
        standard_paper_rubric,
    )

    try:
        rubric = standard_paper_rubric()
        decision = qualify(
            candidate_id=payload["candidate_id"],
            rubric=rubric,
            expected_rubric_identity=payload["rubric_identity"],
            observations=payload["observations"],
            evidence={
                key: tuple(EvidenceLink(**link) for link in links)
                for key, links in payload["evidence"].items()
            },
            plan_hash=payload["plan_hash"],
            decided_at=payload["decided_at"],
        )
        authorize_paper_session(
            BrokerSessionConfig(
                enabled=True,
                endpoint="https://paper-api.alpaca.markets",
                keychain_service="com.signal-foundry.alpaca-paper",
            ),
            qualification=decision,
            environment={},
        )
        result = decision.to_dict()
        if not isinstance(result, dict):
            raise FoundryError(
                "paper_qualification", "Invalid source qualification result."
            )
        return result
    except (KeyError, TypeError, ValueError, QualificationError) as exc:
        raise FoundryError(
            "paper_qualification",
            "The unchanged source paper-qualification gate refused this dossier.",
            409,
        ) from exc


def readiness(payload: dict[str, Any]) -> dict[str, Any]:
    """Use the preserved checklist. No supplied verdicts, overrides or attestations."""
    from datetime import UTC, datetime

    from alphaforge.readiness.checklist import (
        evaluate_readiness,
        minimal_capital_checklist,
    )

    from signal_foundry.capital.ticket import CHECKLIST

    allowed = {"qualified_candidate", "broker_state_known"}
    try:
        keys = payload["verified"]
        if (
            set(payload) != {"verified"}
            or not isinstance(keys, list)
            or len(keys) > len(allowed)
            or not set(keys) <= allowed
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Unexpected evidence inventory")
        checklist = minimal_capital_checklist()
        outcome = evaluate_readiness(
            checklist,
            evidence=dict.fromkeys(keys, True),
            expected_identity=CHECKLIST,
            now=datetime.now(UTC),
        )
        return {"checklist": checklist.to_dict(), "verdict": outcome.to_dict()}
    except (ValueError, KeyError, TypeError) as exc:
        raise FoundryError(
            "capital_review", "Source checklist verification failed.", 409
        ) from exc
