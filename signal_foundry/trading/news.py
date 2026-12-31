"""Historical headlines for offline experiments. No live subscription or NLP here."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Literal

from pydantic import Field

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.alpaca import NEWS_PATH, Alpaca
from signal_foundry.trading.models import PaperConfig, Record, timestamp
from signal_foundry.trading.store import Journal

PAGES = 24
LIMIT = 50
LAG = timedelta(minutes=5)


class HeadlineRead(Record):
    """Operator-only request. No browser, free-form query, or destination."""

    operation: Literal["headlines"]
    symbol: None = None


class Headline(Record):
    item: int = Field(strict=True, ge=1, lt=2**63)
    text: str = Field(min_length=1, max_length=4096)
    source: str = Field(min_length=1, max_length=128)
    symbols: tuple[str, ...] = Field(min_length=1, max_length=5)
    created: datetime
    updated: datetime

    @property
    def available(self) -> datetime:
        """Do not give a revised headline to the original publication minute."""
        return max(self.created, self.updated) + LAG


def parse(raw: object, config: PaperConfig) -> Headline:
    """Treat every headline as plain text. Never follow URLs in a response."""
    try:
        if not isinstance(raw, dict):
            raise ValueError("record")
        names = raw["symbols"]
        if (
            not isinstance(names, list)
            or len(names) > 4096
            or not all(isinstance(s, str) and len(s) <= 64 for s in names)
        ):
            raise ValueError("symbols")
        event = Headline(
            item=raw["id"],
            text=raw["headline"],
            source=raw["source"],
            symbols=tuple(s for s in config.plan.symbols if s in names),
            created=timestamp(raw["created_at"]),
            updated=timestamp(raw["updated_at"]),
        )
        if (
            not event.text.strip()
            or not event.source.strip()
            or not config.plan.start <= event.updated < config.plan.end
            or event.created > event.updated
        ):
            raise ValueError("date")
        return event
    except (KeyError, ValueError, OverflowError) as exc:
        raise FoundryError("news_record", "Invalid historical news item.", 502) from exc


def _check_stop(journal: Journal) -> None:
    if journal.get("stopped"):
        raise FoundryError("news_stopped", "The observation journal has stopped.", 409)


def acquire_news(
    journal: Journal, config: PaperConfig, connect: Callable[[], Alpaca], now: datetime
) -> str:
    """Fetch one frozen date range or verify the immutable cached pages.

    The last journal pointer is published only after the final page. A failed
    request may leave content-addressed pages but cannot publish a partial feed.
    Linear time in bytes, bounded by the worker, page and journal limits.
    """
    plan = config.plan
    if (
        config.enabled
        or config.account_digest != "0" * 64
        or plan.end > now
        or plan.end - plan.start > timedelta(days=31)
    ):
        raise FoundryError(
            "news_profile",
            "Select a disabled, unbound historical profile of at most 31 days.",
            409,
        )
    _check_stop(journal)
    previous = journal.get("news")
    if previous is not None:
        for page in journal.read_artifact(previous)["pages"]:
            journal.read_artifact(page)
        return str(previous)
    transport = connect().transport
    query = {
        "start": plan.start.isoformat(),
        "end": (plan.end - timedelta(microseconds=1)).isoformat(),
        "symbols": ",".join(plan.symbols),
        "limit": str(LIMIT),
        "sort": "asc",
        "include_content": "false",
        "exclude_contentless": "false",
    }
    seen: set[int] = set()
    tokens: set[str] = set()
    pages: list[str] = []
    last = plan.start
    for _ in range(PAGES):
        _check_stop(journal)
        response = transport.request("data", "GET", NEWS_PATH, query=query)
        if (
            not isinstance(response, dict)
            or not isinstance(rows := response.get("news"), list)
            or len(rows) > LIMIT
            or "next_page_token" not in response
        ):
            raise FoundryError("news_page", "Incomplete news response.", 502)
        for row in rows:
            event = parse(row, config)
            if event.item in seen or event.updated < last:
                raise FoundryError(
                    "news_order", "Duplicate or out-of-order historical news.", 502
                )
            seen.add(event.item)
            last = event.updated
        _check_stop(journal)
        pages.append(journal.artifact(response))
        token = response["next_page_token"]
        if token is None:
            artifact = journal.artifact(
                {
                    "schema_version": "historical-headlines-1",
                    "plan": plan.identity,
                    "pages": pages,
                    "count": len(seen),
                    "retrieved_at": now.isoformat(),
                    "vintage_complete": False,
                    "delay_seconds": int(LAG.total_seconds()),
                }
            )
            _check_stop(journal)
            journal.set("news", artifact, kind="headlines")
            return artifact
        if (
            not rows
            or not isinstance(token, str)
            or not 1 <= len(token) <= 2048
            or token in tokens
        ):
            raise FoundryError("news_token", "Invalid news pagination.", 502)
        tokens.add(token)
        query = {**query, "page_token": token}
    raise FoundryError("news_capacity", "Use a smaller historical interval.", 429)
