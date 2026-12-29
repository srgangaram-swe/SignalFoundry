"""Fixed, synthetic Alpaca responses for one offline paper recovery exercise.

The venue commits separately from the client. Its first receipt is initially
invisible to lookup. Only the two scripted DAY orders have a local response.
There is no network fallback, credential input or configurable destination.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.alpaca import submission
from signal_foundry.trading.models import Intent, PaperConfig
from signal_foundry.trading.store import Journal

_ACCOUNT = "fictional-paper-drill"
PROFILE = PaperConfig.model_validate(
    {
        "account_digest": hashlib.sha256(_ACCOUNT.encode()).hexdigest(),
        "quantity": "2",
        "plan": {
            "symbols": ["DEMO", "SAMPLE", "TEST"],
            "feed": "iex",
            "start": "2026-08-01T00:00:00Z",
            "selection_end": "2026-08-15T00:00:00Z",
            "end": "2026-09-01T00:00:00Z",
        },
    }
)
BUY = Intent(
    client_order_id="drill-buy",
    symbol="DEMO",
    side="buy",
    quantity=Decimal(2),
    limit_price=Decimal("25.00"),
)
SELL = Intent(
    client_order_id="drill-sell",
    symbol="DEMO",
    side="sell",
    quantity=Decimal(2),
    limit_price=Decimal("24.97"),
)

# Scripted statements are independent of the engine's fill arithmetic.
_STATEMENTS = {
    "flat": ("1000.00", 0),
    "unconfirmed": ("975.02", 1),
    "partial": ("975.02", 1),
    "filled": ("950.02", 2),
    "sold": ("999.96", 0),
}


def _receipt(intent: Intent, quantity: int, average: str) -> dict[str, object]:
    return {
        **submission(intent),
        "id": "00000000-0000-0000-0000-00000000000" + ("1" if intent == BUY else "2"),
        "status": "filled" if quantity == intent.quantity else "partially_filled",
        "filled_qty": str(quantity),
        "filled_avg_price": average,
    }


@dataclass
class Venue:
    """A private two-order tape. Unsupported requests always fail locally."""

    log: Journal
    stale_clock: bool = False

    @property
    def stage(self) -> str:
        return str(self.log.get("stage") or "flat")

    def _accept(self, body: dict[str, object] | None) -> dict[str, object]:
        if self.stage == "flat" and body == submission(BUY):
            self.log.set("stage", "unconfirmed", kind="simulated_acceptance")
            raise FoundryError(
                "provider_uncertain", "Simulated disconnect after acceptance."
            )
        if self.stage == "filled" and body == submission(SELL):
            self.log.set("stage", "sold", kind="simulated_acceptance")
            return _receipt(SELL, 2, "24.97")
        raise FoundryError("drill_order", "Unexpected simulated order or repeat.")

    def request(
        self,
        host: Literal["paper", "data"],
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, object] | None = None,
    ) -> object:
        stage = self.stage
        cash, shares = _STATEMENTS[stage]
        market = Decimal("24.97") * shares
        now = datetime.now(UTC)
        match host, method, path:
            case "paper", "GET", "/v2/account":
                return {
                    "id": _ACCOUNT,
                    "status": "ACTIVE",
                    "currency": "USD",
                    "cash": cash,
                    "equity": str(Decimal(cash) + market),
                    "buying_power": cash,
                    "trading_blocked": False,
                    "account_blocked": False,
                    "trade_suspended_by_user": False,
                }
            case "paper", "GET", "/v2/positions":
                if not shares:
                    return []
                return [
                    {"symbol": "DEMO", "qty": str(shares), "market_value": str(market)}
                ]
            case "paper", "GET", "/v2/clock":
                return {
                    "timestamp": (
                        now - timedelta(seconds=30) if self.stale_clock else now
                    ),
                    "is_open": True,
                    "next_open": now + timedelta(days=1),
                    "next_close": now + timedelta(hours=1),
                }
            case "data", "GET", "/v2/stocks/quotes/latest":
                book = {"t": now, "bp": "24.99", "ap": "25.00", "bs": 4, "as": 3}
                return {"quotes": dict.fromkeys(PROFILE.plan.symbols, book)}
            case "data", "GET", "/v2/stocks/trades/latest":
                trade = {"t": now, "p": "24.99"}
                return {"trades": dict.fromkeys(PROFILE.plan.symbols, trade)}
            case "paper", "POST", "/v2/orders" if query is None:
                return self._accept(body)
            case "paper", "GET", "/v2/orders":
                return [_receipt(BUY, 1, "24.98")] if stage == "partial" else []
            case "paper", "GET", "/v2/orders:by_client_order_id":
                if query == {"client_order_id": BUY.client_order_id}:
                    if stage == "partial":
                        return _receipt(BUY, 1, "24.98")
                    if stage in {"filled", "sold"}:
                        return _receipt(BUY, 2, "24.99")
                if (
                    query == {"client_order_id": SELL.client_order_id}
                    and stage == "sold"
                ):
                    return _receipt(SELL, 2, "24.97")
                return None
        raise FoundryError("drill_route", "No simulated response for this route.")
