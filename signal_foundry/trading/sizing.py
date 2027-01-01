"""Pure long-only sizing. No network, credentials, mutable state or submission."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, localcontext

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.models import Account, Limits, Quote, Side

ZERO = Decimal(0)
CENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class Size:
    side: Side
    quantity: Decimal
    price: Decimal
    notional: Decimal


def check_size(
    limits: Limits,
    *,
    delta: Decimal,
    price: Decimal,
    held: Decimal,
    gross: Decimal,
    available: Decimal | None,
    used: int,
    positions: int,
) -> Size:
    """Preserve one exit slot per long position. A partial fill can still need more.

    Historical replays have no account and explicitly omit buying power. All
    broker decisions require observed cash and buying power through quote_size.
    """
    if price <= 0 or not delta:
        raise FoundryError("price_tick", "Unsupported price or quantity.")
    if -delta > held:
        raise FoundryError("short_sale", "This paper strategy cannot sell short.", 409)
    with localcontext() as context:
        context.prec = 60
        notional = abs(delta) * price
        if (
            notional > limits.maximum_order_notional
            or gross + max(delta, ZERO) * price > limits.maximum_position_notional
            or (delta > 0 and available is not None and notional > available)
        ):
            raise FoundryError(
                "notional_limit",
                "Order, position or available-cash limit blocks admission.",
                409,
            )
    reserve = (positions + int(not held)) if delta > 0 else 0
    if used + 1 + reserve > limits.max_orders:
        raise FoundryError(
            "order_limit", "Insufficient order budget including reserved exits.", 409
        )
    return Size("buy" if delta > 0 else "sell", abs(delta), price, notional)


def quote_size(
    limits: Limits,
    symbol: str,
    proposed: int,
    account: Account,
    quote: Quote,
    used: int,
) -> Size | None:
    """Apply the same tick, exposure, cash and budget checks in preview and cycle."""
    current = next((p.quantity for p in account.positions if p.symbol == symbol), ZERO)
    delta = limits.quantity * proposed - current
    if not delta:
        return None
    price = (quote.ask if delta > 0 else quote.bid).quantize(CENT, rounding=ROUND_DOWN)
    return check_size(
        limits,
        delta=delta,
        price=price,
        held=current,
        gross=sum((p.market_value for p in account.positions), ZERO),
        available=min(account.cash, account.buying_power),
        used=used,
        positions=sum(p.quantity > 0 for p in account.positions),
    )
