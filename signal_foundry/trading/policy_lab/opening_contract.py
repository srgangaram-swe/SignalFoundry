"""Check a one-trip study independently of the historical simulation worker."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from signal_foundry.trading.models import Limits, Record, Symbol
from signal_foundry.trading.policy_lab.plan import FEE

if TYPE_CHECKING:
    from signal_foundry.trading.policy_lab.technical_contract import TechnicalDay

OpeningMethod = Literal[
    "early_hold",
    "range",
    "volume",
    "common",
    "graph",
    "hour_hold",
    "rsi",
    "macd",
    "vwap",
    "rvol",
    "vote",
    "price",
    "augmented",
    "veto",
    "combined",
]
TECH: tuple[OpeningMethod, ...] = (
    "hour_hold",
    "rsi",
    "macd",
    "vwap",
    "rvol",
    "vote",
    "price",
    "augmented",
    "veto",
    "combined",
)
HOUR = 60
LATE = HOUR + 1  # 10:31 in New York
METHODS: tuple[OpeningMethod, ...] = (
    "early_hold",
    "range",
    "volume",
    "common",
    "graph",
)
RANGES = ("range", "volume")
ENTRY = 6  # 09:36 in New York
EXIT = 380  # 15:50
LAST_TRIGGER = 59
HISTORY = 20
PRICE_LIMIT = Limits().maximum_order_notional
LOSS = Limits().maximum_session_loss
COST = Decimal(FEE) / 10000
Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Price = Annotated[Finite, Field(gt=0)]
Error = Annotated[Finite, Field(ge=0)]


class OpeningFit(Record):
    """Mean absolute errors in bp, averaged over stocks with observed outcomes."""

    rows: StrictInt = Field(ge=1, le=300)
    common: Error
    graph: Error
    zero: Error


class OpeningTrade(Record):
    """A closed position or a price path that tripped a hard risk limit."""

    symbol: Symbol
    entry: StrictInt = Field(ge=ENTRY, le=LAST_TRIGGER + 2)
    exit: StrictInt = Field(ge=ENTRY + 2, le=EXIT)
    buy: Price
    sell: Price
    low: Price
    # Null for fixed schedules. Relative volume uses only the opening five bars.
    relative: Error | None
    stop: Finite | None
    stopped: bool = Field(strict=True)

    def pnl(self) -> Decimal:
        return Decimal(str(self.sell)) * (1 - COST) - Decimal(str(self.buy)) * (
            1 + COST
        )


class OpeningOrder(Record):
    method: OpeningMethod
    outcome: Literal[
        "idle",
        "no_break",
        "closed",
        "gap",
        "entry_limit",
        "exit_limit",
        "loss_limit",
        "not_run",
    ]
    trade: OpeningTrade | None
    net: Finite | None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Cash and a failed trade must remain distinct in every projection."""
        closed = self.outcome == "closed"
        idle = self.outcome in {"idle", "no_break"}
        if (self.trade is not None) != (
            closed or self.outcome in {"exit_limit", "loss_limit"}
        ):
            raise ValueError("Incomplete opening trade")
        if self.outcome == "no_break" and self.method not in RANGES:
            raise ValueError("Unexpected breakout result")
        if (self.net is not None) != (closed or idle) or (idle and self.net != 0):
            raise ValueError("A failed opening direction cannot be ranked")
        if self.method == "early_hold" and idle:
            raise ValueError("Missing passive purchase")
        t = self.trade
        if t is None:
            return self
        if self.method in RANGES:
            if (
                t.relative is None
                or (self.method == "volume" and t.relative < 1)
                or t.entry < 7
                or t.exit < t.entry + 2
                or t.stop is None
                or t.stop >= t.buy
                or (t.stopped and t.low > t.stop)
                or (not t.stopped and t.exit != EXIT)
            ):
                raise ValueError("Invalid opening range trade")
        elif (
            t.relative is not None
            or t.stop is not None
            or t.stopped
            or t.entry != (LATE if self.method in TECH else ENTRY)
            or t.exit != EXIT
        ):
            raise ValueError("Invalid scheduled trade")
        if (
            t.low > min(t.buy, t.sell)
            or t.buy > PRICE_LIMIT
            or (t.sell > PRICE_LIMIT) != (self.outcome == "exit_limit")
            or (closed and self.net != float(t.pnl()))
        ):
            raise ValueError("Opening prices or charges disagree")
        return self


class OpeningDay(Record):
    """One daily decision per method. The bound uses only observed price pairs."""

    train: OpeningFit
    test: OpeningFit
    observed: Error = Field(le=100)
    missing: StrictInt = Field(ge=0, le=5850)
    orders: tuple[OpeningOrder, ...] = Field(min_length=5, max_length=5)


def audit_opening(
    days: tuple[OpeningDay, ...] | tuple[TechnicalDay, ...],
    symbols: tuple[str, ...],
    methods: tuple[OpeningMethod, ...] = METHODS,
) -> None:
    """Replay hard limits and ensure a failed method stays unranked until reset."""
    carried = {method: Decimal(0) for method in methods}
    invalid: set[OpeningMethod] = set()
    for day in days:
        if (
            tuple(o.method for o in day.orders) != methods
            or day.train.rows < 30
            or day.train.rows > HISTORY * len(symbols)
            or (day.test is not None and day.test.rows > len(symbols))
            or day.missing > len(symbols) * 390
        ):
            raise ValueError("Inconsistent daily research sample")
        prices: dict[tuple[str, int], float] = {}
        for order in day.orders:
            name, t = order.method, order.trade
            if (name in invalid) != (order.outcome == "not_run"):
                raise ValueError("Unresolved opening order")
            if order.net is None:
                invalid.add(name)
            if not t:
                continue
            if t.symbol not in symbols or (
                name == "early_hold" and t.symbol != symbols[0]
            ):
                raise ValueError("Invalid opening stock")
            for minute, price in ((t.entry, t.buy), (t.exit, t.sell)):
                if prices.setdefault((t.symbol, minute), price) != price:
                    raise ValueError("Incompatible simulated prices")
            prior = min(Decimal(0), carried[name])
            at_low = Decimal(str(t.low)) - Decimal(str(t.buy)) * (1 + COST)
            pnl = t.pnl()
            if order.outcome == "exit_limit":
                continue
            if (prior + min(at_low, pnl) <= -LOSS) != (order.outcome == "loss_limit"):
                raise ValueError("Inconsistent opening loss limit")
            if float(pnl) > day.observed:
                raise ValueError("Trade beats the best observed pair")
            carried[name] += pnl
