"""Five invented weeks in the simulated put account. Nothing here is a real price."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Final

from signal_foundry.trading.put_book import Book, step
from signal_foundry.trading.put_market import Quote, listed, name_for
from signal_foundry.trading.put_rule import TREND_DAYS, Put, value, years

FIRST: Final = date(2030, 1, 4)  # A Friday.
PRICE: Final = 50_000.0
VOLATILITY: Final = 0.5
# Is the coin rising on Friday, and how far does it move until it settles?
WEEKS: Final = (
    (True, 0.04),
    (True, -0.04),
    (True, -0.20),
    (False, -0.10),
    (True, 0.02),
)


@dataclass
class Invented:
    """A market with one flat price a week, options at model prices and a wide bid."""

    spots: dict[date, float]
    now: datetime = field(default=datetime.min)

    def _friday(self) -> date:
        day = self.now.date()
        return day - timedelta(days=(day.weekday() - 5) % 7 + 1)

    def volatility(self, day: date) -> float:
        return VOLATILITY

    def spot(self) -> float:
        return self.spots[self._friday()]

    def puts(self, expiry: datetime) -> list[Put]:
        created = expiry - timedelta(days=14)
        puts = [listed(name_for(k, expiry)) for k in range(20_000, 80_000, 1000)]
        return [replace(put, created=created) for put in puts]

    def quote(self, name: str) -> Quote:
        put, spot = listed(name), self.spot()
        left = years(self.now, put.expiry)
        mark = value(spot, put.strike, left, VOLATILITY)
        bid = value(spot, put.strike, left, VOLATILITY - 0.03)
        return Quote(name, self.now, spot, mark, bid, 10.0)

    def delivery(self, day: date) -> float | None:
        return self.spots[day]


def example() -> dict[str, object]:
    """Run the account through the invented weeks in a folder that is then removed."""
    spots, price = {FIRST: PRICE}, PRICE
    for n, (_, move) in enumerate(WEEKS):
        price *= 1 + move
        spots[FIRST + timedelta(days=7 * (n + 1))] = price
    market, weeks = Invented(spots), []
    with tempfile.TemporaryDirectory() as place:
        book = Book(Path(place).resolve() / "put-book", create=True)
        for n in range(len(WEEKS) + 1):
            friday = FIRST + timedelta(days=7 * n)
            up = n < len(WEEKS) and WEEKS[n][0]
            closes = [100.0] * TREND_DAYS + [101.0 if up else 99.0]
            market.now = datetime.combine(friday + timedelta(days=1), time(3, 45), UTC)

            def history(
                _last: date, _count: int, known: list[float] = closes
            ) -> list[float]:
                return known

            said = step(book, market, history, lambda: market.now)
            account = book.account()
            weeks.append(
                {
                    "saturday": str(friday + timedelta(days=1)),
                    "coin": round(spots[friday]),
                    "what_happened": said,
                    "cash": round(account.cash, 2),
                    "value": round(account.equity, 2),
                    "strike": account.sale.put.strike if account.sale else None,
                    "coins_sold": account.sale.quantity if account.sale else None,
                }
            )
    return {"invented": True, "weeks": weeks}
