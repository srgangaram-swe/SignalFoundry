"""Pure bookkeeping for one small crypto paper campaign.

Nothing here reads a clock, a file or a network. The account is the only proof of what
is held. An order's own report is believed once the account's cash and coins agree.

Fees leave after a trade, in the coin bought or the dollars received, and can be
posted later. The book therefore allows each amount to shrink by the largest fee and no
further. Nothing may grow without an order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Final, Literal, Protocol

ZERO: Final = Decimal(0)
MAX_FEE: Final = Decimal("0.003")  # The published highest rate is 0.25%.
CASH_SLACK: Final = Decimal("0.02")  # Cash can be reported in whole cents.
PRICE_SLACK: Final = Decimal("0.0005")  # Average prices are reported rounded.
COIN_SLACK: Final = Decimal("0.00000001")
# A quiet coin's best quote can stand for a minute. A limit order bounds the harm.
QUOTE_AGE: Final = timedelta(seconds=180)
CLOCK_STEP: Final = timedelta(seconds=2)  # The provider's date has whole seconds.
SKIP: Final = Decimal("0.002")  # Leave a difference this small alone, as tested.
MAX_SPREAD: Final = Decimal("0.01")
REACH: Final = Decimal("0.0025")  # How far past the quote a limit may go.
EXIT_REACH: Final = Decimal("0.01")

Side = Literal["buy", "sell"]


class Uncertain(Exception):
    """An order may or may not have arrived. Look it up. Never send it again."""


class Unavailable(Exception):
    """A read failed or made no sense. Nothing was sent."""


@dataclass(frozen=True, slots=True)
class Coin:
    """One USD pair in the account. ``bid`` and ``ask`` are None without a quote."""

    pair: str
    quantity: Decimal
    available: Decimal
    bid: Decimal | None
    ask: Decimal | None
    quoted_at: datetime | None
    tradable: bool
    minimum: Decimal
    increment: Decimal
    price_increment: Decimal


@dataclass(frozen=True, slots=True)
class View:
    """One reading. ``coins`` has every requested pair, including those not held."""

    account: str  # A digest, never the account number.
    at: datetime  # The provider's clock.
    cash: Decimal
    blocked: bool
    coins: Mapping[str, Coin]
    working: tuple[str, ...]  # Our names for every open order.
    foreign: tuple[str, ...]  # Positions outside the requested pairs.
    # What the provider will let a purchase spend. None means it did not say.
    buying_power: Decimal | None = None
    # Each open order as listed, to compare with the saved one.
    reports: tuple[Fill, ...] = ()


@dataclass(frozen=True, slots=True)
class Order:
    """Always a limit order that fills at once or is cancelled."""

    client: str
    pair: str
    side: Side
    quantity: Decimal
    limit: Decimal


@dataclass(frozen=True, slots=True)
class Fill:
    """``price`` is the average. ``quantity`` is before any fee taken in coin."""

    order: Order  # As the provider reports it, to compare with the saved one.
    done: bool
    quantity: Decimal
    price: Decimal
    broker_id: str


class Broker(Protocol):
    def view(self, pairs: tuple[str, ...]) -> View:
        """Read everything afresh or raise Unavailable."""

    def find(self, client: str) -> Fill | None:
        """Return None only when the provider says the order does not exist."""

    def submit(self, order: Order, claim: Callable[[], None]) -> Fill | None:
        """Connect, call ``claim`` and only then send. Raise Uncertain after that.

        Return what the reply said about the order. It is not proof of a result.
        """

    def cancel(self, broker_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class Held:
    quantity: Decimal = ZERO
    room: Decimal = ZERO  # Fees that may still be taken from it.


@dataclass(frozen=True, slots=True)
class Book:
    """What the account last proved it held."""

    cash: Held
    coins: Mapping[str, Held] = field(default_factory=dict)


def _agree(
    was: Held, change: Decimal, fee: Decimal, now: Decimal, slack: Decimal
) -> Held | None:
    """Return what is held now, or None if it is not what the change explains.

    Rounding is forgiven once, with the trade that caused it. Forgiving it at every
    reading would let a small unexplained drift add up without limit.
    """
    if not change and not fee:
        slack = ZERO
    most = was.quantity + change
    room = was.room + fee
    if not most - room - slack <= now <= most + slack:
        return None
    left = max(ZERO, room - max(ZERO, most - now))
    return Held(now, left if now else ZERO)


def settle(book: Book, view: View, *reports: tuple[Order, Fill]) -> Book | None:
    """Return the new book, or None while the account does not agree.

    Give every order believed to have finished, with its report. Without any,
    nothing may have moved except a late fee.
    """
    if view.coins.keys() != book.coins.keys():
        return None
    change = dict.fromkeys(book.coins, ZERO)
    fee = dict.fromkeys(book.coins, ZERO)
    cash = cash_fee = ZERO
    slack = CASH_SLACK
    for order, fill in reports:
        past = (
            fill.price > order.limit
            if order.side == "buy"
            else fill.price < order.limit
        )
        if fill.order != order or fill.quantity > order.quantity:
            return None
        if not fill.quantity:
            continue
        if past or order.pair not in change:
            return None
        value = fill.quantity * fill.price
        slack += value * PRICE_SLACK
        if order.side == "buy":
            change[order.pair] += fill.quantity
            fee[order.pair] += fill.quantity * MAX_FEE
            cash -= value
        else:
            change[order.pair] -= fill.quantity
            cash += value
            cash_fee += value * MAX_FEE
    money = _agree(book.cash, cash, cash_fee, view.cash, slack)
    if money is None:
        return None
    coins = {}
    for pair, was in book.coins.items():
        now = view.coins[pair].quantity
        held = _agree(was, change[pair], fee[pair], now, COIN_SLACK)
        if held is None:
            return None
        coins[pair] = held
    return Book(money, coins)


def quote(coin: Coin, now: datetime) -> tuple[Decimal, Decimal] | None:
    """Return bid and ask if both exist, make sense and are recent."""
    if coin.bid is None or coin.ask is None or coin.quoted_at is None:
        return None
    recent = -CLOCK_STEP <= now - coin.quoted_at <= QUOTE_AGE
    return (coin.bid, coin.ask) if recent and 0 < coin.bid <= coin.ask else None


def equity(cash: Decimal, view: View) -> Decimal | None:
    """Value every coin at its bid. None if one that is held has no usable quote."""
    total = cash
    for coin in view.coins.values():
        if coin.quantity:
            prices = quote(coin, view.at)
            if prices is None:
                return None
            total += coin.quantity * prices[0]
    return total


def _down(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(ROUND_FLOOR) * step


def _up(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(ROUND_CEILING) * step


def goals(
    shares: Mapping[str, float],
    total: Decimal,
    view: View,
    *,
    patient: bool = True,
    top: float = 0.1,
) -> dict[str, Decimal] | None:
    """Turn shares of the account into coins once, so later prices move nothing.

    None means a coin to buy has no usable quote yet. Without patience that coin is
    left as it is. One the provider no longer trades keeps its share in cash.
    """
    if shares.keys() != view.coins.keys():
        raise ValueError("Give one share for every coin")
    if not all(0 <= share <= top for share in shares.values()):
        raise ValueError("A share is above the most this rule allows")
    result = {}
    for pair, share in shares.items():
        coin = view.coins[pair]
        if share == 0 or not coin.tradable:
            result[pair] = ZERO
            continue
        prices = quote(coin, view.at)
        if prices is None:
            if patient:
                return None
            result[pair] = coin.quantity
            continue
        middle = (prices[0] + prices[1]) / 2
        result[pair] = _down(Decimal(repr(share)) * total / middle, coin.increment)
    return result


def _gap(coin: Coin, goal: Decimal, total: Decimal, price: Decimal) -> Decimal:
    """Coins still to buy (positive) or sell. Zero when what is left is too small."""
    gap = goal - coin.quantity
    small = goal > 0 and coin.quantity > 0 and abs(gap) * price < SKIP * total
    return ZERO if small or abs(gap) < coin.minimum else gap


def pick(
    goal: Mapping[str, Decimal],
    view: View,
    *,
    most: Mapping[str, Decimal],
    spent: Mapping[str, Decimal],
    total: Decimal,
    cash: Decimal,
    buy: bool,
    sell: bool,
    leaving: bool,
    skip: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[str, Side, Decimal, Decimal] | None:
    """Choose the next order: pair, side, quantity and limit. Sales come first.

    ``most`` is the dollars each coin may reach, so a delay cannot raise the stake.
    ``spent`` is what this week's purchases already cost, whatever they are worth now.
    ``skip`` names each side and coin that has used up its attempts. ``leaving``
    accepts a worse price, for a loss limit or an exit request.
    """
    waiting = False
    for pair in sorted(goal):
        coin, prices = view.coins[pair], quote(view.coins[pair], view.at)
        mark = prices[0] if prices else ZERO
        gap = (
            _gap(coin, goal[pair], total, mark)
            if prices
            else goal[pair] - coin.quantity
        )
        if gap >= 0 or not coin.tradable:
            continue
        waiting = True
        if not sell or prices is None or ("sell", pair) in skip:
            continue
        amount = _down(min(-gap, coin.available), coin.increment)
        reach = EXIT_REACH if leaving else REACH
        limit = _up(mark * (1 - reach), coin.price_increment)
        if amount >= coin.minimum:
            return pair, "sell", amount, limit
    if waiting or not buy:
        return None
    for pair in sorted(goal):
        coin, prices = view.coins[pair], quote(view.coins[pair], view.at)
        if prices is None or not coin.tradable or ("buy", pair) in skip:
            continue
        bid, ask = prices
        gap = _gap(coin, goal[pair], total, ask)
        if gap <= 0 or ask - bid > MAX_SPREAD * bid:
            continue
        limit = max(ask, _down(ask * (1 + REACH), coin.price_increment))
        used = max(coin.quantity * ask, spent.get(pair, ZERO))
        spend = max(ZERO, min(cash, most[pair] - used))
        amount = _down(min(gap, spend / limit), coin.increment)
        # What is left after the fee must be enough to sell again.
        left = _down((coin.quantity + amount) * (1 - MAX_FEE), coin.increment)
        if amount >= coin.minimum and left >= coin.minimum:
            return pair, "buy", amount, limit
    return None
