"""Invented prices only."""

import math
from decimal import Decimal, Inexact, localcontext
from typing import Any

import pytest

from signal_foundry.trading.crypto_trend import (
    CLOSES,
    ordinary,
    targets,
    yearly_list,
)

UP = [100 * 1.01**day for day in range(CLOSES)]
DOWN = UP[::-1]


def wavy(step: float, drift: float = 0.004) -> list[float]:
    """Swing by an exact amount each day, around a steady rise."""
    price, closes = 100.0, []
    for day in range(CLOSES):
        price *= math.exp(drift + (step if day % 2 else -step))
        closes.append(price)
    return closes


def test_size_falls_as_the_swings_grow() -> None:
    calm, wild = wavy(0.01), wavy(0.10)
    got = targets(UP, {"AAAUSDT": calm, "BBBUSDT": wild})
    assert got["AAAUSDT"] == 0.1
    assert got["BBBUSDT"] == pytest.approx(0.1 * 0.4 / (0.10 * math.sqrt(365)))


@pytest.mark.parametrize(
    ("bitcoin", "coin", "held"),
    [(UP, wavy(0.01), 1), (DOWN, wavy(0.01), 0), (UP, wavy(0.01)[::-1], 0)],
)
def test_both_the_coin_and_bitcoin_must_be_rising(
    bitcoin: list[float], coin: list[float], held: int
) -> None:
    assert bool(targets(bitcoin, {"AAAUSDT": coin})["AAAUSDT"]) == held


def test_a_flat_28_day_return_is_not_rising() -> None:
    coin = wavy(0.01)
    coin[-1] = coin[-29]
    assert targets(UP, {"AAAUSDT": coin}) == {"AAAUSDT": 0.0}
    assert targets([100.0] * CLOSES, {"AAAUSDT": wavy(0.01)}) == {"AAAUSDT": 0.0}


@pytest.mark.parametrize(
    ("gaps", "held"),
    [((), 1), ((0, 1), 1), ((0, 1, 2), 0), ((-1,), 0), ((-29,), 0), ((-5, -12), 0)],
)
def test_gaps(gaps: tuple[int, ...], held: int) -> None:
    # Two gaps inside the last 30 days remove four daily moves, leaving too few.
    coin: list[float | None] = list(wavy(0.01))
    for day in gaps:
        coin[day] = None
    assert bool(targets(UP, {"AAAUSDT": coin})["AAAUSDT"]) == held


def test_no_movement_or_an_unknown_bitcoin_means_cash() -> None:
    steady = [2.0**day for day in range(CLOSES)]
    assert targets(UP, {"AAAUSDT": steady})["AAAUSDT"] in (0.0, 0.1)
    unknown = [*UP[:-1], None]
    assert targets(unknown, {"AAAUSDT": wavy(0.01)}) == {"AAAUSDT": 0.0}


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_bad_prices_and_shapes_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        targets(UP, {"AAAUSDT": [*UP[:-1], bad]})
    with pytest.raises(ValueError, match="91"):
        targets(UP[1:], {})
    with pytest.raises(ValueError, match="ten ordinary"):
        targets(UP, {"BTCUSDT": UP})
    with pytest.raises(ValueError, match="ten ordinary"):
        targets(UP, {f"A{n:02}USDT": UP for n in range(11)})


def test_only_ordinary_coins_are_listed() -> None:
    assert all(map(ordinary, ("ETHUSDT", "JUPUSDT", "SYRUPUSDT", "1INCHUSDT")))
    refused = ("BTCUSDT", "USDCUSDT", "EURUSDT", "WBTCUSDT", "ETHUPUSDT", "ETHBTC")
    assert not any(map(ordinary, refused))


def test_the_list_is_ranked_with_ties_by_name() -> None:
    value = {f"A{n:02}USDT": Decimal(5) for n in range(12)}
    value |= {"ZZZUSDT": Decimal(9), "BTCUSDT": Decimal(99), "NILUSDT": Decimal(0)}
    want = ("ZZZUSDT", *(f"A{n:02}USDT" for n in range(9)))
    assert yearly_list(value) == want
    with pytest.raises(ValueError, match="Fewer than ten"):
        yearly_list({"ZZZUSDT": Decimal(9), "NILUSDT": Decimal(0)})


COINS = [f"AA{index}USDT" for index in range(10)]
GOOD = [0.5 + i * 0.001 for i in range(91)]


@pytest.mark.parametrize("prec", [6, 28, 60])
@pytest.mark.parametrize("trap", [False, True])
def test_cutoff_preserves_full_precision_and_does_not_change_caller(
    prec: int, trap: bool
) -> None:
    values = {key: Decimal("200000000000") for key in COINS[:9]}
    values["AXUSDT"] = Decimal("110000000000.000000000000000001")
    values["ZXUSDT"] = Decimal("110000000000.000000000000000002")
    expected = (*COINS[:9], "ZXUSDT")
    with localcontext() as cx:
        cx.prec = prec
        cx.traps[Inexact] = trap
        cx.clear_flags()
        assert yearly_list(values) == expected
        assert yearly_list(dict(reversed(values.items()))) == expected
        assert cx.prec == prec and not any(cx.flags.values())


@pytest.mark.parametrize(
    "bad",
    [
        Decimal("Infinity"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal(-1),
        True,
        float("inf"),
        2.1,
        "3",
        None,
    ],
)
def test_malformed_turnover_is_never_ranked_or_silently_discarded(bad: Any) -> None:
    data = {k: Decimal(1) for k in COINS}
    data["ZZUSDT"] = bad
    with pytest.raises(ValueError):
        yearly_list(data)


def test_zero_is_inactive_and_ties_are_by_name() -> None:
    amounts = {k: Decimal(1) for k in COINS[::-1]}
    amounts["AAUSDT"] = Decimal(0)
    assert yearly_list(amounts) == tuple(COINS)


@pytest.mark.parametrize(
    "bad",
    [True, False, float("nan"), float("inf"), 10**800, "1", 0, -1],
    ids=["true", "false", "nan", "inf", "too-large", "string", "zero", "negative"],
)
@pytest.mark.parametrize("role", ["coin", "gate", "inactive"])
def test_invalid_close_is_refused_even_while_in_cash(bad: Any, role: str) -> None:
    wrong = [*GOOD[:-1], bad]
    gate = wrong if role == "gate" else GOOD[::-1] if role == "inactive" else GOOD
    assets = {k: GOOD for k in COINS}
    if role != "gate":
        assets[COINS[0]] = wrong
    with pytest.raises(ValueError):
        targets(gate, assets)


@pytest.mark.parametrize("blob", [bytes(range(1, 92)), bytearray(range(1, 92))])
def test_encoded_bytes_are_not_91_candles(blob: Any) -> None:
    with pytest.raises(ValueError):
        targets(GOOD, {k: blob for k in COINS})


def test_no_renormalization_and_no_implicit_exit_omissions() -> None:
    book = {k: list(GOOD) if i == 0 else GOOD[::-1] for i, k in enumerate(COINS)}
    shares = targets(GOOD, book)
    assert set(shares) == set(book)
    assert shares[COINS[0]] == 0.1 and sum(shares.values()) == 0.1
    assert targets(GOOD[::-1], book) == dict.fromkeys(book, 0.0)


def test_a_zero_total_cannot_fill_the_tenth_slot() -> None:
    amounts = dict.fromkeys(COINS, Decimal(1))
    amounts[COINS[-1]] = Decimal(0)
    with pytest.raises(ValueError, match="ten"):
        yearly_list(amounts)


@pytest.mark.parametrize(("gaps", "active"), [((-5,), True), ((-31, -5), False)])
def test_at_least_28_valid_adjacent_moves_are_required(
    gaps: tuple[int, ...], active: bool
) -> None:
    # An interior gap costs two moves. Missing the very first close in
    # the volatility window removes one more, leaving 27 instead of 28.
    coin: list[float | None] = list(wavy(0.01))
    for index in gaps:
        coin[index] = None
    assert (targets(UP, {"AAAUSDT": coin})["AAAUSDT"] > 0) is active
