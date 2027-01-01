"""Invented answers from an invented option venue."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from signal_foundry.trading import put_market
from signal_foundry.trading.put_market import (
    Deribit,
    Unusable,
    fresh,
    listed,
    name_for,
)

EXPIRY = datetime(2030, 1, 11, 8, tzinfo=UTC)
NAME = "BTC_USDC-11JAN30-46000-P"
AT = datetime(2030, 1, 5, 3, 45, tzinfo=UTC)


def ms(at: datetime) -> int:
    return int(at.timestamp() * 1000)


def contract(**change: object) -> dict[str, object]:
    row: dict[str, object] = {
        "instrument_name": NAME,
        "contract_size": 1,
        "min_trade_amount": 0.01,
        "taker_commission": 0.0003,
        "settlement_currency": "USDC",
        "quote_currency": "USDC",
        "base_currency": "BTC",
        "price_index": "btc_usdc",
        "instrument_type": "linear",
        "kind": "option",
        "state": "open",
        "is_active": True,
        "creation_timestamp": ms(AT),
        "option_type": "put",
        "strike": 46000.0,
        "expiration_timestamp": ms(EXPIRY),
    }
    return row | change


def order_book(**change: object) -> dict[str, object]:
    row: dict[str, object] = {
        "instrument_name": NAME,
        "state": "open",
        "timestamp": ms(AT),
        "index_price": 50000.0,
        "mark_price": 460.5,
        "bids": [[450.0, 3.0]],
        "asks": [[475.0, 2.0]],
    }
    return row | change


def venue(answer: object) -> Deribit:
    return Deribit(lambda method, query: answer)


def test_reads_one_contract() -> None:
    (put,) = venue([contract()]).puts(EXPIRY)
    assert (put.name, put.strike, put.expiry) == (NAME, 46000, EXPIRY)
    assert put.created == AT
    quote = venue(order_book()).quote(NAME)
    assert (quote.bid, quote.size, quote.mark, quote.at) == (450, 3, 460.5, AT)
    empty = venue(order_book(bids=[])).quote(NAME)
    assert (empty.bid, empty.size) == (None, 0)


def test_other_contracts_are_passed_over() -> None:
    others = [
        contract(instrument_name="ETH_USDC-11JAN30-4600-P"),
        contract(instrument_name="BTC_USDC-11JAN30-46000-C"),
        contract(instrument_name="BTC-11JAN30-46000-P"),
        contract(instrument_name=None),
        contract(
            instrument_name="BTC_USDC-18JAN30-46000-P",
            expiration_timestamp=ms(EXPIRY + timedelta(days=7)),
        ),
    ]
    assert venue(others).puts(EXPIRY) == []


@pytest.mark.parametrize(
    "change",
    [
        {"contract_size": 10},
        {"min_trade_amount": 0.1},
        {"taker_commission": 0.0005},
        {"settlement_currency": "BTC"},
        {"option_type": "call"},
        {"strike": 47000.0},
        {"strike": None},
        {"expiration_timestamp": True},
        {"expiration_timestamp": 10**400},
        {"expiration_timestamp": 1e300},
        {"expiration_timestamp": ms(EXPIRY + timedelta(days=7))},
        {"instrument_name": "BTC_USDC-18JAN30-46000-P"},
        {"instrument_name": "BTC_USDC-11XYZ30-46000-P"},
        {"instrument_name": "BTC_USDC-31FEB30-46000-P"},
        {"contract_size": True},
        {"price_index": "btc_usd"},
        {"creation_timestamp": ms(EXPIRY)},
        {"creation_timestamp": None},
    ],
)
def test_changed_terms_stop_everything(change: dict[str, object]) -> None:
    with pytest.raises(Unusable):
        venue([contract(**change)]).puts(EXPIRY)


@pytest.mark.parametrize(
    "change",
    [
        {"instrument_name": "BTC_USDC-11JAN30-45000-P"},
        {"state": "closed"},
        {"index_price": 0},
        {"index_price": "50000"},
        {"mark_price": -1},
        {"bids": [[0, 3.0]]},
        {"bids": [[480.0, 3.0]]},
        {"bids": [450.0]},
        {"bids": [[450.0]]},
        {"asks": [[]]},
        {"bids": [[46_000.0, 3.0]], "asks": []},
        {"mark_price": 46_000.5},
        {"best_bid_price": 5.0},
        {"best_bid_amount": 2.0},
        {"timestamp": 10**400},
        {"timestamp": 1e300},
        {"bids": None},
        {"timestamp": None},
    ],
)
def test_bad_quotes_are_refused(change: dict[str, object]) -> None:
    with pytest.raises(Unusable):
        venue(order_book(**change)).quote(NAME)


def test_halted_contracts_do_not_stop_the_others() -> None:
    name = "BTC_USDC-11JAN30-45000-P"
    for change in ({"state": "locked"}, {"is_active": False}, {"is_active": 1}):
        halted = contract(instrument_name=name, strike=45_000.0) | change
        (put,) = venue([halted, contract()]).puts(EXPIRY)
        assert put.name == NAME


def test_a_repeated_listing_is_refused() -> None:
    with pytest.raises(Unusable, match="twice"):
        venue([contract(), contract()]).puts(EXPIRY)


def test_names_both_ways() -> None:
    for day in (1, 11, 30):
        at = datetime(2030, 9, day, 8, tzinfo=UTC)
        put = listed(name_for(46_000, at))
        assert (put.strike, put.expiry) == (46_000, at)
    for bad in ("BTC_USDC-01JAN30-46000-P", "BTC_USDC-1JAN30-046000-P", "x"):
        with pytest.raises(ValueError, match="contracts"):
            listed(bad)


def test_only_known_names_are_asked_for() -> None:
    with pytest.raises(ValueError, match="contracts"):
        venue(order_book()).quote("BTC_USDC-11JAN30-46000-P&x=1")


def test_volatility_needs_that_very_day() -> None:
    day = date(2030, 1, 4)
    edge = ms(datetime(2030, 1, 4, tzinfo=UTC))
    row = [edge, 50.0, 60.0, 40.0, 55.0]
    assert venue({"data": [row]}).volatility(day) == 0.55
    for data in (
        [],
        [[edge + 1, *row[1:]]],
        [row[:4]],
        [[*row[:4], 501.0]],
        [1],
        [row, row],
    ):
        with pytest.raises(Unusable):
            venue({"data": data}).volatility(day)


def test_spot_and_delivery() -> None:
    assert venue({"index_price": 5}).spot() == 5
    with pytest.raises(Unusable):
        venue([]).spot()
    rows = [{"date": "2030-01-11", "delivery_price": 49000.5}]
    day = date(2030, 1, 11)
    assert venue({"data": rows}).delivery(day) == 49000.5
    assert venue({"data": rows}).delivery(day + timedelta(days=1)) is None
    for data in (rows * 2, [{"date": "2030-01-11"}], {}):
        with pytest.raises(Unusable):
            venue({"data": data}).delivery(day)


def test_age_of_a_quote() -> None:
    quote = venue(order_book()).quote(NAME)
    assert fresh(quote, AT + timedelta(minutes=2))
    assert not fresh(quote, AT + timedelta(minutes=2, seconds=1))
    assert fresh(quote, AT)
    assert not fresh(quote, AT - timedelta(microseconds=1))


class Web:
    """Stands in for the connection. It records what was asked."""

    status = 200
    body = b'{"result":{"index_price":5},"testnet":false}'
    asked: list[tuple[str, str]] = []

    def __init__(self, host: str, **_: object) -> None:
        assert host == "www.deribit.com"

    def request(self, verb: str, path: str, headers: dict[str, str]) -> None:
        assert headers == {"User-Agent": "signal-foundry"}
        self.asked.append((verb, path))

    def getresponse(self) -> Web:
        return self

    def read(self, most: int) -> bytes:
        return self.body[:most]

    def close(self) -> None: ...


def test_one_host_and_public_questions_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(put_market.http.client, "HTTPSConnection", Web)
    Web.asked.clear()
    assert Deribit().spot() == 5
    path = "/api/v2/public/get_index_price?index_name=btc_usdc"
    assert Web.asked == [("GET", path)]


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (302, b"{}"),
        (429, b"{}"),
        (200, b"not json"),
        (200, b'{"result":{"index_price":NaN},"testnet":false}'),
        (200, b'{"result":{"index_price":5},"testnet":true}'),
        (200, b'{"result":{"index_price":5}}'),
        (200, b'{"result":{"index_price":5},"error":{},"testnet":false}'),
        (200, b'{"testnet":false}'),
        (200, b"[]"),
        (200, b" " * (4 * 1024 * 1024 + 1)),
    ],
)
def test_bad_answers_are_refused(
    monkeypatch: pytest.MonkeyPatch, status: int, body: bytes
) -> None:
    fake = type("Bad", (Web,), {"status": status, "body": body})
    monkeypatch.setattr(put_market.http.client, "HTTPSConnection", fake)
    with pytest.raises(Unusable):
        Deribit().spot()


def test_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise OSError

    monkeypatch.setattr(Web, "request", broken)
    monkeypatch.setattr(put_market.http.client, "HTTPSConnection", Web)
    with pytest.raises(Unusable, match="did not answer"):
        Deribit().spot()
