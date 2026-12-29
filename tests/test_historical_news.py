"""Exercise the bounded historical feed with inert vendor fixtures."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from pydantic import ValidationError

from signal_foundry.boundary import FoundryError, encode
from signal_foundry.cli import main
from signal_foundry.trading.alpaca import NEWS_PATH, Alpaca
from signal_foundry.trading.engine import Engine
from signal_foundry.trading.entry import _paper
from signal_foundry.trading.news import HeadlineRead, acquire_news, parse
from signal_foundry.trading.service import Action
from signal_foundry.trading.store import Journal
from tests.paper_helpers import NOW, ROOT, config

REQUEST = HeadlineRead(operation="headlines")
ROW = {
    "id": 13,
    "symbols": ["AAA", "CCC", "ZZZ"],
    "created_at": "2026-08-11T13:33:05Z",
    "updated_at": "2026-08-12T12:40:00Z",
    "headline": "<script>never executed</script>",
    "source": "fixture",
}


def page(row=ROW, token=None):
    return {"news": [row], "next_page_token": token}


class History:
    def __init__(self):
        self.results = [page(token="second"), page({**ROW, "id": 14})]
        self.requests = []

    def request(self, host, method, path, *, query, body=None):
        assert (host, method, path, body) == ("data", "GET", NEWS_PATH, None)
        self.requests.append(query)
        return self.results.pop(0)


@pytest.fixture()
def history(tmp_path):
    source = History()
    store = Journal(tmp_path / "ledger")
    engine = Engine(
        ROOT, store, config(enabled=False, account_digest="0" * 64), Alpaca(source)
    )
    engine.initialize()
    try:
        yield engine, source
    finally:
        store.close()


def test_cli_only_reads_all_pages_without_returning_text(history, tmp_path, capsys):
    engine, source = history
    item = parse(ROW, engine.config)
    assert item.available == item.updated + timedelta(minutes=5)
    assert item.symbols == ("AAA", "CCC")
    result = _paper(engine, REQUEST, tmp_path)
    assert source.requests[0]["symbols"] == "AAA,BBB,CCC"
    assert source.requests[1] == dict(source.requests[0], page_token="second")
    assert source.requests[0]["include_content"] == "false"
    assert b"never executed" not in encode(result.wire())
    ref = engine.journal.read_artifact(result.artifact)
    assert ref["count"] == 2 and not ref["vintage_complete"]
    assert (
        acquire_news(
            engine.journal, engine.config, lambda: pytest.fail("cache miss"), NOW
        )
        == result.artifact
    )
    with pytest.raises(ValidationError):
        Action(operation="headlines")
    filename = tmp_path / "conf.json"
    filename.write_bytes(encode(engine.config.wire()))
    cmd = [
        "--paper-config",
        str(filename),
        "--paper-state",
        str(tmp_path / "ledger"),
        "paper",
        "headlines",
    ]
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out) == {"artifact": result.artifact}
    assert main([*cmd, "--symbol", "CCC"]) == 1
    assert "news_symbols" in capsys.readouterr().err
    bad = tmp_path / "ledger" / "artifacts" / (ref["pages"][0] + ".json")
    bad.write_bytes(b"{}")
    with pytest.raises(FoundryError, match="paper_integrity"):
        acquire_news(
            engine.journal, engine.config, lambda: pytest.fail("cache miss"), NOW
        )


@pytest.mark.parametrize(
    "change",
    [
        {"id": True},
        {"headline": " "},
        {"headline": "x" * 4097},
        {"symbols": ["DD"]},
        {"symbols": "AAA"},
        {"symbols": [None]},
        {"updated_at": "2026-09-01T00:00:00Z"},
        {"updated_at": "2026-08-10T00:00:00Z"},
        {"created_at": "2026-08-13"},
        {"source": ""},
    ],
)
def test_records_fail_closed(history, change):
    with pytest.raises(FoundryError, match="news_record"):
        parse({**ROW, **change}, history[0].config)


@pytest.mark.parametrize(
    "pages,reason",
    [
        ([None], "news_page"),
        ([{"news": []}], "news_page"),
        ([{"news": [ROW] * 51, "next_page_token": None}], "news_page"),
        ([page(None)], "news_record"),
        ([page(token="x"), page()], "news_order"),
        (
            [page(token="x"), page({**ROW, "id": 14, "updated_at": ROW["created_at"]})],
            "news_order",
        ),
        ([page(token=3)], "news_token"),
        ([page(token="x"), page({**ROW, "id": 14}, token="x")], "news_token"),
        ([page({**ROW, "id": i + 1}, str(i)) for i in range(24)], "news_capacity"),
    ],
)
def test_failure_does_not_publish(history, pages, reason):
    engine, source = history
    source.results = pages
    with pytest.raises(FoundryError, match=reason):
        _paper(engine, REQUEST, ROOT)
    assert engine.journal.get("news") is None


def test_account_enabled_bound_future_and_stopped_are_refused(history):
    engine, source = history
    for plan in [config(enabled=False), config(account_digest="0" * 64)]:
        with pytest.raises(FoundryError, match="news_profile"):
            acquire_news(engine.journal, plan, lambda: engine.broker, NOW)
    with pytest.raises(FoundryError, match="news_profile"):
        acquire_news(
            engine.journal,
            engine.config,
            lambda: engine.broker,
            NOW - timedelta(days=15),
        )
    engine.journal.stop()
    with pytest.raises(FoundryError, match="news_stopped"):
        _paper(engine, REQUEST, ROOT)
    assert not source.requests
