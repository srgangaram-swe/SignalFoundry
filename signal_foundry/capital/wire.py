"""Fixed live TLS endpoints, disjoint secrets and a single reviewed write path.

No general request method. The optional operator inspection constructs a reader,
never an order connection. No credential lookup runs at import or CLI startup.
"""

from __future__ import annotations

import http.client
import os
import re
import ssl
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.capital.desk import Book, now
from signal_foundry.capital.ticket import Mandate, Ticket, require
from signal_foundry.trading.alpaca import FORBIDDEN, submission
from signal_foundry.trading.store import Journal

SERVICE: Final = "com.signal-foundry.alpaca-live"
TRADING: Final = "api.alpaca.markets"
MARKET: Final = "data.alpaca.markets"
MAX_REPLY: Final = 262144
# This distribution has no independently reviewed live mandates. No path,
# API flag, environment variable or submitted document can add one.
RELEASE_MANDATES: Final[frozenset[str]] = frozenset()
DISALLOWED = (
    *FORBIDDEN,
    "APCA_API_BASE_URL",
    "ALPACA_API_KEY_ID",
    "ALPACA_API_SECRET_KEY",
    "ALPACA_API_SECRET",
    "ALPACA_BASE_URL",
    "APCA_API_KEY",
    "SSLKEYLOGFILE",
)
_READ = re.compile(
    r"/v2/(?:account|clock|positions|orders\?status=open&limit=101&nested=false"
    r"|account/activities\?activity_types=FILL&after=[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"T0[34]%3A59%3A59Z&direction=asc&page_size=100"
    r"(?:&page_token=[A-Za-z0-9_\-:%]{1,384})?"
    r"|assets/[A-Z][A-Z0-9.\-]{0,15}"
    r"|orders:by_client_order_id\?client_order_id=sfl-[0-9a-f]{32})"
)
_QUOTE = re.compile(
    r"/v2/stocks/quotes/latest\?symbols=[A-Z][A-Z0-9.\-]{0,15}&feed=sip"
)


class Budget(Journal):
    database_name = "inspection.sqlite"


@dataclass(frozen=True, repr=False)
class LiveKeys:
    identifier: str = field(repr=False)
    secret: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.identifier.startswith("PK") or not all(
            re.fullmatch(r"[a-zA-Z0-9]{8,128}", v)
            for v in (self.identifier, self.secret)
        ):
            raise FoundryError("live_keys", "Check the dedicated live Keychain items.")


def clean_environment() -> None:
    require(
        not any(k in os.environ for k in DISALLOWED),
        "live_environment",
        "Remove broker and TLS logging variables first.",
    )


def _item(account: str) -> str:
    try:
        r = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                SERVICE,
                "-a",
                account,
                "-w",
            ],
            check=False,
            capture_output=True,
            timeout=5,
            env={"PATH": "/usr/bin:/bin"},
        )
        if r.returncode == 0 and len(r.stdout) <= 130:
            return r.stdout.decode("ascii").removesuffix("\n")
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        raise FoundryError(
            "live_keys", "Keychain lookup failed. Check local access.", 503
        ) from None
    raise FoundryError(
        "live_keys", "Cannot read the dedicated live Keychain items.", 503
    )


def live_keys() -> LiveKeys:
    clean_environment()
    require(
        sys.platform == "darwin",
        "live_platform",
        "Live inspection requires macOS Keychain.",
    )
    return LiveKeys(_item("api-key-id"), _item("api-secret-key"))


def release(mandate: Mandate) -> None:
    """An identity must cover the exact dated grant and every binding."""
    require(
        mandate.environment == "alpaca-live" and mandate.identity in RELEASE_MANDATES,
        "live_disabled",
        "This release has no matching live deployment.",
    )
    mandate.current(now())


def _reply(response: http.client.HTTPResponse, *, lookup: bool) -> Any:
    if lookup and response.status == 404:
        return None
    if (
        response.status != 200
        or response.getheader("Content-Encoding", "identity") != "identity"
    ):
        raise FoundryError(
            "live_refused", "Broker response refused. Check the account.", 502
        )
    data = response.read(MAX_REPLY + 1)
    if not data or len(data) > MAX_REPLY:
        raise FoundryError("live_response", "Empty or oversized broker response.", 502)
    return decode(data, MAX_REPLY)


class LiveReads:
    """GET only. The caller also enforces a clean process and wall deadline."""

    def __init__(self, keys: LiveKeys, budget: Journal) -> None:
        clean_environment()
        if type(keys) is not LiveKeys:
            raise FoundryError("live_keys", "A separate live credential is required.")
        self._keys = keys
        self._budget = budget
        self._deadline = time.monotonic() + 20
        self._remaining = 20

    def _connection(self, host: str) -> http.client.HTTPSConnection:
        clean_environment()
        remaining = self._deadline - time.monotonic()
        require(
            host in (TRADING, MARKET) and self._remaining > 0 and remaining > 0,
            "live_budget",
            "The live request budget was exhausted.",
        )
        self._remaining -= 1
        self._budget.request(time.time())
        return http.client.HTTPSConnection(
            host, timeout=min(4, remaining), context=ssl.create_default_context()
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            "APCA-API-KEY-ID": self._keys.identifier,
            "APCA-API-SECRET-KEY": self._keys.secret,
        }

    def get(self, path: str) -> Any:
        require(
            bool(_READ.fullmatch(path) or _QUOTE.fullmatch(path)),
            "live_target",
            "Unknown live read operation.",
        )
        connection = self._connection(MARKET if _QUOTE.fullmatch(path) else TRADING)
        try:
            connection.request("GET", path, headers=self._headers())
            return _reply(
                connection.getresponse(),
                lookup=path.startswith("/v2/orders:by_client_order_id?"),
            )
        except (OSError, http.client.HTTPException):
            raise FoundryError(
                "live_unavailable", "Cannot verify the live account.", 502
            ) from None
        finally:
            connection.close()


class OrderWire(LiveReads):
    """Dormant protocol adapter. The inspection process only constructs LiveReads."""

    def __init__(self, keys: LiveKeys, budget: Book, m: Mandate) -> None:
        release(m)
        super().__init__(keys, budget)
        # The operator can spend up to 45 seconds at the physical terminal.
        # Each request still has a four-second deadline and a second risk check.
        self._deadline += 45
        self._book = budget
        self._mandate = m

    def transmit(self, ticket: Ticket, claim: Callable[[], None]) -> Any:
        m = self._mandate
        release(m)
        ticket.current(m, now())
        require(
            ticket.environment == "alpaca-live"
            and bool(re.fullmatch("sfl-[0-9a-f]{32}", ticket.intent.client_order_id)),
            "live_binding",
            "A ticket cannot cross environments.",
        )
        body = encode(submission(ticket.intent), 1024)
        connection = self._connection(TRADING)
        try:
            connection.connect()
            # Do not let http.client reopen and resend on a different socket.
            connection.auto_open = False
            release(m)
            claim()
            self._book.seal(ticket)
            ticket.current(m, now())
            require(
                time.monotonic() < self._deadline and not self._budget.get("stopped"),
                "live_expired",
                "Stopped or timed out before transmission.",
            )
            connection.request("POST", "/v2/orders", body=body, headers=self._headers())
            return _reply(connection.getresponse(), lookup=False)
        except (OSError, http.client.HTTPException):
            raise FoundryError(
                "live_uncertain", "Outcome unknown. Reconcile without retry.", 502
            ) from None
        finally:
            connection.close()
