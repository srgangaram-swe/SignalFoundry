"""Shared paper lifecycle and admission policy for the CLI and Nexus.

An operation holds the process lock, but never a database transaction during
network I/O. Ambiguous dispatch is persisted before transport and can only be
resolved by querying the broker; a 404 after uncertainty never causes resubmission.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from signal_foundry.boundary import (
    FoundryError,
    code_identity,
    encode,
)
from signal_foundry.trading.alpaca import HTTPS, Alpaca, credentials
from signal_foundry.trading.campaign import campaign, record_session
from signal_foundry.trading.data import acquire, research, session
from signal_foundry.trading.forecast import feature, hurdle, on_schedule
from signal_foundry.trading.market import cached, refresh
from signal_foundry.trading.market_time import EASTERN, MINUTE
from signal_foundry.trading.models import (
    TERMINAL,
    Account,
    Bar,
    Desk,
    Intent,
    Order,
    OrderView,
    PaperConfig,
    PaperConnection,
    PaperStatus,
    Preflight,
    Quote,
    SignalPreview,
    timestamp,
)
from signal_foundry.trading.qualification import qualification
from signal_foundry.trading.research import target
from signal_foundry.trading.sizing import quote_size
from signal_foundry.trading.store import Journal
from signal_foundry.trading.study import require_study, workbench


class Engine:
    """One explicit operation on an immutable configuration and private journal."""

    def __init__(
        self,
        root: Path,
        journal: Journal,
        config: PaperConfig,
        broker: Alpaca | None = None,
        *,
        write: Literal["POST", "DELETE"] | None = None,
    ) -> None:
        self.root = root
        self.journal = journal
        self.config = config
        self._broker = broker
        self._write = write if config.enabled else None

    @property
    def broker(self) -> Alpaca:
        if self._broker is None:
            self._broker = Alpaca(HTTPS(self.journal, credentials(), write=self._write))
        return self._broker

    def initialize(self) -> None:
        saved = self.journal.get("config")
        if saved is not None:
            self.bound()
            return
        self.journal.set("config", self.config.wire(), kind="initialize")
        self.journal.set("code", code_identity(self.root), kind="code_identity")
        self.journal.set("created", datetime.now(UTC).isoformat(), kind="created")
        self.journal.set("state", "initialized", kind="state")

    def bound(self) -> None:
        if self.journal.get("config") != self.config.wire() or self.journal.get(
            "code"
        ) != code_identity(self.root):
            raise FoundryError(
                "paper_identity",
                "Code/configuration changed or state is uninitialized. Use a new root.",
                409,
            )

    def status(self, *, details: bool = True) -> PaperStatus:
        """Only expose results attached to this exact code and configuration."""
        saved = self.journal.get("config")
        mismatch = saved is not None and (
            saved != self.config.wire()
            or self.journal.get("code") != code_identity(self.root)
        )
        snapshot = self.journal.get("account")
        account = Account.model_validate(snapshot) if snapshot else None
        stopped = bool(self.journal.get("stopped"))
        state = self.journal.get("state") or "uninitialized"
        blockers = ["Live capability is absent."]
        if mismatch:
            blockers.append(
                "Configuration or code changed. Open the original verified run."
            )
            state = "identity_mismatch"
            account = None
        if not self.config.enabled:
            blockers.append(
                "Paper order submission is disabled in the local configuration."
            )
        if stopped:
            blockers.append(
                "Persistent stop is engaged; this run cannot be re-enabled."
            )
        if state != "ready":
            blockers.append("A qualified, reconciled paper session is required.")
        if self.journal.get("last_error"):
            blockers.append("Last operation failed: " + self.journal.get("last_error"))
        dossier = (self.journal.root / "qualification.json").is_file()
        if not dossier:
            blockers.append("A verified source qualification dossier is missing.")
        return PaperStatus(
            configured=True,
            enabled=self.config.enabled and not mismatch,
            stopped=stopped,
            config_identity=self.config.identity,
            state=state,
            symbols=self.config.plan.symbols,
            feed=self.config.plan.feed,
            maximum_order_notional=str(self.config.maximum_order_notional),
            maximum_position_notional=str(self.config.maximum_position_notional),
            maximum_session_loss=str(self.config.maximum_session_loss),
            orders=len(self.journal.order_keys()),
            events=self.journal.event_count(),
            blockers=tuple(blockers),
            last_action=self.journal.get("last_action") or "none",
            paper_sessions=len(self.journal.get("observed_dates") or []),
            cash=str(account.cash) if account else None,
            equity=str(account.equity) if account else None,
            account_observed_at=account.observed_at.isoformat() if account else None,
            positions=account.positions if account else (),
            desk=self._desk(dossier) if details and not mismatch else None,
            workbench=(
                workbench(self.root, self.journal, self.config)
                if details and not mismatch
                else None
            ),
        )

    def _desk(self, dossier: bool) -> Desk:
        """Bounded local projection. Excludes all order and account identifiers."""
        recent = []
        for key in self.journal.recent_orders():
            row = self.journal.get(key)
            intent = Intent.model_validate(row["intent"])
            order = Order.model_validate(row["order"]) if row["order"] else None
            if key != "order/" + intent.client_order_id or (
                order and order.intent != intent
            ):
                raise FoundryError(
                    "order_divergence", "Inconsistent local order identity.", 409
                )
            recent.append(
                OrderView(
                    symbol=intent.symbol,
                    side=intent.side,
                    quantity=intent.quantity,
                    limit_price=intent.limit_price,
                    state=order.state if order else "unknown",
                    filled=order.filled_quantity if order else None,
                    average_price=order.average_price if order else None,
                )
            )
        check = self.journal.get("preflight")
        return Desk(
            rule=self.config.candidate,
            quantity=self.config.quantity,
            max_orders=self.config.max_orders,
            max_spread_bps=self.config.maximum_spread_bps,
            quote_age_seconds=self.config.quote_age_seconds,
            account_bound=self.config.account_digest != "0" * 64,
            dossier_present=dossier,
            market=(
                cached(self.journal, self.config)
                if not self.config.enabled and self.config.account_digest != "0" * 64
                else None
            ),
            recent=tuple(recent),
            check=(
                Preflight.model_validate(check)
                if check and not self.journal.get("stopped")
                else None
            ),
        )

    def market(self) -> None:
        """Inspect the fixed watchlist independently of the decision engine."""
        self.bound()
        refresh(self.journal, self.config, lambda: self.broker)

    def probe(self, *, expected_number: str | None = None) -> str:
        """Read restrictions and a fresh clock without changing the paper account."""
        self.bound()
        if expected_number is not None and (
            self.config.enabled
            or self.config.account_digest != "0" * 64
            or self.journal.get("stopped")
        ):
            raise FoundryError(
                "paper_binding", "Use a new disabled, unbound profile.", 409
            )
        account = self.broker.account(expected_number=expected_number)
        if expected_number is not None and (
            account.blocked or account.positions or self.broker.open_orders()
        ):
            raise FoundryError(
                "paper_baseline",
                "Bind an unrestricted, flat paper account without orders.",
                409,
            )
        clock = self.broker.clock()
        if abs((datetime.now(UTC) - clock.at).total_seconds()) > 5:
            raise FoundryError("market_clock", "Broker clock is stale.", 409)
        check = PaperConnection(
            checked_at=clock.at,
            market_open=clock.is_open,
            next_open=clock.next_open,
            next_close=clock.next_close,
            account_matches=account.digest == self.config.account_digest,
            restricted=account.blocked,
        )
        self.journal.set("connection", check.wire(), kind="probe")
        return account.digest

    def qualification(self) -> dict[str, Any]:
        return qualification(self.root, self.journal, self.config, datetime.now(UTC))

    def account(self) -> Account:
        account = self.broker.account()
        if account.digest != self.config.account_digest or account.blocked:
            raise FoundryError(
                "account_identity", "Wrong or restricted paper account.", 409
            )
        return account

    def start(self) -> None:
        self.admission_enabled()
        self.qualification()
        if self.journal.get("baseline") is not None:
            self.reconcile()
            return
        account = self.account()
        if account.positions or self.broker.open_orders():
            raise FoundryError(
                "paper_baseline",
                "Start requires a dedicated flat paper account without open orders.",
            )
        self.journal.set("baseline", account.wire(), kind="baseline")
        self.journal.set("account", account.wire(), kind="baseline_snapshot")
        self.journal.set("state", "ready", kind="state")

    def admission_enabled(self) -> None:
        self.bound()
        if not self.config.enabled or self.journal.get("stopped"):
            raise FoundryError(
                "paper_disabled",
                "Paper submission is disabled or permanently stopped.",
                409,
            )

    def reconcile(self) -> Account:
        """Rebuild cash/quantities from cumulative fills, never apply a fill twice.

        A non-atomic broker snapshot may conservatively report a break; a later
        explicit reconciliation can resolve it. Fees/external activity not
        represented by fills cause refusal, never an unexplained cash adjustment.
        """
        baseline_value = self.journal.get("baseline")
        if baseline_value is None:
            raise FoundryError(
                "paper_baseline", "Start a qualified paper session first."
            )
        baseline = Account.model_validate(baseline_value)
        self.account()  # Reject an account switch before accepting order observations.
        expected_cash = baseline.cash
        quantities: dict[str, Decimal] = {}
        known: dict[str, Order] = {}
        broker_ids: set[str] = set()
        self.journal.set("state", "reconciliation_required", kind="state")
        for key in self.journal.order_keys():
            row = self.journal.get(key)
            intent = Intent.model_validate(row["intent"])
            old = (
                Order.model_validate(row["order"]) if row["order"] is not None else None
            )
            latest = (
                old
                if old is not None and old.state in TERMINAL
                else self.broker.lookup(intent.client_order_id)
            )
            if latest is None:
                raise FoundryError(
                    "submission_unknown",
                    "Persisted intent absent at broker; do not resubmit or erase it.",
                    409,
                )
            if (
                key != "order/" + intent.client_order_id
                or latest.intent != intent
                or latest.broker_id in broker_ids
                or (
                    old
                    and (
                        latest.broker_id != old.broker_id
                        or latest.filled_quantity < old.filled_quantity
                        or (
                            latest.filled_quantity == old.filled_quantity
                            and latest.average_price != old.average_price
                        )
                    )
                )
            ):
                raise FoundryError(
                    "order_divergence", "Broker intent/fill history diverged.", 409
                )
            known[intent.client_order_id] = latest
            broker_ids.add(latest.broker_id)
            if old is None or latest != old:
                self.journal.set(
                    key,
                    {"intent": intent.wire(), "order": latest.wire()},
                    kind="order_observation",
                )
            sign = Decimal(1) if intent.side == "buy" else Decimal(-1)
            quantities[intent.symbol] = (
                quantities.get(intent.symbol, Decimal(0))
                + sign * latest.filled_quantity
            )
            expected_cash -= (
                sign * latest.filled_quantity * (latest.average_price or Decimal(0))
            )
        outstanding = {
            key: value for key, value in known.items() if value.state not in TERMINAL
        }
        for order in self.broker.open_orders():
            if order.intent.client_order_id not in known:
                raise FoundryError(
                    "external_order", "An unowned paper order blocks admission.", 409
                )
            if outstanding.pop(order.intent.client_order_id, None) != order:
                raise FoundryError(
                    "order_divergence", "Broker order snapshots disagree.", 409
                )
        if outstanding:
            raise FoundryError(
                "order_divergence", "Recheck the missing working order.", 409
            )
        account = self.account()
        expected = {
            symbol: quantity for symbol, quantity in quantities.items() if quantity
        }
        actual = {p.symbol: p.quantity for p in account.positions if p.quantity}
        if expected != actual or abs(account.cash - expected_cash) > Decimal("0.01"):
            raise FoundryError(
                "account_divergence",
                "Cash/position break; inspect fees, external activity and fills.",
                409,
            )
        reference = self._loss_reference(baseline, account)
        if reference - account.equity >= self.config.maximum_session_loss:
            self.journal.stop()
            raise FoundryError(
                "loss_limit",
                "Paper loss ceiling reached; persistent stop engaged.",
                409,
            )
        self.journal.set("account", account.wire(), kind="reconciliation")
        self.journal.set("state", "ready", kind="state")
        return account

    def _loss_reference(self, baseline: Account, current: Account) -> Decimal:
        """Keep the campaign limit and protect prior-day gains across restarts."""
        date = current.observed_at.astimezone(EASTERN).date().isoformat()
        previous = Account.model_validate(
            self.journal.get("account") or baseline.wire()
        )
        if current.observed_at < previous.observed_at:
            raise FoundryError(
                "admission_expired", "Account time moved backwards.", 409
            )
        anchor = self.journal.get("daily_anchor")
        if anchor is None or date != anchor["date"]:
            anchor = {"date": date, "equity": str(previous.equity)}
            self.journal.set("daily_anchor", anchor, kind="daily_equity")
        return max(baseline.equity, Decimal(anchor["equity"]))

    def _observe(
        self, symbol: str
    ) -> tuple[datetime, datetime, datetime, Quote, tuple[Bar, ...]]:
        """One clock, quote and gap-free feature window inside official hours."""
        if symbol not in self.config.plan.symbols:
            raise FoundryError("paper_symbol", "Symbol is outside the frozen universe.")
        clock = self.broker.clock()
        now = datetime.now(UTC)
        if abs((now - clock.at).total_seconds()) > 5 or not clock.is_open:
            raise FoundryError(
                "market_session", "Market is closed or the broker clock is stale.", 409
            )
        opening, closing = self.session(now.astimezone(EASTERN).date().isoformat())
        end = now.replace(second=0, microsecond=0)
        start = end - self.config.plan.window * MINUTE
        if start < opening or now >= closing or clock.next_close != closing:
            raise FoundryError(
                "feature_session",
                "Check exchange hours and the full feature window.",
                409,
            )
        bars, _ = self.broker.bars(symbol, self.config.plan.feed, start, end)
        if any(b.at < opening or b.at >= closing for b in bars):
            raise FoundryError(
                "feature_session", "Feature crosses exchange hours.", 409
            )
        if len(bars) != self.config.plan.window or bars[-1].at + MINUTE != end:
            raise FoundryError(
                "feature_freshness",
                "A complete current-session window is unavailable.",
                409,
            )
        if any(b.at != start + i * MINUTE or b.volume <= 0 for i, b in enumerate(bars)):
            raise FoundryError(
                "feature_gap", "A missing or untraded minute blocks the decision.", 409
            )
        quote = self.broker.quote(symbol, self.config.plan.feed)
        observed = datetime.now(UTC)
        if (
            not 0
            <= (observed - quote.at).total_seconds()
            <= self.config.quote_age_seconds
        ):
            raise FoundryError("stale_quote", "Quote is future-dated or stale.", 409)
        if observed >= end + MINUTE or observed < end:
            raise FoundryError(
                "feature_freshness", "Minute rolled during acquisition.", 409
            )
        if (quote.ask - quote.bid) / quote.bid * 10000 > self.config.maximum_spread_bps:
            raise FoundryError(
                "spread_limit", "Quoted spread exceeds the configured ceiling.", 409
            )
        return end, opening, closing, quote, bars

    def preview(self, symbol: str) -> SignalPreview:
        """Only GETs. A research forecast has no path to an intent or dossier."""
        self.bound()
        if symbol not in self.config.plan.symbols:
            raise FoundryError("paper_symbol", "Choose a frozen instrument.")
        report = require_study(self.root, self.journal, self.config)
        model = report.instruments[self.config.plan.symbols.index(symbol)].model
        end, opening, closing, _, bars = self._observe(symbol)
        if opening < self.config.plan.end:
            raise FoundryError(
                "preview_overlap", "Preview must follow the study dates.", 409
            )
        prediction = model.predict(feature(bars))
        threshold = hurdle(self.config.plan)
        result = SignalPreview(
            symbol=symbol,
            as_of=end,
            model_identity=model.identity,
            predicted_bps=prediction,
            hurdle_bps=threshold,
            above_hurdle=prediction > threshold,
            on_schedule=on_schedule(opening, closing, end, self.config.plan.window),
        )
        self.journal.set("preview", result.wire(), kind="research_preview")
        return result

    def _target(self, bars: tuple[Bar, ...], closing: datetime, now: datetime) -> int:
        if closing - now <= timedelta(minutes=10):
            return 0
        return target(
            tuple(b.close for b in bars),
            candidate=self.config.candidate,
            threshold_bps=self.config.plan.threshold_bps,
        )

    def preflight(self, symbol: str) -> Preflight:
        """Check a paper rule using GET only, without starting or reconciling.

        The worker cannot call start, qualify, create an intent or use this
        result to admit a cycle. Recheck the clock and window for every action.
        """
        self.bound()
        if symbol not in self.config.plan.symbols:
            raise FoundryError("paper_symbol", "Choose a frozen instrument.")
        self.journal.set("preflight", None, kind="preflight_started")
        account = self.account()
        orders = self.broker.open_orders()
        end, opening, closing, quote, bars = self._observe(symbol)
        if opening < self.config.plan.end:
            raise FoundryError(
                "preview_overlap", "Check a session after the study dates.", 409
            )
        now = datetime.now(UTC)
        proposed = self._target(bars, closing, now)
        cutoff = min(
            end + MINUTE,
            quote.at + timedelta(seconds=self.config.quote_age_seconds),
            account.observed_at + timedelta(seconds=15),
            closing,
        )
        if not max(quote.at, account.observed_at, end) <= now < cutoff:
            raise FoundryError(
                "admission_expired", "Refresh the clock, account and quote.", 409
            )
        held = next(
            (p.quantity for p in account.positions if p.symbol == symbol), Decimal(0)
        )
        desired = self.config.quantity * proposed
        amount = abs(desired - held) * (quote.ask if desired > held else quote.bid)
        reason: Literal["notional_limit", "order_limit", "price_tick"] | None = None
        try:
            sized = quote_size(
                self.config,
                symbol,
                proposed,
                account,
                quote,
                len(self.journal.order_keys()),
            )
            amount = sized.notional if sized else Decimal(0)
        except FoundryError as exc:
            if exc.code == "notional_limit":
                reason = "notional_limit"
            elif exc.code == "order_limit":
                reason = "order_limit"
            elif exc.code == "price_tick":
                reason = "price_tick"
            else:
                raise
        value = Preflight(
            symbol=symbol,
            checked_at=now,
            quote_at=quote.at,
            feature_end=end,
            expires=cutoff,
            spread_bps=float(10000 * (quote.ask - quote.bid) / quote.bid),
            target_shares=desired,
            held_shares=held,
            action="hold" if held == desired else "buy" if held < desired else "sell",
            estimated_value=float(amount),
            open_orders=len(orders),
            size_block=reason,
            exit_window=closing - now <= timedelta(minutes=10),
        )
        self.journal.set("preflight", value.wire(), kind="paper_preflight")
        return value

    def cycle(self, symbol: str) -> None:
        """One bounded symbol decision. Only the two reviewed rules are eligible."""
        self.admission_enabled()
        expires = timestamp(self.qualification()["valid_until"])
        if symbol not in self.config.plan.symbols:
            raise FoundryError("paper_symbol", "Symbol is outside the frozen universe.")
        account = self.reconcile()
        end, _, closing, quote, bars = self._observe(symbol)
        now = datetime.now(UTC)
        decision_key = f"decision/{symbol}"
        if self.journal.get(decision_key) == end.isoformat():
            return
        for key in self.journal.order_keys():
            row = self.journal.get(key)
            if row["order"] is None or row["order"]["state"] not in TERMINAL:
                raise FoundryError(
                    "working_order",
                    "Reconcile or cancel working orders before another decision.",
                    409,
                )
        proposed = self._target(bars, closing, now)
        self.journal.set(decision_key, end.isoformat(), kind="decision")
        size = quote_size(
            self.config,
            symbol,
            proposed,
            account,
            quote,
            len(self.journal.order_keys()),
        )
        if size is None:
            self.journal.append("no_order", {"symbol": symbol, "at": now.isoformat()})
            return
        intent = Intent(
            client_order_id="sf_"
            + hashlib.sha256(
                encode([self.config.identity, symbol, end.isoformat()])
            ).hexdigest()[:40],
            symbol=symbol,
            side=size.side,
            quantity=size.quantity,
            limit_price=size.price,
        )
        self.admission_enabled()
        key = f"order/{intent.client_order_id}"
        dispatch_at = datetime.now(UTC)
        cutoff = min(
            expires,
            end + MINUTE,
            quote.at + timedelta(seconds=self.config.quote_age_seconds),
            account.observed_at + timedelta(seconds=15),
            closing - timedelta(minutes=10) if size.side == "buy" else closing,
        )
        if not max(quote.at, account.observed_at, end) <= dispatch_at < cutoff:
            raise FoundryError(
                "admission_expired",
                "Qualification, market data or account expired before dispatch.",
                409,
            )
        if self.journal.get(key) is not None:
            raise FoundryError(
                "duplicate_intent", "Existing intent requires reconciliation.", 409
            )
        # This transaction must commit before any submission crosses the network.
        self.journal.set(
            key,
            {
                "intent": intent.wire(),
                "order": None,
                "admitted": dispatch_at.isoformat(),
                "expires": cutoff.isoformat(),
            },
            kind="intent",
        )
        self.journal.set("state", "reconciliation_required", kind="state")
        if self.journal.get("stopped"):
            raise FoundryError(
                "paper_disabled",
                "Stop arrived before dispatch; retain intent for reconciliation.",
                409,
            )
        if not dispatch_at <= datetime.now(UTC) < cutoff:
            raise FoundryError(
                "admission_expired", "Dispatch window closed while journaling.", 409
            )
        result = self.broker.submit(intent)
        if result.intent != intent:
            raise FoundryError(
                "order_divergence",
                "Submission response changed the persisted intent.",
                409,
            )
        self.journal.set(
            key,
            {"intent": intent.wire(), "order": result.wire()},
            kind="order_observation",
        )
        self.reconcile()

    def cancel(self) -> None:
        """Stop future admission first, then cancel owned paper orders only."""
        self.journal.stop()
        self.account()
        for key in self.journal.order_keys():
            row = self.journal.get(key)
            cached = row["order"]
            if cached is not None and cached["state"] in TERMINAL:
                continue
            value = self.broker.lookup(key.removeprefix("order/"))
            if value is None:
                raise FoundryError(
                    "submission_unknown",
                    "Owned intent cannot yet be located for cancellation.",
                    409,
                )
            if value.intent != Intent.model_validate(row["intent"]) or (
                cached is not None and cached["broker_id"] != value.broker_id
            ):
                raise FoundryError(
                    "order_divergence", "Refusing to cancel an unverified order.", 409
                )
            if value.state not in TERMINAL:
                self.broker.cancel(value)
        self.journal.append("cancel_requested", {"positions_flattened": False})

    def acquire(self, symbol: str) -> None:
        acquire(
            self.journal, self.config, lambda: self.broker, symbol, datetime.now(UTC)
        )

    def research(self) -> None:
        research(self.journal, self.config)

    def record_session(self) -> None:
        record_session(self.journal, self.broker, self.reconcile(), datetime.now(UTC))

    def session(self, day: str) -> tuple[datetime, datetime]:
        return session(self.broker, day)

    def campaign(self) -> str:
        return campaign(self.journal, self.config, self.broker, datetime.now(UTC))
