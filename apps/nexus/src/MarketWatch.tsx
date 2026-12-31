import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, type PaperStatus, type ResearchClient } from "./api";
import { eastern, REFRESH_MS } from "./performance";
import "./market.css";

type Desk = NonNullable<PaperStatus["desk"]>;
type View = NonNullable<Desk["market"]>;
type Snapshot = NonNullable<View["snapshot"]>;
type Row = Snapshot["rows"][number];
const LIMIT_MS = 15 * 60 * 1000;
const fmt = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 8,
});

function price(value: string) {
  return fmt.format(Number(value));
}
function age(time: string, now: number) {
  return (now - Date.parse(time)) / 1000;
}

function aligned(state: PaperStatus, snapshot: Snapshot) {
  return (
    state.feed === snapshot.feed &&
    snapshot.rows.length === state.symbols.length &&
    snapshot.rows.every(
      (row, i) =>
        row.symbol === state.symbols[i] &&
        (row.trade === null || Number.isFinite(Date.parse(row.trade.at))) &&
        (row.state === "two_sided"
          ? row.quote?.at === row.at &&
            Number(row.quote.bid) <= Number(row.quote.ask)
          : row.quote === null) &&
        (row.at === null
          ? row.state === "missing"
          : Number.isFinite(Date.parse(row.at))),
    ) &&
    [
      snapshot.received_at,
      snapshot.clock.at,
      snapshot.clock.next_close,
      snapshot.clock.next_open,
    ].every((value) => Number.isFinite(Date.parse(value)))
  );
}

function statusOf(row: Row, current: boolean, now: number, expiry: number) {
  if (row.state === "missing") return "No quote";
  if (row.state === "one_sided") return "One side only";
  if (row.state === "empty") return "Empty book";
  if (!current) return "Historical";
  if (
    !row.quote ||
    !(age(row.quote.at, now) >= 0 && age(row.quote.at, now) < expiry)
  )
    return "Stale";
  return "Two sides";
}

function Book({
  row,
  current,
  now,
  expiry,
}: {
  row: Row;
  current: boolean;
  now: number;
  expiry: number;
}) {
  const quality = statusOf(row, current, now, expiry);
  const bid = Number(row.quote?.bid);
  const ask = Number(row.quote?.ask);
  const spread =
    quality === "Two sides" && ask >= bid && bid > 0
      ? ((20000 * (ask - bid)) / (ask + bid)).toFixed(2) + " bp"
      : "Unavailable";
  return (
    <article className="quote-row" aria-label={row.symbol}>
      <header>
        <h3>{row.symbol}</h3>
        <span className={quality === "Two sides" ? "positive" : "muted"}>
          {quality}
        </span>
        <small>
          {row.at ? "Quoted " + eastern(row.at) : "No timestamp received"}
        </small>
      </header>
      <dl className={quality === "Two sides" ? "current-quote" : "muted"}>
        {row.quote ? (
          <>
            <div>
              <dt>Bid</dt>
              <dd>{price(row.quote.bid)}</dd>
            </div>
            <div>
              <dt>Ask</dt>
              <dd>{price(row.quote.ask)}</dd>
            </div>
            <div>
              <dt>Spread / midpoint</dt>
              <dd>{spread}</dd>
            </div>
          </>
        ) : (
          <div className="missing-pair">
            <dt>Bid, ask and spread</dt>
            <dd>No two-sided quote received</dd>
          </div>
        )}
        <div className="trade-reference">
          <dt>Last eligible trade</dt>
          {row.trade ? (
            <>
              <dd>{price(row.trade.price)}</dd>
              <dd>{eastern(row.trade.at)}</dd>
            </>
          ) : (
            <dd>No trade reported</dd>
          )}
        </div>
      </dl>
    </article>
  );
}

/** Mounting this view reads local state only. The user owns each run. */
export function MarketWatch({
  client,
  state,
  unverified,
  onReadStart,
  onRead,
}: {
  client: ResearchClient;
  state: PaperStatus;
  unverified: boolean;
  onReadStart: () => void;
  onRead: (next: PaperStatus) => void;
}) {
  const [now, setNow] = useState(() => Date.now());
  const [active, setActive] = useState<"once" | "watch" | null>(null);
  const [note, setNote] = useState("");
  const [failure, setFailure] = useState("");
  const pending = useRef<AbortController | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const market = state.desk?.market;
  const observed = market?.snapshot;
  const snapshot = observed && aligned(state, observed) ? observed : null;
  const eligible =
    state.environment === "alpaca-paper" &&
    state.configured &&
    !state.stopped &&
    !state.enabled &&
    state.state === "initialized" &&
    state.desk?.account_bound &&
    market;
  const expiry = state.desk?.quote_age_seconds ?? 0;
  const historical =
    unverified || market?.pending_or_failed === true || Boolean(failure);

  const cancel = useCallback(() => {
    pending.current?.abort();
    pending.current = null;
    window.clearTimeout(timer.current);
  }, []);
  const pause = useCallback(
    (message: string) => {
      cancel();
      setActive(null);
      setNote(message);
    },
    [cancel],
  );
  useEffect(() => {
    function hide() {
      if (document.hidden) pause("Refresh paused while this tab was hidden.");
      else setNow(Date.now());
    }
    document.addEventListener("visibilitychange", hide);
    const clock = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => {
      window.clearInterval(clock);
      document.removeEventListener("visibilitychange", hide);
      cancel();
    };
  }, [pause, cancel]);
  function start(mode: "once" | "watch") {
    if (!eligible || pending.current || document.hidden) return;
    let reads = eligible.reads;
    const controller = new AbortController();
    const end = performance.now() + LIMIT_MS;
    pending.current = controller;
    setActive(mode);
    setNote("");
    setFailure("");
    const cancelled = () => controller.signal.aborted;
    async function read() {
      if (cancelled()) return;
      if (performance.now() >= end || document.hidden) {
        pause("Watch ended. Start another watch when needed.");
        return;
      }
      try {
        onReadStart();
        const { status: next } = await client.paperAction(
          { operation: "market", symbol: null },
          controller.signal,
        );
        if (cancelled()) return;
        const display = next.desk?.market;
        const sample = display?.snapshot;
        if (
          !sample ||
          !aligned(next, sample) ||
          next.config_identity !== state.config_identity ||
          !next.desk?.account_bound ||
          next.enabled ||
          next.stopped ||
          display.reads <= reads ||
          display.pending_or_failed
        ) {
          throw new Error("Invalid observation");
        }
        reads = display.reads;
        onRead(next);
        setNow(Date.now());
        if (mode === "once" || !sample.clock.is_open) {
          pause(
            sample.clock.is_open
              ? "Check complete."
              : "Market closed. Automatic checks are paused.",
          );
          return;
        }
        // Delay from completion. Several tabs cannot overlap a worker or
        // accelerate the persisted local cadence by restarting a watch.
        timer.current = window.setTimeout(() => {
          void read();
        }, REFRESH_MS);
      } catch (error) {
        if (cancelled()) return;
        pause("");
        setFailure(
          error instanceof ApiError
            ? error.message
            : "Could not verify the latest paper observation.",
        );
      }
    }
    void read();
  }
  const clock = snapshot?.clock;
  const transition =
    clock && (clock.is_open ? clock.next_close : clock.next_open);
  const delayed = Boolean(
    snapshot &&
    (!eligible ||
      historical ||
      !transition ||
      age(transition, now) >= 0 ||
      age(snapshot.received_at, now) < 0 ||
      age(snapshot.received_at, now) >= expiry),
  );
  const current = Boolean(clock?.is_open && !delayed);
  return (
    <section className="panel market" aria-labelledby="quotes-title">
      <div className="lab-row">
        <div>
          <h2 id="quotes-title">
            {!clock
              ? "Check the market"
              : (delayed ? "Last check · " : "") +
                (clock.is_open ? "Market open" : "Market closed")}
          </h2>
          <p className="market-feed">
            {state.feed === "iex"
              ? "IEX · Single exchange"
              : state.feed === "sip"
                ? "SIP · Consolidated"
                : "No paper feed"}
          </p>
          {clock && (
            <p>
              {clock.is_open ? "Session close" : "Next open"} ·{" "}
              {eastern(transition)}
            </p>
          )}
        </div>
        {eligible && (
          <div className="actions">
            {active ? (
              <button
                className="primary"
                onClick={() => {
                  pause("Refresh paused. Saved prices remain visible.");
                }}
              >
                Pause refresh
              </button>
            ) : (
              <>
                <button
                  onClick={() => {
                    start("once");
                  }}
                >
                  Check once
                </button>
                <button
                  className="primary"
                  onClick={() => {
                    start("watch");
                  }}
                >
                  Watch for 15 min
                </button>
              </>
            )}
          </div>
        )}
      </div>
      {!eligible && !state.stopped && (
        <p>
          Open a verified, disabled paper profile. A historical study or an
          enabled session cannot watch the feed.
        </p>
      )}
      {eligible && (
        <p className="muted">
          Each check reads the paper account, open orders, quotes, trades and
          exchange clock. A watch checks again five seconds after each response.
          It stops if a check fails, the market closes or you leave this tab.
        </p>
      )}
      <div role="status">
        {active === "watch"
          ? "Watching for up to 15 minutes."
          : active
            ? "Reading the feed…"
            : note}
      </div>
      {failure && (
        <p role="alert" className="error">
          {failure} Refresh paused. Treat previous prices as historical.
        </p>
      )}
      {observed && !snapshot && (
        <p role="alert" className="error">
          The saved quotes disagree with the watchlist.
        </p>
      )}
      {historical && !failure && !active && (
        <p>
          The latest check is unfinished or failed. Any saved prices are
          historical.
        </p>
      )}
      {snapshot && (
        <>
          <div className="quote-grid">
            {snapshot.rows.map((row) => (
              <Book
                row={row}
                key={row.symbol}
                current={current}
                now={now}
                expiry={expiry}
              />
            ))}
          </div>
          <p>
            Last receipt · {eastern(snapshot.received_at)}. Prices are in USD.
            The last eligible trade can be hours old.
          </p>
          <p>
            We show the spread in basis points relative to the bid-ask midpoint.
            The rule check uses the bid. During regular hours, both sides must
            be verified and less than {expiry} seconds old to show a spread.
          </p>
        </>
      )}
      {eligible && !snapshot && (
        <div className="quote-blank">
          <strong>{state.symbols.join("  ·  ")}</strong>
          <p>
            No verified prices here yet. Choose Check once to read the
            configured feed.
          </p>
        </div>
      )}
      <div className="market-guide">
        <div>
          <h3>What this feed covers</h3>
          <p>
            {state.feed === "iex"
              ? "IEX reports one venue. A missing minute can block a forecast even when other exchanges traded. A consolidated backtest uses different inputs."
              : "A quote requires access to the selected feed. Historical access alone does not guarantee a current quote."}
          </p>
        </div>
        <div>
          <h3>Pausing and stopping</h3>
          <p>
            Pause refresh ends browser checks. Emergency stop permanently blocks
            new decisions in this journal. Neither action cancels an order or
            closes a position.
          </p>
        </div>
      </div>
    </section>
  );
}
