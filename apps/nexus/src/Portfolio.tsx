import { useEffect, useState } from "react";
import {
  ApiError,
  type Portfolio as Snapshot,
  type ResearchClient,
} from "./api";
import { dollars } from "./IntradayView";
import { change, eastern, elapsed, REFRESH_MS } from "./performance";

const MAX_AGE = REFRESH_MS * 2;
const stale = "The broker snapshot is stale. Waiting for fresh data.";
const dollarsOrBlank = (n: string | null) =>
  n === null ? "—" : dollars(Number(n));
const reasons = {
  incomplete: "Some fills are missing or outside this trading date.",
  carried_or_changed:
    "Today's fills do not explain the current position. Check overnight holdings or position changes.",
  ambiguous_sequence: "The broker returned duplicate or out-of-order fills.",
  unsupported: "This session includes an unsupported activity.",
};
function Account({ data }: { data: Snapshot }) {
  const [page, setPage] = useState(0);
  const rows = data.ledger.slice().reverse();
  const last = Math.max(0, Math.ceil(rows.length / 10) - 1);
  const current = Math.min(page, last);
  const duration =
    data.started && data.observed_at
      ? elapsed(
          (Date.parse(data.observed_at) - Date.parse(data.started)) / 1000,
        )
      : "—";
  return (
    <>
      <div className="lab-row time-head">
        <div>
          <p className="eyebrow">
            {data.environment === "alpaca-live"
              ? "LIVE ACCOUNT"
              : "PAPER ACCOUNT"}{" "}
            · READ ONLY
          </p>
          <strong>
            {data.market_open ? "Market open" : "Market closed"} ·{" "}
            {eastern(data.observed_at)}
          </strong>
        </div>
        <div className="clock-face">
          <span>Since the first fill today</span>
          <strong>{duration}</strong>
        </div>
      </div>
      {data.restricted && (
        <p className="error" role="alert">
          Account restricted. Check the broker dashboard.
        </p>
      )}
      {data.problem && (
        <p className="error" role="alert">
          {reasons[data.problem]} Session P&amp;L is unavailable.
        </p>
      )}
      <dl className="compact-stats portfolio-totals">
        <div>
          <dt>Fills today</dt>
          <dd>
            {data.fills}
            {data.fills === 400 ? "+" : ""}
          </dd>
        </div>
        {(
          [
            ["Realized", data.realized],
            ["Unrealized", data.unrealized],
            ["Cumulative P&L", data.total],
          ] as const
        ).map(([label, n]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd className={change(n === null ? null : Number(n))}>
              {dollarsOrBlank(n)}
            </dd>
          </div>
        ))}
      </dl>
      <section className="panel">
        <h2>Current holdings</h2>
        {data.holdings.length === 0 ? (
          <p>The broker reported no open positions.</p>
        ) : (
          <div
            role="region"
            tabIndex={0}
            aria-label="Account holdings"
            className="table-scroll"
          >
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Shares</th>
                  <th>Avg. entry</th>
                  <th>Mark</th>
                  <th>Value</th>
                  <th>Broker open P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {data.holdings.map((p) => (
                  <tr key={p.symbol}>
                    <th scope="row">{p.symbol}</th>
                    <td>{p.shares}</td>
                    <td>{dollarsOrBlank(p.average)}</td>
                    <td>{dollarsOrBlank(p.mark)}</td>
                    <td>{dollarsOrBlank(p.market_value)}</td>
                    <td className={change(Number(p.unrealized))}>
                      {dollarsOrBlank(p.unrealized)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p>
          The account view uses the broker’s last mark, which may lag. Holdings
          can include shares bought on earlier days.
        </p>
      </section>
      <section className="panel">
        <div className="lab-row">
          <h2>Closed lots today</h2>
          {rows.length > 10 && (
            <div className="pager">
              <button
                disabled={current === 0}
                onClick={() => {
                  setPage(current - 1);
                }}
              >
                Newer
              </button>
              {current + 1} / {last + 1}
              <button
                disabled={current === last}
                onClick={() => {
                  setPage(current + 1);
                }}
              >
                Older
              </button>
            </div>
          )}
        </div>
        {rows.length === 0 ? (
          <p>
            {data.problem
              ? "Waiting for a complete, consistent trading day."
              : "No closed trades yet today."}
          </p>
        ) : (
          <div
            className="table-scroll"
            role="region"
            tabIndex={0}
            aria-label="Closed account lots"
          >
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Opened</th>
                  <th>Closed</th>
                  <th>Shares</th>
                  <th>Buy</th>
                  <th>Sell</th>
                  <th>Trade P&amp;L</th>
                  <th>Realized to date</th>
                </tr>
              </thead>
              <tbody>
                {rows.slice(current * 10, current * 10 + 10).map((p, i) => (
                  <tr key={[p.symbol, p.opened, p.closed, i].join("-")}>
                    <th scope="row">{p.symbol}</th>
                    <td>{eastern(p.opened)}</td>
                    <td>{eastern(p.closed)}</td>
                    <td>{p.shares}</td>
                    <td>{dollarsOrBlank(p.entry)}</td>
                    <td>{dollarsOrBlank(p.exit)}</td>
                    <td className={change(Number(p.profit))}>
                      {dollarsOrBlank(p.profit)}
                    </td>
                    <td>{dollarsOrBlank(p.cumulative)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p>
          First in, first out for today’s long US equity fills, Eastern time. A
          sale can close more than one lot. Gross trading P&amp;L excludes fees,
          financing, taxes and transfers. Cumulative P&amp;L adds the remaining
          lots at the broker mark. Use your broker’s statements for accounting.
        </p>
      </section>
    </>
  );
}

export function Portfolio({
  client,
  replay,
}: {
  client: ResearchClient;
  replay: () => void;
}) {
  const [data, setData] = useState<Snapshot | null>(null);
  const [error, setError] = useState("");
  const [paused, setPaused] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!data?.observed_at) return;
    const remaining = Date.parse(data.observed_at) + MAX_AGE - Date.now();
    const expiry = window.setTimeout(
      () => {
        setError((previous) => previous || stale);
      },
      Math.min(MAX_AGE, Math.max(0, remaining)),
    );
    return () => {
      window.clearTimeout(expiry);
    };
  }, [data]);
  useEffect(() => {
    if (paused) return;
    let active = true;
    let current: AbortController | null = null;
    let disconnected = false;
    const read = () => {
      if (current || document.hidden || disconnected) return;
      const controller = new AbortController();
      current = controller;
      void client
        .portfolio(controller.signal)
        .then((next) => {
          if (!active || controller.signal.aborted) return;
          disconnected = next.environment === "disconnected";
          if (
            !disconnected &&
            (!next.observed_at ||
              !Number.isFinite(Date.parse(next.observed_at)) ||
              Math.abs(Date.now() - Date.parse(next.observed_at)) >= MAX_AGE)
          ) {
            setError(stale);
            return;
          }
          setError("");
          setData(next);
        })
        .catch((e: unknown) => {
          if (active && !controller.signal.aborted)
            setError(
              e instanceof ApiError
                ? e.message
                : "Account refresh failed. Check the broker directly.",
            );
        })
        .finally(() => {
          if (current === controller) current = null;
        });
    };
    const visibility = () => {
      if (document.hidden) {
        current?.abort();
        current = null;
        setError(
          "Updates paused while the tab was hidden. Checking the next snapshot.",
        );
      } else read();
    };
    document.addEventListener("visibilitychange", visibility);
    read();
    const timer = window.setInterval(read, REFRESH_MS);
    return () => {
      active = false;
      current?.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [client, paused, attempt]);
  if (data?.environment === "disconnected")
    return (
      <section className="panel no-broker">
        <p className="eyebrow">NO ACCOUNT CONNECTED</p>
        <h2>Positions and trading P&amp;L</h2>
        <p>
          This workspace has no broker feed. It cannot tell whether you hold
          shares. Start the separate read-only account monitor in Terminal to
          view positions, fills and cumulative P&amp;L every five seconds.
        </p>
        <button className="primary" onClick={replay}>
          Open historical replay
        </button>
        <details>
          <summary>How to connect the monitor</summary>
          <p>
            Use the paper or live monitor launcher for your chosen account. Keep
            its keys in the matching macOS Keychain service. Confirm the account
            number in Terminal. No order can be sent from this view.
          </p>
        </details>
      </section>
    );
  return (
    <div className="performance">
      <div className="lab-row selection">
        <span>
          {paused
            ? "Paused"
            : "Read only · Refresh every 5 seconds while visible"}
        </span>
        <button
          onClick={() => {
            setData(null);
            setError("");
            setPaused(!paused);
          }}
        >
          {paused ? "Resume updates" : "Pause updates"}
        </button>
      </div>
      {error ? (
        <div role="alert" className="error">
          <p>
            {error} Balances hidden. Last good snapshot{" "}
            {eastern(data?.observed_at)}.
          </p>
          <button
            onClick={() => {
              setAttempt((n) => n + 1);
            }}
          >
            Refresh now
          </button>
        </div>
      ) : paused ? (
        <p>Updates paused. Resume to check current positions.</p>
      ) : data ? (
        <Account data={data} />
      ) : (
        <p role="status">Reading the account…</p>
      )}
      <p>
        Check the broker directly before making a decision. The timestamp is the
        broker clock when we checked the account, not a guaranteed quote
        timestamp.
      </p>
    </div>
  );
}
