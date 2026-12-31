import { useEffect, useState } from "react";
import { type PaperStatus, type ReplayView, type ResearchClient } from "./api";
import { dollars, stamp } from "./IntradayView";
import "./desk.css";

type Simulation = ReplayView["simulation"];
type Result = Simulation["results"][number];
type Trade = Result["trades"][number];
type Bench = NonNullable<PaperStatus["workbench"]>;
type Study = NonNullable<Bench["study"]>;
interface Controls {
  selected: string;
  select: (symbol: string) => void;
}
const names = { momentum: "Momentum", mean_reversion: "Mean reversion" };
const et = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  hourCycle: "h23",
});
const dateOnly = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  month: "short",
  day: "numeric",
  year: "numeric",
});
const sign = (n: number) => (n < 0 ? "negative" : n > 0 ? "positive" : "");

function RunningTotals({ trades }: { trades: readonly Trade[] }) {
  const [index, setIndex] = useState(trades.length);
  const gross = [0],
    net = [0];
  let before = 0,
    after = 0;
  for (const trip of trades) {
    before += trip.gross;
    after += trip.net;
    gross.push(before);
    net.push(after);
  }
  const high = Math.max(...gross, ...net);
  const low = Math.min(...gross, ...net);
  const range = high - low || 1;
  const top = high + range * 0.08;
  const x = (i: number) => (i / trades.length) * 1000;
  const y = (n: number) => ((top - n) / (range * 1.16)) * 220;
  const points = (values: number[]) =>
    values.map((v, i) => [x(i), y(v)].join(",")).join(" ");
  const current = trades[index - 1];
  const a = gross[index] ?? 0,
    b = net[index] ?? 0;
  return (
    <figure className="pnl">
      <div className="lab-row">
        <figcaption>
          Cumulative P&amp;L <span> · USD</span>
        </figcaption>
        <div className="legend">
          <span>
            Gross <b>{dollars(a)}</b>
          </span>
          <span>
            Net <b>{dollars(b)}</b>
          </span>
        </div>
      </div>
      <div className="pnl-body">
        <div className="price-ticks" aria-hidden="true">
          {[high, high - range / 2, low].map((n) => (
            <span key={n}>{dollars(n)}</span>
          ))}
        </div>
        <div className="pnl-line">
          <svg
            role="img"
            aria-label={
              "Before and after costs across " +
              String(trades.length) +
              " closed trades. Details follow in the trade ledger."
            }
            viewBox="0 0 1000 220"
            preserveAspectRatio="none"
          >
            {[high, high - range / 2, low].map((n) => (
              <line
                className="guide"
                key={n}
                x1="0"
                x2="1000"
                y1={y(n)}
                y2={y(n)}
              />
            ))}
            <line className="zero" x1="0" x2="1000" y1={y(0)} y2={y(0)} />
            <polyline className="gross" points={points(gross)} />
            <polyline className="net" points={points(net)} />
            <line
              className="cursor"
              x1={x(index)}
              x2={x(index)}
              y1="0"
              y2="220"
            />
          </svg>
          <input
            type="range"
            aria-label="Inspect cumulative profit by closed trade"
            min={0}
            max={trades.length}
            value={index}
            aria-valuetext={
              "After " + String(index) + " trades, net " + dollars(b)
            }
            onChange={(e) => {
              setIndex(e.target.valueAsNumber);
            }}
          />
          <div className="pnl-range">
            <span>Start</span>
            <span>{trades.length} trades</span>
          </div>
        </div>
      </div>
      <div className="cursor-readout" aria-live="polite">
        <span>
          {current
            ? "Trade " +
              String(index) +
              " · " +
              et.format(new Date(current.exit)) +
              " ET"
            : "Before the first trade"}
        </span>
        <span>
          Costs to date <strong>{dollars(a - b)}</strong>
        </span>
      </div>
    </figure>
  );
}

function TradeLog({ trades }: { trades: readonly Trade[] }) {
  const [page, setPage] = useState(0);
  const begin = page * 8;
  const end = Math.min(begin + 8, trades.length);
  return (
    <section className="panel tape" aria-label="Closed trade ledger">
      <div className="lab-row">
        <h2>Simulated trades</h2>
        <div className="pager">
          <span aria-live="polite">
            {begin + 1}–{end} of {trades.length}
          </span>
          <button
            aria-label="Previous trades"
            disabled={begin === 0}
            onClick={() => {
              setPage(page - 1);
            }}
          >
            ←
          </button>
          <button
            aria-label="Next trades"
            disabled={end === trades.length}
            onClick={() => {
              setPage(page + 1);
            }}
          >
            →
          </button>
        </div>
      </div>
      <div
        className="table-scroll session-results"
        tabIndex={0}
        role="region"
        aria-label="Simulated round trips in Eastern time"
      >
        <table>
          <thead>
            <tr>
              {[
                "Trade",
                "Entry (ET)",
                "Exit (ET)",
                "Exit reason",
                "Gross",
                "Costs",
                "Net",
              ].map((label) => (
                <th scope="col" key={label}>
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {trades.slice(begin, end).map((trip, i) => (
              <tr key={trip.entry}>
                <th scope="row">#{begin + i + 1}</th>
                <td>{et.format(new Date(trip.entry))}</td>
                <td>{et.format(new Date(trip.exit))}</td>
                <td>
                  {trip.reason === "close" ? "Closing buffer" : "Rule changed"}
                </td>
                <td>{dollars(trip.gross)}</td>
                <td>{dollars(trip.cost)}</td>
                <td className={sign(trip.net)}>{dollars(trip.net)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Each row pairs one simulated purchase with its sale. We calculate totals
        before rounding.
      </p>
    </section>
  );
}

function RiskPanel({
  row,
  simulation,
}: {
  row: Result;
  simulation: Simulation;
}) {
  const { limits } = simulation;
  const used = row.trades.length * 2 + Number(Boolean(row.open_since));
  const halt = {
    gap: "A missing or untraded minute interrupted an open position.",
    exit_limit: "A limit blocked the simulated sale.",
    loss_limit: "The loss limit stopped this replay.",
  };
  return (
    <section className="panel risk-note" aria-label="Simulation limits">
      <div className="lab-row">
        <h2>Risk checks</h2>
        <span className="mini-status">
          {row.halted
            ? "Stopped"
            : used === limits.max_orders
              ? "At order cap"
              : row.size_blocks + row.budget_blocks > 0
                ? "Limits hit"
                : "Replay complete"}
        </span>
      </div>
      {row.halted && (
        <p role="alert">
          {halt[row.halted]}{" "}
          {row.open_since &&
            "An open position remains from " +
              stamp(row.open_since) +
              ". P&L excludes this position."}
        </p>
      )}
      <dl className="risk-rows">
        <div>
          <dt>Per order</dt>
          <dd>{dollars(Number(limits.maximum_order_notional))}</dd>
        </div>
        <div>
          <dt>Gross exposure cap</dt>
          <dd>{dollars(Number(limits.maximum_position_notional))}</dd>
        </div>
        <div>
          <dt>Loss ceiling</dt>
          <dd>{dollars(Number(limits.maximum_session_loss))}</dd>
        </div>
        <div>
          <dt>Order slots used</dt>
          <dd>
            {used} / {limits.max_orders}
          </dd>
        </div>
        <div>
          <dt>Size blocks</dt>
          <dd>{row.size_blocks}</dd>
        </div>
        <div>
          <dt>Budget blocks</dt>
          <dd>{row.budget_blocks}</dd>
        </div>
        <div>
          <dt>Missing windows</dt>
          <dd>{row.missing}</dd>
        </div>
      </dl>
      <p>
        Each rule starts flat with a separate budget per stock. A block counts a
        decision minute. Repeated signals can hit the same limit.
      </p>
    </section>
  );
}

function Results({
  simulation,
  bench,
  selected,
  select,
}: { simulation: Simulation; bench: Bench } & Controls) {
  const [rule, setRule] = useState<Result["rule"]>("momentum");
  const rows = simulation.results.filter((r) => r.rule === rule);
  const row = rows.find((r) => r.symbol === selected);
  if (!row)
    return (
      <p role="alert">
        This symbol is missing from the rehearsal. Verify the study again.
      </p>
    );
  const { limits } = simulation;
  const qty = Number(limits.quantity);
  const key = row.symbol + row.rule;
  return (
    <div className="sim">
      <div className="desk-toolbar">
        <div className="segments" role="group" aria-label="Trading rule">
          {(["momentum", "mean_reversion"] as const).map((r) => (
            <button
              key={r}
              aria-pressed={r === rule}
              onClick={() => {
                setRule(r);
              }}
            >
              {names[r]}
            </button>
          ))}
        </div>
        <span>
          {dateOnly.format(new Date(bench.selection_end))} to{" "}
          {dateOnly.format(new Date(bench.end))} · {simulation.sessions} test{" "}
          {simulation.sessions === 1 ? "day" : "days"}
        </span>
      </div>
      <div
        className="watch"
        role="group"
        aria-label="Choose a simulated instrument by net profit"
      >
        {rows.map((r) => (
          <button
            key={r.symbol}
            aria-pressed={r.symbol === selected}
            onClick={() => {
              select(r.symbol);
            }}
          >
            <strong>{r.symbol}</strong>
            <span className={sign(r.net)}>
              {dollars(r.net)} <em>net</em>
            </span>
            <small>
              {r.halted
                ? "Incomplete"
                : String(r.trades.length) +
                  (r.trades.length === 1 ? " round trip" : " round trips")}
            </small>
          </button>
        ))}
      </div>
      <div className="desk-grid" key={key}>
        <section className="panel trace" aria-label="Strategy results">
          <div className="lab-row">
            <h2>
              {row.symbol} / {names[row.rule]}
            </h2>
            <span className="muted">
              {row.decisions.toLocaleString("en-US")} decisions
            </span>
          </div>
          <p>
            Target {qty} {qty === 1 ? "share" : "shares"} when the last close is
            more than {bench.threshold_bps} bp{" "}
            {rule === "momentum" ? "above" : "below"} its {bench.window}-minute
            average. Otherwise hold cash.
          </p>
          <dl className="desk-totals">
            <div>
              <dt>Net P&amp;L</dt>
              <dd className={sign(row.net)}>{dollars(row.net)}</dd>
            </div>
            <div>
              <dt>Gross P&amp;L</dt>
              <dd>{dollars(row.gross)}</dd>
            </div>
            <div>
              <dt>Modeled costs</dt>
              <dd>{dollars(row.costs)}</dd>
            </div>
            <div>
              <dt>Round trips</dt>
              <dd>{row.trades.length}</dd>
            </div>
          </dl>
          {row.trades.length > 0 ? (
            <RunningTotals trades={row.trades} />
          ) : (
            <div className="empty-desk">
              <strong>No closed trades</strong>
              <p>
                {row.size_blocks
                  ? String(row.size_blocks) +
                    " decision minutes exceeded the size limits. Check the whole-share cost against the cap."
                  : "No purchase and sale completed for this rule in the test window."}
              </p>
            </div>
          )}
        </section>
        <RiskPanel simulation={simulation} row={row} />
      </div>
      <section className="panel sensitivity">
        <h2>What changed after costs?</h2>
        <p>
          {row.halted
            ? "This run stopped early. Totals cover closed trades only. "
            : row.net < 0 && row.gross > 0
              ? "Trading costs erased the gross gain. "
              : row.net < 0
                ? "Cash finished ahead of the rule. "
                : ""}
          The same closed trades face {bench.cost_bps_per_side} basis points per
          side, then double and triple that cost. The passive reference holds
          one share during each session and ignores the order cap.
        </p>
        {row.turnover > 0 && !row.halted && (
          <p className="cost-limit">
            {row.gross <= 0
              ? "Even with no fees, gross P&L was zero or negative."
              : "Break-even cost on these fills was " +
                ((10000 * row.gross) / row.turnover).toFixed(3) +
                " bp per side."}{" "}
            One basis point is 0.01%.
          </p>
        )}
        <dl className="desk-totals">
          <div>
            <dt>Hold cash</dt>
            <dd>$0.00</dd>
          </div>
          <div>
            <dt>Passive reference</dt>
            <dd>
              {row.passive_net === null
                ? "Unavailable"
                : dollars(row.passive_net)}
            </dd>
          </div>
          <div>
            <dt>2× costs</dt>
            <dd>{dollars(row.double_cost_net)}</dd>
          </div>
          <div>
            <dt>3× costs</dt>
            <dd>{dollars(row.triple_cost_net)}</dd>
          </div>
          <div>
            <dt>Turnover</dt>
            <dd>{dollars(row.turnover)}</dd>
          </div>
          <div>
            <dt>Closed drawdown</dt>
            <dd>{dollars(row.drawdown)}</dd>
          </div>
        </dl>
      </section>
      {row.trades.length > 0 && (
        <TradeLog key={"log-" + key} trades={row.trades} />
      )}
      <p className="takeaway">
        Historical simulation only. Each decision uses completed bars, leaves
        one minute for processing and assumes a fill at the next open. Positions
        target cash ten minutes before the close. These tests assume sufficient
        cash. Bars cannot verify fills, spreads or queue position. These results
        cannot qualify a strategy.
      </p>
    </div>
  );
}

export function ReplayDesk({
  client,
  study,
  bench,
  selected,
  select,
}: { client: ResearchClient; study: Study; bench: Bench } & Controls) {
  const [simulation, setSimulation] = useState<Simulation | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    client
      .rehearsal(controller.signal)
      .then((value) => {
        if (controller.signal.aborted) return;
        if (
          value.artifact !== study.artifact ||
          value.simulation.sessions !== study.test_days ||
          value.simulation.results.length !== study.results.length * 2 ||
          study.results.some(
            (s, i) =>
              value.simulation.results[2 * i]?.symbol !== s.symbol ||
              value.simulation.results[2 * i + 1]?.symbol !== s.symbol ||
              value.simulation.results[2 * i]?.rule !== "momentum" ||
              value.simulation.results[2 * i + 1]?.rule !== "mean_reversion",
          )
        ) {
          setError(true);
        } else {
          setError(false);
          setSimulation(value.simulation);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => {
      controller.abort();
    };
  }, [client, study]);
  if (error)
    return (
      <p role="alert" className="error">
        Could not verify this rehearsal against the selected study. Open the
        model study and verify by replay.
      </p>
    );
  if (!simulation) return <p role="status">Loading the saved trade ledger…</p>;
  return (
    <Results
      simulation={simulation}
      bench={bench}
      selected={selected}
      select={select}
    />
  );
}
