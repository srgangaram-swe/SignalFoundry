import { useState } from "react";
import type { RollingReport } from "./api";
import { change, eastern } from "./performance";
import { names, type Rated, type Results } from "./rollingData";

export const money = (v: number) =>
  (v < 0 ? "−$" : "$") + Math.abs(v).toFixed(4);
export const basis = (v: number | null) =>
  v === null ? "—" : v.toFixed(2) + " bp";
const inputs = (row: Rated) =>
  row.features === "own" ? "Stock only" : "With peers";

function Fills({
  row,
  data,
  end,
}: {
  row: Rated;
  data: RollingReport;
  end: number;
}) {
  const completed = row.path.daily.filter(
    (_, i) => (data.dates[i]?.last ?? Infinity) <= end,
  );
  return (
    <div className="fill-list">
      <h3>
        {names[row.name]} · {inputs(row)}
      </h3>
      <div className="signal-facts">
        <span>
          Shares held <b>{row.held ? 1 : 0}</b>
        </span>
        <span>
          Realized <b>{money(row.realized)}</b>
        </span>
        <span>
          Open P&amp;L <b>{money(row.total - row.realized)}</b>
        </span>
        <span>
          Drawdown <b>{money(row.drawdown)}</b>
        </span>
        <span>
          Break-even cost <b>{basis(row.breakEven)}</b>
        </span>
      </div>
      {row.held && (
        <p>
          One share since {eastern(data.times[row.held.opened])}. Exit pending.
        </p>
      )}
      <details>
        <summary>Trades and daily returns</summary>
        <p>
          Break-even cost divides gross profit by dollars traded, per side. A
          negative value means the trades lost money even before costs.
        </p>
        {completed.length > 0 && (
          <div
            className="ml-scroll"
            role="region"
            aria-label="Daily performance"
            tabIndex={0}
          >
            <table aria-label="Closed sessions">
              <thead>
                <tr>
                  <th>Session</th>
                  <th>Trades</th>
                  <th>Minutes held</th>
                  <th>Gross</th>
                  <th>Costs</th>
                  <th>Net</th>
                  <th>Return</th>
                </tr>
              </thead>
              <tbody>
                {completed.map((day, i) => (
                  <tr key={data.dates[i]?.day}>
                    <th scope="row">{data.dates[i]?.day}</th>
                    <td>{day.trades}</td>
                    <td>{day.exposed_minutes}</td>
                    <td>{money(day.gross)}</td>
                    <td>{money(day.costs)}</td>
                    <td>{money(day.net)}</td>
                    <td>{day.pct.toFixed(4)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p>
              {completed.filter((day) => day.reached).length} of{" "}
              {completed.length} completed sessions reached 5% of opening
              equity.
            </p>
          </div>
        )}
        {row.closed.length === 0 ? (
          <p>No closed trades at this point.</p>
        ) : (
          <div
            className="ml-scroll"
            role="region"
            aria-label="Completed trades"
            tabIndex={0}
          >
            <table aria-label="Trade ledger">
              <thead>
                <tr>
                  <th>Buy</th>
                  <th>Sell</th>
                  <th>Gross</th>
                  <th>Costs</th>
                  <th>Net</th>
                  <th>Cumulative</th>
                </tr>
              </thead>
              <tbody>
                {row.closed.map((t) => (
                  <tr key={t.opened}>
                    <th scope="row">{eastern(data.times[t.opened])}</th>
                    <td>{eastern(data.times[t.closed])}</td>
                    <td>{money(t.gross)}</td>
                    <td>{money(t.fee)}</td>
                    <td className={change(t.net)}>{money(t.net)}</td>
                    <td>{money(t.cumulative)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </div>
  );
}

export function ModelResults({
  data,
  stats,
  end,
}: {
  data: RollingReport;
  stats: Results;
  end: number;
}) {
  const [picked, pick] = useState("");
  const chosen = stats.rows.find((row) => row.id === picked) ?? stats.rows[0];
  const done = end === data.prices.length - 1;
  return (
    <article className="signal-panel ml-table">
      <h2>What each model earned</h2>
      <p className="subline">
        One share · {data.fee_bps} bp per side · $100 order cap ·{" "}
        {"$" + String(data.starting_equity)} simulated per strategy. Cash earns
        $0. Select a row to inspect trades.
      </p>
      <div
        className="ml-scroll"
        role="region"
        aria-label="Model comparison"
        tabIndex={0}
      >
        <table>
          <thead>
            <tr>
              <th>Model and inputs</th>
              <th>Mean error</th>
              <th>Trades</th>
              <th>Gross</th>
              <th>Costs</th>
              <th>Net</th>
              <th>Net at 2× cost</th>
              <th>Return</th>
              {done && <th>Blocked</th>}
            </tr>
          </thead>
          <tbody>
            {stats.rows.map((row) => (
              <tr
                key={row.id}
                className={row.id === chosen?.id ? "picked" : ""}
              >
                <th scope="row">
                  <button
                    aria-pressed={row.id === chosen?.id}
                    onClick={() => {
                      pick(row.id);
                    }}
                  >
                    {names[row.name]} <span>{inputs(row)}</span>
                  </button>
                </th>
                <td>{basis(row.mae)}</td>
                <td>
                  {row.active ? row.closed.length : "Idle"}
                  {row.held ? " + open" : ""}
                </td>
                <td>{money(row.gross)}</td>
                <td>{money(row.fees)}</td>
                <td className={change(row.total)}>
                  <b>{money(row.total)}</b>
                </td>
                <td className={change(row.stress)}>{money(row.stress)}</td>
                <td>
                  {((100 * row.total) / data.starting_equity).toFixed(4)}%
                </td>
                {done && (
                  <td>{row.path.size_blocks + row.path.budget_blocks}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="subline">
        Sorted by net P&amp;L with idle models last. Mean error is the average
        absolute forecast miss. Momentum and Q-learning choose positions
        directly. Double cost keeps the same fills. Blocked entries hit a size
        or order limit.
      </p>
      {chosen && <Fills data={data} row={chosen} end={end} />}
    </article>
  );
}
