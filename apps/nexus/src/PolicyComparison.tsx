import { useState } from "react";
import type { PolicyReport } from "./api";
import { money } from "./ModelResults";
import { change } from "./performance";
import { TARGET, type Method } from "./policyData";
import { comparison, policyNames, shortfall } from "./policyResults";
import { PolicyLedger, PolicyTable } from "./PolicyLedger";

function Net({ value, extent }: { value: number; extent: number }) {
  const width = extent ? (Math.abs(value) / extent) * 49 : 0;
  return (
    <td className={change(value)}>
      <b>{money(value)}</b>
      <svg className="policy-net" aria-hidden="true" viewBox="0 0 100 10">
        <rect
          x={value < 0 ? 50 - width : 50}
          y={2}
          width={width}
          height={6}
          rx={2}
        />
        <path d="M50 0V10" />
      </svg>
    </td>
  );
}

function Summary({
  stats,
  days,
}: {
  stats: ReturnType<typeof comparison>;
  days: number;
}) {
  const { best, leaders, immediate, maxGoals } = stats;
  if (immediate && !immediate.totals)
    return (
      <p className="error">
        Immediate entry failed. Matched shortfall is unavailable.
      </p>
    );
  if (!best)
    return <p className="takeaway">No method completed a run with trades.</p>;
  if (immediate?.totals) {
    const savings = best.net - immediate.totals.net;
    return (
      <p className="takeaway">
        <strong>Lowest purchase cost</strong> · {leaders.join(", ")}.{" "}
        {savings > 0
          ? "Savings versus immediate entry across " +
            String(immediate.orders.length) +
            " purchases · " +
            money(savings) +
            "."
          : "No completed schedule beat immediate entry."}{" "}
        Net after both fees ·{" "}
        <b className={change(best.net)}>{money(best.net)}</b>.
      </p>
    );
  }
  return (
    <p className="takeaway">
      <strong>Highest net among active methods</strong> · {leaders.join(", ")} ·{" "}
      <b className={change(best.net)}>{money(best.net)}</b>.
      {best.net <= 0 && " Holding cash did at least as well."}{" "}
      {maxGoals === 0
        ? "No complete method earned $10 in a day."
        : "Most days at or above $10 · " +
          String(maxGoals) +
          " of " +
          String(days) +
          "."}
    </p>
  );
}

function Hindsight({ data }: { data: PolicyReport }) {
  const known = data.hindsight.filter((v) => v !== null);
  const reached = known.filter((v) => v >= TARGET).length;
  const gaps = data.days.length - known.length;
  return (
    <details className="policy-assumptions">
      <summary>
        {known.length
          ? "With hindsight · $10 possible on " +
            String(reached) +
            " of " +
            String(known.length) +
            " complete days"
          : "Hindsight check unavailable · incomplete prices"}
      </summary>
      <p>
        Imagine knowing each sale price in advance. At each of the nine
        scheduled arrivals we pick the best stock and entry minute, wait at most
        five minutes and skip every loss. We keep the one-share limit, $100
        order cap, fixed exit and both fees. This deliberately unrealistic
        ceiling leaves out risk stops and the separate all-day hold.
      </p>
      {known.length > 0 && (
        <p>
          The largest possible gain on a complete day was{" "}
          {money(Math.max(...known))}. The calculation runs after the backtest
          and never guides a purchase.
        </p>
      )}
      {gaps > 0 && (
        <p>Days excluded for missing entry or exit prices · {gaps}.</p>
      )}
    </details>
  );
}

export function PolicyComparison({
  data,
  timing,
}: {
  data: PolicyReport;
  timing: boolean;
}) {
  const [picked, pick] = useState<Method>(timing ? "immediate" : "bag");
  const stats = comparison(data.trials, timing);
  const { rows, immediate, extent } = stats;
  const chosen = rows.find(({ trial }) => trial.method === picked);
  const title = timing ? "Entry timing" : "Stock selection";
  const incomplete = rows.filter(({ result }) => !result).length;
  return (
    <>
      <section className="panel" aria-label={title}>
        <h2>
          {timing ? "What did waiting cost?" : "What did each strategy earn?"}
        </h2>
        {timing ? (
          <p>
            All four schedules use the same stock, arrival and exit. Each
            arrival uses the first eligible stock in the frozen list. Shortfall
            is the extra cost of buying later, including the entry fee. A
            negative value means waiting saved money.
          </p>
        ) : (
          <p>
            Each strategy starts with $500. Net includes both charges. A win is
            a positive day. The 2% test counts days earning at least $10,
            including idle dates in the denominator.
          </p>
        )}
        <Summary stats={stats} days={data.days.length} />
        {!timing && <Hindsight data={data} />}
        {incomplete > 0 && (
          <p>
            {incomplete} unranked due to missing prices or risk limits. Select
            the method for details.
          </p>
        )}
        <PolicyTable name={title + " results"}>
          <thead>
            <tr>
              <th>Method</th>
              {timing && <th>Shortfall</th>}
              <th>Net</th>
              <th>Return</th>
              <th>Closed</th>
              <th>Wins</th>
              <th>Idle</th>
              <th>2% days</th>
              <th>Gross</th>
              <th>Fees</th>
              <th>Drawdown</th>
              <th>Net at 2×</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ trial, result }) => {
              const cost = shortfall(trial, immediate);
              const closed = trial.orders.filter((o) => !o.problem).length;
              return (
                <tr
                  key={trial.method}
                  className={trial.method === picked ? "picked" : ""}
                >
                  <th scope="row">
                    <button
                      aria-pressed={trial.method === picked}
                      onClick={() => {
                        pick(trial.method);
                      }}
                    >
                      {policyNames[trial.method]}
                    </button>
                  </th>
                  {timing && <td>{cost === null ? "—" : money(cost)}</td>}
                  {result ? (
                    <>
                      <Net value={result.net} extent={extent} />
                      <td>
                        {((100 * result.net) / data.starting_cash).toFixed(3)}%
                      </td>
                      <td>{closed}</td>
                      <td>{result.wins}</td>
                      <td>{result.idle}</td>
                      <td>{result.goals}</td>
                      <td>{money(result.gross)}</td>
                      <td>{money(result.costs)}</td>
                      <td>{money(result.drawdown)}</td>
                      <td className={change(result.doubled)}>
                        {money(result.doubled)}
                      </td>
                    </>
                  ) : (
                    <td colSpan={10} className="policy-failed">
                      Unranked · {closed} of {trial.orders.length} closed
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </PolicyTable>
        <p className="policy-note">
          Select a method to inspect each date. Bars share a scale centered on
          $0. Return uses the initial $500. Drawdown measures the largest
          decline between daily closes. Net at 2× doubles fees on the same
          trades.
        </p>
      </section>
      {chosen && <PolicyLedger key={picked} trial={chosen.trial} data={data} />}
    </>
  );
}
