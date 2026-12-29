/** Session returns use opening equity. Never display a future close while playing. */
import type { Tape } from "./api";
import { dollars } from "./IntradayView";
import { change, modelLabel, type Model, type Ranking } from "./performance";

export function percent(n: number) {
  return n.toFixed(3) + "%";
}

export function Target({
  data,
  focus,
  index,
}: {
  data: Tape;
  focus: Ranking[number];
  index: number;
}) {
  const current = data.dates.findIndex((d) => index <= d.last);
  const start = focus.run.daily[current]?.opening_equity;
  if (start === undefined) return null;
  const net = focus.total - (start - data.starting_equity);
  const target = (start * data.target_pct) / 100;
  return (
    <div className="session-line">
      <span>Today in replay</span>
      <strong className={change(net)}>
        {dollars(net)} · {percent((net / start) * 100)}
      </strong>
      <span>5% target {dollars(target)}</span>
    </div>
  );
}

function Validation({ data }: { data: Tape }) {
  const c = data.calibration;
  return (
    <details className="method-note">
      <summary>How we tested the two selective rules</summary>
      <p>
        We measured each completed price window’s distance from its average. We
        took the 90th percentile on earlier sessions and rounded it up. The
        entry threshold must also clear the original rule and three times the
        one-way cost. A selective rule exits when the price crosses back through
        the average or reaches the daily cutoff.
      </p>
      <p>
        We refit before each validation day, using earlier sessions only. We
        then froze the threshold at {c.band_bps} basis points for the replay,
        using {c.training_windows.toLocaleString("en-US")} windows from{" "}
        {c.training_days} earlier sessions. These alternatives are exploratory.
        We had already seen results for the original rules on these dates. We
        need new dates to confirm any improvement.
      </p>
      <div
        className="table-scroll"
        role="region"
        tabIndex={0}
        aria-label="Earlier validation sessions"
      >
        <table>
          <caption>Earlier validation · Net P&amp;L in USD after costs</caption>
          <thead>
            <tr>
              <th>Date</th>
              <th>Prior days</th>
              <th>Entry (bp)</th>
              <th>Momentum</th>
              <th>Selective momentum</th>
              <th>Reversion</th>
              <th>Selective reversion</th>
            </tr>
          </thead>
          <tbody>
            {c.validation.map((row) => (
              <tr key={row.day}>
                <th scope="row">{row.day}</th>
                <td>{row.training_days}</td>
                <td>{row.band_bps}</td>
                <td>{dollars(row.momentum)}</td>
                <td>{dollars(row.selective_momentum)}</td>
                <td>{dollars(row.mean_reversion)}</td>
                <td>{dollars(row.selective_reversion)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
const pair: Partial<Record<Model, Model>> = {
  selective_momentum: "momentum",
  momentum: "selective_momentum",
  selective_reversion: "mean_reversion",
  mean_reversion: "selective_reversion",
};
export function Returns({
  data,
  focus,
  rows,
}: {
  data: Tape;
  focus: Ranking[number];
  rows: Ranking;
}) {
  const { run, total, fees } = focus;
  const other = rows.find((r) => r.run.model === pair[run.model]);
  const hit = run.daily.filter((d) => d.reached).length;
  const active = run.daily.filter((d) => d.trades > 0).length;
  const possible = run.daily.filter((d) => d.possible).length;
  const latest = Math.max(...run.daily.map((d) => d.pct));
  return (
    <section className="panel date-performance">
      <p className="eyebrow">
        EXPLORATORY · {dollars(data.starting_equity)} STARTING CASH PER MODEL
      </p>
      <div className="lab-row">
        <h2>Daily returns · {modelLabel[run.model]}</h2>
        <strong>
          {hit} of {data.sessions} days reached 5%
        </strong>
      </div>
      <p>
        Each day starts with all cash, including earlier gains and losses. We
        divide net P&amp;L by that opening balance. The 5% goal includes days
        with no trades.
      </p>
      <dl className="compact-stats">
        <div>
          <dt>Full period</dt>
          <dd className={change(total)}>
            {percent((total / data.starting_equity) * 100)}
          </dd>
        </div>
        <div>
          <dt>Days traded</dt>
          <dd>
            {active} / {data.sessions}
          </dd>
        </div>
        <div>
          <dt>Best day</dt>
          <dd className={change(latest)}>{percent(latest)}</dd>
        </div>
        <div>
          <dt>Net at 2× costs</dt>
          <dd className={change(total - fees)}>{dollars(total - fees)}</dd>
        </div>
      </dl>
      {other && (
        <p className="pair-readout">
          {modelLabel[run.model]} earned {dollars(total)} on {run.deals.length}{" "}
          closed trades. {modelLabel[other.run.model]} earned{" "}
          {dollars(other.total)} on {other.run.deals.length}.{" "}
          {Math.max(total, other.total) <= 0 && "Neither beat cash."}
        </p>
      )}
      <div
        className="table-scroll"
        role="region"
        tabIndex={0}
        aria-label="Daily return details"
      >
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>Opening cash</th>
              <th>Trades</th>
              <th>Min. held</th>
              <th>Gross</th>
              <th>Costs</th>
              <th>Net</th>
              <th>Return</th>
              <th>Goal</th>
              <th>Passive</th>
              <th>Ceiling</th>
            </tr>
          </thead>
          <tbody>
            {data.dates.map((date, i) => {
              const result = run.daily[i];
              return (
                result && (
                  <tr key={date.day}>
                    <th scope="row">{date.day}</th>
                    <td>{dollars(result.opening_equity)}</td>
                    <td>{result.trades}</td>
                    <td>{result.exposed_minutes}</td>
                    <td>{dollars(result.gross)}</td>
                    <td>{dollars(result.costs)}</td>
                    <td className={change(result.net)}>
                      {dollars(result.net)}
                    </td>
                    <td className={change(result.pct)}>
                      {percent(result.pct)}
                    </td>
                    <td>{result.reached ? "Met" : "Missed"}</td>
                    <td>{dollars(date.passive)}</td>
                    <td>{dollars(date.upper_usd)}</td>
                  </tr>
                )
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        <strong>
          {possible === 0
            ? "The target was out of reach on every date."
            : "The ceiling is an upper bound."}
        </strong>{" "}
        Imagine knowing each minute’s next opening price. At the selected size,
        we add every upward move, avoid every decline and pay nothing to trade.
        That ceiling shows what the price path allowed. No model gets to see it
        in advance.
      </p>
      <p>
        Passive holds one share from the first eligible open to the daily
        cutoff, after costs and without the size cap. The 2× check doubles costs
        on the same trades. A simulated fill does not establish the price you
        could get from a broker.
      </p>
      <Validation data={data} />
    </section>
  );
}
