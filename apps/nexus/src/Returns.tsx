/** Session returns use opening equity. Never display a future close while playing. */
import type { Tape } from "./api";
import { dollars } from "./IntradayView";
import { SessionCheck } from "./SessionCheck";
import { change, modelLabel, type Model, type Ranking } from "./performance";

const standard = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
  useGrouping: false,
});
const small = new Intl.NumberFormat("en-US", {
  minimumSignificantDigits: 2,
  maximumSignificantDigits: 2,
});

export function percent(n: number) {
  if (n === 0) return "0.000%";
  return (Math.abs(n) < 0.0005 ? small : standard).format(n) + "%";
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
  const frame = data.dates[current];
  const day = focus.run.daily[current];
  if (!frame || !day) return null;
  const start = day.opening_equity;
  // Compare two P&L marks directly. Recovering yesterday's mark from a
  // larger account balance introduces rounding noise on an idle day.
  const prior = frame.first === 0 ? 0 : focus.run.values[frame.first - 1];
  if (prior === undefined) return null;
  const closed = index === frame.last;
  // Prices carry up to eight decimals and integer basis points add four.
  // Remove subtraction noise at that scale before formatting half cents.
  const net = closed ? day.net : Number((focus.total - prior).toFixed(12));
  const pct = closed ? day.pct : (100 * net) / start;
  const target = (start * data.target_pct) / 100;
  return (
    <div className="session-line">
      <span>Today in replay</span>
      <strong className={change(net)}>
        {dollars(net)} · {percent(pct)}
      </strong>
      <span>2% target {dollars(start * 0.02)}</span>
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
  const { run, total } = focus;
  const other = rows.find((r) => r.run.model === pair[run.model]);
  const active = run.daily.filter((d) => d.trades > 0).length;
  const possible = run.daily.filter((d) => d.possible).length;
  const possibleTwo = run.daily.filter(
    (d, i) => (data.dates[i]?.upper_usd ?? 0) >= d.opening_equity * 0.02,
  ).length;
  const latest = Math.max(...run.daily.map((d) => d.pct));
  return (
    <section className="panel date-performance">
      <p className="eyebrow">
        EXPLORATORY · {dollars(data.starting_equity)} STARTING CASH PER MODEL
      </p>
      <div className="lab-row">
        <h2>Daily returns · {modelLabel[run.model]}</h2>
      </div>
      <SessionCheck days={run.daily} />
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
          <dt>Worst day</dt>
          <dd>{percent(Math.min(...run.daily.map((d) => d.pct)))}</dd>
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
              <th>≥ 2%</th>
              <th>≥ 5%</th>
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
                    <td>{result.pct >= 2 ? "Met" : "Missed"}</td>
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
        <strong>The ceiling is an upper bound.</strong> The ceiling reached 2%
        on {possibleTwo} of {data.sessions} days and 5% on {possible}. Imagine
        knowing each minute’s next opening price. At the selected size, we add
        every upward move, avoid every decline and pay nothing to trade. That
        ceiling shows what the price path allowed. No model gets to see it in
        advance.
      </p>
      <p>
        Passive holds one share from the first eligible open to the daily
        cutoff, after costs and without the size cap. A simulated fill does not
        establish the price you could get from a broker.
      </p>
      <Validation data={data} />
    </section>
  );
}
