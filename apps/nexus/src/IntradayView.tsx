import type { PaperStatus } from "./api";

type Bench = NonNullable<PaperStatus["workbench"]>;
type Study = NonNullable<Bench["study"]>;
type Row = Study["results"][number];

const usd = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});
const subCent = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumSignificantDigits: 3,
});
const count = new Intl.NumberFormat("en-US");
const tally = (n: number, unit: string) =>
  count.format(n) + " " + unit + (n === 1 ? "" : "s");

// A small simulated gain or loss should never look like a flat day.
export function dollars(value: number) {
  if (value === 0) return usd.format(0);
  return (Math.abs(value) < 0.01 ? subCent : usd).format(value);
}
const eastern = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  year: "numeric",
  month: "short",
  day: "numeric",
});
const timestamp = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  month: "short",
  day: "numeric",
  year: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
  timeZoneName: "short",
});

const date = (iso: string) => eastern.format(new Date(iso));
export const stamp = (iso: string) => timestamp.format(new Date(iso));
const bps = (value: number) => value.toFixed(3);

function difference(row: Row) {
  const delta = row.holdout.mae_bps - row.holdout.zero_mae_bps;
  if (Math.abs(delta) < 0.0005) return "Within 0.0005 bp of baseline error";
  return (
    bps(Math.abs(delta)) +
    (delta > 0 ? " bp worse than zero" : " bp better than zero")
  );
}

function Breakdown({ row, testDays }: { row: Row; testDays: number }) {
  const stages = [
    ["Training", row.training],
    ["Expanding validation", row.validation],
    ["Held out", row.holdout],
  ] as const;
  return (
    <article
      className="panel detail"
      aria-label={row.symbol + " study details"}
    >
      <div className="lab-row">
        <h2>{row.symbol} / Forecast accuracy</h2>
        <span className="muted">{count.format(row.bars)} minute bars</span>
      </div>
      <p>
        We compare five-minute returns with a forecast of zero. A lower mean
        absolute error is better. One basis point (bp) is 0.01%.
      </p>
      <div
        className="table-scroll"
        tabIndex={0}
        role="region"
        aria-label="Forecast errors"
      >
        <table>
          <thead>
            <tr>
              <th>Sample</th>
              <th>Forecasts</th>
              <th>Ridge (bp)</th>
              <th>Zero (bp)</th>
            </tr>
          </thead>
          <tbody>
            {stages.map(([name, score]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{count.format(score.count)}</td>
                <td>{bps(score.mae_bps)}</td>
                <td>{bps(score.zero_mae_bps)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Validation uses earlier sessions to forecast each new training day. We
        skipped {tally(row.missing_training, "incomplete training window")} and{" "}
        {tally(row.missing_test, "incomplete test window")}.
      </p>
      <h2>Simulated outcomes</h2>
      <p>
        Each entry buys one share and sells it five minutes later. The
        comparison enters every complete window. Both pay the same modeled
        costs.
      </p>
      <dl className="ledger">
        {[
          ["Round trips", count.format(row.trades)],
          ["Turnover", dollars(row.turnover)],
          ["Before costs", dollars(row.gross)],
          ["After costs", dollars(row.net)],
          ["Same trades at 2× cost", dollars(row.net_double_cost)],
          ["Same trades at 3× cost", dollars(row.net_triple_cost)],
          ["Worst day", dollars(row.worst_day)],
          ["Best day", dollars(row.best_day)],
          ["Daily drawdown", dollars(row.drawdown)],
          ["Enter every window, net", dollars(row.always_enter_net)],
        ].map(([name, value]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <h2>Daily simulated profit and loss</h2>
      <p>
        {row.recent.length < testDays &&
          `Showing the latest ${count.format(row.recent.length)} of ${count.format(testDays)} test sessions. `}
        Net includes costs on both sides of each trade. Gross excludes costs.
        Turnover counts the dollars spent buying and received selling. The last
        column shows the net result of entering every complete window.
      </p>
      <div
        className="table-scroll session-results"
        tabIndex={0}
        role="region"
        aria-label="Daily simulation"
      >
        <table>
          <thead>
            <tr>
              <th scope="col">Date (ET)</th>
              <th scope="col">Net</th>
              <th scope="col">Gross</th>
              <th scope="col">Turnover</th>
              <th scope="col">Trades</th>
              <th scope="col">Scored</th>
              <th scope="col">Skipped</th>
              <th scope="col">Every window, net</th>
            </tr>
          </thead>
          <tbody>
            {row.recent.map((day) => (
              <tr key={day.date}>
                <th scope="row">{day.date}</th>
                <td>
                  <strong>{dollars(day.net)}</strong>
                </td>
                <td>{dollars(day.gross)}</td>
                <td>{dollars(day.turnover)}</td>
                <td>{day.trades}</td>
                <td>{day.samples}</td>
                <td>{day.missing}</td>
                <td>{dollars(day.always_enter_net)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}

function Scores({
  study,
  selected,
  select,
}: {
  study: Study;
  selected: string;
  select: (symbol: string) => void;
}) {
  const row = study.results.find((item) => item.symbol === selected);
  const trades = study.results.reduce((total, item) => total + item.trades, 0);
  const forecasts = study.results.reduce(
    (total, item) => total + item.holdout.count,
    0,
  );
  return (
    <>
      <div className="lab-row">
        <h2>Held-out forecast error</h2>
        <span className="muted">
          {tally(forecasts, "forecast")} ·{" "}
          {tally(study.test_days, "test session")}
        </span>
      </div>
      <div className="score-list" role="group" aria-label="Choose a result">
        {study.results.map((item) => (
          <button
            key={item.symbol}
            aria-pressed={item.symbol === selected}
            onClick={() => {
              select(item.symbol);
            }}
          >
            <strong>{item.symbol}</strong>
            <span className="reading">
              {bps(item.holdout.mae_bps)} <small>bp</small>
            </span>
            <span>{difference(item)}</span>
            <span className="score-foot">
              {tally(item.trades, "trade")} · {dollars(item.net)} net
            </span>
          </button>
        ))}
      </div>
      <p className="takeaway">
        {trades === 0
          ? "No forecast cleared the entry threshold. The model stayed in cash."
          : "The simulation assumes every trade fills at the observed open."}{" "}
        These results cannot authorize orders or establish an edge.
      </p>
      {row && <Breakdown row={row} testDays={study.test_days} />}
      <details>
        <summary>Study and fitted model identities</summary>
        <dl>
          <dt>Study</dt>
          <dd>{study.artifact}</dd>
          {study.results.map((item) => (
            <div key={item.symbol}>
              <dt>{item.symbol}</dt>
              <dd>{item.model_identity}</dd>
            </div>
          ))}
        </dl>
      </details>
    </>
  );
}

export function Observation({ bench }: { bench: Bench }) {
  const { connection, preview } = bench;
  return (
    <>
      {connection && (
        <div className="observation">
          <strong>
            Last connection check · {stamp(connection.checked_at)}
          </strong>
          <p>
            {connection.account_matches
              ? "Account matched"
              : "Account unbound or mismatched"}{" "}
            · {connection.restricted ? "Restricted" : "No restriction reported"}{" "}
            · {connection.market_open ? "Market was open" : "Market was closed"}
          </p>
          <p>
            Next open {stamp(connection.next_open)} · Next close{" "}
            {stamp(connection.next_close)}
          </p>
        </div>
      )}
      {preview && (
        <div className="observation">
          <strong>
            {preview.symbol} read-only forecast · {stamp(preview.as_of)}
          </strong>
          <p>
            {bps(preview.predicted_bps)} bp ·{" "}
            {preview.above_hurdle ? "Above" : "At or below"}{" "}
            {bps(preview.hurdle_bps)} bp ·{" "}
            {preview.on_schedule ? "On schedule" : "Outside sampling grid"}
          </p>
          <p>Saved observation only. No order was submitted by this preview.</p>
        </div>
      )}
    </>
  );
}

/** Show the declared split before the first fit and keep all outcomes visible. */
export function IntradayView({
  bench,
  selected,
  select,
  symbols,
  busy,
  train,
}: {
  bench: Bench;
  selected: string;
  select: (name: string) => void;
  symbols: readonly string[];
  busy: boolean;
  train: () => void;
}) {
  const { study, available } = bench;
  const ready = symbols.every((symbol) => available.includes(symbol));
  return (
    <>
      <section className="panel plan" aria-label="Minute data and model">
        <div className="lab-row">
          <div>
            <p className="eyebrow">
              1 MIN BARS /{" "}
              {bench.source === "local_csv"
                ? "LOCAL CSV"
                : bench.source.toUpperCase()}{" "}
              / {bench.adjustment === "raw" ? "RAW" : "SPLIT ADJUSTED"}
            </p>
            <h2>Five-minute return forecast</h2>
          </div>
          <button className="primary" disabled={busy || !ready} onClick={train}>
            {study ? "Verify by replay" : "Train and evaluate"}
          </button>
        </div>
        <div className="sample-plan">
          <div>
            <span>Training begins</span>
            <strong>{date(bench.start)}</strong>
          </div>
          <div>
            <span>Test boundary</span>
            <strong>{date(bench.selection_end)}</strong>
          </div>
          <div>
            <span>Window ends</span>
            <strong>{date(bench.end)}</strong>
          </div>
          <div>
            <span>Entry must exceed</span>
            <strong>{bps(bench.hurdle_bps)} bp</strong>
          </div>
        </div>
        <p>
          {study
            ? study.training_days.toString() +
              " training sessions, then " +
              study.test_days.toString() +
              " held out. "
            : ""}
          Ridge uses {bench.window} closes, waits one minute and models{" "}
          {bench.cost_bps_per_side} bp per side plus a {bench.threshold_bps} bp
          entry margin. All dates use New York time.
        </p>
        <div className="sources">
          {symbols.map((name) => (
            <span className="badge" key={name}>
              {name} ·{" "}
              {available.includes(name)
                ? bench.source === "local_csv"
                  ? "declared"
                  : "acquired"
                : "missing"}
            </span>
          ))}
        </div>
        {!ready && <p>Acquire the missing symbols before training.</p>}
        {bench.source === "local_csv" && (
          <p>
            The worker verifies file hashes on each run. Saved results reflect
            the last verified input.
          </p>
        )}
      </section>
      {study && <Scores study={study} selected={selected} select={select} />}
    </>
  );
}
