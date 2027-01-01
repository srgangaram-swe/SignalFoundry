/** Frozen, redistribution-safe summaries. This view never runs or selects a strategy. */
import { useState } from "react";
import boosted from "../../../docs/evidence/workstation/boosted.json" with { type: "json" };
import rolling from "../../../docs/evidence/workstation/rolling.json" with { type: "json" };
import { titleFor } from "./modelNames";
import { basis, money } from "./ModelResults";
import { change } from "./performance";
import { names } from "./rollingData";
import "./recorded.css";

const labels: Record<string, string> = {
  ...names,
  ridge: "Ridge",
  forest: "Random forest",
  historical_mean: "Historical mean",
  momentum_baseline: "Momentum baseline",
  ensemble: "Ensemble",
};
const label = (s: string) => labels[s] ?? titleFor(s);
const choices = {
  new_names: "10 new stocks",
  industries: "6 industry stocks",
  market_pairs: "4 stocks with SPY",
  development: "9 earlier stocks",
};
type Cohort = keyof typeof choices;
type Data = typeof rolling.cohorts.new_names;
type Row = Data["decisions"][number];
const rate = (v: number) => (v * 100).toFixed(2) + "%";
const stress = (row: Row, cost: number) =>
  row.gross - (row.costs * cost) / rolling.fee_bps_per_side;

function CostPlot({
  own,
  peers,
  cost,
}: {
  own: Row;
  peers: Row;
  cost: number;
}) {
  const values = [
    0,
    stress(own, 0),
    stress(own, 30),
    stress(peers, 0),
    stress(peers, 30),
  ];
  const max = Math.max(0.1, ...values),
    min = Math.min(-0.1, ...values);
  const pad = (max - min) * 0.12;
  const x = (fee: number) => 75 + fee * 15;
  const y = (v: number) => 18 + (158 * (max + pad - v)) / (max - min + 2 * pad);
  return (
    <figure className="cost-plot">
      <svg
        role="img"
        viewBox="0 0 555 227"
        aria-label={
          "Net profit after simulated costs. Stock alone " +
          money(stress(own, cost)) +
          ". With peers " +
          money(stress(peers, cost)) +
          "."
        }
      >
        {[0, 10, 20, 30].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1="18" y2="178" stroke="var(--hair)" />
            <text x={x(t)} y="200" textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        {[max, 0, min].map((v) => (
          <g key={v}>
            <line
              x1="74"
              x2="527"
              y1={y(v)}
              y2={y(v)}
              stroke={v === 0 ? "var(--muted)" : "var(--hair)"}
            />
          </g>
        ))}
        {[max, min].map((v) => (
          <text key={v} x="66" y={y(v) + 5} textAnchor="end">
            {v.toFixed(2)}
          </text>
        ))}
        {Math.min(max, -min) / (max - min) > 0.15 && (
          <text x="66" y={y(0) + 5} textAnchor="end">
            0
          </text>
        )}
        <line
          x1={x(cost)}
          x2={x(cost)}
          y1="14"
          y2="180"
          stroke="var(--text)"
          strokeDasharray="3 4"
        />
        {[own, peers].map((row, i) => (
          <g
            key={row.features}
            color={i === 0 ? "var(--accent)" : "var(--ink-blue)"}
          >
            <line
              x1={x(0)}
              x2={x(30)}
              y1={y(stress(row, 0))}
              y2={y(stress(row, 30))}
              stroke="currentColor"
              strokeWidth="3"
              strokeDasharray={i === 0 ? undefined : "9 5"}
            />
            <circle
              cx={x(cost)}
              cy={y(stress(row, cost))}
              r="5"
              fill="currentColor"
              stroke="var(--panel)"
              strokeWidth="2"
            />
          </g>
        ))}
        <text x="300" y="223" textAnchor="middle">
          Cost per side (bp)
        </text>
      </svg>
      <figcaption>
        Net P&amp;L in USD. The horizontal line at zero represents cash.
      </figcaption>
    </figure>
  );
}

function Sensitivity({ d }: { d: Data }) {
  const [cost, setCost] = useState(10);
  const [model, setModel] = useState("q_learning");
  const own = d.decisions.find(
    (row) => row.model === model && row.features === "own",
  );
  const peers = d.decisions.find(
    (row) => row.model === model && row.features === "peers",
  );
  if (!own || !peers) return <p role="alert">Paired evidence unavailable.</p>;
  const diff = stress(peers, cost) - stress(own, cost);
  return (
    <article className="signal-panel">
      <div className="signal-title">
        <div>
          <h2>What survives trading costs?</h2>
          <p className="subline">
            Reprice the recorded fills. This slider only changes the chart.
          </p>
        </div>
        <label>
          Model
          <select
            aria-label="Recorded model"
            value={model}
            onChange={(e) => {
              setModel(e.target.value);
            }}
          >
            {d.decisions
              .filter((r) => r.features === "peers")
              .map((r) => (
                <option key={r.model} value={r.model}>
                  {label(r.model)} · {r.minutes} min
                </option>
              ))}
          </select>
        </label>
      </div>
      <div className="cost-layout">
        <div>
          <CostPlot own={own} peers={peers} cost={cost} />
          <label className="cost-control">
            Cost per side
            <input
              aria-label="Cost per side in basis points"
              type="range"
              min={0}
              max={30}
              step={1}
              value={cost}
              onChange={(e) => {
                setCost(Number(e.target.value));
              }}
            />
            <strong>{cost} bp</strong>
          </label>
        </div>
        <div className="net-compare">
          {[own, peers].map((r) => (
            <div key={r.features}>
              <b
                className={
                  r.features === "own" ? "band-support" : "band-resistance"
                }
              >
                {r.features === "own" ? "Stock only" : "With peers"}
              </b>
              <strong>{r.trades ? money(stress(r, cost)) : "Idle"}</strong>
              <span>
                {r.trades} trades · {r.active} active stocks
              </span>
              <span>Break-even {basis(r.break_even_bps)}</span>
            </div>
          ))}
          <p className="cost-effect" aria-live="polite">
            {diff === 0
              ? "Both approaches finished even with each other."
              : "Adding peers changed net P&L by " + money(diff) + "."}{" "}
            {cost === 10
              ? "This is the recorded cost."
              : "The original study used 10 bp per side."}
          </p>
        </div>
      </div>
      <p className="subline">
        A basis point is 0.01%. Different fees could also change which trades a
        model takes. We hold the decisions fixed to isolate the cost of
        turnover.
      </p>
    </article>
  );
}

function Opportunity({ data }: { data: Data["hindsight"] }) {
  const target = data.starting_target_usd;
  return (
    <article className="signal-panel">
      <h2>Could perfect timing reach 2% or 5% in a day?</h2>
      <p className="subline">
        We gave a hypothetical trader every future price. Each run started with
        $500, could hold one share and had to finish the day in cash. We kept
        the $100 order cap and five-minute schedule, then removed the loss and
        order-count limits.
      </p>
      <div className="opportunity">
        {(
          [
            ["Best day after fees", data.best_after_fees_usd],
            ["Best day with free trades", data.best_free_usd],
            ["2% of starting equity", (target * 2) / 5],
            ["5% of starting equity", target],
          ] as const
        ).map(([caption, value]) => (
          <div key={caption}>
            <span>{caption}</span>
            <div aria-hidden="true">
              <div style={{ width: rate(value / target) }} />
            </div>
            <strong>{"$" + value.toFixed(2)}</strong>
          </div>
        ))}
      </div>
      <p>
        {data.best_free_usd < (target * 2) / 5 &&
          "Even the best free-trading day fell short of $10. "}
        {data.days_at_target_free} of {data.stock_days} stock-days reached $25
        even with free trades. At the original 10 bp per side,{" "}
        {data.no_profitable_round_trip} had no profitable round trip within the
        cap. The bars show the best outcomes possible with hindsight on this
        sample. A model only sees earlier prices.
      </p>
    </article>
  );
}

function MinuteResults() {
  const [group, setGroup] = useState<Cohort>("new_names");
  const d = rolling.cohorts[group];
  return (
    <>
      <div className="switch-views" role="group" aria-label="Sample group">
        {(Object.keys(choices) as Cohort[]).map((k) => (
          <button
            key={k}
            aria-pressed={k === group}
            onClick={() => {
              setGroup(k);
            }}
          >
            {choices[k]}
          </button>
        ))}
      </div>
      <p className="cohort-line">{d.symbols.join(" · ")}</p>
      <p className="subline">
        Dec 21–24, 2026 · Four shared dates · $500 per stock in separate
        simulations · {"$" + d.starting_usd.toLocaleString("en-US")} total
        starting equity. The ten new stocks combine the two smaller groups.
        These dates had already been studied.
      </p>
      <Sensitivity d={d} />
      <Opportunity data={d.hindsight} />
      <div className="signal-panels">
        <article className="signal-panel">
          <h2>Did peers improve the forecast?</h2>
          <p className="subline">
            Mean absolute error, in basis points. Lower is better. Counts
            include forecasts that never triggered a trade.
          </p>
          {([5, 30] as const).map((t) => {
            const series: Record<string, { mae: number }> =
              t === 5 ? d.errors_5m : d.errors_30m;
            return (
              <div
                key={t}
                className="ml-scroll"
                role="region"
                aria-label={String(t) + " minute errors"}
                tabIndex={0}
              >
                <table>
                  <caption>
                    {t} minutes · {t === 5 ? d.decisions_5m : d.decisions_30m}{" "}
                    windows
                  </caption>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Stock only</th>
                      <th>With peers</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="picked">
                      <th scope="row">No change</th>
                      <td>{series["zero"]?.mae.toFixed(2)}</td>
                      <td>—</td>
                    </tr>
                    {Object.keys(series)
                      .filter((k) => k.endsWith("_own"))
                      .map((k) => (
                        <tr key={k}>
                          <th scope="row">{label(k.slice(0, -4))}</th>
                          <td>{series[k]?.mae.toFixed(2)}</td>
                          <td>
                            {series[k.slice(0, -4) + "_peers"]?.mae.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            );
          })}
        </article>
        <article className="signal-panel">
          <h2>How often did the range fail?</h2>
          <p className="subline">
            Share of {d.decisions_5m} five-minute windows that traded outside
            either boundary.
          </p>
          {(
            [
              ["Prior 20 minutes", d.trailing],
              ["SVR", d.svr],
              ["Same width at last close", d.centered],
            ] as const
          ).map(([name, m]) => (
            <div className="range-stat" key={name}>
              <div>
                <b>{name}</b>
                <strong>{rate(m.either / d.decisions_5m)}</strong>
              </div>
              <progress
                value={m.either}
                max={d.decisions_5m}
                aria-label={name + " breach rate"}
              />
              <span>
                Mean width {basis(m.mean_width_bps)} · {m.either} breaches
              </span>
            </div>
          ))}
          <p className="subline">
            We added the equal-width check after seeing the results. It isolates
            the effect of choosing a center. The wider range explains part of
            the difference.
          </p>
        </article>
      </div>
      <article className="signal-panel">
        <h2>All recorded strategies</h2>
        <p className="subline">
          The original 10 bp per side applies below. Each policy starts fresh.
          Cash earns zero. A blocked entry would have exceeded a limit.
        </p>
        <div
          className="ml-scroll"
          tabIndex={0}
          role="region"
          aria-label="Recorded strategy outcomes"
        >
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Inputs</th>
                <th>Trades</th>
                <th>Wins</th>
                <th>Blocked</th>
                <th>Gross</th>
                <th>Costs</th>
                <th>Net</th>
                <th>Net at 2×</th>
                <th>Return</th>
              </tr>
            </thead>
            <tbody>
              {[...d.decisions]
                .sort(
                  (a, b) =>
                    Number(b.trades > 0) - Number(a.trades > 0) ||
                    b.net - a.net,
                )
                .map((r) => (
                  <tr key={r.model + r.features}>
                    <th scope="row">
                      {label(r.model)} · {r.minutes} min
                    </th>
                    <td>{r.features === "own" ? "Stock" : "Peers"}</td>
                    <td>{r.trades || "Idle"}</td>
                    <td>{r.wins}</td>
                    <td>{r.size_blocks + r.budget_blocks}</td>
                    <td>{money(r.gross)}</td>
                    <td>{money(r.costs)}</td>
                    <td className={change(r.net)}>{money(r.net)}</td>
                    <td>{money(r.net_double_cost)}</td>
                    <td>{r.return_pct.toFixed(4)}%</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <p className="subline">
          The primary industry groups failed availability or calendar checks.
          Three minutes were missing for RF, five for LUV. The catalog lacked
          BKR and HAL. A separate large-bank group lost two C bars. The
          replacement analysis is exploratory. No prices were filled in.
        </p>
      </article>
    </>
  );
}

function DailyResults() {
  return (
    <>
      <p>
        1,057 sessions · January 2014 to March 2018 · Nine stocks · 17 expanding
        folds. Returns cover the entire period, after modeled costs. These older
        data have survivorship and selection bias.
      </p>
      {boosted.groups.map((g) => (
        <article className="signal-panel historical-daily" key={g.strategy}>
          <h2>
            {g.strategy === "long_short" ? "Long and short" : "Long only"} ·
            Rebalanced every five sessions
          </h2>
          <p className="subline">
            Matched passive return {rate(g.hold.return_net)} · Worst drawdown{" "}
            {rate(g.hold.max_drawdown)}. Cash earned 0%.
          </p>
          <div
            className="ml-scroll"
            tabIndex={0}
            role="region"
            aria-label={
              g.strategy === "long_short"
                ? "Long and short forecasts"
                : "Long only forecasts"
            }
          >
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Period net</th>
                  <th>Drawdown</th>
                  <th>Best day</th>
                  <th>5% days</th>
                  <th>Daily gap vs Ridge</th>
                  <th>Adjusted interval</th>
                </tr>
              </thead>
              <tbody>
                {g.scores.map((r) => (
                  <tr key={r.model}>
                    <th scope="row">{label(r.model)}</th>
                    <td className={change(r.return_net)}>
                      {rate(r.return_net)}
                    </td>
                    <td>{rate(r.max_drawdown)}</td>
                    <td>{rate(r.best_day)}</td>
                    <td>{r.days_at_target}</td>
                    <td>
                      {r.model === "ridge"
                        ? "Reference"
                        : basis(r.vs_ridge_bps[1] ?? null)}
                    </td>
                    <td>
                      {r.model === "ridge"
                        ? "—"
                        : r.vs_ridge_bps
                            .filter((_, j) => j !== 1)
                            .map((x) => x.toFixed(2))
                            .join(" to ") + " bp"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      ))}
      <p className="subline">
        A positive gap favors the model. We resampled 20-session blocks together
        10,000 times and adjusted the 95% intervals for 30 comparisons. An
        interval spanning zero leaves the direction uncertain.
      </p>
    </>
  );
}

export function RecordedResults({ open }: { open: () => void }) {
  const [daily, showDaily] = useState(false);
  return (
    <section
      className="rolling archive"
      aria-label="Recorded benchmark archive"
    >
      <div className="signal-toolbar">
        <div role="group" aria-label="Recorded study" className="switch-views">
          <button
            aria-pressed={!daily}
            onClick={() => {
              showDaily(false);
            }}
          >
            Intraday · 19 stocks
          </button>
          <button
            aria-pressed={daily}
            onClick={() => {
              showDaily(true);
            }}
          >
            Daily · 12 runs
          </button>
        </div>
        <button onClick={open}>Run a new comparison →</button>
      </div>
      <p className="eyebrow">SAVED BENCHMARKS · HISTORICAL SIMULATION</p>
      {daily ? <DailyResults /> : <MinuteResults />}
    </section>
  );
}
