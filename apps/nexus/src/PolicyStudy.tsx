import { useState } from "react";
import type { PolicyHistory, PolicyReport } from "./api";
import { basis, money } from "./ModelResults";
import {
  type Early,
  type Morning,
  openingNames,
  type StudyWindow,
} from "./openingData";
import { change } from "./performance";
import { clock, TARGET } from "./policyData";
import { PolicyTable } from "./PolicyLedger";
import {
  bookRows,
  earlyRows,
  period,
  technicalRows,
  type SeriesRow,
} from "./policySeries";
import { TechnicalDiagnostics } from "./TechnicalSignals";

const purpose: Record<StudyWindow["purpose"], string> = {
  development: "Development",
  reserved: "Reserved sample",
  supplement: "News check",
  opening: "Opening study",
  technical: "Technical signals",
  example: "Synthetic example",
};
const outcomes: Record<Early["outcome"], string> = {
  idle: "No qualifying stock",
  no_break: "No breakout",
  closed: "Closed",
  gap: "Missing price",
  entry_limit: "Entry limit",
  exit_limit: "Exit limit",
  loss_limit: "Loss limit",
  not_run: "Stopped earlier",
};

function Totals({ rows, title }: { rows: SeriesRow[]; title: string }) {
  return (
    <PolicyTable name={title}>
      <thead>
        <tr>
          {[
            "Strategy",
            "Net",
            "Mean / day",
            "2% days",
            "Trips",
            "Idle days",
            "Wins",
            "Gross",
            "Fees",
            "Double cost",
            "No best day",
            "Drawdown",
          ].map((t) => (
            <th scope="col" key={t}>
              {t}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ name, summary: r }) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            {r ? (
              <>
                <td className={change(r.net)}>
                  <strong>{money(r.net)}</strong>
                </td>
                <td>{r.dailyPct.toFixed(5)}%</td>
                <td>{r.goals}</td>
                <td>{r.trips}</td>
                <td>{r.idle}</td>
                <td>{r.wins}</td>
                <td>{money(r.gross)}</td>
                <td>{money(r.fees)}</td>
                <td className={change(r.doubled)}>{money(r.doubled)}</td>
                <td>{r.withoutBest === null ? "n/a" : money(r.withoutBest)}</td>
                <td>{money(r.drop)}</td>
              </>
            ) : (
              <td colSpan={11} className="policy-failed">
                Incomplete. Inspect the block for a gap or risk limit.
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </PolicyTable>
  );
}

function MeanErrors({ rows }: { rows: Morning[] }) {
  const results = (sample: "train" | "test") => {
    const n = rows.reduce((t, d) => t + d[sample].rows, 0);
    const avg = (k: "common" | "graph" | "zero") =>
      basis(rows.reduce((s, d) => s + d[sample][k] * d[sample].rows, 0) / n);
    return (
      <tr>
        <th scope="row">{sample === "train" ? "Training" : "Held out"}</th>
        <td>{n.toLocaleString("en-US")}</td>
        <td>{avg("zero")}</td>
        <td>{avg("common")}</td>
        <td>{avg("graph")}</td>
      </tr>
    );
  };
  return (
    <details>
      <summary>Did market conditions improve the forecast?</summary>
      <p>
        Mean absolute error in basis points. Lower is better. Training rows
        recur as the 20-day window moves. Test returns stay unclipped.
      </p>
      <PolicyTable name="Opening forecast error">
        <thead>
          <tr>
            <th>Sample</th>
            <th>Rows</th>
            <th>No change</th>
            <th>Common mean</th>
            <th>Smoothed states</th>
          </tr>
        </thead>
        <tbody>
          {results("train")}
          {results("test")}
        </tbody>
      </PolicyTable>
    </details>
  );
}

export function Openings({ blocks }: { blocks: readonly PolicyReport[] }) {
  const rows = blocks.flatMap((b) => b.opening ?? []);
  if (!rows.length) return null;
  const full = rows.filter((o) => o.missing === 0);
  const best = Math.max(...rows.map((day) => day.observed));
  return (
    <section className="panel">
      <h3>Could one longer trade help?</h3>
      <p>
        The breakout waits for a close above the first five minutes’ high. The
        volume rule chooses the most active qualifying stock relative to its own
        history. The other two models buy only when their forecast clears costs
        and a margin.
      </p>
      <Totals
        title="One trade per day results"
        rows={earlyRows(rows.map((x) => x.orders))}
      />
      <p>
        <strong>Best observed pair · {money(best)}</strong> after costs with
        perfect hindsight. {full.filter((d) => d.observed >= TARGET).length} of{" "}
        {full.length} complete days allowed $10. {rows.length - full.length}{" "}
        days have gaps. This check uses any earlier buy and later sale at minute
        opens, up to $100 per side. It is unavailable at decision time.
      </p>
      <MeanErrors rows={rows} />
      <details>
        <summary>How the opening rules differ</summary>
        <p>
          Morning hold buys the first stock at 09:36 Eastern and exits at 15:50.
          Common mean uses one forecast from the last 20 days. Smoothed states
          use nine forecasts based on the market move and each stock’s move
          relative to it. Neighboring groups share information. Both buy at
          09:36 or stay in cash.
        </p>
        <p>
          The base breakout takes the first qualifying stock. The volume filter
          requires at least the prior 14-day average opening volume. Both wait
          through 10:29 for confirmation. A stop signal follows a low 10% of the
          average true range below entry. Orders wait a full minute after the
          signal bar closes. All exits occur by 15:50.
        </p>
      </details>
    </section>
  );
}

export function OpeningLedger({ data }: { data: PolicyReport }) {
  const [index, setIndex] = useState(0);
  const day = data.opening?.[index];
  if (!day) return null;
  return (
    <>
      <Openings blocks={[data]} />
      <section className="panel">
        <h3>Opening decisions · {data.days[index]}</h3>
        <div className="policy-days">
          {data.days.map((d, i) => (
            <button
              key={d}
              aria-pressed={index === i}
              onClick={() => {
                setIndex(i);
              }}
            >
              {d}
            </button>
          ))}
        </div>
        <PolicyTable name="Daily opening decisions">
          <thead>
            <tr>
              {[
                "Strategy",
                "Outcome",
                "Stock",
                "Entry ET",
                "Exit ET",
                "Volume ratio",
                "Buy",
                "Sell",
                "Net",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {day.orders.map(({ method, trade: t, outcome, net }) => (
              <tr key={method}>
                <th scope="row">{openingNames[method]}</th>
                <td>
                  {outcome === "closed" && t?.stopped
                    ? "Stop signal"
                    : outcomes[outcome]}
                </td>
                <td>{t?.symbol ?? "·"}</td>
                <td>{t ? clock(570 + t.entry) : "·"}</td>
                <td>{t ? clock(570 + t.exit) : "·"}</td>
                <td>
                  {t?.relative != null ? t.relative.toFixed(2) + "×" : "·"}
                </td>
                <td>{t ? money(t.buy) : "·"}</td>
                <td>{t ? money(t.sell) : "·"}</td>
                <td className={change(net)}>
                  {net === null ? "Unavailable" : money(net)}
                </td>
              </tr>
            ))}
          </tbody>
        </PolicyTable>
      </section>
    </>
  );
}

export function TechnicalStudy({
  blocks,
  saved,
}: {
  blocks: readonly PolicyReport[];
  saved: boolean;
}) {
  const groups = blocks.map((b) => b.technical ?? []);
  const rows = groups.flat();
  if (!rows.length) return null;
  const covered = groups.filter((group) =>
    group.every((day) => day.orders.every((o) => o.net !== null)),
  );
  const common = covered.flat();
  return (
    <>
      <section className="panel">
        <h3>Do first-hour signals help after costs?</h3>
        <p>
          Each rule can buy one share at 10:31 Eastern and sell at 15:50. Fees
          are 0.10% per side. Cash earns zero. All {rows.length} sessions count,
          including idle days. A gap or limit breach leaves that strategy
          unranked for the whole period.
        </p>
        <Totals rows={technicalRows(rows)} title="Technical results" />
      </section>
      <TechnicalDiagnostics days={rows} />
      {saved && (
        <section className="panel">
          <h3>Same dates for every strategy</h3>
          <p>
            {covered.length} of {blocks.length} blocks completed across all ten
            strategies ({common.length} sessions). Excluded blocks ·{" "}
            {blocks.length - covered.length}. This subset can favor easier
            trading conditions. It describes the surviving blocks only and
            cannot replace the full-period test.
          </p>
          {common.length > 0 && (
            <Totals
              rows={technicalRows(common)}
              title="Common complete blocks"
            />
          )}
        </section>
      )}
    </>
  );
}

export function SavedPeriods({
  data,
  inspect,
}: {
  data: PolicyHistory;
  inspect: (r: PolicyReport) => void;
}) {
  const [selected, select] = useState(0);
  const w = data.windows[selected];
  if (!w) return null;
  const blocks = w.blocks;
  const days = blocks.flatMap((b) => b.days);
  return (
    <>
      <div
        className="policy-days period-picks"
        role="group"
        aria-label="Study periods"
      >
        {data.windows.map((v, i) => (
          <button
            key={i}
            onClick={() => {
              select(i);
            }}
            aria-pressed={i === selected}
          >
            <strong>{purpose[v.purpose]}</strong>
            <span>
              {v.blocks[0]?.days[0]} to {v.blocks.at(-1)?.days.at(-1)}
            </span>
          </button>
        ))}
      </div>
      <section className="panel">
        <h3>
          {purpose[w.purpose]} · {days.length} sessions
        </h3>
        <p>
          {period(blocks)} · {blocks.length} saved blocks ·{" "}
          {blocks[0]?.symbols.length} stocks. Net adds daily dollars without
          compounding. Mean per day uses $500 and includes days spent in cash.
          Every $10 day counts toward 2%. Wins are positive days.
        </p>
        <p className="policy-note">
          The last columns double the fees, remove the strongest day and show
          the largest decline between daily closes. Each check keeps the trades
          fixed. Scroll a table sideways for all columns.
        </p>
      </section>
      <Openings blocks={blocks} />
      <TechnicalStudy blocks={blocks} saved />
      <section className="panel">
        <h3>Stock selection · nine decisions per day</h3>
        <p>
          Each model can take one share or stay in cash. Passive hold keeps a
          separate schedule. A zero next to zero trips means the model stayed in
          cash.
        </p>
        <Totals
          title="Stock selection across the period"
          rows={bookRows(blocks, false)}
        />
      </section>
      <section className="panel">
        <h3>Timing · identical purchases</h3>
        <p>
          All four schedules buy the same stocks and sell at the same times.
          Only the entry time changes. Compare net dollars with buying
          immediately.
        </p>
        <Totals
          title="Timing across the period"
          rows={bookRows(blocks, true)}
        />
      </section>
      <section className="panel">
        <h3>Inspect a saved block</h3>
        <p>
          Choose dates to see individual transactions, model fits and prediction
          errors. Opening a saved block sends no new request.
        </p>
        <div className="policy-days period-blocks">
          {blocks.map((b) => (
            <button
              key={b.plan_digest}
              onClick={() => {
                inspect(b);
              }}
            >
              {period([b])}
            </button>
          ))}
        </div>
      </section>
    </>
  );
}
