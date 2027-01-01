import { useState } from "react";
import type { PolicyReport } from "./api";
import { basis, money } from "./ModelResults";
import { openingNames } from "./openingData";
import { change } from "./performance";
import { TARGET } from "./policyData";
import { PolicyTable } from "./PolicyLedger";
import { exceptions } from "./policyResults";
import {
  blend,
  choices,
  support,
  type Reading,
  type TechnicalDay,
} from "./technicalData";
import { agreement, meanErrors, vetoEffect } from "./technicalResults";

function Rules() {
  return (
    <details>
      <summary>How the signals and models choose a stock</summary>
      <p>
        Indicators reset at 09:30 Eastern. A stock needs all 60 minutes through
        10:29 and a final close of $90 or less. Each simple rule takes the first
        qualifying stock in the frozen list. Votes use unrounded values.
      </p>
      <ul>
        <li>
          RSI measures the strength of recent gains. A 14-minute reading above
          50 and at most 70 earns a vote.
        </li>
        <li>
          MACD compares the 12- and 26-minute exponential averages. It votes yes
          when positive and above its 9-minute signal line.
        </li>
        <li>
          VWAP earns a vote when the last close exceeds the volume-weighted
          average of each minute’s typical price (the mean of high, low and
          close).
        </li>
        <li>
          Relative volume compares the first hour with the same hour in the
          previous 14 sessions. It needs at least 10 complete observations. The
          vote rule needs two of three votes and volume at or above average.
        </li>
      </ul>
      <p>
        The base model uses the last 20 minutes of prices, volume and peer data.
        The second model adds RSI, MACD, its histogram, the gap above VWAP,
        14-minute average true range (ATR), the move since the open and the
        final ten minutes’ share of volume. Both average four boosted tree fits
        on the same resampled dates.
      </p>
      <p>
        Models rank the dollar gain above a forecast hurdle of about 30.02 basis
        points (bp), covering both fees and a 10 bp margin. Ties favor the first
        stock. The veto keeps the base pick or stays in cash. Combined averages
        both forecasts and ranks only the stocks that pass the vote and volume
        rules.
      </p>
    </details>
  );
}

function ForecastError({ days }: { days: readonly TechnicalDay[] }) {
  return (
    <section className="panel">
      <h3>How close were the forecasts?</h3>
      <p>
        Mean absolute error compares each forecast with the observed return
        before fees. Lower is better. One basis point is 0.01%. Training rows
        recur as the 20-session window advances. Missing entry or exit prices
        leave a return unknown.
      </p>
      <PolicyTable name="Technical forecast error">
        <thead>
          <tr>
            {[
              "Sample",
              "Rows",
              "No change",
              "Base model",
              "With indicators",
              "Equal blend",
            ].map((title) => (
              <th scope="col" key={title}>
                {title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {(["train", "test"] as const).map((sample) => {
            const fit = meanErrors(days, sample);
            return (
              <tr key={sample}>
                <th scope="row">
                  {sample === "train" ? "Training" : "Held out"}
                </th>
                <td>{fit.rows.toLocaleString("en-US")}</td>
                <td>{basis(fit.zero)}</td>
                <td>{basis(fit.price)}</td>
                <td>{basis(fit.augmented)}</td>
                <td>{basis(fit.blend)}</td>
              </tr>
            );
          })}
        </tbody>
      </PolicyTable>
    </section>
  );
}

export function TechnicalDiagnostics({
  days,
}: {
  days: readonly TechnicalDay[];
}) {
  const vote = agreement(days);
  const veto = vetoEffect(days);
  const gaps = days.filter((d) => d.missing > 0).length;
  return (
    <>
      <section className="panel">
        <div className="technical-evidence">
          <div>
            <h3>How often did the signals agree?</h3>
            <p>
              {vote.approved} of {vote.eligible} eligible stock observations
              passed. A pass needs two or three votes and at least average
              volume.
            </p>
            <dl className="technical-votes">
              {vote.counts.map((count, n) => (
                <div key={n}>
                  <dt>{n} of 3</dt>
                  <dd>
                    <svg aria-hidden="true" height="8" width="100%">
                      <rect
                        height="8"
                        width={
                          String((100 * count) / (vote.eligible || 1)) + "%"
                        }
                      />
                    </svg>
                    {count}
                  </dd>
                </div>
              ))}
            </dl>
            <p className="policy-note">
              Volume met the threshold {vote.active} times. The comparison was
              unavailable {vote.missing} times. Missing volume history cannot
              confirm a pick.
            </p>
          </div>
          <div>
            <h3>What did the veto change?</h3>
            <p>
              The veto blocks a base pick that fails the vote or volume check.
              Only days with both outcomes count toward the dollar comparison.
            </p>
            <dl className="risk-rows">
              <div>
                <dt>Losses avoided</dt>
                <dd>{money(veto.avoided)}</dd>
              </div>
              <div>
                <dt>Profits forgone</dt>
                <dd>{money(veto.forgone)}</dd>
              </div>
            </dl>
            <p className="policy-note">
              {veto.blocked} blocked · {veto.kept} kept · {veto.idle} idle ·{" "}
              {veto.unavailable} unavailable. Both amounts include fees.
            </p>
          </div>
        </div>
        <Rules />
      </section>
      <ForecastError days={days} />
      <p className="policy-note">
        With perfect hindsight, the best observed buy and later sale yielded{" "}
        {money(Math.max(...days.map((d) => d.observed)))} after costs. An
        observed pair reached the $10 target on{" "}
        {days.filter((d) => d.observed >= TARGET).length} of {days.length} days.
        Days with missing minutes · {gaps}. This check considers any two ordered
        minute opens up to $100 each. It cannot guide a 10:30 decision.
      </p>
    </>
  );
}

function Signals({ day }: { day: TechnicalDay }) {
  if (!day.signals.length)
    return (
      <p>
        No stock had a complete first hour and a closing price at or below $90.
      </p>
    );
  return (
    <>
      <p>
        RSI, MACD and VWAP each have one vote. Passing requires two votes and at
        least average first-hour volume. The volume ratio compares each stock
        with its own history.
      </p>
      <PolicyTable name="First-hour signals">
        <thead>
          <tr>
            {[
              "Stock",
              "Votes",
              "Volume",
              "Pass",
              "Votes in favor",
              "RSI",
              "MACD",
              "Histogram",
              "VWAP gap",
              "ATR",
              "Move",
              "Final 10 min volume share",
            ].map((title) => (
              <th scope="col" key={title}>
                {title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {day.signals.map((r) => {
            const v = support(r);
            return (
              <tr key={r.symbol}>
                <th scope="row">{r.symbol}</th>
                <td>{v.votes} of 3</td>
                <td>
                  {r.relative === null
                    ? "Unknown"
                    : r.relative.toFixed(2) + "×"}
                </td>
                <td>{v.passes ? "Yes" : "No"}</td>
                <td>
                  {[v.rsi && "RSI", v.macd && "MACD", v.vwap && "VWAP"]
                    .filter(Boolean)
                    .join(", ") || "None"}
                </td>
                <td>{r.rsi.toFixed(2)}</td>
                <td>{basis(r.macd)}</td>
                <td>{basis(r.histogram)}</td>
                <td>{basis(r.gap)}</td>
                <td>{basis(r.atr)}</td>
                <td>{basis(r.move)}</td>
                <td>{(100 * r.share).toFixed(2)}%</td>
              </tr>
            );
          })}
        </tbody>
      </PolicyTable>
      <h3>Forecasts and later returns</h3>
      <p>
        Both models trained on {day.train.rows} examples from the prior 20
        sessions. Actual gross shows the later return before fees. It never
        determines the pick. A dash marks an unknown return.
      </p>
      <PolicyTable name="Daily technical forecasts">
        <thead>
          <tr>
            {[
              "Stock",
              "10:29 close",
              "Base",
              "With indicators",
              "Blend",
              "Actual gross",
            ].map((title) => (
              <th scope="col" key={title}>
                {title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {day.signals.map((r, i) => (
            <tr key={r.symbol}>
              <th scope="row">{r.symbol}</th>
              <td>{money(r.close)}</td>
              <td>{basis(r.price)}</td>
              <td>{basis(r.augmented)}</td>
              <td>{basis(blend(r))}</td>
              <td>{basis(day.realized[i] ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </PolicyTable>
    </>
  );
}

function vetoReason(base: Reading) {
  const { votes } = support(base);
  if (votes < 2) return "fewer than two votes";
  if (base.relative === null) return "volume history unavailable";
  return "below-average volume";
}

function Decisions({ day }: { day: TechnicalDay }) {
  const picks = choices(day.signals);
  const selected = Object.values(picks);
  return (
    <PolicyTable name="Daily technical decisions">
      <thead>
        <tr>
          {[
            "Strategy",
            "Stock",
            "Outcome",
            "Net",
            "Buy",
            "Sell",
            "Low",
            "Fees",
          ].map((title) => (
            <th scope="col" key={title}>
              {title}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {day.orders.map(({ method, trade, net, outcome }, i) => {
          const base = method === "veto" ? picks.price : undefined;
          const stock = outcome === "not_run" ? null : (base ?? selected[i]);
          return (
            <tr key={method}>
              <th scope="row">{openingNames[method]}</th>
              <td>{stock?.symbol ?? "—"}</td>
              <td>
                {outcome === "closed"
                  ? "Closed"
                  : outcome === "idle" || outcome === "no_break"
                    ? base
                      ? "Blocked · " + vetoReason(base)
                      : "Cash"
                    : outcome === "gap"
                      ? "Missing price"
                      : exceptions[outcome]}
              </td>
              <td className={change(net)}>
                {net === null ? "Unavailable" : money(net)}
              </td>
              <td>{trade ? money(trade.buy) : "—"}</td>
              <td>{trade ? money(trade.sell) : "—"}</td>
              <td>{trade ? money(trade.low) : "—"}</td>
              <td>
                {trade && net !== null
                  ? money((trade.buy + trade.sell) / 1000)
                  : "—"}
              </td>
            </tr>
          );
        })}
      </tbody>
    </PolicyTable>
  );
}

export function TechnicalLedger({ data }: { data: PolicyReport }) {
  const [index, select] = useState(0);
  const day = data.technical?.[index];
  if (!day) return null;
  return (
    <section className="panel">
      <h3>Technical decisions · {data.days[index]}</h3>
      <div className="policy-days" role="group" aria-label="Technical dates">
        {data.days.map((date, i) => (
          <button
            key={date}
            aria-pressed={index === i}
            onClick={() => {
              select(i);
            }}
          >
            {date}
          </button>
        ))}
      </div>
      <p>
        The 10:30 Eastern decision uses the first hour. Each strategy can buy
        one share at 10:31 and sell at 15:50. Net includes 0.10% per side.
        Missing minutes across all stocks · {day.missing}.
      </p>
      <Decisions day={day} />
      <h3>What was known at 10:30?</h3>
      <Signals day={day} />
    </section>
  );
}
