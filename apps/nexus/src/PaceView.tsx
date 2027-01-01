import { useState } from "react";
import type { PaceHistory } from "./api";
import { money } from "./ModelResults";
import { names, type Funding, type Rule } from "./paceData";
import { bounds, forecasts, turnover } from "./paceResults";
import { Labels, Receipts, Results } from "./PaceTables";
import { change } from "./performance";
import { PolicyTable } from "./PolicyLedger";
import "./pace.css";

function Errors({ data }: { data: PaceHistory }) {
  const [hold, choose] = useState<5 | 15>(5);
  const rows = forecasts(data, hold);
  const base = rows[0],
    multi = rows.at(-1);
  return (
    <section className="panel">
      <div className="lab-row">
        <h3>Can a price rhythm predict the next move?</h3>
        <div className="segments" role="group" aria-label="Forecast horizon">
          {([5, 15] as const).map((h) => (
            <button
              key={h}
              aria-pressed={h === hold}
              onClick={() => {
                choose(h);
              }}
            >
              {h} min
            </button>
          ))}
        </div>
      </div>
      <p>
        We scored {rows[0]?.n.toLocaleString("en-US")} later returns for each
        model. The columns show mean absolute error in basis points. Lower is
        better. A positive saving means the model beat a forecast of no change.
      </p>
      {base && multi && (
        <>
          <dl className="desk-totals">
            <div>
              <dt>No change</dt>
              <dd>{base.zero.toFixed(4)} bp</dd>
            </div>
            <div>
              <dt>Price features</dt>
              <dd>{base.test.toFixed(4)} bp</dd>
            </div>
            <div>
              <dt>All three windows</dt>
              <dd>{multi.test.toFixed(4)} bp</dd>
            </div>
            <div>
              <dt>Days STFT beat no change</dt>
              <dd>
                {multi.daysWon} / {multi.days}
              </dd>
            </div>
          </dl>
          <p>
            Adding all three windows{" "}
            {Math.abs(multi.test - base.test) < 0.00005 ? (
              "left the average error unchanged at this precision"
            ) : (
              <>
                {" "}
                {multi.test < base.test ? "cut" : "raised"} the average error by{" "}
                {Math.abs(multi.test - base.test).toFixed(4)} bp
              </>
            )}
            .{" "}
            {multi.test < base.zero
              ? "The combined model beat no change on average."
              : "A forecast of no change was at least as accurate on average."}{" "}
            These errors measure price prediction before fees.
          </p>
        </>
      )}
      <PolicyTable name="Frequency forecast errors">
        <Labels
          items={[
            "Model inputs",
            "Test",
            "No change",
            "Saving",
            "Days won",
            "Training",
            "Rank correlation",
          ]}
        />
        <tbody>
          {rows.map((r) => (
            <tr key={r.view}>
              <th scope="row">{names[r.view]}</th>
              <td>
                <strong>{r.test.toFixed(4)}</strong>
              </td>
              <td>{r.zero.toFixed(4)}</td>
              <td className={change(r.zero - r.test)}>
                {(r.zero - r.test).toFixed(4)}
              </td>
              <td>
                {r.daysWon} / {r.days}
              </td>
              <td>{r.train.toFixed(4)}</td>
              <td>{r.rank?.toFixed(5) ?? "n/a"}</td>
            </tr>
          ))}
        </tbody>
      </PolicyTable>
      <p className="policy-note">
        Days won counts sessions with lower error than no change. Rank
        correlation compares predicted and actual stock order at each decision.
        A value near zero means little agreement. Overlapping horizons share
        prices, so the rows are dependent.
      </p>
      <details open>
        <summary>How to read FFT and STFT</summary>
        <p>
          FFT power captures rhythms across 64 one-minute returns and how power
          changed between two 32-minute windows. Phase adds where the series sat
          in those cycles. A strong rhythm alone cannot tell us the direction of
          the next move.
        </p>
        <p>
          A short-time Fourier transform (STFT) moves a window forward one
          minute at a time. A 16-minute window reacts sooner. A 64-minute window
          separates nearby frequencies more precisely. The combined model sees
          16, 32 and 64 minutes, all ending at the same time.
        </p>
        <p>
          For each input set we average four boosted ensembles. Each fits a
          resample of whole dates from the previous 20 sessions. All seven
          inputs use the same sampling plan. One basis point equals 0.01%.
        </p>
      </details>
    </section>
  );
}

function Opportunity({ data }: { data: PaceHistory }) {
  const summary = bounds(data);
  const scale = Math.max(10, summary.peak);
  return (
    <section className="panel">
      <h3>Could perfect timing earn $10 in a day?</h3>
      <p>
        We gave a hypothetical trader every price in advance and up to 45 round
        trips. Each trip uses one share. The trader can reuse proceeds, skip
        losses and ignore the loss stop. The models never see these future
        prices.
      </p>
      <dl className="desk-totals">
        <div>
          <dt>Best day · tested exits</dt>
          <dd>{money(summary.scheduled.peak)}</dd>
        </div>
        <div>
          <dt>Same exits · no costs</dt>
          <dd>{money(summary.scheduled.gross)}</dd>
        </div>
        <div>
          <dt>Best day · any opens</dt>
          <dd>{money(summary.peak)}</dd>
        </div>
        <div>
          <dt>$10 days · tested exits</dt>
          <dd>
            {summary.complete
              ? `${String(summary.scheduled.intact)} / ${String(summary.complete)} complete`
              : "No complete days"}
          </dd>
        </div>
      </dl>
      <p>
        <strong>With the study’s timing</strong>, decisions run from 10:35
        through 15:34 ET. Buy at the next minute’s open, sell 5 or 15 minutes
        later and wait until the next minute to decide again. Sharing the 45
        trips across each block brings the best possible average on the observed
        bars to <strong>{money(summary.scheduled.shared)} per day</strong>.
      </p>
      <h4>What changes if we allow any two opens?</h4>
      <p>
        The table drops the history and timing rules. Trades still cannot
        overlap. Both comparisons cap each fill at $100 and charge 0.10% per
        side unless marked otherwise. Each peak can come from a different day.
      </p>
      <div className="pace-range">
        <div className="pace-label">
          <span>Daily cap</span>
          <span>Peak net vs. $10 target</span>
          <span>Peak</span>
        </div>
        {summary.rows.map((d) => (
          <div key={d.k}>
            <span>
              {d.k} {d.k === 1 ? "trip" : "trips"}
            </span>
            <svg
              aria-hidden="true"
              viewBox="0 0 200 14"
              preserveAspectRatio="none"
            >
              <rect x="0" width="200" y="3" height="8" fill="var(--edge)" />
              <rect
                x="0"
                width={(200 * d.peak) / scale}
                y="3"
                height="8"
                fill="var(--accent)"
              />
              <line
                x1={Math.min(199, 2000 / scale)}
                x2={Math.min(199, 2000 / scale)}
                y1="0"
                y2="14"
                stroke="var(--text)"
                strokeWidth="2"
              />
            </svg>
            <strong>{money(d.peak)}</strong>
          </div>
        ))}
      </div>
      <PolicyTable name="Perfect hindsight by daily cap">
        <Labels
          items={[
            "Trips allowed",
            "Mean / day",
            "Best day",
            "$10 days",
            "$10 on complete days",
          ]}
        />
        <tbody>
          {summary.rows.map((r) => (
            <tr key={r.k}>
              <th scope="row">{r.k}</th>
              <td>{money(r.average)}</td>
              <td>{money(r.peak)}</td>
              <td>
                {r.count} / {summary.total}
              </td>
              <td>
                {r.intact} / {summary.complete}
              </td>
            </tr>
          ))}
        </tbody>
      </PolicyTable>
      {summary.minTrades.length > 0 ? (
        <p>
          Even with perfect timing, it took at least{" "}
          {Math.min(...summary.minTrades)}{" "}
          {Math.min(...summary.minTrades) === 1 ? "round trip" : "round trips"}{" "}
          to earn $10 in one day.
        </p>
      ) : (
        <p>No observed day reached $10 even with perfect timing.</p>
      )}
      <p>
        <strong>With any opens and 45 trips per block</strong>, perfect timing
        averaged {money(summary.shared)} per day. The strongest block averaged{" "}
        {money(summary.blockPeak)}.{" "}
        {summary.total > summary.complete && (
          <>
            Price gaps on {summary.total - summary.complete} of {summary.total}{" "}
            days leave the true maximum unknown.
          </>
        )}
      </p>
    </section>
  );
}

const tabs = ["Trading costs", "FFT & STFT", "Perfect hindsight"] as const;
export function PaceView({ data }: { data: PaceHistory }) {
  const [tab, select] = useState<(typeof tabs)[number]>("Trading costs");
  const [account, setFunding] = useState<Funding>("settled");
  const [rule, pick] = useState<Rule>("fast");
  const [index, day] = useState(0);
  const slow = turnover(data, account, "slow"),
    fast = turnover(data, account, "fast");
  const sample = data.blocks.flatMap((b) => b.days);
  return (
    <div>
      <p role="status">
        {sample[0]}
        {sample.length > 1 && (
          <>
            {" "}
            to {sample.at(-1)} · {sample.length} days
          </>
        )}{" "}
        · {data.blocks[0]?.symbols.length} stocks ·{" "}
        {data.blocks[0]?.backend === "xgboost"
          ? "XGBoost"
          : "Histogram boosting"}{" "}
        · {data.blocks.length} {data.blocks.length === 1 ? "block" : "blocks"}
      </p>
      <div className="segments" role="group" aria-label="Frequency results">
        {tabs.map((t) => (
          <button
            key={t}
            aria-pressed={t === tab}
            onClick={() => {
              select(t);
            }}
          >
            {t}
          </button>
        ))}
      </div>
      {tab === "FFT & STFT" ? (
        <Errors data={data} />
      ) : tab === "Perfect hindsight" ? (
        <Opportunity data={data} />
      ) : (
        <>
          <section className="panel">
            <div className="lab-row">
              <h3>Does checking for dips more often help?</h3>
              <div className="segments" role="group" aria-label="Sale proceeds">
                <button
                  aria-pressed={account === "settled"}
                  onClick={() => {
                    setFunding("settled");
                  }}
                >
                  Settled cash
                </button>
                <button
                  aria-pressed={account === "immediate"}
                  onClick={() => {
                    setFunding("immediate");
                  }}
                >
                  Immediate reuse
                </button>
              </div>
            </div>
            <div className="pace-pair">
              {[slow, fast].map(({ rule: r, trips, result: x }) => (
                <div key={r}>
                  <div>
                    {names[r]} · {trips} {x ? "round trip" : "attempt"}
                    {trips === 1 ? "" : "s"}
                  </div>
                  {x ? (
                    <>
                      <strong className={change(x.net)}>
                        {money(x.net)} net
                      </strong>
                      <span>
                        {money(x.gross)} gross · {money(x.fees)} costs
                      </span>
                    </>
                  ) : (
                    <strong>Incomplete</strong>
                  )}
                </div>
              ))}
            </div>
            <p>
              {slow.result && fast.result && (
                <>
                  <strong>
                    Checking every minute changed net profit by{" "}
                    {money(fast.result.net - slow.result.net)}.
                  </strong>{" "}
                  The faster rule spent {money(fast.result.fees)} on both sides
                  of its trades and finished {fast.result.hits} of{" "}
                  {sample.length} days at or above $10.{" "}
                </>
              )}
              {account === "settled"
                ? "We spend only cash available at the open. Sale proceeds become available the next trading day."
                : "This hypothetical lets a sale fund the next trade immediately. It makes no assumption about your actual broker permissions."}{" "}
              Each {data.blocks[0]?.days.length}-day block starts at $500. All
              rules have 45 round trips per block at most. Profits never
              increase the share count.
            </p>
          </section>
          <Results data={data} account={account} rule={rule} pick={pick} />
          <Receipts
            data={data}
            account={account}
            rule={rule}
            index={index}
            select={day}
          />
        </>
      )}
      <details className="policy-assumptions">
        <summary>Frozen inputs and worker identity</summary>
        <p>
          {data.blocks[0]?.symbols.join(", ")} · Seed 17 ·{" "}
          {data.blocks.reduce(
            (n, b) => n + b.sessions.reduce((m, s) => m + s.missing, 0),
            0,
          )}{" "}
          missing minute bars
        </p>
        <p>
          Build · {data.blocks[0]?.build}
          <br />
          Worker · {data.blocks[0]?.worker.package}
        </p>
        {data.blocks.map((b) => (
          <p key={b.plan_digest}>
            {b.days[0]} · {b.plan_digest}
          </p>
        ))}
      </details>
    </div>
  );
}
