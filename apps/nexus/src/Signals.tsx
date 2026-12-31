import { useState } from "react";
import type { RollingReport } from "./api";
import { bandStats, type Point } from "./rollingData";
import { eastern } from "./performance";

const localTime = new Intl.DateTimeFormat("en-US", {
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
  timeZone: "America/New_York",
});
const price = (v: number) => "$" + v.toFixed(v < 100 ? 3 : 2);

function BandChart({
  report,
  window,
  end,
}: {
  report: RollingReport;
  window: readonly Point[];
  end: number;
}) {
  const extent = window.flatMap((p) => [
    p.support,
    p.resistance,
    p.reference,
    ...(p.opened + 5 <= end ? [p.low, p.high] : []),
  ]);
  const low = Math.min(...extent),
    high = Math.max(...extent);
  const pad = Math.max(0.01, (high - low) * 0.08);
  const range = high - low + 2 * pad;
  const x = (i: number) => 96 + (450 * i) / Math.max(1, window.length - 1);
  const y = (v: number) => 16 + (184 * (high + pad - v)) / range;
  const value = (i: number, v: number) => String(x(i)) + "," + String(y(v));
  const line = (key: "reference" | "support" | "resistance") =>
    window.map((p, i) => value(i, p[key])).join(" ");
  return (
    <div
      className="band-window"
      role="region"
      aria-label="Price history in Eastern time"
    >
      <svg
        viewBox="0 0 560 236"
        role="img"
        aria-label="Support vector regression levels in dollars. Vertical marks show the subsequent five-minute low and high when known."
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => (
          <g key={frac}>
            <line
              x1="93"
              x2="554"
              y1={16 + 184 * frac}
              y2={16 + 184 * frac}
              stroke="var(--hair)"
            />
            <text x={88} y={21 + 184 * frac} textAnchor="end">
              {price(high + pad - range * frac)}
            </text>
          </g>
        ))}
        <polygon
          points={
            line("resistance") +
            " " +
            window
              .map((p, i) => value(i, p.support))
              .reverse()
              .join(" ")
          }
          fill="var(--wash)"
        />
        {window.map((p, i) => (
          <g key={p.opened}>
            {p.opened + 5 <= end && (
              <line
                x1={x(i)}
                x2={x(i)}
                y1={y(p.low)}
                y2={y(p.high)}
                stroke={
                  p.low < p.support || p.high > p.resistance
                    ? "var(--loss)"
                    : "var(--muted)"
                }
                strokeWidth="3"
              >
                <title>
                  Five-minute range {price(p.low)} to {price(p.high)}
                </title>
              </line>
            )}
            {(i === 0 ||
              (i === window.length - 1 && i > 0) ||
              (i % 6 === 0 && i < window.length - 4)) && (
              <text
                x={x(i)}
                y="226"
                textAnchor={
                  i === 0 ? "start" : i === window.length - 1 ? "end" : "middle"
                }
              >
                {localTime.format(new Date(report.times[p.opened] ?? ""))}
              </text>
            )}
          </g>
        ))}
        {(["resistance", "reference", "support"] as const).map((key) => (
          <g key={key} className={"band-" + key}>
            <polyline
              points={line(key)}
              fill="none"
              stroke="currentColor"
              strokeWidth="2.3"
              strokeDasharray={
                key === "resistance"
                  ? "8 4"
                  : key === "support"
                    ? "3 3"
                    : undefined
              }
            />
            {window.slice(-1).map((p) => (
              <circle
                key={p.opened}
                cx={x(window.length - 1)}
                cy={y(p[key])}
                r="3.5"
                fill="currentColor"
              />
            ))}
          </g>
        ))}
      </svg>
    </div>
  );
}

function Relation({ report, p }: { report: RollingReport; p: Point }) {
  const [cov, setCov] = useState(false);
  const symbols = [report.symbol, ...report.peers];
  const values = cov ? p.cov_bps2 : p.correlation;
  return (
    <article className="signal-panel">
      <h2>How the three stocks moved</h2>
      <div
        className="switch-views"
        role="group"
        aria-label="Relationship measure"
      >
        <button
          aria-pressed={!cov}
          onClick={() => {
            setCov(false);
          }}
        >
          Correlation
        </button>
        <button
          aria-pressed={cov}
          onClick={() => {
            setCov(true);
          }}
        >
          Covariance
        </button>
      </div>
      <p className="subline">
        {String(p.pairs)} earlier five-minute returns ·{" "}
        {cov ? "Squared basis points" : "−1 opposite to +1 together"}
      </p>
      <table className="relation">
        <thead>
          <tr>
            <th scope="col">Pair</th>
            {symbols.map((sym) => (
              <th key={sym} scope="col">
                {sym}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((line, i) => (
            <tr key={symbols[i]}>
              <th scope="row">{symbols[i]}</th>
              {line.map((v, j) => {
                const weight = Math.round(
                  4 * Math.abs(p.correlation[i]?.[j] ?? 0),
                );
                return (
                  <td
                    key={symbols[j]}
                    className={
                      i === j
                        ? "matrix-diagonal"
                        : (v < 0 ? "inverse-" : "together-") + String(weight)
                    }
                  >
                    {v.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="subline">
        We estimate how much of {report.symbol}’s last move followed the other
        two stocks. A flat series counts as zero correlation.
      </p>
      <div className="peer-equation">
        <span>
          Last move <b>{p.trailing_bps[0]?.toFixed(2)} bp</b>
        </span>
        <span>
          From peers <b>{p.peer_move_bps.toFixed(2)} bp</b>
        </span>
        <span>
          Residual{" "}
          <b>{((p.trailing_bps[0] ?? 0) - p.peer_move_bps).toFixed(2)} bp</b>
        </span>
      </div>
      <details>
        <summary>How we estimate the shared move</summary>
        <p>Multiply each earlier return by its fitted weight.</p>
        <p>
          {report.peers
            .map(
              (sym, i) =>
                sym +
                " " +
                (p.trailing_bps[i + 1] ?? 0).toFixed(3) +
                " × " +
                (p.peer_weights[i] ?? 0).toFixed(3),
            )
            .join(" + ")}{" "}
          ≈ {p.peer_move_bps.toFixed(3)} bp.
        </p>
        <p>
          We shrink off-diagonal covariances by 10% before solving for the
          weights. The table shows the original sample estimates. A shared past
          move can be a poor forecast.
        </p>
      </details>
    </article>
  );
}

export function Signals({
  report,
  end,
}: {
  report: RollingReport;
  end: number;
}) {
  const revealed = report.points.filter((p) => p.opened <= end);
  const p = revealed.at(-1);
  if (!p) return <p>Waiting for the first complete window.</p>;
  const first = report.dates.find((day) => day.last >= end)?.first ?? 0;
  const window = revealed.filter((pt) => pt.opened >= first).slice(-24);
  const settled = revealed.filter((pt) => pt.opened + 5 <= end);
  const current = p.opened + 5 <= end;
  return (
    <div className="signal-panels">
      <article className="signal-panel">
        <h2>Five-minute price range</h2>
        <p className="subline">
          Support vector regression · {report.symbol} ·{" "}
          {eastern(report.times[p.opened])}
        </p>
        <div className="band-key">
          <span className="band-support">
            ··· Support <b>{price(p.support)}</b>
          </span>
          <span>
            Last close <b>{price(p.reference)}</b>
          </span>
          <span className="band-resistance">
            - - Resistance <b>{price(p.resistance)}</b>
          </span>
        </div>
        <BandChart report={report} window={window} end={end} />
        <p className="subline">
          Each vertical mark shows the next five minutes. Orange marks cross a
          band.{" "}
          {current
            ? "Last range " + price(p.low) + " to " + price(p.high) + "."
            : "Current range pending."}
        </p>
        <div
          className="ml-scroll"
          role="region"
          aria-label="Price range results"
          tabIndex={0}
        >
          <table
            className="breach-rates"
            aria-label="Breach counts at settled forecasts"
          >
            <thead>
              <tr>
                <th>Range</th>
                <th>Below</th>
                <th>Above</th>
                <th>Either</th>
                <th>Width</th>
              </tr>
            </thead>
            <tbody>
              {(["SVR", "Prior 20 min", "Last close"] as const).map(
                (method) => {
                  const m = bandStats(settled, method);
                  return (
                    <tr key={method}>
                      <th scope="row">{method}</th>
                      <td>{m.below}</td>
                      <td>{m.above}</td>
                      <td>
                        {settled.length
                          ? ((100 * m.either) / settled.length).toFixed(1) + "%"
                          : "Pending"}
                      </td>
                      <td>
                        {m.width === null
                          ? "Pending"
                          : m.width.toFixed(1) + " bp"}
                      </td>
                    </tr>
                  );
                },
              )}
            </tbody>
          </table>
        </div>
        <p className="subline">
          {settled.length} settled forecasts. Width is the average in basis
          points. The last-close check keeps each SVR width and centers it on
          the last known price. A band offers no guarantee of a bounce.
        </p>
      </article>
      <Relation report={report} p={p} />
    </div>
  );
}
