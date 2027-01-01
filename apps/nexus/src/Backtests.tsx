import { useEffect, useMemo, useState } from "react";
import { ApiError, type ResearchClient, type Tape } from "./api";
import { dollars } from "./IntradayView";
import {
  REFRESH_MS,
  change,
  eastern,
  elapsed,
  events,
  leaderboard,
  line,
  modelLabel,
  type Model,
  type Ranking,
} from "./performance";
import { Returns, Target, percent } from "./Returns";
import "./performance.css";

interface Props {
  client: ResearchClient;
  artifact: string;
  symbols: readonly string[];
  selected: string;
  select: (symbol: string) => void;
}
function Equity({ data, index }: { data: Tape; index: number }) {
  const roll = data.runs.map((row) => row.values.slice(0, index + 1));
  const high = Math.max(0.01, ...roll.map((series) => Math.max(...series)));
  const low = Math.min(-0.01, ...roll.map((series) => Math.min(...series)));
  const zero = 8 + (high * 194) / (high - low);
  return (
    <figure className="returns">
      <figcaption>
        Cumulative P&amp;L <span>USD · includes open positions</span>
      </figcaption>
      <div className="balance-chart">
        <div className="balance-scale">
          <span>{dollars(high)}</span>
          <span>{dollars((high + low) / 2)}</span>
          <span>{dollars(low)}</span>
        </div>
        <svg
          role="img"
          aria-label="P&L for each model over the minutes shown. Exact latest balances are listed in the leaderboard."
          viewBox="0 0 1000 210"
          preserveAspectRatio="none"
        >
          {[8, 105, 202].map((y) => (
            <line key={y} x1="0" x2="1000" y1={y} y2={y} className="gridline" />
          ))}
          <line x1="0" x2="1000" y1={zero} y2={zero} className="zero-line" />
          {data.runs.map((r) => (
            <polyline
              key={r.model}
              className={r.model}
              points={line(r.values, index, low, high)}
            />
          ))}
        </svg>
      </div>
      <div className="axis-caption">
        <span>{eastern(data.times[0])}</span>
        <span>{eastern(data.times[index])}</span>
      </div>
      <div className="line-key">
        {data.runs.map((r) => (
          <span key={r.model}>
            <i className={r.model} />
            {modelLabel[r.model]}
          </span>
        ))}
      </div>
    </figure>
  );
}

function RankingTable({
  starting,
  rows,
  selected,
  onSelect,
}: {
  rows: Ranking;
  starting: number;
  selected: Model;
  onSelect: (m: Model) => void;
}) {
  const lead = rows.find((row) => row.rank === 1);
  return (
    <section className="panel model-rank">
      <p className="eyebrow">SAME DATES · EQUAL LIMITS</p>
      <h2>Model leaderboard</h2>
      <p>
        {!lead
          ? "No model has opened a trade."
          : lead.total > 0
            ? "Ranked by P&L after costs. Cash earns $0."
            : lead.total === 0
              ? "The best active result is flat."
              : "Cash is ahead of every active model."}
      </p>
      <div className="rank-list">
        {rows.map((row) => (
          <button
            key={row.run.model}
            aria-pressed={row.run.model === selected}
            onClick={() => {
              onSelect(row.run.model);
            }}
          >
            <span className="rank-number">{row.rank ?? "–"}</span>
            <span>
              {modelLabel[row.run.model]}
              <small>
                {row.active
                  ? String(row.closed.length) +
                    " closed" +
                    (row.open ? " · 1 open" : "")
                  : "No trades"}
              </small>
            </span>
            <span className="rank-return">
              <strong className={change(row.total)}>
                {dollars(row.total)}
              </strong>
              <small>{percent((100 * row.total) / starting)}</small>
            </span>
          </button>
        ))}
      </div>
      <p>
        Choose a model to see its trades. Returns include unused cash. Inactive
        models stay unranked.
      </p>
    </section>
  );
}

function DealHistory({ data, row }: { data: Tape; row: Ranking[number] }) {
  const [page, setPage] = useState(0);
  const last = Math.max(0, Math.ceil(row.closed.length / 8) - 1);
  const current = Math.min(last, page);
  const shown = row.closed
    .slice()
    .reverse()
    .slice(current * 8, current * 8 + 8);
  return (
    <section className="panel transaction-history">
      <div className="lab-row">
        <h2>Closed trades · {modelLabel[row.run.model]}</h2>
        {row.closed.length > 8 && (
          <div className="pager">
            <button
              disabled={current === 0}
              onClick={() => {
                setPage(current - 1);
              }}
            >
              Newer
            </button>
            {current + 1} / {last + 1}
            <button
              disabled={current === last}
              onClick={() => {
                setPage(current + 1);
              }}
            >
              Older
            </button>
          </div>
        )}
      </div>
      {shown.length === 0 ? (
        <p>
          {row.open
            ? "One position is still open."
            : "No completed trades in this interval."}
        </p>
      ) : (
        <div
          className="table-scroll"
          role="region"
          tabIndex={0}
          aria-label="Backtest trade history"
        >
          <table>
            <thead>
              <tr>
                <th>Entry</th>
                <th>Exit</th>
                <th>Buy</th>
                <th>Sell</th>
                <th>Costs</th>
                <th>Trade P&amp;L</th>
                <th>Cumulative</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((d) => (
                <tr key={d.opened}>
                  <td>{eastern(data.times[d.opened])}</td>
                  <td>{eastern(data.times[d.closed])}</td>
                  <td>{dollars(Number(data.prices[d.opened]))}</td>
                  <td>{dollars(Number(data.prices[d.closed]))}</td>
                  <td>{dollars(d.fee)}</td>
                  <td className={change(d.net)}>{dollars(d.net)}</td>
                  <td className={change(d.cumulative)}>
                    {dollars(d.cumulative)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p>
        One row per round trip. Cumulative here includes closed trades only.
        Totals use the original prices before rounding.
      </p>
    </section>
  );
}

function Playback({ data }: { data: Tape }) {
  const last = data.times.length - 1;
  const [cursor, setCursor] = useState(last);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [chosen, setChosen] = useState<Model>("momentum");
  const ticks = useMemo(() => events(data, chosen), [data, chosen]);
  const index = Math.min(cursor, last);
  const running = playing && index < last;
  const rows = useMemo(() => leaderboard(data, index), [data, index]);
  const focus = rows.find((r) => r.run.model === chosen);
  const next = ticks.find((t) => t > index);
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      if (!document.hidden) setCursor((i) => Math.min(i + speed, last));
    }, REFRESH_MS);
    return () => {
      window.clearInterval(id);
    };
  }, [running, last, speed]);
  if (!focus) return null;
  const price = Number(data.prices[index]);
  const open = focus.open;
  const run = focus.run;
  const atEnd = index === last;
  return (
    <>
      <div className="lab-row time-head">
        <div>
          <p className="eyebrow">
            HISTORICAL REPLAY · {data.sessions} SESSIONS
          </p>
          <strong>{eastern(data.times[index])}</strong>
        </div>
        <div className="clock-face">
          <span>Elapsed market time</span>
          <strong>{elapsed(index * 60)}</strong>
        </div>
        <div className="replay-actions">
          <button
            className="primary"
            onClick={() => {
              if (atEnd) setCursor(0);
              setPlaying(!running);
            }}
          >
            {running ? "Pause" : atEnd ? "Start replay" : "Resume"}
          </button>
          <button
            title={"Jump between fills for " + modelLabel[chosen]}
            disabled={!ticks.length}
            onClick={() => {
              setPlaying(false);
              setCursor(next ?? ticks[0] ?? 0);
            }}
          >
            {next === undefined ? "First trade" : "Next fill"}
          </button>
          <button
            disabled={atEnd}
            onClick={() => {
              setCursor(last);
              setPlaying(false);
            }}
          >
            Final results
          </button>
        </div>
      </div>
      <div className="scrub">
        <input
          aria-label="Replay market minute"
          type="range"
          min={0}
          max={last}
          value={index}
          aria-valuetext={eastern(data.times[index])}
          onChange={(event) => {
            setPlaying(false);
            setCursor(Number(event.target.value));
          }}
        />
        <label>
          Every 5 seconds
          <select
            aria-label="Replay speed"
            value={speed}
            onChange={(e) => {
              setSpeed(Number(e.target.value));
            }}
          >
            {[1, 5, 15, 60].map((n) => (
              <option key={n} value={n}>
                {n} market {n === 1 ? "minute" : "minutes"}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="performance-grid">
        <section className="panel main-curve">
          <div className="lab-row">
            <h2>
              {data.symbol} · {modelLabel[chosen]}
            </h2>
            <strong className={change(focus.total)}>
              {dollars(focus.total)} net
            </strong>
          </div>
          <dl className="compact-stats">
            <div>
              <dt>Shares held</dt>
              <dd>{focus.shares}</dd>
            </div>
            <div>
              <dt>Market value</dt>
              <dd>{dollars(focus.shares * price)}</dd>
            </div>
            <div>
              <dt>Realized</dt>
              <dd className={change(focus.realized)}>
                {dollars(focus.realized)}
              </dd>
            </div>
            <div>
              <dt>Unrealized</dt>
              <dd className={change(focus.unrealized)}>
                {dollars(focus.unrealized)}
              </dd>
            </div>
          </dl>
          <p>
            {open ? (
              <>
                {data.symbol} entered at{" "}
                {dollars(Number(data.prices[open.opened]))} · Held{" "}
                {elapsed((index - open.opened) * 60)}
              </>
            ) : (
              "Flat"
            )}{" "}
            · Mark {dollars(price)} · Costs {dollars(focus.fees)}
          </p>
          <Target data={data} focus={focus} index={index} />
          <Equity data={data} index={index} />
        </section>
        <RankingTable
          starting={data.starting_equity}
          rows={rows}
          selected={chosen}
          onSelect={setChosen}
        />
      </div>
      {atEnd && (
        <section className="summary-note">
          <strong>
            {modelLabel[chosen]} · {run.decisions.toLocaleString("en-US")}{" "}
            decisions
          </strong>
          <p>
            {run.size_blocks} size blocks · {run.budget_blocks} order budget
            blocks · Worst drawdown {dollars(run.drawdown)}
            {data.passive_net !== null && (
              <>
                {" "}
                · Passive one-share reference {dollars(data.passive_net)}{" "}
                without the size cap
              </>
            )}
          </p>
          {chosen === "ridge" && !run.deals.length && (
            <p>
              Ridge uses a five-minute forecast. Entry requires a prediction
              above {data.hurdle_bps.toFixed(2)} basis points and room under the
              same order limits.
            </p>
          )}
        </section>
      )}
      {atEnd && <Returns data={data} focus={focus} rows={rows} />}
      <DealHistory key={chosen} row={focus} data={data} />
      <details className="method-note">
        <summary>Timing, prices and limits</summary>
        <p>
          We replay regular-session minute opens and skip overnight hours. Each
          model has its own budget. A position uses {data.quantity} share(s) and
          pays {data.fee_bps} basis points on each purchase and sale. Open
          values include the entry cost. The exit cost appears when the sale
          fills.
        </p>
        <p>
          The rules use a {data.window}-minute window. Ridge trains on earlier
          sessions and holds for five minutes. All five leave a minute for
          processing. A historical open is an assumed price. These results
          cannot establish real fills or profitability.
        </p>
        <p>
          Study {data.artifact.slice(0, 12)} · Ridge{" "}
          {data.model_identity.slice(0, 12)}
        </p>
      </details>
    </>
  );
}

export function Backtests({
  client,
  artifact,
  symbols,
  selected,
  select,
}: Props) {
  const [version, setVersion] = useState(0);
  const [result, setResult] = useState<Tape | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void client
      .backtest({ symbol: selected, artifact }, signal)
      .then((t) => {
        if (!signal.aborted) setResult(t);
      })
      .catch((e: unknown) => {
        if (!signal.aborted)
          setError(
            e instanceof ApiError
              ? e.message
              : "The backtest failed. Check the saved inputs.",
          );
      });
    return () => {
      controller.abort();
    };
  }, [client, artifact, selected, version]);
  return (
    <div className="performance">
      <div className="lab-row selection">
        <div className="sources">
          {symbols.map((s) => (
            <button
              key={s}
              aria-pressed={selected === s}
              onClick={() => {
                select(s);
              }}
            >
              {s}
            </button>
          ))}
        </div>
        <span>5 models · Identical costs · 2% and 5% daily goals</span>
        <button
          className="primary"
          disabled={!result && !error}
          onClick={() => {
            setResult(null);
            setError("");
            setVersion((v) => v + 1);
          }}
        >
          Run backtest
        </button>
      </div>
      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : result?.symbol === selected && result.artifact === artifact ? (
        <Playback data={result} />
      ) : (
        <p role="status">
          Checking source files and replaying the five models…
        </p>
      )}
    </div>
  );
}
