import { useEffect, useRef, useState } from "react";
import { ApiError, type ResearchClient, type RollingReport } from "./api";
import { eastern, REFRESH_MS, change } from "./performance";
import { ModelResults, basis, money } from "./ModelResults";
import { Signals } from "./Signals";
import { compareAt, names, type Horizon, mean } from "./rollingData";
import "./rolling.css";

interface Props {
  client: ResearchClient;
  selected: string;
  select: (symbol: string) => void;
  symbols: readonly string[];
  artifact: string;
}

function Details({ data, index }: { data: RollingReport; index: number }) {
  const point = data.points[index];
  if (!point) return null;
  const block = data.blocks.findLast((b) => b.first <= index);
  const far = data.longer.points.find((p) => p.opened === point.opened);
  const stamp = data.times[point.opened];
  const refit = data.longer.blocks.findLast((b) => b.at <= (stamp ?? ""));
  return (
    <details className="signal-panel audit-fit">
      <summary>Inspect the forecast at {eastern(stamp)}</summary>
      <p>
        The last completed minute leaves one minute for processing. We refit
        every two hours using only outcomes that finished before the fit. A
        basis point is 0.01%.
      </p>
      {block && (
        <p>
          Five-minute fit at {eastern(block.at)} · {block.training_points}{" "}
          examples through {eastern(block.trained_through)} ·{" "}
          {block.support_vectors} support vectors. The last 48 earlier examples
          calibrate the SVR bands.
        </p>
      )}
      {block && (
        <p>
          {block.constant_target
            ? "All training returns matched. The regression forecast is constant."
            : "Neural loss, first to final epoch (32 total) · stock " +
              block.neural_loss[0].toFixed(3) +
              " → " +
              block.neural_loss[1].toFixed(3) +
              " · peers " +
              block.neural_loss[2].toFixed(3) +
              " → " +
              block.neural_loss[3].toFixed(3) +
              ". Last Q update · stock " +
              basis(block.q_change_bps[0]) +
              " · peers " +
              basis(block.q_change_bps[1]) +
              "."}
        </p>
      )}
      <div
        className="ml-scroll"
        role="region"
        aria-label="Forecast detail"
        tabIndex={0}
      >
        <table aria-label="Predictions and intended positions">
          <thead>
            <tr>
              <th>Five-minute policy</th>
              <th>Inputs</th>
              <th>Forecast</th>
              <th>Target</th>
            </tr>
          </thead>
          <tbody>
            {data.experiments.map((e) => (
              <tr key={e.model + e.features}>
                <th scope="row">{names[e.model]}</th>
                <td>{e.features === "peers" ? "With peers" : "Stock only"}</td>
                <td>{basis(e.forecasts_bps?.[index] ?? null)}</td>
                <td>{e.long_targets[index] ? "1 share" : "Cash"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {far && refit ? (
        <>
          <p>
            30-minute fit at {eastern(refit.at)} · {refit.training_points}{" "}
            examples through {eastern(refit.trained_through)}. Each model gets
            one third of the vote.
          </p>
          <div
            className="ml-scroll"
            role="region"
            aria-label="Component estimates"
            tabIndex={0}
          >
            <table aria-label="Ensemble components">
              <thead>
                <tr>
                  <th>Inputs</th>
                  <th>Ridge</th>
                  <th>Forest</th>
                  <th>Boosting</th>
                  <th>Average</th>
                </tr>
              </thead>
              <tbody>
                {(["own", "peers"] as const).map((key) => (
                  <tr key={key}>
                    <th scope="row">
                      {key === "own" ? "Stock only" : "With peers"}
                    </th>
                    {far[key].map((v, i) => (
                      <td key={i}>{basis(v)}</td>
                    ))}
                    <td>{basis(mean(far[key]))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p>Too close to the bell for a new 30-minute forecast.</p>
      )}
      <p>
        Seed {data.seed} · {data.backends.join(" · ")} · Source{" "}
        {data.build.slice(0, 12)} · Study {data.artifact.slice(0, 12)}
      </p>
    </details>
  );
}

function Playback({ data }: { data: RollingReport }) {
  const last = data.points.length;
  const [index, setIndex] = useState(last);
  const [playing, play] = useState(false);
  const [horizon, setHorizon] = useState<Horizon>(5);
  const active = playing && index < last;
  useEffect(() => {
    if (!active) return;
    const handle = setInterval(() => {
      setIndex((i) => Math.min(i + 1, last));
    }, REFRESH_MS);
    return () => {
      clearInterval(handle);
    };
  }, [active, last]);
  const select = (next: number) => {
    play(false);
    setIndex(next);
  };
  const end = data.points[index]?.opened ?? data.prices.length - 1;
  const stats = compareAt(data, end, horizon);
  const leader = stats.rows.find((r) => r.active);
  const settled = stats.rows
    .filter((r) => r.mae !== null)
    .sort((a, b) => (a.mae ?? 0) - (b.mae ?? 0));
  const best = settled[0];
  const seen = data.blocks.filter((b) => b.first <= index);
  const point = Math.min(index, last - 1);
  const current = seen.at(-1);
  return (
    <>
      <div className="signal-title">
        <div>
          <h2>
            {data.symbol} vs. {data.peers.join(" and ")}
          </h2>
          <p className="subline">
            {data.dates[0]?.day} to {data.dates.at(-1)?.day} ·{" "}
            {data.dates.length} sessions · One decision every five minutes
          </p>
        </div>
        <div
          className="switch-views"
          role="group"
          aria-label="Forecast horizon"
        >
          <button
            aria-pressed={horizon === 5}
            onClick={() => {
              setHorizon(5);
            }}
          >
            5 min · Models
          </button>
          <button
            aria-pressed={horizon === 30}
            onClick={() => {
              setHorizon(30);
            }}
          >
            30 min · Ensemble
          </button>
        </div>
      </div>
      {data.unavailable.length > 0 && (
        <p className="subline">
          Optional models unavailable in this worker ·{" "}
          {data.unavailable.map((key) => names[key]).join(", ")}
        </p>
      )}
      <div className="replay-dial">
        <div>
          <strong>{eastern(data.times[end])}</strong>
          <span>
            Refit {seen.length} of {data.blocks.length} · {eastern(current?.at)}
          </span>
        </div>
        <input
          type="range"
          aria-label="Forecast replay"
          aria-valuetext={eastern(data.times[end])}
          min={0}
          max={last}
          step={1}
          value={index}
          onChange={(e) => {
            select(Number(e.target.value));
          }}
        />
        <div className="replay-controls">
          <button
            disabled={index === 0}
            onClick={() => {
              select(index - 1);
            }}
            aria-label="Previous forecast"
          >
            ←
          </button>
          <button
            onClick={() => {
              if (index === last) setIndex(0);
              play(!active);
            }}
          >
            {active ? "Pause" : index === last ? "Replay" : "Play"}
          </button>
          <button
            disabled={index === last}
            onClick={() => {
              select(index + 1);
            }}
            aria-label="Next forecast"
          >
            →
          </button>
          <button
            disabled={index === last}
            onClick={() => {
              select(last);
            }}
          >
            End
          </button>
        </div>
      </div>
      <p className="subline">
        Replay advances one forecast every five seconds. The last step shows the
        final minute. Models refit every two trading hours.
      </p>
      <div className="scoreline">
        <div>
          <span>Settled · {horizon} min</span>
          <b>{stats.count}</b>
          <small>Over {data.symbol}’s test dates</small>
        </div>
        <div>
          <span>No-change error</span>
          <b>{basis(stats.naive)}</b>
          <small>Predict a flat price</small>
        </div>
        <div>
          <span>Lowest model error</span>
          <b>{basis(best?.mae ?? null)}</b>
          <small>
            {best
              ? names[best.name] +
                (best.features === "peers" ? " + peers" : " · stock only")
              : "Waiting on outcomes"}
          </small>
        </div>
        <div>
          <span>Top active P&amp;L</span>
          <b className={change(leader?.total ?? null)}>
            {leader ? money(leader.total) : "No trades"}
          </b>
          <small>
            {leader
              ? names[leader.name] +
                (leader.features === "peers" ? " + peers" : " · stock only")
              : "No exposure so far"}
          </small>
        </div>
      </div>
      {horizon === 5 ? (
        <p>
          Compare each model using {data.symbol} alone and with its two peers.
          The neural net has three hidden layers. Q-learning chooses cash or one
          share after switching costs.
        </p>
      ) : (
        <p>
          Ridge, random forest and histogram boosting forecast the next 30
          minutes. Both rules enter above {basis(data.hurdle_bps)}. One
          reapplies that hurdle. The other holds while the forecast stays
          positive. Positions expire after 30 minutes.
        </p>
      )}
      <Signals report={data} end={end} />
      <ModelResults data={data} stats={stats} end={end} key={horizon} />
      <Details data={data} index={point} />
      <p className="subline">
        Historical minute opens approximate fills. Spreads, partial fills and
        available liquidity may differ. Repeated dates, few sessions and
        overlapping 30-minute forecasts limit what these results can tell us.
      </p>
    </>
  );
}

export function RollingStudy({
  client,
  selected,
  select,
  symbols,
  artifact,
}: Props) {
  const [data, setData] = useState<RollingReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(
    () => () => {
      controller.current?.abort();
    },
    [],
  );
  async function run() {
    const attempt = new AbortController();
    controller.current = attempt;
    setBusy(true);
    setData(null);
    setFailure("");
    try {
      const report = await client.rolling(
        { symbol: selected, artifact },
        attempt.signal,
      );
      if (!attempt.signal.aborted) setData(report);
    } catch (exc) {
      if (!attempt.signal.aborted)
        setFailure(
          exc instanceof ApiError
            ? exc.message
            : "Unable to complete the study. Check the offline worker.",
        );
    } finally {
      if (!attempt.signal.aborted) setBusy(false);
    }
  }
  return (
    <section className="rolling" aria-label="Rolling forecast experiment">
      <div className="signal-toolbar">
        <div role="group" aria-label="Forecast ticker" className="switch-views">
          {symbols.map((s) => (
            <button
              key={s}
              aria-pressed={s === selected}
              disabled={busy}
              onClick={() => {
                select(s);
              }}
            >
              {s}
            </button>
          ))}
        </div>
        <button
          className="primary"
          disabled={busy}
          onClick={() => {
            void run();
          }}
        >
          {busy ? "Fitting models…" : data ? "Run again" : "Run rolling study"}
        </button>
      </div>
      {failure && <p role="alert">{failure}</p>}
      {busy && (
        <p role="status">
          Checking the price history and fitting the models in time order. No
          orders are sent.
        </p>
      )}
      {data ? (
        <Playback data={data} />
      ) : (
        !busy && (
          <article className="signal-panel intro-forecast">
            <p className="eyebrow">OFFLINE · PAIRED COMPARISON</p>
            <h2>Do the other two stocks help predict {selected}?</h2>
            <p>
              Use {selected} alone and then add{" "}
              {symbols.filter((s) => s !== selected).join(" and ")}. Compare
              forecast errors and see what each strategy keeps after costs.
            </p>
            <div className="signal-facts">
              <span>
                Five-minute forecasts<b>Neural net and boosted trees</b>
              </span>
              <span>
                Thirty-minute forecasts<b>Three-model ensemble</b>
              </span>
              <span>
                Decision policy<b>Q-learning</b>
              </span>
              <span>
                Support and resistance<b>Support vector regression</b>
              </span>
            </div>
            <p className="subline">
              Each run checks saved prices and retrains every two trading hours.
              Optional XGBoost and CatBoost fits depend on the installed worker.
            </p>
          </article>
        )
      )}
    </section>
  );
}
