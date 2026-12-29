import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  type PaceHistory,
  type PolicyHistory,
  type PolicyReport,
  type ResearchClient,
} from "./api";
import { PaceView } from "./PaceView";
import { PolicyComparison } from "./PolicyComparison";
import { PolicyForecasts } from "./PolicyForecasts";
import { OpeningLedger, SavedPeriods, TechnicalStudy } from "./PolicyStudy";
import { TechnicalLedger } from "./TechnicalSignals";
import "./policies.css";

const tabs = ["Stock selection", "Entry timing", "Forecast quality"] as const;
type View = (typeof tabs)[number] | "Opening trades" | "Technical signals";
type Run =
  | { phase: "idle" | "pending" | "loading" }
  | { phase: "saved"; data: PolicyHistory }
  | { phase: "pace"; data: PaceHistory; single: boolean }
  | { phase: "failed"; error: string; timing: boolean }
  | { phase: "complete"; data: PolicyReport };

function Introduction() {
  return (
    <div className="policy-intro">
      <p>
        Test a 2% daily target on a fixed set of stocks and dates. Each strategy
        starts with the same amount. Days in cash count too.
      </p>
      <dl className="desk-totals">
        <div>
          <dt>Starting cash</dt>
          <dd>$500</dd>
        </div>
        <div>
          <dt>Daily target</dt>
          <dd>$10 net</dd>
        </div>
        <div>
          <dt>Order size</dt>
          <dd>1 share</dd>
        </div>
        <div>
          <dt>Fee per side</dt>
          <dd>0.10%</dd>
        </div>
      </dl>
      <div className="policy-questions">
        <div>
          <h3>01 · Stock selection</h3>
          <p>
            Compare boosted and bagged trees with momentum, a passive hold and
            cash. Inspect every purchase, missed trade and idle day.
          </p>
        </div>
        <div>
          <h3>02 · Entry timing</h3>
          <p>
            Give Q-learning and proximal policy optimization (PPO) the same
            purchases. Does waiting up to five minutes lower the cost?
          </p>
        </div>
        <div>
          <h3>03 · Forecast quality</h3>
          <p>
            Check errors and rankings on later dates. With timestamped news,
            separate the effect of story counts from sentiment.
          </p>
        </div>
      </div>
      <p className="policy-note">
        Start the local service with a frozen study, for example{" "}
        <code>signal-foundry --policy-plan study.json serve --nexus</code>. The
        browser sends no file path or trading instructions.
      </p>
    </div>
  );
}

function Assumptions({ data }: { data: PolicyReport }) {
  return (
    <details className="policy-assumptions">
      <summary>Study rules, data quality and source identifiers</summary>
      {(data.technical ?? data.opening) && (
        <p>
          The schedule below covers stock selection and entry timing. The{" "}
          {data.technical ? "Technical signals" : "Opening trades"} view uses
          its own one-trade schedule.
        </p>
      )}
      <p>
        Frozen stock order · {data.symbols.join(", ")}. Missing minutes across
        all stocks and dates · {data.missing_minutes}. The worker uses the prior
        20 completed minutes, allows one minute to process them and schedules
        nine arrivals from 09:51 to 15:11 Eastern, 40 minutes apart.
      </p>
      <p>
        The last observed close must be at most $90 for selection. A forecast
        must clear about 30.02 bp to qualify. Tree models rank the expected
        dollar gain above that threshold. Momentum uses the prior 20-minute
        move. Passive hold uses the first stock from 09:51 to 15:41 each day.
      </p>
      <p>
        Robust boosting limits outliers using earlier examples. Bagged boosting
        averages four fits that resample whole dates. The Q-learning and
        proximal policy optimization (PPO) variants keep the bagged picks and
        choose a wait of zero to five minutes. The entry timing test uses a
        separate fixed list of purchases.
      </p>
      <p>
        One share at a time. The scheduled exit stays 30 minutes after arrival
        even if entry is delayed, except for the passive hold. Each side costs{" "}
        {data.fee_bps} bp. A missing price, an order over $100 or a $25 loss
        limit breach interrupts that method. An interrupted method receives no
        rank.
      </p>
      <dl>
        <dt>Study plan</dt>
        <dd>{data.plan_digest}</dd>
        <dt>Application build</dt>
        <dd>{data.build}</dd>
        <dt>Worker source and lock</dt>
        <dd>{data.worker.package}</dd>
        <dt>Runtime</dt>
        <dd>
          Python {data.worker.python} · NumPy {data.worker.numpy} · scikit-learn{" "}
          {data.worker.sklearn}
          {data.worker.xgboost && " · XGBoost " + data.worker.xgboost}
        </dd>
        <dt>Protocol and seed</dt>
        <dd>
          {data.version} · {data.seed}
        </dd>
      </dl>
    </details>
  );
}

function Results({ data }: { data: PolicyReport }) {
  const [view, select] = useState<View>("Stock selection");
  const views: readonly View[] = data.opening
    ? [...tabs, "Opening trades"]
    : data.technical
      ? [...tabs, "Technical signals"]
      : tabs;
  return (
    <>
      <div className="segments" role="group" aria-label="Comparison">
        {views.map((label) => (
          <button
            key={label}
            aria-pressed={view === label}
            onClick={() => {
              select(label);
            }}
          >
            {label}
          </button>
        ))}
      </div>
      {view === "Technical signals" ? (
        <>
          <TechnicalLedger data={data} />
          <TechnicalStudy blocks={[data]} saved={false} />
        </>
      ) : view === "Opening trades" ? (
        <OpeningLedger data={data} />
      ) : view === "Forecast quality" ? (
        <PolicyForecasts data={data} />
      ) : (
        <PolicyComparison
          key={view}
          data={data}
          timing={view === "Entry timing"}
        />
      )}
      <Assumptions data={data} />
    </>
  );
}

function failureMessage(cause: unknown) {
  if (!(cause instanceof ApiError))
    return "The comparison failed. Check the local study and try again.";
  // This synchronous comparison never appears in the daily research queue.
  if (cause.code === "deadline")
    return "The comparison timed out. The worker may still be running. Wait for it to finish before retrying.";
  return cause.message;
}

/** Runs are deliberate. A failed or interrupted attempt never shows a stale ranking. */
export function PolicyLab({ client }: { client: ResearchClient }) {
  const [run, setRun] = useState<Run>({ phase: "idle" });
  const [block, inspect] = useState<PolicyReport | null>(null);
  const top = useRef<HTMLHeadingElement>(null);
  function switchBlock(r: PolicyReport | null) {
    inspect(r);
    top.current?.focus();
    top.current?.scrollIntoView({ block: "start" });
  }
  const current = useRef<AbortController | null>(null);
  useEffect(
    () => () => {
      current.current?.abort();
    },
    [],
  );
  async function start(action: "run" | "saved" | "pace" | "refit" = "run") {
    inspect(null);
    const attempt = new AbortController();
    current.current = attempt;
    setRun({
      phase: action === "saved" || action === "pace" ? "loading" : "pending",
    });
    try {
      if (action === "pace" || action === "refit") {
        const single = action === "refit";
        const data = await client.pace(attempt.signal, single);
        if (!attempt.signal.aborted) setRun({ phase: "pace", data, single });
        return;
      }
      if (action === "saved") {
        const history = await client.policyHistory(attempt.signal);
        if (!attempt.signal.aborted) setRun({ phase: "saved", data: history });
        return;
      }
      const data = await client.policies(attempt.signal);
      if (!attempt.signal.aborted) setRun({ phase: "complete", data });
    } catch (cause) {
      if (!attempt.signal.aborted)
        setRun({
          phase: "failed",
          error: failureMessage(cause),
          timing: action === "pace" || action === "refit",
        });
    }
  }
  const pace = run.phase === "pace" ? run : null;
  const history = run.phase === "saved" ? run.data : null;
  const data = run.phase === "complete" ? run.data : block;
  const busy = run.phase === "pending" || run.phase === "loading";
  return (
    <section className="policies" aria-label="Offline policy comparison">
      {(pace ?? history ?? data) && (
        <button
          className="back"
          onClick={() => {
            switchBlock(null);
            setRun({ phase: "idle" });
          }}
        >
          ← Study overview
        </button>
      )}
      <div className={data || history || pace ? "policy-caption" : "panel"}>
        <div className="lab-row">
          <div>
            <h2 ref={top} tabIndex={-1}>
              {pace
                ? pace.data.blocks[0]?.source === "fixture"
                  ? "Synthetic timing study"
                  : "Historical timing simulation"
                : history && !block
                  ? history.windows[0]?.purpose === "example"
                    ? "Saved synthetic studies"
                    : "Saved historical simulations"
                  : data
                    ? data.source === "fixture"
                      ? "Synthetic sample"
                      : "Historical simulation"
                    : "Can $500 earn $10 a day after costs?"}
            </h2>
            {data && (
              <p role="status">
                {data.days[0]}
                {data.days.length > 1 &&
                  " to " + String(data.days.at(-1))} · {data.symbols.length}{" "}
                stocks ·{" "}
                {data.backend === "xgboost" ? "XGBoost" : "Histogram boosting"}{" "}
                · {data.refits.length} fits
              </p>
            )}
          </div>
          <div className="study-controls">
            <button
              disabled={busy}
              aria-pressed={Boolean(history && !block)}
              onClick={() => {
                if (history) switchBlock(null);
                else void start("saved");
              }}
            >
              {block ? "Back to periods" : "All test periods"}
            </button>
            <button
              disabled={busy}
              aria-pressed={Boolean(pace && !pace.single)}
              onClick={() => {
                void start("pace");
              }}
            >
              Frequency &amp; FFT
            </button>
            <button
              className="primary"
              disabled={busy}
              onClick={() => {
                void start(pace ? "refit" : "run");
              }}
            >
              {run.phase === "pending"
                ? "Comparing…"
                : pace
                  ? "Refit timing block"
                  : history
                    ? "Refit startup panel"
                    : data
                      ? "Run again"
                      : "Run comparison"}
            </button>
          </div>
        </div>
        {run.phase === "loading" && (
          <p role="status">Verifying the saved reports…</p>
        )}
        {run.phase === "pending" && (
          <p role="status">
            Checking the frozen inputs and fitting models in time order. No
            orders are sent.
          </p>
        )}
        {run.phase === "failed" && (
          <>
            <p role="alert" className="error">
              {run.error}
            </p>
            {run.timing && (
              <p>
                With a verified <code>--pace-plan</code>, you can run one timing
                block without a saved archive.{" "}
                <button
                  onClick={() => {
                    void start("refit");
                  }}
                >
                  Refit timing block
                </button>
              </p>
            )}
          </>
        )}
        {!data && !busy && !history && !pace && (
          <>
            <p>
              Choose <strong>All test periods</strong> to inspect saved studies.{" "}
              <strong>Run comparison</strong> refits the one panel selected at
              startup. <strong>Frequency &amp; FFT</strong> compares checking
              prices every minute with checking every 40 minutes. Test whether
              16-, 32- and 64-minute windows help time a trade.
            </p>
            <Introduction />
          </>
        )}
      </div>
      {history && (
        <div hidden={Boolean(block)}>
          <SavedPeriods data={history} inspect={switchBlock} />
        </div>
      )}
      {pace && (
        <PaceView key={pace.single ? "refit" : "history"} data={pace.data} />
      )}
      {data && <Results key={data.plan_digest} data={data} />}
      <p className="policy-note">
        Simulated minute prices cannot establish actual fills. Spreads, market
        impact and partial fills may change outcomes. A historical gain cannot
        establish a repeatable daily return. No orders are sent.
      </p>
    </section>
  );
}
