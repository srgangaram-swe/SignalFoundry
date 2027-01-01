import { useEffect, useRef, useState } from "react";
import { IntradayView, Observation } from "./IntradayView";
import "./intraday.css";
import { RecordedResults } from "./RecordedResults";
import { RollingStudy } from "./RollingStudy";
import { PolicyLab } from "./PolicyLab";
import { Backtests } from "./Backtests";
import { Portfolio } from "./Portfolio";
import { MarketWatch } from "./MarketWatch";
import { CapitalReview } from "./CapitalReview";
import { ReplayDesk } from "./ReplayDesk";
import { PaperChecks, PaperSetup } from "./PaperChecks";
import {
  ApiError,
  type PaperAction,
  type PaperStatus,
  type ResearchClient,
} from "./api";

const views = {
  intraday: "Intraday research",
  market: "Market watch",
  results: "Recorded results",
  rolling: "Rolling models",
  policies: "Policy Lab",
  portfolio: "Portfolio",
  backtests: "Model backtests",
  readiness: "Capital review",
  trading: "Trading desk",
  setup: "Paper setup",
};
type View = keyof typeof views;
const isView = (value: string): value is View => Object.hasOwn(views, value);

export function intradayLocation() {
  const name = location.hash.slice(1);
  return isView(name) ? name : undefined;
}

function modeLabel(view: View, offline: boolean) {
  switch (view) {
    case "policies":
      return "OFFLINE SIMULATION / NO ORDER ROUTING";
    case "market":
      return "PAPER FEED / READ ONLY";
    case "portfolio":
      return "ACCOUNT MONITOR / READ ONLY";
    case "readiness":
      return "CAPITAL REVIEW / NO ORDER ROUTING";
    case "intraday":
    case "setup":
      return offline
        ? "HISTORICAL SIMULATION / BROKER DISCONNECTED"
        : "PAPER OPERATIONS / LIVE EXECUTION UNAVAILABLE";
    default:
      return "HISTORICAL SIMULATION / NO ORDER ROUTING";
  }
}

type Operation = PaperAction["operation"];
type PaperFailure =
  string | { attempt: string; detail: string; minutes: number };

/** Keep the failed attempt tied to its original symbol even after selection changes. */
function operationError(
  cause: unknown,
  operation: Operation | "refresh",
  status: PaperStatus | null,
  symbol: string,
): PaperFailure {
  if (!(cause instanceof ApiError))
    return "Paper operation failed. Reconcile before another decision.";
  if (
    operation !== "preflight" ||
    !status?.workbench ||
    (cause.code !== "feature_freshness" && cause.code !== "feature_gap")
  )
    return cause.message;

  const source =
    status.feed === "iex" ? "IEX (one exchange)" : status.feed.toUpperCase();
  return {
    attempt: `${symbol} · ${source}`,
    detail: cause.message,
    minutes: status.workbench.window,
  };
}

const setup: readonly [Operation, string][] = [
  ["initialize", "Freeze configuration"],
  ["probe", "Check paper connection"],
  ["preflight", "Check rule and limits"],
  ["acquire", "Acquire selected history"],
  ["preview", "Preview forecast"],
];
const actions: readonly [Operation, string][] = [
  ["research", "Evaluate frozen hypotheses"],
  ["qualify", "Verify qualification"],
  ["start", "Start qualified paper session"],
  ["cycle", "Run one decision"],
  ["reconcile", "Reconcile account"],
  ["record-session", "Record completed session"],
  ["campaign", "Audit paper campaign"],
  ["cancel", "Stop and cancel owned orders"],
];

/** No orders, credentials, paths or qualification verdicts originate in the UI. */
export function PaperConsole({
  client,
  watchState,
}: {
  client: ResearchClient;
  watchState?: readonly [boolean, (unverified: boolean) => void];
}) {
  const [status, setStatus] = useState<PaperStatus | null>(null);
  const [symbol, setSymbol] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<PaperFailure | null>(null);
  const [artifact, setArtifact] = useState<string | null>(null);
  const [accountDigest, setAccountDigest] = useState<string | null>(null);
  const [review, setReview] = useState(false);
  const [view, setView] = useState<View>(
    () => intradayLocation() ?? "intraday",
  );
  const policies = view === "policies";
  // A direct visit to the offline lab needs no paper session. Once opened,
  // keep paper controls mounted to preserve pending operations and stop access.
  const [paperRequested, setPaperRequested] = useState(!policies);
  function show(next: View) {
    if (next !== "policies") setPaperRequested(true);
    setView(next);
    setReview(false);
  }
  useEffect(() => {
    function follow() {
      const next = intradayLocation();
      if (next) show(next);
    }
    window.addEventListener("hashchange", follow);
    return () => {
      window.removeEventListener("hashchange", follow);
    };
  }, []);
  function visit(next: View) {
    history.replaceState(null, "", "#" + next);
    show(next);
  }
  const [uncertain, setUncertain] = useState(false);
  const localWatch = useState(false);
  const [watchUnverified, setWatchUnverified] = watchState ?? localWatch;
  const epoch = useRef(0);
  const pending = useRef(new Set<AbortController>());

  useEffect(() => {
    if (!paperRequested) return;
    const controller = new AbortController();
    const controllers = pending.current;
    controllers.add(controller);
    const generation = ++epoch.current;
    client
      .paperStatus(controller.signal)
      .then((value) => {
        if (epoch.current === generation) setStatus(value);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted && epoch.current === generation)
          setError(
            cause instanceof ApiError
              ? cause.message
              : "Paper status is unavailable.",
          );
      })
      .finally(() => controllers.delete(controller));
    return () => {
      epoch.current += 1;
      controllers.forEach((item) => {
        item.abort();
      });
      controllers.clear();
    };
  }, [client, paperRequested]);

  const offline = status?.environment === "offline-study";
  const selected =
    symbol && status?.symbols.includes(symbol)
      ? symbol
      : (status?.symbols[0] ?? "");
  const bench = status?.workbench;
  function select(value: string) {
    setReview(false);
    setSymbol(value);
  }
  async function operate(operation: Operation | "refresh") {
    const controller = new AbortController();
    pending.current.add(controller);
    const generation = ++epoch.current;
    setBusy(true);
    setReview(false);
    setArtifact(null);
    setAccountDigest(null);
    setError(null);
    try {
      const result =
        operation === "refresh"
          ? {
              status: await client.paperStatus(controller.signal),
              artifact: null,
              account_digest: null,
            }
          : await client.paperAction(
              {
                operation,
                symbol:
                  offline || operation === "stop" ? null : selected || null,
              },
              controller.signal,
            );
      // A late response from before an emergency stop cannot overwrite it.
      if (epoch.current === generation) {
        setStatus(result.status);
        setArtifact(result.artifact);
        setAccountDigest(result.account_digest);
        if (operation === "reconcile") setUncertain(false);
      }
    } catch (cause) {
      if (!controller.signal.aborted && epoch.current === generation) {
        if (
          ["start", "cycle", "cancel", "stop", "reconcile"].includes(operation)
        )
          setUncertain(true);
        setError(operationError(cause, operation, status, selected));
      }
    } finally {
      pending.current.delete(controller);
      if (epoch.current === generation) setBusy(false);
    }
  }

  function control([operation, label]: [Operation, string]) {
    const order = operation === "cycle" || operation === "start";
    const cannotSubmit =
      !status?.enabled ||
      status.stopped ||
      !status.desk?.account_bound ||
      !status.desk.dossier_present ||
      uncertain ||
      (operation === "cycle" && status.state !== "ready");
    return (
      <button
        key={operation}
        disabled={
          busy ||
          !status?.configured ||
          (operation !== "initialize" && status.state === "uninitialized") ||
          (order && cannotSubmit) ||
          (operation === "cancel" && !status.enabled) ||
          (operation === "preflight" &&
            (!status.desk?.account_bound || status.stopped || !bench)) ||
          (operation === "preview" && !bench?.study)
        }
        onClick={() => {
          if (operation === "cycle") setReview(true);
          else void operate(operation);
        }}
      >
        {label}
      </button>
    );
  }

  return (
    <section className="intraday" aria-labelledby="paper-heading">
      <div className="lab-row">
        <div>
          <p className="eyebrow">{modeLabel(view, offline)}</p>
          <h1 id="paper-heading" tabIndex={-1}>
            {view === "intraday" && status?.configured
              ? "Paper controls"
              : views[view]}
          </h1>
        </div>
        <div className="actions">
          {!policies &&
            view !== "portfolio" &&
            view !== "readiness" &&
            view !== "market" && (
              <button
                disabled={busy}
                onClick={() => {
                  void operate("refresh");
                }}
              >
                {offline ? "Refresh study" : "Refresh paper state"}
              </button>
            )}
          {paperRequested && !offline && (
            <button
              className="danger"
              disabled={status ? !status.configured || status.stopped : !error}
              onClick={() => {
                void operate("stop");
              }}
            >
              Emergency stop
            </button>
          )}
        </div>
      </div>
      {typeof error === "string" && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {paperRequested && !status && !error && (
        <p role="status">Loading paper state…</p>
      )}
      {busy && <p role="status">Working…</p>}
      {(status !== null || policies) && (
        <>
          {!offline && status?.configured && (
            <p className="mode-banner" role="status">
              {status.stopped
                ? "Persistent stop engaged. Reconcile any outstanding paper orders."
                : status.enabled
                  ? "Paper submission configured. Every decision requires fresh admission."
                  : "Read-only profile · Broker submissions and cancellations disabled"}
            </p>
          )}
          <nav className="desk-nav" aria-label="Intraday views">
            {!offline && status?.configured && !status.enabled && (
              <button
                aria-pressed={view === "market"}
                onClick={() => {
                  visit("market");
                }}
              >
                Market watch
              </button>
            )}
            {offline && (
              <button
                aria-pressed={view === "results"}
                onClick={() => {
                  visit("results");
                }}
              >
                Recorded results
              </button>
            )}
            <button
              aria-pressed={view === "backtests"}
              onClick={() => {
                visit("backtests");
              }}
            >
              Backtests
            </button>
            <button
              aria-pressed={policies}
              onClick={() => {
                visit("policies");
              }}
            >
              Policy Lab
            </button>
            {offline && (
              <button
                aria-pressed={view === "rolling"}
                onClick={() => {
                  visit("rolling");
                }}
              >
                Rolling models
              </button>
            )}
            <button
              aria-pressed={view === "portfolio"}
              onClick={() => {
                visit("portfolio");
              }}
            >
              Portfolio
            </button>
            <button
              aria-pressed={view === "trading"}
              onClick={() => {
                visit("trading");
              }}
            >
              Trading desk
            </button>
            <button
              aria-pressed={view === "intraday"}
              onClick={() => {
                visit("intraday");
              }}
            >
              {offline ? "Model study" : "Paper controls"}
            </button>
            <button
              aria-pressed={view === "setup"}
              onClick={() => {
                visit("setup");
              }}
            >
              Paper setup
            </button>
            <button
              aria-pressed={view === "readiness"}
              onClick={() => {
                visit("readiness");
              }}
            >
              Capital review
            </button>
          </nav>
          {policies && <PolicyLab client={client} />}
        </>
      )}
      {status && (
        <>
          {view === "market" && !busy && (
            <MarketWatch
              key={status.config_identity}
              state={status}
              client={client}
              unverified={watchUnverified}
              onReadStart={() => {
                setWatchUnverified(true);
              }}
              onRead={(observation) => {
                setWatchUnverified(false);
                setStatus((prior) => (prior?.stopped ? prior : observation));
              }}
            />
          )}
          {view === "portfolio" && (
            <Portfolio
              client={client}
              replay={() => {
                visit("backtests");
              }}
            />
          )}
          {view === "readiness" && <CapitalReview client={client} />}
          {view === "results" && (
            <RecordedResults
              open={() => {
                visit("rolling");
              }}
            />
          )}
          {view === "rolling" &&
            (offline && bench?.study ? (
              <RollingStudy
                client={client}
                artifact={bench.study.artifact}
                key={bench.study.artifact + selected}
                selected={selected}
                select={select}
                symbols={status.symbols}
              />
            ) : (
              <section className="panel">
                <h2>Choose an offline study</h2>
                <p>
                  Rolling models use three stocks on the same minute clock.
                  Train an offline study before comparing them.
                </p>
                {offline && (
                  <button
                    disabled={busy}
                    onClick={() => {
                      void operate("train");
                    }}
                  >
                    Train the study
                  </button>
                )}
              </section>
            ))}
          {view === "backtests" &&
            (bench?.study ? (
              <Backtests
                key={bench.study.artifact + selected}
                artifact={bench.study.artifact}
                symbols={status.symbols}
                selected={selected}
                select={select}
                client={client}
              />
            ) : (
              <section className="panel">
                <h2>Start with a verified study</h2>
                <p>
                  Train on an earlier window of saved minute prices. Then
                  compare Ridge and four trading rules on the same later dates.
                </p>
                <button
                  className="primary"
                  disabled={busy || (!offline && !bench)}
                  onClick={() => {
                    void operate("train");
                  }}
                >
                  Train and backtest
                </button>
              </section>
            ))}
          {view === "setup" && <PaperSetup status={status} />}
          {view === "trading" &&
            (bench?.study ? (
              <ReplayDesk
                key={bench.study.artifact}
                client={client}
                bench={bench}
                study={bench.study}
                selected={selected}
                select={select}
              />
            ) : (
              <section className="panel">
                <h2>Rehearse the two paper rules</h2>
                <p>
                  First train on your historical minute bars. The same run will
                  simulate both rules on later dates and store the trade ledger.
                </p>
                <button
                  className="primary"
                  onClick={() => {
                    visit("intraday");
                  }}
                >
                  {offline ? "Open model study" : "Open paper controls"}
                </button>
              </section>
            ))}
          {view === "intraday" &&
            (offline ? (
              <p role="status">
                Local files only · Research model · Orders unavailable
              </p>
            ) : (
              <section className="panel" aria-label="Paper connection">
                <div className="lab-row">
                  <h2>Alpaca paper</h2>
                  <p role="status">
                    {status.state} ·{" "}
                    {status.stopped ? "STOP ENGAGED" : "Stop available"} ·{" "}
                    {status.orders} {status.orders === 1 ? "order" : "orders"} ·{" "}
                    {status.paper_sessions} session observations
                  </p>
                </div>
                {!status.configured && (
                  <p>
                    Start the local service with a minute study for offline
                    training or an Alpaca paper configuration for broker checks.
                    Keep credentials in Keychain.
                  </p>
                )}
                {status.configured && (
                  <>
                    <p>
                      Feed {status.feed.toUpperCase()} · Paper limits in USD ·{" "}
                      {status.maximum_order_notional} per order /{" "}
                      {status.maximum_position_notional} gross position /{" "}
                      {status.maximum_session_loss} loss
                    </p>
                    <label>
                      Paper universe symbol
                      <select
                        value={selected}
                        disabled={busy}
                        onChange={(event) => {
                          select(event.target.value);
                        }}
                      >
                        {status.symbols.map((name) => (
                          <option key={name}>{name}</option>
                        ))}
                      </select>
                    </label>
                  </>
                )}
                <div className="actions">{setup.map(control)}</div>
                {error && typeof error !== "string" && (
                  <div className="error rule-notice" role="alert">
                    <strong>{error.attempt} · Rule check blocked</strong>
                    <span>{error.detail}</span>
                    <span>
                      A quote can be current even when a bar is missing. The
                      rule needs trades in {error.minutes} consecutive
                      one-minute bars, ending with the last full minute of this
                      session.
                    </span>
                    <span>Check manually after another minute closes.</span>
                  </div>
                )}
                {bench && <Observation bench={bench} />}
                <PaperChecks
                  status={status}
                  selected={selected}
                  failed={Boolean(error) || busy}
                />
                {accountDigest && (
                  <p>
                    Observed paper account digest <code>{accountDigest}</code>.
                    {bench?.connection?.account_matches
                      ? "The configured account matches."
                      : "Use the Terminal binding check to verify the dedicated account before continuing."}
                  </p>
                )}
              </section>
            ))}
          {view === "intraday" && artifact && (
            <p role="status" className="receipt">
              Verified private artifact <code>{artifact}</code>
            </p>
          )}
          {view === "intraday" && bench && (
            <IntradayView
              bench={bench}
              selected={selected}
              select={select}
              symbols={status.symbols}
              busy={busy}
              train={() => {
                void operate("train");
              }}
            />
          )}
          {view === "intraday" && !offline && (
            <section className="panel" aria-label="Qualified paper operations">
              <h2>Paper session</h2>
              <p>
                The research forecast has no order authority. Only the two
                frozen rules can qualify for paper decisions. Stop blocks future
                submissions. It cannot flatten positions or recall an order
                already in flight.
              </p>
              <ul>
                {status.blockers.map((blocker) => (
                  <li key={blocker}>{blocker}</li>
                ))}
              </ul>
              <p>
                Last reconciled snapshot ·{" "}
                {status.account_observed_at ?? "unavailable"} · Equity{" "}
                {status.equity ?? "unknown"} USD · Cash{" "}
                {status.cash ?? "unknown"} USD
              </p>
              <ul aria-label="Reconciled paper positions">
                {status.positions.map((position) => (
                  <li key={position.symbol}>
                    {position.symbol}: {position.quantity}{" "}
                    {position.quantity === "1" ? "share" : "shares"} ·{" "}
                    {position.market_value} USD
                  </li>
                ))}
              </ul>
              {uncertain && (
                <p className="error">
                  Account state is uncertain. Reconcile before another decision.
                </p>
              )}
              <div className="actions">{actions.map(control)}</div>
              {review && (
                <div
                  className="observation"
                  role="group"
                  aria-label="Review paper decision"
                >
                  <p>
                    One decision for {selected} may submit a paper order up to{" "}
                    {status.maximum_order_notional} USD. All checks run again at
                    the broker boundary.
                  </p>
                  <div className="actions">
                    <button
                      onClick={() => {
                        setReview(false);
                      }}
                    >
                      Go back
                    </button>
                    <button
                      onClick={() => {
                        void operate("cycle");
                      }}
                    >
                      Confirm paper decision
                    </button>
                  </div>
                </div>
              )}
            </section>
          )}
          {status.config_identity && (
            <details>
              <summary>Configuration identity</summary>
              <code>{status.config_identity}</code>
            </details>
          )}
        </>
      )}
    </section>
  );
}
