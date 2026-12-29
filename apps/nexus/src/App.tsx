import { ApiError, ResearchClient } from "./api";
import { PaperConsole, intradayLocation } from "./PaperConsole";
import { useEffect, useState } from "react";
import { EvidenceView } from "./EvidenceView";
import { ConfigurationFields } from "./ConfigurationFields";
import { DailyLeaders } from "./DailyLeaders";
import { comparisonSettings, titleFor } from "./modelNames";
import { useWorkstation } from "./useWorkstation";
import { ThemeControls, type Theme } from "./ThemeControls";

const DEFAULT_CLIENT = new ResearchClient();

/** Accessible workstation presentation; workflow ownership lives in its hook. */
export function App({
  client = DEFAULT_CLIENT,
}: {
  readonly client?: ResearchClient;
}) {
  const [leaders, setLeaders] = useState(() => location.hash === "#leaders");
  const [theme, setTheme] = useState<Theme>("dark");
  const [paperOpen, setPaperOpen] = useState(() => Boolean(intradayLocation()));
  // Leaving paper operations aborts the watch. Keep only its uncertainty
  // across workspace changes, including failures before journal reservation.
  const watchState = useState(false);
  useEffect(() => {
    function followLink() {
      if (location.hash === "#workspace") return;
      setLeaders(location.hash === "#leaders");
      if (location.hash === "#leaders") {
        setPaperOpen(false);
        return;
      }
      if (!location.hash || intradayLocation()) {
        setPaperOpen(Boolean(location.hash));
      }
    }
    window.addEventListener("hashchange", followLink);
    return () => {
      window.removeEventListener("hashchange", followLink);
    };
  }, []);
  function switchMode(open: boolean) {
    setPaperOpen(open);
    setLeaders(false);
    history.replaceState(null, "", open ? "#intraday" : location.pathname);
    requestAnimationFrame(() => {
      document
        .querySelector<HTMLElement>("#workspace h1")
        ?.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    });
  }
  const {
    catalog,
    text,
    workflow,
    dispatch,
    jobs,
    setJobs,
    error,
    busy,
    evidence,
    setEvidence,
    audit,
    setAudit,
    comparison,
    setComparison,
    selected,
    setSelected,
    setMonitor,
    operation,
    edit,
    choose,
    validate,
    submit,
    locked,
    draft,
  } = useWorkstation(client);
  const dataset = catalog?.datasets.find(
    (item) => item.bundle_id === draft?.data.bundle_id,
  );
  function loadSettings(id: string) {
    void operation(async (signal) => {
      const page = await client.jobs(signal);
      const saved = page.jobs.find(
        (job) => job.job_id === id && job.state === "succeeded",
      );
      if (!saved)
        throw new ApiError(
          "job_missing",
          "This run is no longer available. Recheck the leaderboard.",
        );
      const record = await client.evidence(saved, signal);
      if (signal.aborted || location.hash !== "#leaders") return;
      setJobs(page.jobs);
      edit(JSON.stringify(record.request, null, 2));
      switchMode(false);
    });
  }
  return (
    <div className={"app " + theme}>
      <a className="skip" href="#workspace">
        Skip to workspace
      </a>
      <header className="masthead">
        <a className="brand" href="/nexus">
          <svg viewBox="0 0 36 36" width="36" height="36" aria-hidden="true">
            <path d="M3 15v7m7-14v20m8-24v28m8-22v16m7-12v7" />
          </svg>
          <span>
            SIGNAL FOUNDRY <strong>NEXUS</strong>
          </span>
        </a>
        <span className="badge">
          {paperOpen ? "Intraday workstation" : "Research workstation"}
        </span>
        <ThemeControls theme={theme} select={setTheme} />
      </header>
      {paperOpen && (
        <main id="workspace" tabIndex={-1}>
          <button
            className="back"
            aria-label="Daily research"
            onClick={() => {
              switchMode(false);
            }}
          >
            ← Daily research and leaderboard
          </button>
          <PaperConsole client={client} watchState={watchState} />
        </main>
      )}
      <main
        hidden={paperOpen}
        tabIndex={-1}
        id={paperOpen ? undefined : "workspace"}
      >
        <div className="hero">
          <div>
            <p className="eyebrow">RESEARCH WORKSPACE</p>
            <h1 tabIndex={-1}>Daily backtests</h1>
            <p>
              Train on earlier dates. Compare returns after costs on later
              dates.
            </p>
          </div>
          <aside>
            <strong>SIMULATION ONLY</strong>
            <p>
              Live orders are disabled. Past performance cannot tell us what a
              model will earn tomorrow.
            </p>
          </aside>
        </div>
        <nav aria-label="Workspaces" className="workspace-links">
          <a href={leaders ? "#" : "#leaders"} aria-expanded={leaders}>
            {leaders ? "Hide daily leaderboard" : "Daily leaderboard"}
          </a>
          <a href="#results">Recorded results</a>
          <a href="#rolling">Rolling models</a>
          <a href="#backtests">Intraday backtests</a>
          <a href="#policies">Policy Lab</a>
          <a href="#portfolio">Portfolio</a>
          <a href="#readiness">Capital review</a>
        </nav>
        {error && (
          <div role="alert" className="error">
            {error}
          </div>
        )}
        {!paperOpen && leaders && (
          <DailyLeaders
            client={client}
            loadSettings={loadSettings}
            locked={locked}
          />
        )}
        {!catalog && !error && <p role="status">Loading local capabilities…</p>}
        {catalog && (
          <div className="workspace-grid">
            <section className="panel">
              <h2>01 / Configure research</h2>
              <p>
                Choose a model, validate the inputs and select Run simulation to
                backtest. Compare completed runs in the queue.
              </p>
              <p>
                Defaults and available capabilities come from the local service.
                Edit the complete configuration for parameters, folds, costs,
                risk and baselines.
              </p>
              <fieldset disabled={locked}>
                <legend>Capabilities</legend>
                <label>
                  Model
                  <select
                    value={draft?.model.name ?? ""}
                    onChange={(event) => {
                      choose("model", event.target.value);
                    }}
                  >
                    {catalog.models.map((item) => (
                      <option
                        key={item.name}
                        value={item.name}
                        disabled={!item.available}
                      >
                        {titleFor(item.name)}
                        {item.available ? "" : " (unavailable)"}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Strategy
                  <select
                    value={draft?.strategy ?? ""}
                    onChange={(event) => {
                      choose("strategy", event.target.value);
                    }}
                  >
                    {catalog.strategies.map((item) => (
                      <option key={item.name} disabled={!item.available}>
                        {item.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Dataset
                  <select
                    value={draft?.data.bundle_id ?? "synthetic"}
                    onChange={(event) => {
                      choose("data", event.target.value);
                    }}
                  >
                    <option value="synthetic">
                      Synthetic engineering panel
                    </option>
                    {catalog.datasets.map((item) => (
                      <option key={item.bundle_id} value={item.bundle_id}>
                        {item.bundle_id.slice(0, 12)} · {item.rows} rows
                      </option>
                    ))}
                  </select>
                </label>
                {dataset && draft && (
                  <>
                    <label>
                      Benchmark symbol
                      <select
                        value={draft.data.benchmark}
                        onChange={(event) => {
                          choose("benchmark", event.target.value);
                        }}
                      >
                        {!dataset.symbols.includes(draft.data.benchmark) && (
                          <option value={draft.data.benchmark} disabled>
                            Choose a symbol
                          </option>
                        )}
                        {dataset.symbols.map((symbol) => (
                          <option key={symbol} value={symbol}>
                            {symbol}
                          </option>
                        ))}
                      </select>
                    </label>
                    <p>
                      {dataset.date_min} to {dataset.date_max} ·{" "}
                      {dataset.symbols.length} symbols. The benchmark is
                      excluded from trading.
                    </p>
                  </>
                )}
                {draft && comparisonSettings(draft.model.name).length > 0 && (
                  <div className="forest-option">
                    <p>
                      {titleFor(draft.model.name)} ·{" "}
                      {comparisonSettings(draft.model.name).length === 1
                        ? "Large forests can exceed the worker time limit. Start with 24 trees."
                        : "Use 48 rounds, depth 4 and a 0.05 learning rate for the matched comparison."}
                    </p>
                    <button
                      onClick={() => {
                        const settings = comparisonSettings(draft.model.name);
                        const others = draft.model.parameters.filter(
                          (item) => !settings.some((p) => p.name === item.name),
                        );
                        edit(
                          JSON.stringify(
                            {
                              ...draft,
                              model: {
                                ...draft.model,
                                parameters: [...others, ...settings],
                              },
                            },
                            null,
                            2,
                          ),
                        );
                      }}
                    >
                      {comparisonSettings(draft.model.name).length === 1
                        ? "Use 24 trees"
                        : "Use 48 rounds"}
                    </button>
                  </div>
                )}
                {draft && <ConfigurationFields request={draft} change={edit} />}
                <label>
                  Complete research configuration
                  <textarea
                    spellCheck={false}
                    value={text}
                    onChange={(event) => {
                      edit(event.target.value);
                    }}
                  />
                </label>
              </fieldset>
              <div className="actions">
                <button
                  disabled={locked || workflow.phase !== "editing"}
                  onClick={() => {
                    void operation(validate);
                  }}
                >
                  Validate configuration
                </button>
                <button
                  disabled={
                    busy || !["validated", "uncertain"].includes(workflow.phase)
                  }
                  onClick={() => {
                    void operation(submit);
                  }}
                >
                  {workflow.phase === "uncertain"
                    ? "Retry same submission"
                    : "Run simulation"}
                </button>
              </div>
              <p role="status">Workflow: {workflow.phase}</p>
              {"validation" in workflow && (
                <div>
                  <p>
                    Preflight: {workflow.validation.observations} observations ·{" "}
                    {workflow.validation.symbols} symbols ·{" "}
                    {workflow.validation.sessions} sessions
                  </p>
                  <ul>
                    {workflow.validation.limitations.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
              {workflow.phase === "submitted" && (
                <button
                  onClick={() => {
                    dispatch({ type: "edit" });
                  }}
                >
                  Configure another run
                </button>
              )}
              <details>
                <summary>Catalog limitations and optional backends</summary>
                <ul>
                  {catalog.limitations.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                  {catalog.models
                    .filter((item) => !item.available)
                    .map((item) => (
                      <li key={item.name}>
                        {item.name}: {item.reason}
                      </li>
                    ))}
                </ul>
              </details>
            </section>
            <section className="panel">
              <h2>02 / Experiment queue</h2>
              <button
                disabled={busy}
                onClick={() => {
                  void operation(async (signal) => {
                    setJobs((await client.jobs(signal)).jobs);
                    setMonitor((previous) => previous + 1);
                  });
                }}
              >
                Refresh jobs
              </button>
              {jobs.length === 0 && (
                <p>No research jobs yet. Validate a configuration to begin.</p>
              )}
              <ul className="jobs">
                {jobs.map((job) => (
                  <li key={job.job_id}>
                    <code>{job.job_id.slice(0, 12)}</code>
                    <strong>{job.state}</strong>
                    {job.error_code && <p>{job.error_code}</p>}
                    {job.state === "succeeded" && (
                      <>
                        <label>
                          <input
                            type="checkbox"
                            checked={selected.includes(job.job_id)}
                            disabled={
                              !selected.includes(job.job_id) &&
                              selected.length >= 2
                            }
                            onChange={(event) => {
                              setSelected(
                                event.target.checked
                                  ? [...selected, job.job_id]
                                  : selected.filter((id) => id !== job.job_id),
                              );
                            }}
                          />
                          Compare {job.job_id.slice(0, 8)}
                        </label>
                        <button
                          disabled={busy}
                          onClick={() => {
                            void operation(async (signal) => {
                              setEvidence(await client.evidence(job, signal));
                            });
                          }}
                        >
                          Inspect {job.job_id.slice(0, 8)}
                        </button>
                      </>
                    )}
                    {["queued", "running"].includes(job.state) && (
                      <button
                        disabled={busy}
                        onClick={() => {
                          void operation(async (signal) => {
                            const cancelled = await client.cancel(
                              job.job_id,
                              signal,
                            );
                            setJobs((previous) =>
                              previous.map((item) =>
                                item.job_id === cancelled.job_id
                                  ? cancelled
                                  : item,
                              ),
                            );
                          });
                        }}
                      >
                        Cancel research {job.job_id.slice(0, 8)}
                      </button>
                    )}
                    <button
                      disabled={busy}
                      onClick={() => {
                        void operation(async (signal) => {
                          setAudit(await client.audit(job.job_id, signal));
                        });
                      }}
                    >
                      Audit {job.job_id.slice(0, 8)}
                    </button>
                  </li>
                ))}
              </ul>
              <button
                disabled={busy || selected.length !== 2}
                onClick={() => {
                  void operation(async (signal) => {
                    const left = jobs.find((job) => job.job_id === selected[0]);
                    const right = jobs.find(
                      (job) => job.job_id === selected[1],
                    );
                    if (left && right)
                      setComparison(await client.compare(left, right, signal));
                  });
                }}
              >
                Compare selected runs
              </button>
              {audit && (
                <section>
                  <h3>Audit trail</h3>
                  <ol>
                    {audit.events.map((event) => (
                      <li key={event.sequence}>
                        {event.at} · {event.state} {event.code}
                      </li>
                    ))}
                  </ol>
                </section>
              )}
            </section>
          </div>
        )}
        {comparison && (
          <section className="panel">
            <h2>03 / Compare</h2>
            <p>
              {comparison.compatible
                ? "Compatible comparison"
                : "Incompatible comparison"}
              : {comparison.reason}
            </p>
            <div className="comparison">
              {comparison.evidence.map((item, index) => (
                <EvidenceView key={index} evidence={item} />
              ))}
            </div>
          </section>
        )}
        {evidence && (
          <section className="panel">
            <EvidenceView evidence={evidence} />
          </section>
        )}
        <footer>
          <button
            aria-expanded={paperOpen}
            onClick={() => {
              switchMode(true);
            }}
          >
            Open paper operations
          </button>
          <span>
            Local access only · No broker keys in the browser · Live orders
            disabled
          </span>
        </footer>
      </main>
    </div>
  );
}
