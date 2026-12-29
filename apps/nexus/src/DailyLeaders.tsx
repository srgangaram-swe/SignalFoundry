import { useEffect, useState } from "react";
import { ApiError, type DailyBoard, type ResearchClient } from "./api";
import { REFRESH_MS } from "./performance";

import { titleFor as label } from "./modelNames";

const rate = (fraction: number) => (fraction * 100).toFixed(2) + "%";
const strategy = (name: string) =>
  name === "long_only_topk"
    ? "Long only · top five"
    : name === "long_short"
      ? "Long and short"
      : label(name);
function relative(model: number, hold: number) {
  const diff = 100 * (model - hold);
  return Math.abs(diff) < 0.005
    ? "Tied with hold"
    : (diff > 0 ? "+" : "") + diff.toFixed(2) + " pp vs hold";
}

interface Actions {
  loadSettings?: (id: string) => void;
  locked?: boolean;
}
function Rankings({
  data,
  loadSettings,
  locked,
}: { data: DailyBoard } & Actions) {
  const [selected, setSelected] = useState("");
  const match = data.cohorts.find((c) => c.identity === selected);
  const visible = match ? [match] : data.cohorts;
  return (
    <>
      <p>
        Checked {data.checked} of {data.completed} completed runs, newest first.{" "}
        {data.omitted > 0 &&
          String(data.omitted) + " incomplete reports excluded."}{" "}
        Each comparison uses the same dates, data, code, costs and risk limits.
        A model must have exposure to rank.
      </p>
      {data.cohorts.length === 0 && (
        <p role="status">
          No comparable daily results yet. Choose a daily model below, validate
          the inputs and run a simulation.
        </p>
      )}
      {data.cohorts.length > 1 && (
        <label className="comparison-select">
          Show comparison
          <select
            value={match?.identity ?? ""}
            onChange={(event) => {
              setSelected(event.target.value);
            }}
          >
            <option value="">All groups</option>
            {data.cohorts.map((g) => (
              <option key={g.identity} value={g.identity}>
                {strategy(g.strategy)} · {g.rebalance_days}d · {g.source} ·{" "}
                {g.identity.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
      )}
      {visible.map((group) => (
        <section key={group.identity} className="leader-group">
          <h3>
            {group.source === "bundle" ? "Historical bundle" : "Synthetic data"}{" "}
            · {strategy(group.strategy)} · {group.sessions} sessions
          </h3>
          <p>
            {group.first} to {group.last} ·{" "}
            {group.rebalance_days === 1
              ? "Daily rebalancing"
              : "Rebalance every " +
                String(group.rebalance_days) +
                " sessions"}{" "}
            · Group {group.identity.slice(0, 10)}
            {group.scores.every((s) => s.net <= 0)
              ? " · No model beat cash."
              : ""}
          </p>
          <p className="passive-reference">
            Cash 0.00% ·{" "}
            {group.passive ? (
              <>
                Equal-weight hold <strong>{rate(group.passive.net)}</strong> ·
                Drawdown {rate(group.passive.drawdown)} · Best day{" "}
                {rate(group.passive.best_day)} · Days at 2% or more{" "}
                {group.passive.two_percent_days} of {group.sessions} · Days at
                5% or more {group.passive.target_days} of {group.sessions}
              </>
            ) : (
              "No passive comparison saved for this build."
            )}
          </p>
          <div
            className="table-scroll"
            role="region"
            aria-label={"Daily comparison " + group.identity.slice(0, 10)}
            tabIndex={0}
          >
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Rank</th>
                  <th>Net return</th>
                  <th>Worst drawdown</th>
                  <th>Best day</th>
                  <th>Worst day</th>
                  <th>Days ≥ 2%</th>
                  <th>Days ≥ 5%</th>
                  <th>Invested days</th>
                  <th>Job</th>
                </tr>
              </thead>
              <tbody>
                {group.scores.map((s) => (
                  <tr key={s.configuration}>
                    <th scope="row">
                      {label(s.model)}
                      <small>
                        {s.baseline
                          ? "Baseline"
                          : "Model " + s.configuration.slice(0, 8)}
                      </small>
                      {s.parameters.map((parameter) => (
                        <small key={parameter.name}>
                          {label(parameter.name)} = {String(parameter.value)}
                        </small>
                      ))}
                    </th>
                    <td>{s.rank ?? "Idle"}</td>
                    <td>
                      <strong>{rate(s.net)}</strong>
                      {group.passive && (
                        <small>{relative(s.net, group.passive.net)}</small>
                      )}
                    </td>
                    <td>{rate(s.drawdown)}</td>
                    <td>{rate(s.best_day)}</td>
                    <td>{rate(s.worst_day)}</td>
                    <td>
                      {s.two_percent_days} / {group.sessions}
                    </td>
                    <td>
                      {s.target_days} / {group.sessions}
                    </td>
                    <td>{s.invested_days}</td>
                    <td>
                      <code>{s.job_id.slice(0, 12)}</code>
                      {!s.baseline && loadSettings && (
                        <button
                          className="reuse-job"
                          disabled={locked}
                          aria-label={
                            "Use settings for " +
                            s.model +
                            " run " +
                            s.job_id.slice(0, 8)
                          }
                          onClick={() => {
                            loadSettings(s.job_id);
                          }}
                        >
                          Use settings
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ))}
      <p>
        Rank uses full-period net return. Gaps to holding are in percentage
        points (pp). The 2% and 5% columns count days that reached each goal
        after costs. Each return uses that day's opening equity. Both counts
        include the full calendar and a 5% day counts toward both. Repeated
        configurations count once. Use the job ID to inspect the full evidence
        below. A historical result can change on new data. The unranked
        equal-weight reference holds the initial non-benchmark stocks through
        the last exit, with the same trading costs and no active model limits.
        Use settings replaces your draft and leaves the simulation stopped.
      </p>
    </>
  );
}

export function DailyLeaders({
  client,
  ...actions
}: { client: ResearchClient } & Actions) {
  const [data, setData] = useState<DailyBoard | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [updated, setUpdated] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const cancelled = () => controller.signal.aborted;
    let pending = false;
    let key: string | undefined;
    async function refresh() {
      if (document.hidden || pending) return;
      pending = true;
      try {
        // Poll only the small job index. Rebuild verified, bounded reports when
        // an immutable completed job changes or on an explicit full refresh.
        const page = await client.jobs(controller.signal);
        const next = page.jobs
          .filter((job) => job.state === "succeeded")
          .map((job) => job.job_id + String(job.evidence_hash))
          .join(",");
        if (controller.signal.aborted) return;
        if (next !== key) {
          const result = await client.dailyBoard(controller.signal);
          if (cancelled()) return;
          setData(result);
          key = next;
        }
        setUpdated(new Date().toLocaleTimeString("en-US"));
        setError("");
      } catch (e) {
        if (!controller.signal.aborted)
          setError(
            e instanceof ApiError
              ? e.message
              : "Daily results unavailable. Check the local service.",
          );
      } finally {
        pending = false;
      }
    }
    const check = () => {
      void refresh();
    };
    document.addEventListener("visibilitychange", check);
    check();
    const timer = window.setInterval(check, REFRESH_MS);
    return () => {
      controller.abort();
      document.removeEventListener("visibilitychange", check);
      window.clearInterval(timer);
    };
  }, [client, attempt]);
  return (
    <section className="panel daily-leaders">
      <div className="actions">
        <h2>Daily model leaderboard</h2>
        <button
          onClick={() => {
            setAttempt((a) => a + 1);
          }}
        >
          Recheck evidence
        </button>
      </div>
      <p>
        Simulation only · Checks for new results every 5 seconds while visible
        {updated && " · Last checked " + updated}
      </p>
      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : data ? (
        <Rankings data={data} {...actions} />
      ) : (
        <p role="status">Verifying saved daily results…</p>
      )}
    </section>
  );
}
