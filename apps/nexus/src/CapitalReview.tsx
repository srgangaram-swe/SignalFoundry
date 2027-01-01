import { useEffect, useState } from "react";
import { ApiError, type ResearchClient, type Review } from "./api";
import { eastern } from "./performance";

const contexts = {
  offline: "Historical study",
  unbound: "Unbound paper profile",
  paper: "Paper account",
  unconfigured: "No account",
};
const groups = {
  evidence: "Research and paper results",
  reconciliation: "Broker reconciliation",
  operational: "Operational checks",
  security: "Capital and custody",
  policy: "Owner and employment policy",
  legal: "Legal and regulatory review",
};
export function CapitalReview({ client }: { client: ResearchClient }) {
  const [review, setReview] = useState<Review | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    void client
      .capitalReview(c.signal)
      .then((r) => {
        if (!c.signal.aborted) setReview(r);
      })
      .catch((e: unknown) => {
        if (!c.signal.aborted)
          setError(
            e instanceof ApiError ? e.message : "Capital review unavailable.",
          );
      });
    return () => {
      c.abort();
    };
  }, [client, attempt]);
  const period = review?.period;
  return (
    <div className="performance">
      <div className="lab-row selection">
        <strong>Live orders disabled · $0 authorized</strong>
        <button
          disabled={!review && !error}
          onClick={() => {
            setError("");
            setReview(null);
            setAttempt((n) => n + 1);
          }}
        >
          Check evidence
        </button>
      </div>
      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : review && period ? (
        <>
          <section className="panel">
            <p className="eyebrow">
              {contexts[review.context]} · {eastern(review.reviewed)}
            </p>
            <h2>What still blocks trading?</h2>
            <p>
              {review.qualification === "verified"
                ? "A paper candidate passed its source review."
                : review.qualification === "invalid"
                  ? "The saved qualification is expired, inconsistent or unavailable."
                  : "No independently qualified paper candidate is on record for this workspace."}{" "}
              The account must pass every requirement. A successful drill cannot
              approve a trade.
            </p>
            <dl className="compact-stats">
              <div>
                <dt>Elapsed days</dt>
                <dd>{period.elapsed_days} / 42</dd>
              </div>
              <div>
                <dt>Scheduled dates</dt>
                <dd>{period.scheduled} / 30</dd>
              </div>
              <div>
                <dt>Flat observations</dt>
                <dd>{period.flat} / 20</dd>
              </div>
              <div>
                <dt>Missing dates</dt>
                <dd>{period.reported ? period.missing : "—"}</dd>
              </div>
            </dl>
            <p>
              {period.reported
                ? "Latest recorded paper campaign as of " +
                  eastern(period.reported) +
                  "."
                : "No paper campaign report is linked. Time spent backtesting does not count."}{" "}
              These are minimums. A complete calendar still needs an independent
              review.
            </p>
          </section>
          <section className="panel checks-list">
            <h2>
              {review.items.filter((i) => !i.met).length} of 17 requirements
              unmet
            </h2>
            <p>
              The review checks local records only. It cannot verify personal
              attestations. Your approval of an individual ticket is a separate
              step.
            </p>
            {Object.entries(groups).map(([category, label]) => {
              const items = review.items.filter((i) => i.category === category);
              return (
                <details key={category}>
                  <summary>
                    {label} · {items.filter((item) => !item.met).length} unmet
                  </summary>
                  {items.map((item) => (
                    <article key={item.key}>
                      <strong>
                        {item.met ? "Recorded" : "Missing"} · {item.requirement}
                      </strong>
                      <p>{item.evidence}</p>
                      {item.reference && (
                        <p>
                          Evidence {item.reference.slice(0, 12)} ·{" "}
                          {eastern(item.measured_at)}
                        </p>
                      )}
                    </article>
                  ))}
                </details>
              );
            })}
            <p>
              Checklist {review.checklist.slice(0, 12)} · Code{" "}
              {review.code_identity.slice(0, 12)}
            </p>
          </section>
        </>
      ) : (
        <p role="status">Checking the original capital requirements…</p>
      )}
    </div>
  );
}
