import type { PolicyReport } from "./api";
import { basis, money } from "./ModelResults";
import { change, eastern } from "./performance";
import { SLOTS } from "./policyData";
import { policyNames } from "./policyResults";
import { PolicyTable } from "./PolicyLedger";

export function PolicyForecasts({ data }: { data: PolicyReport }) {
  return (
    <>
      <section className="panel">
        <h2>How close were the forecasts?</h2>
        <p>
          The models predict 30-minute returns. Predicting no change missed by{" "}
          <strong>{basis(data.zero_mae)}</strong> on average. A lower mean
          absolute error (MAE) is better. One basis point (bp) is 0.01%.
        </p>
        <PolicyTable name="Forecast accuracy">
          <thead>
            <tr>
              <th>Model</th>
              <th>Test MAE</th>
              <th>Training MAE</th>
              <th>Test examples</th>
              <th>Rank correlation</th>
              <th>Ranked slots</th>
            </tr>
          </thead>
          <tbody>
            {data.scores.map((score) => (
              <tr key={score.method}>
                <th scope="row">{policyNames[score.method]}</th>
                <td>
                  <b>{basis(score.mae)}</b>
                </td>
                <td>{basis(score.train_mae)}</td>
                <td>{score.rows}</td>
                <td>{score.rank_correlation?.toFixed(3) ?? "Unavailable"}</td>
                <td>
                  {score.ranked_slots} of {SLOTS * data.days.length}
                </td>
              </tr>
            ))}
          </tbody>
        </PolicyTable>
        <p>
          Rank correlation compares predicted and actual stock order. A value
          near +1 means they agree and −1 means the order is reversed. The
          average includes only slots with at least three stocks and variation
          in both rankings.
        </p>
        <p className="takeaway">
          Probability calibration is unavailable because these forecasts
          estimate returns. Neither a small error nor a good ranking establishes
          a profit after costs.
        </p>
      </section>
      <section className="panel">
        <h2>Did news change the ranking?</h2>
        {data.events === null ? (
          <p>
            No news data in this profile. Counts and sentiment were unevaluated.
          </p>
        ) : (
          <>
            <p>
              {data.events} event records · {data.scored} with tone. Compare net
              earnings from bagged boosting on the same test observations.
            </p>
            <dl className="desk-totals news-net">
              {(["bag", "counts", "tone"] as const).map((key) => {
                const net =
                  data.trials.find((row) => row.method === key)?.totals?.net ??
                  null;
                return (
                  <div key={key}>
                    <dt>{policyNames[key]}</dt>
                    <dd className={change(net)}>
                      {net === null ? "Unranked" : money(net)}
                    </dd>
                  </div>
                );
              })}
            </dl>
            <p>
              Counts cover the prior 24 hours. A record enters five minutes
              after publication or the latest revision, whichever is later. The
              model counts all records for a stock and how many have a single
              company match. Only the latter contribute tone.
            </p>
            <p>
              {data.source === "fixture"
                ? "This synthetic study uses simulated tone scores."
                : "The DistilBERT transformer learned sentiment from general English movie reviews (SST-2). Financial language can differ."}{" "}
              Missing stories, revisions and the choice of stocks can bias
              results. No coverage can look like neutral tone, so the model also
              sees counts.
            </p>
          </>
        )}
      </section>
      <details className="panel">
        <summary>Inspect the {data.refits.length} model fits</summary>
        <p>
          Every two hours the worker trains again on completed outcomes. Q
          states are distinct combinations of market conditions and time
          observed during training. PPO uses clipped updates. Its largest
          accepted change in action probabilities is measured by KL divergence.
          Reward is from the last training simulation.
        </p>
        <PolicyTable name="Training cutoffs and diagnostics">
          <thead>
            <tr>
              <th>Fit time</th>
              <th>Trained through</th>
              <th>Examples</th>
              <th>Episodes</th>
              <th>Q states</th>
              <th>PPO updates</th>
              <th>Max KL</th>
              <th>Reward</th>
            </tr>
          </thead>
          <tbody>
            {data.refits.map((fit) => (
              <tr key={fit.at}>
                <th scope="row">{eastern(fit.at)}</th>
                <td>{eastern(fit.through)}</td>
                <td>{fit.examples}</td>
                <td>{fit.episodes}</td>
                <td>{fit.q_observed}</td>
                <td>{fit.ppo_updates}</td>
                <td>{fit.ppo_kl.toFixed(5)}</td>
                <td>{basis(fit.reward_bps)}</td>
              </tr>
            ))}
          </tbody>
        </PolicyTable>
      </details>
    </>
  );
}
