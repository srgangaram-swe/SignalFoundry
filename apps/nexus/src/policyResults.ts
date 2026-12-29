/** Projections of already validated, complete or explicitly interrupted runs. */
import {
  dayOf,
  TARGET,
  timingMethods,
  type Trial,
  type Method,
  type Fill,
} from "./policyData";

export const policyNames: Record<Method, string> = {
  cash: "Cash",
  passive: "Passive hold",
  momentum: "Momentum",
  boost: "Plain boosting",
  robust: "Robust boosting",
  forest: "Random forest",
  bag: "Bagged boosting",
  bag_q: "Bagged + Q-learning",
  bag_ppo: "Bagged + PPO",
  counts: "Bagged + counts",
  tone: "Bagged + counts + tone",
  immediate: "Buy immediately",
  midpoint: "Wait two minutes",
  q_timing: "Q-learning",
  ppo_timing: "PPO",
};

export const exceptions: Record<NonNullable<Fill["problem"]>, string> = {
  missing_entry: "Missing entry price",
  entry_limit: "Entry above $100",
  gap: "Missing minute before exit",
  exit_limit: "Exit above $100",
  loss_limit: "Reached the $25 loss limit",
  not_run: "Skipped after a failed trade",
};

export function outcome(trial: Trial) {
  const { totals, orders } = trial;
  if (!totals) return null;
  const { daily, net, costs } = totals;
  return {
    ...totals,
    idle: daily.length - new Set(orders.map(dayOf)).size,
    wins: daily.filter((v) => v > 0).length,
    goals: daily.filter((v) => v >= TARGET).length,
    doubled: net - costs,
    excludingBest: daily.length > 1 ? net - Math.max(...daily) : null,
  };
}

/** Same quantity, stock and exit. The net difference isolates the change in
 * purchase price and entry fee. No partial sample or empty schedule qualifies. */
export function shortfall(trial: Trial, immediate: Trial | undefined) {
  return immediate?.totals && trial.totals && trial.orders.length
    ? immediate.totals.net - trial.totals.net
    : null;
}

export function comparison(trials: readonly Trial[], timing: boolean) {
  const rows = trials
    .filter((t) => timingMethods.includes(t.method) === timing)
    .map((trial) => ({ trial, result: outcome(trial) }))
    .sort((a, b) =>
      a.result && b.result
        ? b.result.net - a.result.net
        : Number(!a.result) - Number(!b.result),
    );
  const active = rows.filter(
    ({ trial, result }) => result && trial.orders.length,
  );
  const best = active[0]?.result;
  return {
    rows,
    leaders: active
      .filter(({ result }) => result?.net === best?.net)
      .map(({ trial }) => policyNames[trial.method]),
    best,
    maxGoals: Math.max(0, ...rows.map(({ result }) => result?.goals ?? 0)),
    immediate: rows.find(({ trial }) => trial.method === "immediate")?.trial,
    extent: Math.max(...rows.map(({ result }) => Math.abs(result?.net ?? 0))),
  };
}
