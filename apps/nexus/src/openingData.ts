import type { PolicyReport, PolicyHistory } from "./api";
import { alignedPolicies } from "./policyData";
import { alignedTechnical, technicalNames } from "./technicalData";

export type StudyWindow = PolicyHistory["windows"][number];
export type Morning = NonNullable<PolicyReport["opening"]>[number];
export type Early = Morning["orders"][number];
const morningNames = {
  early_hold: "Morning hold",
  range: "Breakout",
  volume: "Breakout + volume",
  common: "Common mean",
  graph: "Smoothed states",
};
export const openingNames: Record<Early["method"], string> = {
  ...morningNames,
  ...technicalNames,
};
const order = Object.keys(morningNames);
const equal = (x: number, y: number) => Math.abs(x - y) < 1e-8;

function valid(
  order: Early,
  prior: number,
  prices: Map<string, number>,
  stocks: readonly string[],
  ceiling: number,
) {
  const { method, trade: t, outcome, net } = order;
  const breakout = method === "range" || method === "volume";
  if (!t) {
    if (outcome === "idle" || outcome === "no_break")
      return (
        net === 0 && method !== "early_hold" && (outcome === "idle" || breakout)
      );
    return net === null && ["entry_limit", "gap", "not_run"].includes(outcome);
  }
  if (
    !stocks.includes(t.symbol) ||
    (method === "early_hold" && t.symbol !== stocks[0]) ||
    t.buy > 100 ||
    t.low > Math.min(t.buy, t.sell)
  )
    return false;
  if (breakout) {
    if (
      t.relative === null ||
      (method === "volume" && t.relative < 1) ||
      t.entry < 7 ||
      t.exit < t.entry + 2 ||
      t.stop === null ||
      t.stop >= t.buy ||
      (t.stopped ? t.low > t.stop : t.exit !== 380)
    )
      return false;
  } else if (
    t.entry !== (method in technicalNames ? 61 : 6) ||
    t.exit !== 380 ||
    t.stopped ||
    t.stop !== null ||
    t.relative !== null
  )
    return false;
  for (const [minute, price] of [
    [t.entry, t.buy],
    [t.exit, t.sell],
  ] as const) {
    const key = t.symbol + "@" + String(minute);
    if (prices.has(key) && prices.get(key) !== price) return false;
    prices.set(key, price);
  }
  if (t.sell > 100) return outcome === "exit_limit" && net === null;
  const cash = t.sell * 0.999 - t.buy * 1.001;
  const low = Math.min(prior, 0) + Math.min(t.low - t.buy * 1.001, cash);
  if (cash > ceiling + 1e-8) return false;
  if (outcome === "loss_limit") return low <= -25 + 1e-8 && net === null;
  return (
    outcome === "closed" && low > -25 - 1e-8 && net !== null && equal(net, cash)
  );
}

/** Match the fixed daily schedule and recompute the cost of both legs. */
export function alignedOpenings(d: PolicyReport) {
  if (d.opening && d.technical) return false;
  const a = d.opening ?? d.technical;
  if (!a) return true;
  const n = d.symbols.length;
  if (
    a.length !== d.days.length ||
    a.reduce((s, x) => s + x.missing, 0) > d.missing_minutes
  )
    return false;
  const previous = new Map<string, number>();
  for (const day of a) {
    if (
      day.train.rows < 30 ||
      day.train.rows > 20 * n ||
      (day.test && day.test.rows > n) ||
      day.missing > 390 * n ||
      ("signals" in day
        ? !alignedTechnical(day, d.symbols)
        : day.orders.length !== order.length)
    )
      return false;
    const prices = new Map<string, number>();
    for (const [i, item] of day.orders.entries()) {
      const prior = previous.get(item.method) ?? 0;
      if (
        (d.opening && item.method !== order[i]) ||
        (item.outcome === "not_run") !== Number.isNaN(prior) ||
        !valid(item, prior, prices, d.symbols, day.observed)
      )
        return false;
      previous.set(item.method, item.net === null ? NaN : prior + item.net);
    }
  }
  return true;
}

function sameStudy(a: PolicyReport, b: PolicyReport) {
  return (
    a.source === b.source &&
    a.build === b.build &&
    a.backend === b.backend &&
    a.symbols.join(",") === b.symbols.join(",") &&
    a.worker.package === b.worker.package &&
    a.worker.python === b.worker.python &&
    a.worker.numpy === b.worker.numpy &&
    a.worker.sklearn === b.worker.sklearn &&
    a.worker.xgboost === b.worker.xgboost
  );
}

/** No overlap, even between the development, reserved and later windows. */
export function alignedHistory(data: PolicyHistory) {
  const ref = data.windows[0]?.blocks[0];
  if (!ref) return false;
  const seen = new Set<string>();
  let through = "";
  for (const w of data.windows) {
    const origin = w.blocks[0];
    if (
      !origin ||
      (w.purpose === "example") !== (ref.source === "fixture") ||
      (ref.source === "historical" &&
        ((w.purpose === "opening") !== Boolean(origin.opening) ||
          (w.purpose === "technical") !== Boolean(origin.technical)))
    )
      return false;
    for (const panel of w.blocks) {
      if (
        !sameStudy(panel, ref) ||
        !alignedPolicies(panel) ||
        !alignedOpenings(panel) ||
        (panel.events === null) !== (origin.events === null) ||
        Boolean(panel.opening) !== Boolean(origin.opening) ||
        Boolean(panel.technical) !== Boolean(origin.technical) ||
        panel.days.length !== origin.days.length ||
        (panel.days[0] ?? "") <= through ||
        seen.has(panel.plan_digest) ||
        seen.size >= 96
      )
        return false;
      through = panel.days.at(-1) ?? "";
      seen.add(panel.plan_digest);
    }
  }
  return true;
}
