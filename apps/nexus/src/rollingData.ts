/** Browser checks and prefix-only metrics. Execution stays inside the worker. */
import type { RollingReport } from "./api";

export type Point = RollingReport["points"][number];
type Fit = RollingReport["experiments"][number];
type Path = Fit["path"];
type Method = Fit["model"] | "band" | "recheck";
export type Horizon = 5 | 30;
export const names: Record<Method, string> = {
  momentum: "Momentum",
  neural: "Neural net",
  histogram: "Histogram boosting",
  q_learning: "Q-learning",
  xgboost: "XGBoost",
  catboost: "CatBoost",
  recheck: "Recheck entry signal",
  band: "Hold while positive",
};
const close = (a: number, b: number) =>
  Math.abs(a - b) <= 1e-7 * Math.max(1, Math.abs(b));

function gridOk(d: RollingReport, minutes: Horizon) {
  const grid = minutes === 5 ? d : d.longer;
  let cursor = 0;
  for (const block of grid.blocks) {
    const p = grid.points[cursor];
    if (
      !p ||
      block.first !== cursor ||
      block.at !== d.times[p.opened] ||
      Date.parse(block.at) <= Date.parse(block.trained_through)
    )
      return false;
    cursor += block.count;
  }
  if (cursor !== grid.points.length) return false;
  const expected = d.dates.flatMap((day) => {
    const starts: number[] = [];
    for (let i = day.first + 21; i + minutes <= day.last - 9; i += 5)
      starts.push(i);
    return starts;
  });
  return (
    expected.length === cursor &&
    grid.points.every(
      (p, i) =>
        p.opened === expected[i] &&
        close(
          p.actual_bps,
          10000 *
            ((d.prices[p.opened + minutes] ?? 0) / (d.prices[p.opened] ?? 0) -
              1),
        ),
    )
  );
}

function pathOk(d: RollingReport, path: Path, minutes: Horizon) {
  const n = d.prices.length;
  let prior = 0,
    costs = 0;
  for (const trade of path.deals) {
    const a = d.prices[trade.opened],
      b = d.prices[trade.closed];
    if (
      a === undefined ||
      b === undefined ||
      trade.opened <= prior ||
      trade.closed <= trade.opened ||
      (minutes === 30 && trade.closed - trade.opened > 30) ||
      !close(trade.gross, b - a) ||
      !close(trade.fee, ((a + b) * d.fee_bps) / 10000) ||
      !close(trade.net, trade.gross - trade.fee) ||
      trade.cumulative !== path.values[trade.closed] ||
      !close(trade.cumulative, trade.net + (path.values[prior] ?? 0))
    )
      return false;
    costs += trade.fee;
    prior = trade.closed;
  }
  return (
    path.values.length === n &&
    path.daily.length === d.dates.length &&
    close(costs, path.costs) &&
    path.decisions === (minutes === 5 ? d.points : d.longer.points).length &&
    path.daily.every((day, i) => {
      const span = d.dates[i];
      return (
        span !== undefined &&
        day.reached === day.pct >= 5 &&
        close(
          day.opening_equity,
          d.starting_equity + (path.values[span.first] ?? 0),
        ) &&
        close(day.net, day.gross - day.costs) &&
        close(day.pct, (100 * day.net) / day.opening_equity) &&
        close(
          day.opening_equity + day.net,
          d.starting_equity + (path.values[span.last] ?? 0),
        )
      );
    })
  );
}

export function alignedStudy(d: RollingReport) {
  const models: Fit["model"][] = ["neural", "histogram", "q_learning"];
  const legacy = d.version === "rolling-1";
  if (
    legacy !== (d.worker == null) ||
    (!legacy && d.unavailable.includes("catboost")) ||
    new Set(d.unavailable).size !== d.unavailable.length
  )
    return false;
  const optional = legacy
    ? (["xgboost", "catboost"] as const)
    : (["xgboost"] as const);
  for (const key of optional)
    if (!d.unavailable.includes(key)) models.push(key);
  const expected = new Set([
    "momentum-own",
    ...models.flatMap((name) => [name + "-own", name + "-peers"]),
  ]);
  const policies = new Set([
    "recheck-own",
    "recheck-peers",
    "band-own",
    "band-peers",
  ]);
  return (
    new Set([d.symbol, ...d.peers]).size === 3 &&
    d.times.length === d.prices.length &&
    d.dates.at(-1)?.last === d.times.length - 1 &&
    d.dates.every(
      (day, i) =>
        day.last > day.first && day.first === (d.dates[i - 1]?.last ?? -1) + 1,
    ) &&
    d.times.every(
      (time, i) =>
        Date.parse(time) > Date.parse(d.times[i - 1] ?? "1970-01-01"),
    ) &&
    gridOk(d, 5) &&
    gridOk(d, 30) &&
    d.experiments.length === expected.size &&
    d.experiments.every(
      (v) =>
        expected.delete(v.model + "-" + v.features) &&
        v.long_targets.length === d.points.length &&
        (v.forecasts_bps === null
          ? ["q_learning", "momentum"].includes(v.model)
          : v.forecasts_bps.length === d.points.length) &&
        pathOk(d, v.path, 5),
    ) &&
    d.longer.policies.every(
      (v) =>
        policies.delete(v.exit_rule + "-" + v.features) &&
        pathOk(d, v.path, 30),
    )
  );
}

export function bookAt(data: RollingReport, path: Path, end: number) {
  const closed = path.deals.filter((t) => t.closed <= end);
  const held = path.deals.find((t) => t.opened <= end && t.closed > end);
  const total = path.values[end] ?? 0;
  const realized = closed.at(-1)?.cumulative ?? 0;
  const fees =
    closed.reduce((n, d) => n + d.fee, 0) +
    (held ? ((data.prices[held.opened] ?? 0) * data.fee_bps) / 10000 : 0);
  const turnover = (fees * 10000) / data.fee_bps;
  let peak = 0,
    drawdown = 0;
  for (const v of path.values.slice(0, end + 1)) {
    peak = Math.max(peak, v);
    drawdown = Math.min(drawdown, v - peak);
  }
  return {
    closed,
    held,
    total,
    realized,
    fees,
    drawdown,
    gross: total + fees,
    stress: total - fees,
    breakEven: turnover === 0 ? null : (10000 * (total + fees)) / turnover,
    active: held !== undefined || closed.length > 0,
  };
}

export const mean = (v: readonly number[]) =>
  v.reduce((n, a) => n + a, 0) / v.length;
export function error(
  actual: readonly number[],
  estimate: readonly number[] | null,
) {
  if (!estimate || actual.length === 0) return null;
  return mean(actual.map((a, i) => Math.abs(a - (estimate[i] ?? 0))));
}
export function compareAt(d: RollingReport, end: number, horizon: Horizon) {
  const sample = horizon === 5 ? d : d.longer;
  const actual = sample.points
    .filter((p) => p.opened + horizon <= end)
    .map((p) => p.actual_bps);
  const trials =
    horizon === 5
      ? d.experiments.map((v) => ({
          name: v.model,
          features: v.features,
          path: v.path,
          forecast: v.forecasts_bps,
        }))
      : d.longer.policies.map((v) => ({
          name: v.exit_rule,
          features: v.features,
          path: v.path,
          forecast: d.longer.points.map((p) => mean(p[v.features])),
        }));
  const rows = trials
    .map((v) => ({
      ...v,
      ...bookAt(d, v.path, end),
      id: v.name + "-" + v.features,
      mae: error(actual, v.forecast),
    }))
    .sort(
      (a, b) =>
        Number(b.active) - Number(a.active) ||
        b.total - a.total ||
        a.id.localeCompare(b.id),
    );
  return {
    rows,
    count: actual.length,
    naive: actual.length ? mean(actual.map(Math.abs)) : null,
  };
}
export type Results = ReturnType<typeof compareAt>;
export type Rated = Results["rows"][number];

export function bandStats(
  points: readonly Point[],
  method: "SVR" | "Prior 20 min" | "Last close",
) {
  let below = 0,
    above = 0,
    either = 0,
    width = 0;
  for (const p of points) {
    const half = (p.resistance - p.support) / 2;
    const a =
      method === "SVR"
        ? p.support
        : method === "Last close"
          ? p.reference - half
          : p.previous_low;
    const b =
      method === "SVR"
        ? p.resistance
        : method === "Last close"
          ? p.reference + half
          : p.previous_high;
    if (p.low < a || p.high > b) either++;
    if (p.low < a) below++;
    if (p.high > b) above++;
    width += (10000 * (b - a)) / p.reference;
  }
  return {
    below,
    above,
    either,
    width: points.length ? width / points.length : null,
  };
}
