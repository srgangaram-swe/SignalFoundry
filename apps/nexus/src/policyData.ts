/** Integrity checks for the frozen study. Model decisions belong to the worker. */
import type { PolicyReport } from "./api";

export type Trial = PolicyReport["trials"][number];
export type Method = Trial["method"];
export type Fill = Trial["orders"][number];
export const SLOTS = 9;
export const TARGET = 10;
const ORDER_CAP = 100;
const LOSS_LIMIT = 25;
export const timingMethods: readonly Method[] = [
  "immediate",
  "midpoint",
  "q_timing",
  "ppo_timing",
];
const core = ["boost", "robust", "forest", "bag"];
const learnedDelay = ["bag_q", "bag_ppo", "q_timing", "ppo_timing"];
const easternClock = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  hourCycle: "h23",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});

export const dayOf = (fill: Fill) => Math.floor(fill.slot / SLOTS);
export const arrival = (slot: number) => 9 * 60 + 51 + (slot % SLOTS) * 40;
export const holding = (method: Method) => (method === "passive" ? 350 : 30);
export const clock = (minute: number) =>
  [Math.floor(minute / 60), minute % 60]
    .map((v) => String(v).padStart(2, "0"))
    .join(":");

function calendar(d: PolicyReport) {
  const daysValid = d.days.every((day, i) => {
    const date = new Date(day);
    return (
      day > (d.days[i - 1] ?? "") &&
      date.getUTCDay() >= 1 &&
      date.getUTCDay() <= 5 &&
      date.toISOString().startsWith(day)
    );
  });
  return (
    daysValid &&
    d.refits.length === 3 * d.days.length &&
    d.refits.every((fit, i) => {
      const at = new Date(fit.at),
        through = new Date(fit.through);
      // These intraday fits always land on the same UTC and Eastern date.
      return (
        through < at &&
        through.toISOString().startsWith(fit.through.slice(0, 10)) &&
        fit.at.slice(0, 10) === d.days[Math.floor(i / 3)] &&
        /^(?:\.0+)?Z$/u.test(fit.at.slice(19)) &&
        easternClock.format(at) === clock(arrival(i * 3) - 1) + ":00" &&
        fit.episodes <= fit.examples &&
        fit.examples <= (20 * SLOTS + (i % 3) * 3) * d.symbols.length &&
        fit.ppo_kl <= 0.02 &&
        fit.ppo_updates <= 48 &&
        fit.q_observed <= 5 * Math.min(18, fit.episodes)
      );
    })
  );
}

const close = (a: number, b: number) => Math.abs(a - b) <= 1e-8;

/** A failed order must carry exactly the observations available at the stop. */
function interruption(
  { problem, buy, sell, low }: Fill,
  prior: number,
  rate: number,
) {
  if (problem === "missing_entry" || problem === "not_run")
    return buy === null && sell === null && low === null;
  if (problem === "entry_limit" || problem === "gap")
    return (
      buy !== null &&
      buy > ORDER_CAP === (problem === "entry_limit") &&
      sell === null &&
      low === null
    );
  if (
    buy === null ||
    sell === null ||
    low === null ||
    buy > ORDER_CAP ||
    low > Math.min(buy, sell)
  )
    return false;
  if (problem === "exit_limit") return sell > ORDER_CAP;
  const proceeds = Math.min(low, sell * (1 - rate)) - buy * (1 + rate);
  return sell <= ORDER_CAP && prior + proceeds <= -LOSS_LIMIT + 1e-10;
}

function validTrial({ method, orders, totals }: Trial, d: PolicyReport) {
  if (method === "cash" && orders.length) return false;
  if (
    method === "passive" &&
    (orders.length !== d.days.length ||
      orders.some((p, i) => p.slot !== i * SLOTS || p.symbol !== d.symbols[0]))
  )
    return false;
  const daily = d.days.map(() => 0);
  const rate = d.fee_bps / 10000;
  let previous = -1,
    gross = 0,
    costs = 0,
    exposed = 0,
    failed = false;
  for (const order of orders) {
    const { slot, symbol, delay, buy, sell, low, net, problem } = order;
    const i = dayOf(order),
      today = daily[i];
    if (
      today === undefined ||
      slot <= previous ||
      !d.symbols.includes(symbol) ||
      (!learnedDelay.includes(method) &&
        delay !== (method === "midpoint" ? 2 : 0))
    )
      return false;
    previous = slot;
    const prior =
      Math.min(
        0,
        daily.slice(0, i).reduce((a, b) => a + b, 0),
      ) + today;
    if (problem) {
      if (
        failed !== (problem === "not_run") ||
        net !== null ||
        !interruption(order, prior, rate)
      )
        return false;
      failed = true;
      continue;
    }
    if (
      failed ||
      buy === null ||
      sell === null ||
      low === null ||
      net === null ||
      low > Math.min(buy, sell) ||
      Math.max(buy, sell) > ORDER_CAP
    )
      return false;
    const fee = (buy + sell) * rate;
    if (
      !close(net, sell - buy - fee) ||
      prior + Math.min(low - buy * (1 + rate), net) <= -LOSS_LIMIT
    )
      return false;
    daily[i] = today + net;
    gross += sell - buy;
    costs += fee;
    exposed += holding(method) - delay;
  }
  if (!totals) return failed;
  let sum = 0,
    peak = 0,
    worst = 0;
  for (const amount of daily) {
    sum += amount;
    peak = Math.max(peak, sum);
    worst = Math.min(worst, sum - peak);
  }
  return (
    !failed &&
    exposed === totals.exposed &&
    close(gross, totals.gross) &&
    close(costs, totals.costs) &&
    close(gross - costs, totals.net) &&
    close(worst, totals.drawdown) &&
    totals.daily.length === daily.length &&
    totals.daily.every((v, i) => {
      const bound = d.hindsight[i];
      return (
        close(v, Number(daily[i])) &&
        (method === "passive" || bound == null || v <= bound + 1e-8)
      );
    })
  );
}

/** Delaying the buy shortens the observed interval from the left. */
function compatibleLows(a: Fill, b: Fill) {
  if (a.low === null || b.low === null) return true;
  if (a.delay === b.delay) return a.low === b.low;
  return a.delay < b.delay ? a.low <= b.low : a.low >= b.low;
}

/** Preserve even failed purchases in the paired sample. A fixed exit must
 * have the same price in both methods whenever both observations exist. */
function matched(reference: Trial, trial: Trial) {
  return (
    reference.orders.length === trial.orders.length &&
    trial.orders.every((order, i) => {
      const parent = reference.orders[i];
      return (
        parent?.slot === order.slot &&
        parent.symbol === order.symbol &&
        compatibleLows(parent, order) &&
        (order.sell === null ||
          parent.sell === null ||
          order.sell === parent.sell) &&
        (order.delay !== parent.delay ||
          parent.buy === order.buy ||
          order.problem === "not_run" ||
          parent.problem === "not_run")
      );
    })
  );
}

function paired(trials: readonly Trial[], methods: readonly Method[]) {
  const group = trials.filter((row) => methods.includes(row.method));
  // Compare all pairs, including two delayed buyers when the reference failed.
  return group.every((a, i) => group.slice(0, i).every((b) => matched(a, b)));
}

/** Called only after the generated schema guard has checked all fields. */
export function alignedPolicies(d: PolicyReport) {
  const extra = d.events === null ? [] : ["counts", "tone"];
  const methods = [
    "cash",
    "passive",
    "momentum",
    ...core,
    "bag_q",
    "bag_ppo",
    ...extra,
    ...timingMethods,
  ];
  const forecasts = [...core, ...extra];
  const slots = d.days.length * SLOTS;
  const immediate = d.trials.find((row) => row.method === "immediate");
  return (
    calendar(d) &&
    (d.backend === "xgboost") === (d.worker.xgboost !== null) &&
    d.hindsight.length === d.days.length &&
    d.hindsight.filter((v) => v === null).length <= d.missing_minutes &&
    immediate?.orders.length === slots &&
    new Set(d.symbols).size === d.symbols.length &&
    d.events !== 0 &&
    (d.events === null
      ? d.scored === null
      : d.scored !== null && d.scored <= d.events) &&
    forecasts.length === d.scores.length &&
    d.scores.every(
      (s, i) =>
        s.method === forecasts[i] &&
        s.rows === d.scores[0]?.rows &&
        s.rows <= slots * d.symbols.length &&
        s.ranked_slots <= slots &&
        3 * s.ranked_slots <= s.rows &&
        (s.rank_correlation === null) === (s.ranked_slots === 0),
    ) &&
    d.trials.length === methods.length &&
    d.trials.every(
      (row, i) => row.method === methods[i] && validTrial(row, d),
    ) &&
    paired(d.trials, timingMethods) &&
    paired(d.trials, ["bag", "bag_q", "bag_ppo"])
  );
}
