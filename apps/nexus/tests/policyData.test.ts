import { describe, expect, it, vi } from "vitest";
import { ResearchClient, type PolicyReport } from "../src/api";
import {
  alignedPolicies,
  type Fill,
  type Method,
  type Trial,
} from "../src/policyData";
import { comparison, outcome, shortfall } from "../src/policyResults";
import { interrupted, policyFixture } from "./policyFixture";

const data = policyFixture();
const call = (value: unknown) =>
  new ResearchClient(vi.fn(async () => Response.json(value))).policies(
    new AbortController().signal,
  );

function trial(method: Method) {
  const row = data.trials.find((t) => t.method === method);
  if (!row) throw new Error("Incomplete fixture");
  return row;
}

function replace(method: Method, update: Partial<Trial>): PolicyReport {
  return {
    ...data,
    trials: data.trials.map((t) =>
      t.method === method ? { ...t, ...update } : t,
    ),
  };
}
function first(method: Method, update: Partial<Fill>) {
  return replace(method, {
    orders: trial(method).orders.map((p, i) =>
      i === 0 ? { ...p, ...update } : p,
    ),
  });
}

describe("frozen policy evidence", () => {
  it("posts an empty body to the fixed route and allows a DST change", async () => {
    const fetcher = vi.fn<typeof fetch>(async () => Response.json(data));
    const client = new ResearchClient(fetcher);
    expect(await client.policies(new AbortController().signal)).toEqual(data);
    expect(fetcher).toHaveBeenCalledWith(
      "/api/v1/policies",
      expect.objectContaining({
        method: "POST",
        mode: "same-origin",
        credentials: "omit",
        body: "{}",
      }),
    );
    const noNews = policyFixture({ news: false, count: 1 });
    expect(await call(noNews)).toEqual(noNews);
  });

  it("rejects unexpected authority, injected fields, and reordered or unpaired samples", async () => {
    const fit = data.refits[0];
    if (!fit) throw new Error("No refit");
    for (const change of [
      { order_authorized: true },
      { headlines: ["<script>"] },
      { build: "z".repeat(64) },
      { symbols: ["AAA", "AAA", "CCC"] },
      { days: data.days.toReversed() },
      { hindsight: [12] },
      { backend: "xgboost" },
      { hindsight: [null, null] },
      { hindsight: [0.04, 0.04] },
      { days: ["2026-03-07", "2026-03-09"] },
      { days: ["2026-02-30", "2026-03-09"] },
      { events: null },
      { scored: null },
      { scored: 6 },
      { events: 0, scored: 0 },
      ...[
        { ppo_kl: 0.021 },
        { ppo_updates: 49 },
        { q_observed: 91 },
        { episodes: 217 },
        { examples: 541 },
        { at: "2026-03-06T14:50:00.000001Z" },
      ].map((patch) => ({
        refits: [{ ...fit, ...patch }, ...data.refits.slice(1)],
      })),
      { refits: data.refits.slice(1) },
      { refits: [{ ...fit, through: fit.at }, ...data.refits.slice(1)] },
      {
        refits: [
          { ...fit, at: "2026-03-06T13:50:00Z" },
          ...data.refits.slice(1),
        ],
      },
      { trials: data.trials.toReversed() },
      { scores: data.scores.toReversed() },
      { trials: data.trials.filter((t) => t.method !== "bag") },
      { trials: data.trials.filter((t) => t.method !== "tone") },
      { scores: data.scores.slice(0, -1) },
      ...[
        { rows: 52 },
        { ranked_slots: 18 },
        { ranked_slots: 19 },
        { rank_correlation: null },
      ].map((edit) => ({
        scores: data.scores.map((s, i) => (i ? s : { ...s, ...edit })),
      })),
    ])
      await expect(call({ ...data, ...change })).rejects.toMatchObject({
        code: "invalid_response",
      });
  });

  it("keeps only observed prices for each interruption", () => {
    const examples: [Partial<Fill>, Partial<Fill>][] = [
      [{ problem: "missing_entry" }, { buy: 10 }],
      [{ problem: "entry_limit", buy: 101 }, { buy: 100 }],
      [{ problem: "gap", buy: 10 }, { low: 9 }],
      [{ problem: "exit_limit", buy: 80, sell: 101, low: 80 }, { sell: 100 }],
      [{ problem: "loss_limit", buy: 40, sell: 41, low: 14 }, { low: 39 }],
      [{ problem: "loss_limit", buy: 40, sell: 41, low: 14 }, { sell: null }],
    ];
    for (const [valid, invalid] of examples) {
      expect(alignedPolicies(first("momentum", valid))).toBe(true);
      expect(alignedPolicies(first("momentum", { ...valid, ...invalid }))).toBe(
        false,
      );
    }
  });

  it("rejects bad prices, loss breaches, skipped orders and partial rankings", () => {
    const bag = trial("bag"),
      momentum = trial("momentum");
    if (!bag.totals) throw new Error("Missing totals");
    for (const altered of [
      replace("cash", { orders: bag.orders }),
      replace("passive", { orders: [] }),
      first("passive", { symbol: "BBB" }),
      first("midpoint", { delay: 1 }),
      first("boost", { delay: 1 }),
      first("momentum", { problem: "not_run" }),
      first("momentum", { net: 0 }),
      replace("momentum", {
        orders: [
          ...momentum.orders.slice(0, 1),
          ...trial("immediate").orders.slice(-1),
        ],
      }),
      replace("momentum", { totals: bag.totals }),
      replace("boost", { totals: null }),
      first("immediate", { slot: 1 }),
      first("bag", { slot: 18 }),
      first("bag", { symbol: "QQQ" }),
      first("bag", { buy: null }),
      first("bag", { sell: null }),
      first("bag", { net: null }),
      first("bag", { low: null }),
      first("bag", { low: 41 }),
      first("bag", { sell: 101 }),
      first("bag", { net: 11 }),
      first("bag", { low: 10 }),
    ])
      expect(alignedPolicies(altered)).toBe(false);
    for (const change of [
      { daily: [10.91] },
      { daily: [0, 10.91] },
      { exposed: 29 },
      { gross: 11.01 },
      { costs: 0.08 },
      { net: 10.92 },
      { drawdown: -0.01 },
    ])
      expect(
        alignedPolicies(
          replace("bag", { totals: { ...bag.totals, ...change } }),
        ),
      ).toBe(false);
  });

  it("requires the same stock, slot, exit and original schedule in each timing arm", () => {
    const skipped = interrupted("bag_q", [0], "BBB");
    expect(
      alignedPolicies(
        replace("bag_q", {
          ...skipped,
          orders: skipped.orders.map((p) => ({ ...p, delay: 1 })),
        }),
      ),
    ).toBe(true);
    const differentExit = trial("forest");
    expect(
      alignedPolicies(
        replace("bag_q", {
          totals: differentExit.totals,
          orders: differentExit.orders.map((p) => ({ ...p, slot: 0 })),
        }),
      ),
    ).toBe(false);
    for (const report of [
      replace("immediate", { orders: [] }),
      replace("bag_q", { orders: [], totals: trial("cash").totals }),
      first("bag_q", { symbol: "AAA" }),
      first("bag_q", { slot: 1 }),
      first("bag_q", { low: 39.41 }),
      first("bag_ppo", { low: 39.4 }),
      first("midpoint", { low: 9.92 }),
      first("ppo_timing", { low: 9.95 }),
      first("ppo_timing", { symbol: "CCC" }),
      replace("bag_ppo", skipped),
      replace("bag_ppo", { ...skipped, method: "bag_ppo" }),
    ])
      expect(alignedPolicies(report)).toBe(false);
  });
});

it("separates equal-dollar outcomes from idle days, fees and matched shortfall", () => {
  expect(outcome(trial("bag"))).toMatchObject({
    wins: 1,
    idle: 1,
    goals: 1,
    excludingBest: 0,
    doubled: 10.82,
  });
  expect(outcome(trial("momentum"))).toBeNull();
  expect(outcome(trial("passive"))).toMatchObject({
    idle: 0,
    wins: 0,
    goals: 0,
    drawdown: -0.04,
  });
  const selection = comparison(data.trials, false);
  expect(selection.leaders).toEqual(["Bagged + Q-learning"]);
  expect(selection.rows.at(-1)?.result).toBeNull();
  const timing = comparison(data.trials, true);
  expect(timing.rows).toHaveLength(4);
  expect(timing.leaders).toEqual(["Q-learning"]);
  expect(shortfall(trial("q_timing"), timing.immediate)).toBeCloseTo(-1.8018);
  expect(shortfall(trial("midpoint"), timing.immediate)).toBeCloseTo(0.9009);
  expect(shortfall(trial("ppo_timing"), undefined)).toBeNull();
  expect(shortfall(trial("momentum"), timing.immediate)).toBeNull();
  expect(shortfall(trial("cash"), timing.immediate)).toBeNull();
});
