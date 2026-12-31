/** Synthetic marks. The two sessions straddle the US daylight-saving change. */
import type { PolicyReport } from "../src/api";
import type { Fill, Method, Trial } from "../src/policyData";

const testDates = ["2026-03-06", "2026-03-09"];

export function interrupted(
  method: Method,
  slots: number[],
  symbol = "AAA",
): Trial {
  return {
    method,
    totals: null,
    orders: slots.map((slot, i) => ({
      slot,
      symbol,
      delay: 0,
      buy: null,
      sell: null,
      low: null,
      net: null,
      problem: i === 0 ? "missing_entry" : "not_run",
    })),
  };
}

export function policyFixture({ news = true, count = 2 } = {}): PolicyReport {
  const days = testDates.slice(0, count);
  const refits = days.flatMap((day, i) =>
    [0, 2, 4].map((offset) => ({
      at: day + "T" + String(14 + offset - i) + ":50:00Z",
      through: offset
        ? day + "T" + String(14 + offset - i) + ":41:00Z"
        : i
          ? "2026-03-06T20:41:00Z"
          : "2026-03-05T20:41:00Z",
      examples: 216,
      episodes: 216,
      ppo_kl: 0.005,
      ppo_updates: 40,
      q_observed: 75,
      reward_bps: 1.2,
    })),
  );

  // Each example either gains on one day or loses the same amount every day.
  function row(
    method: Method,
    symbol: string,
    slots: number[],
    buy: number,
    sell: number,
    delay = 0,
  ): Trial {
    const net = sell - buy - (buy + sell) / 1000;
    const orders: Fill[] = slots.map((slot) => ({
      slot,
      symbol,
      delay,
      buy,
      sell,
      low: Math.min(buy, sell, symbol === "AAA" ? 9.9 : 39.42),
      net,
      problem: null,
    }));
    return {
      method,
      orders,
      totals: {
        gross: (sell - buy) * slots.length,
        costs: ((buy + sell) * slots.length) / 1000,
        net: net * slots.length,
        drawdown: Math.min(0, net * slots.length),
        exposed: ((method === "passive" ? 350 : 30) - delay) * slots.length,
        daily: days.map((_, i) =>
          slots
            .filter((s) => Math.floor(s / 9) === i)
            .reduce((sum) => sum + net, 0),
        ),
      },
    };
  }

  const all = Array.from({ length: 9 * days.length }, (_, i) => i);
  const methods: Method[] = ["boost", "robust", "forest", "bag"];
  if (news) methods.push("counts", "tone");
  return {
    version: "policy-lab-1",
    environment: "offline-simulation",
    order_authorized: false,
    source: "fixture",
    backend: "histogram",
    seed: 17,
    starting_cash: 500,
    fee_bps: 10,
    plan_digest: "a".repeat(64),
    build: "b".repeat(64),
    worker: {
      package: "c".repeat(64),
      python: "3.13",
      numpy: "2.5.1",
      sklearn: "1.9.0",
      xgboost: null,
    },
    symbols: ["AAA", "BBB", "CCC"],
    days,
    missing_minutes: 1,
    opening: null,
    technical: null,
    hindsight: days.map((_, i) => (i === days.length - 1 ? null : 14.2)),
    events: news ? 5 : null,
    scored: news ? 3 : null,
    zero_mae: 25.25,
    refits,
    scores: methods.map((method, i) => ({
      method,
      mae: 20 + i,
      train_mae: 12 + i,
      rows: all.length * 3 - 1,
      rank_correlation: i === 1 ? null : 0.23,
      ranked_slots: i === 1 ? 0 : all.length - 1,
    })),
    trials: [
      row("cash", "AAA", [], 0, 0),
      row(
        "passive",
        "AAA",
        days.map((_, i) => i * 9),
        10,
        10,
      ),
      interrupted("momentum", [all.length - 2, all.length - 1], "CCC"),
      row("boost", "CCC", [0], 12, 11),
      row("robust", "AAA", [], 0, 0),
      row("forest", "BBB", [2], 40, 42),
      row("bag", "BBB", [0], 39.5, 50.5),
      row("bag_q", "BBB", [0], 39.42, 50.5, 5),
      row("bag_ppo", "BBB", [0], 39.5, 50.5),
      ...(news
        ? [
            row("counts", "BBB", [0], 39.5, 50.5),
            row("tone", "CCC", [2], 31.5, 32.5),
          ]
        : []),
      row("immediate", "AAA", all, 10, 10),
      row("midpoint", "AAA", all, 10.05, 10, 2),
      row("q_timing", "AAA", all, 9.9, 10, 5),
      row("ppo_timing", "AAA", all, 10.02, 10, 1),
    ],
  };
}
