import type { Portfolio, Review, Tape } from "../src/api";
import { study } from "./minuteFixture";

const start = Date.parse("2026-11-02T14:30:00Z");
const times = Array.from({ length: 45 }, (_, i) =>
  new Date(start + i * 60_000).toISOString(),
);
const prices = times.map((_, i) => [10, 11, 12, 9][i % 4] ?? 10);
type Run = Tape["runs"][number];

function strategy(model: Run["model"], offset: number, count: number): Run {
  const deals: Run["deals"][number][] = [];
  let cumulative = 0,
    costs = 0,
    peak = 0,
    drawdown = 0;
  const values = prices.map((mark, i) => {
    const opened = i - ((i - offset) % 4);
    const buy = prices[opened] ?? 0;
    let value = cumulative;
    if (i >= offset && i < offset + 4 * count) {
      if (i - opened < 2) value += mark - buy - buy / 1000;
      else if (i - opened === 2) {
        const fee = (mark + buy) / 1000,
          gross = mark - buy,
          net = gross - fee;
        costs += fee;
        cumulative += net;
        value = cumulative;
        deals.push({ opened, closed: i, gross, fee, net, cumulative });
      }
    }
    peak = Math.max(peak, value);
    drawdown = Math.min(drawdown, value - peak);
    return value;
  });
  return {
    model,
    decisions: 45,
    size_blocks: 0,
    budget_blocks: 0,
    costs,
    drawdown,
    values,
    daily: [
      {
        opening_equity: 500,
        trades: count,
        gross: cumulative + costs,
        costs,
        net: cumulative,
        pct: cumulative / 5,
        reached: cumulative >= 25,
        possible: true,
        exposed_minutes: count * 2,
      },
    ],
    deals,
  };
}

export const tape: Tape = {
  environment: "historical-backtest",
  live_authorized: false,
  artifact: study.artifact,
  symbol: "AAA",
  model_identity: "e".repeat(64),
  prices,
  times,
  sessions: 1,
  window: 5,
  quantity: 1,
  fee_bps: 10,
  hurdle_bps: 20,
  passive_net: -0.02,
  starting_equity: 500,
  target_pct: 5,
  dates: [
    { day: "2026-11-02", first: 0, last: 44, passive: -0.02, upper_usd: 33 },
  ],
  calibration: {
    method: "prior-p90-cost-floor-v1",
    training_days: 4,
    training_windows: 100,
    band_bps: 30,
    validation: [
      {
        day: "2026-10-30",
        training_days: 3,
        band_bps: 35,
        momentum: 1,
        mean_reversion: 2,
        selective_momentum: 1,
        selective_reversion: 0,
      },
    ],
  },
  runs: [
    strategy("ridge", 0, 0),
    strategy("momentum", 4, 10),
    strategy("mean_reversion", 1, 9),
    strategy("selective_momentum", 12, 1),
    strategy("selective_reversion", 17, 2),
  ],
};
export const account = (now: number, count = 1): Portfolio => ({
  environment: "alpaca-paper",
  read_only: true,
  observed_at: new Date(now).toISOString(),
  started: new Date(start).toISOString(),
  market_open: true,
  restricted: false,
  holdings: [
    {
      symbol: "AAA",
      shares: "2",
      average: "10",
      mark: "10.25",
      market_value: "20.50",
      unrealized: "0.50",
    },
  ],
  fills: 2 * count + 1,
  realized: String(count),
  unrealized: "0.5",
  total: String(count + 0.5),
  problem: null,
  ledger: Array.from({ length: count }, (_, i) => ({
    symbol: "AAA",
    opened: new Date(start + 2000 * i).toISOString(),
    closed: new Date(start + 2000 * i + 1000).toISOString(),
    shares: "1",
    entry: "10",
    exit: "11",
    profit: "1",
    cumulative: String(i + 1),
  })),
});
export const disconnected: Portfolio = {
  environment: "disconnected",
  read_only: true,
  observed_at: null,
  started: null,
  market_open: null,
  restricted: null,
  holdings: [],
  fills: 0,
  realized: null,
  unrealized: null,
  total: null,
  problem: null,
  ledger: [],
};
const instant = new Date(start).toISOString();
export const review: Review = {
  outcome: "NO_GO",
  live_authorized: false,
  approved_usd: 0,
  reviewed: instant,
  code_identity: "1".repeat(64),
  checklist: "2".repeat(64),
  context: "offline",
  qualification: "absent",
  period: {
    scheduled: 0,
    flat: 0,
    missing: 0,
    reported: null,
    reference: null,
    elapsed_days: 0,
  },
  items: Array.from({ length: 17 }, (_, i) => ({
    key: "test_" + String.fromCharCode(97 + i),
    category: i === 1 ? "evidence" : "operational",
    requirement: "Check " + String(i + 1),
    evidence: "Needs review",
    measured_at: null,
    met: false,
    reference: null,
  })),
};
