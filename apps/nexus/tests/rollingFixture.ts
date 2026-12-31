/** Entirely synthetic. A round trip at 10 and 11 costs 2.1 cents. */
import type { RollingReport } from "../src/api";
import { study } from "./minuteFixture";

type Experiment = RollingReport["experiments"][number];
const start = Date.parse("2026-09-11T13:30:00Z");
const at = (i: number) => new Date(start + i * 60_000).toISOString();
const prices = Array.from({ length: 90 }, (_, i) => (i < 26 ? 10 : 11));
const times = prices.map((_, i) => at(i));
const matrix = [
  [1, 0.5, -0.25],
  [0.5, 1, 0],
  [-0.25, 0, 1],
];
const points = Array.from({ length: 11 }, (_, i) => ({
  opened: 21 + 5 * i,
  reference: i === 0 ? 10 : 11,
  low: 9.9,
  high: 11.1,
  previous_low: 9.8,
  previous_high: 11.2,
  actual_bps: i === 0 ? 1000 : 0,
  support: 10,
  resistance: 11,
  correlation: matrix,
  cov_bps2: matrix,
  peer_move_bps: 0.1,
  trailing_bps: [1, 2, 3],
  peer_weights: [0.5, -0.3] as const,
  pairs: 120,
}));
const refit = {
  first: 0,
  at: at(21),
  trained_through: at(-40),
  training_points: 110,
};
function path(decisions: number, active: boolean) {
  const net = active ? 0.979 : 0;
  return {
    decisions,
    size_blocks: 0,
    budget_blocks: 0,
    costs: active ? 0.021 : 0,
    drawdown: active ? -0.01 : 0,
    values: times.map((_, i) =>
      active && i >= 21 ? (i >= 26 ? net : -0.01) : 0,
    ),
    deals: active
      ? [{ opened: 21, closed: 26, gross: 1, fee: 0.021, net, cumulative: net }]
      : [],
    daily: [
      {
        opening_equity: 500,
        trades: active ? 1 : 0,
        gross: active ? 1 : 0,
        costs: active ? 0.021 : 0,
        net,
        pct: net / 5,
        reached: false,
        possible: true,
        exposed_minutes: active ? 5 : 0,
      },
    ],
  };
}
function fit(
  model: Experiment["model"],
  features: Experiment["features"],
): Experiment {
  const trades =
    model === "momentum" || (model === "neural" && features === "peers");
  const learned = model !== "momentum" && model !== "q_learning";
  return {
    model,
    features,
    path: path(11, trades),
    forecasts_bps: learned
      ? points.map((_, i) => (i === 0 && trades ? 50 : 0))
      : null,
    long_targets: points.map((_, i) => i === 0 && trades),
    training_mae_bps: learned ? [2] : null,
  };
}
export const sample: RollingReport = {
  symbol: "AAA",
  peers: ["BBB", "CCC"],
  artifact: study.artifact,
  build: "a".repeat(64),
  version: "rolling-1",
  worker: null,
  environment: "offline-walk-forward",
  live_authorized: false,
  seed: 42,
  backends: ["numpy 2", "sklearn 1"],
  unavailable: ["xgboost", "catboost"],
  fee_bps: 10,
  hurdle_bps: 30.02,
  prices,
  times,
  starting_equity: 500,
  points,
  dates: [
    { day: "2026-09-11", first: 0, last: 89, upper_usd: 1, passive: 0.979 },
  ],
  blocks: [
    {
      ...refit,
      count: 11,
      neural_loss: [2, 1, 2, 1],
      constant_target: false,
      support_vectors: 37,
      q_change_bps: [0.1, 0.1],
    },
  ],
  experiments: [
    fit("momentum", "own"),
    ...(["q_learning", "neural", "histogram"] as const).flatMap((key) => [
      fit(key, "own"),
      fit(key, "peers"),
    ]),
  ],
  longer: {
    blocks: [
      { ...refit, count: 6, own_training_mae: 10, peer_training_mae: 9 },
    ],
    points: points.slice(0, 6).map(({ opened, actual_bps }) => ({
      opened,
      actual_bps,
      own: [0, 1, 2],
      peers: opened === 21 ? [12, 40, 60] : [0, 0, 0],
    })),
    policies: (["own", "peers"] as const).flatMap((features) =>
      (["band", "recheck"] as const).map((exit_rule) => ({
        features,
        exit_rule,
        path: path(6, features === "peers"),
      })),
    ),
  },
};
