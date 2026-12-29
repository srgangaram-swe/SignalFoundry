import type { PaperStatus, ReplayView } from "../src/api";
import { study, universe } from "./minuteFixture";

export const example: ReplayView = {
  artifact: study.artifact,
  simulation: {
    schema_version: "rule-rehearsal-1",
    environment: "historical-simulation",
    decision: "NO_GO",
    order_authorized: false,
    limits: {
      quantity: "1",
      max_orders: 20,
      maximum_order_notional: "100",
      maximum_position_notional: "500",
      maximum_session_loss: "25",
      maximum_spread_bps: "20",
      quote_age_seconds: 10,
    },
    sessions: 1,
    results: universe.flatMap((symbol, i) =>
      (["momentum", "mean_reversion"] as const).map((rule) => {
        const count = i === 0 ? 10 : i === 1 ? 0 : 1;
        const gross = rule === "momentum" ? 0.01 : 0;
        return {
          symbol,
          rule,
          decisions: 30,
          missing: 0,
          size_blocks: i === 1 ? 10 : 0,
          budget_blocks: 0,
          halted: null,
          open_since: null,
          turnover: 50 * count,
          gross: gross * count,
          costs: count * 0.05,
          net: (gross - 0.05) * count,
          double_cost_net: (gross - 0.1) * count,
          triple_cost_net: (gross - 0.15) * count,
          drawdown: (gross - 0.05) * count,
          passive_net: 0.1,
          trades: Array.from({ length: count }, (_, n) => ({
            entry: new Date(Date.UTC(2026, 8, 11, 14, n * 2)).toISOString(),
            exit: new Date(Date.UTC(2026, 8, 11, 14, n * 2 + 1)).toISOString(),
            cost: 0.05,
            gross,
            net: gross - 0.05,
            reason: n === 0 ? ("close" as const) : ("signal" as const),
          })),
        };
      }),
    ),
  },
};
export const snapshot = {
  symbol: "AAA",
  checked_at: "2026-09-14T15:00:00Z",
  expires: "2026-09-14T15:00:10Z",
  feature_end: "2026-09-14T15:00:00Z",
  quote_at: "2026-09-14T15:00:00Z",
  spread_bps: 2,
  target_shares: "1",
  held_shares: "0",
  action: "buy" as const,
  estimated_value: 120,
  open_orders: 1,
  size_block: "notional_limit" as const,
  exit_window: false,
  order_authorized: false as const,
};
export const desk: NonNullable<PaperStatus["desk"]> = {
  rule: "momentum",
  quantity: "1",
  max_orders: 10,
  max_spread_bps: "25",
  quote_age_seconds: 10,
  account_bound: true,
  market: null,
  dossier_present: false,
  recent: [
    {
      symbol: "AAA",
      side: "buy",
      quantity: "1",
      limit_price: "98",
      state: "unknown",
      filled: null,
      average_price: null,
    },
    {
      symbol: "BBB",
      side: "sell",
      quantity: "1",
      limit_price: "48",
      state: "filled",
      filled: "1",
      average_price: "49",
    },
  ],
  check: snapshot,
};

export const readyDesk: NonNullable<PaperStatus["desk"]> = {
  ...desk,
  dossier_present: true,
  recent: [],
  check: null,
};
