/** Reconstruct the first-hour choices independently of subsequent returns. */
import type { PolicyReport } from "./api";

export type TechnicalDay = NonNullable<PolicyReport["technical"]>[number];
export type Reading = TechnicalDay["signals"][number];
type Decision = TechnicalDay["orders"][number];

export const technicalNames = {
  hour_hold: "First eligible",
  rsi: "RSI",
  macd: "MACD",
  vwap: "Above VWAP",
  rvol: "Relative volume",
  vote: "Vote + volume",
  price: "Base model",
  augmented: "With indicators",
  veto: "Base + veto",
  combined: "Combined",
} as const;

export function support(r: Reading) {
  const rsi = r.rsi > 50 && r.rsi <= 70;
  const macd = r.macd > 0 && r.histogram > 0;
  const vwap = r.gap > 0;
  const votes = Number(rsi) + Number(macd) + Number(vwap);
  const active = r.relative !== null && r.relative >= 1;
  return { rsi, macd, vwap, votes, active, passes: active && votes >= 2 };
}

const hurdle = (2 * 10) / (1 - 10 / 10000) + 10;
export const blend = (r: Reading) => (r.price + r.augmented) / 2;

function winner(
  rows: readonly Reading[],
  key: "price" | "augmented" | "blend",
) {
  let best: Reading | undefined,
    high = 0;
  for (const r of rows) {
    const score = ((key === "blend" ? blend(r) : r[key]) - hurdle) * r.close;
    if (score > high) {
      best = r;
      high = score;
    }
  }
  return best;
}

/** Preserve the first tie. Vetoing a purchase never substitutes another stock. */
export function choices(rows: readonly Reading[]) {
  const base = winner(rows, "price");
  const approved = rows.filter((r) => support(r).passes);
  return {
    hour_hold: rows[0],
    rsi: rows.find((r) => support(r).rsi),
    macd: rows.find((r) => support(r).macd),
    vwap: rows.find((r) => support(r).vwap),
    rvol: rows.find((r) => support(r).active),
    vote: approved[0],
    price: base,
    augmented: winner(rows, "augmented"),
    veto: base && support(base).passes ? base : undefined,
    combined: winner(approved, "blend"),
  } satisfies Record<keyof typeof technicalNames, Reading | undefined>;
}

const near = (a: number, b: number) =>
  Math.abs(a - b) <= Math.max(1e-8, 1e-12 * Math.abs(b));

function validLabels({ test, signals, realized, missing }: TechnicalDay) {
  if (signals.length !== realized.length) return false;
  const errors = { price: 0, augmented: 0, blend: 0, zero: 0 };
  let count = 0;
  for (const [i, r] of signals.entries()) {
    const y = realized[i];
    if (y == null) continue;
    count++;
    errors.price += Math.abs(r.price - y);
    errors.augmented += Math.abs(r.augmented - y);
    errors.blend += Math.abs(blend(r) - y);
    errors.zero += Math.abs(y);
  }
  if (signals.length - count > missing) return false;
  if (!test) return count === 0;
  return (
    test.rows === count &&
    near(errors.price / count, test.price) &&
    near(errors.augmented / count, test.augmented) &&
    near(errors.blend / count, test.blend) &&
    near(errors.zero / count, test.zero)
  );
}

/** Entry and exit prices are also reconciled by the shared one-trip checks.
 * Two accounts may hit different loss limits on an identical intraday path. */
export function alignedTechnical(
  day: TechnicalDay,
  symbols: readonly string[],
) {
  const { signals, realized, orders } = day;
  if (day.train.rows < 32 || !validLabels(day)) return false;
  let prior = -1;
  const labels = new Map<string, number | null>();
  for (const [i, r] of signals.entries()) {
    const index = symbols.indexOf(r.symbol);
    if (
      index <= prior ||
      [r.price, r.augmented, blend(r)].some(
        (v) => !Number.isFinite((v - hurdle) * r.close),
      )
    )
      return false;
    prior = index;
    labels.set(r.symbol, realized[i] ?? null);
  }
  const picked = Object.entries(choices(signals));
  if (picked.length !== orders.length) return false;
  const paths = new Map<string, Decision>();
  for (const [i, [method, candidate]] of picked.entries()) {
    const order = orders[i];
    if (order?.method !== method) return false;
    const { outcome, trade } = order;
    if (outcome === "not_run") continue;
    if (!candidate) {
      if (outcome !== "idle") return false;
      continue;
    }
    if (outcome === "idle" || (outcome === "gap" && !day.missing)) return false;
    const previous = paths.get(candidate.symbol);
    if (
      previous &&
      (previous.trade?.low ?? previous.outcome) !== (trade?.low ?? outcome)
    )
      return false;
    paths.set(candidate.symbol, order);
    if (trade) {
      const y = labels.get(candidate.symbol);
      if (
        trade.symbol !== candidate.symbol ||
        y == null ||
        !near((trade.sell / trade.buy - 1) * 10000, y)
      )
        return false;
    }
  }
  return true;
}
