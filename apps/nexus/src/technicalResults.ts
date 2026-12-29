/** Diagnostics for one technical study window. Never fill a missing day with zero. */
import { support, type TechnicalDay } from "./technicalData";

export function vetoEffect(days: readonly TechnicalDay[]) {
  let kept = 0,
    blocked = 0,
    idle = 0,
    unavailable = 0,
    avoided = 0,
    forgone = 0;
  for (const { orders } of days) {
    const base = orders.find((o) => o.method === "price");
    const veto = orders.find((o) => o.method === "veto");
    if (base?.net == null || veto?.net == null) unavailable++;
    else if (!base.trade) idle++;
    else if (veto.trade) kept++;
    else {
      blocked++;
      avoided -= Math.min(0, base.net);
      forgone += Math.max(0, base.net);
    }
  }
  return { kept, blocked, idle, unavailable, avoided, forgone };
}

export function agreement(days: readonly TechnicalDay[]) {
  const rows = days.flatMap((d) => d.signals);
  const votes = rows.map(support);
  return {
    eligible: rows.length,
    counts: [0, 1, 2, 3].map((n) => votes.filter((v) => v.votes === n).length),
    active: votes.filter((v) => v.active).length,
    approved: votes.filter((v) => v.passes).length,
    missing: rows.filter((r) => r.relative === null).length,
  };
}

/** Each observed stock and date contributes once per fit, independent of trades. */
export function meanErrors(
  days: readonly TechnicalDay[],
  sample: "train" | "test",
) {
  const fits = days.flatMap((day) => day[sample] ?? []);
  const rows = fits.reduce((sum, fit) => sum + fit.rows, 0);
  const mean = (key: "price" | "augmented" | "blend" | "zero") =>
    rows
      ? fits.reduce((sum, fit) => sum + fit[key] * (fit.rows / rows), 0)
      : null;
  return {
    rows,
    zero: mean("zero"),
    price: mean("price"),
    augmented: mean("augmented"),
    blend: mean("blend"),
  };
}
