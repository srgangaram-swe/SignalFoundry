/** Amounts are computed by the server. Replay only reveals the current prefix. */
import type { Tape } from "./api";
export type Model = Tape["runs"][number]["model"];
export const modelLabel = {
  momentum: "Momentum",
  mean_reversion: "Mean reversion",
  ridge: "Ridge",
  selective_momentum: "Selective momentum",
  selective_reversion: "Selective reversion",
} as const;
export const REFRESH_MS = 5000;
export function elapsed(seconds: number) {
  const full = Math.max(0, Math.floor(seconds));
  return [Math.floor(full / 3600), Math.floor(full / 60) % 60, full % 60]
    .map((v) => String(v).padStart(2, "0"))
    .join(":");
}
const clock = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});
export const eastern = (instant: string | undefined | null) =>
  instant ? clock.format(new Date(instant)) + " ET" : "—";
export function change(value: number | null) {
  return value === null || value === 0
    ? ""
    : value > 0
      ? "positive"
      : "negative";
}
export function leaderboard(data: Tape, index: number) {
  const snapshots = data.runs.map((run) => {
    const closed = run.deals.filter((d) => d.closed <= index);
    const open = run.deals.find((d) => d.opened <= index && index < d.closed);
    const total = run.values[index] ?? 0;
    const realized = closed.at(-1)?.cumulative ?? 0;
    const fees =
      closed.reduce((amount, row) => amount + row.fee, 0) +
      (open
        ? ((data.prices[open.opened] ?? 0) * data.quantity * data.fee_bps) /
          10000
        : 0);
    return {
      run,
      closed,
      open,
      realized,
      fees,
      total,
      active: closed.length > 0 || Boolean(open),
      shares: open ? data.quantity : 0,
      unrealized: open ? total - realized : 0,
    };
  });
  snapshots.sort(
    (a, b) =>
      Number(b.active) - Number(a.active) ||
      b.total - a.total ||
      a.run.model.localeCompare(b.run.model),
  );
  return snapshots.map((item) => ({
    ...item,
    rank: item.active
      ? 1 +
        snapshots.filter((other) => other.active && other.total > item.total)
          .length
      : null,
  }));
}
export type Ranking = ReturnType<typeof leaderboard>;
export const events = (data: Tape, model: Model) =>
  [
    ...new Set(
      data.runs
        .filter((run) => run.model === model)
        .flatMap((run) => run.deals.flatMap((d) => [d.opened, d.closed])),
    ),
  ].sort((a, b) => a - b);
export function line(
  values: readonly number[],
  index: number,
  low: number,
  high: number,
) {
  // Preserve chronological extrema per pixel bin, including isolated losses.
  const stride = Math.max(1, Math.ceil((index + 1) / 640));
  const points: string[] = [];
  const coord = (i: number) => {
    const x = (i / Math.max(1, index)) * 1000;
    const y = 8 + ((high - (values[i] ?? 0)) / (high - low)) * 194;
    return x.toFixed(2) + "," + y.toFixed(2);
  };
  for (let i = 0; i <= index; i += stride) {
    let min = i,
      max = i;
    const last = Math.min(i + stride - 1, index);
    for (let j = i + 1; j <= last; j++) {
      if (Number(values[j]) < Number(values[min])) min = j;
      if (Number(values[j]) > Number(values[max])) max = j;
    }
    for (const at of new Set([i, Math.min(min, max), Math.max(min, max), last]))
      points.push(coord(at));
  }
  return points.join(" ");
}
