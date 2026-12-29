import type { PolicyReport } from "./api";
import { type Early, openingNames } from "./openingData";
import { TARGET, timingMethods, dayOf } from "./policyData";
import { policyNames } from "./policyResults";
import type { TechnicalDay } from "./technicalData";

interface CashFlow {
  daily: readonly number[];
  fees: number;
  trips: number;
  active: number;
}
function row(name: string, entries: (CashFlow | null)[]) {
  if (entries.includes(null)) return { name, summary: null };
  const parts = entries.filter((x): x is CashFlow => x !== null);
  const daily = parts.flatMap((x) => x.daily);
  let net = 0,
    peak = 0,
    drop = 0;
  for (const amount of daily) {
    net += amount;
    peak = Math.max(peak, net);
    drop = Math.min(drop, net - peak);
  }
  const fees = parts.reduce((v, x) => v + x.fees, 0);
  return {
    name,
    summary: {
      net,
      fees,
      gross: net + fees,
      dailyPct: net / (5 * daily.length),
      idle: daily.length - parts.reduce((v, x) => v + x.active, 0),
      wins: daily.filter((y) => y > 0).length,
      goals: daily.filter((y) => y >= TARGET).length,
      trips: parts.reduce((v, x) => v + x.trips, 0),
      drop,
      doubled: net - fees,
      withoutBest: daily.length > 1 ? net - Math.max(...daily) : null,
    },
  };
}

export type SeriesRow = ReturnType<typeof row>;
function byNet(a: SeriesRow, b: SeriesRow) {
  if (!a.summary) return b.summary ? 1 : 0;
  return b.summary ? b.summary.net - a.summary.net : -1;
}

/** Entry timing uses a different set of parent orders. Never rank it alongside selection. */
export function bookRows(blocks: readonly PolicyReport[], timing: boolean) {
  const first = blocks.at(0);
  if (!first) return [];
  return first.trials
    .flatMap(({ method }, i) => {
      if (timingMethods.includes(method) !== timing) return [];
      return [
        row(
          policyNames[method],
          blocks.map((b) => {
            const t = b.trials[i];
            if (!t?.totals || t.method !== method) return null;
            return {
              daily: t.totals.daily,
              trips: t.orders.length,
              fees: t.totals.costs,
              active: new Set(t.orders.map(dayOf)).size,
            };
          }),
        ),
      ];
    })
    .sort(byNet);
}

export function earlyRows(days: readonly (readonly Early[])[]) {
  return (
    days[0]
      ?.map(({ method }, i) =>
        row(
          openingNames[method],
          days.map((orders) => {
            const r = orders[i];
            if (!r || r.net === null || r.method !== method) return null;
            const n = r.trade ? 1 : 0;
            return {
              daily: [r.net],
              active: n,
              trips: n,
              fees: r.trade ? (r.trade.buy + r.trade.sell) / 1000 : 0,
            };
          }),
        ),
      )
      .sort(byNet) ?? []
  );
}

/** Match every strategy to cash over exactly the same set of dates. */
export function technicalRows(days: readonly TechnicalDay[]) {
  const cash = row(policyNames.cash, [
    { daily: days.map(() => 0), active: 0, trips: 0, fees: 0 },
  ]);
  return [cash, ...earlyRows(days.map((d) => d.orders))].sort(byNet);
}

export function period(blocks: readonly PolicyReport[]) {
  return [blocks[0]?.days[0], blocks.at(-1)?.days.at(-1)].join(" to ");
}
