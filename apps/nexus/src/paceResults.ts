import type { PaceHistory } from "./api";
import { type Funding, funding, type Rule, rules, views } from "./paceData";

export function timeline(data: PaceHistory, account: Funding, rule: Rule) {
  const i = funding.indexOf(account) * rules.length + rules.indexOf(rule);
  return data.blocks.flatMap((b, block) => {
    const strategy = b.books[i];
    if (!strategy) return [];
    let trips = 0;
    return strategy.sessions.map((s, day) => {
      trips += s.orders.filter((t) => t.status === "closed").length;
      return { ...s, day: b.days[day], block, atLimit: trips === 45 };
    });
  });
}

export function turnover(data: PaceHistory, account: Funding, rule: Rule) {
  const days = timeline(data, account, rule);
  const orders = days.flatMap((s) => s.orders);
  const net = days.map((s) => s.net ?? 0);
  const fees = orders.reduce(
    (a, x) => a + ((x.buy ?? 0) + (x.sell ?? 0)) / 1000,
    0,
  );
  let total = 0,
    high = 0,
    drop = 0;
  for (const v of net) {
    total += v;
    high = Math.max(total, high);
    drop = Math.min(drop, total - high);
  }
  return {
    rule,
    trips: orders.length,
    rejected: days.reduce((s, d) => s + d.rejected, 0),
    limited: new Set(days.filter((d) => d.atLimit).map((d) => d.block)).size,
    result:
      days.length && days.every((s) => s.net !== null)
        ? {
            net: total,
            gross: orders.reduce(
              (n, t) => n + ((t.sell ?? 0) - (t.buy ?? 0)),
              0,
            ),
            fees,
            drop,
            stressed: total - fees,
            idle: days.filter((s) => !s.orders.length).length,
            best: Math.max(...net),
            without: days.length > 1 ? total - Math.max(...net) : null,
            hits: net.filter((x) => x >= 10).length,
            avgPct: total / (5 * days.length),
            wins: orders.filter((x) => x.net !== null && x.net > 0).length,
          }
        : null,
  };
}

export function forecasts(data: PaceHistory, exit: 5 | 15) {
  const sessions = data.blocks.flatMap((b) => b.sessions);
  return views.map((view, i) => {
    const rows = sessions.flatMap(
      (s) => s.scores[2 * i + (exit === 5 ? 0 : 1)] ?? [],
    );
    const n = rows.reduce((a, x) => a + x.observations, 0);
    const train = rows.reduce((a, x) => a + x.examples, 0);
    const ranks = rows.reduce((a, x) => a + x.ranked, 0);
    return {
      view,
      n,
      daysWon: rows.filter((s) => s.test < s.zero).length,
      days: rows.length,
      train: rows.reduce((a, x) => a + x.train * x.examples, 0) / train,
      test: rows.reduce((a, x) => a + x.test * x.observations, 0) / n,
      zero: rows.reduce((a, x) => a + x.zero * x.observations, 0) / n,
      rank: ranks
        ? rows.reduce((a, x) => a + (x.rank ?? 0) * x.ranked, 0) / ranks
        : null,
    };
  });
}

export function bounds(data: PaceHistory) {
  const days = data.blocks.flatMap((b) => b.sessions);
  const full = days.filter((x) => !x.missing);
  const max = days.map((d) => d.opportunities.at(-1) ?? 0);
  const daily = data.blocks.map(
    (b) => (b.envelope.at(-1) ?? 0) / b.sessions.length,
  );
  return {
    complete: full.length,
    scheduled: {
      peak: Math.max(...days.map((d) => d.scheduled.at(-1) ?? 0)),
      gross: Math.max(...days.map((d) => d.frictionless)),
      intact: full.filter((d) => (d.scheduled.at(-1) ?? 0) >= 10).length,
      shared:
        data.blocks.reduce(
          (sum, b) => sum + (b.scheduled_envelope.at(-1) ?? 0),
          0,
        ) / days.length,
    },
    total: days.length,
    minTrades: days.flatMap((d) => {
      const k = d.opportunities.findIndex((v) => v >= 10);
      return k === -1 ? [] : [k];
    }),
    blocks: data.blocks.length,
    blockPeak: Math.max(...daily),
    peak: Math.max(...max),
    shared: daily.reduce((n, x) => n + x, 0) / daily.length,
    rows: [1, 3, 9, 45].map((k) => {
      const amounts = days.map((d) => d.opportunities[k] ?? 0);
      return {
        k,
        average: amounts.reduce((n, x) => n + x, 0) / days.length,
        peak: Math.max(...amounts),
        count: amounts.filter((v) => v >= 10).length,
        intact: full.filter((d) => (d.opportunities[k] ?? 0) >= 10).length,
      };
    }),
  };
}
