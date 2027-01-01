/** Fictional round trips, never derived from the private archive. */
import type { PaceHistory } from "../src/api";
import { type Panel as Saved, funding, rules, views } from "../src/paceData";
import { policyFixture } from "./policyFixture";

type Draft<T> = { -readonly [K in keyof T]: Draft<T[K]> };
export type Panel = Draft<Saved>;
type Book = Panel["books"][number];
export type Trade = Book["sessions"][number]["orders"][number];
export function ticket(minute = 65): Trade {
  return {
    signal: {
      minute,
      symbol: "AAA",
      close: 10,
      hold: 5,
      dip: -15,
      bounce: false,
      prediction: null,
    },
    status: "closed",
    buy: 10,
    sell: 11,
    low: 9,
    net: 0.979,
  };
}
export function pacePanel(): Panel {
  const {
    order_authorized,
    environment,
    worker,
    symbols,
    days,
    build,
    source,
    backend,
    plan_digest,
  } = policyFixture();
  const sessions = days.map((_, day) => ({
    missing: day,
    available: 20,
    scheduled: Array.from({ length: 46 }, (_, i) => Math.min(i, 6)),
    frictionless: 6.5,
    opportunities: Array.from({ length: 46 }, (_, i) => Math.min(i, 12)),
    scores: views.flatMap((view, i) =>
      ([5, 15] as const).map((hold) => ({
        hold,
        view,
        examples: 1200,
        observations: 20,
        zero: hold,
        train: 2,
        test: hold + i * 0.1,
        ranked: day,
        rank: day ? 0.4 : null,
      })),
    ),
  }));
  const books: Book[] = funding.flatMap((account) =>
    rules.map((rule) => ({
      account,
      rule,
      sessions: days.map((_, i) =>
        i === 0 && (rule === "fast" || rule === "slow")
          ? { orders: [ticket()], net: 0.979, rejected: 0 }
          : { orders: [], net: 0, rejected: 0 },
      ),
    })),
  );
  return {
    version: "pace-2",
    order_authorized,
    environment,
    worker,
    symbols: [...symbols],
    days: [...days],
    build,
    source,
    backend,
    plan_digest,
    scheduled_envelope: Array.from({ length: 46 }, (_, i) => Math.min(i, 12)),
    envelope: Array.from({ length: 46 }, (_, i) => Math.min(i, 24)),
    books,
    sessions,
  };
}
export function paceHistory(): Draft<PaceHistory> {
  return { blocks: [pacePanel()] };
}

export function limited(): Panel {
  const example = pacePanel();
  for (const b of example.books) {
    if (b.rule !== "fast") continue;
    const settled = b.account === "settled";
    const orders = Array.from({ length: settled ? 5 : 6 }, (_, i) => {
      const t = ticket(65 + 7 * i);
      t.signal.symbol = "BBB";
      return { ...t, buy: 90, sell: 90, low: 89, net: -0.18 };
    });
    b.sessions[0] = {
      orders,
      rejected: settled ? 1 : 0,
      net: settled ? -0.9 : -1.08,
    };
  }
  return example;
}
