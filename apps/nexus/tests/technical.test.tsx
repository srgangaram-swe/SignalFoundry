import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import {
  ResearchClient,
  type PolicyHistory,
  type PolicyReport,
} from "../src/api";
import {
  alignedHistory,
  alignedOpenings,
  type Early,
} from "../src/openingData";
import { PolicyLab } from "../src/PolicyLab";
import {
  choices,
  support,
  type Reading,
  type TechnicalDay,
} from "../src/technicalData";
import { agreement, meanErrors, vetoEffect } from "../src/technicalResults";
import { policyFixture } from "./policyFixture";

// Independent prices and hand-computed errors. The higher base pick fails the vote.
const a: Reading = {
  symbol: "AAA",
  close: 10,
  rsi: 50,
  macd: 0,
  histogram: 1,
  gap: 0,
  atr: 3,
  move: 4,
  share: 0.2,
  relative: null,
  price: 100,
  augmented: 40,
};
const b: Reading = {
  ...a,
  symbol: "BBB",
  close: 20,
  rsi: 70,
  macd: 1,
  gap: 10,
  relative: 1,
  price: 60,
  augmented: 100,
};
const first = {
  symbol: "AAA",
  entry: 61,
  exit: 380,
  buy: 10,
  sell: 9,
  low: 8,
  relative: null,
  stop: null,
  stopped: false,
};
const second = { ...first, symbol: "BBB", buy: 20, sell: 21, low: 19 };
const methods: Early["method"][] = [
  "hour_hold",
  "rsi",
  "macd",
  "vwap",
  "rvol",
  "vote",
  "price",
  "augmented",
  "veto",
  "combined",
];
const idle = (method: Early["method"]): Early => ({
  method,
  trade: null,
  outcome: "idle",
  net: 0,
});
const day: TechnicalDay = {
  signals: [a, b],
  missing: 0,
  observed: 2,
  realized: [-1000, 500],
  train: { rows: 32, zero: 10, price: 6, augmented: 4, blend: 5 },
  test: { rows: 2, zero: 750, price: 770, augmented: 720, blend: 745 },
  orders: methods.map((method) => {
    if (method === "veto") return idle(method);
    if (method === "price" || method === "hour_hold")
      return { method, trade: first, outcome: "closed", net: -1.019 };
    return { method, trade: second, outcome: "closed", net: 0.959 };
  }),
};
const empty: TechnicalDay = {
  ...day,
  signals: [],
  realized: [],
  test: null,
  orders: methods.map(idle),
};
const gap: TechnicalDay = {
  ...day,
  missing: 1,
  realized: [null, 500],
  test: { rows: 1, zero: 500, price: 440, augmented: 400, blend: 420 },
  orders: day.orders.map((o) =>
    o.trade === first ? { ...o, trade: null, outcome: "gap", net: null } : o,
  ),
};

function block(row: TechnicalDay, offset = 0): PolicyReport {
  // All synthetic dates fall in daylight time, starting on a Monday.
  const date = new Date(
    Date.UTC(2026, 2, 9 + Math.floor(offset / 5) * 7 + (offset % 5)),
  )
    .toISOString()
    .slice(0, 10);
  const fixture = policyFixture({ count: 1 });
  return {
    ...fixture,
    source: "historical",
    days: [date],
    technical: [row],
    plan_digest: offset.toString(16).padStart(64, "0"),
    refits: fixture.refits.map((fit, i) => ({
      ...fit,
      at: date + "T" + String(13 + 2 * i) + ":50:00Z",
      through: i
        ? date + "T" + String(13 + 2 * i) + ":41:00Z"
        : "2026-03-06T20:41:00Z",
    })),
  };
}

const click = (name: RegExp) =>
  fireEvent.click(screen.getByRole("button", { name }));
const table = (name: string) => screen.getByRole("table", { name });

it("separates both periods and shows the common subset without ranking incomplete books", async () => {
  const history: PolicyHistory = {
    windows: [
      { purpose: "technical", blocks: [block(empty)] },
      { purpose: "technical", blocks: [block(day, 1), block(gap, 2)] },
    ],
  };
  const get = vi.fn(async () => Response.json(history));
  render(<PolicyLab client={new ResearchClient(get)} />);
  click(/All test periods/);
  await screen.findByRole("table", { name: "Technical results" });
  expect(table("Technical forecast error")).toHaveTextContent("Held out0————");
  click(/Technical signals.*2026-03-10/);
  expect(table("Technical results")).toHaveTextContent(
    "First eligibleIncomplete",
  );
  expect(table("Technical results")).toHaveTextContent("Cash$0.0000");
  expect(table("Common complete blocks")).toHaveTextContent(
    "First eligible−$1.0190",
  );
  expect(table("Technical forecast error")).toHaveTextContent("660.00 bp");
  expect(
    screen.getByText(/1 blocked · 0 kept · 0 idle · 1 unavailable/),
  ).toBeVisible();
  expect(screen.getByText(/2 of 4 eligible/)).toBeVisible();
  click(/^2026-03-11 to/);
  click(/^Technical signals$/);
  expect(table("Daily technical decisions")).toHaveTextContent("Missing price");
  expect(table("First-hour signals")).toHaveTextContent("Unknown");
  expect(table("Daily technical forecasts")).toHaveTextContent("70.00 bp—");
  click(/Back to periods/);
  expect(
    screen.getByRole("button", { name: /Technical signals.*2026-03-10/ }),
  ).toHaveAttribute("aria-pressed", "true");
  expect(get).toHaveBeenCalledTimes(1);
});

it("explains the veto and shows an empty day without inventing a trade or return", async () => {
  const get = vi.fn(async () =>
    Response.json({ ...policyFixture(), technical: [day, empty] }),
  );
  render(<PolicyLab client={new ResearchClient(get)} />);
  click(/Run comparison/);
  fireEvent.click(
    await screen.findByRole("button", { name: "Technical signals" }),
  );
  const trades = within(table("Daily technical decisions"));
  expect(trades.getByText("Blocked · fewer than two votes")).toBeVisible();
  expect(trades.getAllByText("$0.0410")).toHaveLength(7);
  expect(table("First-hour signals")).toHaveTextContent("3 of 3");
  expect(screen.getByText("Losses avoided").parentElement).toHaveTextContent(
    "$1.0190",
  );
  click(/^2026-03-09$/);
  expect(
    screen.queryByRole("table", { name: "First-hour signals" }),
  ).toBeNull();
  expect(screen.getByText(/No stock had a complete first hour/)).toBeVisible();
  expect(table("Daily technical decisions")).toHaveTextContent(
    "Base model—Cash$0.0000",
  );
});

it("distinguishes unknown from low relative volume even if two indicators vote yes", async () => {
  const weak = (relative: number | null): TechnicalDay => ({
    ...day,
    signals: [{ ...a, relative, rsi: 65, gap: 4 }, b],
    orders: day.orders.map((o) =>
      o.method === "rsi" || o.method === "vwap"
        ? { ...o, trade: first, net: -1.019 }
        : o,
    ),
  });
  const report = { ...policyFixture(), technical: [weak(null), weak(0.99)] };
  render(
    <PolicyLab
      client={new ResearchClient(async () => Response.json(report))}
    />,
  );
  click(/Run comparison/);
  fireEvent.click(
    await screen.findByRole("button", { name: "Technical signals" }),
  );
  expect(table("First-hour signals")).toHaveTextContent("RSI, VWAP");
  expect(table("Daily technical decisions")).toHaveTextContent(
    "Blocked · volume history unavailable",
  );
  click(/^2026-03-09$/);
  expect(table("Daily technical decisions")).toHaveTextContent(
    "Blocked · below-average volume",
  );
});

it("carries interruptions only within a block and leaves empty common results unranked", async () => {
  const stopped: TechnicalDay = {
    ...day,
    orders: day.orders.map((o) =>
      o.trade === first
        ? { ...o, outcome: "not_run", trade: null, net: null }
        : o,
    ),
  };
  const report = { ...policyFixture(), technical: [gap, stopped] };
  expect(alignedOpenings({ ...report, technical: [gap, day] })).toBe(false);
  const history = { windows: [{ purpose: "example", blocks: [report] }] };
  render(
    <PolicyLab
      client={new ResearchClient(async () => Response.json(history))}
    />,
  );
  click(/All test periods/);
  await screen.findByRole("table", { name: "Technical results" });
  expect(
    screen.queryByRole("table", { name: "Common complete blocks" }),
  ).toBeNull();
  expect(screen.getByText(/0 of 1 blocks completed/)).toBeVisible();
  click(/^2026-03-06 to/);
  click(/^Technical signals$/);
  click(/^2026-03-09$/);
  expect(table("Daily technical decisions")).toHaveTextContent(
    "Skipped after a failed trade",
  );
});

it("requires volume confirmation as well as two independent votes and preserves the first tie", () => {
  expect(choices([a, b])).toMatchObject({
    price: a,
    augmented: b,
    combined: b,
    veto: undefined,
  });
  expect(choices([b, { ...b, symbol: "CCC" }]).veto).toEqual(b);
  expect(choices([{ ...a, price: 30.02 }]).price).toBeUndefined();
  expect(support({ ...b, rsi: 71, histogram: 0 })).toMatchObject({
    votes: 1,
    passes: false,
  });
  expect(support({ ...b, relative: 0.99 })).toMatchObject({
    votes: 3,
    passes: false,
  });
  expect(support({ ...b, gap: 0 })).toMatchObject({ votes: 2, passes: true });
  expect(agreement([day, empty])).toEqual({
    eligible: 2,
    counts: [1, 0, 0, 1],
    active: 1,
    missing: 1,
    approved: 1,
  });
  expect(meanErrors([day, gap, empty], "test").price).toBeCloseTo(660);
  expect(meanErrors([empty], "test").price).toBeNull();
  const winning = {
    ...day,
    orders: day.orders.map((o) =>
      o.method === "price" ? { ...o, trade: second, net: 0.959 } : o,
    ),
  };
  const kept = {
    ...winning,
    orders: winning.orders.map((o) =>
      o.method === "veto" ? { ...o, trade: second, net: 0.959 } : o,
    ),
  };
  expect(vetoEffect([day, winning, gap, empty, kept])).toEqual({
    kept: 1,
    idle: 1,
    unavailable: 1,
    blocked: 2,
    avoided: 1.019,
    forgone: 0.959,
  });
});

it("rejects altered prices, vote outcomes, label alignment, costs and error metrics", async () => {
  const modify = (
    method: Early["method"],
    patch: Partial<Early>,
  ): TechnicalDay => ({
    ...day,
    orders: day.orders.map((o) =>
      o.method === method ? { ...o, ...patch } : o,
    ),
  });
  expect(alignedOpenings(block(day))).toBe(true);
  expect(alignedOpenings(block(gap))).toBe(true);
  expect(alignedOpenings({ ...block(day), opening: [] })).toBe(false);
  if (!day.test) throw Error("Missing test data");
  const invalid: TechnicalDay[] = [
    { ...day, signals: [b, a] },
    { ...day, signals: [{ ...a, symbol: "ZZZ" }, b] },
    { ...day, signals: [a, { ...b, symbol: "AAA" }] },
    { ...day, orders: day.orders.slice(1) },
    { ...day, signals: [{ ...a, relative: 1, rsi: 60, gap: 1 }, b] },
    { ...day, realized: [500] },
    { ...day, test: null },
    { ...gap, missing: 0 },
    { ...gap, realized: [-1000, 500], test: day.test, missing: 0 },
    { ...day, train: { ...day.train, rows: 31 } },
    ...(["rows", "zero", "price", "augmented", "blend"] as const).map(
      (key) => ({
        ...day,
        test: { ...day.train, ...day.test, [key]: 0.2 },
      }),
    ),
    modify("rsi", { method: "graph" }),
    modify("rsi", { net: 1 }),
    modify("rsi", { outcome: "idle", trade: null, net: 0 }),
    modify("veto", { outcome: "closed", trade: first, net: -1.019 }),
    modify("veto", { outcome: "not_run", net: null }),
    modify("hour_hold", { trade: second, net: 0.959 }),
    ...[
      { entry: 6 },
      { exit: 379 },
      { low: 7 },
      { buy: 11 },
      { relative: 1 },
      { stop: 8 },
      { stopped: true },
      { sell: 10 },
      { buy: 20, sell: 18 },
    ].map((patch) => modify("price", { trade: { ...first, ...patch } })),
  ];
  for (const value of invalid)
    expect(alignedOpenings(block(value))).toBe(false);
  for (const report of [
    block(modify("rsi", { net: 0 })),
    block({ ...day, signals: [{ ...a, rsi: 101 }, b] }),
    block({ ...day, signals: [{ ...a, relative: 0 }, b] }),
    { ...block(day), technical: undefined },
  ]) {
    const client = new ResearchClient(async () => Response.json(report));
    await expect(
      client.policies(new AbortController().signal),
    ).rejects.toMatchObject({ code: "invalid_response" });
  }
});

it("keeps the entire history to 96 distinct, ordered blocks with the correct study purpose", () => {
  const blocks = Array.from({ length: 97 }, (_, i) => block(day, i));
  const windows = [0, 24, 48, 72].map((start) => ({
    purpose: "technical" as const,
    blocks: blocks.slice(start, start + 24),
  }));
  expect(alignedHistory({ windows })).toBe(true);
  expect(
    alignedHistory({
      windows: [...windows, { purpose: "technical", blocks: blocks.slice(96) }],
    }),
  ).toBe(false);
  for (const windows of [
    [{ purpose: "technical" as const, blocks: [block(day), block(empty)] }],
    [
      {
        purpose: "technical" as const,
        blocks: [block(day), { ...block(day, 1), technical: null }],
      },
    ],
    [{ purpose: "development" as const, blocks: [block(day)] }],
  ])
    expect(alignedHistory({ windows })).toBe(false);
});
