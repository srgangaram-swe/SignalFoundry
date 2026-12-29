import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import {
  ResearchClient,
  type PolicyReport,
  type PolicyHistory,
} from "../src/api";
import {
  type Early,
  alignedOpenings,
  alignedHistory,
} from "../src/openingData";
import { PolicyLab } from "../src/PolicyLab";
import { bookRows, earlyRows } from "../src/policySeries";
import { policyFixture } from "./policyFixture";

function opening(): PolicyReport {
  const report = policyFixture();
  const fit = { rows: 3, common: 8, graph: 7, zero: 10 };
  const hold = {
    symbol: "AAA",
    entry: 6,
    exit: 380,
    buy: 20,
    sell: 21,
    low: 19,
    stop: null,
    stopped: false,
    relative: null,
  };
  const orders: Early[] = [
    { method: "early_hold", outcome: "closed", trade: hold, net: 0.959 },
    { method: "range", outcome: "no_break", trade: null, net: 0 },
    {
      method: "volume",
      outcome: "closed",
      trade: {
        ...hold,
        entry: 11,
        relative: 2,
        stop: 19.5,
        exit: 20,
        stopped: true,
      },
      net: 0.959,
    },
    { method: "common", outcome: "idle", trade: null, net: 0 },
    { method: "graph", outcome: "closed", trade: hold, net: 0.959 },
  ];
  const day = {
    orders,
    observed: 2,
    missing: 0,
    train: { ...fit, rows: 60 },
    test: fit,
  };
  return { ...report, opening: [day, day] };
}
const saved = (report = opening()): PolicyHistory => ({
  windows: [{ purpose: "example", blocks: [report] }],
});
const click = (name: RegExp) =>
  fireEvent.click(screen.getByRole("button", { name }));

it("checks dates and dollars, then opens a saved block without another request", async () => {
  const get = vi.fn(async () => Response.json(saved()));
  render(<PolicyLab client={new ResearchClient(get)} />);
  click(/All test periods/);
  expect(
    await screen.findByRole("table", { name: "One trade per day results" }),
  ).toHaveTextContent("$1.9180");
  expect(
    screen.getByRole("table", { name: "Timing across the period" }),
  ).toHaveTextContent("PPO");
  click(/Synthetic example/);
  click(/^2026-03-06 to/);
  click(/Opening trades/);
  const details = screen.getByRole("table", {
    name: "Daily opening decisions",
  });
  expect(within(details).getByText("Stop signal")).toBeVisible();
  expect(details).toHaveTextContent("09:41");
  click(/^2026-03-09$/);
  expect(screen.getByText("Opening decisions · 2026-03-09")).toBeVisible();
  click(/Back to periods/);
  expect(screen.getByText("Inspect a saved block")).toBeVisible();
  expect(get).toHaveBeenCalledTimes(1);
  expect(get.mock.calls[0]).toContain("/api/v1/policy-history");
});

it("rejects forged totals, future rows, overlapping periods and a mixed study", async () => {
  const d = opening();
  const day = d.opening?.[0];
  if (!day) throw Error("Missing example");
  const a = day.orders[0];
  if (!a?.trade) throw Error("Missing trade");
  expect(alignedOpenings(d)).toBe(true);
  expect(alignedOpenings({ ...d, opening: [day] })).toBe(false);
  for (const item of [
    { ...day, missing: 2 },
    { ...day, observed: 0.5 },
    { ...day, train: { ...day.train, rows: 100 } },
    ...[
      { ...a, net: 1 },
      { ...a, outcome: "idle" as const, net: 0, trade: null },
      { ...a, trade: { ...a.trade, entry: 12 } },
      { ...a, trade: { ...a.trade, buy: 101 } },
      { ...a, trade: { ...a.trade, symbol: "BBB" } },
      { ...a, method: "range" as const },
    ].map((b) => ({ ...day, orders: [b, ...day.orders.slice(1)] })),
  ]) {
    expect(alignedOpenings({ ...d, opening: [item, day] })).toBe(false);
  }
  expect(alignedHistory(saved(d))).toBe(true);
  const overlapping = { windows: [...saved(d).windows, ...saved(d).windows] };
  expect(alignedHistory(overlapping)).toBe(false);
  expect(
    alignedHistory({ windows: [{ purpose: "reserved", blocks: [d] }] }),
  ).toBe(false);
  expect(alignedHistory({ windows: [] })).toBe(false);
  const client = new ResearchClient(
    vi.fn(async () => Response.json(overlapping)),
  );
  await expect(
    client.policyHistory(new AbortController().signal),
  ).rejects.toMatchObject({ code: "invalid_response" });
  expect(
    earlyRows([
      [{ method: "graph", outcome: "gap", net: null, trade: null }],
    ]).at(0)?.summary,
  ).toBeNull();
  expect(bookRows([], true)).toHaveLength(0);
});

it("preserves unranked methods and handles an unconfigured history", async () => {
  const client = new ResearchClient();
  vi.spyOn(client, "policyHistory").mockRejectedValue(
    new Error("private error"),
  );
  render(<PolicyLab client={client} />);
  click(/All test periods/);
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "comparison failed",
  );
  expect(screen.queryByText("private error")).toBeNull();
  const d = opening();
  const row = d.opening?.[0];
  if (!row) throw Error("Example missing");
  const gap: Early = {
    method: "graph",
    outcome: "gap",
    trade: null,
    net: null,
  };
  const failed = (state: Early) => ({
    ...row,
    orders: [...row.orders.slice(0, 4), state],
  });
  expect(
    alignedOpenings({
      ...d,
      opening: [failed(gap), failed({ ...gap, outcome: "not_run" })],
    }),
  ).toBe(true);
  expect(alignedOpenings({ ...d, opening: [failed(gap), row] })).toBe(false);
});
