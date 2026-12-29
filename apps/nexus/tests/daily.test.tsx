import { act, render, screen, fireEvent } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { DailyLeaders } from "../src/DailyLeaders";
import { App } from "../src/App";
import { ResearchClient, type DailyBoard } from "../src/api";
import { catalog, job, evidence } from "./fixtures";

const first = {
  model: "ridge",
  job_id: job.job_id,
  configuration: "f".repeat(64),
  baseline: false,
  parameters: [{ name: "alpha", value: 2 }],
  net: 0.02,
  drawdown: -0.02,
  best_day: 0.06,
  worst_day: -0.02,
  two_percent_days: 2,
  target_days: 1,
  invested_days: 2,
  rank: 1,
};
const board: DailyBoard = {
  mode: "development_simulation",
  live_authorized: false,
  completed: 1,
  checked: 1,
  omitted: 0,
  cohorts: [
    {
      source: "bundle",
      strategy: "long_short",
      rebalance_days: 5,
      identity: "b".repeat(64),
      first: "2026-11-01",
      last: "2026-11-04",
      sessions: 4,
      passive: null,
      scores: [
        first,
        {
          ...first,
          configuration: "c".repeat(64),
          model: "historical_mean",
          baseline: true,
          parameters: [],
          rank: null,
          net: 0,
          drawdown: 0,
          best_day: 0,
          worst_day: 0,
          two_percent_days: 0,
          target_days: 0,
          invested_days: 0,
        },
      ],
    },
  ],
};
it.each([
  { two_percent_days: 0 },
  { two_percent_days: 5 },
  { invested_days: 5 },
])(
  "rejects inconsistent calendar counts in a passive reference %j",
  async (delta) => {
    const cohorts = board.cohorts.map((group) => ({
      ...group,
      passive: { ...first, ...delta, rank: null },
    }));
    const client = new ResearchClient(
      vi.fn(async () => Response.json({ ...board, cohorts })),
    );
    await expect(
      client.dailyBoard(new AbortController().signal),
    ).rejects.toMatchObject({ code: "invalid_response" });
  },
);
const page = { schema_version: "1.0.0", jobs: [job] } as const;
const tick = async (ms = 0) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  history.replaceState(null, "", "/");
});
it("checks the index every five seconds and updates on a new completed report", async () => {
  vi.useFakeTimers();
  const client = new ResearchClient(vi.fn(async () => Response.json(board)));
  const jobs = vi
    .spyOn(client, "jobs")
    .mockResolvedValue(page)
    .mockResolvedValueOnce({ ...page, jobs: [] })
    .mockResolvedValueOnce({ ...page, jobs: [] });
  const refresh = vi
    .spyOn(client, "dailyBoard")
    .mockResolvedValueOnce({ ...board, completed: 0, checked: 0, cohorts: [] });
  const view = render(<DailyLeaders client={client} />);
  await tick();
  expect(screen.getByText(/No comparable daily/)).toBeVisible();
  await tick(5000);
  expect(refresh).toHaveBeenCalledTimes(1);
  await tick(5000);
  expect(screen.getByText("6.00%")).toBeVisible();
  expect(screen.getByText("Idle")).toBeVisible();
  expect(screen.getByText("1 / 4")).toBeVisible();
  expect(screen.getByText("2 / 4")).toBeVisible();
  expect(screen.getByRole("columnheader", { name: "Days ≥ 2%" })).toBeVisible();
  expect(screen.getByText(/Rebalance every 5 sessions/)).toBeVisible();
  expect(screen.getByText("alpha = 2")).toBeVisible();
  expect(refresh).toHaveBeenCalledTimes(2);
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  await tick(5000);
  expect(jobs).toHaveBeenCalledTimes(3);
  hidden.mockReturnValue(false);
  fireEvent(document, new Event("visibilitychange"));
  await tick();
  expect(jobs).toHaveBeenCalledTimes(4);
  expect(refresh).toHaveBeenCalledTimes(2);
  refresh.mockRejectedValueOnce(new Error("Personal data"));
  fireEvent.click(screen.getByRole("button", { name: "Recheck evidence" }));
  await tick();
  expect(screen.getByRole("alert")).toHaveTextContent(
    "Daily results unavailable",
  );
  expect(screen.queryByText("6.00%")).toBeNull();
  refresh.mockResolvedValueOnce({
    ...board,
    omitted: 1,
    cohorts: board.cohorts.map((g) => ({
      ...g,
      source: "synthetic",
      passive: { ...first, net: 0.15, rank: null },
      scores: g.scores.slice(1),
    })),
  });
  await tick(5000);
  expect(screen.getByText(/No model beat cash/)).toBeVisible();
  expect(screen.getByText("15.00%")).toBeVisible();
  expect(screen.getByText(/incomplete reports excluded/)).toBeVisible();
  view.unmount();
  await tick(5000);
  expect(refresh.mock.calls.every((args) => args[0].aborted)).toBe(true);
});
it("can isolate one schedule and show the difference from holding", async () => {
  const results = {
    ...board,
    cohorts: board.cohorts.flatMap((g) => [
      { ...g, passive: { ...first, net: 0.05 } },
      {
        ...g,
        identity: "3".repeat(64),
        strategy: "long_only_topk",
        rebalance_days: 20,
        passive: { ...first, net: 0 },
      },
    ]),
  };
  const client = new ResearchClient(
    vi.fn(async (url: RequestInfo | URL) =>
      Response.json(
        typeof url === "string" && url.endsWith("jobs") ? page : results,
      ),
    ),
  );
  render(<DailyLeaders client={client} />);
  expect(await screen.findByText("-3.00 pp vs hold")).toBeVisible();
  fireEvent.change(screen.getByLabelText("Show comparison"), {
    target: { value: "3".repeat(64) },
  });
  expect(screen.queryByText("-3.00 pp vs hold")).toBeNull();
  expect(screen.getByText("+2.00 pp vs hold")).toBeVisible();
  expect(screen.getByText("Tied with hold")).toBeVisible();
});
it("copies a verified job back into the form without starting another run", async () => {
  const api = vi.fn(async (url: RequestInfo | URL) => {
    if (typeof url !== "string") throw new Error("Invalid request");
    if (url.endsWith("jobs")) return Response.json(page);
    if (url.endsWith("catalog")) return Response.json(catalog);
    if (url.endsWith("evidence")) return Response.json(evidence);
    return Response.json(board);
  });
  location.hash = "#leaders";
  render(<App client={new ResearchClient(api)} />);
  const select = await screen.findByLabelText("Model");
  fireEvent.change(select, { target: { value: "random_forest" } });
  fireEvent.click(screen.getByRole("button", { name: "Use 24 trees" }));
  expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toContain(
    "n_estimators",
  );
  fireEvent.click(
    await screen.findByRole("button", { name: /Use settings for ridge/ }),
  );
  await screen.findByRole("link", { name: "Daily leaderboard" });
  expect(select).toHaveValue("ridge");
  expect(screen.getByText(/Workflow: editing/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Run simulation" })).toBeDisabled();
});
it("offers a real benchmark for the bundle and restores the synthetic defaults", async () => {
  const bundle = {
    bundle_id: "d".repeat(64),
    rows: 3000,
    symbols: ["ABC", "XYZ"],
    date_min: "2012-01-03",
    date_max: "2016-09-06",
    limitations: [],
  };
  const client = new ResearchClient(
    vi.fn(async (url: RequestInfo | URL) =>
      Response.json(
        typeof url === "string" && url.endsWith("catalog")
          ? { ...catalog, datasets: [bundle] }
          : page,
      ),
    ),
  );
  render(<App client={client} />);
  const dataset = await screen.findByLabelText("Dataset");
  fireEvent.change(dataset, { target: { value: bundle.bundle_id } });
  const symbols = screen.getByLabelText("Benchmark symbol");
  expect(symbols).toHaveValue("ABC");
  fireEvent.change(symbols, { target: { value: "XYZ" } });
  expect(symbols).toHaveValue("XYZ");
  expect(screen.queryByText("Synthetic panel")).toBeNull();
  fireEvent.change(dataset, { target: { value: "synthetic" } });
  expect(screen.queryByLabelText("Benchmark symbol")).toBeNull();
  expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toContain(
    "BENCH",
  );
});
it("supports a direct ranking link, then returns to the same form", async () => {
  const client = new ResearchClient(
    vi.fn(async (url: RequestInfo | URL) => {
      if (typeof url !== "string") throw new Error("Invalid request");
      if (url.endsWith("jobs")) return Response.json(page);
      if (url.endsWith("catalog")) return Response.json(catalog);
      return Response.json(board);
    }),
  );
  location.hash = "#leaders";
  render(<App client={client} />);
  await screen.findByText(/Historical bundle/);
  const form = await screen.findByRole("textbox");
  fireEvent.click(screen.getByRole("link", { name: "Hide daily leaderboard" }));
  await act(async () => {
    location.hash = "";
    window.dispatchEvent(new Event("hashchange"));
  });
  expect(screen.queryByText("Daily model leaderboard")).toBeNull();
  expect(form).toBeVisible();
});
