import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ApiError, ResearchClient, type PaperStatus } from "../src/api";
import { App } from "../src/App";
import { MarketWatch } from "../src/MarketWatch";
import { PaperConsole } from "../src/PaperConsole";
import { catalog, json } from "./fixtures";
import { instant, marketSample, watching } from "./marketFixture";
import { offline } from "./minuteFixture";

const tick = async (ms = 0) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};
function response(status: PaperStatus) {
  return { status, artifact: null, account_digest: null };
}
function observation(reads: number, open = true): PaperStatus {
  const at = new Date().toISOString();
  const frame = marketSample(open, at);
  const state = watching({
    ...frame,
    requested_at: at,
    received_at: at,
    clock: { ...frame.clock, at },
  });
  if (!state.desk?.market) throw new Error("fixture");
  return {
    ...state,
    desk: { ...state.desk, market: { ...state.desk.market, reads } },
  };
}
function renderMarket(state = watching(), next?: PaperStatus) {
  const client = new ResearchClient();
  let reads = state.desk?.market?.reads ?? 0;
  const action = vi
    .spyOn(client, "paperAction")
    .mockImplementation(async () => response(next ?? observation(++reads)));
  const onRead = vi.fn();
  const view = render(
    <MarketWatch
      client={client}
      state={state}
      unverified={false}
      onReadStart={vi.fn()}
      onRead={onRead}
    />,
  );
  return { action, onRead, view };
}
function click(name: string) {
  fireEvent.click(screen.getByRole("button", { name }));
}
const watch = "Watch for 15 min";
beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(instant));
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  history.replaceState(null, "", "/");
});

it("does not poll on mount and keeps the request body closed", async () => {
  const { action, onRead } = renderMarket();
  await tick(10000);
  expect(action).not.toHaveBeenCalled();
  click("Check once");
  await tick();
  expect(action).toHaveBeenCalledExactlyOnceWith(
    { operation: "market", symbol: null },
    expect.any(AbortSignal),
  );
  expect(onRead).toHaveBeenCalledWith(observation(1));
  expect(screen.getByText(/Check complete/)).toBeVisible();
  await tick(5000);
  expect(action).toHaveBeenCalledTimes(1);
});
it("waits for a response, respects the five-second gap, and pauses", async () => {
  const { action } = renderMarket();
  click(watch);
  await tick(4999);
  expect(action).toHaveBeenCalledTimes(1);
  await tick(1);
  expect(action).toHaveBeenCalledTimes(2);
  click("Pause refresh");
  await tick(6000);
  expect(action).toHaveBeenCalledTimes(2);
  expect(screen.getByText(/Saved prices remain/)).toBeVisible();
});
it("bounds the watch even when the exchange stays open", async () => {
  const { action } = renderMarket();
  click(watch);
  await tick(901000);
  expect(action).toHaveBeenCalledTimes(180);
  expect(screen.getByText(/Watch ended/)).toBeVisible();
});
it("aborts a pending read on tab hide and ignores the late response", async () => {
  const { action, onRead } = renderMarket();
  let release: (() => void) | undefined;
  action.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        release = () => {
          resolve(response(watching(marketSample())));
        };
      }),
  );
  click(watch);
  await tick(15000);
  expect(action).toHaveBeenCalledTimes(1);
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  fireEvent(document, new Event("visibilitychange"));
  expect(action.mock.calls[0]?.[1].aborted).toBe(true);
  release?.();
  await tick();
  click(watch);
  expect(action).toHaveBeenCalledTimes(1);
  expect(onRead).not.toHaveBeenCalled();
  expect(screen.getByText(/tab was hidden/)).toBeVisible();
  hidden.mockReturnValue(false);
  fireEvent(document, new Event("visibilitychange"));
  await tick(5000);
  expect(action).toHaveBeenCalledTimes(1);
});
it("discards a failure that arrives after leaving the view", async () => {
  const { action, view } = renderMarket();
  action.mockRejectedValueOnce(new Error("late response"));
  click(watch);
  view.unmount();
  await tick();
  expect(action.mock.calls[0]?.[1].aborted).toBe(true);
});
it("distinguishes incomplete, fresh and expired quotes", async () => {
  renderMarket(watching(marketSample()));
  expect(screen.getByText("$23.41")).toBeVisible();
  expect(screen.getByText("12.81 bp")).toBeVisible();
  expect(screen.getByText("$23.43")).toBeVisible();
  expect(screen.getByText("No trade reported")).toBeVisible();
  expect(screen.getByText("One side only")).toBeVisible();
  expect(screen.getByText("No quote")).toBeVisible();
  await tick(10000);
  expect(screen.getByText("Historical")).toBeVisible();
  expect(screen.queryByText(/12.81 bp/)).toBeNull();
});
it.each([true, false])(
  "retires the session heading at the exchange boundary before expiry (open=%s)",
  async (open) => {
    const frame = marketSample(open);
    const label = open ? "Market open" : "Market closed";
    const boundary = open ? "next_close" : "next_open";
    frame.clock[boundary] = new Date(Date.parse(instant) + 1000).toISOString();
    const { action } = renderMarket(watching(frame));
    expect(screen.getByRole("heading", { name: label })).toBeVisible();
    await tick(1000);
    expect(
      screen.getByRole("heading", { name: "Last check · " + label }),
    ).toBeVisible();
    expect(screen.getByText("Historical")).toBeVisible();
    expect(screen.queryByText("12.81 bp")).toBeNull();
    expect(action).not.toHaveBeenCalled();
  },
);

it("labels stale and empty data independently", () => {
  const frame = marketSample(true, "2026-09-08T14:58:00Z");
  const source = watching(frame);
  if (!source.desk?.market?.snapshot) throw new Error("fixture");
  const rows = source.desk.market.snapshot.rows.map((r) =>
    r.symbol === "BBB" ? { ...r, state: "empty" as const } : r,
  );
  renderMarket({
    ...source,
    desk: {
      ...source.desk,
      market: { ...source.desk.market, snapshot: { ...frame, rows } },
    },
  });
  expect(screen.getByText("Empty book")).toBeVisible();
  expect(screen.getByText("Stale")).toBeVisible();
});
it("does not quietly retry a failed request or use the previous spread", async () => {
  const { action } = renderMarket(watching(marketSample()));
  action.mockRejectedValueOnce(
    new ApiError("market_profile", "Observation unavailable."),
  );
  click(watch);
  await tick(5100);
  expect(screen.getByRole("alert")).toHaveTextContent(
    "Observation unavailable.",
  );
  expect(screen.getByText("Historical")).toBeVisible();
  expect(action).toHaveBeenCalledTimes(1);
});

function pendingRead() {
  type Result = ReturnType<typeof response>;
  let resolve!: (value: Result) => void;
  let reject!: (cause: Error) => void;
  const promise = new Promise<Result>((accept, fail) => {
    resolve = accept;
    reject = fail;
  });
  return { promise, resolve, reject };
}

async function openFreshWatch() {
  history.replaceState(null, "", "#market");
  const client = new ResearchClient();
  vi.spyOn(client, "paperStatus").mockResolvedValue(observation(1));
  const action = vi
    .spyOn(client, "paperAction")
    .mockRejectedValue(new Error("Unexpected request"));
  render(<PaperConsole client={client} />);
  await tick();
  expect(screen.getByText("12.81 bp")).toBeVisible();
  expect(screen.getByText(/relative to the bid-ask midpoint/)).toBeVisible();
  return action;
}

function expectHistorical() {
  expect(screen.getByText(/Last check · Market open/)).toBeVisible();
  expect(screen.getByText("Historical")).toBeVisible();
  expect(screen.queryByText("Two sides")).toBeNull();
  expect(screen.queryByText("12.81 bp")).toBeNull();
  expect(screen.getByText("$23.41")).toBeVisible();
}

it("keeps an unrecorded rate-limit failure historical across Daily research", async () => {
  history.replaceState(null, "", "#market");
  const saved = observation(1);
  const attempts: unknown[] = [];
  const client = new ResearchClient(async (url, options) => {
    if (url === "/api/v1/catalog") return json(catalog);
    if (url === "/api/v1/jobs")
      return json({ schema_version: "1.0.0", jobs: [] });
    if (url !== "/api/v1/paper") throw new Error("Unexpected request");
    // A cadence refusal precedes the journal reservation. Both status reads
    // still return the same young snapshot with pending_or_failed false.
    if (options?.method === "GET") return json(saved);
    attempts.push(JSON.parse(options?.body as string) as unknown);
    if (attempts.length === 1)
      return json(
        {
          schema_version: "1.0.0",
          code: "market_cadence",
          detail: "Wait five seconds between market checks.",
        },
        429,
      );
    return json(response(observation(2)));
  });
  render(<App client={client} />);
  await tick();
  expect(screen.getByText("12.81 bp")).toBeVisible();
  click("Check once");
  await tick();
  expect(screen.getByRole("alert")).toHaveTextContent("Wait five seconds");
  expectHistorical();
  click("Daily research");
  click("Open paper operations");
  await tick();
  click("Market watch");
  await tick(5000);
  expectHistorical();
  expect(attempts).toEqual([{ operation: "market", symbol: null }]);
  click("Check once");
  await tick();
  expect(screen.getByText("12.81 bp")).toBeVisible();
  expect(attempts).toHaveLength(2);
});

it("withholds the spread through failure, navigation and retry until a newer read succeeds", async () => {
  const action = await openFreshWatch();
  const first = pendingRead();
  const retry = pendingRead();
  action.mockReturnValueOnce(first.promise).mockReturnValueOnce(retry.promise);
  click("Check once");
  expectHistorical();
  first.reject(new ApiError("market_data", "Cannot verify prices."));
  await tick();
  expect(screen.getByRole("alert")).toHaveTextContent("Cannot verify prices.");
  expectHistorical();
  click("Paper controls");
  click("Market watch");
  expectHistorical();
  await tick(5000);
  expect(action).toHaveBeenCalledTimes(1);
  click("Check once");
  expectHistorical();
  retry.resolve(response(observation(3)));
  await tick();
  expect(screen.getByText("Two sides")).toBeVisible();
  expect(screen.getByText("12.81 bp")).toBeVisible();
  expect(screen.queryByText(/unfinished/)).toBeNull();
  expect(action).toHaveBeenCalledTimes(2);
});

it.each(["Pause refresh", "Paper controls", "tab hide"])(
  "keeps an interrupted watch historical after %s and a late response",
  async (interrupt) => {
    const action = await openFreshWatch();
    const late = pendingRead();
    action
      .mockResolvedValueOnce(response(observation(2)))
      .mockReturnValueOnce(late.promise);
    click(watch);
    await tick(4999);
    expect(screen.getByText("12.81 bp")).toBeVisible();
    await tick(1);
    expectHistorical();
    if (interrupt === "tab hide") {
      const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
      fireEvent(document, new Event("visibilitychange"));
      hidden.mockReturnValue(false);
      fireEvent(document, new Event("visibilitychange"));
    } else {
      click(interrupt);
      if (interrupt === "Paper controls") click("Market watch");
    }
    expect(action.mock.calls[1]?.[1].aborted).toBe(true);
    late.resolve(response(observation(3)));
    await tick();
    expectHistorical();
    expect(action).toHaveBeenCalledTimes(2);
  },
);

it("rejects a replay of the most recent successful watch response", async () => {
  const action = await openFreshWatch();
  action.mockResolvedValue(response(observation(2)));
  click(watch);
  await tick(5000);
  expect(screen.getByRole("alert")).toHaveTextContent("Could not verify");
  expectHistorical();
  expect(action).toHaveBeenCalledTimes(2);
});
it("ends a watch after the closing clock", async () => {
  const { action } = renderMarket(observation(1, false), observation(2, false));
  click(watch);
  await tick(5100);
  expect(screen.getByText(/Next open/)).toBeVisible();
  expect(screen.getByText(/Automatic checks are paused/)).toBeVisible();
  expect(action).toHaveBeenCalledTimes(1);
});
it.each([
  watching(),
  { ...watching(marketSample()), enabled: true },
  watching(marketSample(), true),
  { ...watching(marketSample()), stopped: true },
  { ...watching(marketSample()), config_identity: "1".repeat(64) },
])("never installs an inconsistent response", async (next) => {
  const { onRead } = renderMarket(watching(), next);
  click(watch);
  await tick();
  expect(onRead).not.toHaveBeenCalled();
  expect(screen.getByRole("alert")).toHaveTextContent(/Could not verify/);
});
it.each([
  offline,
  { ...watching(), stopped: true },
  { ...watching(), enabled: true },
])("keeps other modes offline", (state) => {
  renderMarket(state);
  expect(screen.queryByText(watch)).toBeNull();
});
it("refuses to label one feed as another and remembers a failure", () => {
  renderMarket({ ...watching(marketSample(), true), feed: "sip" });
  expect(screen.getByRole("alert")).toHaveTextContent("disagree");
  expect(screen.getByText(/unfinished/)).toBeVisible();
  expect(screen.queryByText("$23.41")).toBeNull();
});
it("shares the status and independent stop with paper controls", async () => {
  const client = new ResearchClient();
  vi.spyOn(client, "paperStatus").mockResolvedValue(watching());
  const call = vi
    .spyOn(client, "paperAction")
    .mockImplementation(async (action) =>
      response(
        action.operation === "market"
          ? watching(marketSample())
          : { ...watching(), stopped: true, desk: null },
      ),
    );
  render(<PaperConsole client={client} />);
  await tick();
  click("Market watch");
  click(watch);
  await tick();
  expect(screen.getByText("$23.44")).toBeVisible();
  click("Emergency stop");
  await tick(10000);
  expect(call.mock.calls.map((args) => args[0].operation)).toEqual([
    "market",
    "stop",
  ]);
  expect(screen.queryByText(watch)).toBeNull();
});
