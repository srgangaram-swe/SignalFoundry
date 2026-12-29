import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ApiError, ResearchClient, type PaperStatus } from "../src/api";
import { MarketWatch } from "../src/MarketWatch";
import { PaperConsole } from "../src/PaperConsole";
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
function renderMarket(state = watching(), next = watching(marketSample())) {
  const client = new ResearchClient();
  const action = vi
    .spyOn(client, "paperAction")
    .mockResolvedValue(response(next));
  const onRead = vi.fn();
  const view = render(
    <MarketWatch client={client} state={state} onRead={onRead} />,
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
  expect(onRead).toHaveBeenCalledWith(watching(marketSample()));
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
it("ends a watch after the closing clock", async () => {
  const { action } = renderMarket(
    watching(marketSample(false)),
    watching(marketSample(false)),
  );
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
