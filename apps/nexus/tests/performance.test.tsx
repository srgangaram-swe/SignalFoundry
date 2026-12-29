import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  ResearchClient,
  type Portfolio as Snapshot,
  type Tape,
} from "../src/api";
import { Backtests } from "../src/Backtests";
import { CapitalReview } from "../src/CapitalReview";
import { Portfolio } from "../src/Portfolio";
import { Target, percent } from "../src/Returns";
import { SessionCheck } from "../src/SessionCheck";
import illustration from "../../../docs/evidence/workstation/session-check.json";
import { elapsed, events, leaderboard, line } from "../src/performance";
import { account, disconnected, review, tape } from "./performanceFixture";

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const click = (name: string | RegExp) => fireEvent.click(button(name));
it("counts both boundaries and subtracts the best day once without changing trades", () => {
  let balance = illustration.opening_usd;
  const days = illustration.days.map(({ gross, costs }) => {
    const net = gross - costs;
    const pct = (100 * net) / balance;
    balance += net;
    return { net, costs, pct, reached: pct >= 5 };
  });
  const el = render(<SessionCheck days={days} />);
  expect(screen.getByText("2 of 4 days reached 2%")).toBeVisible();
  expect(screen.getByText("1 of 4 days reached 5%")).toBeVisible();
  expect(screen.getByText("$24.50")).toBeVisible();
  expect(screen.getByText("$22.75")).toBeVisible();
  expect(screen.getByText("-$1.00")).toBeVisible();
  const threshold = { net: 25.5, costs: 0.5, pct: 5, reached: true };
  el.rerender(<SessionCheck days={[threshold, threshold]} />);
  expect(screen.getByText("$25.50")).toBeVisible();
  el.rerender(<SessionCheck days={[]} />);
  expect(el.container).toBeEmptyDOMElement();
});
const fixed = Date.parse("2026-11-02T14:31:00Z");
const tick = async (ms = 0) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};
const clientFor = (data: unknown) =>
  new ResearchClient(vi.fn(async () => Response.json(data)));
function bench(client: ResearchClient, select = vi.fn()) {
  return render(
    <Backtests
      client={client}
      artifact={tape.artifact}
      symbols={["AAA", "BBB"]}
      selected="AAA"
      select={select}
    />,
  );
}
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("matched historical replays", () => {
  it.each([-0.1, 0.1])(
    "starts the next day flat after a %s dollar result and only reveals marks through the cursor",
    (prior) => {
      const run = tape.runs[0];
      const first = run?.daily[0];
      const frame = tape.dates[0];
      if (!run || !first || !frame) throw new Error("Missing test session");
      const balance = tape.starting_equity + prior;
      const finish = 1.25;
      const replay = {
        ...tape,
        sessions: 2,
        dates: [
          { ...frame, last: 1 },
          { ...frame, day: "2026-11-03", first: 2, last: 5 },
        ],
        runs: [
          {
            ...run,
            values: [
              0,
              prior,
              prior,
              prior - 0.0015,
              prior - 0.055,
              prior + finish,
            ],
            daily: [
              { ...first, net: prior, pct: prior / 5 },
              {
                ...first,
                opening_equity: balance,
                net: finish,
                pct: (100 * finish) / balance,
              },
            ],
          },
        ],
      };
      const at = (index: number) => {
        const focus = leaderboard(replay, index)[0];
        if (!focus) throw new Error("Missing replay row");
        return <Target data={replay} focus={focus} index={index} />;
      };
      const view = render(at(2));
      const flat = screen.getByText("$0.00 · 0.000%");
      expect(flat).not.toHaveClass("negative");
      expect(flat).not.toHaveClass("positive");
      expect(
        screen.getByText(prior < 0 ? "5% target $25.00" : "5% target $25.01"),
      ).toBeVisible();
      view.rerender(at(3));
      expect(screen.getByText("-$0.0015 · -0.00030%")).toHaveClass("negative");
      view.rerender(at(4));
      expect(screen.getByText("-$0.06 · -0.011%")).toHaveClass("negative");
      view.rerender(at(5));
      expect(screen.getByText("$1.25 · 0.250%")).toHaveClass("positive");
      view.rerender(at(2));
      expect(screen.getByText("$0.00 · 0.000%")).toBeVisible();
    },
  );
  it("distinguishes small nonzero returns from a flat day", () => {
    expect(percent(-0)).toBe("0.000%");
    expect(percent(0.00012)).toBe("0.00012%");
    expect(percent(-0.00012)).toBe("-0.00012%");
    expect(percent(0.001)).toBe("0.001%");
    expect(percent(-0.000365)).toBe("-0.00037%");
    expect(percent(1.2345)).toBe("1.235%");
  });
  it("moves ranks using only the visible prefix, charges both legs and treats ties consistently", () => {
    expect(leaderboard(tape, 0).every((r) => r.rank === null)).toBe(true);
    expect(leaderboard(tape, 2)[0]).toMatchObject({
      rank: 1,
      realized: 0,
      fees: 0.011,
      shares: 1,
      run: { model: "mean_reversion" },
    });
    expect(leaderboard(tape, 4)[0]?.run.model).toBe("momentum");
    const rows = leaderboard(tape, 6);
    expect(rows[0]?.realized).toBeCloseTo(1.978);
    expect(rows[0]).toMatchObject({ shares: 0, fees: 0.022, unrealized: 0 });
    const sample = tape.runs[1];
    if (!sample) throw new Error("Missing synthetic strategy");
    const same = tape.runs.map((r) => ({ ...sample, model: r.model }));
    expect(
      leaderboard({ ...tape, runs: same }, 6).map((r) => [r.rank, r.run.model]),
    ).toEqual([
      [1, "mean_reversion"],
      [1, "momentum"],
      [1, "ridge"],
      [1, "selective_momentum"],
      [1, "selective_reversion"],
    ]);
    expect(events(tape, "momentum").slice(0, 3)).toEqual([4, 6, 8]);
    expect(events(tape, "ridge")).toEqual([]);
    expect(elapsed(60 * 60 * 103 + 122.7)).toBe("103:02:02");
    expect(elapsed(-1)).toBe("00:00:00");
  });
  it("preserves intrabin extrema and their order without revealing future prices", () => {
    const values = Array.from({ length: 5000 }, (_, i) =>
      i === 1 ? -5 : i === 2 ? 7 : i === 4200 ? 80 : 0,
    );
    const path = line(values, 4000, -5, 7);
    expect(path.indexOf(",202.00")).toBeGreaterThan(0);
    expect(path.indexOf(",8.00")).toBeGreaterThan(path.indexOf(",202.00"));
    expect(path).toBe(line(values.slice(0, 4001), 4000, -5, 7));
    expect(path.split(" ").length).toBeLessThanOrEqual(2560);
  });
  it("runs an actual contract through the client, pages trades and jumps only within the selected model", async () => {
    const select = vi.fn();
    const fetcher = vi.fn(async () => Response.json(tape));
    bench(new ResearchClient(fetcher), select);
    await screen.findByText("Model leaderboard");
    expect(screen.getByText(/Ranked by P&L/)).toBeVisible();
    expect(screen.getByText(/00:44:00/)).toBeVisible();
    expect(
      within(
        screen.getByRole("region", { name: "Backtest trade history" }),
      ).getAllByRole("row"),
    ).toHaveLength(9);
    expect(screen.getByText("0 of 1 days reached 5%")).toBeVisible();
    expect(screen.getByText(/of 1 days reached 2%/)).toBeVisible();
    expect(screen.getByText(/2% target/)).toBeVisible();
    expect(screen.getByText("No other days")).toBeVisible();
    expect(screen.getByText(/ceiling is an upper bound/)).toBeVisible();
    click("Older");
    expect(
      within(
        screen.getByRole("region", { name: "Backtest trade history" }),
      ).getAllByRole("row"),
    ).toHaveLength(3);
    click("Newer");
    click(/Ridge.*No trades/);
    expect(button("First trade")).toBeDisabled();
    expect(screen.getByText(/five-minute forecast/)).toBeVisible();
    click(/Momentum.*closed/);
    click("First trade");
    expect(screen.getByText("00:04:00")).toBeVisible();
    expect(screen.getByText(/AAA entered at/)).toHaveTextContent(
      "Held 00:00:00",
    );
    expect(screen.getByText(/Cash is ahead/)).toBeVisible();
    click("Next fill");
    expect(screen.getByText("00:06:00")).toBeVisible();
    expect(screen.getByText(/Flat · Mark/)).toBeVisible();
    click("Final results");
    click("BBB");
    expect(select).toHaveBeenCalledWith("BBB");
    click("Run backtest");
    expect(await screen.findByText("Model leaderboard")).toBeVisible();
    expect(fetcher).toHaveBeenCalledTimes(2);
  });
  it("moves the clock and P&L every five seconds, stops on pause, hide, seek and completion", async () => {
    bench(clientFor(tape));
    await screen.findByText("Model leaderboard");
    vi.useFakeTimers();
    click("Start replay");
    expect(screen.getByText(/No model has opened/)).toBeVisible();
    const slider = screen.getByRole("slider");
    await tick(4999);
    expect(slider).toHaveValue("0");
    expect(screen.queryByText("Without best day")).toBeNull();
    await tick(1);
    expect(slider).toHaveValue("1");
    expect(screen.getByText(/Cash is ahead/)).toBeVisible();
    const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    await tick(5000);
    expect(slider).toHaveValue("1");
    hidden.mockReturnValue(false);
    await tick(5000);
    expect(slider).toHaveValue("2");
    expect(screen.getByText(/Ranked by P&L/)).toBeVisible();
    click("Pause");
    await tick(10000);
    expect(slider).toHaveValue("2");
    fireEvent.change(slider, { target: { value: "5" } });
    expect(screen.getByText(/Held 00:01:00/)).toBeVisible();
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "60" } });
    click("Resume");
    await tick(5000);
    expect(slider).toHaveValue("44");
    expect(button("Start replay")).toBeEnabled();
  });
  it("rejects incompatible, duplicated, out-of-order and mispriced histories", async () => {
    const signal = new AbortController().signal;
    const r = tape.runs[1],
      d = r?.deals[0],
      first = tape.times[0];
    if (!r || !d || !first) throw new Error("Missing test deal");
    const broken: Partial<Tape>[] = [
      { symbol: "BBB" },
      { artifact: "a".repeat(64) },
      { prices: [1] },
      { sessions: 4 },
      { starting_equity: 101 },
      { runs: tape.runs.map(() => r) },
      { times: tape.times.map(() => first) },
      { prices: tape.prices.map(() => 0) },
      ...[
        { values: [1] },
        { deals: [{ ...d, opened: d.closed }] },
        { deals: [{ ...d, closed: 52 }] },
        { deals: [d, d] },
        { deals: [{ ...d, cumulative: 50 }] },
      ].map((p) => ({
        runs: tape.runs.map((u) => (u === r ? { ...r, ...p } : u)),
      })),
    ];
    for (const changes of broken)
      await expect(
        clientFor({ ...tape, ...changes }).backtest(
          { symbol: "AAA", artifact: tape.artifact },
          signal,
        ),
      ).rejects.toBeInstanceOf(ApiError);
  });
  it("recovers from a failed run and cancels requests when navigating away", async () => {
    const client = clientFor(tape);
    const request = vi
      .spyOn(client, "backtest")
      .mockRejectedValueOnce(new ApiError("bad", "Missing files"))
      .mockRejectedValueOnce(new Error("fail"));
    const view = bench(client);
    expect(await screen.findByRole("alert")).toHaveTextContent("Missing files");
    click("Run backtest");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Check the saved inputs",
    );
    click("Run backtest");
    await screen.findByText("Model leaderboard");
    view.unmount();
    expect(request.mock.calls.every((c) => c[1].aborted)).toBe(true);
  });
});

describe("read-only broker view", () => {
  it("never presents an unconnected account as zero shares or polls it repeatedly", async () => {
    const client = clientFor(disconnected),
      replay = vi.fn();
    const request = vi.spyOn(client, "portfolio");
    vi.useFakeTimers();
    render(<Portfolio client={client} replay={replay} />);
    await tick(10000);
    expect(request).toHaveBeenCalledTimes(1);
    expect(screen.getByText("NO ACCOUNT CONNECTED")).toBeVisible();
    expect(screen.queryByText("$0.00")).toBeNull();
    click("Open historical replay");
    expect(replay).toHaveBeenCalledOnce();
  });
  it("updates the session, cumulative P&L, holdings and closed lots each visible tick", async () => {
    vi.useFakeTimers({ now: fixed });
    const client = clientFor(disconnected);
    const read = vi
      .spyOn(client, "portfolio")
      .mockImplementation(async () =>
        account(Date.now(), Date.now() === fixed ? 1 : 11),
      );
    render(<Portfolio client={client} replay={vi.fn()} />);
    await tick();
    expect(screen.getByText("00:01:00")).toBeVisible();
    expect(screen.getByText("$1.50")).toBeVisible();
    expect(
      within(
        screen.getByRole("region", { name: "Account holdings" }),
      ).getByText("$20.50"),
    ).toBeVisible();
    await tick(4999);
    expect(read).toHaveBeenCalledTimes(1);
    await tick(1);
    expect(screen.getByText("00:01:05")).toBeVisible();
    expect(screen.getByText("$11.50")).toBeVisible();
    click("Older");
    expect(
      within(
        screen.getByRole("region", { name: "Closed account lots" }),
      ).getAllByRole("row"),
    ).toHaveLength(2);
    click("Newer");
    click("Pause updates");
    expect(screen.queryByText("$11.50")).toBeNull();
    await tick(20000);
    expect(read).toHaveBeenCalledTimes(2);
    click("Resume updates");
    await tick();
    expect(read).toHaveBeenCalledTimes(3);
    const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    fireEvent(document, new Event("visibilitychange"));
    expect(screen.getByRole("alert")).toHaveTextContent("Balances hidden");
    await tick(5000);
    expect(read).toHaveBeenCalledTimes(3);
    hidden.mockReturnValue(false);
    fireEvent(document, new Event("visibilitychange"));
    await tick();
    expect(screen.getByText("00:01:30")).toBeVisible();
  });
  it("expires old figures while a request hangs, avoids overlap and aborts on hide", async () => {
    vi.useFakeTimers({ now: fixed });
    const client = clientFor(disconnected);
    let finish!: (data: Snapshot) => void;
    const pending = new Promise<Snapshot>((resolve) => {
      finish = resolve;
    });
    const read = vi
      .spyOn(client, "portfolio")
      .mockResolvedValueOnce(account(fixed))
      .mockReturnValueOnce(pending)
      .mockResolvedValueOnce(disconnected);
    render(<Portfolio client={client} replay={vi.fn()} />);
    await tick();
    await tick(5000);
    await tick(5000);
    expect(read).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("alert")).toHaveTextContent("stale");
    expect(screen.queryByText("$1.50")).toBeNull();
    const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    fireEvent(document, new Event("visibilitychange"));
    expect(read.mock.calls[1]?.[0].aborted).toBe(true);
    finish(account(Date.now()));
    await tick();
    expect(screen.queryByText("$1.50")).toBeNull();
    hidden.mockReturnValue(false);
    fireEvent(document, new Event("visibilitychange"));
    await tick();
    expect(screen.getByText("NO ACCOUNT CONNECTED")).toBeVisible();
  });
  it("rejects stale reads and explains missing data, mixed inventory and an empty account", async () => {
    vi.useFakeTimers({ now: fixed });
    const client = clientFor(disconnected);
    const empty: Snapshot = {
      ...disconnected,
      environment: "alpaca-live",
      market_open: false,
      observed_at: new Date(fixed).toISOString(),
      restricted: true,
    };
    vi.spyOn(client, "portfolio")
      .mockResolvedValueOnce(account(fixed - 10000))
      .mockRejectedValueOnce(new ApiError("test", "Read refused"))
      .mockRejectedValueOnce(new Error())
      .mockResolvedValueOnce({ ...empty, problem: "incomplete", fills: 400 })
      .mockResolvedValueOnce({
        ...empty,
        restricted: false,
        realized: "0",
        unrealized: "0",
        total: "0",
      });
    render(<Portfolio client={client} replay={vi.fn()} />);
    await tick();
    expect(screen.getByRole("alert")).toHaveTextContent("stale");
    click("Refresh now");
    await tick();
    expect(screen.getByRole("alert")).toHaveTextContent("Read refused");
    click("Refresh now");
    await tick();
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Account refresh failed",
    );
    click("Refresh now");
    await tick();
    expect(screen.getByText(/LIVE ACCOUNT/)).toBeVisible();
    expect(screen.getByText(/Session P&L is unavailable/)).toBeVisible();
    expect(screen.getByText("400+")).toBeVisible();
    expect(screen.getByText(/Account restricted/)).toBeVisible();
    click("Pause updates");
    click("Resume updates");
    await tick();
    expect(screen.getByText(/No closed trades/)).toBeVisible();
  });
});
describe("capital review", () => {
  it("refreshes evidence without granting authority", async () => {
    const client = clientFor(review);
    const read = vi.spyOn(client, "capitalReview");
    render(<CapitalReview client={client} />);
    expect(
      await screen.findByText("17 of 17 requirements unmet"),
    ).toBeVisible();
    expect(screen.getByText(/\$0 authorized/)).toBeVisible();
    read
      .mockRejectedValueOnce(new ApiError("review", "Check artifacts"))
      .mockRejectedValueOnce(new Error())
      .mockResolvedValueOnce({ ...review, qualification: "invalid" })
      .mockResolvedValueOnce({
        ...review,
        context: "paper",
        qualification: "verified",
        period: { ...review.period, reported: review.reviewed, missing: 3 },
        items: review.items.map((i, n) =>
          n === 1
            ? {
                ...i,
                met: true,
                reference: review.checklist,
                measured_at: review.reviewed,
              }
            : i,
        ),
      });
    click("Check evidence");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Check artifacts",
    );
    click("Check evidence");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "review unavailable",
    );
    click("Check evidence");
    await screen.findByText(/expired/);
    click("Check evidence");
    await screen.findByText("16 of 17 requirements unmet");
    expect(screen.getByText(/passed its source review/)).toBeVisible();
    fireEvent.click(screen.getByText(/Research and paper results/));
    expect(screen.getByText(/Recorded · Check 2/)).toBeVisible();
  });
});
