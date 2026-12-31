import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import {
  type PaceHistory,
  ResearchClient,
  DEADLINE_MS,
  TIMING_REFIT_MS,
} from "../src/api";
import { PolicyLab } from "../src/PolicyLab";
import { validPace } from "../src/paceData";
import { bounds, forecasts, turnover } from "../src/paceResults";
import { PaceView } from "../src/PaceView";
import {
  paceHistory,
  pacePanel,
  limited,
  ticket,
  type Trade,
  type Panel,
} from "./paceFixture";

const click = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }));
const table = (name: string) => screen.getByRole("table", { name });
const client = (data: unknown) =>
  new ResearchClient(vi.fn(async () => Response.json(data)));
function one<T>(a: T[], i = 0): T {
  const v = a[i];
  if (!v) throw new Error("Bad fixture index");
  return v;
}
const request = (x: unknown, refit = false) =>
  client(x).pace(new AbortController().signal, refit);

it("opens the turnover ledger, separates funding assumptions and refits with no browser parameters", async () => {
  const data = { blocks: [limited()] };
  const fetcher = vi.fn<typeof fetch>(async () => Response.json(data));
  render(<PolicyLab client={new ResearchClient(fetcher)} />);
  click("Frequency & FFT");
  expect(await screen.findByText("Synthetic timing study")).toBeVisible();
  expect(fetcher).toHaveBeenCalledWith(
    "/api/v1/pace",
    expect.objectContaining({ method: "GET" }),
  );
  expect(table("Turnover by strategy")).toHaveTextContent("−$0.9000");
  expect(table("Timing trades")).toHaveTextContent("BBB");
  expect(screen.getByText(/5 attempts · 1 blocked/)).toBeVisible();
  click("Immediate reuse");
  expect(screen.getByText(/6 attempts · 0 blocked/)).toBeVisible();
  expect(table("Timing trades")).toHaveTextContent("10:36");
  click("Settled cash");
  click("Dip · every 40 min");
  expect(table("Timing trades")).toHaveTextContent("AAA");
  fireEvent.change(screen.getByLabelText("Session"), {
    target: { value: "1" },
  });
  expect(screen.getByText("No trades on this date.")).toBeVisible();
  click("FFT & STFT");
  expect(table("Frequency forecast errors")).toHaveTextContent("5.6000");
  click("15 min");
  expect(table("Frequency forecast errors")).toHaveTextContent("15.6000");
  click("Perfect hindsight");
  expect(screen.getByText("0 / 1 complete")).toBeVisible();
  expect(screen.getByText("$6.5000")).toBeVisible();
  expect(screen.getByText("$6.0000 per day")).toBeVisible();
  expect(table("Perfect hindsight by daily cap")).toHaveTextContent("1 / 1");
  expect(screen.getByText(/Even with perfect timing/)).toHaveTextContent("10");
  click("Trading costs");
  click("Refit timing block");
  expect(await screen.findByText("Synthetic timing study")).toBeVisible();
  expect(fetcher).toHaveBeenLastCalledWith(
    "/api/v1/pace",
    expect.objectContaining({ method: "POST", body: "{}" }),
  );
  expect(
    screen.getByRole("button", { name: "Frequency & FFT" }),
  ).toHaveAttribute("aria-pressed", "false");
});

it("reconciles average errors, spending, block resets and a cost stress", () => {
  const a = pacePanel();
  const b = {
    ...pacePanel(),
    days: ["2026-03-12", "2026-03-13"],
    plan_digest: "d".repeat(64),
  };
  const data = { blocks: [a, b] };
  expect(validPace(data)).toBe(true);
  const { result: r } = turnover(data, "settled", "fast");
  expect(r).toMatchObject({
    wins: 2,
    idle: 2,
    hits: 0,
    gross: 2,
    best: 0.979,
    fees: 0.042,
    without: 0.979,
  });
  expect(r?.stressed).toBeCloseTo(1.916);
  expect(bounds(data)).toMatchObject({
    complete: 2,
    total: 4,
    shared: 12,
    scheduled: { peak: 6, gross: 6.5, shared: 6, intact: 0 },
  });
  expect(forecasts(data, 5)[0]).toMatchObject({
    n: 80,
    test: 5,
    zero: 5,
    rank: 0.4,
  });
  expect(validPace({ blocks: [] })).toBe(false);
  expect(validPace({ blocks: [a, a] })).toBe(false);
  expect(validPace({ blocks: [a, { ...b, days: a.days }] })).toBe(false);
  expect(validPace({ blocks: [a, { ...b, build: "f".repeat(64) }] })).toBe(
    false,
  );
});

it("rejects forged forecast grids, false calendar rows, inconsistent totals and missing books", async () => {
  const modify = [
    (p: Panel) => {
      p.days[0] = "2026-03-07";
    },
    (p: Panel) => {
      p.days[0] = "2026-02-31";
    },
    (p: Panel) => {
      p.worker.xgboost = "2.1";
    },
    (p: Panel) => {
      p.symbols[1] = "AAA";
    },
    (p: Panel) => {
      p.envelope[1] = 1.2;
    },
    (p: Panel) => {
      p.scheduled_envelope[1] = 1.25;
    },
    (p: Panel) => {
      one(p.sessions).frictionless = 6.0000000001;
    },
    (p: Panel) => {
      one(p.sessions).frictionless = 5;
    },
    (p: Panel) => {
      one(p.sessions).frictionless = 11;
    },
    (p: Panel) => {
      one(p.sessions).scheduled[1] = 1.1;
    },
    (p: Panel) => {
      one(p.sessions).scheduled[3] = 1;
    },
    (p: Panel) => {
      one(p.sessions).scheduled[45] = 7;
    },
    (p: Panel) => {
      one(p.sessions).scheduled[1] = 0.9;
    },
    (p: Panel) => {
      one(p.sessions).opportunities[3] = 1;
    },
    (p: Panel) => {
      one(p.sessions).available = 1100;
    },
    (p: Panel) => {
      one(one(p.sessions).scores).ranked = 10;
    },
    (p: Panel) => {
      one(one(p.sessions).scores).zero = 4;
    },
    (p: Panel) => {
      one(p.sessions).scores.reverse();
    },
    (p: Panel) => {
      one(p.books).sessions.pop();
    },
    (p: Panel) => {
      p.books.reverse();
    },
    (p: Panel) => {
      one(one(p.books).sessions).rejected = 1;
    },
    (p: Panel) => {
      one(one(p.books).sessions).net = null;
    },
    (p: Panel) => {
      one(one(p.books, 2).sessions).net = 1;
    },
    (p: Panel) => {
      one(one(p.books, 2).sessions).orders.push(ticket());
    },
    (p: Panel) => {
      one(one(p.books, 2).sessions).orders.splice(0);
      one(one(p.books, 2).sessions).net = 0;
    },
    (p: Panel) => {
      const d = one(one(p.books, 2).sessions);
      d.orders = [{ ...ticket(), buy: 11, sell: 12, net: 0.977 }];
      d.net = 0.977;
    },
  ];
  for (const change of modify) {
    const p = pacePanel();
    change(p);
    expect(validPace({ blocks: [p] })).toBe(false);
    await expect(request({ blocks: [p] })).rejects.toMatchObject({
      code: "invalid_response",
    });
  }
  const extra = {
    ...pacePanel(),
    days: ["2026-03-12", "2026-03-13"],
    plan_digest: "d".repeat(64),
  };
  await expect(
    request({ blocks: [pacePanel(), extra] }, true),
  ).rejects.toMatchObject({ code: "invalid_response" });
  await expect(
    request({ blocks: [{ ...pacePanel(), order_authorized: true }] }),
  ).rejects.toBeInstanceOf(Error);
});

it("checks every ticket and any mismatch before cash runs out", () => {
  const changes: ((t: Trade) => void)[] = [
    (t) => {
      t.net = null;
    },
    (t) => {
      t.status = "gap";
    },
    (t) => {
      t.buy = null;
    },
    (t) => {
      t.low = 15;
    },
    (t) => {
      t.low = 8;
    },
    (t) => {
      t.signal.close = 8;
    },
    (t) => {
      t.signal.dip = 1;
    },
    (t) => {
      t.signal.symbol = "ZZZ";
    },
    (t) => {
      t.signal.bounce = true;
    },
    (t) => {
      t.signal.minute = 76;
    },
    (t) => {
      t.signal.prediction = 50;
    },
  ];
  for (const change of changes) {
    const data = paceHistory();
    change(one(one(one(one(data.blocks).books, 1).sessions).orders));
    expect(validPace(data)).toBe(false);
  }
  const data = { blocks: [limited()] };
  const d = one(one(one(data.blocks).books, 17).sessions);
  d.orders.pop();
  d.net = -0.9;
  expect(validPace(data)).toBe(false);
});

it("retains interruptions and suppresses a score for the incomplete strategy", async () => {
  const p = pacePanel();
  p.source = "historical";
  p.backend = "xgboost";
  p.worker.xgboost = "3.2";
  for (const b of p.books) {
    if (b.rule === "fast") {
      const d = one(b.sessions, 1);
      d.net = null;
      d.orders = [
        {
          ...ticket(),
          buy: null,
          sell: null,
          low: null,
          status: "gap",
          net: null,
        },
      ];
    }
  }
  const data = { blocks: [p] };
  expect(await request(data)).toEqual(data);
  expect(turnover(data, "immediate", "fast").result).toBeNull();
  render(<PolicyLab client={client(data)} />);
  click("Frequency & FFT");
  expect(await screen.findByText("Historical timing simulation")).toBeVisible();
  expect(
    within(table("Turnover by strategy")).getByText(/Incomplete/),
  ).toBeVisible();
  fireEvent.change(screen.getByLabelText("Session"), {
    target: { value: "1" },
  });
  expect(table("Timing trades")).toHaveTextContent("gap");
  expect(screen.getByText(/stopped before/)).toBeVisible();
});

it("recognizes gaps, losses and both price ceilings separately from scored trades", () => {
  const cases: Partial<Trade>[] = [
    { status: "entry_limit", buy: 101, sell: null, low: null },
    { status: "exit_limit", buy: 90, sell: 105, low: 88 },
    { status: "loss_limit", buy: 50, sell: 60, low: 24 },
    { status: "gap", buy: 30, sell: null, low: null },
  ];
  for (const item of cases) {
    const panel = pacePanel();
    for (const b of panel.books) {
      if (!["screened", "rank_time", "bounce"].includes(b.rule)) continue;
      const d = one(b.sessions, 1);
      d.net = null;
      const t = ticket();
      Object.assign(t.signal, {
        dip: -50,
        bounce: true,
        prediction: b.rule === "bounce" ? null : 35,
      });
      d.orders = [{ ...t, ...item, net: null }];
    }
    expect(validPace({ blocks: [panel] })).toBe(true);
  }
});

it("handles one session, undefined rank and no hindsight path to $10", () => {
  const p = pacePanel();
  p.days.pop();
  p.sessions.pop();
  for (const b of p.books) b.sessions.pop();
  const data: PaceHistory = { blocks: [p] };
  const small = p.envelope.map((_, i) => (i === 0 ? 0 : 1));
  p.envelope = small;
  one(p.sessions).opportunities = small;
  p.scheduled_envelope = small;
  one(p.sessions).scheduled = small;
  one(p.sessions).frictionless = 1.1;
  expect(validPace(data)).toBe(true);
  render(<PaceView data={data} />);
  expect(table("Turnover by strategy")).toHaveTextContent("n/a");
  click("FFT & STFT");
  expect(table("Frequency forecast errors")).toHaveTextContent("n/a");
  click("Perfect hindsight");
  expect(screen.getByText(/No observed day/)).toBeVisible();
});

it("shows when all days have gaps and rejects a winning subset above the zero-cost bound", () => {
  const data = paceHistory();
  const p = one(data.blocks);
  for (const s of p.sessions) {
    s.missing = 1;
    s.scheduled = s.scheduled.map((_, i) => (i ? 0.979 : 0));
    s.frictionless = 1;
  }
  p.scheduled_envelope = p.scheduled_envelope.map(
    (_, i) => Math.min(2, i) * 0.979,
  );
  expect(validPace(data)).toBe(true);
  render(<PaceView data={data} />);
  click("Perfect hindsight");
  expect(screen.getByText("No complete days")).toBeVisible();
  one(p.sessions).frictionless = 0.99;
  expect(validPace(data)).toBe(false);
});

it("gives only an explicit timing refit a longer bounded deadline", async () => {
  vi.useFakeTimers();
  try {
    const aborted = vi.fn();
    const transport = vi.fn<typeof fetch>(
      (_url, opts) =>
        new Promise<Response>((_ok, no) => {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              aborted();
              no(new Error("late"));
            },
            { once: true },
          );
        }),
    );
    const api = new ResearchClient(transport);
    const signal = new AbortController().signal;
    const matches = [false, true].map((r) =>
      expect(api.pace(signal, r)).rejects.toMatchObject({ code: "deadline" }),
    );
    await vi.advanceTimersByTimeAsync(DEADLINE_MS);
    expect(aborted).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(TIMING_REFIT_MS - DEADLINE_MS);
    expect(aborted).toHaveBeenCalledTimes(2);
    await Promise.all(matches);
  } finally {
    vi.useRealTimers();
  }
});

it("blocks two losses in one day even if the block started with a gain", () => {
  const p = pacePanel();
  const curve = Array.from({ length: 46 }, (_, i) => 40 * i);
  p.envelope = curve;
  for (const s of p.sessions) {
    s.opportunities = curve;
    s.scheduled = curve.map((_, i) => (i ? 20 : 0));
    s.frictionless = 20.1;
  }
  one(p.sessions).scheduled = curve.map((_, i) => (i ? 40 : 0));
  one(p.sessions).frictionless = 40.1;
  p.scheduled_envelope = curve.map((_, i) => (i < 2 ? 40 * i : 60));
  for (const b of p.books) {
    if (b.rule !== "fast") continue;
    const t = (minute: number) => {
      const v = ticket(minute);
      v.signal.symbol = "CCC";
      return v;
    };
    b.sessions[0] = {
      orders: [{ ...t(65), buy: 50, low: 50, sell: 90, net: 39.86 }],
      net: 39.86,
      rejected: 0,
    };
    b.sessions[1] = {
      orders: [65, 72].map((i) => ({
        ...t(i),
        buy: 80,
        low: 65,
        sell: 65,
        net: -15.145,
      })),
      net: -30.29,
      rejected: 0,
    };
  }
  expect(validPace({ blocks: [p] })).toBe(false);
  for (const b of p.books) {
    if (b.rule !== "fast") continue;
    const second = one(b.sessions, 1);
    second.net = null;
    Object.assign(one(second.orders, 1), { net: null, status: "loss_limit" });
  }
  expect(validPace({ blocks: [p] })).toBe(true);
});

it("keeps shared choices synchronized after the first rejected order", () => {
  const p = limited();
  for (const b of p.books) {
    if (b.rule === "fast") {
      const t = ticket();
      t.signal.symbol = b.account === "settled" ? "AAA" : "BBB";
      b.sessions[1] = { rejected: 0, orders: [t], net: 0.979 };
    }
  }
  expect(validPace({ blocks: [p] })).toBe(false);
  const v = one(one(one(p.books, 17).sessions, 1).orders);
  v.signal.symbol = "AAA";
  expect(validPace({ blocks: [p] })).toBe(true);
  for (const s of one(p.sessions).scores) s.examples = 1;
  expect(validPace({ blocks: [p] })).toBe(false);
});
it("does not count a failed final attempt as a completed round trip", () => {
  const p = pacePanel();
  for (const b of p.books) {
    if (b.rule !== "time") continue;
    const attempt = (minute: number) => {
      const t = ticket(minute);
      t.signal.symbol = "CCC";
      t.signal.prediction = 55;
      return { ...t, sell: 10, net: -0.02 };
    };
    b.sessions[0] = {
      orders: Array.from({ length: 43 }, (_, i) => attempt(65 + i * 7)),
      rejected: 0,
      net: -0.86,
    };
    b.sessions[1] = {
      orders: [
        attempt(65),
        {
          ...attempt(72),
          buy: null,
          sell: null,
          low: null,
          net: null,
          status: "gap",
        },
      ],
      rejected: 0,
      net: null,
    };
  }
  const data = { blocks: [p] };
  expect(validPace(data)).toBe(true);
  expect(turnover(data, "settled", "time")).toMatchObject({
    limited: 0,
    result: null,
  });
});

it("refits an operator plan without an archive and returns to the study overview", async () => {
  const service = new ResearchClient(
    vi.fn<typeof fetch>(async (_u, opts) =>
      opts?.method === "GET"
        ? Response.json({}, { status: 409 })
        : Response.json(paceHistory()),
    ),
  );
  render(<PolicyLab client={service} />);
  click("Frequency & FFT");
  expect(await screen.findByRole("alert")).toBeVisible();
  click("Refit timing block");
  expect(await screen.findByText("Synthetic timing study")).toBeVisible();
  click("← Study overview");
  expect(screen.getByRole("button", { name: "Run comparison" })).toBeVisible();
  expect(screen.queryByRole("table")).toBeNull();
});
