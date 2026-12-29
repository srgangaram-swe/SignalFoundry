import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import {
  ApiError,
  ResearchClient,
  type PaperStatus,
  type ReplayView,
} from "../src/api";
import { PaperConsole } from "../src/PaperConsole";
import { PaperChecks, PaperSetup } from "../src/PaperChecks";
import { ReplayDesk } from "../src/ReplayDesk";
import { desk, example, snapshot } from "./deskFixture";
import { connected, minutes, offline, study, trained } from "./minuteFixture";

const button = (name: RegExp | string) => screen.getByRole("button", { name });
function client(status: PaperStatus = trained, records: unknown = example) {
  return new ResearchClient(
    vi.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
      const value =
        url === "/api/v1/paper/rehearsal"
          ? records
          : options?.method === "POST"
            ? { status, artifact: null, account_digest: null }
            : status;
      return new Response(JSON.stringify(value), {
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
}
afterEach(() => {
  history.replaceState(null, "", "/");
  vi.useRealTimers();
});

it("uses only a local GET to compare rules, inspect trades and switch views", async () => {
  history.replaceState(null, "", "#trading");
  const api = client();
  const action = vi.spyOn(api, "paperAction");
  render(<PaperConsole client={api} />);
  const user = userEvent.setup();
  await screen.findByRole("heading", { name: "AAA / Momentum" });
  const slider = screen.getByRole("slider");
  fireEvent.change(slider, { target: { value: "0" } });
  expect(screen.getByText(/Before the first trade/)).toBeVisible();
  fireEvent.change(slider, { target: { value: "2" } });
  expect(screen.getByText(/Trade 2 ·/)).toBeVisible();
  expect(screen.getByText(/Break-even cost/)).toBeVisible();
  expect(screen.getByText(/At order cap/)).toBeVisible();
  await user.click(button("Next trades"));
  expect(screen.getByText("#9")).toBeVisible();
  expect(button("Next trades")).toBeDisabled();
  await user.click(button("Previous trades"));
  expect(screen.getByText("#1")).toBeVisible();
  await user.click(button("Mean reversion"));
  expect(screen.getByText(/Even with no fees/)).toBeVisible();
  await user.click(button(/^BBB/));
  expect(screen.getByText(/10 decision minutes/)).toBeVisible();
  expect(screen.queryByRole("slider")).toBeNull();
  await user.click(button(/^CCC/));
  expect(screen.getByText("Replay complete")).toBeVisible();
  expect(screen.getByText("1 round trip")).toBeVisible();
  await user.click(button("Paper setup"));
  expect(screen.getByText("paper bind")).toBeVisible();
  await user.click(button("Model study"));
  expect(screen.getByText(/No forecast cleared/)).toBeVisible();
  await user.click(button("Trading desk"));
  await screen.findByRole("heading", { name: "CCC / Momentum" });
  expect(action).not.toHaveBeenCalled();
});

it.each([offline, { ...connected, workbench: null }])(
  "directs an untrained profile to its own workflow",
  async (status) => {
    history.replaceState(null, "", "#trading");
    render(<PaperConsole client={client(status)} />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", {
        name: /Open (paper controls|model study)/,
      }),
    );
    expect(location.hash).toBe("#intraday");
    history.replaceState(null, "", "#setup");
    act(() => {
      window.dispatchEvent(new Event("hashchange"));
    });
    expect(await screen.findByText(/What still blocks/)).toBeVisible();
  },
);

it.each([
  "artifact",
  "sessions",
  "missing",
  "identity",
  "authority",
  "environment",
])("rejects mismatched %s results", async (fault) => {
  history.replaceState(null, "", "#trading");
  const value = structuredClone(example) as unknown as {
    artifact: string;
    simulation: {
      sessions: number;
      order_authorized: boolean;
      environment: string;
      results: { symbol: string }[];
    };
  };
  if (fault === "artifact") value.artifact = "f".repeat(64);
  if (fault === "sessions") value.simulation.sessions = 2;
  if (fault === "missing") value.simulation.results.pop();
  if (fault === "identity") value.simulation.results.reverse();
  if (fault === "authority") value.simulation.order_authorized = true;
  if (fault === "environment") value.simulation.environment = "live";
  render(<PaperConsole client={client(trained, value)} />);
  expect(await screen.findByRole("alert")).toHaveTextContent(
    /Could not verify/,
  );
  expect(screen.queryByRole("slider")).toBeNull();
});

it("marks an interrupted run and never substitutes a return for a missing exit", async () => {
  const adjusted: ReplayView = {
    ...example,
    simulation: {
      ...example.simulation,
      sessions: 1,
      results: example.simulation.results.map((r) => ({
        ...r,
        trades: [],
        halted: "gap",
        open_since: snapshot.checked_at,
        passive_net: null,
      })),
    },
  };
  const api = client(trained, adjusted);
  const props = {
    client: api,
    study,
    bench: minutes,
    selected: "AAA",
    select: () => undefined,
  };
  const { rerender } = render(<ReplayDesk {...props} />);
  expect(await screen.findByRole("alert")).toHaveTextContent(
    /open position remains/,
  );
  expect(screen.getByText("Unavailable")).toBeVisible();
  expect(screen.getByText(/No purchase and sale/)).toBeVisible();
  rerender(<ReplayDesk {...props} selected="OTHER" />);
  expect(screen.getByRole("alert")).toHaveTextContent(
    "missing from the rehearsal",
  );
});

it("displays the selected read-only check, order history and stale indicators", async () => {
  const status = { ...connected, desk };
  const api = client(status);
  const action = vi.spyOn(api, "paperAction");
  render(<PaperConsole client={api} />);
  const user = userEvent.setup();
  await screen.findByText(/Snapshot expired/);
  expect(screen.getByText(/Size, exposure/)).toBeVisible();
  expect(screen.getByText(/Reconcile 1 open/)).toBeVisible();
  const orders = screen.getByRole("region", { name: "Recent paper intents" });
  expect(within(orders).getByText("Unknown")).toBeVisible();
  expect(within(orders).getByText("49")).toBeVisible();
  expect(button("Run one decision")).toBeDisabled();
  expect(button("Stop and cancel owned orders")).toBeDisabled();
  await user.click(button("Check rule and limits"));
  await waitFor(() => {
    expect(action).toHaveBeenCalledWith(
      { operation: "preflight", symbol: "AAA" },
      expect.any(AbortSignal),
    );
  });
  await user.selectOptions(
    screen.getByLabelText("Paper universe symbol"),
    "BBB",
  );
  expect(screen.queryByText(/Snapshot expired/)).toBeNull();
});

const missingWindow = "A complete current-session window is unavailable.";
const lastCheck = { name: "Last read-only check" };

it.each([
  ["feature_freshness", missingWindow],
  ["feature_freshness", "Minute rolled during acquisition."],
  ["feature_gap", "A missing or untraded minute blocks the decision."],
])(
  "explains %s for the attempted symbol when preflight reports %s",
  async (code, detail) => {
    const api = client({
      ...connected,
      workbench: { ...minutes, ...connected.workbench, window: 17 },
      desk,
    });
    const action = vi
      .spyOn(api, "paperAction")
      .mockRejectedValueOnce(new ApiError(code, detail));
    render(<PaperConsole client={api} />);
    expect(await screen.findByRole("region", lastCheck)).toBeVisible();
    vi.useFakeTimers();
    await act(async () => {
      fireEvent.click(button("Check rule and limits"));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.queryByRole("region", lastCheck)).toBeNull();
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(detail);
    expect(alert).toHaveTextContent(/\bAAA\b/);
    expect(alert).toHaveTextContent(/\bIEX\b/);
    expect(alert).toHaveTextContent(/\b17\b/);
    expect(alert).toHaveTextContent(/consecutive/i);
    expect(alert).toHaveTextContent(/quote/i);
    expect(alert).toHaveTextContent(/manually/i);
    expect(alert).toHaveTextContent(/(next|later|another|after).*minute/i);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(120_000);
    });
    expect(screen.queryByRole("region", lastCheck)).toBeNull();
    const selector = screen.getByLabelText("Paper universe symbol");
    fireEvent.change(selector, { target: { value: "BBB" } });
    expect(selector).toHaveValue("BBB");
    expect(screen.getByRole("alert")).toHaveTextContent(/\bAAA\b/);
    expect(screen.getByRole("alert")).not.toHaveTextContent(/\bBBB\b/);
    expect(action).toHaveBeenCalledExactlyOnceWith(
      { operation: "preflight", symbol: "AAA" },
      expect.any(AbortSignal),
    );
    expect(button("Run one decision")).toBeDisabled();
    expect(button("Start qualified paper session")).toBeDisabled();
  },
);

it("replaces the hidden prior check only after a successful manual retry", async () => {
  const api = client({ ...connected, desk });
  const action = vi
    .spyOn(api, "paperAction")
    .mockRejectedValueOnce(new ApiError("feature_freshness", missingWindow))
    .mockResolvedValueOnce({
      status: {
        ...connected,
        desk: { ...desk, check: { ...snapshot, spread_bps: 3.25 } },
      },
      artifact: null,
      account_digest: null,
    });
  render(<PaperConsole client={api} />);
  const user = userEvent.setup();
  expect(await screen.findByRole("region", lastCheck)).toHaveTextContent(
    "2.00 bp",
  );
  await user.click(button("Check rule and limits"));
  expect(await screen.findByRole("alert")).toHaveTextContent(missingWindow);
  expect(screen.queryByRole("region", lastCheck)).toBeNull();
  await user.click(button("Check rule and limits"));
  expect(await screen.findByRole("region", lastCheck)).toHaveTextContent(
    "3.25 bp",
  );
  expect(screen.queryByRole("alert")).toBeNull();
  expect(action).toHaveBeenCalledTimes(2);
  expect(button("Run one decision")).toBeDisabled();
});

it.each([
  ["Check rule and limits", "stale_quote", "Quote is future-dated or stale."],
  ["Preview forecast", "feature_freshness", missingWindow],
])("keeps unrelated errors from %s verbatim", async (label, code, detail) => {
  const api = client({ ...connected, desk });
  vi.spyOn(api, "paperAction").mockRejectedValueOnce(
    new ApiError(code, detail),
  );
  render(<PaperConsole client={api} />);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: label }));
  expect((await screen.findByRole("alert")).textContent).toBe(detail);
  expect(screen.queryByRole("region", lastCheck)).toBeNull();
});

it("retires a fresh observation automatically without polling or refreshing", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(snapshot.checked_at));
  const status = {
    ...connected,
    desk: {
      ...desk,
      dossier_present: true,
      rule: "mean_reversion" as const,
      recent: [],
      check: {
        ...snapshot,
        open_orders: 0,
        size_block: null,
        exit_window: true,
      },
    },
  };
  const { rerender } = render(
    <PaperChecks selected="AAA" status={status} failed={false} />,
  );
  expect(screen.getByText(/Read-only observation/)).toBeVisible();
  expect(screen.getByText(/closing buffer/)).toBeVisible();
  act(() => {
    vi.advanceTimersByTime(10000);
  });
  expect(screen.getByText(/Snapshot expired/)).toBeVisible();
  rerender(<PaperChecks selected="AAA" status={status} failed />);
  expect(screen.queryByText(/Snapshot expired/)).toBeNull();
  rerender(
    <PaperChecks
      selected="AAA"
      status={{
        ...connected,
        desk: { ...desk, quantity: "2", check: null, account_bound: false },
      }}
      failed={false}
    />,
  );
  expect(screen.getByText(/Unbound account/)).toBeVisible();
});

it.each([null, desk, { ...desk, account_bound: false, dossier_present: true }])(
  "refuses to start or decide without both binding and dossier information",
  async (record) => {
    const api = client({
      ...connected,
      enabled: true,
      state: "ready",
      desk: record,
    });
    render(<PaperConsole client={api} />);
    await screen.findByText("Run one decision");
    expect(button("Run one decision")).toBeDisabled();
    expect(button("Start qualified paper session")).toBeDisabled();
    expect(button("Emergency stop")).toBeEnabled();
    expect(button("Stop and cancel owned orders")).toBeEnabled();
  },
);

it("picks a next step from local state without requesting an account", () => {
  const base = { ...connected, desk };
  const { rerender } = render(<PaperSetup status={offline} />);
  const hint = screen.getByRole("region", { name: "Current setup" });
  expect(hint).toHaveTextContent("runs offline");
  function check(changes: Partial<PaperStatus>, phrase: string) {
    rerender(<PaperSetup status={{ ...base, ...changes }} />);
    expect(hint).toHaveTextContent(phrase);
  }
  check({ configured: false }, "No broker account");
  check({ stopped: true, enabled: true }, "has stopped");
  check({ enabled: true }, "separate disabled");
  check({ state: "uninitialized" }, "freeze");
  check({ desk: null }, "unavailable");
  check({ desk: { ...desk, account_bound: false } }, "no account binding");
  check({ workbench: null }, "exchange clock");
  const connection = connected.workbench?.connection;
  if (!connection) throw new Error("Missing connection fixture");
  check(
    {
      workbench: {
        ...minutes,
        connection: { ...connection, restricted: true },
      },
    },
    "restriction",
  );
  check({}, "account matched");
});
