import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ApiError, ResearchClient, type PolicyReport } from "../src/api";
import { App } from "../src/App";
import { PolicyLab } from "../src/PolicyLab";
import { timingMethods } from "../src/policyData";
import { catalog } from "./fixtures";
import { offline } from "./minuteFixture";
import { interrupted, policyFixture } from "./policyFixture";

const btn = (name: string | RegExp) => screen.getByRole("button", { name });
const click = (name: string | RegExp) => fireEvent.click(btn(name));
const table = (name: string) => screen.getByRole("table", { name });
const clientFor = (data: unknown) =>
  new ResearchClient(vi.fn(async () => Response.json(data)));

afterEach(() => {
  history.replaceState(null, "", "/");
});

it("opens directly without requesting paper state, even after skipping to the workspace", async () => {
  const client = new ResearchClient(
    vi.fn(async (url) => {
      if (url === "/api/v1/catalog") return Response.json(catalog);
      if (url === "/api/v1/paper") return Response.json(offline);
      return Response.json({ schema_version: "1.0.0", jobs: [] });
    }),
  );
  const paper = vi.spyOn(client, "paperStatus");
  history.replaceState(null, "", "#policies");
  render(<App client={client} />);
  expect(screen.getByRole("heading", { name: "Policy Lab" })).toBeVisible();
  const jump = (hash: string) => {
    act(() => {
      history.replaceState(null, "", hash);
      window.dispatchEvent(new Event("hashchange"));
    });
  };
  jump("#workspace");
  expect(btn("Run comparison")).toBeEnabled();
  expect(paper).not.toHaveBeenCalled();
  click("Backtests");
  expect(await screen.findByText("Start with a verified study")).toBeVisible();
  expect(paper).toHaveBeenCalledOnce();
  click("Policy Lab");
  expect(location.hash).toBe("#policies");
  jump("#intraday");
  expect(await screen.findByText("Refresh study")).toBeVisible();
  jump("#policies");
  expect(btn("Run comparison")).toBeEnabled();
  expect(paper).toHaveBeenCalledOnce();
});

it("distinguishes a perfect-information ceiling from strategies and gaps", async () => {
  const data = policyFixture();
  const { unmount } = render(
    <PolicyLab client={clientFor({ ...data, hindsight: [12.5, 9] })} />,
  );
  click("Run comparison");
  const link = await screen.findByText(/With hindsight .*1 of 2 complete days/);
  fireEvent.click(link);
  expect(screen.getByText(/largest possible gain/)).toHaveTextContent(
    "$12.5000",
  );
  expect(screen.queryByText(/Days excluded/)).toBeNull();
  unmount();
  render(
    <PolicyLab
      client={clientFor({
        ...data,
        hindsight: [null, null],
        missing_minutes: 2,
      })}
    />,
  );
  click("Run comparison");
  fireEvent.click(await screen.findByText(/Hindsight check unavailable/));
  expect(screen.getByText(/Days excluded/)).toHaveTextContent("2");
  expect(screen.queryByText(/largest possible gain/)).toBeNull();
});

it("shows the $10 target on all dates, double fees, fixed exits and missed fills", async () => {
  const client = clientFor(policyFixture());
  const request = vi.spyOn(client, "policies");
  render(<PolicyLab client={client} />);
  expect(request).not.toHaveBeenCalled();
  click("Run comparison");
  expect(await screen.findByText("Synthetic sample")).toBeVisible();
  expect(
    screen.getByText(/1 of 2 days reached \$10 after costs/),
  ).toHaveTextContent("1 idle day");
  expect(
    screen.getByRole("row", { name: /Bagged boosting/ }),
  ).toHaveTextContent("$10.8200");
  expect(table("Stock selection results")).not.toHaveTextContent(
    "Buy immediately",
  );
  click(/2026-03-09/);
  expect(screen.getByText(/The balance stayed in cash/)).toBeVisible();
  click("Passive hold");
  expect(table("One-share trades")).toHaveTextContent("15:41");
  click("Momentum");
  expect(screen.getByText(/Unranked · Missing entry price/)).toHaveTextContent(
    "CCC on 2026-03-09",
  );
  expect(table("One-share trades")).toHaveTextContent(
    "Skipped after a failed trade",
  );
  click(/2026-03-06/);
  expect(screen.getByText(/No orders on/)).not.toHaveTextContent(
    "stayed in cash",
  );
  click("Entry timing");
  expect(screen.getByText(/Savings versus immediate entry/)).toHaveTextContent(
    "$1.8018",
  );
  expect(table("Entry timing results")).not.toHaveTextContent(
    "Bagged boosting",
  );
  expect(screen.getByRole("row", { name: /Q-learning/ })).toHaveTextContent(
    "−$1.8018",
  );
  click("Q-learning");
  expect(table("One-share trades")).toHaveTextContent("09:56");
  expect(table("One-share trades")).toHaveTextContent("10:21");
  expect(table("One-share trades")).toHaveTextContent("15:16");
  expect(table("One-share trades")).toHaveTextContent("15:41");
  click("Forecast quality");
  expect(table("Forecast accuracy")).toHaveTextContent("Unavailable");
  expect(screen.getByText(/5 event records/)).toHaveTextContent("3 with tone");
  expect(screen.getByText("$0.9360")).toBeVisible();
  fireEvent.click(screen.getByText(/Inspect the 6 model fits/));
  expect(
    within(table("Training cutoffs and diagnostics")).getAllByText(
      /09:50:00 ET/,
    ),
  ).toHaveLength(2);
  fireEvent.click(screen.getByText(/Study rules/));
  expect(screen.getByText("a".repeat(64))).toBeVisible();
  expect(request).toHaveBeenCalledOnce();
});

it("distinguishes simulated from historical tone, absent news and a single test date", async () => {
  const client = clientFor({
    ...policyFixture({ count: 1 }),
    source: "historical",
    backend: "xgboost",
    worker: { ...policyFixture().worker, xgboost: "3.3.0" },
  });
  render(<PolicyLab client={client} />);
  click("Run comparison");
  expect(await screen.findByText("Historical simulation")).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent("XGBoost");
  expect(screen.getByText(/No other days/)).toBeVisible();
  expect(screen.getByText(/Python 3.13/)).toHaveTextContent("XGBoost 3.3.0");
  click("Forecast quality");
  expect(screen.getByText(/DistilBERT/)).toHaveTextContent("SST-2");
  vi.spyOn(client, "policies").mockResolvedValue(
    policyFixture({ news: false }),
  );
  click("Run again");
  expect(await screen.findByText("Synthetic sample")).toBeVisible();
  click("Forecast quality");
  expect(screen.getByText(/No news data/)).toBeVisible();
  expect(table("Forecast accuracy")).not.toHaveTextContent("tone");
});

it("reports a tie with immediate entry and withholds an interrupted sentiment result", async () => {
  const data = policyFixture();
  const immediate = data.trials.find((t) => t.method === "immediate");
  if (!immediate) throw Error("Missing reference");
  const trials = data.trials.map((t) => {
    if (t.method === "q_timing") return { ...immediate, method: t.method };
    if (t.method === "tone") return interrupted("tone", [2], "CCC");
    return t;
  });
  render(<PolicyLab client={clientFor({ ...data, trials })} />);
  click("Run comparison");
  expect(await screen.findByText("Synthetic sample")).toBeVisible();
  click("Entry timing");
  expect(
    screen.getByText(/No completed schedule beat immediate entry/),
  ).toHaveTextContent("Buy immediately, Q-learning");
  click("Forecast quality");
  expect(screen.getByText("Unranked")).toBeVisible();
  expect(screen.queryByText("$0.9360")).toBeNull();
});

it("does not promote an idle method or compare a failed immediate schedule", async () => {
  const data = policyFixture({ news: false });
  const cash = data.trials[0];
  if (!cash) throw Error("Missing cash reference");
  const trials = data.trials.map((row) => {
    if (row.method === "immediate")
      return interrupted(
        row.method,
        row.orders.map((p) => p.slot),
      );
    if (timingMethods.includes(row.method) || row.method === "passive")
      return row;
    return { ...cash, method: row.method };
  });
  const client = clientFor({ ...data, trials });
  render(<PolicyLab client={client} />);
  click("Run comparison");
  expect(
    await screen.findByText(/Holding cash did at least as well/),
  ).toBeVisible();
  click("Entry timing");
  expect(screen.getByText(/Matched shortfall is unavailable/)).toBeVisible();
  expect(screen.getByRole("row", { name: /Q-learning/ })).toHaveTextContent(
    "—",
  );
  vi.spyOn(client, "policies").mockResolvedValue({
    ...data,
    trials: trials.map((row) =>
      row.method === "passive" ? interrupted("passive", [0, 9]) : row,
    ),
  });
  click("Run again");
  expect(await screen.findByText(/No method completed/)).toBeVisible();
});

it("ignores a late transport error when the user has left the comparison", async () => {
  const client = clientFor({});
  const call = vi
    .spyOn(client, "policies")
    .mockRejectedValue(new ApiError("aborted", "Aborted"));
  const view = render(<PolicyLab client={client} />);
  click("Run comparison");
  view.unmount();
  expect(call.mock.calls[0]?.[0].aborted).toBe(true);
  await act(async () => {
    await Promise.resolve();
  });
  expect(screen.queryByRole("alert")).toBeNull();
});

it("drops stale evidence after failure, retries only on request and aborts on unmount", async () => {
  const client = clientFor({});
  const wait: { finish?: (data: PolicyReport) => void } = {};
  const pending = new Promise<PolicyReport>((resolve) => {
    wait.finish = resolve;
  });
  const task = vi
    .spyOn(client, "policies")
    .mockResolvedValueOnce(policyFixture())
    .mockRejectedValueOnce(new ApiError("policy_changed", "Reload the plan."))
    .mockRejectedValueOnce(new ApiError("deadline", "Inspect the queue."))
    .mockRejectedValueOnce(new Error("private worker output"))
    .mockReturnValueOnce(pending);
  const view = render(<PolicyLab client={client} />);
  click("Run comparison");
  expect(await screen.findByText("Synthetic sample")).toBeVisible();
  click("Run again");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Reload the plan.",
  );
  expect(screen.queryByRole("table")).toBeNull();
  expect(task).toHaveBeenCalledTimes(2);
  click("Run comparison");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "worker may still be running",
  );
  expect(screen.queryByText(/Inspect the queue/)).toBeNull();
  click("Run comparison");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "The comparison failed",
  );
  expect(screen.queryByText(/private worker/)).toBeNull();
  click("Run comparison");
  expect(btn("Comparing…")).toBeDisabled();
  expect(screen.getByRole("status")).toHaveTextContent("No orders");
  view.unmount();
  expect(task.mock.calls.at(-1)?.[0].aborted).toBe(true);
  await act(async () => {
    wait.finish?.(policyFixture());
    await pending;
  });
});
