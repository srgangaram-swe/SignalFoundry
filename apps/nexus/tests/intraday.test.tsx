import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../src/App";
import { ApiError, ResearchClient, type PaperStatus } from "../src/api";
import { PaperConsole } from "../src/PaperConsole";
import { readyDesk } from "./deskFixture";
import { catalog } from "./fixtures";
import {
  connected,
  minutes,
  offline,
  study,
  trained,
  universe,
} from "./minuteFixture";

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const json = (body: unknown) => Response.json(body);
const display = (status: PaperStatus) => {
  const client = new ResearchClient(vi.fn(async () => json(status)));
  render(<PaperConsole client={client} />);
  return client;
};

describe("Historical minutes and read-only inference", () => {
  it("keeps the daily form intact and trains only through the study endpoint", async () => {
    const operations: unknown[] = [];
    const client = new ResearchClient(
      vi.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
        if (typeof url !== "string")
          throw new Error("Expected same-origin API path");
        if (url.endsWith("catalog")) return json(catalog);
        if (url.endsWith("jobs"))
          return json({ schema_version: "1.0.0", jobs: [] });
        expect(url).toBe("/api/v1/paper");
        if (options?.method === "POST") {
          operations.push(JSON.parse(options.body as string) as unknown);
          return json({
            status: trained,
            artifact: study.artifact,
            account_digest: null,
          });
        }
        return json(operations.length ? trained : offline);
      }),
    );
    const user = userEvent.setup();
    render(<App client={client} />);
    const input = await screen.findByRole("textbox");
    await user.type(input, " ");
    await user.click(button("Open paper operations"));
    expect(location.hash).toBe("#intraday");
    await screen.findByText("Train and evaluate");
    expect(screen.queryByText("Emergency stop")).not.toBeInTheDocument();
    expect(
      screen.queryByText("Start qualified paper session"),
    ).not.toBeInTheDocument();
    await user.click(button("Train and evaluate"));
    expect(await screen.findByText(/No forecast cleared/)).toBeInTheDocument();
    expect(screen.getByText("1.000 bp better than zero")).toBeInTheDocument();
    expect(screen.getByText("1.000 bp worse than zero")).toBeInTheDocument();
    expect(screen.getByText(/Within 0.0005/)).toBeInTheDocument();
    expect(screen.getByText("30 forecasts · 1 test session")).toBeVisible();
    expect(screen.queryByText(/Showing the latest/)).not.toBeInTheDocument();
    await user.click(button(/^BBB/));
    expect(screen.getByText("BBB / Forecast accuracy")).toBeInTheDocument();
    expect(button(/^BBB/)).toHaveAttribute("aria-pressed", "true");
    await user.click(button("Verify by replay"));
    await user.click(button("Refresh study"));
    expect(operations).toEqual(
      Array<unknown>(2).fill({ operation: "train", symbol: null }),
    );
    await user.click(button("Daily research"));
    expect(location.hash).toBe("");
    expect(screen.getByRole("textbox")).toBe(input);
  });
  it("keeps sub-cent losses visible and separates daily figures from full totals", async () => {
    const dates = [14, 15, 16, 17, 18, 21, 22, 23, 24, 25];
    const results = study.results.map((row) => ({
      ...row,
      trades: 1,
      missing_training: 1,
      missing_test: 1,
      gross: 0.001,
      net: -0.0015,
      turnover: 2.5,
      holdout: { ...row.holdout, count: 109 },
      recent: dates.map((day) => ({
        date: "2026-09-" + String(day),
        samples: day === 25 ? 9 : 10,
        missing: day === 25 ? 1 : 0,
        trades: day === 25 ? 1 : 0,
        gross: day === 25 ? 0.001 : 0,
        net: day === 25 ? -0.0015 : -0,
        turnover: day === 25 ? 2.5 : 0,
        always_enter_net: -0.25,
      })),
    }));
    display({
      ...trained,
      workbench: {
        ...minutes,
        end: "2026-09-25T20:00:00Z",
        study: { ...study, test_days: 11, results },
      },
    });
    const table = within(
      await screen.findByRole("region", { name: "Daily simulation" }),
    );
    expect(screen.getByText("327 forecasts · 11 test sessions")).toBeVisible();
    expect(screen.getByText(/Showing the latest 10 of 11/)).toBeVisible();
    expect(button(/^AAA/)).toHaveTextContent("1 trade · -$0.0015 net");
    expect(
      screen.getByText(
        /skipped 1 incomplete training window and 1 incomplete test window\./,
      ),
    ).toBeVisible();
    expect(table.getAllByRole("rowheader")).toHaveLength(10);
    expect(
      table.getAllByRole("columnheader").map((cell) => cell.textContent),
    ).toEqual([
      "Date (ET)",
      "Net",
      "Gross",
      "Turnover",
      "Trades",
      "Scored",
      "Skipped",
      "Every window, net",
    ]);
    const last = within(table.getByRole("row", { name: /^2026-09-25/ }));
    expect(last.getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      "-$0.0015",
      "$0.001",
      "$2.50",
      "1",
      "9",
      "1",
      "-$0.25",
    ]);
    expect(table.queryByText("-$0.00")).not.toBeInTheDocument();
  });
  it("shows incomplete acquisition and disables qualification-dependent controls", async () => {
    display({
      ...connected,
      workbench: { ...minutes, source: "sip", available: ["AAA"] },
    });
    await screen.findByText("AAA · acquired");
    expect(screen.getByText("BBB · missing")).toBeVisible();
    expect(button("Train and evaluate")).toBeDisabled();
    expect(button("Preview forecast")).toBeDisabled();
    expect(button("Check paper connection")).toBeEnabled();
    expect(button("Run one decision")).toBeDisabled();
  });
  it("separates a dated forecast from an order even when an account matches", async () => {
    const client = display(connected);
    const action = vi.spyOn(client, "paperAction").mockResolvedValue({
      status: connected,
      artifact: null,
      account_digest: "1".repeat(64),
    });
    await screen.findByText(/Account matched/);
    expect(screen.getByText(/Outside sampling grid/)).toHaveTextContent(
      "8.250 bp",
    );
    expect(screen.getByText(/Market was open/)).toBeInTheDocument();
    await userEvent.click(button("Preview forecast"));
    expect(action).toHaveBeenCalledWith(
      { operation: "preview", symbol: "AAA" },
      expect.anything(),
    );
    expect(
      await screen.findByText(/Observed paper account digest/),
    ).toBeVisible();
    expect(button("Start qualified paper session")).toBeDisabled();
  });
  it("retains restricted broker and loss evidence", async () => {
    const bench = connected.workbench;
    if (!bench?.connection || !bench.preview)
      throw new Error("Missing fixture");
    const results = study.results.map((item) => ({
      ...item,
      trades: 1,
      net: -4.2,
    }));
    display({
      ...connected,
      workbench: {
        ...bench,
        study: { ...study, results },
        preview: {
          ...bench.preview,
          above_hurdle: true,
          on_schedule: true,
          predicted_bps: 50,
        },
        connection: {
          ...bench.connection,
          restricted: true,
          account_matches: false,
          market_open: false,
        },
      },
    });
    expect(await screen.findByText(/Account unbound/)).toHaveTextContent(
      "Restricted",
    );
    expect(screen.getByText(/Market was closed/)).toBeInTheDocument();
    expect(screen.getByText(/Above 30.020 bp/)).toHaveTextContent(
      "On schedule",
    );
    expect(screen.getByText(/assumes every trade fills/)).toBeVisible();
    expect(screen.getByText("-$4.20")).toBeInTheDocument();
  });
  it("requires review for the chosen symbol and reconciliation after uncertainty", async () => {
    const state = {
      ...connected,
      enabled: true,
      state: "ready",
      desk: readyDesk,
    };
    const client = display(state);
    const user = userEvent.setup();
    const mock = vi
      .spyOn(client, "paperAction")
      .mockRejectedValueOnce(new ApiError("network", "No response."))
      .mockResolvedValue({
        status: state,
        artifact: null,
        account_digest: null,
      });
    await screen.findByText("Run one decision");
    await user.click(button("Run one decision"));
    await user.click(button("Go back"));
    await user.click(button("Run one decision"));
    await user.selectOptions(
      screen.getByLabelText("Paper universe symbol"),
      "BBB",
    );
    expect(
      screen.queryByText("Confirm paper decision"),
    ).not.toBeInTheDocument();
    expect(mock).not.toHaveBeenCalled();
    await user.click(button("Run one decision"));
    expect(screen.getByText(/One decision for BBB/)).toBeInTheDocument();
    await user.click(button("Confirm paper decision"));
    expect(await screen.findByRole("alert")).toHaveTextContent("No response.");
    expect(button("Run one decision")).toBeDisabled();
    await user.click(button("Refresh paper state"));
    expect(button("Run one decision")).toBeDisabled();
    await user.click(button("Reconcile account"));
    await waitFor(() => expect(button("Run one decision")).toBeEnabled());
  });
  it.each([
    { ...minutes, start: "invalid" },
    { ...minutes, start: "2026-09-14T15:00:00" },
    { ...minutes, study: { ...study, decision: "GO" } },
    {
      ...minutes,
      preview: { ...connected.workbench?.preview, order_authorized: true },
    },
    { ...minutes, available: [...universe, ...universe] },
    {
      ...minutes,
      study: {
        ...study,
        results: study.results.map((row) => ({ ...row, intercept: 5 })),
      },
    },
  ])(
    "rejects malformed responses before showing any results",
    async (workbench) => {
      const client = new ResearchClient(
        vi.fn(async () => json({ ...offline, workbench })),
      );
      await expect(
        client.paperStatus(new AbortController().signal),
      ).rejects.toBeInstanceOf(ApiError);
    },
  );
});
