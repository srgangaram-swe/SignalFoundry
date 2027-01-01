import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, it, expect, vi } from "vitest";
import { ResearchClient, ApiError, type RollingReport } from "../src/api";
import { PaperConsole } from "../src/PaperConsole";
import { RollingStudy } from "../src/RollingStudy";
import { App } from "../src/App";
import { alignedStudy, bandStats, compareAt } from "../src/rollingData";
import { comparisonSettings, titleFor } from "../src/modelNames";
import { sample } from "./rollingFixture";
import { offline, minutes, study, universe } from "./minuteFixture";
import { catalog } from "./fixtures";

const clientFor = (body: unknown) =>
  new ResearchClient(vi.fn(async () => Response.json(body)));
const btn = (name: string | RegExp) => screen.getByRole("button", { name });
const click = (name: string | RegExp) => fireEvent.click(btn(name));
const selection = { symbol: sample.symbol, artifact: sample.artifact };
const setup = (client: ResearchClient, select = vi.fn()) =>
  render(
    <RollingStudy
      client={client}
      selected="AAA"
      select={select}
      symbols={universe}
      artifact={study.artifact}
    />,
  );
afterEach(() => {
  vi.useRealTimers();
  history.replaceState(null, "", "/");
});

it("hides future labels and exit prices until each holding window ends", () => {
  expect(alignedStudy(sample)).toBe(true);
  const first = compareAt(sample, 21, 5);
  expect(first.naive).toBeNull();
  expect(first.rows[0]).toMatchObject({
    total: -0.01,
    fees: 0.01,
    realized: 0,
    closed: [],
    mae: null,
  });
  const next = compareAt(sample, 26, 5);
  expect(next.naive).toBe(1000);
  expect(next.rows[0]).toMatchObject({
    total: 0.979,
    fees: 0.021,
    realized: 0.979,
  });
  expect(next.rows[0]?.stress).toBeCloseTo(0.958);
  expect(next.rows[0]?.gross).toBe(1);
  expect(compareAt(sample, 50, 30).count).toBe(0);
  expect(compareAt(sample, 51, 30).count).toBe(1);
  expect(bandStats(sample.points, "SVR")).toMatchObject({
    below: 11,
    above: 11,
  });
  expect(bandStats(sample.points, "Prior 20 min")).toMatchObject({
    below: 0,
    above: 0,
  });
  expect(bandStats([], "Last close").width).toBeNull();
});

it("guards source identity, time order, deal math and coverage of both feature sets", async () => {
  const ok = await clientFor(sample).rolling(
    selection,
    new AbortController().signal,
  );
  expect(ok).toEqual(sample);
  const current = {
    ...sample,
    version: "rolling-2" as const,
    worker: "a".repeat(64),
    unavailable: ["xgboost"] as const,
  };
  expect(
    await clientFor(current).rolling(selection, new AbortController().signal),
  ).toEqual(current);
  const [one, ...rest] = sample.experiments;
  const point = sample.points[0],
    block = sample.blocks[0];
  if (!one || !point || !block) throw Error("incomplete fixture");
  const trade = one.path.deals[0];
  if (!trade) throw Error("missing fill");
  for (const change of [
    { version: "rolling-2" },
    { ...current, unavailable: ["catboost"] },
    { ...current, unavailable: ["xgboost", "xgboost"] },
    { worker: "a".repeat(64) },
    { symbol: "BAD" },
    { artifact: "e".repeat(64) },
    { live_authorized: true },
    { peers: ["AAA", "BBB"] },
    { times: sample.times.toReversed() },
    { prices: [-1, ...sample.prices.slice(1)] },
    { points: [{ ...point, opened: 19 }, ...sample.points.slice(1)] },
    { points: [{ ...point, actual_bps: 4 }, ...sample.points.slice(1)] },
    { blocks: [{ ...block, trained_through: block.at }] },
    { blocks: [{ ...block, count: 2 }] },
    { experiments: rest },
    {
      experiments: [
        { ...one, path: { ...one.path, deals: [{ ...trade, fee: 5 }] } },
        ...rest,
      ],
    },
    { experiments: [{ ...one, path: { ...one.path, costs: 90 } }, ...rest] },
  ]) {
    await expect(
      clientFor({ ...sample, ...change }).rolling(
        selection,
        new AbortController().signal,
      ),
    ).rejects.toBeInstanceOf(ApiError);
  }
});

it("runs on request and changes the chart, horizon, fit details, ticker and ledger", async () => {
  const client = clientFor(sample),
    task = vi.spyOn(client, "rolling"),
    select = vi.fn();
  setup(client, select);
  expect(task).not.toHaveBeenCalled();
  click("BBB");
  expect(select).toHaveBeenCalledWith("BBB");
  click("Run rolling study");
  expect(await screen.findByText("What each model earned")).toBeVisible();
  expect(task).toHaveBeenCalledWith(selection, expect.any(AbortSignal));
  expect(screen.getByText(/Optional models unavailable/)).toHaveTextContent(
    "XGBoost",
  );
  expect(screen.getByText(/Too close to the bell/)).toBeInTheDocument();
  click("Covariance");
  expect(screen.getByText(/Squared basis points/)).toBeVisible();
  click("Correlation");
  fireEvent.click(screen.getByText("How we estimate the shared move"));
  expect(screen.getByText(/shrink off-diagonal/)).toBeVisible();
  click(/Neural net With peers/);
  fireEvent.click(screen.getByText("Trades and daily returns"));
  expect(screen.getByRole("table", { name: "Trade ledger" })).toBeVisible();
  expect(screen.getByText(/days reached 2%/)).toBeVisible();
  expect(screen.getByText("Without best day")).toBeVisible();
  click(/Q-learning Stock only/);
  expect(screen.getByText(/No closed trades/)).toBeVisible();
  click(/30 min/);
  expect(screen.getByText(/Ridge, random forest/)).toBeVisible();
  fireEvent.click(screen.getByText(/Inspect the forecast/));
  click("Replay");
  click("Pause");
  expect(screen.getByText(/Current range pending/)).toBeVisible();
  expect(
    screen.getByRole("table", { name: "Ensemble components" }),
  ).toBeVisible();
  expect(screen.queryByText(/days reached [25]%/)).toBeNull();
  expect(screen.queryByText("Without best day")).toBeNull();
  click("Next forecast");
  click("Previous forecast");
  fireEvent.change(screen.getByRole("slider"), { target: { value: "2" } });
  click(/5 min/);
  click("End");
  click("Run again");
  expect(await screen.findByText("What each model earned")).toBeVisible();
  expect(task).toHaveBeenCalledTimes(2);
});

it("updates every five seconds and stops at the end without reporting future profits", async () => {
  const client = clientFor(sample);
  vi.spyOn(client, "rolling").mockResolvedValue(sample);
  vi.useFakeTimers();
  setup(client);
  await act(async () => {
    click("Run rolling study");
    await vi.advanceTimersByTimeAsync(0);
  });
  click("Replay");
  expect(screen.getByRole("slider")).toHaveValue("0");
  expect(screen.getByText(/One share since/)).toBeVisible();
  expect(screen.queryByText("$0.9790")).toBeNull();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4999);
  });
  expect(screen.getByRole("slider")).toHaveValue("0");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1);
  });
  expect(screen.getByRole("slider")).toHaveValue("1");
  click("Pause");
  click("Play");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(55000);
  });
  expect(btn("Replay")).toBeEnabled();
  expect(screen.getByRole("slider")).toHaveValue("11");
});

it("ignores stale results and makes rejected and missing offline studies explicit", async () => {
  const client = clientFor(sample);
  const pending: { resolve?: (report: RollingReport) => void } = {};
  const result = new Promise<RollingReport>((resolve) => {
    pending.resolve = resolve;
  });
  const method = vi
    .spyOn(client, "rolling")
    .mockRejectedValueOnce(new ApiError("peer_gap", "Missing minutes"))
    .mockRejectedValueOnce(new Error("no local details"))
    .mockReturnValueOnce(result);
  const view = setup(client);
  click("Run rolling study");
  expect(await screen.findByText("Missing minutes")).toBeVisible();
  click("Run rolling study");
  expect(await screen.findByText(/Unable to complete/)).toBeVisible();
  click("Run rolling study");
  view.unmount();
  expect(method.mock.calls.at(-1)?.[1].aborted).toBe(true);
  await act(async () => {
    pending.resolve?.(sample);
    await result;
  });
  location.hash = "#rolling";
  const empty = render(
    <PaperConsole client={clientFor({ ...offline, workbench: minutes })} />,
  );
  expect(await screen.findByText("Choose an offline study")).toBeVisible();
  expect(btn("Train the study")).toBeEnabled();
  empty.unmount();
  render(
    <PaperConsole
      client={clientFor({ ...offline, workbench: { ...minutes, study } })}
    />,
  );
  expect(await screen.findByText("Run rolling study")).toBeVisible();
  const menu = screen.getByRole("navigation", { name: "Intraday views" });
  fireEvent.click(within(menu).getByText("Backtests"));
  fireEvent.click(within(menu).getByText("Rolling models"));
  expect(btn("Run rolling study")).toBeVisible();
});

it("offers the predeclared settings for each daily booster", async () => {
  expect(comparisonSettings("extra_trees")).toEqual([
    { name: "n_estimators", value: 24 },
  ]);
  expect(comparisonSettings("gradient_boosting")[0]?.name).toBe("max_iter");
  expect(titleFor("catboost")).toBe("CatBoost");
  expect(comparisonSettings("catboost")).toEqual([]);
  expect(comparisonSettings("xgboost")[0]?.name).toBe("n_estimators");
  expect(comparisonSettings("ridge")).toEqual([]);
  expect(titleFor("other_rule")).toBe("other rule");
  const api = new ResearchClient(
    vi.fn(async (url: RequestInfo | URL) => {
      if (typeof url === "string" && url.endsWith("catalog"))
        return Response.json({
          ...catalog,
          models: [
            ...catalog.models,
            {
              name: "xgboost",
              available: true,
              parameters: ["n_estimators", "learning_rate", "max_depth"],
              reason: "Synthetic test fixture registry.",
            },
          ],
        });
      return Response.json({ schema_version: "1.0.0", jobs: [] });
    }),
  );
  render(<App client={api} />);
  const model = await screen.findByLabelText("Model");
  fireEvent.change(model, { target: { value: "xgboost" } });
  click("Use 48 rounds");
  expect(screen.getByDisplayValue(/"learning_rate"/)).toBeVisible();
});
