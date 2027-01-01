import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { trained } from "../tests/minuteFixture";
import { account, review, tape } from "../tests/performanceFixture";

async function accessible(page: Page, width: number) {
  const violations = (
    await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
      .analyze()
  ).violations;
  expect(violations).toEqual([]);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(width);
}

test("replay, monitor and capital review stay distinct at both widths", async ({
  page,
}) => {
  let requests = 0;
  const selected: string[] = [];
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  await page.route("**/api/v1/paper", async (route) => {
    expect(route.request().method()).toBe("GET");
    await route.fulfill({ json: trained });
  });
  await page.route("**/api/v1/backtests", async (route) => {
    const input = route.request().postDataJSON() as {
      symbol: string;
      artifact: string;
    };
    expect(route.request().method()).toBe("POST");
    expect(input).toEqual({ symbol: input.symbol, artifact: tape.artifact });
    selected.push(input.symbol);
    await route.fulfill({ json: { ...tape, symbol: input.symbol } });
  });
  await page.route("**/api/v1/portfolio", async (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().postDataJSON()).toEqual({});
    requests++;
    const now = Date.now();
    await route.fulfill({
      json: {
        ...account(now, requests),
        started: new Date(now - 60000).toISOString(),
      },
    });
  });
  await page.route("**/api/v1/capital-review", (route) =>
    route.fulfill({ json: review }),
  );
  const button = (name: string | RegExp) =>
    page.getByRole("button", { name, exact: true });
  for (const width of [1440, 390]) {
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/nexus#backtests");
    await expect(page.getByText("Model leaderboard")).toBeVisible();
    if (width === 390) await button("Light theme").click();
    await button("BBB").focus();
    await page.keyboard.press("Enter");
    await expect(
      page.getByRole("heading", { name: "BBB · Momentum" }),
    ).toBeVisible();
    await button("Run backtest").click();
    await expect(page.getByText("Model leaderboard")).toBeVisible();
    await expect(page.getByText(/2% target/)).toBeVisible();
    await expect(page.getByText(/days reached 2%/)).toBeVisible();
    await expect(page.getByText(/days reached 5%/)).toBeVisible();
    await expect(
      page.getByText("Without best day", { exact: true }),
    ).toBeVisible();
    await accessible(page, width);
    await button("First trade").click();
    await expect(
      page.getByText("Without best day", { exact: true }),
    ).toHaveCount(0);
    await expect(page.getByText(/BBB entered at/)).toBeVisible();
    await button("Resume").click();
    await expect(page.getByRole("slider")).toHaveValue("5");
    await button("Pause").click();
    await expect(page.getByText(/Held 00:01:00/)).toBeVisible();
    await button("Next fill").click();
    await expect(page.getByRole("slider")).toHaveValue("6");
    await button(/Ridge.*No trades/).click();
    await expect(button("First trade")).toBeDisabled();
    const before = requests;
    await button("Portfolio").click();
    await expect(page.getByText(/PAPER ACCOUNT/)).toBeVisible();
    await expect(
      page.getByRole("region", { name: "Account holdings" }),
    ).toContainText("$20.50");
    await accessible(page, width);
    await expect
      .poll(() => requests, { intervals: [250, 500, 1000] })
      .toBeGreaterThanOrEqual(before + 2);
    await expect(
      page.getByText("$" + String(before + 2) + ".50", { exact: true }),
    ).toBeVisible();
    await button("Pause updates").click();
    await expect(page.getByText(/Updates paused/)).toBeVisible();
    await button("Capital review").click();
    await expect(page.getByText("17 of 17 requirements unmet")).toBeVisible();
    await page.getByText(/Operational checks/).click();
    await accessible(page, width);
  }
  expect(selected).toEqual(["AAA", "BBB", "BBB", "AAA", "BBB", "BBB"]);
});

test("paired forecasts, cost sensitivity and keyboard replay stay accessible", async ({
  page,
}) => {
  const { sample } = await import("../tests/rollingFixture");
  let fits = 0;
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  await page.route("**/api/v1/paper", (route) =>
    route.fulfill({ json: trained }),
  );
  await page.route("**/api/v1/rolling", async (route) => {
    expect(route.request().method()).toEqual("POST");
    expect(route.request().postDataJSON()).toEqual({
      symbol: sample.symbol,
      artifact: sample.artifact,
    });
    fits++;
    await route.fulfill({ json: sample });
  });
  const button = (name: string | RegExp) =>
    page.getByRole("button", { name, exact: true });
  for (const width of [1440, 390]) {
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 970 });
    await page.goto("/nexus#results");
    await expect(page.getByText("What survives trading costs?")).toBeVisible();
    if (width === 390) await button("Light theme").click();
    const cost = page.getByRole("slider", {
      name: "Cost per side in basis points",
    });
    await cost.focus();
    await page.keyboard.press("End");
    await expect(cost).toHaveValue("30");
    await accessible(page, width);
    await button("Daily · 12 runs").click();
    await expect(page.getByText("3.95%")).toBeVisible();
    await accessible(page, width);
    await button("Run a new comparison →").click();
    await button("Run rolling study").focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText("What each model earned")).toBeVisible();
    await button("Covariance").click();
    await page.getByText("Trades and daily returns", { exact: true }).click();
    await expect(page.getByText(/days reached 2%/)).toBeVisible();
    await expect(page.getByText("Double costs", { exact: true })).toBeVisible();
    await page.getByText(/Inspect the forecast/).click();
    await accessible(page, width);
    await button("30 min · Ensemble").click();
    const slider = page.getByRole("slider", { name: "Forecast replay" });
    await slider.focus();
    await page.keyboard.press("Home");
    await expect(page.getByText(/Current range pending/)).toBeVisible();
    await expect(
      page.getByText("Without best day", { exact: true }),
    ).toHaveCount(0);
    await expect(
      page.getByRole("table", { name: "Ensemble components" }),
    ).toBeVisible();
    await accessible(page, width);
  }
  expect(fits).toBe(2);
});
