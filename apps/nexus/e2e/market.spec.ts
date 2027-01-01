import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { instant, watching, marketSample } from "../tests/marketFixture";

test("only a deliberate check reads quotes, with a separate stop on both screen sizes", async ({
  page,
}) => {
  const actions: unknown[] = [];
  await page.route("**/api/v1/catalog", (r) => r.fulfill({ json: catalog }));
  await page.route("**/api/v1/jobs", (r) =>
    r.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  await page.route("**/api/v1/paper", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: watching() });
      return;
    }
    actions.push(route.request().postDataJSON() as unknown);
    await route.fulfill({
      json: {
        status: watching(marketSample(false)),
        artifact: null,
        account_digest: null,
      },
    });
  });
  for (const width of [1400, 390]) {
    const prior = actions.length;
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/nexus#market");
    const check = page.getByRole("button", { name: "Check once" });
    await expect(check).toBeEnabled();
    if (width === 390)
      await page.getByRole("button", { name: "Light theme" }).click();
    expect(actions).toHaveLength(prior);
    await check.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText("$23.41")).toBeVisible();
    await expect(page.getByText("$23.43")).toBeVisible();
    await test.info().attach("Synthetic market watch " + String(width), {
      body: await page.locator(".intraday").screenshot(),
      contentType: "image/png",
    });
    await expect(
      page.getByRole("button", { name: "Emergency stop" }),
    ).toBeEnabled();
    expect(actions.at(-1)).toEqual({ operation: "market", symbol: null });
    expect(
      (
        await new AxeBuilder({ page })
          .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
          .analyze()
      ).violations,
    ).toEqual([]);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  expect(actions).toHaveLength(2);
});

test("a blocked rule explains its window without invalidating a separate quote", async ({
  page,
}) => {
  const actions: unknown[] = [];
  await page.clock.setFixedTime(new Date(instant));
  await page.route("**/api/v1/catalog", (r) => r.fulfill({ json: catalog }));
  await page.route("**/api/v1/jobs", (r) =>
    r.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  const snapshot = marketSample();
  const reference = snapshot.rows[0]?.trade;
  if (!reference) throw new Error("Missing synthetic trade");
  reference.at = "2026-09-08T13:31:00Z";
  const detail = "A complete current-session window is unavailable.";
  await page.route("**/api/v1/paper", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: watching(snapshot) });
      return;
    }
    actions.push(route.request().postDataJSON() as unknown);
    await route.fulfill({
      status: 409,
      json: { schema_version: "1.0.0", code: "feature_freshness", detail },
    });
  });
  await page.goto("/nexus#intraday");
  await page.getByRole("button", { name: "Matrix theme" }).click();
  const check = page.getByRole("button", { name: "Check rule and limits" });
  await check.focus();
  await page.keyboard.press("Enter");
  const panel = page.getByRole("region", { name: "Paper connection" });
  const alert = panel.getByRole("alert");
  await expect(alert).toContainText(detail);
  await expect(alert).toContainText("20 consecutive");
  await expect(alert).toContainText("AAA · IEX");
  await expect(
    page.getByRole("button", { name: "Run one decision" }),
  ).toBeDisabled();
  for (const width of [1440, 375]) {
    await page.setViewportSize({ width, height: 960 });
    await alert.scrollIntoViewIfNeeded();
    await expect(alert).toBeInViewport();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    expect(
      (
        await new AxeBuilder({ page })
          .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
          .analyze()
      ).violations,
    ).toEqual([]);
    await test.info().attach("Synthetic rule failure " + String(width), {
      body: await panel.screenshot({ animations: "disabled" }),
      contentType: "image/png",
    });
  }
  await page.getByRole("button", { name: "Market watch", exact: true }).click();
  const row = page.getByRole("article", { name: "AAA" });
  await expect(row.getByText("Two sides", { exact: true })).toBeVisible();
  await expect(row.getByText(/Quoted .*11:00:00 ET/)).toBeVisible();
  await expect(row.getByText(/09:31:00 ET/)).toBeVisible();
  await expect(row.getByText("12.81 bp")).toBeVisible();
  await expect(
    page
      .getByRole("article", { name: "CCC" })
      .getByText("No two-sided quote received"),
  ).toBeVisible();
  await expect(page.getByText(detail)).toHaveCount(0);
  await page
    .getByRole("button", { name: "Paper controls", exact: true })
    .click();
  await expect(alert).toContainText(detail);
  expect(actions).toEqual([{ operation: "preflight", symbol: "AAA" }]);
});
