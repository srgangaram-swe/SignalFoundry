import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { policyFixture } from "../tests/policyFixture";

async function review(page: Page, name: string) {
  const report = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
    .analyze();
  expect(report.violations).toEqual([]);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: test.info().outputPath(name + ".png"),
    fullPage: true,
  });
}

test.beforeEach(async ({ page }) => {
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  await page.emulateMedia({ reducedMotion: "reduce" });
});

test("a standalone desk explains a missing plan and sends no paper request", async ({
  page,
}) => {
  const paths: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/v1/")) paths.push(new URL(r.url()).pathname);
  });
  await page.goto("/nexus#policies");
  await expect(page.getByRole("heading", { name: "Policy Lab" })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Emergency stop" }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "Run comparison" }).click();
  await expect(page.getByRole("alert")).toContainText("--policy-plan");
  expect(
    paths.filter((p) => !["/api/v1/catalog", "/api/v1/jobs"].includes(p)),
  ).toEqual(["/api/v1/policies"]);
  await review(page, "missing-plan");
});

test("inspect selection, matched purchases and news in both layouts", async ({
  page,
}) => {
  const button = (name: string | RegExp) =>
    page.getByRole("button", { name, exact: true });
  let runs = 0;
  await page.route("**/api/v1/policies", async (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().postDataJSON()).toEqual({});
    runs++;
    await route.fulfill({ json: policyFixture() });
  });
  for (const width of [1440, 390]) {
    const layout = width === 390 ? "phone" : "desktop";
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/nexus");
    await page.getByRole("link", { name: "Policy Lab" }).click();
    await expect(page).toHaveURL(/#policies$/);
    if (width === 390) await button("Light theme").click();
    await review(page, layout + "-start");
    await button("Run comparison").focus();
    await page.keyboard.press("Enter");
    await expect(
      page.getByRole("table", { name: "Stock selection results" }),
    ).toBeVisible();
    await expect(
      page.getByText(/1 of 2 days reached \$10 after costs/),
    ).toBeVisible();
    await review(page, layout + "-selection");
    await button(/2026-03-09/).click();
    await expect(page.getByText(/No orders on 2026-03-09/)).toBeVisible();
    await button("Momentum").click();
    await expect(
      page.getByText("Missing entry price", { exact: true }),
    ).toBeVisible();
    await button("Entry timing").click();
    await button("Q-learning").focus();
    await page.keyboard.press("Enter");
    await expect(
      page.getByRole("table", { name: "One-share trades" }),
    ).toContainText("09:56");
    await expect(page.getByRole("row", { name: /Q-learning/ })).toContainText(
      "−$1.8018",
    );
    await review(page, layout + "-timing");
    await button("Forecast quality").click();
    await page.getByText(/Inspect the 6 model fits/).click();
    await page.getByText(/Study rules, data quality/).click();
    await expect(
      page.getByRole("table", { name: "Training cutoffs and diagnostics" }),
    ).toContainText("09:50:00 ET");
    await review(page, layout + "-forecasts");
  }
  expect(runs).toBe(2);
});
