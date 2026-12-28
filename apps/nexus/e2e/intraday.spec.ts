import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { offline, study, trained } from "../tests/minuteFixture";

test("offline research stays isolated and keyboard accessible", async ({
  page,
}) => {
  const actions: unknown[] = [];
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  await page.route("**/api/v1/paper", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: offline });
      return;
    }
    actions.push(route.request().postDataJSON() as unknown);
    await route.fulfill({
      json: { status: trained, artifact: study.artifact, account_digest: null },
    });
  });
  for (const width of [1440, 390]) {
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/nexus#intraday");
    if (width === 390)
      await page.getByRole("button", { name: "Light theme" }).click();
    const train = page.getByRole("button", { name: "Train and evaluate" });
    await train.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText(/No forecast cleared/)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Emergency stop" }),
    ).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Run one decision" }),
    ).toHaveCount(0);
    await page.getByRole("button", { name: /^CCC/ }).focus();
    await page.keyboard.press("Space");
    await expect(
      page.getByRole("heading", { name: "CCC / Forecast accuracy" }),
    ).toBeVisible();
    await expect(page.getByRole("button", { name: /^CCC/ })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
    const check = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
      .analyze();
    expect(check.violations).toEqual([]);
    await page.screenshot({
      path: test.info().outputPath("intraday-" + String(width) + ".png"),
      fullPage: true,
    });
    await page.getByRole("button", { name: "Daily research" }).click();
    await expect(page.getByRole("textbox")).toBeVisible();
  }
  expect(actions).toEqual([
    { operation: "train", symbol: null },
    { operation: "train", symbol: null },
  ]);
});
