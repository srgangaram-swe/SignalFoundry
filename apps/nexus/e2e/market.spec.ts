import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { watching, marketSample } from "../tests/marketFixture";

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
