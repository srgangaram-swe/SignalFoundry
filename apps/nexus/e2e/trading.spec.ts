import AxeBuilder from "@axe-core/playwright";
import { test, expect } from "@playwright/test";
import { catalog } from "../tests/fixtures";
import { example, desk } from "../tests/deskFixture";
import { trained, connected } from "../tests/minuteFixture";

test("read-only trade history, limits and account checks stay distinct", async ({
  page,
}) => {
  const requests: string[] = [];
  const messages: string[] = [];
  page.on("pageerror", (error) => messages.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") messages.push(message.text());
  });
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  let paper = false;
  await page.route("**/api/v1/paper", async (route) => {
    if (route.request().method() !== "GET")
      requests.push(route.request().postData() ?? "");
    const status = { ...connected, desk };
    await route.fulfill({
      json:
        route.request().method() === "GET"
          ? paper
            ? status
            : trained
          : { status, account_digest: null, artifact: null },
    });
  });
  await page.route("**/api/v1/paper/rehearsal", (route) =>
    route.fulfill({ json: example }),
  );
  const check = async () => {
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true);
    expect(
      (
        await new AxeBuilder({ page })
          .withTags(["wcag2a", "wcag2aa", "wcag22aa"])
          .analyze()
      ).violations,
    ).toEqual([]);
  };
  for (const width of [1440, 390]) {
    paper = false;
    await page.goto("about:blank");
    await page.setViewportSize({ width, height: 955 });
    await page.goto("/nexus#trading");
    if (width === 390)
      await page.getByRole("button", { name: "Light theme" }).click();
    const slider = page.getByRole("slider");
    await expect(slider).toHaveCount(1);
    await slider.focus();
    await page.keyboard.press("Home");
    await expect(page.getByText("Before the first trade")).toBeVisible();
    await page.keyboard.press("ArrowRight");
    await expect(page.getByText(/Trade 1 ·/)).toBeVisible();
    await page.getByRole("button", { name: "Next trades" }).click();
    await expect(page.getByText("#9")).toBeVisible();
    await page.getByRole("button", { name: "Mean reversion" }).click();
    await expect(page.getByText("#1", { exact: true })).toBeVisible();
    await expect(slider).toHaveCount(1);
    await check();
    await page.getByRole("button", { name: /^BBB/ }).click();
    await expect(slider).toHaveCount(0);
    await expect(page.getByText("No closed trades")).toBeVisible();
    await page.getByRole("button", { name: "Paper setup" }).click();
    await expect(page.getByText("paper bind")).toBeVisible();
    await check();
    await expect(
      page.getByRole("button", { name: "Run one decision" }),
    ).toHaveCount(0);
    paper = true;
    await page.goto("about:blank");
    await page.goto("/nexus#intraday");
    await expect(page.getByText(/Snapshot expired/)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Run one decision" }),
    ).toBeDisabled();
    await page.getByRole("button", { name: "Check rule and limits" }).click();
    await expect(
      page.getByRole("button", { name: "Check rule and limits" }),
    ).toBeEnabled();
    await expect(
      page.getByRole("button", { name: "Emergency stop" }),
    ).toBeEnabled();
    await check();
  }
  expect(requests.map((r) => JSON.parse(r) as unknown)).toEqual(
    Array.from({ length: 2 }, () => ({
      operation: "preflight",
      symbol: "AAA",
    })),
  );
  expect(messages).toEqual([]);
});
