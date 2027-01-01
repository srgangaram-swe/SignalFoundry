import { expect, test, type Page } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { catalog } from "../tests/fixtures";
import { policyFixture } from "../tests/policyFixture";

async function verify(page: Page, name: string) {
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  const report = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
    .analyze();
  expect(report.violations).toEqual([]);
  await page.screenshot({ path: test.info().outputPath(name + ".png") });
}

test("only the rain is translucent, keyboard controls survive navigation and motion preferences", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (event) => {
    if (event.type() === "error") errors.push(event.text());
  });
  await page.route("**/api/v1/catalog", (route) =>
    route.fulfill({ json: catalog }),
  );
  await page.route("**/api/v1/jobs", (route) =>
    route.fulfill({ json: { schema_version: "1.0.0", jobs: [] } }),
  );
  const report = policyFixture({ count: 1 });
  const windows = ["02", "03", "04", "05", "06", "09", "10"].map((day) => {
    const date = "2026-02-" + day;
    return {
      purpose: "example",
      blocks: [
        {
          ...report,
          days: [date],
          plan_digest: day.repeat(32),
          refits: report.refits.map((r, i) => ({
            ...r,
            at: date + r.at.slice(10),
            through: i ? date + r.through.slice(10) : "2026-01-30T20:41:00Z",
          })),
        },
      ],
    };
  });
  await page.route("**/api/v1/policy-history", (route) =>
    route.fulfill({ json: { windows } }),
  );
  await page.setViewportSize({ width: 1440, height: 940 });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/nexus");
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const rain = page.locator(".matrix-rain");
  const layer = rain.locator("svg").first();
  await button("Matrix theme").focus();
  await page.keyboard.press("Space");
  await expect(button("Matrix theme")).toHaveAttribute("aria-pressed", "true");
  await expect(rain).toHaveCSS("opacity", "0.5");
  await expect(rain).toHaveCSS("pointer-events", "none");
  await expect(layer).toHaveCSS("animation-play-state", "running");
  await expect(page.locator(".app")).toHaveCSS("opacity", "1");
  await page.keyboard.press("Tab");
  await expect(button("Pause rain")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(layer).toHaveCSS("animation-play-state", "paused");
  await verify(page, "daily-matrix");
  await page.getByRole("link", { name: "Policy Lab" }).click();
  await expect(button("Resume rain")).toBeVisible();
  await button("All test periods").click();
  const dates = page.locator(".period-picks span");
  await expect(dates).toHaveCount(7);
  const positions = await dates.evaluateAll((items) =>
    items.map((item) => {
      const text = document.createRange();
      text.selectNodeContents(item);
      return {
        top: item.getBoundingClientRect().top,
        lines: new Set([...text.getClientRects()].map((r) => r.top)).size,
      };
    }),
  );
  expect(positions.every((p) => p.lines === 1)).toBe(true);
  expect(positions.filter((p) => p.top === positions[0]?.top)).toHaveLength(4);
  expect(new Set(positions.map((p) => p.top)).size).toBe(2);
  await verify(page, "intraday-matrix");
  await button("Resume rain").click();
  await expect(layer).toHaveCSS("animation-play-state", "running");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(layer).toHaveCSS("animation-name", "none");
  await expect(button("Pause rain")).toBeHidden();
  await page.setViewportSize({ width: 375, height: 850 });
  await verify(page, "phone-reduced-motion");
  await page.evaluate(() => {
    document.documentElement.style.fontSize = "200%";
  });
  await verify(page, "phone-large-type");
  await page.emulateMedia({ forcedColors: "active" });
  await expect(rain).toBeHidden();
  await button("Light theme").click();
  await expect(rain).toHaveCount(0);
  expect(errors).toEqual([]);
});
