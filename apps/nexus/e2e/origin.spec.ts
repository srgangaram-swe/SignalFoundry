import { expect, test } from "@playwright/test";

test("local validation identifies its origin without forwarding page or session details", async ({
  page,
}) => {
  const catalog = page.waitForResponse(
    (r) =>
      r.request().method() === "GET" &&
      new URL(r.url()).pathname === "/api/v1/catalog",
    { timeout: 30000 },
  );
  await page.goto("/nexus");
  const read = await catalog;
  expect(read.status()).toBe(200);
  const readHeaders = await read.request().allHeaders();
  expect(readHeaders["referer"]).toBeUndefined();
  const button = page.getByRole("button", { name: "Validate configuration" });
  await expect(button).toBeEnabled({ timeout: 30000 });
  const origin = new URL(page.url()).origin;
  // Seed only this test context. The API must omit even same-origin cookies.
  await page
    .context()
    .addCookies([{ name: "display", value: "test", url: origin }]);
  const verified = page.waitForResponse(
    (r) =>
      r.request().method() === "POST" &&
      r.url() === origin + "/api/v1/validate",
    { timeout: 30000 },
  );
  await button.click();
  const response = await verified;
  const headers = await response.request().allHeaders();
  expect(headers["origin"]).toBe(origin);
  expect(headers["referer"]).toBe(origin + "/");
  expect(headers["cookie"]).toBeUndefined();
  expect(headers["authorization"]).toBeUndefined();
  expect(headers["x-signal-foundry-client"]).toBe("nexus");
  expect(response.status()).toBe(200);
  await expect(
    page.getByRole("button", { name: "Run simulation" }),
  ).toBeEnabled();
});
