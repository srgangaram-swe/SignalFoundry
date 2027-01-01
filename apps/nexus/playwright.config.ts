import { defineConfig, devices } from "@playwright/test";

// A running research workstation must never receive test traffic.
const port = Number(process.env["NEXUS_TEST_PORT"] ?? "8765");
if (!Number.isSafeInteger(port) || port < 1024 || port > 65535)
  throw new Error("Invalid test port");
const baseURL = "http://127.0.0.1:" + String(port);
export default defineConfig({
  testDir: "e2e",
  timeout: 180000,
  expect: { timeout: 10000 },
  retries: 0,
  workers: 1,
  reporter: [["list"], ["json", { outputFile: "test-results/browser.json" }]],
  use: { baseURL, trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    {
      name: "webkit",
      testMatch: "**/origin.spec.ts",
      use: { ...devices["Desktop Safari"] },
    },
  ],
  webServer: {
    command:
      "../../.venv/bin/signal-foundry --root ../.. --state ../../var/nexus-e2e serve --nexus --port " +
      String(port),
    url: baseURL + "/nexus",
    reuseExistingServer: false,
    timeout: 60000,
  },
});
