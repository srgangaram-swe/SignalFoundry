import { test, type Page, type Request } from "@playwright/test";

/** Measure the first catalog attempt from navigation, even if it never responds. */
export async function loadCatalog(page: Page) {
  const started = performance.now();
  const elapsed = () => performance.now() - started;
  let initial: Request | undefined;
  let requestMs: number | null = null;
  let responseMs: number | null = null;
  let failedMs: number | null = null;
  let status: number | null = null;
  function onRequest(request: Request) {
    if (
      !initial &&
      request.method() === "GET" &&
      new URL(request.url()).pathname === "/api/v1/catalog"
    ) {
      initial = request;
      requestMs = elapsed();
    }
  }
  function onFailed(request: Request) {
    if (request === initial) failedMs = elapsed();
  }

  page.on("request", onRequest);
  page.on("requestfailed", onFailed);
  try {
    const [catalog] = await Promise.all([
      page.waitForResponse(
        (response) => {
          if (response.request() !== initial) return false;
          responseMs = elapsed();
          status = response.status();
          return true;
        },
        { timeout: 30000 },
      ),
      page.goto("/nexus"),
    ]);
    return catalog;
  } finally {
    page.off("request", onRequest);
    page.off("requestfailed", onFailed);
    // Keep diagnostics free of URLs, headers, provider data and response bodies.
    await test.info().attach("catalog-readiness", {
      body: JSON.stringify({
        request_ms: requestMs,
        response_ms: responseMs,
        failed_ms: failedMs,
        status,
        elapsed_ms: elapsed(),
      }),
      contentType: "application/json",
    });
  }
}
