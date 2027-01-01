/** Bounded same-origin transport. No retries, credentials or executable inputs. */
import * as guards from "./generated/validators.cjs";
import type { components } from "../../../contracts/research-v1";
import type { Resolved } from "./types";
import { validPace } from "./paceData";
export type PaceHistory = Resolved<components["schemas"]["PaceHistory"]>;
import { alignedStudy } from "./rollingData";
import { alignedPolicies } from "./policyData";
import { alignedHistory, alignedOpenings } from "./openingData";
export type PolicyHistory = Resolved<components["schemas"]["PolicyHistory"]>;
export type DailyBoard = Resolved<components["schemas"]["DailyBoard"]>;
export type RollingReport = Resolved<components["schemas"]["RollingReport"]>;
export type PolicyReport = Resolved<components["schemas"]["PolicyReport"]>;
export type Tape = Resolved<components["schemas"]["Tape"]>;
export type Portfolio = Resolved<components["schemas"]["Portfolio"]>;
export type Review = Resolved<components["schemas"]["Review"]>;
type Selection = Resolved<components["schemas"]["BacktestRequest"]>;
export type ReplayView = Resolved<components["schemas"]["ReplayView"]>;
export type PaperStatus = Resolved<components["schemas"]["PaperStatus"]>;
export type PaperResult = Resolved<components["schemas"]["PaperResult"]>;
export type PaperAction = Resolved<components["schemas"]["Action"]>;
import type {
  AuditTrail,
  Catalog,
  Comparison,
  Evidence,
  Job,
  JobPage,
  ResearchRequest,
  Validation,
} from "./types";

export const RESPONSE_BYTES = 8 * 1024 * 1024 + 65536;
export const REQUEST_BYTES = 16384;
export const MAX_IN_FLIGHT = 4;
export const DEADLINE_MS = 30000;
// Only the bounded timing refit runs fourteen scored tasks per session.
export const TIMING_REFIT_MS = 120000;
const MAX_CHUNKS = 4096;
type Guard<T> = (value: unknown) => value is T;

export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "ApiError";
  }
}

export function identity(value: string): string {
  if (value.length !== 64 || /[^0-9a-f]/u.test(value)) {
    throw new ApiError(
      "invalid_identity",
      "The selected evidence identity is invalid.",
    );
  }
  return value;
}

/** O(nodes), with bounded explicit stack; reject overflow before semantic use. */
export function finiteTree(value: unknown): void {
  const stack: { value: unknown; depth: number }[] = [{ value, depth: 0 }];
  let visited = 0;
  while (stack.length > 0) {
    const item = stack.pop();
    if (!item) break;
    visited += 1;
    if (visited > 450000 || item.depth > 32) {
      throw new ApiError(
        "invalid_response",
        "Response exceeds its structural limits.",
      );
    }
    if (typeof item.value === "number" && !Number.isFinite(item.value)) {
      throw new ApiError(
        "invalid_response",
        "Response contains a non-finite number.",
      );
    }
    if (item.value && typeof item.value === "object") {
      const children: unknown[] = Object.values(item.value);
      if (children.length + stack.length + visited > 450000) {
        throw new ApiError(
          "invalid_response",
          "Response exceeds its structural limits.",
        );
      }
      for (const child of children)
        stack.push({ value: child, depth: item.depth + 1 });
    }
  }
}

function unique(values: readonly string[]): boolean {
  return new Set(values).size === values.length;
}

export function assertJob(job: Job): void {
  identity(job.job_id);
  identity(job.request_hash);
  if (
    (job.state === "succeeded") !== (job.evidence_hash !== null) ||
    (["queued", "running", "succeeded"].includes(job.state) &&
      job.error_code !== null)
  ) {
    throw new ApiError(
      "invalid_response",
      "Job state contradicts its evidence state.",
    );
  }
}

export function assertEvidence(evidence: Evidence): void {
  [
    evidence.request_hash,
    evidence.code_hash,
    evidence.source_code_hash,
    evidence.environment_hash,
  ].forEach(identity);
  if (!unique(evidence.tables.map((table) => table.name))) {
    throw new ApiError(
      "invalid_response",
      "Duplicate evidence table identities.",
    );
  }
  for (const table of evidence.tables) {
    if (
      !unique(table.columns.map((column) => column.name)) ||
      table.total_rows < table.rows.length ||
      table.rows.some((row) => row.length !== table.columns.length)
    ) {
      throw new ApiError(
        "invalid_response",
        "Evidence table shape or count is inconsistent.",
      );
    }
  }
}

async function boundedJson(
  response: Response,
  signal: AbortSignal,
): Promise<unknown> {
  if (
    response.headers.get("content-type")?.split(";", 1)[0] !==
    "application/json"
  ) {
    throw new ApiError(
      "invalid_response",
      "Expected a versioned JSON response.",
    );
  }
  const declared = response.headers.get("content-length");
  if (
    declared !== null &&
    (!/^\d{1,9}$/u.test(declared) || Number(declared) > RESPONSE_BYTES)
  ) {
    throw new ApiError(
      "response_size",
      "Response exceeds its declared byte limit.",
    );
  }
  const reader = response.body?.getReader();
  if (!reader)
    throw new ApiError("invalid_response", "The server returned no JSON body.");
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    for (
      let part = await reader.read();
      !part.done;
      part = await reader.read()
    ) {
      signal.throwIfAborted();
      size += part.value.byteLength;
      if (size > RESPONSE_BYTES || chunks.length >= MAX_CHUNKS) {
        throw new ApiError(
          "response_size",
          "Response exceeds its byte or fragment limit.",
        );
      }
      chunks.push(part.value);
    }
  } finally {
    try {
      await reader.cancel();
    } finally {
      reader.releaseLock();
    }
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    const value: unknown = JSON.parse(
      new TextDecoder("utf-8", { fatal: true }).decode(bytes),
    );
    finiteTree(value);
    return value;
  } catch (cause) {
    if (cause instanceof ApiError) throw cause;
    throw new ApiError(
      "invalid_response",
      "Response is not valid finite UTF-8 JSON.",
      { cause },
    );
  }
}

export class ResearchClient {
  async paperStatus(signal: AbortSignal): Promise<PaperStatus> {
    return this.request("paper", guards.isPaperStatus, signal);
  }

  async rehearsal(signal: AbortSignal): Promise<ReplayView> {
    return this.request("paper/rehearsal", guards.isReplayView, signal);
  }

  async pace(signal: AbortSignal, refit = false): Promise<PaceHistory> {
    const report = await this.request(
      "pace",
      guards.isPaceHistory,
      signal,
      refit ? { body: {} } : undefined,
    );
    if ((refit && report.blocks.length !== 1) || !validPace(report))
      throw new ApiError(
        "invalid_response",
        "The timing study could not be reconciled.",
      );
    return report;
  }

  async policyHistory(signal: AbortSignal): Promise<PolicyHistory> {
    const result = await this.request(
      "policy-history",
      guards.isPolicyHistory,
      signal,
    );
    if (!alignedHistory(result))
      throw new ApiError(
        "invalid_response",
        "Saved periods overlap or the simulated trades disagree.",
      );
    return result;
  }

  async policies(signal: AbortSignal): Promise<PolicyReport> {
    const report = await this.request(
      "policies",
      guards.isPolicyReport,
      signal,
      {
        body: {},
      },
    );
    if (!alignedPolicies(report) || !alignedOpenings(report))
      throw new ApiError(
        "invalid_response",
        "The dates, orders or totals disagree. Check the local study before retrying.",
      );
    return report;
  }

  async rolling(
    selection: Selection,
    signal: AbortSignal,
  ): Promise<RollingReport> {
    const result = await this.request(
      "rolling",
      guards.isRollingReport,
      signal,
      {
        body: selection,
      },
    );
    if (
      result.symbol !== selection.symbol ||
      result.artifact !== selection.artifact ||
      !alignedStudy(result)
    ) {
      throw new ApiError(
        "invalid_response",
        "Forecasts, prices or trades disagree. Reopen the study.",
      );
    }
    return result;
  }

  async backtest(selection: Selection, signal: AbortSignal): Promise<Tape> {
    const tape = await this.request("backtests", guards.isTape, signal, {
      body: selection,
    });
    const n = tape.times.length;
    if (
      tape.artifact !== selection.artifact ||
      tape.symbol !== selection.symbol ||
      n !== tape.prices.length ||
      tape.runs.length !== 5 ||
      tape.dates.length !== tape.sessions ||
      tape.dates.at(-1)?.last !== n - 1 ||
      tape.dates.some(
        (d, i) =>
          d.first > d.last ||
          d.first !== (tape.dates[i - 1]?.last ?? -1) + 1 ||
          tape.times[d.first]?.slice(0, 10) !== d.day ||
          tape.times[d.last]?.slice(0, 10) !== d.day,
      ) ||
      !unique(tape.runs.map((run) => run.model)) ||
      tape.times.some(
        (t, i) =>
          !Number.isFinite(Date.parse(t)) ||
          !(Number(tape.prices[i]) > 0) ||
          (i > 0 && Date.parse(t) <= Date.parse(tape.times[i - 1] ?? "")),
      ) ||
      tape.runs.some(
        (run) =>
          run.values.length !== n ||
          run.daily.length !== tape.sessions ||
          run.daily.some((day, i) => {
            const last = tape.dates[i]?.last;
            const prior = tape.dates[i - 1]?.last;
            const pnl = prior === undefined ? 0 : Number(run.values[prior]);
            return (
              last === undefined ||
              Math.abs(day.opening_equity - (tape.starting_equity + pnl)) >
                1e-7 ||
              Math.abs(day.net - (Number(run.values[last]) - pnl)) > 1e-7 ||
              Math.abs(day.net - (day.gross - day.costs)) > 1e-7 ||
              Math.abs(day.pct - (100 * day.net) / day.opening_equity) > 1e-7 ||
              day.reached !== day.pct >= tape.target_pct
            );
          }) ||
          run.deals.some(
            (d, i) =>
              d.opened >= d.closed ||
              d.closed >= n ||
              d.opened <= (run.deals[i - 1]?.closed ?? -1) ||
              run.values[d.closed] !== d.cumulative,
          ),
      )
    ) {
      throw new ApiError(
        "invalid_response",
        "Trade times, balance or model identity differ. Run the backtest again.",
      );
    }
    return tape;
  }
  async dailyBoard(signal: AbortSignal): Promise<DailyBoard> {
    const board = await this.request(
      "daily-leaderboard",
      guards.isDailyBoard,
      signal,
    );
    for (const group of board.cohorts) {
      for (const row of [...group.scores, group.passive]) {
        if (
          row &&
          (row.target_days > row.two_percent_days ||
            row.two_percent_days > group.sessions ||
            row.invested_days > group.sessions)
        ) {
          throw new ApiError(
            "invalid_response",
            "Return counts do not match the session calendar.",
          );
        }
      }
    }
    return board;
  }
  async portfolio(signal: AbortSignal): Promise<Portfolio> {
    return this.request("portfolio", guards.isPortfolio, signal, { body: {} });
  }
  async capitalReview(signal: AbortSignal): Promise<Review> {
    return this.request("capital-review", guards.isReview, signal);
  }
  async paperAction(
    action: PaperAction,
    signal: AbortSignal,
  ): Promise<PaperResult> {
    const emergency = action.operation === "stop";
    return this.request(
      emergency ? "paper/stop" : "paper",
      guards.isPaperResult,
      signal,
      {
        body: emergency ? {} : action,
      },
    );
  }
  private active = 0;
  private stopActive = 0;

  constructor(
    private readonly transport: typeof globalThis.fetch = globalThis.fetch.bind(
      globalThis,
    ),
  ) {}

  /** Every admission releases in finally; an abort never submits a cancel order. */
  private async request<T>(
    path: string,
    guard: Guard<T>,
    signal: AbortSignal,
    mutation?: {
      body: ResearchRequest | PaperAction | Selection | Record<string, never>;
      key?: string;
    },
  ): Promise<T> {
    const emergency = path === "paper/stop";
    if (emergency ? this.stopActive >= 1 : this.active >= MAX_IN_FLIGHT) {
      throw new ApiError(
        "client_busy",
        emergency
          ? "An emergency stop is already in progress."
          : "Four local requests are already in progress.",
      );
    }
    if (emergency) this.stopActive += 1;
    else this.active += 1;
    const deadline = new AbortController();
    const timer = setTimeout(
      () => {
        deadline.abort();
      },
      path === "pace" && mutation ? TIMING_REFIT_MS : DEADLINE_MS,
    );
    const combined = AbortSignal.any([signal, deadline.signal]);
    try {
      const headers: Record<string, string> = { Accept: "application/json" };
      let body: string | undefined;
      if (mutation) {
        body = JSON.stringify(mutation.body);
        if (new TextEncoder().encode(body).byteLength > REQUEST_BYTES) {
          throw new ApiError(
            "request_size",
            "Configuration exceeds the request byte limit.",
          );
        }
        headers["Content-Type"] = "application/json";
        headers["X-Signal-Foundry-Client"] = "nexus";
        if (mutation.key !== undefined)
          headers["Idempotency-Key"] = mutation.key;
      }
      const response = await this.transport("/api/v1/" + path, {
        method: mutation ? "POST" : "GET",
        headers,
        ...(body === undefined ? {} : { body }),
        signal: combined,
        credentials: "omit",
        mode: "same-origin",
        redirect: "error",
        cache: "no-store",
        // WebKit sends a null Origin on POST with an empty referrer.
        // Limit Referer to the loopback root. Never send the page path.
        referrer: mutation ? "/" : "",
        referrerPolicy: mutation ? "strict-origin" : "no-referrer",
      });
      const value = await boundedJson(response, combined);
      if (!response.ok) {
        if (!guards.isProblem(value)) {
          throw new ApiError(
            "invalid_response",
            "Server failure violates its error contract.",
          );
        }
        throw new ApiError(value.code, value.detail);
      }
      if (!guard(value))
        throw new ApiError(
          "invalid_response",
          "Response violates the resolved API contract.",
        );
      return value;
    } catch (cause) {
      if (cause instanceof ApiError) throw cause;
      if (signal.aborted)
        throw new ApiError(
          "aborted",
          "Request stopped; any submitted job may continue.",
          { cause },
        );
      if (deadline.signal.aborted)
        throw new ApiError(
          "deadline",
          "Request deadline exceeded; inspect the queue before retrying.",
          { cause },
        );
      throw new ApiError(
        "network",
        "Local service could not be reached or the response was interrupted.",
        { cause },
      );
    } finally {
      clearTimeout(timer);
      deadline.abort();
      if (emergency) this.stopActive -= 1;
      else this.active -= 1;
    }
  }

  async catalog(signal: AbortSignal): Promise<Catalog> {
    const value = await this.request("catalog", guards.isCatalog, signal);
    if (
      !unique(value.models.map((item) => item.name)) ||
      !unique(value.strategies.map((item) => item.name)) ||
      !unique(value.datasets.map((item) => item.bundle_id))
    ) {
      throw new ApiError(
        "invalid_response",
        "Catalog contains duplicate identities.",
      );
    }
    return value;
  }

  validate(request: ResearchRequest, signal: AbortSignal): Promise<Validation> {
    return this.request("validate", guards.isValidation, signal, {
      body: request,
    });
  }

  async submit(
    request: ResearchRequest,
    key: string,
    signal: AbortSignal,
  ): Promise<Job> {
    if (key.length < 16 || key.length > 128 || /[^A-Za-z0-9_-]/u.test(key))
      throw new ApiError("invalid_key", "Invalid research submission key.");
    const job = await this.request("jobs", guards.isJob, signal, {
      body: request,
      key,
    });
    assertJob(job);
    return job;
  }

  async jobs(signal: AbortSignal): Promise<JobPage> {
    const page = await this.request("jobs", guards.isJobPage, signal);
    page.jobs.forEach(assertJob);
    if (!unique(page.jobs.map((job) => job.job_id)))
      throw new ApiError("invalid_response", "Duplicate job identities.");
    return page;
  }

  async cancel(jobId: string, signal: AbortSignal): Promise<Job> {
    const job = await this.request(
      "jobs/" + identity(jobId) + "/cancel",
      guards.isJob,
      signal,
      { body: {} },
    );
    assertJob(job);
    if (job.job_id !== jobId)
      throw new ApiError(
        "invalid_response",
        "Cancellation returned another job identity.",
      );
    return job;
  }

  async evidence(job: Job, signal: AbortSignal): Promise<Evidence> {
    const evidence = await this.request(
      "jobs/" + identity(job.job_id) + "/evidence",
      guards.isResearchEvidence,
      signal,
    );
    assertEvidence(evidence);
    if (evidence.request_hash !== job.request_hash)
      throw new ApiError(
        "invalid_response",
        "Evidence is not bound to the selected job.",
      );
    return evidence;
  }

  async audit(jobId: string, signal: AbortSignal): Promise<AuditTrail> {
    const trail = await this.request(
      "jobs/" + identity(jobId) + "/audit",
      guards.isAuditTrail,
      signal,
    );
    if (
      trail.job_id !== jobId ||
      // Sequence is global to the durable store, so interleaved jobs leave gaps.
      trail.events.some(
        (event, index) =>
          event.sequence <= (trail.events[index - 1]?.sequence ?? 0),
      )
    )
      throw new ApiError(
        "invalid_response",
        "Audit identity or event ordering is inconsistent.",
      );
    return trail;
  }

  async compare(
    left: Job,
    right: Job,
    signal: AbortSignal,
  ): Promise<Comparison> {
    const pair = await this.request(
      "compare/" + identity(left.job_id) + "/" + identity(right.job_id),
      guards.isComparison,
      signal,
    );
    pair.evidence.forEach(assertEvidence);
    if (
      pair.evidence[0].request_hash !== left.request_hash ||
      pair.evidence[1].request_hash !== right.request_hash
    )
      throw new ApiError(
        "invalid_response",
        "Comparison is not bound to the selected jobs.",
      );
    return pair;
  }
}
