import type { PaperStatus } from "../src/api";
import { connected } from "./minuteFixture";
import { desk } from "./deskFixture";

export const instant = "2026-09-08T15:00:00Z";
export function marketSample(open = true, at = instant) {
  return {
    requested_at: instant,
    received_at: instant,
    feed: "iex" as const,
    clock: {
      at: instant,
      is_open: open,
      next_open: "2026-09-09T13:30:00Z",
      next_close: open ? "2026-09-08T20:00:00Z" : "2026-09-09T20:00:00Z",
    },
    rows: [
      {
        symbol: "AAA",
        trade: { price: "23.43", at },
        at,
        state: "two_sided" as const,
        quote: {
          at,
          bid: "23.41",
          ask: "23.44",
          bid_size: "12",
          ask_size: "4",
        },
      },
      {
        symbol: "BBB",
        trade: null,
        at,
        state: "one_sided" as const,
        quote: null,
      },
      {
        symbol: "CCC",
        trade: { price: "48.64", at },
        at: null,
        state: "missing" as const,
        quote: null,
      },
    ],
  };
}
export function watching(
  snapshot: ReturnType<typeof marketSample> | null = null,
  failed = false,
): PaperStatus {
  return {
    ...connected,
    desk: {
      ...desk,
      check: null,
      recent: [],
      market: {
        snapshot,
        pending_or_failed: failed,
        reads: snapshot ? 1 : 0,
        order_authorized: false,
      },
    },
  };
}
