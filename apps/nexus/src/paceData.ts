/** Cross-check prices, funding and clock limits before showing any rankings. */
import type { PaceHistory } from "./api";

export type Panel = PaceHistory["blocks"][number];
type OneDay = Panel["sessions"][number];
export type Book = Panel["books"][number];
export type Rule = Book["rule"];
export type Funding = Book["account"];
type Ticket = Book["sessions"][number]["orders"][number];
export const names = {
  cash: "Cash",
  slow: "Dip · every 40 min",
  fast: "Dip · every minute",
  bounce: "After a bounce",
  time: "Price features",
  power: "With FFT power",
  phase: "Power + phase",
  st16: "STFT · 16 min",
  st32: "STFT · 32 min",
  st64: "STFT · 64 min",
  multi: "All three windows",
  coarse: "Phase · every 40 min",
  screened: "Phase + bounce",
  rank_time: "Forced · price",
  rank_phase: "Forced · phase",
} satisfies Record<Rule, string>;
export const rules = Object.keys(names) as Rule[];
export const views = [
  "time",
  "power",
  "phase",
  "st16",
  "st32",
  "st64",
  "multi",
] as const;
export const funding = ["settled", "immediate"] as const;
const close = (a: number, b: number) => Math.abs(a - b) < 1e-8;
const hurdle = 20 / 0.999 + 10;
const coarse = ["slow", "coarse", "rank_time", "rank_phase"];

function validSignal(rule: Rule, { signal: s }: Ticket) {
  if (rule === "cash" || (coarse.includes(rule) && (s.minute - 65) % 40 !== 0))
    return false;
  if (
    (s.bounce && s.dip >= -hurdle) ||
    (!s.bounce && (rule === "bounce" || rule === "screened"))
  )
    return false;
  if (["slow", "fast", "bounce"].includes(rule))
    return s.prediction === null && s.dip < 0 && s.hold === 5;
  return (
    s.prediction !== null && (rule.startsWith("rank_") || s.prediction > hurdle)
  );
}

function validFill(t: Ticket, prior: number, cash: number, gaps: number) {
  const { buy, sell, low, net, status } = t;
  if ((net !== null) !== (status === "closed")) return false;
  if (buy !== null && buy <= 100 && buy * 1.001 > cash + 1e-10) return false;
  if (buy === null || buy > 100 || sell === null) {
    if (sell !== null || low !== null) return false;
    if (buy !== null && buy > 100) return status === "entry_limit";
    return status === "gap" && gaps > 0;
  }
  if (low === null || low > Math.min(buy, sell)) return false;
  if (sell > 100) return status === "exit_limit";
  const result = sell * 0.999 - buy * 1.001;
  const adverse = Math.min(0, prior) + Math.min(result, low - buy * 1.001);
  return net === null
    ? status === "loss_limit" && adverse <= -25 + 1e-12
    : adverse > -25 + 1e-12 && close(net, result);
}

/** Hindsight could keep just the winning subset, even on a stopped day. */
function covers(day: OneDay, orders: readonly Ticket[]) {
  const wins = orders.map((t) => t.net ?? 0).sort((a, b) => b - a);
  let sum = 0,
    gross = 0;
  for (const [i, win] of wins.entries()) {
    if (win <= 0) break;
    sum += win;
    if (sum > (day.scheduled[i + 1] ?? -1) + 1e-8) return false;
  }
  for (const t of orders)
    if (t.net !== null && t.buy !== null && t.sell !== null)
      gross += Math.max(0, t.sell - t.buy);
  return gross <= day.frictionless + 1e-8;
}

function account(
  panel: Panel,
  book: Book,
  prices: Map<string, number | null>,
  choices: Map<string, Ticket["signal"]>,
) {
  if (book.sessions.length !== panel.days.length) return false;
  let net = 0,
    failed = false,
    trips = 0;
  for (const [day, tape] of book.sessions.entries()) {
    const data = panel.sessions[day];
    const slots = coarse.includes(book.rule)
      ? 8
      : 300 -
        tape.orders.reduce(
          (n, { signal: s }) => n + Math.min(1 + s.hold, 364 - s.minute),
          0,
        );
    if (!data || tape.orders.length + tape.rejected > slots) return false;
    let available = 500 + net,
      end = -1;
    const start = net;
    for (const ticket of tape.orders) {
      const { signal: s, buy, sell } = ticket;
      if (
        failed ||
        s.minute <= end ||
        ++trips > 45 ||
        !panel.symbols.includes(s.symbol) ||
        !validSignal(book.rule, ticket) ||
        !validFill(ticket, Math.min(net, net - start), available, data.missing)
      )
        return false;
      end = s.minute + 1 + s.hold;
      const key = String(day) + s.symbol + "@";
      const choice = String(day) + ":" + book.rule + ":" + String(s.minute);
      const old = choices.get(choice);
      if (
        old &&
        (old.symbol !== s.symbol ||
          old.prediction !== s.prediction ||
          old.hold !== s.hold)
      )
        return false;
      choices.set(choice, s);
      const snapshot = key + String(s.minute);
      for (const [tag, v] of [
        ["close", s.close],
        ["dip", s.dip],
        ["bounce", Number(s.bounce)],
      ] as const) {
        const id = snapshot + tag;
        if (prices.has(id) && prices.get(id) !== v) return false;
        prices.set(id, v);
      }
      for (const [minute, p] of [
        [s.minute + 1, buy],
        [end, sell],
      ] as const) {
        if (p === null && minute === end) continue;
        const k = key + String(minute);
        if (prices.has(k) && prices.get(k) !== p) return false;
        prices.set(k, p);
      }
      const path = key + String(s.minute) + "/" + String(end);
      if (prices.has(path) && prices.get(path) !== ticket.low) return false;
      prices.set(path, ticket.low);
      if (ticket.net === null || buy === null) failed = true;
      else {
        net += ticket.net;
        available += book.account === "immediate" ? ticket.net : -buy * 1.001;
      }
    }
    if (
      tape.rejected &&
      (book.account === "immediate" ||
        book.rule === "cash" ||
        available >= 100.1 - 1e-12)
    )
      return false;
    if (
      !covers(data, tape.orders) ||
      (tape.net === null ? !failed : failed || !close(tape.net, net - start))
    )
      return false;
  }
  return true;
}

function same(a: Ticket, b: Ticket | undefined) {
  return (
    b?.net === a.net &&
    a.status === b.status &&
    a.signal.minute === b.signal.minute &&
    a.signal.symbol === b.signal.symbol &&
    a.signal.hold === b.signal.hold &&
    a.buy === b.buy &&
    a.sell === b.sell &&
    a.low === b.low &&
    a.signal.close === b.signal.close &&
    a.signal.bounce === b.signal.bounce &&
    a.signal.dip === b.signal.dip &&
    a.signal.prediction === b.signal.prediction
  );
}
function matched(a: Book, b: Book) {
  let balance = 500;
  for (const [i, d] of a.sessions.entries()) {
    const other = b.sessions[i];
    if (!other) return false;
    if (!d.rejected) {
      if (
        other.net !== d.net ||
        other.orders.length !== d.orders.length ||
        !d.orders.every((ticket, j) => same(ticket, other.orders[j]))
      )
        return false;
      balance += d.net ?? 0;
      continue;
    }
    for (const [j, ticket] of other.orders.entries()) {
      if (ticket.buy === null || ticket.buy > 100) return false;
      balance -= ticket.buy * 1.001;
      if (balance < -1e-12) return true;
      if (!same(ticket, d.orders[j])) return false;
    }
    return false;
  }
  return true;
}

function alignedScore(day: OneDay, count: number) {
  if (day.available > 300 * count || day.available + day.missing > 390 * count)
    return false;
  return day.scores.every((s, i) => {
    const first = day.scores[i % 2];
    return (
      first &&
      s.hold === (i % 2 ? 15 : 5) &&
      s.view === views[Math.floor(i / 2)] &&
      s.examples >= 32 &&
      s.examples === first.examples &&
      s.examples <= 1200 * count &&
      s.observations === first.observations &&
      s.observations <= day.available &&
      day.available - s.observations <= 2 * day.missing &&
      s.zero === first.zero &&
      s.ranked * 3 <= s.observations &&
      (s.rank === null ? s.ranked === 0 : s.ranked > 0 && Math.abs(s.rank) <= 1)
    );
  });
}

function validBounds(day: OneDay) {
  // A five-minute hold leaves at least seven minutes between decisions.
  const limit = Math.min(day.available, Math.ceil(300 / 7));
  const peak = day.scheduled[limit] ?? -1;
  return (
    day.frictionless >= peak &&
    Math.round(day.frictionless * 1e8) / 1e8 === day.frictionless &&
    day.frictionless <= Math.min(100 * limit, peak + 0.2 * limit + 1e-8) &&
    day.scheduled.every(
      (v, i) => v <= (day.opportunities[i] ?? -1) && v <= peak,
    )
  );
}

/** Reconstruct the shared block budget from each set of daily curves. */
function envelope(
  b: Panel,
  key: "scheduled" | "opportunities",
  expected: readonly number[],
) {
  let best = expected.map(() => 0);
  for (const day of b.sessions) {
    const curve = day[key];
    if (curve.some((v, i) => v > i * 100 || v < (curve[i - 1] ?? 0)))
      return false;
    best = best.map((_, k) =>
      Math.max(...curve.slice(0, k + 1).map((v, j) => v + (best[k - j] ?? 0))),
    );
  }
  return best.every((v, i) => close(v, expected[i] ?? -1));
}
export function validPace(data: PaceHistory) {
  const first = data.blocks[0];
  if (!first) return false;
  const seen = new Set<string>();
  let through = "";
  for (const b of data.blocks) {
    if (
      b.source !== first.source ||
      b.build !== first.build ||
      b.backend !== first.backend ||
      (b.backend === "xgboost") !== (b.worker.xgboost !== null) ||
      Object.entries(first.worker).some(
        ([k, v]) => b.worker[k as keyof Panel["worker"]] !== v,
      ) ||
      b.symbols.join() !== first.symbols.join() ||
      new Set(b.symbols).size !== b.symbols.length ||
      seen.has(b.plan_digest) ||
      b.days.length !== first.days.length ||
      b.sessions.length !== b.days.length ||
      !b.sessions.every(
        (d) => alignedScore(d, b.symbols.length) && validBounds(d),
      ) ||
      !envelope(b, "opportunities", b.envelope) ||
      !envelope(b, "scheduled", b.scheduled_envelope)
    )
      return false;
    seen.add(b.plan_digest);
    for (const d of b.days) {
      const when = new Date(d);
      if (
        d <= through ||
        !Number.isFinite(+when) ||
        when.toISOString().slice(0, 10) !== d ||
        when.getUTCDay() % 6 === 0
      )
        return false;
      through = d;
    }
    const prices = new Map<string, number | null>();
    const choices = new Map<string, Ticket["signal"]>();
    for (const [j, x] of b.books.entries()) {
      if (
        x.rule !== rules[j % rules.length] ||
        x.account !== funding[Math.floor(j / rules.length)] ||
        !account(b, x, prices, choices)
      )
        return false;
      const next = b.books[j + rules.length];
      if (next && !matched(x, next)) return false;
    }
  }
  return true;
}
