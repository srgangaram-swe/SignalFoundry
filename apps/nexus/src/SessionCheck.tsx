/** Only accept reconciled, completed intraday sessions. Never pass future dates. */
import type { Tape } from "./api";
import { dollars } from "./IntradayView";

type Day = Pick<
  Tape["runs"][number]["daily"][number],
  "net" | "costs" | "pct" | "reached"
>;

/** Net is in dollars. Pct is already a percentage of that day's opening equity. */
export function SessionCheck({ days }: { days: readonly Day[] }) {
  if (!days.length) return null;
  let two = 0,
    five = 0,
    net = 0,
    fees = 0,
    best = -Infinity;
  for (const day of days) {
    if (day.pct >= 2) two++;
    if (day.reached) five++;
    net += day.net;
    fees += day.costs;
    best = Math.max(best, day.net);
  }
  return (
    <div className="session-check">
      <strong>
        {two} of {days.length} days reached 2%
      </strong>
      {" · "}
      <strong>
        {five} of {days.length} days reached 5%
      </strong>
      <p>
        Each completed day uses its opening equity. This includes days in cash.
      </p>
      <dl>
        <div>
          <dt>Total net</dt>
          <dd>{dollars(net)}</dd>
        </div>
        <div>
          <dt>Double costs</dt>
          <dd>{dollars(net - fees)}</dd>
        </div>
        <div>
          <dt>Without best day</dt>
          <dd>{days.length === 1 ? "No other days" : dollars(net - best)}</dd>
        </div>
      </dl>
      <p>
        We charged twice as much for the same fills in one check. In the other,
        we removed the highest daily gain or smallest loss once and kept the
        original costs.
      </p>
    </div>
  );
}
