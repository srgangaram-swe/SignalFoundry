import { useState, type ReactNode } from "react";
import type { PolicyReport } from "./api";
import { money } from "./ModelResults";
import { change } from "./performance";
import { arrival, clock, dayOf, holding, type Trial } from "./policyData";
import { exceptions, outcome, policyNames } from "./policyResults";

/** Tables have at most 15 rows. Keep the first column visible while scrolling. */
export function PolicyTable({
  name,
  children,
}: {
  name: string;
  children: ReactNode;
}) {
  return (
    <div className="policy-scroll" role="region" aria-label={name} tabIndex={0}>
      <table aria-label={name}>{children}</table>
    </div>
  );
}

export function PolicyLedger({
  data,
  trial,
}: {
  data: PolicyReport;
  trial: Trial;
}) {
  const { orders, method } = trial;
  const fault = orders.find((order) => order.problem);
  const [day, choose] = useState(fault ? dayOf(fault) : 0);
  const result = outcome(trial);
  const dates = data.days.map((date, i) => ({
    date,
    orders: orders.filter((order) => dayOf(order) === i),
    net: result?.daily[i],
  }));
  const selected = dates[day];
  return (
    <section className="panel policy-ledger" aria-label="Trade details">
      <div className="lab-row">
        <h2>{policyNames[method]} · Daily results</h2>
        {result && (
          <span className="badge">{result.exposed} minutes invested</span>
        )}
      </div>
      {fault?.problem && (
        <p className="error">
          Unranked · {exceptions[fault.problem]} for {fault.symbol} on{" "}
          {data.days[dayOf(fault)]}. Later orders were skipped. No return is
          assigned to the interrupted run.
        </p>
      )}
      {result && (
        <p>
          {result.goals} of {dates.length} {dates.length === 1 ? "day" : "days"}{" "}
          reached $10 after costs. The test includes {result.idle} idle{" "}
          {result.idle === 1 ? "day" : "days"}. Without the best day ·{" "}
          {result.excludingBest === null
            ? "No other days"
            : money(result.excludingBest)}
          .
        </p>
      )}
      <div className="policy-days" role="group" aria-label="Test date">
        {dates.map(({ date, orders, net }, i) => (
          <button
            aria-pressed={day === i}
            key={date}
            onClick={() => {
              choose(i);
            }}
          >
            <span>{date}</span>
            <b className={change(net ?? null)}>
              {net === undefined ? "Unranked" : money(net)}
            </b>
            <small>
              {orders.length
                ? String(orders.filter((p) => !p.problem).length) +
                  " of " +
                  String(orders.length) +
                  " closed"
                : result
                  ? "Idle"
                  : "No orders"}
            </small>
          </button>
        ))}
      </div>
      {selected &&
        (selected.orders.length ? (
          <>
            <p>
              Orders for {selected.date} · Scheduled times in Eastern time ·
              Prices in USD
            </p>
            <PolicyTable name="One-share trades">
              <thead>
                <tr>
                  <th>Stock</th>
                  <th>Arrival</th>
                  <th>Wait</th>
                  <th>Entry</th>
                  <th>Exit</th>
                  <th>Buy</th>
                  <th>Low</th>
                  <th>Sell</th>
                  <th>Fees</th>
                  <th>Net</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {selected.orders.map(
                  ({ symbol, slot, delay, buy, sell, low, net, problem }) => {
                    const at = arrival(slot);
                    return (
                      <tr key={slot}>
                        <th scope="row">{symbol}</th>
                        <td>{clock(at)}</td>
                        <td>{delay} min</td>
                        <td>{clock(at + delay)}</td>
                        <td>{clock(at + holding(method))}</td>
                        <td>{buy === null ? "—" : money(buy)}</td>
                        <td>{low === null ? "—" : money(low)}</td>
                        <td>{sell === null ? "—" : money(sell)}</td>
                        <td>
                          {buy === null || sell === null || problem
                            ? "—"
                            : money(((buy + sell) * data.fee_bps) / 10000)}
                        </td>
                        <td className={change(net)}>
                          {net === null ? "—" : money(net)}
                        </td>
                        <td>{problem ? exceptions[problem] : "Closed"}</td>
                      </tr>
                    );
                  },
                )}
              </tbody>
            </PolicyTable>
          </>
        ) : (
          <p>
            No orders on {selected.date}.{" "}
            {result && "The balance stayed in cash."}
          </p>
        ))}
    </section>
  );
}
