import type { PaceHistory } from "./api";
import { money, basis } from "./ModelResults";
import { type Funding, names, type Rule, rules } from "./paceData";
import { timeline, turnover } from "./paceResults";
import { change } from "./performance";
import { clock } from "./policyData";
import { PolicyTable } from "./PolicyLedger";

export function Labels({ items }: { items: string[] }) {
  return (
    <thead>
      <tr>
        {items.map((x) => (
          <th key={x} scope="col">
            {x}
          </th>
        ))}
      </tr>
    </thead>
  );
}

interface Setting {
  data: PaceHistory;
  account: Funding;
  rule: Rule;
}

export function Results({
  data,
  account,
  rule,
  pick,
}: Setting & { pick: (r: Rule) => void }) {
  return (
    <section className="panel">
      <h3>What’s left after both fees?</h3>
      <p>
        Each round trip buys and sells one share. We charge 0.10% each way.
        Choose a rule to inspect its daily balance and individual trades.
      </p>
      <PolicyTable name="Turnover by strategy">
        <Labels
          items={[
            "Strategy",
            "Net",
            "Gross",
            "Fees",
            "Trips",
            "Idle days",
            "2% days",
            "Mean / day",
            "No funds",
            "At cap",
            "Double cost",
            "Drawdown",
            "No best day",
          ]}
        />
        <tbody>
          {rules.map((id) => {
            const {
              result: r,
              trips,
              rejected,
              limited,
            } = turnover(data, account, id);
            return (
              <tr className={id === rule ? "picked" : ""} key={id}>
                <th scope="row">
                  <button
                    aria-pressed={rule === id}
                    onClick={() => {
                      pick(id);
                    }}
                  >
                    {names[id]}
                  </button>
                </th>
                {r ? (
                  <>
                    <td className={change(r.net)}>
                      <strong>{money(r.net)}</strong>
                    </td>
                    <td>{money(r.gross)}</td>
                    <td>{money(r.fees)}</td>
                    <td>{trips}</td>
                    <td>{r.idle}</td>
                    <td>{r.hits}</td>
                    <td>{r.avgPct.toFixed(5)}%</td>
                    <td>{rejected}</td>
                    <td>{limited}</td>
                    <td>{money(r.stressed)}</td>
                    <td>{money(r.drop)}</td>
                    <td>{r.without === null ? "n/a" : money(r.without)}</td>
                  </>
                ) : (
                  <td className="policy-failed" colSpan={12}>
                    Incomplete. Check the interrupted day.
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </PolicyTable>
      <p className="policy-note">
        No funds counts attempts the cash balance could not cover. At cap counts
        blocks that used all 45 round trips. Cost and best-day checks hold the
        trades fixed. Zero trips means the rule stayed in cash.
      </p>
      <details>
        <summary>When each rule buys and sells</summary>
        <p>
          Dip buys the steepest five-minute decline for five minutes. Bounce
          also needs a decline over 30.02 basis points, an uptick and a close
          below the prior hour’s volume-weighted price.
        </p>
        <p>
          The models choose a stock and a five- or fifteen-minute hold. We
          require a gross forecast over 30.02 basis points, then rank the excess
          in dollars. The two forced tests take the top pick every 40 minutes
          even when it falls short. They show how the forecasts rank trades.
        </p>
        <p>
          Decisions run from 10:35 to 15:34 Eastern. A purchase waits one
          minute. The next decision must follow the sale. A missing fill, a
          trade over $100 or a $25 loss limit breach stops that book.
        </p>
      </details>
    </section>
  );
}

export function Receipts({
  data,
  account,
  rule,
  index,
  select,
}: Setting & { index: number; select: (i: number) => void }) {
  const rows = timeline(data, account, rule);
  const d = rows[index];
  if (!d) return null;
  const before = rows
    .slice(0, index)
    .filter((x) => x.block === d.block)
    .reduce((s, x) => s + (x.net ?? 0), 500);
  const available =
    before - d.orders.reduce((s, x) => s + (x.buy ?? 0) * 1.001, 0);
  const end = d.net === null ? null : before + d.net;
  const usable = account === "immediate" ? end : available;
  return (
    <section className="panel">
      <div className="lab-row">
        <h3>{names[rule]} · Trades</h3>
        <label>
          Session{" "}
          <select
            aria-label="Session"
            value={index}
            onChange={(e) => {
              select(Number(e.currentTarget.value));
            }}
          >
            {rows.map((v, i) => (
              <option key={v.day} value={i}>
                {v.day} · {v.net === null ? "Incomplete" : money(v.net)}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p>
        Block {d.block + 1} · {d.orders.length}{" "}
        {d.orders.length === 1 ? "attempt" : "attempts"} · {d.rejected} blocked
        for cash{d.atLimit ? " · Trade cap reached" : ""}
      </p>
      {end !== null && usable !== null ? (
        <dl className="desk-totals">
          <div>
            <dt>At open</dt>
            <dd>{money(before)}</dd>
          </div>
          <div>
            <dt>Day’s net</dt>
            <dd className={change(end - before)}>{money(end - before)}</dd>
          </div>
          <div>
            <dt>Spendable at close</dt>
            <dd>{money(usable)}</dd>
          </div>
          <div>
            <dt>After settlement</dt>
            <dd>{money(end)}</dd>
          </div>
        </dl>
      ) : (
        <p className="policy-failed">
          The account stopped before this day could be reconciled.
        </p>
      )}
      {d.orders.length ? (
        <PolicyTable name="Timing trades">
          <Labels
            items={[
              "Stock",
              "Buy ET",
              "Sell ET",
              "Forecast",
              "Buy",
              "Sell",
              "Fees",
              "Net",
            ]}
          />
          <tbody>
            {d.orders.map((o) => {
              const t = o.signal.minute + 571;
              return (
                <tr key={o.signal.minute}>
                  <th scope="row">{o.signal.symbol}</th>
                  <td>{clock(t)}</td>
                  <td>{clock(t + o.signal.hold)}</td>
                  <td>{basis(o.signal.prediction)}</td>
                  {o.net !== null && o.buy !== null && o.sell !== null ? (
                    <>
                      <td>{money(o.buy)}</td>
                      <td>{money(o.sell)}</td>
                      <td>{money((o.buy + o.sell) / 1000)}</td>
                      <td className={change(o.net)}>{money(o.net)}</td>
                    </>
                  ) : (
                    <td className="policy-failed" colSpan={4}>
                      {o.status.replaceAll("_", " ")}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </PolicyTable>
      ) : (
        <p>No trades on this date.</p>
      )}
    </section>
  );
}
