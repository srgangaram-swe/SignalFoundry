import { useEffect, useState } from "react";
import type { PaperStatus } from "./api";
import { dollars, stamp } from "./IntradayView";

type Snapshot = NonNullable<NonNullable<PaperStatus["desk"]>["check"]>;
const reasons = {
  notional_limit: "Size, exposure or available cash exceeds a limit.",
  price_tick: "The price cannot be expressed in supported ticks.",
  order_limit: "Insufficient order slots after reserving exits.",
};

function QuoteCheck({ check }: { check: Snapshot }) {
  const [expired, setExpired] = useState(
    () =>
      Date.parse(check.expires) <= Date.now() ||
      Date.parse(check.checked_at) > Date.now(),
  );
  useEffect(() => {
    const timer = window.setTimeout(
      () => {
        setExpired(true);
      },
      Math.min(15_000, Math.max(0, Date.parse(check.expires) - Date.now())),
    );
    return () => {
      window.clearTimeout(timer);
    };
  }, [check.expires]);
  return (
    <section aria-label="Last read-only check">
      <p role="status">
        {check.symbol} ·{" "}
        {expired ? "Snapshot expired" : "Read-only observation"} ·{" "}
        {stamp(check.checked_at)}
      </p>
      <dl className="desk-totals">
        <div>
          <dt>Rule action</dt>
          <dd>{check.action.toUpperCase()}</dd>
        </div>
        <div>
          <dt>Held → target</dt>
          <dd>
            {check.held_shares} → {check.target_shares}
          </dd>
        </div>
        <div>
          <dt>Estimated order</dt>
          <dd>{dollars(check.estimated_value)}</dd>
        </div>
        <div>
          <dt>Spread vs. bid</dt>
          <dd>{check.spread_bps.toFixed(2)} bp</dd>
        </div>
      </dl>
      <p>
        Window ended {stamp(check.feature_end)}. Quote at{" "}
        {stamp(check.quote_at)}. Expires {stamp(check.expires)}.
      </p>
      {check.size_block && <p className="error">{reasons[check.size_block]}</p>}
      {check.open_orders > 0 && (
        <p className="error">
          Reconcile {check.open_orders} open paper orders before another
          decision.
        </p>
      )}
      {check.exit_window && <p>The closing buffer requires a flat target.</p>}
      <p>
        Account and market snapshot only. A decision checks the account,
        qualification, risk limits and current prices again.
      </p>
    </section>
  );
}

export function PaperChecks({
  status,
  selected,
  failed,
}: {
  status: PaperStatus;
  selected: string;
  failed: boolean;
}) {
  const desk = status.desk;
  if (!desk) return null;
  return (
    <section aria-label="Paper risk and order status">
      <p>
        {desk.rule === "momentum" ? "Momentum" : "Mean reversion"} · Target{" "}
        {desk.quantity} {Number(desk.quantity) === 1 ? "share" : "shares"} ·{" "}
        {status.orders} of {desk.max_orders} order slots used · Spread cap vs.
        bid {desk.max_spread_bps} bp · Quote age limit {desk.quote_age_seconds}s
      </p>
      <p>
        {!desk.account_bound
          ? "Unbound account. Use the Terminal binding check to verify your paper account number."
          : desk.dossier_present
            ? "Dossier on disk. Its presence alone grants no authority."
            : "Account digest configured. Qualification evidence is missing."}
      </p>
      {desk.check?.symbol === selected && !failed && (
        <QuoteCheck key={desk.check.checked_at} check={desk.check} />
      )}
      {desk.recent.length > 0 && (
        <div
          className="table-scroll session-results"
          tabIndex={0}
          role="region"
          aria-label="Recent paper intents"
        >
          <table>
            <caption>
              Latest {desk.recent.length} paper intents · newest first
            </caption>
            <thead>
              <tr>
                {[
                  "Symbol",
                  "Side",
                  "Quantity",
                  "Limit",
                  "State",
                  "Filled",
                  "Average",
                ].map((k) => (
                  <th scope="col" key={k}>
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {desk.recent.map((order, i) => (
                <tr key={i}>
                  <th scope="row">{order.symbol}</th>
                  <td>{order.side}</td>
                  <td>{order.quantity}</td>
                  <td>{order.limit_price}</td>
                  <td>{order.state}</td>
                  <td>{order.filled ?? "Unknown"}</td>
                  <td>{order.average_price ?? "Unavailable"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function setupStep(status: PaperStatus) {
  if (status.environment === "offline-study")
    return "This study runs offline. Open a separate read-only paper profile to check a broker account.";
  if (!status.configured)
    return "Start the server with a disabled paper profile. No broker account is configured here.";
  if (status.stopped)
    return "This session has stopped. Check any outstanding orders with the broker and reconcile them in the original journal.";
  if (status.enabled)
    return "This profile allows qualified paper decisions. Use a separate disabled profile for account setup. Keep the original journal for reconciliation.";
  if (status.state === "uninitialized")
    return "In Paper controls, freeze the disabled configuration before checking the connection.";
  if (!status.desk)
    return "Account checks are unavailable. Check the original configuration and journal before continuing.";
  if (!status.desk.account_bound)
    return "This profile has no account binding. Check the connection, then verify your paper account number in Terminal.";
  const connection = status.workbench?.connection;
  if (!connection)
    return "Select Check paper connection to verify the account and exchange clock.";
  if (!connection.account_matches || connection.restricted)
    return "The last check found a restriction or an account mismatch. Verify the dedicated account before continuing.";
  return "The account matched on the last check. Use Check rule and limits during an open session after a complete window of minute bars.";
}

export function PaperSetup({ status }: { status: PaperStatus }) {
  return (
    <>
      <section aria-label="Current setup" className="setup-step">
        <strong>Next step</strong>
        <p>{setupStep(status)}</p>
      </section>
      <div className="readiness">
        <section className="panel">
          <p className="eyebrow">01 / Connection</p>
          <h2>Connect a dedicated paper account</h2>
          <ol>
            <li>
              In macOS Keychain Access, save the paper credentials under{" "}
              <code>com.signal-foundry.alpaca-paper</code>. Name the items{" "}
              <code>api-key-id</code> and <code>api-secret-key</code>.
            </li>
            <li>
              Start the paper profile with submission disabled. Freeze its
              configuration, then select <strong>Check paper connection</strong>
              .
            </li>
            <li>
              Run <code>paper bind</code> in Terminal and enter the paper
              account number shown on the Alpaca paper dashboard. The check
              writes a separate disabled profile. Use a fresh journal with that
              profile.
            </li>
          </ol>
          <p>
            Keep keys out of the browser, terminal commands and project files.
          </p>
        </section>
        <section className="panel">
          <p className="eyebrow">02 / Admission</p>
          <h2>What still blocks an order?</h2>
          <ol>
            <li>
              Verify the account has no restrictions, positions or working
              orders before starting a new campaign.
            </li>
            <li>
              During market hours, use <strong>Check rule and limits</strong>{" "}
              after a complete minute window. Check the spread, the target and
              the cost of one order.
            </li>
            <li>
              Verify data rights, independent strategy evidence and service
              checks. A successful simulation or quote check cannot authorize
              submission.
            </li>
          </ol>
          <p>
            Live routing is unavailable. The setup guide is in{" "}
            <code>docs/paper-operations.md</code>.
          </p>
        </section>
      </div>
    </>
  );
}
