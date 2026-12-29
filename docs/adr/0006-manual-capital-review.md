# ADR 0006. Keep live Alpaca access separate and confirm each order

The owner selected separate Alpaca access and manual confirmation per order on December 28, 2026. This decision accepts the design in [#25](https://github.com/srgangaram-swe/SignalFoundry/issues/25). It grants no deployment or capital authority. The [paper decision](0003-bounded-paper-operations.md) still governs the entire paper path. Its endpoint, keys and admission rules stay separate.

## Why this boundary exists

A successful paper run cannot tell us whether we have permission to trade an account. A broker acknowledgment cannot tell us whether a disconnected client has an open order. The desk must answer both questions before anyone risks money. A confirmation such as "yes" could refer to an earlier quote or a different ticket.

## Decision

Use three separate paths.

1. A local report shows all seventeen requirements in the preserved AlphaForge checklist. Missing and expired evidence stays visible. A report has no order authority. No web request can name an account, grant a review or supply an order.
2. An explicit Terminal inspection may read a live Alpaca account using a dedicated Keychain service, a fixed host and a fresh, independently entered account number. It cannot submit or cancel. Neither starting the workstation nor running a drill opens this connection.
3. A separately bounded adapter prepares one regular-hours, whole-share DAY limit ticket at a time. Bind the account, strategy, evidence, capital mandate and exact order to a short-lived challenge. Confirm each ticket on the local terminal. Recheck the price, account, authorization, stop and time before transmission. Persist the intent before the only possible dispatch. A lost acknowledgment requires lookup and reconciliation. A stop blocks new submissions and cannot recall an order.

The distribution contains no live grant issuer. The executable exercise uses a synthetic account with its own journal and transport. It cannot switch to a live host. In the released interface the capital ceiling is zero. Future activation requires a separately reviewed release after [#7](https://github.com/srgangaram-swe/SignalFoundry/issues/7) through [#12](https://github.com/srgangaram-swe/SignalFoundry/issues/12), independent review and a new, dated owner authorization for the exact checklist, account, strategy, campaign, cap and validity window. Supplying credentials, a file or a passing checklist never activates routing.

## Alternatives and tradeoffs

A switch on the existing paper transport would let a typo change the destination of a paper order. Session-wide approval would let a second order proceed without fresh consent. Both violate the chosen scope. A manual ticket will sometimes expire while the operator is reading it. Discard it and check a new quote. The inability to chase fills is intentional.

An approved human review cannot be inferred from data. Attestations, market-data entitlements, account-specific restrictions, taxes, custody, changes in broker rules and employee trading policies need independent confirmation. A simulation cannot prove the broker will fill, reject, cancel or report the order on time.

## Broker contract and evidence

The [authentication guide](https://docs.alpaca.markets/us/docs/authentication)
separates the account hosts and credentials. The [orders guide](https://docs.alpaca.markets/us/docs/orders-at-alpaca)
and [client-order lookup](https://docs.alpaca.markets/us/reference/getorderbyclientorderid)
define order identity and lifecycle. The [activities API](https://docs.alpaca.markets/us/reference/getaccountactivities-2)
supplies individual executions. The [latest quotes reference](https://docs.alpaca.markets/us/reference/stocklatestquotes-1)
defines the requested feed. A missing entitlement fails the check. Verify
these contracts again before any separate broker acceptance.

The reader can also serve an explicitly selected [account monitor](../operator-workstation.md#watch-one-account).
The terminal binds its identity before the first poll. Monitoring cannot
invoke the dormant order adapter. The drill supports lost acknowledgments,
rejections, partial fills and outages without a network connection.

Broker, account and settlement requirements can change. Check the account
agreement, the broker's [intraday margin guidance](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule)
and the [SEC description of T+1](https://www.investor.gov/introduction-investing/investing-basics/glossary/settling-securities-transactions-t1)
during independent review. An account status field alone cannot establish
that the proposed activity is permitted.

## Recovery

If any real request is uncertain, stop, check the dedicated account directly at the broker, reconcile using the original build and preserve the journal. Canceling an outstanding order and closing an existing position are separate decisions. Never reset state to remove an adverse event. Restore the previous application and matching state together. No migration of a paper journal into a live store is permitted.
