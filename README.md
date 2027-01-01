# Signal Foundry

Local-first quantitative research, from data provenance to strategy and risk evidence.

This repository assembles [AlphaForge](https://github.com/srgangaram-swe/AlphaForge)
and [Signalattice](https://github.com/srgangaram-swe/Signalattice) without rewriting
their histories or merging their dependency environments. Both source repositories
remain intact. A typed, loopback-only control plane now runs bounded research jobs
and publishes immutable diagnostic evidence. The Nexus workstation adds a typed,
accessible browser workflow for configuring, comparing and inspecting research.

**Start with [the workstation guide](docs/operator-workstation.md).** You can
train a model, replay fills and inspect both leaderboards without a broker.
Portfolio can read a single explicitly selected Alpaca account. Paper orders
still require a separate qualified campaign. Live routing is disabled and the
authorized capital is zero.

## Backtest and paper results

The weekly rule gained about 1.3% in the last 727 days of the backtest.
A 10.9% gain in 2025 nearly disappeared in 2026. Daily Bitcoin and passive
Bitcoin both lost money over those two periods.

| Historical simulation | 2025 | 2026 to Dec 28 | Worst drawdown, 2023 to Dec 28, 2026 |
| --- | ---: | ---: | ---: |
| Weekly trend | +10.9% | −8.7% | −24.5% |
| Daily Bitcoin trend | −4.7% | −15.4% | −33.9% |
| Hold Bitcoin | −6.3% | −44.1% | −65.4% |
| Cash at zero interest | 0% | 0% | 0% |

These [historical simulations](docs/crypto-study.md) charge 0.40% on each
purchase and sale. The drawdown column uses all 1,458 evaluation days.
The [full comparison](docs/evidence/crypto/results.json) covers six rules,
including the ones that fared worse. We calculated these figures from
[Binance Vision](https://data.binance.vision/) prices. The derived results
are available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and the [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).

A [second comparison](docs/strategy-tools.md) tried eleven more rules.
Switching into Ether raised annual growth from 29.8% to 36.6% in the
same 2023 to 2026 window. At twice the trading cost the order flipped.
Daily Bitcoin earned 21.3% a year and the switching rule earned 18.0%.
None of the three rules chosen in advance passed all the checks.

**Paper trading, January 1, 2027.** There is no completed 42-day forward
comparison to report here. We keep missing observations separate from flat
returns. The [paper evaluation plan](docs/crypto-study.md#how-to-judge-the-next-42-days)
counts days spent in cash and checks costs, missed decisions and open orders.
The [put study](docs/put-selling.md) stays private where the data terms
restrict publication.

A local [status report](docs/crypto-paper.md#what-status-can-tell-you) can
show what the runner recorded, even during settlement. Check the account
separately before relying on a position or order. You can
[check the installed command](docs/crypto-paper.md#before-creating-a-campaign)
without connecting an account.

**Did more complex models pay for themselves?** XGBoost led the long/short
test, but its estimated advantage over Ridge was uncertain. In a separate
four-day test on ten stocks, adding peers to a learned policy earned an
extra \$1.03 before costs. The extra trades cost \$1.33. None of our models
earned 5% in a day. [Explore the comparisons](docs/paired-research.md)
or [check the original results](docs/return-study.md).

**How often did a run reach 2%?** The [workstation](docs/operator-workstation.md#check-each-trading-day)
counts 2% and 5% days separately. It also shows how an intraday result
changes at twice the cost or without the best day. [See a four-day example](docs/return-study.md#how-to-read-the-two-goals).

**Can better timing rescue a losing strategy?** [Policy Lab](docs/policy-lab.md)
holds the stock, quantity and sale time fixed. It compares buying immediately,
waiting two minutes, Q-learning and proximal policy optimization. In the
[synthetic example](docs/evidence/workstation/policy.png), both learned
schedules cut purchase costs. All four schedules still lost money. A separate
hindsight check asks whether the one-share schedule could reach the daily
target with advance knowledge of every sale price.

**Would more trades help?** In a [five-day synthetic example](docs/frequency-study.md),
buying dips every minute gained \$0.24 before charges and lost \$2.59 after
them. The new comparison shows how waiting for cash, changing the decision
interval and adding short-time Fourier features affect the same test.
[Perfect hindsight](docs/frequency-study.md#could-perfect-timing-have-reached-the-goal)
compares the tested five- and fifteen-minute exits with any two observed
opens. You can see whether even perfect foresight could have covered costs
and earned the daily target.
[Open the studies](docs/frequency-study.md#open-the-studies) and check
each fill in Nexus.

## Choose a workspace

| Goal | Start here | What can happen |
| --- | --- | --- |
| Compare XGBoost, neural networks and trading rules | [Recorded results](docs/paired-research.md) | Inspect costs, forecast errors and held-out results from historical runs |
| Compare stock rankings, news and execution | [Policy Lab](docs/policy-lab.md#run-the-example) | Offline bagging, boosting, Q-learning, PPO and a check on the daily goal |
| Compare opening volume, technical indicators and trading frequency | [Morning and timing studies](docs/frequency-study.md#open-the-studies) | Inspect saved blocks, refit a panel and check two cash rules |
| Rehearse a crypto rule | [Crypto paper runner](docs/crypto-paper.md) | Separate Mac CLI. A campaign can submit simulated orders after approval. A drawdown can trigger an exit attempt |
| Follow a simulated put sale to its settlement | [Weekly puts](docs/put-selling.md) | Invented offline example. An optional local book reads public quotes. No account and no orders |
| Practice recovery after a missing receipt | [Paper drill](docs/paper-drill.md) | Two isolated processes replay fills and reconcile cash with a local venue |
| Test a stock with and without peers | [Rolling models](docs/operator-workstation.md#run-rolling-models) | Refit every two trading hours, then inspect support bands, correlations and simulated trades |
| Compare model returns to cash and holding | [Daily and intraday backtests](docs/operator-workstation.md) | Historical simulation and a five-second replay |
| Watch positions and profit or loss | [Account monitor](docs/operator-workstation.md#watch-one-account) | Opt-in, read-only display for one account |
| Practice manual order confirmation | [Order rehearsal](docs/operator-workstation.md#practice-one-order) | A local fictional venue and an audit trail |
| Inspect simulated trades and blocked entries | [Trading desk](docs/trading-desk.md) | Offline history, two fixed rules, separate budgets |
| Train and compare a model on one-minute bars | [Offline study](docs/intraday.md) | Local simulation, no broker access |
| Validate a daily dataset or compare research runs | [Research guide](docs/control-plane.md) | Isolated Signalattice and AlphaForge workers |
| Check the exchange clock and the latest trades and quotes | [Market watch](docs/paper-operations.md#watch-the-market-without-order-permission) | Operator starts each read or 15-minute watch. Requires a disabled paper profile |
| Check a paper account, spread and order size | [Read-only setup](docs/paper-operations.md#setup-and-account-binding) | Explicit broker reads. Submission and cancellation disabled |
| Rehearse a separately qualified strategy | [Paper controls](docs/paper-operations.md#operate-inspect-and-stop) | Journaled, risk-limited paper orders only after all gates pass |

## How the pieces connect

These UML views follow requests from the local workstation to the code that
handles them. A line shows a dependency. Only the browser uses HTTP. Terminal
commands call local services directly.

### Research and evidence

```mermaid
classDiagram
    direction TB
    class ResearchClient {
        +submit()
        +evidence()
        +dailyBoard()
    }
    class Manager {
        +submit()
        +cancel()
    }
    class Runner {
        +validate()
        +run()
    }
    Nexus --> ResearchClient
    ResearchClient --> LocalAPI : same origin
    CLI --> Manager
    LocalAPI --> Manager : daily jobs
    LocalAPI --> DailyBoard : rankings
    DailyBoard --> Store : verified curves
    Manager --> Store : jobs and audit
    Manager --> Runner : bounded workers
    Runner --> Signalattice : validate data
    Runner --> AlphaForge : simulate
```

### Minute training and historical replay

```mermaid
classDiagram
    direction TB
    class LocalAPI {
        +paper_status()
        +compare_models()
        +rolling_models()
        +paper_rehearsal()
    }
    LocalAPI --> StudyService
    CLI --> StudyService
    StudyService --> MinuteWorker : train
    MinuteWorker --> Study
    Study --> LocalCSV : pinned bars
    Study --> Journal : fit and results
    LocalAPI --> CapitalWorker : historical replay
    CLI --> CapitalWorker
    CapitalWorker --> Backtest
    Backtest --> Study : verify frozen fit
    Backtest --> Selection : prior dates
    Backtest --> Rehearsal : entry and exit rules
    Backtest --> SessionReturns : marks and fills
    Rehearsal --> Sizing : limits
    Nexus --> LocalAPI : symbol and artifact
    Nexus --> RecordedResults : frozen aggregates
    Nexus --> SessionCheck : completed days
    SessionCheck --> SessionReturns : net and costs
    StudyService --> RollingWorker : offline profile
    RollingWorker --> Backtest : verify history
    RollingWorker --> AlignedGrid : three price series
    AlignedGrid --> RollingFits : earlier labels
    RollingFits --> TradeLedger : simulated targets
    RollingFits --> SupportBands : calibrated ranges
    TradeLedger --> RollingReport : marks and fills
    SupportBands --> RollingReport
    RollingReport --> LedgerAudit : reconcile balances
```

### Stock selection and entry timing

```mermaid
classDiagram
    direction TB
    class PolicyLab {
        +compare()
    }
    class PolicyReport {
        +verify()
    }
    CLI --> PolicyLab
    LocalAPI --> PolicyLab : empty request
    PolicyLab --> Runner : pinned plan
    Runner --> PolicyWorker : isolated process
    PolicyWorker --> Grid : prior bars and delayed events
    Grid --> StockRanking : settled returns
    Grid --> Timing : past purchase costs
    StockRanking --> Book : one share or cash
    Timing --> Book : delay only
    Book --> PolicyReport : dollar ledger
    PolicyWorker --> OpeningStudy : five completed minutes
    PolicyWorker --> TechnicalStudy : first hour
    OpeningStudy --> PolicyReport : one trip per day
    TechnicalStudy --> PolicyReport : votes and model scores
    PolicyWorker --> Feasibility : after simulation
    Feasibility --> PolicyReport : hindsight bound
    PolicyLab --> PolicyReport : verify on return
```

The historical news reader uses a separate, disabled profile. The
[offline scorer](foundry_build/policy_text.py) needs local model files
and no credentials. Only numerical event records enter the comparison.
The workstation cannot route a stock pick or change the study file.

### Trading frequency and forecasting

```mermaid
sequenceDiagram
    participant N as Nexus
    participant A as Local API
    participant P as PaceLab
    participant W as AlphaForge worker
    participant C as Cash ledgers
    N->>A: Read saved timing blocks
    A->>P: Get validated startup history
    P-->>N: Dated blocks and limits via API
    N->>A: Refit timing block with empty JSON
    A->>P: Claim the shared comparison slot
    P->>W: Send the pinned plan through Runner
    loop Each test session
        W->>W: Fit on 20 earlier days
        W->>W: Rank from trailing prices and spectra
        W->>C: Replay the same picks in both books
        C-->>W: Fills, rejected purchases and balances
        W->>W: Score future returns and hindsight separately
    end
    W-->>P: Report and source identities
    P->>P: Reconcile the books and verify the plan
    P-->>A: Return one block or a failure
    A-->>N: Display the tested dates and outcomes
```

[Opening and first-hour tests](docs/frequency-study.md#two-ways-to-use-the-morning)
extend the stock selection report. The [timing study](docs/frequency-study.md#does-checking-every-minute-help)
uses an independent price-only plan. Select both at startup to inspect them
together. A request can refit its configured block or read a saved archive.
No endpoint accepts a new price file, order or brokerage account in this mode.

### Paper controls and account monitoring

```mermaid
classDiagram
    direction TB
    class Engine {
        +probe()
        +market()
        +preview()
        +preflight()
        +cycle()
        +reconcile()
    }
    CLI --> Binding : hidden account check
    Binding --> PaperService
    LocalAPI --> PaperService : paper mode
    PaperService --> Journal : priority stop
    PaperService --> MinuteWorker : explicit action
    MinuteWorker --> Engine : paper only
    Engine --> Study : frozen fit
    Engine --> Sizing : quote and cash
    Engine --> Qualification
    Qualification --> Runner
    Engine --> Journal : decisions and fills
    Engine --> Alpaca : paper REST
    Engine --> MarketWatch : disabled profile
    MarketWatch --> Alpaca : fixed GETs
    MarketWatch --> Journal : timestamped snapshot
    CLI --> PaperService : saved market status
    LocalAPI --> Monitor : read only
    Monitor --> CapitalWorker : bound account
    CapitalWorker --> Portfolio : FIFO ledger
    CapitalWorker --> LiveReads : live GET
    CapitalWorker --> Alpaca : paper GET
    LiveReads --> LiveKeychain
    Alpaca --> PaperKeychain
```

### Crypto paper campaigns

The Mac CLI has its own ledger and approval. Neither Nexus nor a stock
profile can start it. The [operator guide](docs/crypto-paper.md) covers a
missed decision, late fill and frozen exit.

```mermaid
classDiagram
    direction LR
    CryptoCLI --> Campaign : bind approval to installed code
    CryptoCLI --> Ledger : record holds and inspect status
    CryptoCLI --> CryptoRunner : explicit run
    CryptoRunner --> Host : power and clock
    CryptoRunner --> Feed : closed UTC days
    Feed --> Trend : compute fixed targets
    CryptoRunner --> Ledger : claim before submit
    CryptoRunner --> PaperCrypto : reconcile and dispatch
    PaperCrypto --> Ledger : check holds before sending
    PaperCrypto --> AlpacaPaper : simulated spot orders
    PaperCrypto --> AlpacaData : quotes
```

### Capital review and terminal practice

The manual ticket drill and the offline paper drill use separate simulations.
Neither can submit an order to an account.

```mermaid
classDiagram
    direction TB
    LocalAPI --> CapitalReview : inspect only
    CLI --> CapitalReview
    CapitalReview --> Runner : verify checklist
    CLI --> Drill : fictional account
    PaperDrill --> DrillJournal : private temporary state
    PaperDrill --> Engine : restart and reconcile
    PaperDrill --> LocalVenue : synthetic receipts
    Drill --> Book : journal and stop
    Drill --> SimulatedVenue : local receipt
    Drill --> Ticket : confirm once
    LiveVenue --> Ticket : exact mandate
    LiveVenue --> OrderWire : disabled
    OrderWire --|> LiveReads
```

[LocalAPI](signal_foundry/api.py) is the FastAPI application. A server accepts
one study or paper profile. [MinuteWorker](signal_foundry/trading/entry.py)
keeps the [forecast](signal_foundry/trading/forecast.py) separate from
the two [eligible paper rules](signal_foundry/trading/research.py).
[MarketWatch](signal_foundry/trading/market.py) reads the configured feed
without a model. A saved trade never supplies a missing bid or ask.
The local status command reads the journal without using broker credentials.
[CapitalWorker](signal_foundry/capital/entry.py) handles historical comparison
and account reads. There is no path from a ranking or monitor to the dormant
order transport. [ADR 0006](docs/adr/0006-manual-capital-review.md) explains
the separate approval boundary.

## Repository layout

- `packages/` preserves both original source trees, including the old environments'
  lockfiles, tests and reference figures. Treat those files as historical inputs.
- [Worker recipes](docs/worker-compatibility.md) under `provenance/workers/`
  pin the changes and locks that turn each import into a supported build.
- `foundry_build` checks both histories and prepares a separate local checkout
  per worker in `workers/`. Install and run the workers there.
- `signal_foundry`: versioned contracts, isolated workers, durable jobs and local API.
- `contracts`: generated OpenAPI and TypeScript bindings from one schema.
- `provenance/assembly.json`: frozen source identities, object hashes, namespaced
  ref mappings and the recorded historical-license determination.
- `apps/nexus`: opt-in local React/TypeScript research workstation.

## Verify a checkout

Use a full clone, Python 3.13 and uv. The two workers have separate
environments. Build each one before installing its dependencies. The commands
below target the branch containing these recipes.

```bash
git clone https://github.com/srgangaram-swe/SignalFoundry.git
cd SignalFoundry
git switch dev
uv sync --python 3.13 --locked --extra dev
uv run --locked --extra dev python -m foundry_build.assembly verify
uv run --locked --extra dev python -m foundry_build.workers alphaforge
uv run --locked --extra dev python -m foundry_build.workers signalattice
uv sync --project workers/alphaforge --python 3.13 --locked --extra dev --extra data --compile-bytecode
uv sync --project workers/signalattice --python 3.13 --locked --extra dev --compile-bytecode
uv run signal-foundry serve
```

Open `http://127.0.0.1:8765/api/v1/catalog` to inspect the actual model/strategy
registries. See the [research workflow and launch guide](docs/control-plane.md)
for validated configuration, historical bundles, jobs, cancellation and evidence.
Keep credentials out of the browser. Nexus and the Signalattice console
are the supported graphical interfaces.

For the workstation, install Node 24, run `npm --prefix apps/nexus ci --ignore-scripts`
and `npm --prefix apps/nexus run build`, then launch `uv run signal-foundry serve --nexus`.
Open `http://127.0.0.1:8765/nexus`. See the [Nexus guide and evidence](docs/nexus.md)
and [source capability parity matrix](docs/nexus-parity.md).

The build uses the full local Git history. It checks the source tree and
each recipe before publishing a worker directory. If an existing worker
differs, the build stops and leaves it intact. Use a fresh full clone or
follow the [recovery steps](docs/worker-compatibility.md#recovery).
Keep changes in the root repository. Neither the imported packages nor
the generated workers are authoring directories.

See [assembly architecture and recovery](docs/assembly.md),
[validation evidence](docs/assembly_validation.md), [contribution workflow](CONTRIBUTING.md)
and [security boundaries](SECURITY.md).

![Verified source preservation counts](docs/evidence/assembly/preservation.png)

## Research and engineering evidence

The [private archive](docs/market-archive.md) keeps each market correction
with its receipt time. A [six-candle example](docs/evidence/archive/timeline.png)
shows why an earlier decision can see a different closing price from a
later report. It uses invented data and runs without a provider.

[Rolling research](docs/paired-research.md) compares forecasts on 19 symbols,
shows when an SVM band missed the next move and checks what each strategy
kept after costs. The same study compares six daily learners and two controls
under two portfolio rules. The [minute](docs/evidence/workstation/rolling.json)
and [daily](docs/evidence/workstation/boosted.json) summaries power the
workstation's Recorded results screen.

![Five and thirty minute forecasts versus no change, with a fee sensitivity graph](docs/evidence/workstation/rolling.png)

[Earlier daily model results](docs/evidence/workstation/daily.json) include all 16
model and baseline comparisons. Each schedule uses a passive reference with
matching dates and execution costs. These data end in 2018.

![Daily historical runs versus equal-weight holding, with worst and best sessions](docs/evidence/workstation/daily.png)

[Minute replay results](docs/evidence/workstation/returns.json) include 523
simulated round trips and nine symbols. On the six lower-priced stocks, even
the best daily gain with perfect foresight fell short of $4 for one share.

![Four-session net returns and a free-trading upper bound on each stock](docs/evidence/workstation/returns.png)

The [rule rehearsal](docs/trading-desk.md#what-happened) tested both
rules on each instrument. An independent cash-flow calculation checked
the timestamps, costs and balances of 259 simulated round trips. The
tests share the same four dates. Adding their profits and losses would
misrepresent the exposure of a single account.

![All six runs that traded lost money after costs. Three other instruments exceeded the order cap.](docs/evidence/rehearsal/net-result.png)

The [intraday study and independent numerical check](docs/intraday.md)
use three two-week samples from [FirstRate Data](https://firstratedata.com/free-intraday-data).
The study compares error by day and models the cost of entering every window.
Only derived statistics, input hashes and reproduction instructions are public.

![Ridge had slightly larger pooled errors for each symbol. Entering every window lost money after modeled costs.](docs/evidence/intraday/forecast-errors.png)

The [control-plane report](docs/control-plane-validation.md) distinguishes local
software checks, measured workstation resources, synthetic research and cached
historical-data integration. Candidate and baseline losses remain visible; none
of these demonstrations establishes a profitable strategy.

![Synthetic development diagnostics and baseline uncertainty](docs/evidence/control-plane/research-diagnostics.png)

## Release checks

The [service image and dependency checks](docs/qualification.md) cover
reproducible builds, admission under load, shutdown and security evidence.
The Signalattice aggregate now requires the image job. Its source issue
[Signalattice #67](https://github.com/srgangaram-swe/Signalattice/issues/67)
remains separate. Unresolved audit findings block promotion.
