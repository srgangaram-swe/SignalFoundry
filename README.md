# Signal Foundry

Local-first quantitative research, from data provenance to strategy and risk evidence.

This repository assembles [AlphaForge](https://github.com/srgangaram-swe/AlphaForge)
and [Signalattice](https://github.com/srgangaram-swe/Signalattice) without rewriting
their histories or merging their dependency environments. Both source repositories
remain intact. A typed, loopback-only control plane now runs bounded research jobs
and publishes immutable diagnostic evidence. The Nexus workstation adds a typed,
accessible browser workflow for configuring, comparing and inspecting research.

**Historical research and gated Alpaca paper operations.** Live capital
remains `NOT_READY`. No account is needed to [open the trading desk](docs/trading-desk.md).
It shows simulated entries and exits, costs, and the risk checks that kept
some signals in cash. On four December test dates, both rules lost money
after modeled costs on all three stocks they could buy. The other three
instruments exceeded the $100 order limit. No orders went to a broker.

## Choose a workspace

| Goal | Start here | What can happen |
| --- | --- | --- |
| Inspect simulated trades and blocked entries | [Trading desk](docs/trading-desk.md) | Offline history, two fixed rules, separate budgets |
| Train and compare a model on one-minute bars | [Offline study](docs/intraday.md) | Local simulation, no broker access |
| Validate a daily dataset or compare research runs | [Research guide](docs/control-plane.md) | Isolated Signalattice and AlphaForge workers |
| Check a paper account, spread and order size | [Read-only setup](docs/paper-operations.md#setup-and-account-binding) | Explicit broker reads. Submission and cancellation disabled |
| Rehearse a separately qualified strategy | [Paper controls](docs/paper-operations.md#operate-inspect-and-stop) | Journaled, risk-limited paper orders only after all gates pass |

## How the pieces connect

The UML diagram shows which code owns each decision. The CLI calls the same
services directly. Only the local HTTP path goes through Nexus.

```mermaid
classDiagram
    direction TB
    class ResearchClient {
        +submit()
        +evidence()
        +paperStatus()
        +rehearsal()
        +paperAction()
    }
    class LocalAPI {
        +catalog()
        +paper_status()
        +paper_rehearsal()
        +paper_action()
        +paper_stop()
    }
    class Manager {
        +submit()
        +cancel()
    }
    class Runner {
        +validate()
        +run()
        +call()
    }
    class StudyService {
        +status()
        +action()
    }
    class PaperService {
        +status()
        +action()
    }
    class Engine {
        +probe()
        +acquire()
        +preview()
        +preflight()
        +cycle()
        +reconcile()
    }
    Nexus --> ResearchClient : typed requests
    ResearchClient --> LocalAPI : same-origin JSON
    CLI --> Manager
    CLI --> Runner : validate
    CLI --> StudyService
    CLI --> PaperService
    CLI --> Binding : hidden account check
    Binding --> PaperService : verify by read
    CLI --> Study : saved rehearsal
    LocalAPI --> Manager : daily jobs
    LocalAPI --> StudyService : offline mode
    LocalAPI --> Study : saved rehearsal
    LocalAPI --> PaperService : paper mode
    Manager --> Store : jobs and audit
    Manager --> Runner : bounded workers
    Runner --> Signalattice : verify datasets
    Runner --> AlphaForge : simulate or qualify
    StudyService --> MinuteWorker : train only
    PaperService --> MinuteWorker : explicit action
    PaperService --> Journal : priority stop
    MinuteWorker --> Study : train and replay
    Study --> LocalCSV : pinned files
    Study --> Rehearsal : historical rules
    Rehearsal --> Sizing : simulated limits
    Rehearsal --> Rule : long or flat
    Study --> Journal : model and evidence
    MinuteWorker --> Engine : paper only
    Engine --> Study : read frozen fit
    Engine --> Rule : same signal
    Engine --> Sizing : quote and cash
    Engine --> Qualification : check dossier
    Qualification --> Runner : verify rubric
    Engine --> Journal : decisions and fills
    Engine --> Alpaca : data and paper REST
    Alpaca --> Keychain : paper credentials
```

`LocalAPI` is the FastAPI application. `MinuteWorker` is the isolated
[entry point](signal_foundry/trading/entry.py). Each server accepts at most
one intraday mode. The offline worker has no order command. In paper mode the
[forecast](signal_foundry/trading/forecast.py) and the two [eligible rules](signal_foundry/trading/research.py)
have different roles. A forecast never becomes an order or a qualification.

## Repository layout

- `packages/alphaforge`: unchanged research, strategy, portfolio, risk and execution
  simulation package, with its original tests, C++ core, dashboards and evidence.
- `packages/signalattice`: unchanged data, provenance, forecasting and read-only
  observability package, including its existing web console.
- `foundry_build`: offline history verification and package-context adapters.
- `signal_foundry`: versioned contracts, isolated workers, durable jobs and local API.
- `contracts`: generated OpenAPI and TypeScript bindings from one schema.
- `provenance/assembly.json`: frozen source identities, object hashes, namespaced
  ref mappings and the recorded historical-license determination.
- `apps/nexus`: opt-in local React/TypeScript research workstation.

## Verify a checkout

Use a full clone, Python 3.13 and the committed uv resolution. Source environments
remain separate: AlphaForge and Signalattice currently lock different pandas and
other integration dependencies.

```bash
git clone https://github.com/srgangaram-swe/SignalFoundry.git
cd SignalFoundry
git switch dev
uv sync --locked --extra dev
uv sync --project packages/alphaforge --locked --extra dev --extra data
uv sync --project packages/signalattice --locked --extra dev
uv run python -m foundry_build.assembly verify
uv run python -m foundry_build.context alphaforge
uv run python -m foundry_build.context signalattice
uv run signal-foundry serve
```

Open `http://127.0.0.1:8765/api/v1/catalog` to inspect the actual model/strategy
registries. See the [research workflow and launch guide](docs/control-plane.md)
for validated configuration, historical bundles, jobs, cancellation and evidence.
No credentials belong in the browser. Original dashboards remain available.

For the workstation, install Node 24, run `npm --prefix apps/nexus ci --ignore-scripts`
and `npm --prefix apps/nexus run build`, then launch `uv run signal-foundry serve --nexus`.
Open `http://127.0.0.1:8765/nexus`. See the [Nexus guide and evidence](docs/nexus.md)
and [source capability parity matrix](docs/nexus-parity.md).

The context commands generate ignored package-local `.git` pointers backed by
independent object copies inside the unified `.git` directory. They do not clone
source worktrees or fetch credentials/network data. They allow original tools to
resolve original root-relative source paths and tags while operating **inside the
prefixed package directories**. Do not commit from these compatibility contexts;
make reviewed changes on a work branch at the unified repository root.

See [assembly architecture and recovery](docs/assembly.md),
[validation evidence](docs/assembly_validation.md), [contribution workflow](CONTRIBUTING.md)
and [security boundaries](SECURITY.md).

![Verified source preservation counts](docs/evidence/assembly/preservation.png)

## Research and engineering evidence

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
