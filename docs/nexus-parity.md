# Source and workstation parity

The assembly check validates 167 AlphaForge commits, 115 Signalattice commits,
3,218 Git objects, 140 refs and both imported trees against the
[assembly record](assembly.md). These checks preserve the old source,
tests, locks and evidence. For the current application, check the
[worker build](worker-compatibility.md) and the runtime tests below.

The [workstation extension](operator-workstation.md) adds both leaderboards,
a passive daily control, replay, account monitoring and a terminal drill.
The [return study](return-study.md) separates historical evidence from broker
acceptance. No confirmed broker run or live order authority is implied.

| Source capability | Unified access | Qualification |
| --- | --- | --- |
| Source, dates, benchmark and assets | Nexus configuration and catalog | Worker integration and API and bundle cases in `test_backtest_ui.py` |
| Model choice and dependencies | Catalog of installed models and missing extras | Registry, optional XGBoost and worker preflight checks |
| long_short, long_only_topk, rank_weighted, confidence_weighted | Nexus strategy selector | Catalog, dispatch and real worker tests |
| Baselines, parameters and seed | Nexus configuration | Schema, preflight and worker tests |
| Costs, risk, portfolio limits and regimes | Grouped controls and complete configuration | Schema, preflight and worker evidence |
| Returns, costs, exposures, model metrics and turnover | Nexus charts and tables | Browser checks against the worker and bounded evidence tables |
| IC, rank IC and prediction quantiles | Nexus tables | Worker projection tests |
| Regimes, stress, capacity, holdings and concentration | Nexus tables | Real worker evidence. Capacity is an estimate. |
| Artifact inspection, deflated Sharpe, PBO and fill details | Previous dashboard preserved in source history only | API v1 exposes a subset. See the original reports for fields absent from Nexus. |
| Simulated orders and native execution | AlphaForge CLI and native core | Worker, simulation and core tests |
| Stock selection, news and entry timing | [Policy Lab](policy-lab.md) at #policies | CLI and HTTP replay, fill accounting, forecast checks, browser regressions and after-the-fact ceiling |
| Saved blocks, opening and technical signals | [All test periods](frequency-study.md#open-the-studies) | Validated local archive, individual block decisions and one configured refit |
| Turnover, cash reuse and spectra | [Frequency & FFT](frequency-study.md#does-checking-every-minute-help) | CLI and HTTP replay, matched ledgers, multiple windows, forecast errors, tested exits and broader hindsight limits |
| Concrete Alpaca paper/data lifecycle | Optional root CLI and Nexus Paper operations | Additive fixed-host adapter, focused fixture/worker/HTTP tests; actual broker acceptance remains pending |
| Five-minute return training and preview | CLI study, paper train/preview, and Nexus intraday view | [Historical reference](intraday.md), full-session holdout, numerical cross-check and fixture-only quote inference. No order authority |
| Signalattice liveness, readiness and degraded states | Retained `/console` | 82 console boundary/integration/HTTP tests |
| Run catalog with keyset pagination | Retained `/console/runs` | Same console tests and unchanged route implementation |
| Artifact lineage, integrity and evidence state | Retained `/console/evidence`; Nexus research hashes | Console tests plus browser evidence inspection |
| Promotion comparisons, gates and corrections | Retained `/console/comparison` | Console tests; distinct from Nexus's research pair comparison |
| Proper-score calibration and uncertainty | Retained `/console/calibration` | Console tests; never invented for regression-only Nexus runs |
| Drift, latency and operational telemetry | Retained `/console/operations` | Console tests; not an execution-monitoring claim |
| Governance lane state and chain health | Retained `/console/governance` | Console boundary tests; read-only authority retained |
| Ingestion, forecasting, data contracts and provider interfaces | Signalattice worker CLI and API | Cross-worker research and native tests |

Use [Nexus](nexus.md) for research. The Signalattice console runs separately.
After you [prepare the workers](../README.md#verify-a-checkout), follow
`workers/signalattice/docs/console.md` in that build. Supply a read port
explicitly. Nexus does not mount private stores.

The original AlphaForge dashboard and Python figure exporters remain in
the historical checkout. Existing runs retain their original labels.
A visible model label in a saved report says nothing about whether the
current installation can execute that model.
