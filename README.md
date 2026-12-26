# tailcheck

[![CI](https://github.com/h-a-forster/tailcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/h-a-forster/tailcheck/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Financial risk models forecast how badly a portfolio could lose money on rare, extreme market
days—both the loss threshold that should only be crossed on the worst 1% or 2.5% of days, and the
average loss when a crash actually happens. `tailcheck` is a Python toolkit for **backtesting**
those forecasts: checking whether a risk model's past predictions matched what markets actually
did. This matters because modern banking rules now focus on crash severity (Expected Shortfall)
rather than crash frequency alone, yet the newest statistical tests for it have mostly lived in R
or paid software and were rarely stress-tested side by side on realistic sample sizes. Across more
than 4 million simulated markets and five years of stock and crypto data (2021–2026), `tailcheck`
shows which tests you can trust, which risk models hold up across calm and volatile markets, and
where textbook implementations break down:

- **Most textbook risk tests misfire on normal 1–8 year histories**—raising too many false alarms
  or missing broken models—while simulation-based tests (Acerbi-Szekely) and bootstrapped ES
  regression stay dependable.
- **Simple "look back at the last year" models fail in calm markets** because they stay overly
  cautious long after a past crash, whereas volatility-adaptive models track changing risk across
  equities and crypto.
- **Cross-checking against the reference R packages caught two real upstream bugs**, including a
  derivative error in `esreg` that shifted test p-values by up to 0.76 on real market data and is
  now fixed in `esreg` 0.6.3.

<details>
<summary>Key terms (plain English)</summary>

- **Value-at-Risk (VaR):** The loss cutoff you expect to cross only on the worst fraction of days (for example, the worst 2.5% of trading days, roughly 6 days a year).
- **Expected Shortfall (ES):** The average loss on those worst days once VaR is crossed—measuring *how severe* a crash is, not just how often it happens.
- **Backtest:** A statistical check that compares a risk model's past daily forecasts against the actual market returns that followed.
- **Size & power:** At a 5% threshold, a well-calibrated test should falsely reject a *correct* model about 5% of the time (*size*) while rejecting a *wrong* model as often as possible (*power*).
- **Bootstrap:** Re-running a test many times on resampled copies of the data to get a reliable p-value when large-sample textbook formulas break down.
- **ES regression (ESR):** A regression-based backtest that checks whether realized tail losses match a model's ES forecasts without needing the model's full return distribution.
- **Model Confidence Set (MCS):** A ranking test that narrows competing models down to the shortlist that cannot be statistically distinguished from the best performer.

</details>

---

**Value-at-Risk and Expected Shortfall backtests in Python**, verified against the reference R
packages (`esreg`, `esback`), benchmarked across **4.04 million Monte Carlo replications**, and
applied to a **5-asset, 5-forecaster empirical study** (2021–2026).

Basel FRTB replaced 99% VaR with 97.5% Expected Shortfall as the market-risk standard, yet the
modern ES backtests—Bayer-Dimitriadis ES regression (ESR) and Acerbi-Szekely Z1/Z2—have lived in R
and commercial toolboxes. `tailcheck` implements the full VaR/ES backtesting and forecast-comparison
toolkit from the papers as a typed, MIT-licensed Python package (no GPL dependencies; to our
knowledge, no other Python package implements ESR or Acerbi-Szekely, searched 2026-10-23).

## Key findings in 30 seconds

1. **Most published backtests are miscalibrated at realistic sample sizes ($n \le 2{,}000$).**
   Across 815 cells and 4,036,400 replications (`results/mc-full/`), **Acerbi-Szekely Z2** is the
   only test whose 95% Wilson interval covers 5% in all 45 size cells (4.6–5.4%). Asymptotic strict
   ESR (v1) is oversized below $n = 5{,}000$ (11.7% at $n = 500, \alpha = 1\%$; 6.8–8.6% at
   $n = 500\text{–}2{,}000, \alpha = 2.5\%$; nominal 4.1–4.2% at $n = 5{,}000$), Dynamic Quantile
   stays oversized at $\alpha = 1\%$ across all sample sizes (up to 17.9% at $n = 500$, still
   7.4–7.9% at $n = 5{,}000$), and Christoffersen
   independence flips from undersized (1.2–2.7%) to oversized (6.5–7.1%) at $n = 5{,}000, \alpha = 2.5\%$.
2. **Asymptotic one-sided ESR v3 is severely conservative—the one-sided bootstrap fixes it and
   nearly doubles power.** Under the null, asymptotic v3 rejects 0.0–2.2% at 5% in both `tailcheck`
   and `esback` 0.3.1 (0 of 250 null samples) because the estimated ES-intercept SE correlates at
   $-0.49$ with the estimate, shrinking the $t$-statistic in the rejection tail. At
   $n = 1{,}000, \alpha = 2.5\%$, the one-sided bootstrap (`n_boot > 0`) restores size from
   **1.3% to 4.3%** and lifts power from **37.2% to 64.5%** (`scale-0.85`) and **34.5% to 64.5%**
   (`normal-tails`). *`esr_backtest` omits the two-sided v3 bootstrap (oversized at 8.1% at
   $\alpha = 2.5\%$ and 15.5% at $\alpha = 1\%$ due to a $1/\alpha^3$ misspecification cross-term;
   [REPORT.md](REPORT.md) sections 3.1–3.2).*
3. **Two upstream findings in R `esreg` / `esback`.**
   - `esreg` 0.6.2 returned $-1/z^3$ instead of $-2/z^3$ for `G2''` (type 1), shifting strict-ESR
     p-values by up to **0.25** on fixtures and up to **0.76** (median 0.034) on the study data;
     reported as [esreg#17](https://github.com/BayerSe/esreg/issues/17) and **fixed in `esreg` 0.6.3**.
   - `esback` 0.3.1 strict-ESR p-values change when returns are rescaled (`0.19 -> 0.38 -> 0.00` at
     scales `1`, `1e-2`, `1e-4`; reported as [esreg#21](https://github.com/BayerSe/esreg/issues/21)).
     `tailcheck` is invariant across data units (tested from `1e-11` to `1e7`).
4. **Empirical study (BTC, ETH, S&P 500, Nasdaq, Nikkei 225, 2021–2026).** Historical simulation
   (`hs`) is excluded from the 90% Model Confidence Set in **8 of 10** asset-level cells and drives
   **5 of 6** BH-adjusted strict-ESR rejections (all flagging overly cautious calm-regime forecasts:
   pooled 0.40% at 1% and 1.46% at 2.5%). The four conditional models (`evt-pot`, `fhs`, `gjr-t`,
   `caviar-sav`) each enter the 90% MCS in **9 of 10** cells, though `gjr-t` over-exceeds on
   equities (1.29× average exceedance ratio; flagged in 5/10 cells by Acerbi-Szekely Z2).

![Finite-sample size calibration across 4.04M Monte Carlo replications](docs/figures/mc_size_calibration.png)

![Bootstrap ESR v3 calibration and cross-test power by failure mode](docs/figures/esr_bootstrap_and_power.png)

![Empirical forecaster study: volatility-regime calibration and Model Confidence Sets](docs/figures/study_forecasters.png)

## Backtest & comparison toolkit

| Family | Tests | Inputs required | Practical takeaway (from full MC) |
|---|---|---|---|
| **VaR** | Kupiec POF, Christoffersen independence & CC, Engle-Manganelli DQ, Basel traffic light | `r`, `q` | DQ is strongest against unconditional vol (77.5% power at $n=2{,}000$), but oversized at $\alpha = 1\%$ |
| **ES** | Acerbi-Szekely Z1 & Z2 (simulated null), McNeil-Frey exceedance residuals (bootstrap-$t$) | `r`, `q`, `e`, plus predictive simulator (AS) or `sigma` (MF) | Z2 holds 5% size everywhere & catches scale errors (98.6%); Z1 & MF catch wrong tail shape (99.4–99.7%) |
| **ES regression** | Bayer-Dimitriadis strict (v1), auxiliary (v2), strict-intercept (v3) on joint quantile/ES regression (Dimitriadis-Bayer M-estimator + sandwich covariance) | `r`, `e` (and `q` for v2); no simulator or `sigma` needed | Strict ESR needs $n \approx 5{,}000$ for nominal asymptotic size; for v3 at $n = 1{,}000\text{–}2{,}000, \alpha = 2.5\%$, use one-sided bootstrap |
| **Comparison** | FZ0 loss, Diebold-Mariano (Newey-West, HLN correction), Model Confidence Set (via `arch`) | `r`, `q`, `e` per model | Jointly strictly consistent scoring for `(VaR, ES)` with HAC intervals and MCS ranking |

## Validation & scope caveats

- **Closed-form & published oracles** (`scripts/reference_values.py`): Kupiec non-rejection regions
  (exact integer bounds), Christoffersen worked examples and normal/standardized-$t$ VaR & ES (to
  `1e-9`), Hall-Sheather bandwidths (to `1e-8`), and the BCBS (1996) traffic-light table (`8.11%` …
  `99.99%`, exact to `1e-6`).
- **Against R (`esreg` 0.6.2 / `esback` 0.3.1 / `quantreg` 6.1 via webR)**: quantile regression
  agrees to `1e-14`; our joint-regression loss is never above R's; sandwich covariance agrees to
  `4e-6` (`scl_N`) and `0.4%` (`scl_sp`) at R's coefficients; all 36 `esr_backtest` p-values agree
  within `0.006` once `esreg` 0.6.2's `G2''` bug is emulated (`docs/esreg-covariance.md`). Bootstrap
  ESR is checked against hand-built resamples and distributionally against `esback`'s `B = 499`
  bootstrap fixture.
- **Scope of the ESR v3 bootstrap recommendation**: at $\alpha = 2.5\%$, warp-speed (1,000 null
  reps, 4.3% size) and exact (`B = 99`, 120 reps, 3.3% size) validation covers one-sided
  `pvalue_bootstrap` on `garch-t5` with true forecasts at $n = 1{,}000\text{–}2{,}000$. At
  $\alpha = 1\%$ (`configs/mc_esr_boot_alpha1.toml`, 2,500 warp-speed reps across 8 DGPs), the
  bootstrap fixes strict ESR (v1) oversizing at $n = 1{,}000$ (`garch-t5`: 8.7% to 4.8%), while
  one-sided v3 bootstrap is oversized at $n = 1{,}000$ (8.0–10.3% from the $1/\alpha^3$
  misspecification cross-term) and recovers by $n = 2{,}000$ (3.6%); constant-forecast v3 uses an
  intercept-only quantile equation (`iid-t5` 3.5% bootstrap, `iid-normal` 3.7% asymptotic).
  Estimated forecasts and exact-bootstrap cells at $\alpha = 1\%$ remain unmeasured. Each resample
  costs roughly 0.8–1.6 s at $n = 1{,}400\text{–}2{,}100$ on a single thread
  (`results/retime-full.json`). See [REPORT.md](REPORT.md) sections 3.1–3.2 for the full
  diagnostic analysis.

## Install

Not on PyPI. Install from GitHub with `uv` (or `pip`):

```sh
uv add git+https://github.com/h-a-forster/tailcheck
# or, for the command-line tool only
uv tool install git+https://github.com/h-a-forster/tailcheck
```

Python 3.11+. Runtime dependencies: `numpy`, `scipy`, `pandas`, `arch`, `threadpoolctl`. Optional
`[plot]` extra adds `matplotlib` (for regenerating the figures).

## Quick start

**Conventions:** returns `r`, VaR `q`, and ES `e` are on the return scale, so left-tail forecasts
are negative with `e <= q`, and an exceedance ("hit") is `r <= q`. Backtests accept any scale
(percent, decimals, currency); the forecasters and study assume percent log returns. Every test
returns a `BacktestResult` (`statistic`, `pvalue`, `alternative`, `details`); statistically
undefined inputs (such as McNeil-Frey with fewer than 3 exceedances) return `pvalue = nan` with
`details["reason"]`.

```python
import pandas as pd
from tailcheck.var_tests import kupiec_pof, christoffersen_cc, dynamic_quantile
from tailcheck.es_tests import mcneil_frey
from tailcheck.esr_backtest import esr_backtest
from tailcheck.scoring import fz0_loss

df = pd.read_csv("examples/garch_t5.csv")  # columns r, q, e, sigma; alpha = 2.5%
r, q, e, s = df.r, df.q, df.e, df.sigma

kupiec_pof(r, q, 0.025).pvalue
christoffersen_cc(r, q, 0.025).pvalue
dynamic_quantile(r, q, 0.025, lags=4).pvalue
mcneil_frey(r, q, e, sigma=s, n_boot=2000, seed=1).pvalue
esr_backtest(r, e, 0.025, version=1, seed=1).pvalue  # strict ESR, Wald chi2(2)
esr_backtest(r, e, 0.025, version=3, seed=1).pvalue  # one-sided intercept (asymptotic)
esr_backtest(r, e, 0.025, version=3, n_boot=499, seed=1).details["pvalue_bootstrap"]
fz0_loss(r, q, e, 0.025).mean()
```

From the command line:

```console
$ tailcheck backtest examples/garch_t5.csv --alpha 0.025
n = 1000, alpha = 0.025, hits = 24 (expected 25.0)
test                     statistic     p-value  alternative
kupiec_pof                  0.0416      0.8384  two-sided
christoffersen_ind          1.1817      0.2770  two-sided
christoffersen_cc           1.2232      0.5425  two-sided
dynamic_quantile            2.8109      0.8322  two-sided
mcneil_frey                 2.2968      0.9200  less
esr_v1                      3.0744      0.2150  two-sided
esr_v2                      3.0751      0.2149  two-sided
esr_v3                      1.5024      0.9335  less
traffic light: green (binomial CDF 0.4724)
mean FZ0 loss: 0.8074 [0.6889, 0.9260] (95% NW)
```

Acerbi-Szekely takes the forecast distribution as a simulator callable:

```python
import numpy as np
from tailcheck.dist import draw_std_t
from tailcheck.es_tests import acerbi_szekely_test, location_scale_simulator

sim = location_scale_simulator(np.zeros(len(r)), s, lambda rng, shape: draw_std_t(rng, 5.0, shape))
acerbi_szekely_test(r, q, e, 0.025, sim, statistic="z2", n_sim=5000, seed=1)
```

## Reproducing the study, Monte Carlo, and figures

All derived tables and summaries live under `results/`, and the three figures above are generated
deterministically from them:

```sh
uv run python scripts/make_figures.py                     # rebuild docs/figures/*.png from results/
uv run tailcheck data fetch   --config configs/study.toml # Binance + FRED, cached in data/
uv run tailcheck study run    --config configs/study.toml --workers 4
uv run tailcheck study report --config configs/study.toml # writes results/study-v1/
uv run tailcheck mc run       --config configs/mc_quick.toml --workers 4
uv run tailcheck mc report    --config configs/mc_quick.toml
uv run tailcheck mc boot-run    --config configs/mc_esr_boot.toml --max-minutes 36
uv run tailcheck mc boot-report --config configs/mc_esr_boot.toml
```

Long runs checkpoint atomically per unit under `runs/<name>/units/` and resume cleanly if
interrupted (`runs/<name>/progress.log`). Full-size profiles are much heavier:
`configs/mc_full.toml` took 19.1 CPU-hours (6.4 wall hours on Linux; results in `results/mc-full/`,
[REPORT.md](REPORT.md) section 3.0); `configs/study_full.toml` (daily refits + bootstrap ESR) has
not been run.

## Testing & development

```sh
uv sync --group dev
uv run pytest                 # fast suite (as in CI)
uv run pytest --runslow       # includes all 36 R-fixture ESR checks & bootstrap fixtures
uv run ruff check . && uv run ruff format --check .
```

To regenerate the committed R fixtures under `tests/fixtures/r/` (needs Node 20+; downloads R
packages into webR's in-memory library without installing R locally), see `scripts/r_fixtures/` and
[AGENTS.md](AGENTS.md#how-to-test).

## Documentation

- [REPORT.md](REPORT.md): complete Monte Carlo size/power tables, ESR v3 bootstrap diagnostics, and
  empirical study results with limitations.
- [docs/DESIGN.md](docs/DESIGN.md): statistical formulas, reference values, edge cases, and study
  design.
- [docs/esreg-covariance.md](docs/esreg-covariance.md): sandwich covariance derivation, R comparison,
  and the `esreg#17` `G2''` analysis.
- [docs/upstream.md](docs/upstream.md): upstream issues filed from these findings and their status.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the papers behind the tests you use, in
particular Dimitriadis and Bayer (2019) and Bayer and Dimitriadis (2022) for the ESR backtests.

## Licence

MIT. The R packages `esreg` and `esback` (GPL-3) are not dependencies and no code is taken from
them; they are invoked separately through webR solely to produce numerical reference fixtures.
