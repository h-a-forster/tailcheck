# tailcheck v0.1 report: validation and forecaster study

Generated 2026-10-23 and 2026-10-24 from the committed files under `results/`; section 3.1
dates from 2026-10-24 (its T* paragraph from 2026-11-13) and the units note in section 2.2
from 2026-11-06; the full-profile Monte Carlo (section 3.0) was run 2026-11-13 and added
2026-11-21; the misspecification block-Schur decomposition, constant-forecast v3 support,
and alpha = 1% bootstrap study (section 3.2) were added 2026-12-18. Every number below
comes from those files; the commands that rebuild them are at the end.

**Summary.**

- The ES regression backtests reproduce the R reference implementation (`esback` 0.3.1) to
  within 0.006 in p-value once one bug in `esreg` 0.6.2 is reproduced. That bug (a wrong
  second derivative, `-1/z^3` instead of `-2/z^3`; reported as esreg#17 and fixed in esreg
  0.6.3) changes strict-ESR
  p-values materially: by up to 0.25 on the reference fixtures and by up to 0.76 (median
  0.03) across the 50 study cells. tailcheck uses the correct formula.
- Monte Carlo (231 cells, 296,280 replications). Acerbi-Szekely Z2 has a Wilson interval
  covering 5% in all 12 size cells, Z1 in 10 of 12 (4.0% and 6.1% in the other two, both at
  alpha = 1%; about 0.6 such cells per test are expected by chance). Kupiec is oversized at
  n = 250 (8.6% and 10.1% at alpha = 1%, 7.3% at 2.5%; binomial discreteness); at
  alpha = 1% two larger-n `iid-t5` cells also miss 5% narrowly (6.1% at n = 1000, 3.8% at
  n = 2000), and its other 6 cells cover 5%. The dynamic quantile test is oversized at
  1% (9-11%) and at 2.5% for n <= 1000 (6-8%), Christoffersen independence is undersized everywhere (0.8-2.5%), and
  McNeil-Frey is below 5% in every size cell (1.2-4.3%), clearly so at n = 250 and at
  n = 1000, alpha = 1% (1.2-2.9%). The strict ESR test rejects 5.5-8% of 200 null
  replications per cell (every Wilson interval reaches 5%); the one-sided ESR v3 test is
  conservative (0-1%) because the standard error of the ES intercept is negatively
  correlated with the estimate (about -0.5): it is largest exactly when the estimate is
  negative, the direction that would reject; the intercept's bias is negligible (section 3). `esback`'s asymptotic v3 rejects 0
  of 250 null samples too. In the one DGP measured (`garch-t5`, true forecasts, alpha = 2.5%,
  n = 1000 and 2000) the bootstrap restores the size of the one-sided v3 test (4.3% in 1,000
  null replications, interval 2.2-6.1%) and nearly doubles its power at n = 1000 (0.65
  against 0.35-0.37). Its two-sided p-value is oversized there (8.1%, interval 5.8-10.9%)
  because a 1/alpha^3 misspecification cross-term (`-2 A C_12^{mis,xi}`) and Schur-complement
  instability inflate the default standard error on resamples; accordingly, `esr_backtest`
  omits the two-sided v3 bootstrap (sections 3.1-3.2). At alpha = 1% (2,500 warp-speed
  replications across 8 DGPs; section 3.2), the bootstrap fixes strict ESR oversizing at
  n = 1000 (`garch-t5`: 8.7% to 4.8%), while one-sided v3 bootstrap is oversized at n = 1000
  (8.0-10.3%) from the same 1/alpha^3 amplification and recovers to nominal by n = 2000 (3.6%);
  estimated forecasts and exact-bootstrap cells at alpha = 1% remain unmeasured. The strict ESR
  test is mildly oversized at n = 1000, alpha = 2.5% asymptotically (7.3%) and 6.2% with the
  bootstrap (section 3.1).
- **Full-profile Monte Carlo** (815 cells, 4,036,400 replications, 1,000 null replications per
  ESR cell; section 3.0) supersedes the quick run's ESR size statements. The asymptotic strict
  ESR test is oversized for n <= 2000: 11.7% [9.9, 13.8] at n = 500, alpha = 1%; 8.6% at
  n = 500, 2.5%; 6.8-8.2% at n = 1000-2000 (6 of 8 intervals exclude 5%). Only at n = 5000 is it
  near nominal (4.1-4.2%, intervals cover 5%). The quick run could not tell this apart from 5%.
  ESR v3 is conservative in all 8 cells (0-2.2%), moving towards 5% only slowly with n.
  The other tests keep the quick run's pattern; DQ stays oversized at alpha = 1% even at
  n = 5000 (7.4-7.9%). Christoffersen independence is undersized everywhere only at alpha = 1%;
  at 2.5% it is undersized up to n = 2000 but oversized at n = 5000 (6.5-7.1%, all three
  intervals exclude 5%), and at 5% it is oversized in some cells (up to 8.6%).
- In the study (5 assets x 5 forecasters x 2 levels, out of sample 2021-01 to 2026-09), 11 of
  50 strict ESR tests reject at 5% before adjustment, 6 after Benjamini-Hochberg and 4 after
  Holm. All 6 BH rejections come with exceedance rates below the nominal level and one-sided
  intercept-test p-values of 0.94 or more: they flag ES forecasts that are too conservative,
  not too aggressive. Five of the six are historical simulation.
- Historical simulation is excluded from the 90% model confidence set in 8 of 10
  asset-level cells. The other four forecasters cannot be separated on FZ0 loss in most
  cells (each is in the 90% set in 9 of 10).

## 1. What was run

| Item | Value |
|---|---|
| Code | commit `d6a4d86` for both the study and the Monte Carlo (regenerated after the pre-release audit fixes; see the note below) |
| Software | Python 3.13.1, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, arch 8.0.0; Windows 11, CPU only, 4 worker processes |
| Study config | `configs/study.toml` (hash `b5e6bab664e5e3e2`), seed 20261023 |
| Monte Carlo config | `configs/mc_quick.toml`, seed 20261023 |
| Later code | The 2026-11-06 fixes do not change results on percent data: 10 ESR p-values on 5 study cells, rerun, match `backtests.csv` to all six stored digits |
| R references | `esreg` 0.6.2, `esback` 0.3.1, `quantreg` 6.1 on R 4.6.0 (webR 0.6.0) |

**Earlier versions of these results.** The first published numbers came from commit
`c08d4f3` (study) and `d097f0f` (Monte Carlo). Commit `d097f0f` did not only speed up the
Sheather-Jones bandwidth: it also wrote the FZ0 estimator objective out explicitly. That is
the same loss, but it changes Nelder-Mead paths, and the location-scale covariance step is
numerically sensitive, so the old study ESR p-values were not exactly reproducible at later
commits. The regenerated study differs from the `c08d4f3` run only in the ESR p-values: the
largest change is NASDAQCOM `hs` at 1% (strict ESR p 5.8e-5 -> 3.7e-5, 35%), then SP500 `hs`
at 1% (0.0010 -> 0.0007, 29%) and NIKKEI225 `hs` at 1% (0.526 -> 0.508, 3.5%); every other
cell moved by less than 0.3% (strict ESR; up to 22% for one auxiliary-ESR p-value), and no
rejection count changes. The regenerated Monte Carlo reproduces every
ESR rate exactly; the Acerbi-Szekely rates change by up to 3 percentage points because the
null sample is now drawn per chunk (section 3), and the renamed `unconditional` power DGP
has new seeds.

**Data** (`results/study-v1/data_manifest.json` holds the SHA-256 of each processed return
series). Daily percent log returns: BTCUSDT and ETHUSDT from Binance spot daily klines (UTC
close; every monthly file verified against its published SHA-256), SP500, NASDAQCOM and
NIKKEI225 from FRED (trading days only, so returns span weekends and holidays). Snapshot end
2026-09-30.

**Design.** Rolling window of 1,000 observations, parameters refit every 21 observations and
filters updated daily, out-of-sample period 2021-01-01 to 2026-09-30: 2,099 days per crypto
asset, 1,442 for SP500 and NASDAQCOM, 1,403 for NIKKEI225. Levels alpha = 1% and 2.5%.
Forecasters: historical simulation (`hs`); GJR-GARCH(1,1) with Student-t innovations
(`gjr-t`); filtered historical simulation on a Gaussian-QMLE GJR fit (`fhs`); EVT-POT on the
same fit, with a GPD on the worst 10% of standardized residuals (`evt-pot`); and CAViaR-SAV
with ES as a constant multiple of VaR (`caviar-sav`). Acerbi-Szekely uses 2,000 predictive
draws per day; it is not available for CAViaR, which has no predictive distribution.

**Compute.** 4.4 minutes of wall time: 6.6 CPU-minutes of forecasting (CAViaR 5.4 of
them), 8.3 of backtests and 1.0 of model confidence sets, 15.9 CPU-minutes in total against a
plan of 45. No unit failed and no strict ESR test was undefined. The first run took 16
minutes and 57 CPU-minutes because every worker process still ran a 16-thread OpenBLAS pool
(4 workers on a shared CPU); fixing the per-worker thread limit roughly tripled throughput.

## 2. Validation of the implementation

### 2.1 Closed-form and published reference values

All pass in `uv run pytest` (values in `docs/DESIGN.md` section 4): Kupiec 5%
non-rejection regions for 9 (alpha, T) pairs; both Christoffersen worked examples (to 1e-9);
the BCBS (1996) cumulative probabilities and zones for 0-10 exceptions; standardized-t and
normal VaR/ES (to 1e-9, also checked by numerical integration); Hall-Sheather bandwidths;
the dynamic quantile statistic against an OLS fit; the intercept-only covariance identity of
Dimitriadis and Bayer (2019, Remark 2.10) to 1e-8; the Acerbi-Szekely Z2 null 5% quantile
(-0.70 for T = 250, alpha = 2.5%); consistency of the joint regression on DGP-(2) of DB 2019
at n = 20,000 (within 4 standard errors); recovery of a t4 tail by EVT-POT; and recovery of
simulated CAViaR-SAV parameters. Each forecaster passes a no-look-ahead test (forecasts up to
day t are unchanged when data from day t on are perturbed).

### 2.2 Against the R packages

Fixtures from `esreg`, `esback` and `quantreg`, generated with
`scripts/r_fixtures/fixtures.R` and committed as JSON
(`tests/fixtures/r/outputs/r_reference.json`):

| Check | Result |
|---|---|
| `quantreg::rq` at 4 levels | agree to 1e-14 |
| `esreg` fits, (G1, G2) in {(2,1), (1,2), (2,3)} | our loss at or below R's in all three; coefficients within 0.05 standard errors |
| `vcovA`, nid/scl_N, at R's coefficients | 4e-6 relative with misspec = FALSE; with misspec = TRUE only after reproducing esreg's G2'' |
| `vcovA`, nid/scl_sp | 0.4% relative (same proviso) |
| `bw.SJ` on 3 samples | within 0.5% |
| `esr_backtest`: 3 forecast sets x 2 levels x 3 versions x 2 covariance options | all 36 p-values within 0.006 with esreg's G2'' reproduced |
| `esr_backtest` bootstrap, B = 499 (`r_esr_bootstrap.json`; v3 and v1 on scale-0.85, v3 on the correct set) | all p-values within 0.1, the Monte Carlo tolerance (different random streams); esback's are 0, 0.008 and 0.042 on the misspecified set |
| `er_backtest` (B = 20,000) | one-sided p-values within 0.06 (the bootstrap is centred differently) |
| iid sparsity | about 22% different from esreg's; ours is unbiased in simulation; not used by the backtests |

**The esreg bug (fixed in esreg 0.6.3, [esreg#17](https://github.com/BayerSe/esreg/issues/17)).** `esreg:::G2_prime_prime(-2, 1)` returns 0.125; calculus and a
finite difference of esreg's own `G2_prime_fun` both give 0.25 (repro:
`scripts/r_fixtures/g2pp_repro.R`). The term only enters the misspecification-robust
covariance that `esback` uses by default. We ruled out an error on our side: every other
covariance term matches R to 4e-6, and switching only this term reproduces R in all cases.
On the study data the strict-ESR p-values with and without the correction differ by a
median of 0.034 and at most 0.76 (`results/study-v1/backtests.csv`, columns `esr_v1_p` and
`esr_v1_esback_p`); 6 cells are BH-significant with the correct formula and 4 with esreg's.
Details: `docs/esreg-covariance.md`.

**Units.** The strict ESR statistic should not change when `r`, `q` and `e` are rescaled.
tailcheck's now does not (tested from 1e-11 to 1e7 times the example data; at commit
`b6b715c`, 1e-3 gave p = 0.003 instead of 0.215). `esback` 0.3.1 changes: 0.19, 0.38, 0.95, 1.00 and
0.00 at scales 1, 0.01, 0.002, 0.001 and 0.0001 (`scripts/r_fixtures/scale_repro.R`). All
fixtures and all results in this report are in percent, where the comparison above holds.

## 3. Monte Carlo size and power

Configuration `configs/mc_quick.toml` (hash `c7b1a7514ee396dd`, seed 20261023); full
table with Wilson 95% intervals in `results/mc-quick/size_power.md`, raw rates in
`size_power.csv`. Run time 11.6 minutes of wall time, 45.4 CPU-minutes (ESR 41, everything
else 4.4; the first run, with oversubscribed BLAS threads, took 22.5 and 87.5) against a
calibrated projection of 124 (`results/mc-quick/calibration.json`). No unit failed. Size and power are rejection rates at the 5% level; a test that is undefined
in a replication (for example no exceedances) counts as a non-rejection, and the number of
such replications is reported.

**DGPs** (DESIGN section 6). Size: returns from a GARCH(1,1) with standardized t5
innovations (`garch-t5`) or iid t5 (`iid-t5`), with the true VaR/ES as forecasts. Power: the
true forecasts scaled by 0.85 (`scale-0.85`, risk understated); normal-quantile forecasts
for t5 data with the right volatility (`normal-tails`, tail shape wrong); unconditional
constant-sigma t5 forecasts on the same GARCH(1,1) data (alpha 0.10, beta 0.85, volatility
half-life about 13.5 days; `unconditional`, no conditioning, called `slow-vol` in the first
run). VaR and ES tests use 2,000 null replications per size cell and 1,000 per power cell;
the ESR tests 200 and 40.

**Acerbi-Szekely null.** The null distribution of Z1/Z2 is simulated with 2,000 paths. It is
drawn afresh for each chunk of 50 replications, so its Monte Carlo error is shared within a
chunk only and averages out over the 40 chunks of a size cell. In the first run one null
sample served a whole cell, which could shift that cell's true size by about +-0.5
percentage points (1 sd), an error the Wilson interval did not include. The Wilson
intervals treat replications as independent. `size_power.csv` now also has a
chunk-clustered interval (`lo_chunk`, `hi_chunk`; chunks as sampling units) and the design
effect (clustered over binomial variance). Over the 30 cells per test the mean design effect
is 1.05 for Z1 and 1.06 for Z2, against 0.99-1.09 for the VaR tests and McNeil-Frey, whose
replications share nothing; the per-cell estimates are noisy (0.5-2.2 with 20-40 chunks).
So the shared null sample does not measurably widen the Acerbi-Szekely intervals, and the
clustered intervals change no conclusion.

**Size** (rejection rate of a true model; selected cells, `garch-t5`):

| test | n=250, 1% | n=250, 2.5% | n=1000, 2.5% | n=2000, 1% | n=2000, 2.5% |
|---|---|---|---|---|---|
| Kupiec | 0.086 | 0.073 | 0.051 | 0.045 | 0.048 |
| Christoffersen ind | 0.015 | 0.008 | 0.013 | 0.021 | 0.025 |
| Christoffersen cc | 0.005 | 0.023 | 0.040 | 0.034 | 0.042 |
| DQ | 0.091 | 0.079 | 0.060 | 0.089 | 0.058 |
| Acerbi-Szekely Z1 | 0.045 (149 undefined) | 0.055 (4) | 0.051 | 0.053 | 0.046 |
| Acerbi-Szekely Z2 | 0.052 | 0.051 | 0.048 | 0.049 | 0.050 |
| McNeil-Frey | 0.012 (1049 undefined) | 0.017 (95) | 0.036 | 0.035 | 0.039 |
| strict ESR (v1) | | | 0.080 [0.050, 0.126] | 0.055 [0.031, 0.096] | 0.080 [0.050, 0.126] |
| strict ESR, esback G2'' | | | 0.090 [0.058, 0.138] | 0.060 [0.035, 0.102] | 0.065 [0.038, 0.108] |
| ESR v3 (one-sided) | | | 0.000 [0, 0.019] | 0.000 [0, 0.019] | 0.010 [0.003, 0.036] |

Wilson half-widths are about 0.01 for the VaR/ES tests and 0.03-0.04 for the ESR tests.
The `iid-t5` cells look the same (Kupiec 10.1% at n = 250, 1%, 7.3% at n = 250, 2.5% and
6.1% at n = 1000, 1%; DQ 9.2-11.1% at 1%).

- **Distorted cells.** 29 of the 93 size cells have a Wilson interval entirely outside
  [3%, 7%]: Christoffersen independence (11 of 12 cells, all undersized) and conditional
  coverage at 1% with n <= 1000 (3), DQ at 1% (6, oversized at 9-11%), Kupiec at n = 250,
  1% (2), McNeil-Frey at n = 250 and at `garch-t5`, n = 1000, 1% (5, undersized) and ESR v3
  (2). This [3%, 7%] rule is lenient. The stricter reading (Wilson interval excludes 5%)
  flags 55 of the 93 size cells: Christoffersen independence 12 of 12, McNeil-Frey 11 of 12
  (all but `iid-t5`, n = 2000, 2.5%), Christoffersen conditional coverage 10 of 12 (all
  undersized, 0.5-4.0%; only `garch-t5` and `iid-t5` at n = 2000, 2.5% cover 5%), DQ 10 of
  12 (oversized: 9-11% at 1% and 6.0-7.9% at 2.5% for n <= 1000; only n = 2000, 2.5% covers
  5%), Kupiec 6 of 12 (n = 250 at both levels, 7.3-10.1%, and `iid-t5`, alpha = 1%, n = 1000
  and 2000, 6.1% and 3.8%), Z1 2 of 12 (4.0%, 6.1% at alpha = 1%), ESR v3 3 of 3, the esback
  G2'' strict ESR variant 1 of 3 (9.0% at n = 1000, 2.5%), and none of the Z2 or strict ESR
  (correct G2'') cells. With 93 cells about 5 would exclude 5% by chance even for exact tests,
  so the single-cell cases (Z1, the esback variant) are weak evidence; the patterns across 10
  or more cells are not. These are properties of the
  tests with few exceedances (the Christoffersen and DQ distortions with rare hits are
  known from the literature), not implementation failures; the closed-form checks in
  section 2 pin down the statistics themselves.
- **Strict ESR.** Close to nominal or slightly oversized; with 200 replications the data cannot
  distinguish 5% from 8% (the full profile can: oversized for n <= 2000, section 3.0). The
  esback G2'' variant rejects slightly more often in the same replications (6.0-9.0% against
  5.5-8.0%; its n = 1000 interval, 5.8-13.8%, excludes 5% while the correct-G2'' interval,
  5.0-12.6%, just reaches it): the esreg bug changes individual p-values (section 2.2) more than
  the rejection rate.
- **ESR v3** is conservative: under the null the 5% quantile of its p-value is 0.10-0.18
  and its median 0.56-0.65. A separate null study (`scripts/esr_v3_null_se.py`, 200
  replications of `garch-t5`, n = 1000, alpha = 2.5%; `results/mc-quick/esr_v3_null_se.json`)
  shows where it comes from. The default test rejects 1.5% there (0 of 200 in the Monte
  Carlo cell, within sampling error). The cause is the joint behaviour of the estimate and
  its standard error, not bias or a uniformly inflated SE:
  - The ES intercept's bias is negligible: mean 0.021 (median 0.041) against a standard
    deviation of 0.231, i.e. 0.09 sd. A test with an oracle constant SE equal to that
    standard deviation rejects exactly 5.0% (10 of 200), bias included.
  - The estimated SE (default covariance: nid sparsity, `scl_sp`, misspecification terms)
    is strongly negatively correlated with the estimate (correlation -0.49). Its mean is
    0.334 when the estimate is negative and 0.218 when it is positive, so the t-statistic is
    shrunk exactly in the direction that would reject (mean t -0.53 given a negative
    estimate, +0.95 given a positive one; overall mean +0.32, sd 1.01). The SE is not
    inflated across the board: its median (0.227) is below the empirical sd (0.231); its
    mean (0.267) is higher only through the right tail, which sits on the negative
    estimates.
  - Dropping the misspecification terms lowers the SE (mean 0.214) but strengthens the
    correlation (-0.79) and still rejects only 2.0%; `scl_N` without them understates the SE
    (mean 0.159, correlation -0.81) and rejects 7%. Changing the covariance option trades
    level against this asymmetry; it does not remove it. `esback`'s own asymptotic v3 is just as conservative when run directly
  on simulated null data (0 of 250), and the bootstrap restores its size; both are in
  section 3.1.

**Power** (rejection rate of a wrong model; selected cells):

| test | scale-0.85, n=1000, 2.5% | scale-0.85, n=2000, 2.5% | normal-tails, n=1000, 2.5% | normal-tails, n=2000, 2.5% | unconditional, n=1000, 2.5% |
|---|---|---|---|---|---|
| Kupiec | 0.75 | 0.96 | 0.05 | 0.05 | 0.22 |
| Christoffersen cc | 0.72 | 0.94 | 0.04 | 0.06 | 0.34 |
| DQ | 0.66 | 0.91 | 0.07 | 0.09 | 0.56 |
| Acerbi-Szekely Z1 | 0.08 | 0.12 | 0.93 | 1.00 | 0.17 |
| Acerbi-Szekely Z2 | 0.86 | 0.98 | 0.29 | 0.40 | 0.17 |
| McNeil-Frey | 0.13 | 0.19 | 0.87 | 0.99 | 0.16 |
| strict ESR (v1) | 0.20 | 0.45 | 0.15 | 0.53 | |
| ESR v3 | 0.40 | 0.73 | 0.30 | 0.63 | |

ESR power cells have 40 replications (Wilson half-width up to 0.15). The pattern matches
what the tests are built for: VaR tests and Z2 detect understated scale, Z1 and McNeil-Frey
detect a wrong tail shape at a correct VaR (where VaR tests have no power by construction),
and DQ is best against unconditional forecasts. At these sample sizes the ESR tests are
less powerful than Z2 against understated scale and than Z1/McNeil-Frey against wrong tail
shape, but they need no predictive distribution and no volatility input.

### 3.0 Full profile (`configs/mc_full.toml`)

Run 2026-11-13 on a Linux machine at tailcheck 0.1.0 (Python 3.13.18; numpy, scipy, pandas
and arch as in section 1; config hash `3de88eab00578b69`, seed 20261023): 12,680 of 12,680
units, no unit failed (McNeil-Frey was undefined in 24,673 replications and Z1 in 3,235, for
too few exceedances; as in the quick run these count as non-rejections), 6.4 hours of wall time and 19.1 CPU-hours by the unit timings in the run
log (ESR 17.4, everything else 1.7; `results/mc-full/timing.json`, from
`scripts/mc_timing.py`). The 2026-10-24 re-timing projected 55-105 CPU-hours
before two DGPs were dropped from the ESR block (`configs/mc_full.toml` header); the measured
cost is well below that. Report: `tailcheck mc report --config configs/mc_full.toml`;
`results/mc-full/` (`size_power.md` with Wilson intervals, `size_power.csv` with the
chunk-clustered intervals, `summary.json`). 815 cells and 4,036,400 replications: the VaR/ES
tests at n = 250-5000 and alpha = 1%, 2.5% and 5% on three null DGPs (`garch-t5`, `iid-t5`,
`iid-normal`; 10,000 replications per size cell, 2,000 per power cell), the ESR tests at
n = 500-5000 and alpha = 1% and 2.5% on `garch-t5` (1,000 per size cell, 300 per power cell).

**ESR size** (`garch-t5`, true forecasts; rejection rate at 5%, 95% Wilson interval):

| test | alpha | n = 500 | n = 1000 | n = 2000 | n = 5000 |
|---|---|---|---|---|---|
| strict ESR (v1) | 1% | 0.117 [0.099, 0.138] | 0.082 [0.067, 0.101] | 0.068 [0.054, 0.085] | 0.041 [0.030, 0.055] |
| strict ESR (v1) | 2.5% | 0.086 [0.070, 0.105] | 0.068 [0.054, 0.085] | 0.069 [0.055, 0.086] | 0.042 [0.031, 0.056] |
| strict ESR, esback G2'' | 1% | 0.098 [0.081, 0.118] | 0.070 [0.056, 0.088] | 0.067 [0.053, 0.084] | 0.043 [0.032, 0.057] |
| strict ESR, esback G2'' | 2.5% | 0.082 [0.067, 0.101] | 0.068 [0.054, 0.085] | 0.066 [0.052, 0.083] | 0.040 [0.030, 0.054] |
| ESR v3 (one-sided) | 1% | 0.003 [0.001, 0.009] | 0.001 [0.000, 0.006] | 0.004 [0.002, 0.010] | 0.008 [0.004, 0.016] |
| ESR v3 (one-sided) | 2.5% | 0.000 [0, 0.004] | 0.006 [0.003, 0.013] | 0.008 [0.004, 0.016] | 0.022 [0.015, 0.033] |

The auxiliary ESR test (v2) has the same rejection rate as v1 in every size cell (its statistic
differs from v1's only in the third decimal on the example data).

**Where the quick-profile conclusions change.**

- **Strict ESR is oversized below n = 5000.** The quick run (200 replications) said "close to
  nominal or slightly oversized; cannot distinguish 5% from 8%", with every interval reaching
  5%. With 1,000 replications 6 of the 8 v1 cells exclude 5%, all on the high side, worst at
  small n and alpha = 1% (11.7%). At n = 5000 both levels are near nominal. This agrees with
  the bootstrap study's asymptotic 7.3% at n = 1000, alpha = 2.5% (section 3.1), which it
  extends to alpha = 1% and n = 500. The esreg-G2'' variant is slightly less oversized at
  n = 500-1000, alpha = 1% (9.8% and 7.0%) and otherwise within 0.4 points of the correct
  formula, so the oversizing is not caused by the G2'' correction.
- **ESR v3 is conservative at every n measured.** Quick: 0-1% at n = 1000-2000. Full: 0-2.2%;
  even at n = 5000, alpha = 2.5% the interval (1.5-3.3%) stays below 5%. The SE asymmetry of
  section 3 does not vanish at the sample sizes used in practice.
- **ESR power.** At 2.5% and n = 1000/2000, v3 rejects 0.35/0.77 (`scale-0.85`) and 0.30/0.71
  (`normal-tails`), v1 0.19/0.57 and 0.18/0.54; quick-run figures (40 replications) were
  0.40/0.73, 0.30/0.63, 0.20/0.45 and 0.15/0.53. The ranking (v3 above v1 despite v3's
  conservative size) holds. At n = 5000 both reach 0.98-0.99 at 2.5%. At alpha = 1%,
  `scale-0.85`, n = 1000 the strict test rejects 3.3% (below its own null rate of 8.2%): it is
  not unbiased there.
- **VaR and ES tests: same pattern, now pinned down.** Over 45 size cells per test, Z2 covers 5%
  in all 45 (4.6-5.4%) and Z1 in 43 (4.5-5.5%). Kupiec is 4.0-9.8%, oversized at n = 250
  (5.6-9.8%; 7.3-9.8% at alpha <= 2.5%) and still excluding 5% in 13 of 27 cells with n >= 1000
  (discreteness). DQ is oversized at alpha = 1% at every n, including n = 5000 (7.4-7.9%), up to
  17.9% (`iid-t5`, n = 500, 1%). Christoffersen independence is undersized at alpha = 1% in all
  15 cells (1.2-1.9%) and at 2.5% up to n = 2000 (1.4-2.7%), but at 2.5% and n = 5000 it is
  oversized (6.5-7.1%; `iid-normal` 7.1% [6.6, 7.6], `garch-t5` 6.8% [6.3, 7.3], `iid-t5` 6.5%
  [6.0, 7.0]). At 5% it is undersized at n <= 500 (1.6-3.4%) and oversized at n = 1000
  (8.1-8.6%) and in some larger cells, so "undersized everywhere" holds only for alpha = 1%.
  McNeil-Frey is below 5% almost everywhere (0.9-5.1%; 38 of 45 intervals exclude 5%). Under the
  lenient [3%, 7%] rule 84 of 347 size cells are distorted; 212 of 347 exclude 5%.
- **Acerbi-Szekely design effect.** Over the 45 size cells per test the mean chunk-clustered
  design effect is 1.00 (Z1) and 1.02 (Z2), against 0.99-1.05 for the VaR tests and
  McNeil-Frey (Kupiec, Christoffersen ind and cc, DQ), whose replications share nothing; the
  per-chunk null sample still does not widen the intervals.

### 3.1 Bootstrap ESR tests and esback on null data (follow-up)

Run 2026-10-23/24 at tailcheck 0.1.0 with the code of commit `d23ea84` (the run started
from the working tree just before that commit; the one later source change, to the
Monte Carlo report aggregation, does not touch the units, which the run log records as a
source-hash warning on resume); config
`configs/mc_esr_boot.toml`, hash `c35185f6c450a45f`, seed 20261024; method in DESIGN
section 6.1). Full table: `results/mc-esr-boot/size_power.md`. 2,320 replications, 305
CPU-minutes over four resumed sessions of at most 40 minutes each on 2-3 worker processes
(the config header projected about 180; the machine was shared with other jobs). No
replication failed and no statistic was undefined.

Most cells use the warp-speed method (one bootstrap resample per replication, critical
value from the pooled bootstrap statistics); one cell runs the full bootstrap test
(B = 99) per replication as a cross-check. Asymptotic and bootstrap rates come from the same
replications. Intervals are 95% (Wilson for the asymptotic and exact rates; joint resampling
of replications for warp-speed rates, which is wider because the critical value is itself
estimated).

| test | DGP | n | reps | asymptotic | bootstrap |
|---|---|---|---|---|---|
| ESR v3 (one-sided) | garch-t5 (size) | 1000 | 1000 | 0.013 [0.008, 0.022] | 0.043 [0.022, 0.061] |
| ESR v3, exact bootstrap B = 99 | garch-t5 (size) | 1000 | 120 | 0.000 [0, 0.031] | 0.033 [0.013, 0.083] |
| ESR v3 | garch-t5 (size) | 2000 | 400 | 0.020 [0.010, 0.039] | 0.043 [0.020, 0.068] |
| strict ESR (v1) | garch-t5 (size) | 1000 | 1000 | 0.073 [0.058, 0.091] | 0.062 [0.041, 0.083] |
| strict ESR (v1) | garch-t5 (size) | 2000 | 400 | 0.055 [0.037, 0.082] | 0.055 [0.033, 0.083] |
| ESR v3 | scale-0.85 (power) | 1000 | 400 | 0.372 [0.327, 0.421] | 0.645 [0.593, 0.748] |
| ESR v3 | normal-tails (power) | 1000 | 400 | 0.345 [0.300, 0.393] | 0.645 [0.580, 0.725] |
| strict ESR (v1) | scale-0.85 (power) | 1000 | 400 | 0.185 [0.150, 0.226] | 0.145 [0.062, 0.323] |
| strict ESR (v1) | normal-tails (power) | 1000 | 400 | 0.193 [0.157, 0.234] | 0.147 [0.080, 0.250] |

- **The bootstrap fixes the conservative one-sided v3 in these cells.** With 1,000 null replications the asymptotic
  one-sided v3 test rejects 1.3%; the bootstrap rejects 4.3%, and its interval covers 5%. The
  exact bootstrap cell agrees (3.3%, 120 replications). The bootstrap 5% critical value of
  the t-statistic is about -1.06 at n = 1000 and -1.28 at n = 2000, against -1.645 for the
  normal. Under the null the observed statistic T0 has roughly unit variance (sd 1.01 at
  n = 1000, 1.00 at n = 2000) but is shifted right (mean 0.34 at n = 1000) and right-skewed
  (0.88): its 5% quantile is -1.01 at n = 1000 and -1.20 at n = 2000, not -1.645, which is the
  SE asymmetry of section 3. The bootstrap statistic T* is narrower (sd 0.85-0.88, mean 0.21 at
  n = 1000; sd ratio to T0 0.845, interval 0.775-0.921) and is not a copy of T0's
  distribution. Its 5% quantile (-1.06 and -1.28) is close to T0's, which is what the size of
  the one-sided test depends on; the narrowing sits in the upper tail (95% quantile 1.79
  against 2.20 at n = 1000, 1.67 against 2.02 at n = 2000).
- **The upper-tail mismatch breaks the two-sided v3 bootstrap.** Comparing |T0| with |T*|
  gave a warp-speed size of 8.1% at n = 1000 (interval 5.8-10.9%, excludes 5%) and 7.2% at
  n = 2000 (4.5-11.8%), against 6.7% and 6.3% for the asymptotic two-sided test on the same
  replications (and 15.5% at alpha = 1%; section 3.2). Matching Bayer & Dimitriadis (2022),
  where v3 is a one-sided test (`alternative = "less"`), `esr_backtest` now omits
  `pvalue_bootstrap_two_sided` and returns only the one-sided `pvalue_bootstrap`.
- **Why T* is narrower: the default standard error** (2026-11-13;
  `scripts/esr_boot_tstar_cause.py`, `results/mc-esr-boot/tstar_cause.json`; 800 null
  replications of the v3 n = 1000 cell and 400 of the same GARCH with normal shocks, seed
  20261113, 118 CPU-minutes on a shared machine; each replication fits one sample and one
  resample, and the arms differ only in the SE used for T0 and T*). An earlier study (`scripts/esr_boot_tstar.py`,
  `results/mc-esr-boot/tstar_diagnostic.json`, 400 replications) ruled out the refit's
  `early_stopping=0` (refitting with 10 gives a ratio of 0.9999, interval 0.9996-1.0001),
  repeated rows (noise of 5% of sd(y) on the resampled `y`: 1.02, 0.97-1.07) and the numerator
  (sd(b* - b_hat) / sd(b_hat) 0.97, 0.84-1.12). That leaves the denominator, and three results
  locate the cause in the default SE:
  1. A narrower T* is not generic to tail means. The bootstrap-t of the plain empirical ES on
     iid data, with the same 25 tail observations, has sd(T*) / sd(T0) of 1.00 (0.96-1.04) on
     normal data and 1.00 (0.96-1.05) on t5.
  2. Studentizing T0 and T* with the plain influence-function SE of the ES intercept,
     sd(xi - (xi - y) 1{y <= xi} / alpha) / sqrt(n), gives a ratio of 0.98 (0.88-1.10) against
     0.88 (0.80-0.98) with the package default; paired, the gain is 1.11 (1.03-1.19). The
     two-sided warp-speed size falls from 8.9% (5.9-12.1%) to 6.0% (3.6-8.8%), but the one-sided
     size falls too, from 5.0% (2.6-8.0%) to 3.1% (1.8-5.4%). With normal shocks the ratios are
     0.90 (0.80-1.01) and 0.99 (0.88-1.10), paired gain 1.10 (1.02-1.18), but there the plain
     SE undersizes the two-sided test (3.2%, 1.2-8.5%, against 7.2%, 4.0-12.5%, for the default).
  3. The default SE has a heavy upper tail that the plain one lacks. Its root mean square is
     1.48 times sd(b_hat) across samples and 4.6 times sd(b* - b_hat) across resamples (1.02
     and 1.01 for the plain SE). Most of that comes from the misspecification terms
     (`misspec=True`, the esback default; without them 1.05 and 1.06), but removing the terms
     alone moves the ratio only to 0.92 (paired 1.05, 0.98-1.10; 1.08, 1.01-1.15, with normal
     shocks), so the smoothed truncated variance and the sparsity estimate of the default SE
     contribute too. Swapping only the truncated-variance estimator (`ind`, `scl_N`) or the
     sparsity (`iid`) changes nothing (paired 0.98-1.00).

  Section 3.2 pins down the exact misspecification terms responsible (`-2 A C_12^{mis,xi}`
  and the `Lambda_22` Schur complement). The internal shift itself is not the trigger: as in
  esreg's `vcovA`, these terms multiply the estimated F - alpha by the quantile on the shifted
  scale, xi - max(y), so the SE depends on max(y) although the v3 estimate does not
  (`test_v3_se_depends_on_the_internal_shift_only_through_misspec_terms`), and a resample
  misses the sample maximum in 38% of draws (median gap 0.97). Giving every resample fit the
  sample's shift (arm `base_fixshift`) leaves the ratio at 0.88 (0.79-0.97), paired 0.992
  (0.990-0.994); where the maximum is missed, the shift moves the SE by a median 1.2% (90th
  percentile 7.1%). Instead, the variance of `d = F - alpha` itself more than doubles on
  resamples, driving the positive quadratic cross-term `-2 A C_12^{mis,xi}` (section 3.2).

  So T* is narrower because the default model-based SE relates to the estimate differently on
  a resample than on a sample; the resampling and refitting are not at fault (they match
  esback's B = 499 fixture, section 2.2). This is not a tailcheck bug: the covariance
  reproduces esreg's, which is unchanged. A shift-covariant form of the misspecification terms
  (E[y 1{y <= xi} | x] = F eta instead of esreg's alpha eta), tried before the counterfactual
  above, was not positive definite in 6 of 240 resamples and made T* too wide (ratio 1.25,
  0.91-1.68; a partial run, not kept); the counterfactual shows the shift was not the target.
  Heavy tails are not needed for the mismatch (normal shocks above), and the mechanism needs no
  serial dependence (nearly independent rows gave 0.91, 0.79-1.05, in the earlier study).
- **Power of v3 nearly doubles** at the corrected size: 0.65 against 0.37 (understated
  scale) and 0.35 (normal tails) for the asymptotic test, at n = 1000.
- **Strict ESR (v1).** The asymptotic test is mildly oversized at n = 1000 (7.3%, interval
  5.8-9.1%; the quick run's 200-replication cells could not resolve this) and close to 5% at
  n = 2000. The bootstrap brings n = 1000 to 6.2% (interval covers 5%). Its power is not
  measurably different from the asymptotic test's (the warp-speed power intervals are wide).
- **Multiple testing.** Nine cells and two derived two-sided rates are reported; the
  statements above use each interval on its own. None of them rests on a single interval
  barely excluding 5%.
- **Scope.** The bootstrap recommendation covers the one-sided v3 test at the 5% level, on
  `garch-t5` with true forecasts, alpha = 2.5%, n = 1000 and 2000 (power at n = 1000 only). It
  rests on the lower 5% quantiles of T0 and T* agreeing while their distributions differ (see
  above), so it does not carry over to alpha = 1% (four of the six BH rejections in section 4
  are 1% cells with few exceedances), to other DGPs, to estimated forecasts or to other levels.

**esback directly.** `scripts/esback_null/` ran `esback::esr_backtest` (version 0.3.1, esreg
0.6.2, R 4.6.0 in webR; asymptotic, package defaults) on 250 `garch-t5` null samples
(n = 1000, alpha = 2.5%, seed 20261024; `results/esback-null/`), and tailcheck on the same
samples. No esback call failed.

| p-value | rejects at 5% | 5% quantile of p | median p |
|---|---|---|---|
| esback v3, one-sided | 0.000 [0, 0.015] | 0.171 | 0.58 |
| tailcheck v3, one-sided | 0.000 [0, 0.015] | 0.160 | 0.57 |
| esback v3, two-sided | 0.032 [0.016, 0.062] | 0.085 | 0.56 |
| esback v1 | 0.080 [0.052, 0.120] | 0.040 | 0.61 |
| tailcheck v1, esreg's G2'' | 0.080 [0.052, 0.120] | 0.040 | 0.61 |
| tailcheck v1, correct G2'' | 0.064 [0.040, 0.101] | 0.028 | 0.60 |

So `esback`'s asymptotic one-sided v3 test is conservative in the same way (no rejection in
250 null samples); this is now measured, not inferred from fixture agreement. On these 250
samples tailcheck (with esreg's G2'') and esback agree to a median absolute difference of
0.0005 (v3) and 0.0013 (v1) in p-value, and reach the same decision at 5% in every
replication; the largest v1 difference is 0.057 (3 replications differ by more than 0.01),
larger than the 0.006 seen on the fixtures. Traced for the four largest differences plus
one typical replication (`results/esback-null/trace_v1.json`): esreg's reported loss equals
our loss at esreg's coefficients to 1e-14, and our optimum has the lower loss in all five
(by 2e-8 to 4.5e-6, at a mean loss of about 2). The joint loss is nearly flat near the
optimum, in the quantile and ES coefficients jointly, so stopping points that differ by such
tiny losses move the coefficients by up to 0.056 (the quantile intercept, in the replication
with the largest p-value gap, where the quantile coefficients moved more than the ES
coefficients), the ES coefficients by up to 0.044, and the p-value by up to 0.057. Neither implementation is wrong; strict-ESR
p-values carry this optimisation noise of a few hundredths in rare cases.

### 3.2 Misspecification mechanism and bootstrap ESR at alpha = 1%

**Which misspecification terms narrow T*.** For version 3 (`ke = 1`), writing
`A = Lambda_21 Lambda_11^{-1}` and the scalar Schur complement
`S = Lambda_22 - Lambda_21 Lambda_11^{-1} Lambda_12` gives the exact block-Schur identity
`n Var(b_e0) = (C_22 - 2 A C_12 + A C_11 A') / S^2` (`docs/esreg-covariance.md`).
A paired sample/resample decomposition (`scripts/esr_boot_misspec_decomp.py`, seed 20261218,
`results/mc-esr-boot/misspec_decomp.json`; 400 replications of `garch-t5` at alpha = 2.5%,
200 of `garch-normal` at 2.5%, and 200 of `garch-t5` at 1%, all n = 1000) isolates two
terms of `misspec = True`:

1. **Quadratic bias in `-2 A C_12^{mis,xi}` (drives systematic resample SE inflation).**
   `Lambda_12 = mean[x_q G2'(eta) d / alpha]` is linear in `d = F - alpha` with positive
   weight, while the leading shifted-scale term of `C_12` is
   `C_12^{mis,xi} = mean[x_q G2(eta) G2'(eta) ((1 - alpha)/alpha^2) xi d]` with `xi < 0`.
   Their product `-2 A C_12^{mis,xi}` is a bilinear form in `d` and `(-xi) d` scaling as
   `|xi| Var(d) / alpha^3`; because `-xi_i` is dominated by the large positive shift `max(y)`,
   it behaves as a positive quadratic term in practice: even under correct specification
   (`E[d] = 0`), it inflates the SE in proportion to `Var(d)`. On row-bootstrap resamples, `Var(d)` is
   2.07-2.56x larger than on samples (the parametric location-scale CDF and semiparametric
   quantile regression diverge more under multinomial weights). Relative to the baseline
   numerator `C_22^{base}`, median `-2 A C_12^{mis,xi}` jumps from +0.189 (mean +0.432) on
   samples to +0.403 (mean +0.945) on resamples at `garch-t5`, alpha = 2.5% (and from +0.513
   to +1.306, mean +3.628, at alpha = 1%, where median `SE_base / SE_nomis` rises from 1.246
   to 1.682, and 1.846 in the upper tail). All other numerator misspecification terms stay
   small (median <= 0.12). In leave-one-out / add-one-in ablations, removing either
   `Lambda_12` or `C_12^{mis}` restores `sd(T*) / sd(T0)` to the `misspec = False` level
   (0.947 and 0.960 vs 0.955 at 2.5%, against 0.882 default; 0.793 and 0.867 vs 0.863 at 1%,
   against 0.605 default), whereas keeping either term alone (`only_l12` 1.005 / 0.874,
   `only_c12` 0.955 / 0.863) causes no compression.
2. **Schur-complement instability in `Lambda_22` (drives SE* tail explosions).**
   `Lambda_22 = G2'(eta) (1 - (2/alpha) mean[(xi/eta) d])`. At alpha = 1% (`2/alpha = 200`),
   wider resample draws of `d` drive `S` negative in 4 of 200 `garch-t5` resamples (min
   `S / Lambda_22^{nomis} = -1.878`), exploding `rms(SE*) / sd(b* - b_hat)` to 46.8 (vs 1.16
   without misspec terms). Because `S` is squared in `Lambda^{-1} C Lambda^{-1}`, a negative
   `S` still yields a positive-definite `cov_e`; `esr_backtest` now flags an indefinite
   `Lambda` in `details["warnings"]` (without discarding valid `cov_e` fits, since in `v1` at
   alpha = 1% the 2x2 `Lambda_22` block loses positive definiteness in ~20% of samples).

**Bootstrap ESR at alpha = 1% and constant-forecast v3.** Configuration
`configs/mc_esr_boot_alpha1.toml` (seed 20261218, 250/250 units, 0 unit failures, 0 undefined
T0, 2 undefined T* in `unconditional`, 2,500 warp-speed replications across 8 DGPs; `results/mc-esr-boot-alpha1/size_power.csv`, visualised with the
ablation in `docs/figures/esr_alpha1_and_misspec.png`). Constant-forecast DGPs (`iid-normal`,
`iid-t5`, `unconditional`) exercise the new intercept-only v3 quantile equation
`(r - e) ~ 1 | 1` (forcing `iid`/`ind` covariance).

| test | DGP | n | reps | asymptotic | bootstrap | crit (boot / asym) |
|---|---|---|---|---|---|---|
| strict ESR (v1) | garch-t5 (size) | 1000 | 400 | 0.087 [0.064, 0.119] | 0.048 [0.022, 0.092] | 9.017 / 5.991 |
| strict ESR (v1) | garch-t5 (size) | 2000 | 250 | 0.068 [0.043, 0.106] | 0.072 [0.032, 0.136] | 5.625 / 5.991 |
| strict ESR (v1) | garch-normal (size) | 1000 | 300 | 0.040 [0.023, 0.069] | 0.037 [0.010, 0.083] | 6.261 / 5.991 |
| strict ESR (v1) | normal-tails (power) | 1000 | 250 | 0.204 [0.159, 0.258] | 0.088 [0.008, 0.412] | 7.839 / 5.991 |
| strict ESR (v1) | scale-0.85 (power) | 1000 | 250 | 0.064 [0.040, 0.101] | 0.068 [0.024, 0.152] | 5.856 / 5.991 |
| ESR v3 (one-sided) | garch-t5 (size) | 1000 | 400 | 0.000 [0.000, 0.010] | 0.080 [0.048, 0.122] | -0.792 / -1.645 |
| ESR v3 (one-sided) | garch-t5 (size) | 2000 | 250 | 0.000 [0.000, 0.015] | 0.036 [0.008, 0.072] | -1.013 / -1.645 |
| ESR v3 (one-sided) | garch-normal (size) | 1000 | 300 | 0.000 [0.000, 0.013] | 0.103 [0.060, 0.160] | -0.520 / -1.645 |
| ESR v3 (one-sided) | iid-normal (size) | 1000 | 400 | 0.037 [0.023, 0.061] | 0.077 [0.045, 0.107] | -1.332 / -1.645 |
| ESR v3 (one-sided) | iid-t5 (size) | 1000 | 400 | 0.010 [0.004, 0.025] | 0.035 [0.018, 0.075] | -1.246 / -1.645 |
| ESR v3 (one-sided) | normal-tails (power) | 1000 | 250 | 0.296 [0.243, 0.355] | 0.800 [0.708, 0.856] | -0.645 / -1.645 |
| ESR v3 (one-sided) | scale-0.85 (power) | 1000 | 250 | 0.076 [0.049, 0.116] | 0.404 [0.272, 0.564] | -0.830 / -1.645 |
| ESR v3 (one-sided) | unconditional (power) | 1000 | 250 | 0.108 [0.075, 0.153] | 0.192 [0.108, 0.268] | -1.238 / -1.645 |

![ESR v3 misspecification ablation and alpha = 1% bootstrap calibration](docs/figures/esr_alpha1_and_misspec.png)

- **Strict ESR (v1) at alpha = 1%:** the bootstrap brings `garch-t5`, n = 1000 down from
  8.7% (interval excludes 5%) to 4.8% [2.2, 9.2], and keeps `garch-normal` at 3.7% and
  `garch-t5`, n = 2000 at 7.2% (interval covers 5%). Against `scale-0.85` at n = 1000, v1
  has almost no power (6.4% asymptotic, 6.8% bootstrap).
- **ESR v3 at alpha = 1% needs n >= 2,000 (~20 expected exceedances) for the bootstrap.**
  At n = 1000 (10 expected exceedances), the `1/alpha^3` amplification of `-2 A C_12^{mis,xi}`
  compresses the bootstrap critical value to -0.52 (`garch-normal`) and -0.79 (`garch-t5`),
  pushing one-sided bootstrap size to 10.3% [6.0, 16.0] (`garch-normal`, excludes 5%) and
  8.0% [4.8, 12.2] (`garch-t5`). By n = 2000 (`garch-t5`), bootstrap size returns to 3.6%
  [0.8, 7.2] (against 0.0% asymptotically). On constant forecasts (`iid-t5` and `iid-normal`),
  `d = O(1/n)` eliminates the cross-term bias: `iid-t5` moves from 1.0% asymptotic to 3.5%
  bootstrap, `iid-normal` is already nominal asymptotically (3.7%, bootstrap 7.7% covering
  5%), and `unconditional` rejects 10.8% asymptotically and 19.2% with bootstrap. Power at
  n = 1000 rises from 29.6% to 80.0% (`normal-tails`) and 7.6% to 40.4% (`scale-0.85`),
  though those gains partly reflect the mild n = 1000 oversizing.

## 4. Study results

Primary family: the strict ESR test (version 1, asymptotic, nid/scl_sp covariance with the
misspecification terms, as in `esback`) over the 50 asset x model x level cells, with Holm
(family-wise error) and Benjamini-Hochberg (false discovery rate) adjustments. All other
tables are descriptive and unadjusted; with about 7 tests per cell, some raw rejections at
5% are expected by chance alone.

### 4.1 Strict ESR (two-sided Wald test that the ES coefficients are (0, 1))

p-values, with BH q-values in brackets (`results/study-v1/tables.md`).

alpha = 1%:

| model | BTCUSDT | ETHUSDT | NASDAQCOM | NIKKEI225 | SP500 |
|---|---|---|---|---|---|
| caviar-sav | 0.030 [0.172] | 0.150 [0.357] | 0.620 [0.719] | 0.322 [0.505] | 0.793 [0.826] |
| evt-pot | 0.009 [0.063] | 0.520 [0.640] | 0.170 [0.386] | 0.314 [0.505] | 0.843 [0.848] |
| fhs | 0.005 [0.043] | 0.354 [0.506] | 0.213 [0.463] | 0.413 [0.568] | 0.848 [0.848] |
| gjr-t | 0.066 [0.235] | 0.307 [0.505] | 0.344 [0.505] | 0.265 [0.505] | 0.233 [0.465] |
| hs | 0.005 [0.043] | 0.119 [0.313] | 4e-05 [9e-04] | 0.508 [0.640] | 7e-04 [0.011] |

alpha = 2.5%:

| model | BTCUSDT | ETHUSDT | NASDAQCOM | NIKKEI225 | SP500 |
|---|---|---|---|---|---|
| caviar-sav | 0.038 [0.175] | 0.736 [0.783] | 0.327 [0.505] | 0.064 [0.235] | 0.288 [0.505] |
| evt-pot | 0.093 [0.299] | 0.647 [0.719] | 0.106 [0.299] | 0.480 [0.632] | 0.642 [0.719] |
| fhs | 0.108 [0.299] | 0.678 [0.737] | 0.101 [0.299] | 0.525 [0.640] | 0.647 [0.719] |
| gjr-t | 0.341 [0.505] | 0.420 [0.568] | 0.038 [0.175] | 0.126 [0.314] | 0.058 [0.235] |
| hs | 0.031 [0.172] | 0.230 [0.465] | 9e-04 [0.011] | 0.326 [0.505] | 3e-09 [2e-07] |

Rejections at 5%: 11 raw, 6 BH, 4 Holm. The six BH rejections:

| cell | exceedances / n | rate | strict ESR p | one-sided intercept p (v3) |
|---|---|---|---|---|
| BTCUSDT fhs 1% | 14 / 2099 | 0.67% | 0.0048 | 0.94 |
| BTCUSDT hs 1% | 13 / 2099 | 0.62% | 0.0052 | 0.97 |
| NASDAQCOM hs 1% | 9 / 1442 | 0.62% | 4e-5 | 1.00 |
| SP500 hs 1% | 6 / 1442 | 0.42% | 0.0007 | 1.00 |
| NASDAQCOM hs 2.5% | 26 / 1442 | 1.80% | 0.0009 | 1.00 |
| SP500 hs 2.5% | 20 / 1442 | 1.39% | 3e-9 | 1.00 |

The strict test is two-sided, so it also rejects forecasts that are too cautious. The
one-sided strict-intercept test (version 3), which looks only for underestimated risk,
rejects in 1 of 50 cells (`gjr-t` on NIKKEI225 at 2.5%, p = 0.011, unadjusted).

### 4.2 Exceedances and the other tests

Averaged over the 10 cells per model, the ratio of the observed to the nominal exceedance
rate is 0.80 for `hs`, 0.94 for `fhs`, 0.95 for `evt-pot`, 1.02 for `caviar-sav` and 1.29
for `gjr-t`. Unadjusted rejections at 5%, out of 10 cells per model:

| model | Kupiec | Christoffersen cc | DQ | McNeil-Frey | Acerbi-Szekely Z2 | strict ESR | ESR v3 |
|---|---|---|---|---|---|---|---|
| hs | 2 | 7 | 8 | 0 | 1 | 6 | 0 |
| gjr-t | 3 | 2 | 4 | 2 | 5 | 1 | 1 |
| fhs | 0 | 0 | 0 | 2 | 0 | 1 | 0 |
| evt-pot | 0 | 0 | 0 | 1 | 1 | 1 | 0 |
| caviar-sav | 1 | 0 | 5 | 3 | n/a | 2 | 0 |

`gjr-t` has too many exceedances on the equity indices (for example 26 / 1403 = 1.9% at 1% on
NIKKEI225, Wilson 95% interval 1.3% to 2.7%). The Acerbi-Szekely test, which uses the whole
predictive distribution, flags it in 5 cells; strict ESR flags it in 1. `hs` adapts slowly
to volatility changes, so its exceedances cluster and the Christoffersen and DQ tests reject.
The per-cell table with Wilson intervals is in `results/study-v1/tables.md`.

### 4.3 Model comparison (FZ0 loss)

Model confidence sets (range statistic, stationary bootstrap with mean block length 10,
10,000 replications). Number of the 10 asset x level cells in which each model is included:

| model | 90% MCS | 75% MCS |
|---|---|---|
| caviar-sav | 9 | 6 |
| evt-pot | 9 | 9 |
| fhs | 9 | 8 |
| gjr-t | 9 | 8 |
| hs | 2 | 2 |

Pairwise Diebold-Mariano tests against `gjr-t` (HLN-corrected, unadjusted) reject at 5% only
for `hs` on ETHUSDT, at both levels (`hs` worse). The differences among the four
volatility-based models are small relative to their sampling error.

### 4.4 Crypto vs equity, calm vs turbulent

Strict-ESR rejections (raw / BH): crypto 6 / 2 of 20 cells, equity 5 / 4 of 30 cells. Four
of the six raw crypto rejections are on BTCUSDT at 1% (all four models other than `gjr-t`).

Regimes split the out-of-sample days by the ex-ante 63-day realized volatility, above or
below its per-asset median over the whole out-of-sample period (so the threshold is known
only afterwards; the split is descriptive, not a tradable signal). Pooled exceedance rates (about 4,240 days per regime and level):

| model | 1% calm | 1% turbulent | 2.5% calm | 2.5% turbulent |
|---|---|---|---|---|
| hs | 0.40% | 1.11% | 1.46% | 2.71% |
| gjr-t | 1.30% | 1.27% | 3.28% | 2.76% |
| fhs | 0.97% | 0.92% | 2.31% | 2.19% |
| evt-pot | 0.97% | 0.97% | 2.45% | 2.17% |
| caviar-sav | 1.04% | 1.13% | 2.78% | 2.24% |

`hs` overstates risk in calm periods and is close to nominal in turbulent ones, as expected
for an unconditional window. The conditional models are roughly stable across regimes.
Per-regime tests (Kupiec, strict ESR, ESR v3, FZ0, Acerbi-Szekely) are in
`results/study-v1/regimes.csv`.

## 5. Limitations

- **Few exceedances.** At 1% the equity series have 6 to 26 exceedances. ESR, McNeil-Frey and
  Acerbi-Szekely have little power there, and the ESR asymptotics are least reliable
  (section 3).
- **Study at the quick profile.** Parameters are refit every 21 days and the study's ESR
  p-values are asymptotic (no bootstrap); `configs/study_full.toml` was not run. The
  full-profile Monte Carlo (section 3.0; 1,000 replications per ESR size cell, one null DGP,
  `garch-t5`) shows the asymptotic strict ESR test oversized at the study's sample sizes
  (n = 1,400-2,100: about 7-8% at 5%), so the study's strict-ESR column overstates evidence
  against the forecasts somewhat, and its v3 column understates it. The bootstrap ESR studies
  (sections 3.1 and 3.2) cover alpha = 2.5% and 1% across GARCH and iid DGPs (true forecasts);
  estimated forecasts remain unmeasured.
- **One sample period.** 2021-2026 contains several stress episodes but is one realisation;
  the results are not a general ranking of the forecasters.
- **Data revisions.** FRED serves only the most recent 10 years of SP500, so a rerun after
  about 2027-01 cannot rebuild the first SP500 windows. The manifest hashes make any
  difference visible.
- **Multiple testing.** Only the strict ESR family is adjusted; the other tables are
  descriptive.
- **Specification choices** (constant mean, GJR(1,1), 10% EVT tail fraction, CAViaR-SAV with
  a constant ES/VaR ratio) were fixed in advance and not tuned.
- **R comparison** covers `esreg` and `esback` only. No R oracle was available for the VaR
  tests or Acerbi-Szekely (`rugarch` and `GAS` do not run in webR); those rely on
  closed-form and published values.
- **Budget.** The study now fits its 45 CPU-minute plan (15.9). The Monte Carlo needed
  cuts to the ESR replication counts at calibration time, when an ESR fit with the default
  covariance took 2-4 s at n = 2000 (partly BLAS oversubscription, since fixed); see
  section 3.
- **Full-size profiles.** `configs/mc_full.toml` was run (section 3.0): 19.1 CPU-hours on a
  Linux machine, well below the 55-105 projected from the 2026-10-24 re-timing
  (`scripts/retime_full.py`, `results/retime-full.json`, on a heavily loaded Windows machine
  and before two ESR DGPs were dropped). `configs/study_full.toml` remains projected only (59
  CPU-hours as re-timed, roughly 23-42 on a quiet machine; ESR bootstrap 50 of them, at
  0.8-1.6 s per resample).

## 6. Reproduce

```sh
uv sync
uv run tailcheck data fetch   --config configs/study.toml
uv run tailcheck study run    --config configs/study.toml --workers 4
uv run tailcheck study report --config configs/study.toml
uv run tailcheck mc run       --config configs/mc_quick.toml --workers 4
uv run tailcheck mc report    --config configs/mc_quick.toml
# section 3.0 (about 19 CPU-hours; resumable)
uv run tailcheck mc run       --config configs/mc_full.toml --workers 4
uv run tailcheck mc report    --config configs/mc_full.toml
# section 3.1 (about 5 CPU-hours; sessions of at most --max-minutes, rerun to resume)
uv run tailcheck mc boot-run    --config configs/mc_esr_boot.toml --workers 3 --max-minutes 36
uv run tailcheck mc boot-report --config configs/mc_esr_boot.toml
# section 3.1, why T* is narrower (about 2 CPU-hours; rerun to resume)
uv run python scripts/esr_boot_tstar_cause.py --workers 4
# section 3.2, misspecification block-Schur decomposition (~2.5 min wall on 4 workers)
uv run python scripts/esr_boot_misspec_decomp.py --workers 4
# section 3.2, alpha = 1% bootstrap ESR study (~20 min wall on 4 workers)
uv run tailcheck mc boot-run    --config configs/mc_esr_boot_alpha1.toml --workers 4
uv run tailcheck mc boot-report --config configs/mc_esr_boot_alpha1.toml
# esback on null data (Node 20+; steps in scripts/esback_null/esback_null.py)
```

Runs resume from `runs/<name>/units/`. The download depends on the sources serving the same
history (see the FRED limitation above).
