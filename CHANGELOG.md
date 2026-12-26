# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This
project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Full-profile Monte Carlo results (`results/mc-full/`, 815 cells, 4,036,400 replications)
  and `scripts/mc_timing.py`.
- Reproducible benchmark figures (`scripts/make_figures.py`, `docs/figures/*.png`).
- Constant-forecast ESR v3 support via intercept-only joint regression `(r - e) ~ 1 | 1`
  (forcing `iid` sparsity, `ind` truncated variance, and `misspec=False`).
- Block-Schur misspecification decomposition (`scripts/esr_boot_misspec_decomp.py`,
  `results/mc-esr-boot/misspec_decomp.json`) and alpha = 1% bootstrap ESR study
  (`configs/mc_esr_boot_alpha1.toml`, `results/mc-esr-boot-alpha1/`).
- Indefinite Hessian `Lambda` warning in `esr_backtest` `details["warnings"]` and
  scale-invariant positive-definiteness check on `cov_e`.

### Changed

- `esr_backtest` version 3 omits `pvalue_bootstrap_two_sided` (matching Bayer & Dimitriadis
  2022 one-sided v3) after isolating the `1/alpha^3` misspecification cross-term inflating
  resample SEs.
- Strict input validation across public functions: reject `bool` arrays/scalars and
  non-integer counts/seeds/versions with `ValueError`, validate `rolling_forecast` bounds,
  reject duplicate or zero-variance-pair columns in `model_confidence_set` (returning all
  models included at `p = 1.0` when all columns are identical), and require `nobs > k` in
  `dynamic_quantile`.

### Fixed

- `esr_boot.collect_boot`: use `<= level` (not `< level`) for discrete exact-bootstrap
  p-values `(1 + count) / (B + 1)` so `B = 19` and `B = 99` achieve nominal size (historical
  `results/mc-esr-boot/size_power.csv` predates this fix).
- `esreg.covariance`: force `misspec=False` for intercept-only fits (`kq = ke = 1`) to avoid
  `O(1/n)` order-statistic SE distortion when `n * alpha` is non-integer; standardize data in
  `bandwidth_sj` to prevent overflow/underflow at extreme scales (`1e±50`) and guard
  non-positive curvature estimates; guard zero-residual `location_scale_fit` against BFGS
  overflow.
- `esreg.estimator` & `quantreg`: align ILS candidate intercept repair threshold with the
  `-0.01 * unit` barrier; use magnitude-aware LP column scaling on covariates (and on `y`
  only when `max(|y|) / scale_of(y) > 1e10`) to avoid HiGHS failures on near-constant
  covariates without shrinking slacks on large-offset responses; validate empty arrays and
  bandwidth parameters.
- `es_tests.mcneil_frey`: rescale exceedance residuals before computing `sd` (preventing
  floating-point noise false rejections and `1e±155` overflow/underflow), standardize centred
  residuals before bootstrap tie detection, guard overflowed residuals, and retain `±inf`
  bootstrap draws when `bsd == 0` with nonzero mean.
- `esr_backtest`: validate `seed`, `version`, `n_boot`, and `early_stopping` upfront; enforce
  `MIN_TAIL_OBS` inside `_bootstrap`; record actual `info["misspec"]`.
- `var_tests`: scale `dynamic_quantile`'s VaR regressor by `max(|q|)` before computing RMS
  (preventing squaring overflow/underflow at `1e±155`+) and record `details["reason"]` for
  all symmetric degenerate transition tables in `christoffersen_independence`.
- `forecasters`: clamp GJR variance recursion parameters (`alpha + gamma >= 0`, `s2 >= 0`) so
  solver tolerance cannot produce negative variance; reject constant windows cleanly in GARCH
  forecasters; use `inf` penalty and scale-aware VaR floor in `CaviarSAV`; validate finite
  inputs in `empirical_var_es`, `fit_gpd_tail`, and `gpd_var_es`.
- `checkpoint`, `data`, `cli`, `study.runner`: prevent payload `"unit"` key from overwriting
  `unit_id`; wrap `BadZipFile`/`EmptyDataError` in `DataError`; validate `--max-minutes` and
  `--seed`; guard `vol_lookback` and empty regime masks.
- Documentation parity across `README.md`, `REPORT.md`, `docs/esreg-covariance.md`, and
  `docs/DESIGN.md`.

## [0.1.0] - 2026-10-30

First release. Not on PyPI; install from GitHub.

### Added

- `tailcheck.var_tests`: Kupiec POF, Christoffersen independence and conditional coverage,
  Engle-Manganelli dynamic quantile (rank-aware degrees of freedom), Basel traffic light with
  the BCBS (1996) plus factors.
- `tailcheck.es_tests`: Acerbi-Szekely Z1 and Z2 with a simulated null
  (`acerbi_szekely_test`, `location_scale_simulator`) and the McNeil-Frey exceedance-residual
  bootstrap-t test.
- `tailcheck.esreg`: joint linear quantile/ES regression (Dimitriadis and Bayer 2019) written
  from the paper: Fissler-Ziegel losses for all G1/G2 choices, exact LP quantile regression
  (HiGHS), iterated-local-search M-estimator, and the sandwich covariance with iid/nid
  sparsity, ind/scl_N/scl_sp truncated-variance estimators, a Sheather-Jones bandwidth and
  the misspecification-robust terms (derivation in `docs/esreg-covariance.md`).
- `tailcheck.esr_backtest`: Bayer-Dimitriadis (2022) strict, auxiliary and strict-intercept
  ESR backtests with asymptotic and bootstrap p-values.
- `tailcheck.scoring`: FZ0 loss, Diebold-Mariano with Newey-West variance and the
  Harvey-Leybourne-Newbold correction, model confidence set wrapper around `arch`.
- `tailcheck.forecasters`: historical simulation, GJR-GARCH-t, filtered HS, EVT-POT and
  CAViaR-SAV, with a rolling-window driver and no-look-ahead tests.
- `tailcheck.data`: Binance spot klines (SHA-256 verified, millisecond/microsecond timestamp
  detection) and FRED downloads with a cached snapshot and a hash manifest.
- `tailcheck.checkpoint`: resumable unit store with atomic writes and a progress log; capped
  process pool (4 workers, single-threaded BLAS).
- Study (`tailcheck study run|report`) and Monte Carlo (`tailcheck mc run|report`) runners,
  `tailcheck backtest <csv>`, and `tailcheck data fetch`.
- R reference fixtures from `esreg` 0.6.2, `esback` 0.3.1 and `quantreg` 6.1 generated with
  webR (`scripts/r_fixtures/`), committed as JSON; the tests never need R.
- `REPORT.md` with the quick-profile study and Monte Carlo results.
- `tailcheck.montecarlo.esr_boot` and `tailcheck mc boot-run | boot-report`: size and power
  of the bootstrap ESR tests, by the warp-speed method (one resample per replication) and
  by the full bootstrap, paired with the asymptotic p-values of the same replications.
  Config `configs/mc_esr_boot.toml`; results in `results/mc-esr-boot/`.
- `run_units(max_seconds=...)` and `--max-minutes` on `mc boot-run`: stop starting units
  after a time budget; a rerun resumes.
- Monte Carlo report: chunk-clustered intervals (`lo_chunk`, `hi_chunk`) and the design
  effect per cell in `size_power.csv`.
- `scripts/esback_null/`: `esback`'s asymptotic ESR tests on simulated null data through
  webR, next to tailcheck on the same samples (`results/esback-null/`).
- `scripts/retime_full.py`: re-times samples of the full-size profiles
  (`results/retime-full.json`).

### Changed (during the pre-release audits)

- Run sessions (`study run`, `mc run`, `mc boot-run`) print units done/expected, failures
  and whether they stopped at the time budget, and exit with code 3 when the run is
  incomplete. The Python functions return `RunResult` instead of the run directory.
- Reports (`study report`, `mc report`, `mc boot-report`) refuse a partial run unless
  `--allow-partial`; `summary.json` now records `complete`, `expected` and `done`.
- The run config hash ignores `[run] workers`; runs started under the old hash still resume.
  Hashes quoted in REPORT.md and the committed `summary.json` files are the old
  whole-config hashes; a regenerated report prints the new one.
- The sdist now includes `examples/` (used by the CLI test and the quick start) and
  `REPORT.md`.
- Tighter R-fixture tolerances (quantile regression 1e-10, covariance 1e-5 / 1%, ESR
  p-values 0.01, `bw.SJ` 1%).

### Fixed (pre-release audits)

- Worker processes really run with one BLAS thread: the thread variables are set in the
  parent while the pool runs and `threadpoolctl` limits the live pools (before, OpenBLAS
  kept its full pool in every worker). Adds the `threadpoolctl` dependency.
- Resume safety: run manifests record the input-data SHA-256s and package version, and a
  resume on different inputs is refused; a changed source hash warns. The study's compare
  unit waits for every configured forecaster, so a forecaster that only succeeds on a rerun
  is no longer left out of the MCS/DM results.
- `study report` / `mc report` open the run read-only and write nothing when there is no
  finished run (before, they truncated `results/<name>/*.csv` and crashed).
- `bandwidth_sj` uses O(n) memory (blocked pair differences, identical results) and bins
  the data above n = 10,000 (before, O(n^2) memory, about 8 GB at n = 20,000).
- Downloads are written atomically; malformed Binance checksum files are refetched and a
  mismatch is retried once; non-finite prices are rejected; FRED CSVs are validated before
  caching.
- CLI: bad input gives `error: ...` and exit code 2 instead of a traceback; unknown
  `--stages` values are rejected; `[run] workers` is the default for `--workers`.
- Monte Carlo: the Acerbi-Szekely null sample is drawn per chunk instead of once per cell;
  the size-distortion band follows `level`; the `slow-vol` DGP is renamed `unconditional`
  (it is constant-sigma forecasts on the GARCH data). Ignored config keys removed.
- Study and quick Monte Carlo regenerated with the fixed code (`REPORT.md`).
- `christoffersen_independence`: a single hit on the first day no longer reports
  `reason = "no exceedances"`; it reports `"no transitions into a hit"`.

### Findings

- `esreg` 0.6.2 returns `-1/z^3` for the second derivative of G2 type 1 (correct: `-2/z^3`).
  It changes misspecification-robust ESR p-values (by up to 0.25 on the reference fixtures).
  Minimal repro: `scripts/r_fixtures/g2pp_repro.R`; analysis in `docs/esreg-covariance.md`.
  tailcheck uses the correct formula. Draft upstream report: `docs/upstream/esreg-g2pp.md`.
- The asymptotic ESR v3 test is conservative because the ES-intercept standard error is
  negatively correlated with the estimate (about -0.5), not because of bias (0.09 sd) or a
  uniformly inflated SE; an oracle-SE test has correct size (REPORT section 3).
- The bootstrap restores the size of the one-sided ESR v3 test (4.3% at 5%, against 1.3%
  asymptotically) and nearly doubles its power; `esback`'s asymptotic v3 is equally
  conservative (0 of 250 null samples). See REPORT section 3.1.

### Known limitations

- In the quick Monte Carlo the one-sided ESR v3 test (asymptotic) is conservative (0-1%
  rejections at 5%), Christoffersen independence is undersized and the dynamic quantile
  test is oversized at alpha = 1%. See `REPORT.md` section 3.
- Only the quick study and Monte Carlo profiles and the bootstrap ESR size/power study have
  been run; the full-size profiles have not (see `REPORT.md` section 5 for their cost).
