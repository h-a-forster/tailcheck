"""M4c: ESR backtests against esback 0.3.1 reference p-values."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tailcheck.dist import draw_std_t, std_t_var_es
from tailcheck.esr_backtest import esr_backtest

FIX = Path(__file__).parent / "fixtures" / "r"
REF = json.loads((FIX / "outputs" / "r_reference.json").read_text())
FC = pd.read_csv(FIX / "inputs" / "forecasts.csv")
EXAMPLE = pd.read_csv(Path(__file__).parent.parent / "examples" / "garch_t5.csv")
FAST = {("true", 0.025, 1, "scl_N"), ("normal", 0.025, 3, "scl_sp"), ("scale", 0.01, 2, "scl_N")}


def _case_id(c: dict) -> str:
    return f"{c['set']}-{c['alpha']}-v{c['version']}-{c['sigma_est']}"


def _run(case: dict, compat: bool) -> float:
    tag = "025" if case["alpha"] == 0.025 else "01"
    res = esr_backtest(
        FC.r,
        FC[f"e_{case['set']}_{tag}"],
        case["alpha"],
        case["version"],
        q=FC[f"q_{case['set']}_{tag}"],
        sigma_est=case["sigma_est"],
        seed=1,
        _esreg_compat_g2pp=compat,
    )
    return float(res.details["pvalue_two_sided"])


CASES = [
    pytest.param(
        c,
        id=_case_id(c),
        marks=[]
        if (c["set"], c["alpha"], c["version"], c["sigma_est"]) in FAST
        else [pytest.mark.slow],
    )
    for c in REF["esr"]
]


@pytest.mark.parametrize("case", CASES)
def test_esr_pvalues_match_esback_in_compat_mode(case: dict) -> None:
    """With esreg's G2'' reproduced, p-values match esback (DESIGN 7 tolerances)."""
    tol = 0.01  # observed maximum 0.006 over all 36 cases
    assert _run(case, compat=True) == pytest.approx(case["pvalue_twosided_asymptotic"], abs=tol)


def test_esr_default_differs_from_esback_through_g2pp() -> None:
    """Documented discrepancy: with the correct G2'' the strict ESR p-value moves (here by
    about 0.25 at alpha = 1%); see docs/esreg-covariance.md."""
    case = next(
        c
        for c in REF["esr"]
        if (c["set"], c["alpha"], c["version"], c["sigma_est"]) == ("true", 0.01, 1, "scl_N")
    )
    ours = _run(case, compat=False)
    assert abs(ours - case["pvalue_twosided_asymptotic"]) > 0.1


def test_esr_v3_one_sided_and_details() -> None:
    res = esr_backtest(FC.r, FC.e_normal_025, 0.025, 3, sigma_est="scl_N", seed=1)
    assert res.alternative == "less" and res.df is None
    assert res.pvalue == res.details["pvalue_less"]
    assert res.statistic < 0  # normal ES is too thin for t5 data
    assert len(res.details["coef_e"]) == 1


def test_esr_too_few_hits_is_nan() -> None:
    r = np.random.default_rng(0).standard_normal(100)
    res = esr_backtest(r, np.full(100, -2.3) + 0.01 * r, 0.025)
    assert math.isnan(res.pvalue) and "too few" in res.details["reason"]


@pytest.mark.parametrize(
    ("version", "c"),
    [(1, 1e-11), (1, 1e-7), (1, 1e-3), (3, 1e-3), (1, 1e7)],
    ids=["sub-eps23", "tiny", "decimal-low-vol", "decimal-low-vol-v3", "currency"],
)
def test_esr_statistic_does_not_depend_on_scale(version: int, c: float) -> None:
    """A correct model must not be rejected because its returns are not in percent."""
    r, e = EXAMPLE.r.to_numpy(), EXAMPLE.e.to_numpy()
    base = esr_backtest(r, e, 0.025, version, seed=1).statistic  # type: ignore[arg-type]
    scaled = esr_backtest(r * c, e * c, 0.025, version, seed=1).statistic  # type: ignore[arg-type]
    assert scaled == pytest.approx(base, rel=0.01)


def test_esr_invalid_options_raise() -> None:
    r, e = FC.r.to_numpy(), FC.e_true_025.to_numpy()
    for bad in (
        {"sparsity": "x"},
        {"sigma_est": "x"},
        {"early_stopping": -1},
        {"early_stopping": True},
        {"early_stopping": 1.5},
        {"n_boot": -1},
        {"n_boot": True},
        {"n_boot": 1.5},
        {"version": True},
        {"version": 1.0},
        {"seed": -1},
        {"seed": -10, "early_stopping": 0, "n_boot": 2},
        {"seed": True},
    ):
        with pytest.raises(ValueError):
            esr_backtest(r, e, 0.025, **bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("version", [1, 2])
def test_esr_constant_forecasts_are_undefined_for_v1_v2(version: int) -> None:
    n = len(FC)
    res = esr_backtest(
        FC.r.to_numpy(),
        np.full(n, -2.7),
        0.025,
        version,  # type: ignore[arg-type]
        q=np.full(n, -2.0),
        seed=1,
    )
    assert math.isnan(res.pvalue) and "constant" in res.details["reason"]


def test_esr_v3_constant_forecast_uses_intercept_only_quantile() -> None:
    """Version 3 handles constant forecasts via an intercept-only quantile equation (r-e)~1|1."""
    n = len(FC)
    r = FC.r.to_numpy()
    e_const = np.full(n, -2.7)
    res = esr_backtest(r, e_const, 0.025, 3, seed=1)
    assert math.isfinite(res.statistic) and 0.0 <= res.pvalue <= 1.0
    assert res.alternative == "less" and res.df is None
    assert res.details["intercept_only_q"] is True
    assert len(res.details["coef_q"]) == 1 and len(res.details["coef_e"]) == 1
    assert len(res.details["se_q"]) == 1 and len(res.details["se_e"]) == 1
    assert res.details["sparsity"] == "iid" and res.details["sigma_est"] == "ind"
    assert res.details["misspec"] is False
    # Non-integer n*alpha (550 * 0.01 = 5.5) must match misspec=False without rounding jump
    r550 = np.random.default_rng(19).standard_t(5, 550)
    e550 = np.full(550, -3.5)
    c_def = esr_backtest(r550, e550, 0.01, 3, seed=1)
    c_nom = esr_backtest(r550, e550, 0.01, 3, misspec=False, seed=1)
    assert c_def.details["misspec"] is False
    assert c_def.statistic == pytest.approx(c_nom.statistic, rel=1e-12)


def test_esr_v3_constant_forecast_matches_remark_210_and_directionality() -> None:
    """With misspec=False the intercept-only SE equals DB (2019) Remark 2.10 exactly."""
    rng = np.random.default_rng(17)
    n, a = 2000, 0.025
    r = rng.standard_normal(n)
    # True normal ES at 2.5% is about -2.3378
    under = esr_backtest(r, np.full(n, -1.0), a, 3, misspec=False, seed=1)
    over = esr_backtest(r, np.full(n, -5.0), a, 3, misspec=False, seed=1)
    assert under.statistic < -5.0 and under.pvalue < 1e-6
    assert over.statistic > 5.0 and over.pvalue > 0.9999

    # Closed-form Remark 2.10 ES variance: (v / a + (1 - a) / a * (q - e)^2) / n
    y = r - (-1.0)
    q_hat = under.details["coef_q"][0]
    e_hat = under.details["coef_e"][0]
    neg = (y - q_hat)[y - q_hat <= 0]
    v = float(np.var(neg, ddof=1))
    expected_se = math.sqrt((v / a + (1 - a) / a * (q_hat - e_hat) ** 2) / n)
    assert under.details["se_e"][0] == pytest.approx(expected_se, rel=1e-7)


@pytest.mark.parametrize("c", [1e-8, 1e-3, 1e8], ids=["tiny-1e-8", "decimal", "currency-1e8"])
def test_esr_v3_constant_forecast_scale_and_shift_invariance(c: float) -> None:
    rng = np.random.default_rng(23)
    r = rng.standard_normal(800)
    e = np.full(800, -2.3)
    base = esr_backtest(r, e, 0.025, 3, seed=2)
    scaled = esr_backtest(r * c, e * c, 0.025, 3, seed=2)
    shifted = esr_backtest(r + 5.0, e + 5.0, 0.025, 3, seed=2)
    assert scaled.statistic == pytest.approx(base.statistic, rel=1e-2)
    assert shifted.statistic == pytest.approx(base.statistic, rel=1e-3)
    assert shifted.pvalue == pytest.approx(base.pvalue, abs=1e-4)


def test_esr_v3_constant_returns_with_varying_forecast_is_undefined() -> None:
    """Constant returns r with varying e make y = r - e collinear with xq = e (zero conditional
    variance); v3 must return nan cleanly without hitting singular-covariance BFGS overflow."""
    import warnings

    e_var = FC.e_true_025.to_numpy()[:600]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for c in (-1.0, 0.0, 1.0, 2.5):
            res = esr_backtest(np.full(len(e_var), c), e_var, 0.025, 3, seed=1)
            assert math.isnan(res.pvalue) and "constant returns" in res.details["reason"]
    assert not caught


def test_esr_v3_constant_forecast_zero_and_all_exceedances() -> None:
    """Constant e far below all returns (0 hits) or far above all returns (all hits) stays finite
    and points in the right direction for one-sided v3."""
    r = np.random.default_rng(31).standard_normal(600)
    zero_hits = esr_backtest(r, np.full(600, -10.0), 0.025, 3, seed=1)
    assert zero_hits.statistic > 10.0 and zero_hits.pvalue > 0.9999
    all_hits = esr_backtest(r, np.full(600, 10.0), 0.025, 3, seed=1)
    assert all_hits.statistic < -10.0 and all_hits.pvalue < 1e-6


def test_esr_v3_constant_forecast_bootstrap_and_edge_cases() -> None:
    rng = np.random.default_rng(29)
    r = rng.standard_normal(600)
    e = np.full(600, -2.3)
    b1 = esr_backtest(r, e, 0.025, 3, n_boot=19, seed=5, _also_esback_g2pp=True)
    b2 = esr_backtest(r, e, 0.025, 3, n_boot=19, seed=5)
    assert b1.details["n_boot_failed"] == 0
    assert b1.details["pvalue_bootstrap"] == b2.details["pvalue_bootstrap"]
    assert 0.0 < b1.details["pvalue_bootstrap"] <= 1.0
    assert math.isfinite(b1.details["pvalue_esback_g2pp"])

    # Constant r and constant e -> zero-variance response returns nan cleanly
    zero_var = esr_backtest(np.full(500, -1.0), np.full(500, -2.0), 0.025, 3, seed=1)
    assert math.isnan(zero_var.pvalue) and "constant response" in zero_var.details["reason"]

    # Intercept-only needs n*alpha >= kq + ke + 1 = 3 (smaller than 4 when xq has slope)
    small_ok = esr_backtest(rng.standard_normal(140), np.full(140, -2.3), 0.025, 3, seed=1)
    assert math.isfinite(small_ok.pvalue)
    too_small = esr_backtest(rng.standard_normal(100), np.full(100, -2.3), 0.025, 3, seed=1)
    assert math.isnan(too_small.pvalue) and "too few" in too_small.details["reason"]


def test_esr_compat_flag_reaches_the_bootstrap() -> None:
    """T0 and T* must use the same covariance, or the compat p-value mixes two tests."""
    kw = {"n_boot": 2, "seed": 1, "_keep_boot_stats": True}
    r, e = FC.r.to_numpy()[:600], FC.e_scale_025.to_numpy()[:600]
    plain = esr_backtest(r, e, 0.025, 1, **kw).details["bootstrap_stats"]  # type: ignore[arg-type]
    compat = esr_backtest(
        r,
        e,
        0.025,
        1,
        _esreg_compat_g2pp=True,
        **kw,  # type: ignore[arg-type]
    ).details["bootstrap_stats"]
    assert plain != compat


def test_esr_version2_needs_q() -> None:
    with pytest.raises(ValueError):
        esr_backtest(FC.r, FC.e_true_025, 0.025, 2)
    with pytest.raises(ValueError):
        esr_backtest(FC.r, FC.e_true_025, 0.025, 4)  # type: ignore[arg-type]


def test_esr_bootstrap_seeded() -> None:
    n = 600
    a = esr_backtest(FC.r[:n], FC.e_true_025[:n], 0.025, 3, n_boot=9, sigma_est="scl_N", seed=3)
    b = esr_backtest(FC.r[:n], FC.e_true_025[:n], 0.025, 3, n_boot=9, sigma_est="scl_N", seed=3)
    assert a.details["pvalue_bootstrap"] == b.details["pvalue_bootstrap"]
    assert 0 < a.details["pvalue_bootstrap"] <= 1
    assert "pvalue_bootstrap_two_sided" not in a.details
    assert a.details["n_boot"] == 9


def test_esr_warns_on_indefinite_hessian_lambda(monkeypatch: pytest.MonkeyPatch) -> None:
    """An indefinite Lambda (which can happen under misspec=True at small alpha) is recorded
    in details['warnings'] without discarding valid cov_e fits; _is_posdef is scale-invariant."""
    from tailcheck import esr_backtest as eb

    real_vcov = eb.vcov_details

    def bad_lambda(*args: object, **kwargs: object) -> tuple[np.ndarray, dict]:
        cov, info = real_vcov(*args, **kwargs)  # type: ignore[arg-type]
        lam = np.asarray(info["lambda"], float).copy()
        lam[-1, -1] = -abs(lam[-1, -1]) - 1e-3
        info = {**info, "lambda": lam, "warnings": list(info.get("warnings", []))}
        return cov, info

    monkeypatch.setattr(eb, "vcov_details", bad_lambda)
    res = esr_backtest(FC.r[:600], FC.e_true_025[:600], 0.025, 3, sigma_est="scl_N", seed=1)
    assert math.isfinite(res.pvalue)
    assert "Hessian Lambda not positive definite" in res.details["warnings"]

    # Scale-invariant PD check handles ill-conditioned currency-scale matrices cleanly
    base_m = np.array([[1.0, 0.5], [0.5, 1.0]])
    d = np.diag([1e-7, 1.0])
    assert eb._is_posdef(d @ base_m @ d)
    assert not eb._is_posdef(np.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.parametrize("version", [1, 3])
def test_esr_indefinite_lambda_warning_never_masks_indefinite_cov_e(
    monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """When both Lambda and cov_e are indefinite, esr_backtest must still return nan."""
    from tailcheck import esr_backtest as eb

    real_vcov = eb.vcov_details

    def bad_both(*args: object, **kwargs: object) -> tuple[np.ndarray, dict]:
        cov, info = real_vcov(*args, **kwargs)  # type: ignore[arg-type]
        lam = np.asarray(info["lambda"], float).copy()
        lam[-1, -1] = -abs(lam[-1, -1]) - 1e-3
        cov_bad = np.asarray(cov, float).copy()
        cov_bad[-1, -1] = -abs(cov_bad[-1, -1]) - 1e-3
        info = {**info, "lambda": lam, "warnings": list(info.get("warnings", []))}
        return cov_bad, info

    monkeypatch.setattr(eb, "vcov_details", bad_both)
    res = esr_backtest(
        FC.r[:600],
        FC.e_true_025[:600],
        0.025,
        version,  # type: ignore[arg-type]
        sigma_est="scl_N",
        seed=1,
    )
    assert math.isnan(res.pvalue) and "not positive definite" in res.details["reason"]


@pytest.mark.slow
def test_esr_v1_size_small_mc() -> None:
    """ESR v1 asymptotic size at R = 60, n = 1000, iid t5 with true forecasts: loose bound
    (the test is known to be oversized in small samples)."""
    rng = np.random.default_rng(20261023)
    n, a, reps = 1000, 0.025, 60
    q, e = std_t_var_es(5.0, a)
    rej = 0
    for _ in range(reps):
        s = np.exp(0.3 * rng.standard_normal(n))
        r = s * draw_std_t(rng, 5.0, n)
        rej += esr_backtest(r, e * s, a, 1, sigma_est="scl_N", seed=1).reject()
    assert rej / reps <= 0.25


# --- bootstrap p-values against esback's bootstrap (distributional check) ---------------

BOOT_REF_PATH = FIX / "outputs" / "r_esr_bootstrap.json"
BOOT_REF = json.loads(BOOT_REF_PATH.read_text()) if BOOT_REF_PATH.exists() else {"cases": []}


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", BOOT_REF["cases"], ids=[f"{c['set']}-v{c['version']}" for c in BOOT_REF["cases"]]
)
def test_esr_bootstrap_pvalues_match_esback(case: dict) -> None:
    """Same data and B as esback's bootstrap; the random streams differ, so p-values agree
    only within Monte Carlo error (sd of a difference <= 0.032 at B = 499). The misspecified
    ``scale`` cases have small p-values that a centring or tail-direction error would push
    towards 0.5 or 1."""
    b = int(BOOT_REF["B"])
    res = esr_backtest(
        FC.r,
        FC[f"e_{case['set']}_025"],
        case["alpha"],
        case["version"],
        q=FC[f"q_{case['set']}_025"],
        sigma_est="scl_sp",
        n_boot=b,
        seed=20261024,
        _esreg_compat_g2pp=True,
        _keep_boot_stats=True,
    )
    d = res.details
    assert d["n_boot_failed"] < 0.05 * b
    if case["version"] == 3:
        assert "pvalue_bootstrap_two_sided" not in d
        assert d["pvalue_bootstrap"] == pytest.approx(case["pvalue_onesided_bootstrap"], abs=0.1)
        tb = np.asarray(d["bootstrap_stats"])
        p_two_ref = (1 + int(np.sum(np.abs(tb) >= abs(res.statistic)))) / (len(tb) + 1)
        assert p_two_ref == pytest.approx(case["pvalue_twosided_bootstrap"], abs=0.1)
    else:
        assert d["pvalue_bootstrap"] == pytest.approx(case["pvalue_twosided_bootstrap"], abs=0.1)
