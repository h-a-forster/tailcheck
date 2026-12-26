"""M4a/M4b: joint quantile/ES regression, loss, quantile regression and covariance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from tailcheck.esreg import G1, G2, esr_loss, esreg, gfuns, vcov_asymptotic
from tailcheck.esreg.covariance import bandwidth, bandwidth_sj, vcov_details
from tailcheck.esreg.estimator import ESRegFit, alpha_tilde
from tailcheck.esreg.quantreg import hall_sheather, quantile_regression
from tailcheck.scoring import fz0_loss

FIX = Path(__file__).parent / "fixtures" / "r"
REF = json.loads((FIX / "outputs" / "r_reference.json").read_text())


def _dgp2() -> tuple[np.ndarray, np.ndarray]:
    x, y = np.loadtxt(FIX / "inputs" / "dgp2.csv", delimiter=",", skiprows=1).T
    return x, y


def _fit_at(coef: list[float], y: np.ndarray, x: np.ndarray | None) -> ESRegFit:
    c = np.asarray(coef)
    xm = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones_like(x), x])
    k = xm.shape[1]
    return ESRegFit(c[:k], c[k:], np.nan, 0.025, G1.ZERO, G2.NEG_INV, y, xm, xm, 0, float(y.max()))


# ---------------------------------------------------------------- G functions and loss


@pytest.mark.parametrize("kind", list(G2))
def test_g2_derivatives_by_finite_differences(kind: G2) -> None:
    z = np.array([-3.0, -1.2, -0.4]) if kind in gfuns.NEGATIVE_DOMAIN else np.array([-2, 0.3, 1.5])
    h = 1e-5
    np.testing.assert_allclose(
        (gfuns.curly_g2(z + h, kind) - gfuns.curly_g2(z - h, kind)) / (2 * h),
        gfuns.g2(z, kind),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        (gfuns.g2(z + h, kind) - gfuns.g2(z - h, kind)) / (2 * h),
        gfuns.g2_prime(z, kind),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        (gfuns.g2_prime(z + h, kind) - gfuns.g2_prime(z - h, kind)) / (2 * h),
        gfuns.g2_prime_prime(z, kind),
        rtol=1e-5,
    )


def test_g2_type1_second_derivative_is_minus_two_over_z_cubed() -> None:
    assert gfuns.g2_prime_prime(np.array([-2.0]), G2.NEG_INV)[0] == pytest.approx(0.25)


def test_g2_logistic_extreme_arguments_do_not_overflow() -> None:
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    assert np.all(np.isfinite(gfuns.curly_g2(z, G2.LOGISTIC)))
    assert np.all(np.isfinite(gfuns.g2(z, G2.LOGISTIC)))
    assert np.all(np.isfinite(gfuns.g2_prime(z, G2.LOGISTIC)))
    g2pp = gfuns.g2_prime_prime(z, G2.LOGISTIC)
    assert np.all(np.isfinite(g2pp))
    assert g2pp[0] == 0.0 and g2pp[2] == 0.0 and g2pp[4] == 0.0
    assert g2pp[1] == pytest.approx(-g2pp[3], rel=1e-12)


def test_g1() -> None:
    z = np.array([-1.0, 2.0])
    np.testing.assert_array_equal(gfuns.g1(z, G1.IDENTITY), z)
    np.testing.assert_array_equal(gfuns.g1_prime(z, G1.ZERO), 0.0)


def test_loss_equals_fz0() -> None:
    rng = np.random.default_rng(0)
    r = rng.standard_normal(500)
    q = -1.9 + 0.1 * rng.standard_normal(500)
    e = q - 0.4 - 0.1 * rng.random(500)
    np.testing.assert_allclose(esr_loss(r, q, e, 0.025), fz0_loss(r, q, e, 0.025), atol=1e-12)
    with pytest.raises(ValueError):
        esr_loss(r, q, -e, 0.025)


def test_loss_minimised_at_truth() -> None:
    rng = np.random.default_rng(1)
    r = rng.standard_normal(200_000)
    q0, e0 = stats.norm.ppf(0.025), -stats.norm.pdf(stats.norm.ppf(0.025)) / 0.025
    base = esr_loss(r, np.full_like(r, q0), np.full_like(r, e0), 0.025, G1.IDENTITY, G2.INV_SQRT)
    for dq, de in [(0.15, 0), (-0.15, 0), (0, 0.2), (0, -0.2)]:
        other = esr_loss(
            r, np.full_like(r, q0 + dq), np.full_like(r, e0 + de), 0.025, G1.IDENTITY, G2.INV_SQRT
        )
        assert other.mean() > base.mean()


# ---------------------------------------------------------------- quantile regression


@pytest.mark.parametrize("i", range(4))
def test_quantile_regression_matches_r(i: int) -> None:
    x, y = _dgp2()
    ref = REF["rq"][i]
    b = quantile_regression(y, np.column_stack([np.ones_like(x), x]), ref["tau"])
    np.testing.assert_allclose(b, ref["coef"], atol=1e-10)


def test_quantile_regression_intercept_only_is_order_statistic() -> None:
    y = np.random.default_rng(3).standard_normal(401)
    b = quantile_regression(y, np.ones((401, 1)), 0.1)
    assert b[0] == np.sort(y)[40]  # ceil(401 * 0.1) = 41st smallest


@pytest.mark.parametrize(
    ("n", "alpha", "h"),
    [(1000, 0.025, 0.01313628), (2000, 0.025, 0.01042628), (500, 0.01, 0.00884657)],
)
def test_hall_sheather(n: int, alpha: float, h: float) -> None:
    assert hall_sheather(n, alpha) == pytest.approx(h, abs=1e-8)


def test_bandwidth_shrink() -> None:
    assert hall_sheather(250, 0.01) == pytest.approx(0.011146, abs=1e-6)
    h, warn = bandwidth(250, 0.01)
    assert h == pytest.approx(0.009) and warn is not None


def test_alpha_tilde() -> None:
    assert alpha_tilde(0.025) == pytest.approx(0.0096987404, abs=1e-9)
    assert alpha_tilde(0.01) == pytest.approx(0.0038469647, abs=1e-9)


# ---------------------------------------------------------------- estimator


@pytest.mark.parametrize("i", range(3))
def test_esreg_matches_r_loss_and_coefficients(i: int) -> None:
    x, y = _dgp2()
    ref = REF["esreg"][i]
    fit = esreg(y, x, x, 0.025, G1(ref["g1"]), G2(ref["g2"]), seed=1)
    assert fit.loss <= ref["loss"] + 1e-7
    cov = vcov_asymptotic(_fit_at(REF["vcov_coef"], y, x), "nid", "scl_N", False)
    se = np.sqrt(np.diag(cov))
    assert np.all(np.abs(fit.coef - np.asarray(ref["coef"])) <= 0.05 * se)


def test_esreg_validation() -> None:
    with pytest.raises(ValueError):
        esreg(np.zeros(50), None, None, 0.025)  # 1.25 expected tail obs < 3
    with pytest.raises(ValueError):
        esreg(np.r_[np.zeros(9), np.nan], None, None, 0.5)


def test_esreg_scale_equivariance() -> None:
    x, y = _dgp2()
    a = esreg(y, x, x, 0.025, seed=2)
    b = esreg(3 * y, x, x, 0.025, seed=2)
    np.testing.assert_allclose(b.coef, 3 * a.coef, rtol=2e-3, atol=2e-3)
    small = esreg(1e-4 * y, x, x, 0.025, seed=2)  # the ES of y sits inside the absolute barrier
    np.testing.assert_allclose(small.coef, 1e-4 * a.coef, rtol=2e-3, atol=2e-7)


def test_esreg_consistency_dgp2() -> None:
    """DB 2019 DGP-(2) at n = 20,000: estimates within 4 estimated SEs of the truth."""
    rng = np.random.default_rng(11)
    n = 20_000
    x = rng.chisquare(1, n)
    y = -x + (1 + 0.5 * x) * rng.standard_normal(n)
    fit = esreg(y, x, x, 0.025, early_stopping=2, seed=1)
    truth = np.array([-1.959964, -1.979982, -2.337803, -2.168901])
    se = np.sqrt(np.diag(vcov_asymptotic(fit, "nid", "scl_N", True)))
    assert np.all(np.abs(fit.coef - truth) <= 4 * se), (fit.coef, se)


# ---------------------------------------------------------------- covariance


def _cases() -> list[int]:
    return list(range(len(REF["vcov"])))


@pytest.mark.parametrize("i", _cases())
def test_vcov_matches_r_at_r_coefficients(i: int) -> None:
    x, y = _dgp2()
    case = REF["vcov"][i]
    if case["sparsity"] == "iid":
        pytest.skip("iid sparsity differs from esreg (documented in docs/esreg-covariance.md)")
    fit = _fit_at(REF["vcov_coef"], y, x)
    r_cov = np.asarray(case["cov"]).reshape(4, 4)
    # observed: 4e-6 (scl_N; the location-scale PMLE optimisers differ slightly), 0.4% (scl_sp;
    # KDE binning); tested with about 2.5x margin
    tol = 1e-5 if case["sigma_est"] == "scl_N" else 1e-2
    compat, _ = vcov_details(
        fit, case["sparsity"], case["sigma_est"], case["misspec"], _esreg_compat_g2pp=True
    )
    np.testing.assert_allclose(compat, r_cov, rtol=tol)
    ours, _ = vcov_details(fit, case["sparsity"], case["sigma_est"], case["misspec"])
    if case["misspec"]:
        # the only difference is esreg's G2'' for type 1 (-1/z^3 instead of -2/z^3)
        assert not np.allclose(ours, r_cov, rtol=tol)
    else:
        np.testing.assert_allclose(ours, r_cov, rtol=tol)


def test_bandwidth_sj_matches_r() -> None:
    for i, ref in enumerate(REF["bw_sj"]):
        x = np.loadtxt(FIX / "inputs" / f"bw_{i}.csv", skiprows=1)
        assert bandwidth_sj(x) == pytest.approx(ref, rel=0.01)


def _remark_210(y: np.ndarray, fit: ESRegFit, f: float, v: float) -> np.ndarray:
    a = fit.alpha
    q, e = fit.coef_q[0], fit.coef_e[0]
    return np.array(
        [
            [a * (1 - a) / f**2, (1 - a) * (q - e) / f],
            [(1 - a) * (q - e) / f, v / a + (1 - a) / a * (q - e) ** 2],
        ]
    )


@pytest.mark.parametrize(("g1", "g2"), [(G1.ZERO, G2.NEG_INV), (G1.IDENTITY, G2.INV_SQRT)])
def test_intercept_only_covariance_formula(g1: G1, g2: G2) -> None:
    """DB 2019 Remark 2.10: n Cov equals Sigma(f, v, q, e) for any G1/G2 (exact algebra)."""
    y = np.random.default_rng(4).standard_normal(5000)
    fit = esreg(y, None, None, 0.025, g1, g2, early_stopping=0)
    cov, info = vcov_details(fit, misspec=False)
    sig = _remark_210(y, fit, float(info["density"][0]), float(info["trunc_var"][0]))
    np.testing.assert_allclose(len(y) * cov, sig, rtol=1e-8)


@pytest.mark.parametrize("law", ["normal", "t5"])
def test_intercept_only_covariance_oracle(law: str) -> None:
    """Remark 2.10 closed form at n = 200,000; the ES variance within 3% (normal). The density-based
    entries use the Koenker (1994) iid sparsity, whose sampling sd is about 5% at this n, so
    they get a 15% tolerance."""
    n, a = 200_000, 0.025
    rng = np.random.default_rng(5)
    if law == "normal":
        y = rng.standard_normal(n)
        dist = stats.norm
    else:
        y = rng.standard_t(5, n)
        dist = stats.t(5)
    fit = esreg(y, None, None, a, early_stopping=0)
    cov = vcov_asymptotic(fit, misspec=False)
    q = dist.ppf(a)
    e = integrate.quad(lambda t: t * dist.pdf(t), -np.inf, q)[0] / a
    m2 = integrate.quad(lambda t: t * t * dist.pdf(t), -np.inf, q)[0] / a
    f = dist.pdf(q)
    v = m2 - e**2
    sig = np.array(
        [
            [a * (1 - a) / f**2, (1 - a) * (q - e) / f],
            [(1 - a) * (q - e) / f, v / a + (1 - a) / a * (q - e) ** 2],
        ]
    )
    got = n * cov
    # t5 tail variances converge slowly (the truncated sample variance is noisy): 6%
    assert got[1, 1] == pytest.approx(sig[1, 1], rel=0.03 if law == "normal" else 0.06)
    assert got[0, 0] == pytest.approx(sig[0, 0], rel=0.15)
    assert got[0, 1] == pytest.approx(sig[0, 1], rel=0.15)


def test_v3_se_depends_on_the_internal_shift_only_through_misspec_terms() -> None:
    """The v3 fit (intercept-only ES) does not depend on the constant max(y) subtracted from
    y before fitting, and neither does its SE without the misspecification terms. With them
    it does, as in esreg's vcovA: they multiply the estimated F - alpha by the shifted
    quantile xi - max(y). The dependence is not what narrows the bootstrap T* (REPORT 3.1,
    arm base_fixshift); this pins the covariance form only."""
    import dataclasses

    from tailcheck.montecarlo.dgp import simulate

    s = simulate("garch-t5", 1000, 0.025, np.random.default_rng(3))
    fit = esreg(s.r - s.e, s.e, None, 0.025, early_stopping=0)
    moved = dataclasses.replace(fit, y_shift=fit.y_shift + 5.0)

    def se(f: ESRegFit, misspec: bool) -> float:
        return float(np.sqrt(vcov_details(f, "nid", "scl_sp", misspec)[0][2, 2]))

    assert se(moved, False) == pytest.approx(se(fit, False), rel=1e-6)  # numerics only
    assert se(moved, True) / se(fit, True) - 1 > 0.05  # 12.7% on this sample


def test_v3_block_schur_misspec_cross_term_is_positive() -> None:
    """Block-Schur identity n*Var(b_e0) = (C22 - 2 A C12 + A C11 A') / S^2 and the positive
    quadratic bias -2 A C12_mis_xi driving v3 resample SE inflation (docs/esreg-covariance.md)."""
    from tailcheck.montecarlo.dgp import simulate

    s = simulate("garch-t5", 1000, 0.025, np.random.default_rng(3))
    fit = esreg(s.r - s.e, s.e, None, 0.025, early_stopping=0)
    cov, info = vcov_details(fit, "nid", "scl_sp", True)
    lam, cmat = info["lambda"], info["sigma"]
    l11, l12, l22 = lam[:2, :2], lam[:2, 2:], float(lam[2, 2])
    c11, c12, c22 = cmat[:2, :2], cmat[:2, 2:], float(cmat[2, 2])
    a_vec = l12.T @ np.linalg.inv(l11)
    schur = l22 - float((a_vec @ l12)[0, 0])
    num = c22 - float((2 * a_vec @ c12)[0, 0]) + float((a_vec @ c11 @ a_vec.T)[0, 0])
    assert len(s.r) * cov[2, 2] == pytest.approx(num / schur**2, rel=1e-12)

    # Isolate the shifted-scale C12 misspecification term: -2 A C12_mis_xi > 0
    bq, be = fit.coef_q.copy(), fit.coef_e.copy()
    bq[0] -= fit.y_shift
    be[0] -= fit.y_shift
    xi, eta = fit.xq @ bq, fit.xe @ be
    d = info["cdf"] - fit.alpha
    g2v = gfuns.g2(eta, fit.g2)
    g2p = gfuns.g2_prime(eta, fit.g2)
    w_xi = g2v * g2p * ((1 - fit.alpha) / fit.alpha**2) * xi * d
    c12_mis_xi = (fit.xq * w_xi[:, None]).T @ fit.xe / len(s.r)
    assert float((-2 * a_vec @ c12_mis_xi)[0, 0]) > 0.0


def test_intercept_only_forces_iid_ind() -> None:
    y = np.random.default_rng(6).standard_normal(2000)
    fit = esreg(y, None, None, 0.025, early_stopping=0)
    _, info = vcov_details(fit, "nid", "scl_sp")
    assert info["sparsity"] == "iid" and info["sigma_est"] == "ind"


def test_bandwidth_sj_blocked_pairs_exact() -> None:
    # the blocked pair histogram equals histogramming all differences at once
    from tailcheck.esreg.covariance import _pair_distance_counts

    rng = np.random.default_rng(4)
    x = np.sort(rng.standard_t(4, 700))
    i, j = np.triu_indices(len(x), k=1)
    dist = np.abs(x[i] - x[j])
    edges = np.linspace(0.0, dist.max() * (1 + 1e-12) + 1e-300, 5001)
    full, _ = np.histogram(dist, edges)
    np.testing.assert_array_equal(_pair_distance_counts(x, edges, block_elems=10_000), full)
    assert float(x[-1] - x[0]) == float(dist.max())


def test_bandwidth_sj_memory_and_binned_path() -> None:
    import tracemalloc

    rng = np.random.default_rng(5)
    x = rng.standard_t(4, 6000)
    tracemalloc.start()
    h_exact = bandwidth_sj(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 150e6  # all-pairs arrays would need about 0.7 GB at n = 6000
    h_binned = bandwidth_sj(x, max_exact=1000)  # data binned first, as R's bw.SJ
    assert h_binned == pytest.approx(h_exact, rel=1e-3)


def test_bandwidth_sj_extreme_scales() -> None:
    x = np.random.default_rng(0).standard_normal(200)
    h0 = bandwidth_sj(x)
    for c in (1e-50, 1e50):
        assert bandwidth_sj(x * c) / c == pytest.approx(h0, rel=1e-6)


def test_quantreg_near_constant_empty_and_bandwidth_validation() -> None:
    from tailcheck.esreg.quantreg import bofinger, chamberlain, quantile_regression_se_iid

    with pytest.raises(ValueError):
        quantile_regression([], [], 0.05)
    with pytest.raises(ValueError):
        quantile_regression([True, False, True], [1.0, 2.0, 3.0], 0.5)
    rng = np.random.default_rng(1)
    y = rng.standard_normal(300)
    x = -2.3 + rng.normal(0, 1e-15, 300)
    b = quantile_regression(y, np.column_stack([np.ones(300), x]), 0.05)
    assert np.all(np.isfinite(b))
    # Large constant offset on y must preserve exact slope (no HiGHS tolerance collapse)
    x1 = rng.standard_normal(300)
    y_base = 2.0 + 1.5 * x1 + rng.standard_normal(300)
    xm = np.column_stack([np.ones(300), x1])
    b_base = quantile_regression(y_base, xm, 0.05)
    b_shifted = quantile_regression(y_base + 1e8, xm, 0.05)
    assert b_shifted[1] == pytest.approx(b_base[1], abs=1e-7)
    assert b_shifted[0] - 1e8 == pytest.approx(b_base[0], abs=1e-6)

    for fn in (hall_sheather, bofinger, chamberlain):
        with pytest.raises(ValueError):
            fn(0, 0.05)
        with pytest.raises(ValueError):
            fn(-5, 0.05)
        with pytest.raises(ValueError):
            fn(True, 0.05)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            fn(100, 0.0)
    se2 = quantile_regression_se_iid([1.0, 2.0], [[1.0], [1.0]], 0.5, [1.5])
    assert np.all(np.isnan(se2))


def test_intercept_only_forces_misspec_false_non_integer_n_alpha() -> None:
    """For intercept-only fits (kq=ke=1), misspec is forced False so non-integer n*alpha
    order-statistic rounding does not distort the SE."""
    rng = np.random.default_rng(7)
    y = rng.standard_t(5, 550)  # n*alpha = 5.5 at alpha = 0.01
    fit = esreg(y, None, None, 0.01, early_stopping=0)
    cov_default, info = vcov_details(fit, "nid", "scl_sp", misspec=True)
    cov_nomis, _ = vcov_details(fit, "nid", "scl_sp", misspec=False)
    assert info["misspec"] is False
    np.testing.assert_allclose(cov_default, cov_nomis, rtol=1e-12)


def test_esreg_barrier_warnings_and_bool_g_rejection() -> None:
    import warnings

    from tailcheck.esreg.covariance import location_scale_fit
    from tailcheck.esreg.estimator import _fix_es_intercept, _Objective

    xe = np.column_stack([np.ones(100), np.linspace(-2.0, -1.0, 100)])
    b = np.array([-2.0, 1.0, -0.005, 0.0])
    _fix_es_intercept(b, xe, 2, -0.01, 0.1)
    val = _Objective(np.linspace(-5.0, 0.0, 100), xe, xe, 0.05, G1.ZERO, G2.NEG_INV, -0.01)(b)
    assert np.isfinite(val)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gfuns.curly_g2(np.array([1000.0]), G2.EXP)
        x_lin = np.column_stack([np.ones(50), np.linspace(-1.0, 1.0, 50)])
        mu, sig = location_scale_fit(2.0 + 3.0 * x_lin[:, 1], x_lin)
        assert np.all(np.isfinite(mu)) and np.all(sig > 0)
        esreg(np.zeros(200), x_lin[:200, 1] if len(x_lin) >= 200 else None, None, 0.05, seed=0)
    assert not caught

    with pytest.raises(ValueError):
        esr_loss([-1.0, -2.0], [-1.0, -1.0], [-2.0, -2.0], 0.05, g1=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        esreg(np.linspace(-3.0, 1.0, 200), None, None, 0.05, g2=True)  # type: ignore[arg-type]
