"""Exact linear quantile regression by linear programming (scipy HiGHS)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, sparse, stats

from tailcheck._validation import check_alpha, check_int, is_real_dtype


def _prep(y: ArrayLike, x: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y_raw = np.asarray(y)
    x_raw = np.asarray(x)
    if y_raw.dtype == np.bool_ or (y_raw.size > 0 and not is_real_dtype(y_raw.dtype)):
        raise ValueError(f"y must contain real numeric values, got dtype {y_raw.dtype}")
    if x_raw.dtype == np.bool_ or (x_raw.size > 0 and not is_real_dtype(x_raw.dtype)):
        raise ValueError(f"x must contain real numeric values, got dtype {x_raw.dtype}")
    ya = y_raw.astype(np.float64, copy=False)
    xa = x_raw.astype(np.float64, copy=False)
    if xa.ndim == 1:
        xa = xa[:, None]
    if ya.ndim != 1 or ya.size == 0 or xa.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError("y must be non-empty 1-D and x must have len(y) rows")
    if xa.shape[1] == 0:
        raise ValueError("x must have at least one column")
    if not (np.all(np.isfinite(ya)) and np.all(np.isfinite(xa))):
        raise ValueError("y and x must be finite")
    return ya, xa


def scale_of(a: NDArray[np.float64]) -> float:
    """``sd(a)`` if it lies outside [0.1, 1000], else 1 (constant columns also give 1).

    Divisor for the numerical steps with absolute tolerances (HiGHS feasibility, BFGS), so
    returns in decimals or a P&L in currency units solve as well as returns in percent. Inside
    the band the data are left untouched, so results there do not depend on this rescaling.
    """
    sd = float(np.std(a))
    return sd if sd > 0 and not 0.1 <= sd <= 1000.0 else 1.0


def _lp_scale(a: NDArray[np.float64]) -> float:
    """Magnitude-aware column scale for LP conditioning without blowing up near-constant columns."""
    mag = max(float(np.std(a)), float(np.max(np.abs(a))))
    return mag if mag > 0 and not 0.1 <= mag <= 1000.0 else 1.0


def _lp_scale_y(ya: NDArray[np.float64]) -> float:
    """Scale ``y`` by ``scale_of(ya)`` so LP slack residuals stay above HiGHS feasibility
    tolerance, falling back to ``_lp_scale(ya)`` only when ``max(|y|) / sy`` would overflow LP
    conditioning (e.g. near-constant ``y`` with tiny noise)."""
    sy = scale_of(ya)
    max_abs = float(np.max(np.abs(ya)))
    if sy > 0 and max_abs / sy > 1e10:
        return _lp_scale(ya)
    return sy


def quantile_regression(y: ArrayLike, x: ArrayLike, tau: float) -> NDArray[np.float64]:
    """Koenker-Bassett (1978) estimate of ``beta`` minimising the check loss.

    ``x`` must already contain an intercept column if one is wanted. Solved exactly as the
    linear programme ``min tau 1'u+ + (1 - tau) 1'u-`` s.t. ``X b + u+ - u- = y``.
    """
    tau = check_alpha(tau, "tau")
    ya, xa = _prep(y, x)
    n, k = xa.shape
    if k == 1 and np.all(xa[:, 0] == xa[0, 0]) and xa[0, 0] != 0:
        # Intercept only: an LP vertex solution is the order statistic y_(ceil(n tau)).
        idx = max(math.ceil(n * tau - 1e-12), 1) - 1
        return np.array([np.partition(ya, idx)[idx] / xa[0, 0]])
    sy = _lp_scale_y(ya)
    sx = np.array([_lp_scale(xa[:, j]) for j in range(k)])
    c = np.concatenate([np.zeros(k), np.full(n, tau), np.full(n, 1.0 - tau)])
    eye = sparse.identity(n, format="csr")
    a_eq = sparse.hstack([sparse.csr_matrix(xa / sx), eye, -eye], format="csr")
    bounds = [(None, None)] * k + [(0.0, None)] * (2 * n)
    res = optimize.linprog(c, A_eq=a_eq, b_eq=ya / sy, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"quantile regression LP failed: {res.message}")
    out: NDArray[np.float64] = np.asarray(res.x[:k], dtype=np.float64) * sy / sx
    return out


def hall_sheather(n: int, tau: float, level: float = 0.05) -> float:
    """Hall-Sheather (1988) bandwidth for sparsity estimation at quantile ``tau``."""
    n = check_int(n, "n", min_value=1)
    tau = check_alpha(tau, "tau")
    level = check_alpha(level, "level")
    z = stats.norm.ppf(tau)
    core = 1.5 * stats.norm.pdf(z) ** 2 / (2 * z**2 + 1)
    return float(n ** (-1 / 3) * stats.norm.ppf(1 - level / 2) ** (2 / 3) * core ** (1 / 3))


def bofinger(n: int, tau: float) -> float:
    """Bofinger (1975) bandwidth."""
    n = check_int(n, "n", min_value=1)
    tau = check_alpha(tau, "tau")
    z = stats.norm.ppf(tau)
    return float(n ** (-1 / 5) * (4.5 * stats.norm.pdf(z) ** 4 / (2 * z**2 + 1) ** 2) ** (1 / 5))


def chamberlain(n: int, tau: float, level: float = 0.05) -> float:
    """Chamberlain (1994) bandwidth."""
    n = check_int(n, "n", min_value=1)
    tau = check_alpha(tau, "tau")
    level = check_alpha(level, "level")
    return float(stats.norm.ppf(1 - level / 2) * math.sqrt(tau * (1 - tau) / n))


def quantile_regression_se_iid(
    y: ArrayLike, x: ArrayLike, tau: float, beta: ArrayLike
) -> NDArray[np.float64]:
    """IID-error standard errors (Koenker 2005, sec. 3.4), used only to scale perturbations.

    Sparsity ``s = (Q_u(tau + h) - Q_u(tau - h)) / (2h)`` from the empirical quantiles of the
    residuals with the Hall-Sheather bandwidth; ``Cov = tau (1 - tau) s^2 (X'X)^{-1}``.
    """
    tau = check_alpha(tau, "tau")
    ya, xa = _prep(y, x)
    n = len(ya)
    u = ya - xa @ np.asarray(beta, dtype=np.float64)
    h = hall_sheather(n, tau)
    lo, hi = max(tau - h, 1.0 / n), min(tau + h, 1.0 - 1.0 / n)
    if hi <= lo:
        return np.full(xa.shape[1], math.nan, dtype=np.float64)
    s = (np.quantile(u, hi) - np.quantile(u, lo)) / (hi - lo)
    xtx_inv = np.linalg.pinv(xa.T @ xa)
    var = tau * (1 - tau) * s**2 * np.diag(xtx_inv)
    return np.sqrt(np.maximum(var, 0.0))
