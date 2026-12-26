"""M-estimator for the joint linear quantile / ES regression with iterated local search.

Specification: ``docs/DESIGN.md`` section 4.3.2 (Dimitriadis and Bayer 2019, sec. 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

from tailcheck._validation import as_float_1d, check_alpha, check_int, check_seed, is_real_dtype
from tailcheck.esreg.gfuns import G1, G2, NEGATIVE_DOMAIN
from tailcheck.esreg.loss import esr_loss_raw
from tailcheck.esreg.quantreg import quantile_regression, quantile_regression_se_iid

_NM_OPTIONS = {"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-10}


@dataclass(frozen=True)
class ESRegFit:
    """Fitted joint regression. Coefficients are on the original ``y`` scale.

    ``xq``/``xe`` include the intercept column. ``y_shift`` is the constant subtracted from
    ``y`` before optimisation (``max(y)`` for G2 types 1-3, else 0); ``loss`` is the mean loss
    at the optimum on that shifted scale.
    """

    coef_q: NDArray[np.float64]
    coef_e: NDArray[np.float64]
    loss: float
    alpha: float
    g1: G1
    g2: G2
    y: NDArray[np.float64]
    xq: NDArray[np.float64]
    xe: NDArray[np.float64]
    n_local_searches: int
    y_shift: float = 0.0
    converged: bool = True

    @property
    def coef(self) -> NDArray[np.float64]:
        return np.concatenate([self.coef_q, self.coef_e])

    @property
    def n(self) -> int:
        return len(self.y)

    def fitted(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fitted (quantile, ES) on the original scale."""
        return self.xq @ self.coef_q, self.xe @ self.coef_e


def alpha_tilde(alpha: float) -> float:
    """Level whose normal quantile equals the normal ES at ``alpha`` (starting values)."""
    z = stats.norm.ppf(alpha)
    return float(stats.norm.cdf(-stats.norm.pdf(z) / alpha))


def design(x: ArrayLike | None, n: int, name: str) -> NDArray[np.float64]:
    """Prepend an intercept to covariates ``x`` (``None`` means intercept only)."""
    if x is None:
        return np.ones((n, 1))
    raw = np.asarray(x)
    if raw.dtype == np.bool_ or (raw.size > 0 and not is_real_dtype(raw.dtype)):
        raise ValueError(f"{name} must contain real numeric values, got dtype {raw.dtype}")
    xa = raw.astype(np.float64, copy=False)
    if xa.ndim == 1:
        xa = xa[:, None]
    if xa.ndim != 2 or xa.shape[0] != n:
        raise ValueError(f"{name} must have {n} rows")
    if not np.all(np.isfinite(xa)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return np.column_stack([np.ones(n), xa])


class _Objective:
    def __init__(
        self,
        y: NDArray[np.float64],
        xq: NDArray[np.float64],
        xe: NDArray[np.float64],
        alpha: float,
        g1: G1,
        g2: G2,
        barrier: float = -0.01,
    ) -> None:
        self.y, self.xq, self.xe, self.alpha, self.g1, self.g2 = y, xq, xe, alpha, g1, g2
        self.barrier = barrier
        self.kq = xq.shape[1]
        self.neg = g2 in NEGATIVE_DOMAIN
        self.fz0 = g1 == G1.ZERO and g2 == G2.NEG_INV

    def __call__(self, b: NDArray[np.float64]) -> float:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            q = self.xq @ b[: self.kq]
            e = self.xe @ b[self.kq :]
            if self.neg and np.any(e >= self.barrier):
                return np.inf
            if self.fz0:  # G1 = 0, G2 = -1/z is the FZ0 loss; written out for speed
                u = np.maximum(q - self.y, 0.0)
                val = float(np.mean((q - u / self.alpha) / e + np.log(-e))) - 1.0
                return val if np.isfinite(val) else np.inf
            val = float(np.mean(esr_loss_raw(self.y, q, e, self.alpha, self.g1, self.g2)))
            return val if np.isfinite(val) else np.inf


def _local_search(obj: _Objective, b0: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    res = optimize.minimize(obj, b0, method="Nelder-Mead", options=_NM_OPTIONS)
    return np.asarray(res.x, dtype=np.float64), float(res.fun)


def _fix_es_intercept(
    b: NDArray[np.float64], xe: NDArray[np.float64], kq: int, thr: float, margin: float
) -> None:
    m = float(np.max(xe @ b[kq:]))
    if m >= thr:
        b[kq] -= m + margin


def _data_unit(y: NDArray[np.float64]) -> float:
    """Multiplier for the estimator's absolute constants: ``min(1, 10 sd(y))``.

    The ES barrier (-0.01) and start margin (0.1) are sized for returns in percent. Left
    absolute, they exceed the distance from ``max(y)`` to the ES of a small-scale series
    (daily sd around 1e-3 and below), which makes the true ES infeasible. They therefore shrink
    with the data below sd 0.1, and the fit stays scale equivariant (DESIGN 4.3.2).
    """
    sd = float(np.std(y))
    return min(1.0, 10.0 * sd) if sd > 0 else 1.0


def esreg(
    y: ArrayLike,
    xq: ArrayLike | None,
    xe: ArrayLike | None,
    alpha: float,
    g1: G1 = G1.ZERO,
    g2: G2 = G2.NEG_INV,
    early_stopping: int = 10,
    seed: int | None = None,
) -> ESRegFit:
    """Fit ``Q_alpha(y|xq) = xq'bq`` and ``ES_alpha(y|xe) = xe'be`` jointly.

    ``xq``/``xe`` are covariates without intercept (an intercept is always added);
    ``None`` means intercept only. Estimation follows DESIGN 4.3.2: quantile-regression
    starting values, Nelder-Mead, then an iterated local search that stops after
    ``early_stopping`` consecutive non-improving perturbations.
    """
    alpha = check_alpha(alpha)
    if isinstance(g1, bool) or isinstance(g2, bool):
        raise ValueError("g1 and g2 must be G1/G2 enum values or integers, not bool")
    g1, g2 = G1(g1), G2(g2)
    ya = as_float_1d(y, "y")
    n = len(ya)
    xq_m = design(xq, n, "xq")
    xe_m = design(xe, n, "xe")
    kq, ke = xq_m.shape[1], xe_m.shape[1]
    if n * alpha < kq + ke + 1:
        raise ValueError(
            f"too few expected tail observations: n*alpha = {n * alpha:.1f} < {kq + ke + 1}"
        )
    early_stopping = check_int(early_stopping, "early_stopping", min_value=0)
    seed = check_seed(seed)
    neg = g2 in NEGATIVE_DOMAIN
    shift = float(np.max(ya)) if neg else 0.0
    ys = ya - shift
    unit = _data_unit(ys)

    bq0 = quantile_regression(ys, xq_m, alpha)
    at = alpha_tilde(alpha)
    be0 = quantile_regression(ys, xe_m, at)
    b0 = np.concatenate([bq0, be0])
    if neg:
        _fix_es_intercept(b0, xe_m, kq, -0.1 * unit, 0.1 * unit)
    se = np.concatenate(
        [
            quantile_regression_se_iid(ys, xq_m, alpha, bq0),
            quantile_regression_se_iid(ys, xe_m, at, be0),
        ]
    )
    se = np.where(np.isfinite(se) & (se > 0), se, 1e-3 * unit)

    obj = _Objective(ys, xq_m, xe_m, alpha, g1, g2, barrier=-0.01 * unit)
    best_b, best_f = _local_search(obj, b0)
    n_searches = 1
    if early_stopping > 0:
        rng = np.random.default_rng(seed)
        fails = 0
        while fails < early_stopping:
            cand = best_b + rng.standard_normal(len(best_b)) * se
            if neg:
                _fix_es_intercept(cand, xe_m, kq, -0.01 * unit, 0.1 * unit)
            b, f = _local_search(obj, cand)
            n_searches += 1
            if f < best_f - 1e-12:
                best_b, best_f = b, f
                fails = 0
            else:
                fails += 1
    coef_q = best_b[:kq].copy()
    coef_e = best_b[kq:].copy()
    coef_q[0] += shift
    coef_e[0] += shift
    return ESRegFit(
        coef_q=coef_q,
        coef_e=coef_e,
        loss=best_f,
        alpha=alpha,
        g1=g1,
        g2=g2,
        y=ya,
        xq=xq_m,
        xe=xe_m,
        n_local_searches=n_searches,
        y_shift=shift,
        converged=bool(np.isfinite(best_f)),
    )
