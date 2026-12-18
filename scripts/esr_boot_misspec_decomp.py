"""Block-Schur decomposition and term-by-term ablation of the ESR v3 misspecification SE.

Answers which part of the ``misspec=True`` sandwich covariance drives ``sd(T*) < sd(T0)`` on
row-bootstrap resamples and inflates the two-sided v3 bootstrap size (REPORT.md section 3.1,
``docs/esreg-covariance.md``).

For version 3 (``ke = 1``), writing ``A = Lambda_21 Lambda_11^{-1}`` and the scalar Schur
complement ``S = Lambda_22 - Lambda_21 Lambda_11^{-1} Lambda_12`` gives the exact identity::

    n Var(b_e0) = (C_22 - 2 A C_12 + A C_11 A') / S^2

Each replication draws one sample and one row-bootstrap resample, fits v3 once
(``early_stopping=0``), and evaluates both the exact numerator/Schur decomposition and a
leave-one-out / add-one-in ablation of the five misspecification terms (``l12``, ``l22``,
``c11``, ``c12``, ``c22``) plus ``compat_g2pp`` and the empirical influence-function SE.

    uv run python scripts/esr_boot_misspec_decomp.py --workers 4   # ~2.5 min wall

Units checkpoint under ``runs/esr-boot-misspec-decomp/`` (resumable); summary JSON goes to
``results/mc-esr-boot/misspec_decomp.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tailcheck.checkpoint import UnitStore, run_units

SEED = 20261218
CHUNK = 20
DESIGNS: list[tuple[str, str, int, float, int]] = [
    ("garch-t5-025", "garch-t5", 1000, 0.025, 400),
    ("garch-normal-025", "garch-normal", 1000, 0.025, 200),
    ("garch-t5-01", "garch-t5", 1000, 0.01, 200),
]
RUN = Path("runs/esr-boot-misspec-decomp")
OUT = Path("results/mc-esr-boot/misspec_decomp.json")


def _vcov_arm(
    fit: Any,
    f: np.ndarray,
    v: np.ndarray,
    d: np.ndarray,
    *,
    use_l12: bool,
    use_l22: bool,
    use_c11: bool,
    use_c12: bool,
    use_c22: bool,
    compat_g2pp: bool = False,
) -> tuple[float, float]:
    """Return ``(se_e, schur / l22_nomis)`` for a v3 fit under selected misspec terms."""
    from tailcheck.esreg.gfuns import G2, g1_prime, g1_prime_prime, g2, g2_prime, g2_prime_prime

    a = fit.alpha
    xq, xe = fit.xq, fit.xe
    n, kq = xq.shape
    ke = xe.shape[1]
    bq = fit.coef_q.copy()
    be = fit.coef_e.copy()
    bq[0] -= fit.y_shift
    be[0] -= fit.y_shift
    xi = xq @ bq
    eta = xe @ be
    g1p = g1_prime(xi, fit.g1)
    g1pp = g1_prime_prime(xi, fit.g1)
    g2v = g2(eta, fit.g2)
    g2p = g2_prime(eta, fit.g2)
    g2pp = -1.0 / eta**3 if (compat_g2pp and fit.g2 == G2.NEG_INV) else g2_prime_prime(eta, fit.g2)
    w_core = a * g1p + g2v

    def wmean(xa: np.ndarray, xb: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.asarray((xa * w[:, None]).T @ xb / n, dtype=np.float64)

    l11_w = f * (g1p + g2v / a) + g1pp * d
    l22_nomis_w = g2p.copy()
    l22_w = l22_nomis_w + (g2pp * xi * d / a if use_l22 else 0.0)
    l12_w = g2p * d / a if use_l12 else np.zeros(n)
    c11_w = w_core**2 * (1 - a) / a
    if use_c11:
        c11_w = c11_w * (1 + (1 - 2 * a) * d / (a * (1 - a)))
    c12_w = w_core * g2p * (xi - eta) * (1 - a) / a
    if use_c12:
        c12_w = c12_w + w_core * g2p * ((1 - a) / a * xi * d / a - d / a * (xi - eta))
    c22_w = g2p**2 * (v / a + (1 - a) / a * (xi - eta) ** 2)
    if use_c22:
        c22_w = c22_w + g2p**2 * 2 * (xi - eta) * xi * (-d) / a

    lam = np.zeros((kq + ke, kq + ke))
    cmat = np.zeros_like(lam)
    lam[:kq, :kq] = wmean(xq, xq, l11_w)
    lam[:kq, kq:] = wmean(xq, xe, l12_w)
    lam[kq:, :kq] = lam[:kq, kq:].T
    lam[kq:, kq:] = wmean(xe, xe, l22_w)
    cmat[:kq, :kq] = wmean(xq, xq, c11_w)
    cmat[kq:, :kq] = wmean(xe, xq, c12_w)
    cmat[:kq, kq:] = cmat[kq:, :kq].T
    cmat[kq:, kq:] = wmean(xe, xe, c22_w)

    l22_nomis = float(wmean(xe, xe, l22_nomis_w)[0, 0])
    try:
        l11_inv = np.linalg.inv(lam[:kq, :kq])
        schur = float(lam[2, 2] - (lam[2:, :2] @ l11_inv @ lam[:2, 2:])[0, 0])
        lam_inv = np.linalg.inv(lam)
        cov = lam_inv @ cmat @ lam_inv / n
        cov_e = float(cov[2, 2])
        se = math.sqrt(cov_e) if cov_e > 0 else math.nan
    except np.linalg.LinAlgError:
        se = math.nan
        schur = math.nan
    return se, schur / l22_nomis


def _analyze_fit(y: np.ndarray, e: np.ndarray, alpha: float, seed: int) -> dict[str, float]:
    from tailcheck.esr_backtest import _fit
    from tailcheck.esreg.covariance import (
        _cdf_at_quantile,
        _density_nid,
        _truncated_variance,
        bandwidth,
    )
    from tailcheck.esreg.gfuns import g1_prime, g1_prime_prime, g2, g2_prime, g2_prime_prime

    fit = _fit(y, e, None, alpha, 0, seed)
    ys = fit.y - fit.y_shift
    xq, xe = fit.xq, fit.xe
    n = len(ys)
    bq, be = fit.coef_q.copy(), fit.coef_e.copy()
    bq[0] -= fit.y_shift
    be[0] -= fit.y_shift
    xi, eta = xq @ bq, xe @ be
    h, _ = bandwidth(n, alpha)
    f = _density_nid(ys, xq, alpha, h)
    v = _truncated_variance(ys, xq, xi, "scl_sp", {"warnings": []})
    d = _cdf_at_quantile(ys, xq, xi) - alpha

    g1p, g1pp = g1_prime(xi, fit.g1), g1_prime_prime(xi, fit.g1)
    g2v, g2p, g2pp = g2(eta, fit.g2), g2_prime(eta, fit.g2), g2_prime_prime(eta, fit.g2)
    w_core = alpha * g1p + g2v

    def wmean(xa: np.ndarray, xb: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.asarray((xa * w[:, None]).T @ xb / n, dtype=np.float64)

    l11 = wmean(xq, xq, f * (g1p + g2v / alpha) + g1pp * d)
    l12 = wmean(xq, xe, g2p * d / alpha)
    l22_nomis = float(wmean(xe, xe, g2p)[0, 0])
    l22_mis = float(wmean(xe, xe, g2pp * xi * d / alpha)[0, 0])
    c11 = wmean(
        xq, xq, w_core**2 * (1 - alpha) / alpha * (1 + (1 - 2 * alpha) * d / (alpha * (1 - alpha)))
    )
    c12_base = wmean(xq, xe, w_core * g2p * (xi - eta) * (1 - alpha) / alpha)
    c12_mis_xi = wmean(xq, xe, w_core * g2p * ((1 - alpha) / alpha**2) * xi * d)
    c12_mis_diff = wmean(xq, xe, w_core * g2p * (-(xi - eta) * d / alpha))
    c22_base = float(
        wmean(xe, xe, g2p**2 * (v / alpha + (1 - alpha) / alpha * (xi - eta) ** 2))[0, 0]
    )
    c22_mis = float(wmean(xe, xe, g2p**2 * 2 * (xi - eta) * xi * (-d) / alpha)[0, 0])

    l11_inv = np.linalg.inv(l11)
    a_vec = l12.T @ l11_inv
    schur = l22_nomis + l22_mis - float((a_vec @ l12)[0, 0])
    denom = c22_base

    out: dict[str, float] = {
        "b": float(fit.coef_e[0]),
        "d_mean": float(np.mean(d)),
        "d_std": float(np.std(d)),
        "schur_ratio": schur / l22_nomis,
        "r_cross_mis_xi": float((-2 * a_vec @ c12_mis_xi)[0, 0]) / denom,
        "r_cross_mis_diff": float((-2 * a_vec @ c12_mis_diff)[0, 0]) / denom,
        "r_cross_base": float((-2 * a_vec @ c12_base)[0, 0]) / denom,
        "r_quad_c11": float((a_vec @ c11 @ a_vec.T)[0, 0]) / denom,
        "r_c22_mis": c22_mis / denom,
    }
    arms = {
        "base": (True, True, True, True, True, False),
        "compat_g2pp": (True, True, True, True, True, True),
        "nomis": (False, False, False, False, False, False),
        "no_l22": (True, False, True, True, True, False),
        "no_l12": (False, True, True, True, True, False),
        "no_l12_l22": (False, False, True, True, True, False),
        "no_c12": (True, True, True, False, True, False),
        "no_c22": (True, True, True, True, False, False),
        "no_c11": (True, True, False, True, True, False),
        "only_l12": (True, False, False, False, False, False),
        "only_l22": (False, True, False, False, False, False),
        "only_c12": (False, False, False, True, False, False),
        "only_c22": (False, False, False, False, True, False),
    }
    for name, flags in arms.items():
        se, srat = _vcov_arm(
            fit,
            f,
            v,
            d,
            use_l12=flags[0],
            use_l22=flags[1],
            use_c11=flags[2],
            use_c12=flags[3],
            use_c22=flags[4],
            compat_g2pp=flags[5],
        )
        out[f"se_{name}"] = se
        if name in ("base", "compat_g2pp", "no_l22"):
            out[f"schur_{name}"] = srat

    xi_orig, _ = fit.fitted()
    psi = xi_orig - (xi_orig - y) * (y <= xi_orig) / alpha
    out["se_emp"] = float(psi.std(ddof=1) / math.sqrt(n))
    return out


def unit(arg: dict[str, Any]) -> dict[str, object]:
    from tailcheck.montecarlo.dgp import simulate

    rng = np.random.default_rng([SEED, len(arg["tag"]), int(arg["alpha"] * 10000), arg["chunk"]])
    n, alpha, dgp = int(arg["n"]), float(arg["alpha"]), str(arg["dgp"])
    rows = []
    for _ in range(int(arg["reps"])):
        s = simulate(dgp, n, alpha, rng)
        y, e = s.r - s.e, s.e
        seed = int(rng.integers(1 << 31))
        idx = rng.integers(0, n, n)
        try:
            s0 = _analyze_fit(y, e, alpha, seed)
            s1 = _analyze_fit(y[idx], e[idx], alpha, seed + 1)
            rows.append(
                {**{f"s0_{k}": v for k, v in s0.items()}, **{f"s1_{k}": v for k, v in s1.items()}}
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError, ZeroDivisionError):
            rows.append({"failed": 1.0})
    return {"tag": arg["tag"], "dgp": dgp, "n": n, "alpha": alpha, "rows": rows}


def _ratio_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, a.size, (4000, a.size))
    boot = a[idx].std(axis=1, ddof=1) / b[idx].std(axis=1, ddof=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [
        round(float(a.std(ddof=1) / b.std(ddof=1)), 4),
        round(float(lo), 4),
        round(float(hi), 4),
    ]


def summarise(rows: list[dict[str, float]], dgp: str, n: int, alpha: float) -> dict[str, Any]:
    from tailcheck.montecarlo.esr_boot import warp_interval, warp_rate

    good = [r for r in rows if "s0_b" in r]
    a = {k: np.array([r[k] for r in good], dtype=float) for k in good[0]}
    rng = np.random.default_rng(SEED)
    b0 = a["s0_b"]
    db = a["s1_b"] - b0

    def block_summary(prefix: str, mask: np.ndarray) -> dict[str, float]:
        se_r = a[f"{prefix}_se_base"][mask] / a[f"{prefix}_se_nomis"][mask]
        return {
            "median_cross_mis_xi": round(
                float(np.nanmedian(a[f"{prefix}_r_cross_mis_xi"][mask])), 4
            ),
            "mean_cross_mis_xi": round(float(np.nanmean(a[f"{prefix}_r_cross_mis_xi"][mask])), 4),
            "median_quad_c11": round(float(np.nanmedian(a[f"{prefix}_r_quad_c11"][mask])), 4),
            "median_cross_base": round(float(np.nanmedian(a[f"{prefix}_r_cross_base"][mask])), 4),
            "median_c22_mis": round(float(np.nanmedian(a[f"{prefix}_r_c22_mis"][mask])), 4),
            "median_se_base_over_nomis": round(float(np.nanmedian(se_r)), 4),
        }

    all_m = np.ones(len(b0), dtype=bool)
    out: dict[str, Any] = {
        "dgp": dgp,
        "n": n,
        "alpha": alpha,
        "reps": len(good),
        "dropped": len(rows) - len(good),
        "d_diagnostics": {
            "sample_mean": round(float(np.mean(a["s0_d_mean"])), 6),
            "resample_mean": round(float(np.mean(a["s1_d_mean"])), 6),
            "sample_std_mean": round(float(np.mean(a["s0_d_std"])), 6),
            "resample_std_mean": round(float(np.mean(a["s1_d_std"])), 6),
            "var_ratio_resample_over_sample": round(
                float((np.mean(a["s1_d_std"]) / np.mean(a["s0_d_std"])) ** 2), 3
            ),
        },
        "schur_stability": {
            nm: {
                "sample_q05": round(float(np.nanquantile(a[f"s0_schur_{nm}"], 0.05)), 4),
                "sample_min": round(float(np.nanmin(a[f"s0_schur_{nm}"])), 4),
                "sample_nonpos": int(np.sum(a[f"s0_schur_{nm}"] <= 0)),
                "resample_q05": round(float(np.nanquantile(a[f"s1_schur_{nm}"], 0.05)), 4),
                "resample_min": round(float(np.nanmin(a[f"s1_schur_{nm}"])), 4),
                "resample_nonpos": int(np.sum(a[f"s1_schur_{nm}"] <= 0)),
            }
            for nm in ("base", "compat_g2pp", "no_l22")
        },
        "numerator_decomposition": {
            "all": {"sample": block_summary("s0", all_m), "resample": block_summary("s1", all_m)},
            "neg_tail": {
                "sample": block_summary("s0", b0 < 0),
                "resample": block_summary("s1", db < 0),
            },
            "pos_tail": {
                "sample": block_summary("s0", b0 > 0),
                "resample": block_summary("s1", db > 0),
            },
        },
        "arms": {},
    }

    arms = [
        "base",
        "compat_g2pp",
        "nomis",
        "no_l22",
        "no_l12",
        "no_l12_l22",
        "no_c12",
        "no_c22",
        "no_c11",
        "only_l12",
        "only_l22",
        "only_c12",
        "only_c22",
        "emp",
    ]
    for arm in arms:
        se0, se1 = a[f"s0_se_{arm}"], a[f"s1_se_{arm}"]
        ok = np.isfinite(se0) & np.isfinite(se1) & (se0 > 0) & (se1 > 0)
        t0v, tsv = b0[ok] / se0[ok], db[ok] / se1[ok]
        rl, _ = warp_rate(t0v, tsv, 0.05, True)
        lol, hil = warp_interval(t0v, tsv, 0.05, True, seed=SEED)
        r2, _ = warp_rate(np.abs(t0v), np.abs(tsv), 0.05, False)
        lo2, hi2 = warp_interval(np.abs(t0v), np.abs(tsv), 0.05, False, seed=SEED)
        out["arms"][arm] = {
            "ok": int(ok.sum()),
            "sd_Tstar_over_sd_T0": _ratio_ci(tsv, t0v, rng),
            "median_se_star_over_se": round(float(np.median(se1[ok] / se0[ok])), 4),
            "rms_se0_over_sd_b": round(
                float(np.sqrt(np.mean(se0[ok] ** 2)) / b0[ok].std(ddof=1)), 4
            ),
            "rms_se_star_over_sd_d": round(
                float(np.sqrt(np.mean(se1[ok] ** 2)) / db[ok].std(ddof=1)), 4
            ),
            "q05_T0": round(float(np.quantile(t0v, 0.05)), 3),
            "q05_Tstar": round(float(np.quantile(tsv, 0.05)), 3),
            "q95_T0": round(float(np.quantile(t0v, 0.95)), 3),
            "q95_Tstar": round(float(np.quantile(tsv, 0.95)), 3),
            "size_warp_less": [round(rl, 4), round(lol, 4), round(hil, 4)],
            "size_warp_two_sided": [round(r2, 4), round(lo2, 4), round(hi2, 4)],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    units = []
    meta: dict[str, tuple[str, int, float]] = {}
    for tag, dgp, n, alpha, total in DESIGNS:
        meta[tag] = (dgp, n, alpha)
        for k, start in enumerate(range(0, total, CHUNK)):
            units.append(
                (
                    f"{tag}|{k}",
                    {
                        "tag": tag,
                        "dgp": dgp,
                        "n": n,
                        "alpha": alpha,
                        "chunk": k,
                        "reps": min(CHUNK, total - start),
                    },
                )
            )
    store = UnitStore(RUN, f"misspec-decomp-{SEED}")
    run_units(store, units, unit, args.workers)
    pooled: dict[str, list[dict[str, float]]] = {}
    for uid in store.completed():
        d = store.read(uid)
        pooled.setdefault(str(d["tag"]), []).extend(d["rows"])  # type: ignore[arg-type]
    summary = {
        "seed": SEED,
        "version": 3,
        "designs": {
            tag: summarise(pooled[tag], *meta[tag]) for tag, *_ in DESIGNS if tag in pooled
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT} ({len(summary['designs'])} designs)")


if __name__ == "__main__":
    main()
