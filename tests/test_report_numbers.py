"""REPORT.md figures that must trace to committed results."""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROWS = {
    "strict ESR (v1)": "esr_v1",
    "strict ESR, esback G2''": "esr_v1_esback_g2pp",
    "ESR v3 (one-sided)": "esr_v3",
}


def test_full_profile_esr_size_table_matches_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    section = report.split("### 3.0 Full profile", 1)[1].split("###", 1)[0]
    df = pd.read_csv(ROOT / "results" / "mc-full" / "size_power.csv")
    size = df[(df["kind"] == "size") & (df["dgp"] == "garch-t5")]
    checked = 0
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] not in ROWS:
            continue
        alpha = float(cells[1].rstrip("%")) / 100
        for n, cell in zip((500, 1000, 2000, 5000), cells[2:], strict=True):
            rate, lo, hi = (float(x) for x in re.findall(r"[\d.]+", cell))
            row = size[(size["test"] == ROWS[cells[0]]) & (size["n"] == n)]
            row = row[(row["alpha"] - alpha).abs() < 1e-12].iloc[0]
            assert abs(row["rate"] - rate) < 5e-4, (cells[0], alpha, n)
            assert abs(row["lo"] - lo) < 5e-4 or (lo == 0 and row["lo"] < 5e-4), (cells[0], n)
            assert abs(row["hi"] - hi) < 5e-4, (cells[0], alpha, n)
            checked += 1
    assert checked == 24


def test_full_profile_cost_matches_timing() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    section = " ".join(report.split("### 3.0 Full profile", 1)[1].split("###", 1)[0].split())
    timing = json.loads((ROOT / "results" / "mc-full" / "timing.json").read_text())
    assert timing["units"] == 12680
    assert f"{timing['wall_hours']:.1f} hours of wall time" in section
    assert f"{timing['cpu_hours']:.1f} CPU-hours" in section
    assert f"ESR {timing['cpu_hours_by_block']['esr']:.1f}" in section


def test_full_profile_christoffersen_ind_oversized_at_n5000_matches_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    section = " ".join(report.split("### 3.0 Full profile", 1)[1].split("###", 1)[0].split())
    df = pd.read_csv(ROOT / "results" / "mc-full" / "size_power.csv")
    cells = df[
        (df["test"] == "christoffersen_ind")
        & (df["kind"] == "size")
        & (df["n"] == 5000)
        & ((df["alpha"] - 0.025).abs() < 1e-12)
    ]
    assert len(cells) == 3 and (cells["lo"] > 0.05).all()
    lo, hi = 100 * cells["rate"].min(), 100 * cells["rate"].max()
    assert f"oversized ({lo:.1f}-{hi:.1f}%;" in section


def test_full_profile_var_es_prose_matches_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    section = " ".join(report.split("### 3.0 Full profile", 1)[1].split("###", 1)[0].split())
    df = pd.read_csv(ROOT / "results" / "mc-full" / "size_power.csv")
    size = df[df["kind"] == "size"]
    covers = (size["lo"] <= 0.05) & (size["hi"] >= 0.05)

    def summary(test: str) -> tuple[int, int, str]:
        cells = size[size["test"] == test]
        rng = f"{100 * cells['rate'].min():.1f}-{100 * cells['rate'].max():.1f}%"
        return len(cells), int(covers[cells.index].sum()), rng

    n, cov, rng = summary("as_z2")
    assert f"Z2 covers 5% in all {n} ({rng})" in section and cov == n == 45
    n, cov, rng = summary("as_z1")
    assert f"Z1 in {cov} ({rng})" in section
    n, cov, rng = summary("mcneil_frey")
    assert f"({rng}; {n - cov} of {n} intervals exclude 5%)" in section
    total = len(size)
    assert f"{int(size['distorted'].sum())} of {total} size cells are distorted" in section
    assert f"{int((~covers).sum())} of {total} exclude 5%" in section
    kupiec = size[size["test"] == "kupiec"]
    assert f"Kupiec is {summary('kupiec')[2]}" in section
    big = kupiec[kupiec["n"] >= 1000]
    big_excl = int((~covers[big.index]).sum())
    assert f"excluding 5% in {big_excl} of {len(big)} cells with n >= 1000" in section
    dq = size[size["test"] == "dq"]
    dq5000 = dq[(dq["n"] == 5000) & ((dq["alpha"] - 0.01).abs() < 1e-12)]["rate"]
    assert f"n = 5000 ({100 * dq5000.min():.1f}-{100 * dq5000.max():.1f}%)" in section
    assert f"up to {100 * dq['rate'].max():.1f}%" in section


def test_readme_figures_and_headline_numbers_match_results() -> None:
    """Every figure and headline finding in README.md traces to committed results/."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())

    # All embedded local figures exist on disk
    imgs = [p for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme) if not p.startswith("http")]
    assert len(imgs) == 3
    for rel in imgs:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 10_000, rel

    # Full-profile Monte Carlo claims
    full = pd.read_csv(ROOT / "results" / "mc-full" / "size_power.csv")
    full_summary = json.loads((ROOT / "results" / "mc-full" / "summary.json").read_text())
    assert f"{full_summary['cells']} cells and {full_summary['total_replications']:,}" in flat
    size = full[full["kind"] == "size"]
    z2 = size[size["test"] == "as_z2"]
    assert (
        f"all {len(z2)} size cells ({100 * z2['rate'].min():.1f}–{100 * z2['rate'].max():.1f}%)"
        in flat
    )
    power2k = full[
        (full["kind"] == "power") & (full["n"] == 2000) & ((full["alpha"] - 0.025).abs() < 1e-12)
    ]
    z2_pow = float(
        power2k[(power2k["test"] == "as_z2") & (power2k["dgp"] == "scale-0.85")]["rate"].iloc[0]
    )
    dq_pow = float(
        power2k[(power2k["test"] == "dq") & (power2k["dgp"] == "unconditional")]["rate"].iloc[0]
    )
    assert f"{100 * z2_pow:.1f}%" in flat
    assert f"{100 * dq_pow:.1f}%" in flat

    # Bootstrap ESR study claims
    boot = pd.read_csv(ROOT / "results" / "mc-esr-boot" / "size_power.csv")
    v3_null = boot[
        (boot["mode"] == "warp")
        & (boot["test"] == "esr_v3")
        & (boot["dgp"] == "garch-t5")
        & (boot["n"] == 1000)
    ].iloc[0]
    assert f"**{100 * v3_null['asym_rate']:.1f}% to {100 * v3_null['boot_rate']:.1f}%**" in flat
    for dgp in ("scale-0.85", "normal-tails"):
        r = boot[
            (boot["mode"] == "warp")
            & (boot["test"] == "esr_v3")
            & (boot["dgp"] == dgp)
            & (boot["n"] == 1000)
        ].iloc[0]
        assert f"**{100 * r['asym_rate']:.1f}% to {100 * r['boot_rate']:.1f}%**" in flat

    # Empirical study claims
    study_summary = json.loads((ROOT / "results" / "study-v1" / "summary.json").read_text())
    bt = pd.read_csv(ROOT / "results" / "study-v1" / "backtests.csv")
    cmp = pd.read_csv(ROOT / "results" / "study-v1" / "compare.csv")
    assert study_summary["esr_v1_rejections_5pct"]["bh"] == 6
    hs_bh = int((bt[bt["model"] == "hs"]["esr_v1_q_bh"] < 0.05).sum())
    assert f"**{hs_bh} of 6** BH-adjusted strict-ESR rejections" in flat
    hs_excl = int((~(cmp[(cmp["mcs"] == "mcs_90") & (cmp["model"] == "hs")]["included"])).sum())
    assert f"excluded from the 90% Model Confidence Set in **{hs_excl} of 10**" in flat


def test_readme_cli_example_matches_live_output(capsys: object) -> None:
    """The CLI console block in README.md matches live tailcheck backtest output."""
    from tailcheck.cli import main

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(
        r"```console\n\$ tailcheck backtest examples/garch_t5\.csv --alpha 0\.025\n(.*?)\n```",
        readme,
        re.DOTALL,
    )
    assert m is not None
    expected = m.group(1).strip()
    assert main(["backtest", str(ROOT / "examples" / "garch_t5.csv"), "--alpha", "0.025"]) == 0
    got = capsys.readouterr().out.strip()  # type: ignore[attr-defined]
    assert got == expected
