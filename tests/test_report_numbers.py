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

    # Remaining README toolkit & study claims
    z1_tail = float(
        power2k[(power2k["test"] == "as_z1") & (power2k["dgp"] == "normal-tails")]["rate"].iloc[0]
    )
    mf_tail = float(
        power2k[(power2k["test"] == "mcneil_frey") & (power2k["dgp"] == "normal-tails")][
            "rate"
        ].iloc[0]
    )
    lo_t, hi_t = min(z1_tail, mf_tail), max(z1_tail, mf_tail)
    assert f"{100 * lo_t:.1f}–{100 * hi_t:.1f}%" in flat

    reg = pd.read_csv(ROOT / "results" / "study-v1" / "regimes.csv")
    hs_calm = reg[(reg["model"] == "hs") & (reg["regime"] == "calm")].groupby("alpha")
    hs_calm_1 = float(hs_calm["hits"].sum()[0.01] / hs_calm["n"].sum()[0.01])
    hs_calm_25 = float(hs_calm["hits"].sum()[0.025] / hs_calm["n"].sum()[0.025])
    assert f"pooled {100 * hs_calm_1:.2f}% at 1% and {100 * hs_calm_25:.2f}% at 2.5%" in flat

    gjr_ratio = float(
        (bt[bt["model"] == "gjr-t"]["hit_rate"] / bt[bt["model"] == "gjr-t"]["alpha"]).mean()
    )
    gjr_z2 = int((bt[bt["model"] == "gjr-t"]["as_z2_p"] < 0.05).sum())
    assert f"{gjr_ratio:.2f}× average exceedance ratio; flagged in {gjr_z2}/10 cells" in flat
    for m in ("evt-pot", "fhs", "gjr-t", "caviar-sav"):
        inc = int(cmp[(cmp["mcs"] == "mcs_90") & (cmp["model"] == m)]["included"].sum())
        assert inc == 9
    assert "each enter the 90% MCS in **9 of 10** cells" in flat

    g2_diff = (bt["esr_v1_p"] - bt["esr_v1_esback_p"]).abs()
    assert f"up to **{g2_diff.max():.2f}** (median {g2_diff.median():.3f})" in flat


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


def _md_rows(section: str) -> list[list[str]]:
    out = []
    for line in section.splitlines():
        s = line.strip()
        if not s.startswith("|") or set(s.replace("|", "").strip()) <= {"-", " "}:
            continue
        out.append([c.strip() for c in s.strip("|").split("|")])
    return out


def test_quick_profile_size_and_power_tables_match_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    sec3 = report.split("## 3. Monte Carlo size and power", 1)[1].split("### 3.0", 1)[0]
    df = pd.read_csv(ROOT / "results" / "mc-quick" / "size_power.csv")
    summary = json.loads((ROOT / "results" / "mc-quick" / "summary.json").read_text())
    assert f"({summary['cells']} cells, {summary['total_replications']:,} replications)" in report

    size = df[df["kind"] == "size"]
    covers = (size["lo"] <= 0.05) & (size["hi"] >= 0.05)
    assert f"{int(size['distorted'].sum())} of the {len(size)} size cells" in sec3
    assert f"flags {int((~covers).sum())} of the {len(size)} size cells" in sec3

    test_map = {
        "Kupiec": "kupiec",
        "Christoffersen ind": "christoffersen_ind",
        "Christoffersen cc": "christoffersen_cc",
        "DQ": "dq",
        "Acerbi-Szekely Z1": "as_z1",
        "Acerbi-Szekely Z2": "as_z2",
        "McNeil-Frey": "mcneil_frey",
        "strict ESR (v1)": "esr_v1",
        "strict ESR, esback G2''": "esr_v1_esback_g2pp",
        "ESR v3 (one-sided)": "esr_v3",
        "ESR v3": "esr_v3",
    }

    size_part, power_part = sec3.split("**Power**", 1)
    size_cols = [(250, 0.01), (250, 0.025), (1000, 0.025), (2000, 0.01), (2000, 0.025)]
    checked_size = 0
    for cells in _md_rows(size_part):
        if len(cells) != 6 or cells[0] not in test_map:
            continue
        tname = test_map[cells[0]]
        for (n, alpha), cell in zip(size_cols, cells[1:], strict=True):
            if not cell:
                continue
            row = df[
                (df["kind"] == "size")
                & (df["dgp"] == "garch-t5")
                & (df["test"] == tname)
                & (df["n"] == n)
                & ((df["alpha"] - alpha).abs() < 1e-12)
            ].iloc[0]
            nums = [float(x) for x in re.findall(r"[\d.]+", cell)]
            assert abs(row["rate"] - nums[0]) <= 5e-4 + 1e-12, (tname, n, alpha)
            if "[" in cell:
                assert abs(row["lo"] - nums[1]) <= 5e-4 + 1e-12 or (
                    nums[1] == 0 and row["lo"] < 5e-4
                )
                assert abs(row["hi"] - nums[2]) <= 5e-4 + 1e-12
            elif "(" in cell:
                assert int(row["failures"]) == int(nums[1])
            checked_size += 1
    assert checked_size == 44

    power_cols = [
        ("scale-0.85", 1000, 0.025),
        ("scale-0.85", 2000, 0.025),
        ("normal-tails", 1000, 0.025),
        ("normal-tails", 2000, 0.025),
        ("unconditional", 1000, 0.025),
    ]
    checked_power = 0
    for cells in _md_rows(power_part):
        if len(cells) != 6 or cells[0] not in test_map:
            continue
        tname = test_map[cells[0]]
        for (dgp, n, alpha), cell in zip(power_cols, cells[1:], strict=True):
            if not cell:
                continue
            row = df[
                (df["kind"] == "power")
                & (df["dgp"] == dgp)
                & (df["test"] == tname)
                & (df["n"] == n)
                & ((df["alpha"] - alpha).abs() < 1e-12)
            ].iloc[0]
            assert abs(row["rate"] - float(cell)) <= 5e-3 + 1e-12, (tname, dgp, n)
            checked_power += 1
    assert checked_power == 38


def test_bootstrap_esr_and_esback_null_tables_match_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    sec31 = report.split("### 3.1 Bootstrap ESR", 1)[1].split("## 4. Study results", 1)[0]
    boot_part, esback_part = sec31.split("**esback directly.**", 1)

    boot = pd.read_csv(ROOT / "results" / "mc-esr-boot" / "size_power.csv")
    checked_boot = 0
    for cells in _md_rows(boot_part):
        if len(cells) != 6 or cells[0] == "test":
            continue
        mode = "exact" if "exact" in cells[0] else "warp"
        tname = "esr_v1" if "v1" in cells[0] else "esr_v3"
        dgp = cells[1].split(" ", 1)[0]
        n, reps = int(cells[2]), int(cells[3])
        row = boot[
            (boot["mode"] == mode)
            & (boot["test"] == tname)
            & (boot["dgp"] == dgp)
            & (boot["n"] == n)
        ].iloc[0]
        assert int(row["reps"]) == reps
        for col_prefix, cell in (("asym", cells[4]), ("boot", cells[5])):
            rate, lo, hi = (float(x) for x in re.findall(r"[\d.]+", cell))
            assert abs(row[f"{col_prefix}_rate"] - rate) <= 5e-4 + 1e-12, (
                cells[0],
                dgp,
                n,
                col_prefix,
            )
            assert abs(row[f"{col_prefix}_lo"] - lo) <= 5e-4 + 1e-12 or (
                lo == 0 and row[f"{col_prefix}_lo"] < 5e-4
            )
            assert abs(row[f"{col_prefix}_hi"] - hi) <= 5e-4 + 1e-12
        checked_boot += 1
    assert checked_boot == 9

    esback = json.loads((ROOT / "results" / "esback-null" / "summary.json").read_text())["size"]
    esback_map = {
        "esback v3, one-sided": "esback_v3_less",
        "tailcheck v3, one-sided": "tailcheck_v3",
        "esback v3, two-sided": "esback_v3_two",
        "esback v1": "esback_v1",
        "tailcheck v1, esreg's G2''": "tailcheck_v1_compat",
        "tailcheck v1, correct G2''": "tailcheck_v1",
    }
    checked_eb = 0
    for cells in _md_rows(esback_part):
        if len(cells) != 4 or cells[0] not in esback_map:
            continue
        rec = esback[esback_map[cells[0]]]
        rate, lo, hi = (float(x) for x in re.findall(r"[\d.]+", cells[1]))
        assert abs(rec["reject"] - rate) < 5e-4
        assert abs(rec["wilson95"][0] - lo) < 5e-4 or (lo == 0 and rec["wilson95"][0] < 5e-4)
        assert abs(rec["wilson95"][1] - hi) < 5e-4
        assert abs(rec["p_q05"] - float(cells[2])) < 5e-4
        assert abs(rec["p_median"] - float(cells[3])) < 5e-3
        checked_eb += 1
    assert checked_eb == 6


def test_study_tables_match_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    bt = pd.read_csv(ROOT / "results" / "study-v1" / "backtests.csv")
    cmp = pd.read_csv(ROOT / "results" / "study-v1" / "compare.csv")
    reg = pd.read_csv(ROOT / "results" / "study-v1" / "regimes.csv")
    summary = json.loads((ROOT / "results" / "study-v1" / "summary.json").read_text())

    # 4.1 Strict ESR 5x5 tables (alpha = 1% and 2.5%) + 6 BH rejections table
    sec41 = report.split("### 4.1 Strict ESR", 1)[1].split("### 4.2", 1)[0]
    rej = summary["esr_v1_rejections_5pct"]
    assert f"{rej['raw']} raw, {rej['bh']} BH, {rej['holm']} Holm" in sec41

    assets = ["BTCUSDT", "ETHUSDT", "NASDAQCOM", "NIKKEI225", "SP500"]
    part_1, rest = sec41.split("alpha = 2.5%:", 1)
    part_25, bh_part = rest.split("Rejections at 5%:", 1)
    checked_esr = 0
    for alpha, part in ((0.01, part_1), (0.025, part_25)):
        for cells in _md_rows(part):
            if len(cells) != 6 or cells[0] == "model":
                continue
            model = cells[0]
            for asset, cell in zip(assets, cells[1:], strict=True):
                p_str, q_str = re.findall(r"[\d.eE+-]+", cell)
                row = bt[
                    (bt["asset"] == asset)
                    & (bt["model"] == model)
                    & ((bt["alpha"] - alpha).abs() < 1e-12)
                ].iloc[0]
                p_val, q_val = float(p_str), float(q_str)
                assert abs(row["esr_v1_p"] - p_val) <= max(5e-4, 0.15 * p_val)
                assert abs(row["esr_v1_q_bh"] - q_val) <= max(5e-4, 0.15 * q_val)
                checked_esr += 1
    assert checked_esr == 50

    checked_bh = 0
    for cells in _md_rows(bh_part):
        if len(cells) != 5 or cells[0] == "cell":
            continue
        asset, model, alpha_s = cells[0].split()
        alpha = float(alpha_s.rstrip("%")) / 100
        row = bt[
            (bt["asset"] == asset) & (bt["model"] == model) & ((bt["alpha"] - alpha).abs() < 1e-12)
        ].iloc[0]
        hits, n = (int(x) for x in cells[1].split("/"))
        assert int(row["hits"]) == hits and int(row["n"]) == n
        assert abs(100 * row["hit_rate"] - float(cells[2].rstrip("%"))) < 5e-3
        p_val = float(cells[3])
        assert abs(row["esr_v1_p"] - p_val) <= max(5e-5, 0.15 * p_val)
        assert abs(row["esr_v3_p"] - float(cells[4])) < 5e-3
        checked_bh += 1
    assert checked_bh == 6

    # 4.2 Unadjusted rejections at 5% + average observed-to-nominal exceedance ratios
    sec42 = report.split("### 4.2 Exceedances", 1)[1].split("### 4.3", 1)[0]
    sec42_flat = " ".join(sec42.split())
    for model in ("hs", "fhs", "evt-pot", "caviar-sav", "gjr-t"):
        sub = bt[bt["model"] == model]
        ratio = float((sub["hit_rate"] / sub["alpha"]).mean())
        assert f"{ratio:.2f} for `{model}`" in sec42_flat
    pcols = ["kupiec_p", "chr_cc_p", "dq_p", "mf_p", "as_z2_p", "esr_v1_p", "esr_v3_p"]
    checked_42 = 0
    for cells in _md_rows(sec42):
        if len(cells) != 8 or cells[0] == "model":
            continue
        sub = bt[bt["model"] == cells[0]]
        for col, cell in zip(pcols, cells[1:], strict=True):
            if cell == "n/a":
                assert sub[col].isna().all()
            else:
                assert int((sub[col] < 0.05).sum()) == int(cell)
        checked_42 += 1
    assert checked_42 == 5

    # 4.3 Model confidence set inclusions
    sec43 = report.split("### 4.3 Model comparison", 1)[1].split("### 4.4", 1)[0]
    checked_43 = 0
    for cells in _md_rows(sec43):
        if len(cells) != 3 or cells[0] == "model":
            continue
        model = cells[0]
        for mcs_name, cell in (("mcs_90", cells[1]), ("mcs_75", cells[2])):
            inc = int(cmp[(cmp["mcs"] == mcs_name) & (cmp["model"] == model)]["included"].sum())
            assert inc == int(cell)
        checked_43 += 1
    assert checked_43 == 5

    # 4.4 Pooled regime exceedance rates
    sec44 = report.split("### 4.4 Crypto vs equity", 1)[1].split("## 5. Limitations", 1)[0]
    reg_cols = [(0.01, "calm"), (0.01, "turbulent"), (0.025, "calm"), (0.025, "turbulent")]
    checked_44 = 0
    for cells in _md_rows(sec44):
        if len(cells) != 5 or cells[0] == "model":
            continue
        model = cells[0]
        for (alpha, regime), cell in zip(reg_cols, cells[1:], strict=True):
            sub = reg[
                (reg["model"] == model)
                & (reg["regime"] == regime)
                & ((reg["alpha"] - alpha).abs() < 1e-12)
            ]
            pooled_rate = 100.0 * float(sub["hits"].sum()) / float(sub["n"].sum())
            assert abs(pooled_rate - float(cell.rstrip("%"))) < 5e-3
        checked_44 += 1
    assert checked_44 == 5


def test_alpha1_bootstrap_and_misspec_decomp_match_results() -> None:
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    sec32 = report.split("### 3.2 Misspecification mechanism", 1)[1].split(
        "## 4. Study results", 1
    )[0]

    # Figure exists and is non-trivial
    fig = ROOT / "docs" / "figures" / "esr_alpha1_and_misspec.png"
    assert fig.is_file() and fig.stat().st_size > 50_000

    # Check the 13-row alpha=1% bootstrap table against results/mc-esr-boot-alpha1/size_power.csv
    df = pd.read_csv(ROOT / "results" / "mc-esr-boot-alpha1" / "size_power.csv")
    checked = 0
    for cells in _md_rows(sec32):
        if len(cells) != 7 or cells[0] == "test":
            continue
        tname = "esr_v1" if "v1" in cells[0] else "esr_v3"
        dgp = cells[1].split(" ", 1)[0]
        n, reps = int(cells[2]), int(cells[3])
        row = df[(df["test"] == tname) & (df["dgp"] == dgp) & (df["n"] == n)].iloc[0]
        assert int(row["reps"]) == reps
        for prefix, cell in (("asym", cells[4]), ("boot", cells[5])):
            rate, lo, hi = (float(x) for x in re.findall(r"[\d.]+", cell))
            assert abs(row[f"{prefix}_rate"] - rate) <= 5e-4 + 1e-12, (tname, dgp, n, prefix)
            assert abs(row[f"{prefix}_lo"] - lo) <= 5e-4 + 1e-12 or (
                lo == 0 and row[f"{prefix}_lo"] < 5e-4
            )
            assert abs(row[f"{prefix}_hi"] - hi) <= 5e-4 + 1e-12
        b_crit, a_crit = (float(x) for x in re.findall(r"-?[\d.]+", cells[6]))
        assert abs(row["boot_crit"] - b_crit) <= 5e-4 + 1e-12
        assert abs(row["asym_crit"] - a_crit) <= 5e-4 + 1e-12
        checked += 1
    assert checked == 13

    # Check key decomposition numbers against results/mc-esr-boot/misspec_decomp.json
    decomp = json.loads((ROOT / "results" / "mc-esr-boot" / "misspec_decomp.json").read_text())
    flat = " ".join(sec32.split())
    d025 = decomp["designs"]["garch-t5-025"]
    d01 = decomp["designs"]["garch-t5-01"]
    assert f"+{d025['numerator_decomposition']['all']['sample']['median_cross_mis_xi']:.3f}" in flat
    assert (
        f"+{d025['numerator_decomposition']['all']['resample']['median_cross_mis_xi']:.3f}" in flat
    )
    assert f"+{d01['numerator_decomposition']['all']['sample']['median_cross_mis_xi']:.3f}" in flat
    assert (
        f"+{d01['numerator_decomposition']['all']['resample']['median_cross_mis_xi']:.3f}" in flat
    )
    assert f"{d01['schur_stability']['base']['resample_nonpos']} of {d01['reps']}" in flat
    assert f"{d01['arms']['base']['sd_Tstar_over_sd_T0'][0]:.3f}" in flat
