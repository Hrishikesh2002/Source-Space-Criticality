#!/usr/bin/env python
# coding: utf-8
"""
stage9_region_screen.py
=======================

Does EVERY cortical region show the rest-to-task persistence shift, and in
every participant?

For each cortical region, each persistence metric (DFA exponent, Hurst
exponent, autocorrelation decay) and each contrast (Rest vs GEO, Rest vs
WORD, GEO vs WORD) the script reports

  * the paired change, Hedges' g (negative = higher in the second condition,
    as in the paper) and the paper's Shapiro-gated paired test;
  * Benjamini-Hochberg q across regions;
  * a max-T sign-flip adjusted p-value (strong family-wise control across the
    regions, preserving their correlation; exact enumeration of all 2^15 sign
    patterns), run on regions with complete data;
  * the fraction of participants whose change goes in the group direction.

Summaries: how many regions pass; which do not; whether any region shows a
significant change in the opposite direction; the regions that pass for all
three metrics in both rest-to-task contrasts; per participant, the fraction
of regions that change in the group direction; and whether a region's effect
is related to its size (voxels) or its resolution.

How to read it
  * Regions are NOT independent: source estimates mix activity between regions
    (stage 0), so 'n of 67 regions significant' is not 67 independent
    confirmations. A shift confined to a few regions would still appear in
    their neighbours; a near-universal result is what a widespread change
    produces, and what a single focal change does not (see the focal-shift
    simulation, if run). The screen is a test for regions that FAIL to show
    the shift and for regions that move the other way, and a descriptive map.
  * Regions with few voxels have noisy metrics; non-significant regions are
    listed with their size so that lack of power can be told from absence.

Usage
-----
    python stage9_region_screen.py \
        --input criticality_results_voxel_v7_lm_cortical/all_subjects_all_conditions_criticality.csv \
        --gate-csv stage0b_results_v2/gate_region_stats.csv --output stage9_region_screen
    python stage9_region_screen.py --selftest
"""

import argparse
import itertools
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay"]
PAIRS = [("resting", "task_geo", "Rest vs Geo"), ("resting", "task_word", "Rest vs Word"),
         ("task_geo", "task_word", "Geo vs Word")]
MIN_N = 8


def normalise(df):
    df = df.copy()
    df["region"] = df["region"].astype(str).str.replace("-", "_")
    return df


def cortical(df):
    return df[df["region"].str.startswith(("ctx_", "label_"))].copy()


def wide(df, metric, cond):
    d = df[df.condition == cond].pivot_table(index="subject", columns="region", values=metric)
    return d


def hedges_g_ab(a, b):
    """paper convention: (mean a - mean b) / sd of the differences, small-sample corrected"""
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0 or n < 3:
        return np.nan
    return float((d.mean() / sd) * (1 - 3 / (4 * n - 5)))


def maxt_adjusted(D):
    """D: (n_subjects, n_regions) paired changes, no NaN. Returns |t_obs|, adjusted p."""
    n, k = D.shape
    if n <= 16:
        S = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    else:
        S = np.where(np.random.default_rng(0).random((20000, n)) < 0.5, -1.0, 1.0)
    sumsq = (D ** 2).sum(axis=0)

    def tstat(M):
        mean = M / n
        var = (sumsq - n * mean ** 2) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return mean / np.sqrt(var / n)
    t_obs = np.abs(tstat(D.sum(axis=0)))
    perm_max = np.empty(len(S))
    for i in range(0, len(S), 4096):
        t = np.abs(tstat(S[i:i + 4096] @ D))
        perm_max[i:i + 4096] = np.nanmax(t, axis=1)
    p_adj = np.array([(perm_max >= x - 1e-12).mean() for x in t_obs])
    return t_obs, p_adj


def screen(df, metrics=METRICS):
    import criticality_voxel_statistics_v2 as st
    nvox = df.groupby("region")["n_voxels"].first()
    rows = []
    for metric in metrics:
        for ca, cb, label in PAIRS:
            A, B = wide(df, metric, ca), wide(df, metric, cb)
            subj = A.index.intersection(B.index)
            regs = A.columns.intersection(B.columns)
            A, B = A.loc[subj, regs], B.loc[subj, regs]
            D = (B - A).values
            complete = np.isfinite(D).all(axis=0)
            t_obs = np.full(len(regs), np.nan); p_adj = np.full(len(regs), np.nan)
            if complete.sum() >= 2:
                t_c, p_c = maxt_adjusted(D[:, complete])
                t_obs[complete], p_adj[complete] = t_c, p_c
            part = []
            for j, r in enumerate(regs):
                ok = np.isfinite(A[r].values) & np.isfinite(B[r].values)
                a, b = A[r].values[ok], B[r].values[ok]
                if ok.sum() < MIN_N:
                    continue
                stat, p, test = st.paired_test(a, b)
                part.append({"metric": metric, "pair": label, "region": r, "n_voxels": int(nvox.get(r, np.nan)),
                             "n_subjects": int(ok.sum()), "mean_a": a.mean(), "mean_b": b.mean(), "delta": (b - a).mean(),
                             "g": hedges_g_ab(a, b), "test": test, "p": p, "t_abs": t_obs[j], "p_maxT": p_adj[j],
                             "frac_increase": float(((b - a) > 0).mean())})
            if part:
                pv = np.array([x["p"] for x in part], float)
                ok = np.isfinite(pv)
                q = np.full(len(pv), np.nan)
                if ok.any():
                    q[ok] = sp_stats.false_discovery_control(pv[ok], method="bh")
                for x, qq in zip(part, q):
                    x["q"] = qq
                rows += part
    return pd.DataFrame(rows)


def direction(r):
    return np.sign(r.delta)


def summarise(res, df, gate_csv=None):
    out = []
    nreg = res.groupby(["metric", "pair"]).region.nunique()
    out.append("=== Region-by-region screen (cortical regions) ===")
    out.append(f"{'metric':16s} {'contrast':13s} {'regions':>7s} {'BH up':>6s} {'BH down':>8s} {'maxT up':>8s} {'maxT down':>10s} "
               f"{'median g':>9s} {'median % participants up':>25s}")
    for (m, p), g in res.groupby(["metric", "pair"]):
        up_bh = int(((g.q < .05) & (g.delta > 0)).sum()); dn_bh = int(((g.q < .05) & (g.delta < 0)).sum())
        up_mt = int(((g.p_maxT < .05) & (g.delta > 0)).sum()); dn_mt = int(((g.p_maxT < .05) & (g.delta < 0)).sum())
        out.append(f"{m:16s} {p:13s} {len(g):7d} {up_bh:6d} {dn_bh:8d} {up_mt:8d} {dn_mt:10d} {g.g.median():9.2f} "
                   f"{100 * g.frac_increase.median():24.0f}%")
    out.append("\n(up/down = significant change in the task-higher/task-lower direction; max-T = family-wise corrected across regions)")

    out.append("\n=== Regions that do NOT pass max-T in the expected (task-higher) direction, rest-to-task contrasts ===")
    for (m, p), g in res[res.pair != "Geo vs Word"].groupby(["metric", "pair"]):
        bad = g[~((g.p_maxT < .05) & (g.delta > 0))].sort_values("p_maxT")
        txt = ", ".join(f"{r.region} ({r.n_voxels} vox, g {r.g:+.2f}, p_maxT {r.p_maxT:.2f})" for r in bad.itertuples())
        out.append(f"-- {m}, {p}: {len(bad)} of {len(g)}\n   {txt if txt else 'none'}")

    ok = res[(res.pair != "Geo vs Word")].assign(
        passes=lambda d: (d.p_maxT < .05) & (d.delta > 0)).groupby("region").passes.agg(["sum", "count"])
    full = ok[ok["count"] == ok["count"].max()]
    out.append(f"\n=== Conjunction: regions passing max-T in the expected direction for all three metrics in BOTH rest-to-task contrasts ===")
    out.append(f"{int((full['sum'] == full['count']).sum())} of {len(full)} regions "
               f"(each region has {int(full['count'].max())} metric x contrast tests)")

    out.append("\n=== Per participant: fraction of regions whose change goes in the group direction (rest-to-task) ===")
    for metric in METRICS:
        for ca, cb, label in PAIRS[:2]:
            A, B = wide(df, metric, ca), wide(df, metric, cb)
            subj = A.index.intersection(B.index); regs = A.columns.intersection(B.columns)
            D = (B.loc[subj, regs] - A.loc[subj, regs])
            frac = (D > 0).mean(axis=1)
            out.append(f"  {metric:16s} {label:13s} min {100 * frac.min():3.0f}%  median {100 * frac.median():3.0f}%  max {100 * frac.max():3.0f}%  "
                       f"(participants with >=75% of regions up: {int((frac >= .75).sum())}/{len(frac)})")

    out.append("\n=== Is a region's effect related to its size or resolution? (Spearman rho of g with ...) ===")
    pur = None
    if gate_csv and op.exists(gate_csv):
        gdf = pd.read_csv(gate_csv)
        gdf = gdf[(gdf.config == "volume cortical voxels only sLORETA") & (gdf.atlas == "aparc+aseg (cortex)")].copy()
        gdf["region"] = gdf.region.astype(str).str.replace("-", "_")
        pur = gdf.set_index("region")[["purity", "enrichment"]]
    for (m, p), g in res[res.pair != "Geo vs Word"].groupby(["metric", "pair"]):
        line = f"  {m:16s} {p:13s} n_voxels rho {sp_stats.spearmanr(g.n_voxels, g.g)[0]:+.2f}"
        if pur is not None:
            mg = g.merge(pur, left_on="region", right_index=True)
            if len(mg) > 8:
                line += f" | purity rho {sp_stats.spearmanr(mg.purity, mg.g)[0]:+.2f} | enrichment rho {sp_stats.spearmanr(mg.enrichment, mg.g)[0]:+.2f} (n={len(mg)})"
        out.append(line)
    return "\n".join(out)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(METRICS), 2, figsize=(13, 3.4 * len(METRICS)), sharex=False)
    for i, m in enumerate(METRICS):
        for j, (_, _, label) in enumerate(PAIRS[:2]):
            g = res[(res.metric == m) & (res.pair == label)].sort_values("g")
            x = np.arange(len(g))
            col = np.where((g.p_maxT < .05) & (g.delta > 0), "C3", np.where(g.q < .05, "C1", "0.6"))
            ax[i, j].scatter(x, g.g, s=8 + 5 * g.n_voxels, c=col, edgecolor="k", linewidth=.3)
            ax[i, j].axhline(0, color="grey", lw=.8)
            ax[i, j].set_title(f"{m}: {label}", fontsize=10)
            ax[i, j].set_ylabel("Hedges' g (neg. = higher in task)"); ax[i, j].set_xlabel("regions, sorted by g")
    fig.suptitle("Region-by-region effects (red: max-T significant, task higher; orange: BH only; grey: n.s.; "
                 "marker size = number of voxels)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(a):
    df = normalise(pd.read_csv(a.input))
    if "n_voxels" not in df:
        raise SystemExit("input needs an n_voxels column")
    df = cortical(df)
    print(f"{df.region.nunique()} cortical regions, {df.subject.nunique()} participants")
    res = screen(df)
    os.makedirs(a.output, exist_ok=True)
    res.to_csv(op.join(a.output, "region_screen.csv"), index=False)
    txt = summarise(res, df, a.gate_csv)
    open(op.join(a.output, "region_screen_summary.txt"), "w").write(txt + "\n")
    figure(res, op.join(a.output, "region_screen.png"))
    print(txt)
    print(f"\nFiles in {a.output}/: region_screen.csv, region_screen_summary.txt, region_screen.png")


def selftest():
    rng = np.random.default_rng(0)
    nsub, nreg = 15, 40
    regs = [f"ctx_lh_r{i}" if i % 2 else f"ctx_rh_r{i}" for i in range(nreg)]
    nvox = rng.integers(3, 15, nreg)
    def make(effect, null_regions=(), opposite=()):
        rows = []
        subj_shift = rng.standard_normal(nsub) * 0.03
        for s in range(nsub):
            for j, r in enumerate(regs):
                eff = effect
                if j in null_regions: eff = 0.0
                if j in opposite: eff = -effect
                for cond, add in (("resting", 0.0), ("task_geo", eff), ("task_word", eff)):
                    row = {"subject": s + 2, "condition": cond, "region": r, "n_voxels": int(nvox[j])}
                    for m, sd in (("dfa_alpha", .06), ("hurst_H", .03), ("autocorr_decay", 9.0)):
                        scale = {"dfa_alpha": 1, "hurst_H": .25, "autocorr_decay": 120}[m]
                        row[m] = (0.9 if m == "dfa_alpha" else .72 if m == "hurst_H" else 13.0) + add * scale + subj_shift[s] * scale + sd * rng.standard_normal()
                    rows.append(row)
        return pd.DataFrame(rows)
    print("1. planted: universal increase except 3 regions with no effect and 1 with a decrease")
    df = make(0.15, null_regions=(3, 10, 22), opposite=(30,))
    res = screen(df)
    g = res[(res.metric == "dfa_alpha") & (res.pair == "Rest vs Geo")]
    print(f"   DFA, Rest vs Geo: maxT-significant increase in {int(((g.p_maxT < .05) & (g.delta > 0)).sum())} regions "
          f"(expect ~36), decrease in {int(((g.p_maxT < .05) & (g.delta < 0)).sum())} (expect 1); BH up {int(((g.q < .05) & (g.delta > 0)).sum())}")
    txt = summarise(res, df)
    print("   conjunction line:", [l for l in txt.split("\n") if l.startswith(tuple("0123456789")) and "regions (each" in l][0])
    print("2. strong control: family-wise error under the global null (no effect anywhere), 60 simulations")
    fw, fw_bh = 0, 0
    for k in range(60):
        d0 = make(0.0)
        r0 = screen(d0, metrics=["dfa_alpha"])
        r0 = r0[r0.pair == "Rest vs Geo"]
        fw += int((r0.p_maxT < .05).any()); fw_bh += int((r0.q < .05).any())
    print(f"   any region significant: max-T {fw}/60 ({100 * fw / 60:.0f}%, nominal 5%); BH {fw_bh}/60 (BH controls FDR, not FWER)")
    import tempfile
    d = tempfile.mkdtemp(); figure(res, op.join(d, "f.png")); print("   figure written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="criticality_results_voxel_v7_lm_cortical/all_subjects_all_conditions_criticality.csv")
    ap.add_argument("--gate-csv", default="stage0b_results_v2/gate_region_stats.csv")
    ap.add_argument("--output", default="stage9_region_screen")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
