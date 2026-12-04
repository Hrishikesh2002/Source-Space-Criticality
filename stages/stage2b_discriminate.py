#!/usr/bin/env python
# coding: utf-8
"""
stage2b_discriminate.py
=======================

Two analyses, from outputs that already exist, that can tell an
artifact-driven rest-to-task persistence increase from one that is not.

1. ARTIFACT-BALANCED COMPARISON
   Restrict both conditions to windows that are no more contaminated than a
   typical REST window (blink rate, frontal slow power, rejection-criterion
   share, singly and all together) and recompute the rest-to-task gap.
   If the gap is produced by the difference in artifact load, it should
   shrink toward zero once the load is balanced; if not, it should persist.
   The table also reports how well the stratum balanced the covariate.

2. REGIONAL GRADIENT
   Ocular contamination is strongest frontally and decays posteriorly. The
   rest-to-task gap is computed separately for frontal, central, temporal,
   parietal and occipital cortical regions. A gap that is much larger in
   frontal than occipital regions points to ocular contamination; a gap of
   similar size everywhere does not by itself exclude it (leakage, the
   average reference) but is not what a purely local artifact predicts.
   Stage 0 shows posterior cortex has the best spatial resolution.

Caveats: strata contain few windows; both analyses are descriptive, with
95% bootstrap intervals over subjects.

Usage
-----
    python stage2b_discriminate.py analyse --stage1 stage1_results --stage2 stage2_results
    python stage2b_discriminate.py selftest
"""

import argparse
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import stage1_alpha_fieldstandard as s1

METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "dfa_alpha_continuous", "av_dur_mean"]
GROUPS = {
    "frontal": ["frontalpole", "rostralmiddlefrontal", "caudalmiddlefrontal", "superiorfrontal",
                "medialorbitofrontal", "lateralorbitofrontal", "parsopercularis", "parsorbitalis",
                "parstriangularis", "rostralanteriorcingulate", "caudalanteriorcingulate"],
    "central": ["precentral", "postcentral", "paracentral", "supramarginal", "insula"],
    "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "transversetemporal",
                 "bankssts", "temporalpole", "fusiform", "entorhinal", "parahippocampal"],
    "parietal": ["superiorparietal", "inferiorparietal", "precuneus", "posteriorcingulate",
                 "isthmuscingulate"],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
}
_NAME2GROUP = {n: g for g, ns in GROUPS.items() for n in ns}
# DK parcels the pipeline labels numerically (insula = 1035 / 2035)
_NAME2GROUP.update({"label_1035": "central", "label_2035": "central"})


def region_group(name):
    n = str(name).lower().replace("-", "_")
    for pre in ("ctx_lh_", "ctx_rh_"):
        if n.startswith(pre):
            n = n[len(pre):]
    return _NAME2GROUP.get(n if not name.startswith("label_") else name)


def subject_gaps(df, y):
    """Per-subject rest-to-task gap of column y (needs >= 1 window in each)."""
    out = {}
    for s, g in df.dropna(subset=[y]).groupby("subject"):
        t = g["condition"] != "resting"
        if t.any() and (~t).any():
            out[s] = g.loc[t, y].mean() - g.loc[~t, y].mean()
    return out


def gap_ci(df, y, n_boot=2000, seed=0):
    d = np.array(list(subject_gaps(df, y).values()))
    if len(d) < 4:
        return np.nan, np.nan, np.nan, len(d)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


def matched_pairs(agg, y, cov, k):
    """
    Per subject: the k task windows whose `cov` is closest to that subject's
    rest mean, compared with the rest windows. Returns a DataFrame with the
    gap in y and the covariate imbalance that remains after matching.
    """
    rows = []
    for s_, g in agg.dropna(subset=[y, cov]).groupby("subject"):
        R, T = g[g["condition"] == "resting"], g[g["condition"] != "resting"]
        if len(R) == 0 or len(T) < k:
            continue
        mu = R[cov].mean()
        Tm = T.loc[(T[cov] - mu).abs().nsmallest(k).index]
        rows.append({"subject": s_, "k": k, "gap": Tm[y].mean() - R[y].mean(),
                     "imbalance": Tm[cov].mean() - mu, "imbalance_all": T[cov].mean() - mu})
    return pd.DataFrame(rows)


def _intercept(pairs):
    """Gap extrapolated to zero covariate imbalance (least squares over all
    subject x k points)."""
    if len(pairs) < 6 or pairs["imbalance"].std() < 1e-9:
        return np.nan, np.nan
    b, a = np.polyfit(pairs["imbalance"].values, pairs["gap"].values, 1)
    return float(a), float(b)


def matched_comparison(agg, cov, ks=(1, 2, 3, 6), n_boot=1000, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for m in METRICS:
        if m not in agg.columns:
            continue
        allp = pd.concat([matched_pairs(agg, m, cov, k) for k in ks])
        subs = sorted(allp["subject"].unique())
        if len(subs) < 4:
            continue
        for k in ks:
            p = allp[allp["k"] == k]
            gaps = p.set_index("subject")["gap"]
            bs = [gaps.loc[rng.choice(gaps.index, len(gaps))].mean() for _ in range(n_boot)]
            rows.append({"metric": m, "cov": cov, "k": k, "n_subjects": len(p),
                         "imbalance": p["imbalance"].mean(), "imbalance_unmatched": p["imbalance_all"].mean(),
                         "gap": gaps.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
        icpt, slope = [], None
        a0, slope = _intercept(allp)
        for _ in range(n_boot):
            pick = rng.choice(subs, len(subs))
            bp = pd.concat([allp[allp["subject"] == sid] for sid in pick])
            a, _ = _intercept(bp)
            icpt.append(a)
        rows.append({"metric": m, "cov": cov, "k": 0, "n_subjects": len(subs), "imbalance": 0.0,
                     "imbalance_unmatched": allp["imbalance_all"].mean(), "gap": a0,
                     "lo": np.nanpercentile(icpt, 2.5), "hi": np.nanpercentile(icpt, 97.5)})
    return pd.DataFrame(rows)


def regional_gradient(mdf, wdf, n_boot=2000):
    mdf = mdf.copy()
    mdf["group"] = mdf["region"].map(region_group)
    rows = []
    for g in GROUPS:
        sub = mdf[mdf["group"] == g]
        if sub.empty:
            continue
        agg = s1.aggregate_windows(sub, wdf, "all")
        rec = {"group": g, "n_regions": sub["region"].nunique(),
               "n_voxels": int(sub.drop_duplicates("region")["n_voxels"].sum())}
        for m in METRICS:
            if m in agg.columns:
                v, lo, hi, _ = gap_ci(agg, m, n_boot)
                rec[f"{m}_gap"], rec[f"{m}_lo"], rec[f"{m}_hi"] = v, lo, hi
        rows.append(rec)
    return pd.DataFrame(rows)


def _fmt(v, lo, hi, nd=3):
    return "n/a" if not np.isfinite(v) else f"{v:+.{nd}f} [{lo:+.{nd}f},{hi:+.{nd}f}]"


def print_matched(tab, cov, label):
    print(f"\n=== ARTIFACT-MATCHED COMPARISON on {label} (grey-matter regions; within-subject matching) ===")
    print("k = number of task windows per subject closest to that subject's rest level of the covariate;")
    print("'all' = no matching; 'at 0 imbalance' = gap extrapolated to equal artifact load.")
    for m in METRICS[:4]:
        sub = tab[(tab["metric"] == m) & (tab["cov"] == cov)]
        if sub.empty:
            continue
        nd = 1 if m == "autocorr_decay" else 3
        print(f"\n{m}")
        print(f"  {'':16s} {'remaining imbalance':>20s} {'rest->task gap [95% CI]':>34s}")
        for _, r in sub.sort_values("k", ascending=False).iterrows():
            name = "at 0 imbalance" if r["k"] == 0 else ("all (unmatched)" if r["k"] == sub["k"].max() else f"k = {int(r['k'])}")
            imb = r["imbalance_unmatched"] if r["k"] == sub["k"].max() else r["imbalance"]
            print(f"  {name:16s} {imb:>20.2f} {_fmt(r['gap'], r['lo'], r['hi'], nd):>34s}")


def print_gradient(tab):
    print("\n=== REGIONAL GRADIENT (rest->task gap by cortical region group, 95% CI) ===")
    print(f"{'group':10s} {'regions':>7s} {'voxels':>7s} " + " ".join(f"{m[:14]:>26s}" for m in METRICS[:4]))
    for _, r in tab.iterrows():
        print(f"{r['group']:10s} {int(r['n_regions']):>7d} {int(r['n_voxels']):>7d} " + " ".join(
            f"{_fmt(r[f'{m}_gap'], r[f'{m}_lo'], r[f'{m}_hi'], 3 if m != 'autocorr_decay' else 1):>26s}"
            for m in METRICS[:4]))


def run_analyse(args):
    mdf = pd.read_csv(op.join(args.stage1, "stage1_window_metrics.csv"), dtype={"subject": str})
    wdf = pd.read_csv(op.join(args.stage1, "stage1_windows.csv"), dtype={"subject": str})
    art = pd.read_csv(op.join(args.stage2, "stage2_artifact_features.csv"), dtype={"subject": str})
    keys = ["subject", "condition", "window"]
    agg = s1.aggregate_windows(mdf, wdf.merge(art, on=keys), "gm")
    tabs = []
    for cov, label in (("blink_rate_fp", "blink rate (per min)"), ("frontal_slow_log", "frontal slow power (log10)"),
                       ("epoch_reject_frac", "share of epochs over 100 uV")):
        t = matched_comparison(agg, cov, n_boot=min(args.n_boot, 1000))
        tabs.append(t); print_matched(t, cov, label)
    pd.concat(tabs).to_csv(op.join(args.stage2, "stage2b_matched.csv"), index=False)
    grad = regional_gradient(mdf, wdf, n_boot=args.n_boot)
    grad.to_csv(op.join(args.stage2, "stage2b_gradient.csv"), index=False)
    print_gradient(grad)
    print("\nReading: if the gap shrinks toward 0 as the remaining imbalance shrinks, and the extrapolated gap "
          "at 0 imbalance spans 0, the artifact difference could account for it; if the gap holds up as "
          "imbalance falls, it does not. Matching is limited by how much the conditions overlap (see 'remaining "
          "imbalance'), and the extrapolation is only as good as its linearity; a wide interval spanning both 0 "
          "and the full gap is inconclusive, not exculpatory.")


# ----------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(1)
    regs = {"ctx_lh_frontalpole": ("frontal", 8), "ctx_lh_parstriangularis": ("frontal", 7),
            "ctx_lh_precentral": ("central", 6), "ctx_lh_superiortemporal": ("temporal", 14),
            "ctx_lh_superiorparietal": ("parietal", 12), "ctx_lh_lingual": ("occipital", 7),
            "ctx_rh_cuneus": ("occipital", 6), "Left_Thalamus": (None, 10)}
    frontal_weight = {"frontal": 1.0, "central": 0.6, "temporal": 0.4, "parietal": 0.2, "occipital": 0.1, None: 0.0}
    print("region grouping:", {r: region_group(r) for r in list(regs)[:3] + ["label_1035"]})

    def make(scenario, n_sub=15):
        M, W, A = [], [], []
        for s in range(n_sub):
            sid = f"{s:03d}"
            for cond, nwin in (("resting", 2), ("task_geo", 3), ("task_word", 3)):
                task = float(cond != "resting")
                for w in range(nwin):
                    blink = (3 + 16 * task) * np.exp(0.5 * rng.standard_normal())
                    A.append({"subject": sid, "condition": cond, "window": w, "blink_rate_fp": blink,
                              "frontal_slow_log": -10.5 + 0.5 * task + 0.2 * rng.standard_normal(),
                              "epoch_reject_frac": np.clip(0.14 + 0.16 * task + 0.05 * rng.standard_normal(), 0, 1)})
                    W.append({"subject": sid, "condition": cond, "window": w})
                    for r, (grp, nv) in regs.items():
                        if scenario == "artifact":
                            y = 0.9 + 0.012 * blink * frontal_weight[grp]
                        else:
                            y = 0.9 + 0.12 * task * (1.0 if grp else 0.0)
                        M.append({"subject": sid, "condition": cond, "window": w, "region": r, "n_voxels": nv,
                                  **{m: y + 0.02 * rng.standard_normal() for m in METRICS}})
        return pd.DataFrame(M), pd.DataFrame(W), pd.DataFrame(A)

    for scenario in ("artifact", "genuine"):
        M, W, A = make(scenario)
        keys = ["subject", "condition", "window"]
        agg = s1.aggregate_windows(M, W.merge(A, on=keys), "gm")
        tab = matched_comparison(agg, "blink_rate_fp", n_boot=300)
        grad = regional_gradient(M, W, n_boot=300)
        print(f"\n--- scenario: {scenario} ---")
        t = tab[tab.metric == "dfa_alpha"].sort_values("k", ascending=False)
        for _, r in t.iterrows():
            name = "at 0 imbalance" if r["k"] == 0 else ("all (unmatched)" if r["k"] == 6 else f"k={int(r['k'])}")
            imb = r["imbalance_unmatched"] if r["k"] == 6 else r["imbalance"]
            print(f"  {name:16s} remaining blink imbalance {imb:6.1f}/min   gap {_fmt(r['gap'], r['lo'], r['hi'])}")
        print("  regional gap (dfa): " + "  ".join(f"{r['group']} {r['dfa_alpha_gap']:+.3f}" for _, r in grad.iterrows()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--stage1", default="stage1_results")
    a.add_argument("--stage2", default="stage2_results")
    a.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    run_analyse(args) if args.cmd == "analyse" else selftest()
