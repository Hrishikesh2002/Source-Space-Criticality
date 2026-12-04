#!/usr/bin/env python
# coding: utf-8
"""
stage8_behaviour.py
===================

Is the rest-to-task increase in persistence related to memory performance?

Criticality theory predicts functional consequences of proximity to the critical
regime, so a relation between a participant's task-induced change in persistence
and their recall would be a functional link (not by itself evidence of
criticality). With N = 15 the test is exploratory: only correlations of about
|rho| >= 0.52 can reach p < 0.05.

Pre-specified primary family (8 tests, BH-FDR across them):
    change in persistence in the WORD condition (task_word minus rest) versus
    word free recall, and change in the GEO condition versus geometric-shape
    recall, for DFA, Hurst, autocorrelation decay and the MR index, whole
    cortex, two-sided Spearman.

Secondary (reported as exploratory, FDR within each family):
    rest-level and task-level metric versus matched recall; pooled change versus
    total recall; pooled change versus VVIQ.

Sensitivity: the primary family without the participants listed in --exclude
(default 14 and 16: cannabis within three months, and a reported mental-health
history, respectively; both outside the protocol's stated eligibility).

Usage
-----
    python stage8_behaviour.py --lobar stage5_lobar_results/lobar_metrics_long.csv \
        --scores cognitive_scores.csv --output stage8_behaviour_results
    python stage8_behaviour.py --selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
import stage5_lobar as s5

METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]
RECALL = {"word": "Word Free Recall", "geo": "Geometric Shape recall"}
COND = {"word": "task_word", "geo": "task_geo"}


def subject_table(long_df, scores, region=s5.GLOBAL):
    d = long_df[long_df.region == region].copy()
    d["pid"] = d["subject"].astype(int)
    out = pd.DataFrame(index=sorted(d.pid.unique()))
    for m in METRICS:
        w = d.pivot_table(index="pid", columns="condition", values=m)
        out[f"rest_{m}"] = w["resting"]
        for k, c in COND.items():
            out[f"{k}_{m}"] = w[c]
            out[f"d_{k}_{m}"] = w[c] - w["resting"]
        out[f"d_pool_{m}"] = 0.5 * (out[f"d_word_{m}"] + out[f"d_geo_{m}"])
    sc = scores.set_index("Participant #")
    out["recall_word"] = sc["Word Free Recall"]
    out["recall_geo"] = sc["Geometric Shape recall"]
    out["recall_total"] = out.recall_word + out.recall_geo
    out["vviq"] = sc["VVIQ"]
    return out


def rho_ci(x, y, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x); r = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            r.append(sp_stats.spearmanr(x[i], y[i])[0])
    return np.percentile(r, [2.5, 97.5])


def test_family(tab, pairs, label):
    rows = []
    for x, y, desc in pairs:
        d = tab[[x, y]].dropna()
        if len(d) < 6:
            continue
        rho, p = sp_stats.spearmanr(d[x], d[y]); lo, hi = rho_ci(d[x].values, d[y].values)
        rows.append({"family": label, "test": desc, "x": x, "y": y, "n": len(d), "rho": rho, "ci_lo": lo,
                     "ci_hi": hi, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = s5._bh(out["p"].values)
    return out


def min_detectable_rho(n, alpha=0.05):
    t = sp_stats.t.ppf(1 - alpha / 2, n - 2)
    return t / np.sqrt(n - 2 + t ** 2)


def primary_pairs():
    return [(f"d_{k}_{m}", f"recall_{k}", f"change in {m} ({k}) vs {k} recall") for m in METRICS for k in ("word", "geo")]


def run_all(tab, exclude):
    prim = test_family(tab, primary_pairs(), "PRIMARY")
    sens = test_family(tab.drop(index=[e for e in exclude if e in tab.index]), primary_pairs(),
                       f"PRIMARY without participants {exclude}")
    sec = pd.concat([
        test_family(tab, [(f"rest_{m}", f"recall_{k}", f"rest {m} vs {k} recall") for m in METRICS for k in ("word", "geo")],
                    "SECONDARY: rest level"),
        test_family(tab, [(f"{k}_{m}", f"recall_{k}", f"task {m} ({k}) vs {k} recall") for m in METRICS for k in ("word", "geo")],
                    "SECONDARY: task level"),
        test_family(tab, [(f"d_pool_{m}", "recall_total", f"pooled change in {m} vs total recall") for m in METRICS],
                    "SECONDARY: pooled change vs total recall"),
        test_family(tab, [(f"d_pool_{m}", "vviq", f"pooled change in {m} vs VVIQ") for m in METRICS],
                    "SECONDARY: pooled change vs VVIQ")])
    return prim, sens, sec


def scatter(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6))
    for i, k in enumerate(("word", "geo")):
        for j, m in enumerate(METRICS):
            x, y = tab[f"d_{k}_{m}"], tab[f"recall_{k}"]
            ax[i, j].scatter(x, y, color="C3" if k == "word" else "C0")
            for pid, xx, yy in zip(tab.index, x, y):
                ax[i, j].annotate(str(pid), (xx, yy), fontsize=7, xytext=(3, 3), textcoords="offset points")
            r, p = sp_stats.spearmanr(x, y)
            ax[i, j].set_title(f"{m} ({k}): rho {r:+.2f}, p {p:.2f}", fontsize=9)
            ax[i, j].set_xlabel("change from rest"); ax[i, j].set_ylabel(f"{k} recall")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def report(prim, sens, sec, n):
    f = lambda r: f"{r.rho:+.2f} [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]  p={r.p:.3f}  q={r.q:.3f}"
    print(f"N = {n}; smallest |rho| that reaches p < 0.05 at this N: {min_detectable_rho(n):.2f}")
    print("\n=== PRIMARY family (8 tests; BH-FDR across the 8) ===")
    for _, r in prim.iterrows():
        print(f"  {r.test:58s} {f(r)}")
    print("\n=== Same tests without the participants outside the protocol's eligibility ===")
    for _, r in sens.iterrows():
        print(f"  {r.test:58s} n={r.n:2d} {f(r)}")
    print("\n=== SECONDARY / exploratory (FDR within each family) ===")
    for fam, g in sec.groupby("family"):
        print(f"  -- {fam}")
        for _, r in g.iterrows():
            print(f"     {r.test:56s} {f(r)}")
    print("\nReading: a significant primary result would be a functional link between the persistence increase and "
          "memory performance. A null result at this N is uninformative (power), not evidence of no relation.")


def main(args):
    long_df = pd.read_csv(args.lobar, dtype={"subject": str})
    scores = pd.read_csv(args.scores)
    tab = subject_table(long_df, scores)
    os.makedirs(args.output, exist_ok=True)
    tab.to_csv(op.join(args.output, "subject_table.csv"))
    prim, sens, sec = run_all(tab, args.exclude)
    pd.concat([prim, sens, sec]).to_csv(op.join(args.output, "behaviour_tests.csv"), index=False)
    scatter(tab, op.join(args.output, "behaviour_scatter.png"))
    report(prim, sens, sec, len(tab))
    print(f"\nFiles in {args.output}/: subject_table.csv, behaviour_tests.csv, behaviour_scatter.png")


def selftest():
    rng = np.random.default_rng(1)
    n = 15
    pid = np.arange(2, 2 + n)
    recall_w = rng.integers(7, 17, n).astype(float)
    recall_g = rng.integers(8, 17, n).astype(float)
    rows = []
    for p, rw, rg in zip(pid, recall_w, recall_g):
        base = {"dfa_alpha": 0.89, "hurst_H": 0.72, "autocorr_decay": 13.0, "mr_m": 0.93}
        for m, b in base.items():
            sd = {"dfa_alpha": 0.05, "hurst_H": 0.02, "autocorr_decay": 8.0, "mr_m": 0.02}[m]
            plant = 0.06 * (rw - recall_w.mean()) / recall_w.std() if m == "dfa_alpha" else 0.0   # planted: DFA change tracks word recall
            rows += [{"subject": f"{p:03d}", "region": s5.GLOBAL, "condition": "resting", m: b + sd * rng.standard_normal()},
                     {"subject": f"{p:03d}", "region": s5.GLOBAL, "condition": "task_word", m: b + 3 * sd + plant + sd * rng.standard_normal()},
                     {"subject": f"{p:03d}", "region": s5.GLOBAL, "condition": "task_geo", m: b + 3 * sd + sd * rng.standard_normal()}]
    long_df = pd.DataFrame(rows).groupby(["subject", "region", "condition"], as_index=False).first()
    scores = pd.DataFrame({"Participant #": pid, "Word Free Recall": recall_w, "Geometric Shape recall": recall_g,
                           "VVIQ": rng.integers(33, 77, n)})
    tab = subject_table(long_df, scores)
    prim, sens, sec = run_all(tab, [14, 16])
    top = prim.sort_values("p").iloc[0]
    print(f"planted word-recall relation with the DFA change: found '{top.test}' rho {top.rho:+.2f}, p {top.p:.4f}, q {top.q:.3f}")
    others = prim[~prim.test.str.contains("dfa_alpha \\(word\\)")]
    print(f"unplanted primary tests: smallest p {others.p.min():.2f}, smallest q {others.q.min():.2f} (expect q not small)")
    print(f"without participants 14 and 16: n = {int(sens.n.iloc[0])}; minimum detectable |rho| at N=15: {min_detectable_rho(15):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lobar", default="stage5_lobar_results/lobar_metrics_long.csv")
    ap.add_argument("--scores", default="cognitive_scores.csv")
    ap.add_argument("--output", default="stage8_behaviour_results")
    ap.add_argument("--exclude", type=int, nargs="+", default=[14, 16])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
