#!/usr/bin/env python
# coding: utf-8
"""
stage17_task_equivalence.py
===========================

Can we state DIFFERENCE or INDIFFERENCE between the three tasks (SUB, MEM, MUSIC) in ds004148?
Not significant is not the same as equivalent. For each session, scope, task pair and metric this
runs the paper's own equivalence machinery (criticality_equivalence.py): the paired t-test, the
default JZS Bayes factor, and TOST against a smallest effect size of interest (SESOI, paired d_z;
default 0.5 as in the GEO-vs-WORD analysis; use --sesoi-d 0.3 for a stricter bound), and the same
four-way verdict: difference supported / difference with weak Bayesian support / equivalence
supported / equivalence suggested / inconclusive.

With N = 60 (instead of 15) the power to demonstrate equivalence is much higher than in GEO vs WORD.

Usage
-----
    python stage17_task_equivalence.py --input stage14_results/region_metrics_long.csv --out stage17_results
    python stage17_task_equivalence.py --sesoi-d 0.3
    python stage17_task_equivalence.py selftest
"""
import argparse
import os
import os.path as op
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")
import criticality_equivalence as eq
import stage15_ds004148_analysis as s15

PAIRS = [("SUB", "MEM"), ("SUB", "MUSIC"), ("MEM", "MUSIC")]


def analyse(df, sesoi_d=0.5, scopes=("first2", "all")):
    metrics = [m for m in s15.ALL_METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    rows = []
    for scope in scopes:
        if not (df.scope == scope).any():
            continue
        sv = s15.subject_values(df, scope, metrics)
        for ses in sorted(sv.session.unique()) + ["mean"]:
            d = sv[sv.session == ses] if ses != "mean" else sv.groupby(["subject", "state"])[metrics].mean().reset_index()
            for m in metrics:
                P = d.pivot_table(index="subject", columns="state", values=m)
                for a_, b_ in PAIRS:
                    if a_ not in P or b_ not in P:
                        continue
                    x = P[[a_, b_]].dropna(); a, b = x[a_].values, x[b_].values
                    n = len(x)
                    if n < 8:
                        continue
                    t, p = sp.ttest_rel(a, b)
                    tost = eq.tost_paired(a, b, sesoi_d=sesoi_d)
                    row = dict(scope=scope, session=ses, metric=m, contrast=f"{a_} vs {b_}", n=n, dz=float(t / np.sqrt(n)), t=float(t), p_two_sided=float(p),
                               BF10_jzs=float(eq.bf10_jzs_paired(t, n)), tost_p=tost["tost_p"], equivalent_tost=bool(tost["equivalent"]), sesoi_d=sesoi_d)
                    row["BF01_jzs"] = 1.0 / row["BF10_jzs"] if row["BF10_jzs"] > 0 else np.nan
                    row["verdict"] = eq._verdict(row)
                    rows.append(row)
    return pd.DataFrame(rows)


def report(t):
    pd.set_option("display.width", 200)
    t = t.copy(); t["metric"] = t.metric.map(s15.LABEL)
    print("\n=== verdicts among tasks, counted over metrics x task pairs, by session and scope ===")
    print(t.groupby(["scope", "session"]).verdict.value_counts().unstack(fill_value=0).to_string())
    for scope in t.scope.unique():
        g = t[(t.scope == scope) & (t.session == "mean")]
        if len(g):
            print(f"\n--- mean of the three sessions, scope '{scope}': |dz|, TOST p, BF01, verdict ---")
            print(g[["metric", "contrast", "dz", "p_two_sided", "tost_p", "BF01_jzs", "verdict"]].round(3).to_string(index=False))
    print("\nReading: 'equivalence supported' needs BOTH the TOST (|true effect| < SESOI) and BF01 >= 3; 'difference supported' needs p < .05 and BF10 >= 3. "
          "Everything else is a statement about what the data cannot decide. The SESOI is a choice and must be justified; report 0.5 and 0.3.")


def selftest():
    rng = np.random.default_rng(1); rows = []
    for i in range(60):
        tr = rng.normal(0, .4)
        for ses in ("session1", "session2"):
            for st_, e in (("EC", 0), ("SUB", .2), ("MEM", .2), ("MUSIC", .2 if ses == "session2" else .6)):
                for sc in ("first2", "all"):
                    for r in range(3):
                        rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope=sc, level="region", region=f"r{r}", n_voxels=3,
                                         dfa_alpha=1 + tr + e + .4 * rng.normal(), hurst_H=.8 + tr / 3 + .1 * e + .1 * rng.normal()))
    t = analyse(pd.DataFrame(rows)); report(t)
    g = t[(t.scope == "first2") & (t.metric == "dfa_alpha") & (t.contrast == "SUB vs MEM") & (t.session == "session2")].iloc[0]
    h = t[(t.scope == "first2") & (t.metric == "dfa_alpha") & (t.contrast == "SUB vs MUSIC") & (t.session == "session1")].iloc[0]
    print(f"\nplanted: SUB = MEM (session 2) -> {g.verdict}; SUB vs MUSIC differ by ~0.4 SD of the data (session 1) -> {h.verdict}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage17_results"); ap.add_argument("--sesoi-d", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str})
    os.makedirs(a.out, exist_ok=True)
    t = analyse(df, a.sesoi_d); t.to_csv(op.join(a.out, f"task_equivalence_sesoi{a.sesoi_d}.csv"), index=False)
    report(t); print(f"\nWrote {a.out}/task_equivalence_sesoi{a.sesoi_d}.csv")


if __name__ == "__main__":
    main()
