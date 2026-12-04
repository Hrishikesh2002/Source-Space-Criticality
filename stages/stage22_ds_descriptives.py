#!/usr/bin/env python
# coding: utf-8
"""
stage22_ds_descriptives.py
==========================

Mean and standard deviation of each persistence metric in each condition of the open dataset (ds004148), alongside Hedges' g for
eyes closed -> eyes open and eyes closed -> each task (the reviewer asked for means and SDs next to the g values).

Per metric, scope (first 94 s; all complete blocks) and session (1, 2, 3 and the mean of the three): the across-participant mean (SD) of the
voxel-weighted subject values in the five states, and Hedges' g of the paired contrasts (same function and sign as the rest of the paper:
NEGATIVE = HIGHER IN THE SECOND CONDITION NAMED, so g < 0 for EC -> task means higher persistence in the task).

Writes  <out>/tab_ds_descriptives.tex  (tabular only; the float and caption are in the appendix)  and  <out>/ds_descriptives.csv.

Usage
-----
    python stage22_ds_descriptives.py --input stage14_results/region_metrics_long.csv --out tables
    python stage22_ds_descriptives.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import stage15_ds004148_analysis as s15

STATES = ["EC", "EO", "SUB", "MEM", "MUSIC"]
CONTRASTS = [("EC", "EO"), ("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC")]
DEC = {"dfa_alpha": 3, "hurst_H": 3, "autocorr_decay": 1, "mr_m": 3}
SCOPES = {"first2": "First 94~s", "all": "All complete 47-s blocks (up to 282~s)"}


def num(x, d=2, plus=False):
    s = f"{abs(x):.{d}f}"
    return f"$-{s}$" if x < 0 else (f"$+{s}$" if plus else s)


def build(df, metrics=None):
    metrics = metrics or [m for m in s15.METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    out = []
    for scope in ("first2", "all"):
        if not (df.scope == scope).any():
            continue
        sv = s15.subject_values(df, scope, metrics)
        sessions = sorted(sv.session.unique())
        for m in metrics:
            for ses in sessions + ["mean"]:
                d = sv[sv.session == ses] if ses != "mean" else sv.groupby(["subject", "state"])[metrics].mean().reset_index()
                P = d.pivot_table(index="subject", columns="state", values=m)
                row = dict(scope=scope, metric=m, session=ses, n=len(P))
                for st in STATES:
                    if st in P:
                        row[f"mean_{st}"], row[f"sd_{st}"] = float(P[st].mean()), float(P[st].std(ddof=1))
                for a, b in CONTRASTS:
                    if a in P and b in P:
                        x = P[[a, b]].dropna()
                        row[f"g_{a}_{b}"] = s15.g_paired(x[a].values, x[b].values)
                out.append(row)
    return pd.DataFrame(out)


def to_latex(t):
    lines = ["\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
             "Metric & Session & EC & EO & Subtraction & Memory & Singing & $g$ EC$\\to$EO & $g$ EC$\\to$SUB & $g$ EC$\\to$MEM & $g$ EC$\\to$MUSIC \\\\", "\\midrule"]
    for scope, label in SCOPES.items():
        g = t[t.scope == scope]
        if not len(g):
            continue
        lines.append(f"\\multicolumn{{11}}{{l}}{{\\textit{{{label}}}}} \\\\")
        for m in g.metric.unique():
            first = True
            for r in g[g.metric == m].itertuples():
                d = DEC[m]
                cells = [f"{getattr(r, f'mean_{st}'):.{d}f} ({getattr(r, f'sd_{st}'):.{d}f})" for st in STATES]
                gs = [num(getattr(r, f"g_{a}_{b}"), 2, plus=True) for a, b in CONTRASTS]
                ses = "mean of 3" if r.session == "mean" else r.session.replace("session", "")
                lines.append(f"{s15.LABEL[m] if first else ''} & {ses} & " + " & ".join(cells + gs) + " \\\\")
                first = False
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def selftest():
    rng = np.random.default_rng(0); rows = []
    for i in range(20):
        tr = rng.normal(0, .1)
        for ses in ("session1", "session2", "session3"):
            for st, e in (("EC", 0), ("EO", -.3), ("SUB", .1), ("MEM", .15), ("MUSIC", .02)):
                for sc in ("first2", "all"):
                    for r in range(3):
                        rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st, scope=sc, level="region", region=f"r{r}", n_voxels=3,
                                         dfa_alpha=1 + tr + e + .05 * rng.normal(), hurst_H=.8 + tr / 2 + e / 3 + .03 * rng.normal(),
                                         autocorr_decay=50 + 100 * tr + 60 * e + 5 * rng.normal(), mr_m=1 + tr / 3 + e / 5 + .02 * rng.normal()))
    df = pd.DataFrame(rows); t = build(df); tex = to_latex(t)
    print(tex[:1500])
    r = t[(t.scope == "first2") & (t.metric == "dfa_alpha") & (t.session == "session1")].iloc[0]
    sv = s15.subject_values(df, "first2", ["dfa_alpha"]); x = sv[(sv.session == "session1") & (sv.state == "EO")].dfa_alpha
    assert abs(r.mean_EO - x.mean()) < 1e-12 and abs(r.sd_EO - x.std(ddof=1)) < 1e-12 and r["g_EC_EO"] > 0 and r["g_EC_MEM"] < 0
    print("check: table values equal the direct mean/SD; g(EC->EO) > 0 (EC higher), g(EC->MEM) < 0 (MEM higher)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str}); os.makedirs(a.out, exist_ok=True)
    t = build(df); t.to_csv(op.join(a.out, "ds_descriptives.csv"), index=False)
    open(op.join(a.out, "tab_ds_descriptives.tex"), "w").write(to_latex(t))
    pd.set_option("display.width", 220)
    print(t[(t.session == "mean")].round(3).to_string(index=False))
    print(f"\nWrote {a.out}/tab_ds_descriptives.tex and ds_descriptives.csv")


if __name__ == "__main__":
    main()
