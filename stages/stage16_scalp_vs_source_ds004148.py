#!/usr/bin/env python
# coding: utf-8
"""
stage16_scalp_vs_source_ds004148.py
===================================

Replicates the paper's source-versus-scalp comparison (stage 11) on the ds004148 recordings:
the whole-cortex population signal (all 295 cortical voxels pooled; rows level == 'pooled',
region 'cortex-all') against the whole electrode array (rows level == 'sensor', region
'all-sensors'), from the SAME recordings, written by stage14_ds004148_adapter.py.

For each persistence metric and each contrast, per session and over the mean of sessions:
  * Hedges' g in each space (same function and sign as the paper: negative = higher in the
    second condition named), with the paired test p of each space;
  * the difference g_source - g_scalp (negative = larger task effect in source space) with a
    percentile 95% interval and two-sided p from a paired bootstrap over participants (the same
    resampled participants in both spaces), and Benjamini-Hochberg q within each session/scope.

Question answered: does the source-space advantage found in our own data (Hurst exponent, and
less securely autocorrelation decay) replicate in an independent sample of 60 participants?
In our data: Hurst source-minus-scalp g = -1.02 [-1.87, -0.42] (Rest vs GEO) and -0.93 [-1.99, -0.15]
(Rest vs WORD); autocorrelation decay -0.67 and -0.82; DFA -0.44 and -0.34; MR -0.19 and -0.20.

Usage
-----
    python stage16_scalp_vs_source_ds004148.py --input stage14_results/region_metrics_long.csv --out stage16_results
    python stage16_scalp_vs_source_ds004148.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")
import criticality_voxel_statistics_v2 as st

METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]
OFFICIAL11 = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha", "av_dur_mean", "eig_largest", "eig_n_signal",
              "susceptibility", "cv", "autocorr_decay"]
ALL_METRICS = OFFICIAL11 + ["mr_m"]
LABEL = {"spectral_beta": "Spectral exponent", "av_size_alpha": "Avalanche size exponent", "av_dur_alpha": "Avalanche duration exponent",
         "av_dur_mean": "Mean avalanche duration", "eig_largest": "Largest eigenvalue", "eig_n_signal": "Signal eigenvalues",
         "susceptibility": "Susceptibility", "cv": "CV", "dfa_alpha": "DFA exponent", "hurst_H": "Hurst exponent", "autocorr_decay": "Autocorrelation decay", "mr_m": "MR index"}
CONTRASTS = [("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC"), ("EC", "EO")]


def fast_g(a, b):
    d = a - b; n = len(d)
    return float((1 - 3 / (4 * (n - 1) - 1)) * d.mean() / d.std(ddof=1))


def values(df, scope, level, region, metrics):
    d = df[(df.scope == scope) & (df.level == level) & (df.region == region)]
    return d[["subject", "session", "state"] + metrics]


def compare(df, scope, metrics, n_boot=5000, seed=7, src_region="cortex-all", sen_region="all-sensors"):
    S, E = values(df, scope, "pooled", src_region, metrics), values(df, scope, "sensor", sen_region, metrics)
    rng = np.random.default_rng(seed); rows = []
    for ses in sorted(df.session.unique()) + ["mean"]:
        def pv(T, m):
            t = T if ses == "mean" else T[T.session == ses]
            if ses == "mean":
                t = t.groupby(["subject", "state"])[m].mean().reset_index()
            return t.pivot_table(index="subject", columns="state", values=m)
        fam = []
        for m in metrics:
            Ps, Pe = pv(S, m), pv(E, m)
            for a_, b_ in CONTRASTS:
                if not all(c in P for P in (Ps, Pe) for c in (a_, b_)):
                    continue
                x = pd.concat([Ps[[a_, b_]].add_suffix("_s"), Pe[[a_, b_]].add_suffix("_e")], axis=1).dropna()
                if len(x) < 8:
                    continue
                A1, B1, A2, B2 = (x[f"{a_}_s"].values, x[f"{b_}_s"].values, x[f"{a_}_e"].values, x[f"{b_}_e"].values)
                n = len(x); g1, g2 = fast_g(A1, B1), fast_g(A2, B2)
                dd = np.empty(n_boot)
                for k in range(n_boot):
                    i = rng.integers(0, n, n); dd[k] = fast_g(A1[i], B1[i]) - fast_g(A2[i], B2[i])
                lo, hi = np.nanpercentile(dd, [2.5, 97.5]); p = min(1.0, 2 * min(np.mean(dd >= 0), np.mean(dd <= 0)))
                _, p1, t1 = st.paired_test(A1, B1); _, p2, t2 = st.paired_test(A2, B2)
                fam.append(dict(scope=scope, session=ses, metric=m, contrast=f"{a_} -> {b_}", n=n, g_source=g1, g_scalp=g2, diff=g1 - g2, diff_lo=lo, diff_hi=hi,
                                p_diff=max(p, 1.0 / n_boot), p_source=p1, p_scalp=p2, ci_excludes_zero=bool(lo > 0 or hi < 0)))
        if fam:
            q = sp.false_discovery_control(np.array([r["p_diff"] for r in fam]), method="bh")
            for r, qq in zip(fam, q): r["q_diff"] = qq
            rows += fam
    return pd.DataFrame(rows)


def compact(t, scope, ses):
    g = t[(t.scope == scope) & (t.session == ses) & (t.contrast != "EC -> EO")].copy()
    if not len(g):
        return
    g["metric"] = g.metric.map(LABEL)
    g["cell"] = g.apply(lambda r: f"{r['diff']:+.2f}{'*' if r.q_diff < 0.05 else ' '}", axis=1)
    order = [LABEL[m] for m in ALL_METRICS if LABEL[m] in set(g.metric)]
    P = g.pivot_table(index="metric", columns="contrast", values="cell", aggfunc="first").reindex(order)
    print(f"\n=== source minus scalp g, scope '{scope}', {ses}  (negative = larger task effect in source space; * = BH q < 0.05) ===")
    print(P.to_string())


def report(t):
    pd.set_option("display.width", 230)
    if t.metric.nunique() > 4:
        for sc in t.scope.unique():
            compact(t, sc, "session1")
        s1 = t[(t.session == "session1") & (t.contrast != "EC -> EO")]
        print("\n(source - scalp) intervals excluding 0, session 1, rest -> task:", {sc: f"{int(g.ci_excludes_zero.sum())} of {len(g)}" for sc, g in s1.groupby("scope")})
        return
    x = t.copy(); x["metric"] = x.metric.map(LABEL)
    x["diff [95% CI]"] = x.apply(lambda r: f"{r['diff']:+.2f} [{r.diff_lo:+.2f}, {r.diff_hi:+.2f}]", axis=1)
    for (scope, ses), g in x.groupby(["scope", "session"]):
        if ses not in ("session1", "mean"):
            continue
        print(f"\n=== source (whole cortex) vs scalp (whole array): scope '{scope}', {ses} (negative diff = larger task effect in source space) ===")
        print(g[["metric", "contrast", "n", "g_source", "g_scalp", "diff [95% CI]", "p_diff", "q_diff", "p_source", "p_scalp"]].round(3).to_string(index=False))
    s1 = t[(t.session == "session1") & (t.scope == t.scope.iloc[0]) & (t.contrast != "EC -> EO")]
    print("\nsummary (session 1, rest -> task contrasts): number of (metric, contrast) pairs whose source-minus-scalp interval excludes 0:",
          f"{int(s1.ci_excludes_zero.sum())} of {len(s1)}; by metric:", s1.groupby("metric").ci_excludes_zero.sum().to_dict())
    print("Reading: a reliable negative difference for a metric means the task effect is larger in source space than at the scalp in this independent "
          "sample (replicating our finding for that metric); an interval including 0 means no reliable difference. Compare with our own data above.")


def selftest():
    rng = np.random.default_rng(2); rows = []
    for i in range(40):
        trait = rng.normal(0, .05)
        for ses in ("session1", "session2"):
            for state, e in (("EC", 0), ("SUB", 1), ("MEM", 1), ("MUSIC", .3), ("EO", .1)):
                for sc in ("first2", "all"):
                    for lvl, reg, gain in (("pooled", "cortex-all", (0.15, 0.04, 0.12)), ("sensor", "all-sensors", (0.15, 0.0, 0.0))):
                        rows.append(dict(subject=f"{i+1:02d}", session=ses, state=state, scope=sc, level=lvl, region=reg, n_voxels=61,
                                         dfa_alpha=.95 + trait + gain[0] * e + .07 * rng.normal(), hurst_H=.78 + trait / 2 + gain[1] * e + .03 * rng.normal(),
                                         autocorr_decay=50 + 200 * trait + 100 * gain[2] * e + 20 * rng.normal(), mr_m=.95 + trait / 3 + .03 * e + .01 * rng.normal()))
    df = pd.DataFrame(rows)
    t = compare(df, "first2", METRICS, n_boot=400); report(t)
    # the fast g equals the paper's function
    a, b = rng.normal(0, 1, 15), rng.normal(.5, 1, 15)
    print("\ncheck fast g == st.hedges_g_paired:", round(fast_g(a, b), 6), round(float(st.hedges_g_paired(pd.Series(a), pd.Series(b))), 6))
    h = t[(t.session == "session1") & (t.metric == "hurst_H") & (t.contrast == "EC -> SUB")].iloc[0]
    d_ = t[(t.session == "session1") & (t.metric == "dfa_alpha") & (t.contrast == "EC -> SUB")].iloc[0]
    print(f"planted: Hurst effect only in source -> diff {h['diff']:+.2f}, CI excludes 0: {h.ci_excludes_zero} | DFA effect equal in both -> CI excludes 0: {d_.ci_excludes_zero}")
    assert h.ci_excludes_zero and not d_.ci_excludes_zero


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage16_results")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str})
    if "level" not in df.columns or not (df.level == "sensor").any():
        raise SystemExit("no scalp rows in the input: rerun stage14 'run' without --no-scalp")
    have = df[df.level == "sensor"].subject.nunique(); tot = df.subject.nunique()
    print(f"subjects with scalp rows: {have} of {tot}" + ("   <-- the comparison uses only these; see the 'extras-only' mode of stage14" if have < tot else ""))
    os.makedirs(a.out, exist_ok=True)
    scopes = [s for s in ("first2", "all") if s in set(df.scope)]
    sens = df[df.level == "sensor"]; pool = df[df.level == "pooled"]
    metrics = [m for m in ALL_METRICS if m in df.columns and sens[m].notna().mean() > 0.5 and pool[m].notna().mean() > 0.5]
    print("metrics compared:", metrics)
    t = pd.concat([compare(df, sc, metrics, a.n_boot) for sc in scopes], ignore_index=True)
    t.to_csv(op.join(a.out, "source_vs_scalp_ds004148.csv"), index=False)
    report(t)
    print(f"\nWrote {a.out}/source_vs_scalp_ds004148.csv")


if __name__ == "__main__":
    main()
