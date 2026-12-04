#!/usr/bin/env python
# coding: utf-8
"""
stage15_ds004148_analysis.py
============================

Group analysis of the ds004148 region metrics written by stage14_ds004148_adapter.py
(region_metrics_long.csv). Same conventions as the paper: voxel-count-weighted subject means over
the 67 cortical regions; Shapiro-Wilk-gated paired test (paired t or Wilcoxon) from
criticality_voxel_statistics_v2; Hedges' g with a bootstrap interval, NEGATIVE = HIGHER in the
SECOND condition named (so 'EC -> SUB' with g < 0 means higher persistence in subtraction);
Benjamini-Hochberg within each family of contrasts.

Pre-specified primary contrasts (session 1, scope 'first2' = the first 94 s, as in the paper; N = 60)
    A. rest -> task, eyes closed in both:  EC -> SUB, EC -> MEM, EC -> MUSIC
    B. eye state:                          EC -> EO
    C. task content (cf. GEO vs WORD):     SUB vs MEM, SUB vs MUSIC, MEM vs MUSIC
  on the persistence metrics DFA exponent, Hurst exponent, autocorrelation decay and MR index.
Sessions 2 and 3 are independent-in-time replications; 'all' (all complete 47-s blocks) is the
sensitivity scope. The paper's own rest -> task effects for comparison: DFA g = -0.89 / -1.04,
Hurst -0.91 / -0.89, autocorrelation decay -0.59 / -0.82.

Reliability (the reviewer's question: are individual 47-s estimates stable?)
    * test-retest across sessions (90 min, 1 month): ICC(3,1) and Pearson r, per state and metric;
    * within recording: ICC(3,1) of a single 47-s block and ICC(3,k) of the mean of k blocks
      (needs the per-block scopes b1..b6, i.e. run the adapter WITHOUT --no-per-block);
    * stability of the task effect itself: correlation across participants of (task - EC) between sessions.

Usage
-----
    python stage15_ds004148_analysis.py --input stage14_results/region_metrics_long.csv --out stage15_results
    python stage15_ds004148_analysis.py selftest
"""

import argparse
import os
import os.path as op
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")
import criticality_voxel_statistics_v2 as st

METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]          # persistence metrics (the persistence-only runs)
OFFICIAL11 = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha", "av_dur_mean", "eig_largest", "eig_n_signal",
              "susceptibility", "cv", "autocorr_decay"]                    # the paper's 11 metrics
ALL_METRICS = OFFICIAL11 + ["mr_m"]
LABEL = {"spectral_beta": "Spectral exponent", "av_size_alpha": "Avalanche size exponent", "av_dur_alpha": "Avalanche duration exponent",
         "av_dur_mean": "Mean avalanche duration", "eig_largest": "Largest eigenvalue", "eig_n_signal": "Signal eigenvalues",
         "susceptibility": "Susceptibility", "cv": "CV", "dfa_alpha": "DFA exponent", "hurst_H": "Hurst exponent", "autocorr_decay": "Autocorrelation decay", "mr_m": "MR index",
         "dfa_alpha_continuous": "DFA (continuous)", "hurst_H_continuous": "Hurst (continuous)"}
FAMILIES = {"A rest->task (eyes closed)": [("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC")],
            "B eye state": [("EC", "EO")],
            "C task content": [("SUB", "MEM"), ("SUB", "MUSIC"), ("MEM", "MUSIC")]}


# ----------------------------------------------------------------------
def subject_values(df, scope, metrics):
    d = df[df.scope == scope]
    if "level" in d.columns:                 # pooled whole-cortex and scalp rows are analysed in stage 16, not averaged here
        d = d[(d.level == "region") | d.level.isna()]      # rows from an adapter version without a level column are region rows
    rows = []
    for (s, ses, state), g in d.groupby(["subject", "session", "state"]):
        row = dict(subject=s, session=ses, state=state)
        for m in metrics:
            ok = g[m].notna()
            row[m] = float(np.average(g.loc[ok, m], weights=g.loc[ok, "n_voxels"])) if ok.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def g_paired(a, b):
    return float(st.hedges_g_paired(pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))))


def boot_ci(a, b, n_boot=2000, seed=3):
    rng = np.random.default_rng(seed); n = len(a)
    gs = [g_paired(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return tuple(np.nanpercentile(gs, [2.5, 97.5]))


def contrasts(sv, session, scope, metrics, n_boot=2000):
    d = sv[sv.session == session] if session != "mean" else sv.groupby(["subject", "state"])[metrics].mean().reset_index()
    rows = []
    for fam, pairs in FAMILIES.items():
        fam_rows = []
        for m in metrics:
            P = d.pivot_table(index="subject", columns="state", values=m)
            for a_, b_ in pairs:
                if a_ not in P or b_ not in P:
                    continue
                x = P[[a_, b_]].dropna()
                if len(x) < 8:
                    continue
                a, b = x[a_].values, x[b_].values
                _, p, test = st.paired_test(a, b)
                lo, hi = boot_ci(a, b, n_boot)
                fam_rows.append(dict(family=fam, session=session, scope=scope, metric=m, contrast=f"{a_} -> {b_}", n=len(x), mean_a=a.mean(), mean_b=b.mean(),
                                     g=g_paired(a, b), g_lo=lo, g_hi=hi, test=test, p=p))
        if fam_rows:
            q = sp.false_discovery_control(np.array([r["p"] for r in fam_rows]), method="bh")
            for r, qq in zip(fam_rows, q):
                r["q"] = qq
            rows += fam_rows
    out = pd.DataFrame(rows)
    if len(out):
        out["q_across_metrics"] = out.groupby("contrast", group_keys=False)["p"].apply(
            lambda x: pd.Series(sp.false_discovery_control(x.values, method="bh"), index=x.index))
    return out


# ----------------------------------------------------------------------
def icc(M):
    """ICC(3,1) and ICC(3,k) of an n x k matrix (two-way mixed, consistency)"""
    M = M[np.isfinite(M).all(axis=1)]
    n, k = M.shape
    if n < 5 or k < 2:
        return np.nan, np.nan
    gm = M.mean(); ms_r = k * ((M.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    ss_e = ((M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + gm) ** 2).sum(); ms_e = ss_e / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e)), float((ms_r - ms_e) / ms_r)


def reliability(sv_first2, sv_all, blocks, metrics):
    rows = []
    for scope_name, sv in (("first2", sv_first2), ("all", sv_all)):
        for m in metrics:
            for state, g in sv.groupby("state"):
                P = g.pivot_table(index="subject", columns="session", values=m)
                if P.shape[1] < 2:
                    continue
                i31, i3k = icc(P.values)
                r12 = P.iloc[:, [0, 1]].corr().iloc[0, 1] if P.shape[1] >= 2 else np.nan
                r13 = P.iloc[:, [0, 2]].corr().iloc[0, 1] if P.shape[1] >= 3 else np.nan
                rows.append(dict(kind=f"test-retest sessions ({scope_name})", metric=m, state=state, n=len(P), icc31=i31, icc3k=i3k, r_s1_s2=r12, r_s1_s3=r13))
    if blocks is not None and len(blocks):
        for m in metrics:
            for (state, ses), g in blocks.groupby(["state", "session"]):
                P = g.pivot_table(index="subject", columns="scope", values=m)
                i31, i3k = icc(P.values)
                rows.append(dict(kind="within recording: single 47-s block / mean of blocks", metric=m, state=state, session=ses, n=len(P), icc31=i31, icc3k=i3k))
    return pd.DataFrame(rows)


def effect_stability(sv, metrics):
    rows = []
    for m in metrics:
        for task in ("SUB", "MEM", "MUSIC", "EO"):
            P = sv.pivot_table(index="subject", columns=["session", "state"], values=m)
            sess = sorted(sv.session.unique())
            dl = {s: (P[(s, task)] - P[(s, "EC")]) for s in sess if (s, task) in P and (s, "EC") in P}
            for a_, b_ in combinations(dl, 2):
                x = pd.concat([dl[a_], dl[b_]], axis=1).dropna()
                if len(x) >= 8:
                    r, p = sp.pearsonr(x.iloc[:, 0], x.iloc[:, 1])
                    rows.append(dict(metric=m, effect=f"EC -> {task}", sessions=f"{a_} vs {b_}", n=len(x), r=r, p=p))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
def run(df, outdir=None, n_boot=2000):
    metrics = [m for m in ALL_METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    print("metrics analysed:", metrics)
    if "level" in df.columns:
        print("rows by level:", df.level.fillna("(none: older adapter version)").value_counts().to_dict())
    sv1, sva = subject_values(df, "first2", metrics), (subject_values(df, "all", metrics) if (df.scope == "all").any() else None)
    sessions = sorted(df.session.unique())
    prim = pd.concat([contrasts(sv1, s, "first2", metrics, n_boot) for s in sessions] + [contrasts(sv1, "mean", "first2", metrics, n_boot)], ignore_index=True)
    sens = pd.concat([contrasts(sva, s, "all", metrics, n_boot) for s in sessions], ignore_index=True) if sva is not None else pd.DataFrame()
    bl = df[df.scope.str.match(r"^b\d+$")]
    blocks = None
    if len(bl):
        parts = []
        for sc, g in bl.groupby("scope"):
            v = subject_values(g.assign(scope=sc), sc, metrics); v["scope"] = sc; parts.append(v)
        blocks = pd.concat(parts, ignore_index=True)
    rel = reliability(sv1, sva if sva is not None else sv1, blocks, metrics)
    stab = effect_stability(sv1, metrics)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        prim.to_csv(op.join(outdir, "contrasts_first94s.csv"), index=False)
        if len(sens): sens.to_csv(op.join(outdir, "contrasts_allblocks.csv"), index=False)
        rel.to_csv(op.join(outdir, "reliability.csv"), index=False); stab.to_csv(op.join(outdir, "task_effect_stability.csv"), index=False)
    return prim, sens, rel, stab


def compact(t, title):
    """metrics x contrasts of Hedges' g; * = BH q < 0.05 across the metrics of that contrast (the paper's convention)"""
    if t is None or not len(t):
        return
    x = t.copy(); x["metric"] = x.metric.map(LABEL)
    x["cell"] = x.apply(lambda r: f"{r.g:+.2f}{'*' if r.q_across_metrics < 0.05 else ' '}", axis=1)
    order = [LABEL[m] for m in ALL_METRICS if LABEL[m] in set(x.metric)]
    P = x.pivot_table(index="metric", columns="contrast", values="cell", aggfunc="first").reindex(order)
    cols = [c for fam in FAMILIES.values() for a_, b_ in fam for c in [f"{a_} -> {b_}"] if c in P.columns]
    print(f"\n=== {title} ===  (g; negative = higher in the second condition; * = q < 0.05 across the metrics)")
    print(P[cols].to_string())
    t11 = t[t.metric.isin(OFFICIAL11)]            # the paper counts significant metrics out of its 11 (the MR index is extra)
    ns = t11.groupby("contrast").apply(lambda g: f"{int((g.q_across_metrics < 0.05).sum())}/{len(g)}")
    print("significant metrics:", {c: ns[c] for c in cols})


def report(prim, sens, rel, stab):
    pd.set_option("display.width", 220)
    if prim.metric.nunique() > 4:
        compact(prim[prim.session == "session1"], "PRIMARY: session 1, first 94 s")
        compact(sens[sens.session == "session1"] if len(sens) else None, "sensitivity: session 1, all complete blocks")
        for ses in [x for x in prim.session.unique() if x not in ("session1", "mean")]:
            compact(prim[prim.session == ses], f"replication: {ses}, first 94 s")
        if len(rel):
            r = rel.copy(); r["metric"] = r.metric.map(LABEL)
            print("\n=== reliability ranking: median ICC(3,1) over states, by metric ===")
            print(r.groupby(["kind", "metric"]).icc31.median().round(2).unstack(0).to_string())
        return
    def show(t, title):
        if t is None or not len(t): return
        x = t.copy(); x["metric"] = x.metric.map(LABEL)
        x["g [95% CI]"] = x.apply(lambda r: f"{r.g:+.2f} [{r.g_lo:+.2f}, {r.g_hi:+.2f}]", axis=1)
        print(f"\n=== {title} ==="); print(x[["family", "session", "metric", "contrast", "n", "g [95% CI]", "test", "p", "q"]].round(4).to_string(index=False))
    show(prim[prim.session == "session1"], "PRIMARY: session 1, first 94 s (g negative = higher in the second condition)")
    show(prim[prim.session != "session1"], "replications: sessions 2, 3 and the mean over sessions, first 94 s")
    show(sens, "sensitivity: all complete blocks")
    if len(rel):
        r = rel.copy(); r["metric"] = r.metric.map(LABEL)
        print("\n=== reliability: median ICC over states (test-retest across sessions; within-recording single block and mean of blocks) ===")
        print(r.groupby(["kind", "metric"])[["icc31", "icc3k"]].median().round(2).to_string())
    if len(stab):
        s = stab.copy(); s["metric"] = s.metric.map(LABEL)
        print("\n=== is the task effect (task - EC) stable across sessions? correlation across participants ===")
        print(s.groupby(["metric", "effect"])["r"].median().unstack().round(2).to_string())
    print("\nReading (fixed in advance): (A) a persistence increase in SUB/MEM/MUSIC relative to EC, with eyes closed in both and no stimulus schedule, "
          "means that engagement without visual input or a periodic schedule is enough to raise these metrics. (B) EC -> EO shows how much of our own "
          "rest -> task effect could be eye state. (C) differences among tasks show what the measures can resolve (cf. GEO vs WORD). Reliability: a low ICC "
          "of a single 47-s block means that individual estimates are noisy, whatever the group effect.")


def selftest():
    rng = np.random.default_rng(1); rows = []
    trait = {m: rng.normal(0, 0.05, 20) for m in METRICS}
    eff = {"EC": 0.0, "EO": 0.02, "SUB": 0.12, "MEM": 0.14, "MUSIC": 0.03}
    for i in range(20):
        for ses in ("session1", "session2", "session3"):
            for state, e in eff.items():
                for sc in ["first2", "all"] + [f"b{k}" for k in range(1, 7)]:
                    for r in range(5):
                        rows.append(dict(subject=f"{i+1:02d}", session=ses, state=state, scope=sc, region=f"ctx_r{r}", n_voxels=int(rng.integers(1, 9)),
                                         dfa_alpha=0.95 + trait["dfa_alpha"][i] + e + 0.06 * rng.normal(), hurst_H=0.78 + trait["hurst_H"][i] + 0.4 * e + 0.03 * rng.normal(),
                                         autocorr_decay=50 + 300 * trait["autocorr_decay"][i] + 300 * e + 20 * rng.normal(), mr_m=0.95 + trait["mr_m"][i] / 3 + 0.1 * e + 0.01 * rng.normal()))
    df = pd.DataFrame(rows)
    prim, sens, rel, stab = run(df, n_boot=300)
    report(prim, sens, rel, stab)
    p1 = prim[(prim.session == "session1") & (prim.metric == "dfa_alpha") & (prim.contrast == "EC -> SUB")].iloc[0]
    print(f"\ncheck: planted EC->SUB DFA effect +0.12 on SD ~0.07 -> g = {p1.g:+.2f} (negative = higher in SUB), q = {p1.q:.4f}")
    assert p1.g < -0.8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage15_results")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str})
    print(f"read {a.input}: {df.subject.nunique()} subjects, sessions {sorted(df.session.unique())}, states {sorted(df.state.unique())}, scopes {sorted(df.scope.unique())[:10]}")
    report(*run(df, a.out, a.n_boot))
    print(f"\nWrote tables to {a.out}/")


if __name__ == "__main__":
    main()
