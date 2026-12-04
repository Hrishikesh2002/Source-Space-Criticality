#!/usr/bin/env python
# coding: utf-8
"""
stage12_geo_word_evidence.py
============================

What can the persistence measures say about GEO versus WORD?  Three things are computed from
the SAME subject-level values as the paper's tables (voxel-count-weighted subject means of the
cortical regions, via criticality_voxel_statistics_v2._subject_means).

1. Maximum Bayes factor for a difference (Edwards-Lindman-Savage / Goodman bound), from the paired t
        F10_max = exp(t^2 / 2)
   This is the LARGEST Bayes factor for a GEO-WORD difference that ANY effect size, i.e. any prior
   concentrated on the best-supported effect, could produce under the normal-likelihood
   approximation. The data cannot favour a difference by more than F10_max : 1. It is an upper
   bound, not evidence: it is optimistic by construction. Also given:
     F01_min = exp(-t^2/2)            (Goodman's minimum Bayes factor for the null)
     max P(H1 | data) at 1:1 prior odds = F10_max / (1 + F10_max)
     F10_max_t: the same bound under the exact t likelihood (non-central t, maximised over the
                non-centrality), which matters at n = 15.

2. Effect-size correlation from the t statistic
        r_t = sign(t) * sqrt( t^2 / (t^2 + df) )
   NOTE: this is the correlation between the condition difference and its predictor, i.e. an
   EFFECT SIZE of the GEO-WORD difference. It is small when the conditions do not differ. It is
   NOT the correlation between the GEO values and the WORD values across participants.

3. The correlation across participants between the two conditions
   Pearson r and Spearman rho of GEO against WORD (with 95% Fisher-z interval), plus ICC(3,1),
   and for comparison Rest-GEO and Rest-WORD. A high GEO-WORD correlation means that participants
   keep their rank order across the two tasks. Compare it with the Rest-task correlations and
   with the within-condition reliability before reading it as "same organisation".

Usage
-----
    python stage12_geo_word_evidence.py
    python stage12_geo_word_evidence.py --input criticality_results_voxel_v7_lm_cortical/all_subjects_all_conditions_criticality.csv
    python stage12_geo_word_evidence.py selftest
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

CANDIDATES = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha", "av_dur_mean", "eig_largest",
              "eig_n_signal", "eig_nsignal", "susceptibility", "cv", "autocorr_decay", "mr_m"]
LABEL = {"dfa_alpha": "DFA exponent", "spectral_beta": "Spectral exponent", "hurst_H": "Hurst exponent",
         "av_size_alpha": "Avalanche size exponent", "av_dur_alpha": "Avalanche duration exponent", "av_dur_mean": "Mean avalanche duration",
         "eig_largest": "Largest eigenvalue", "eig_n_signal": "Signal eigenvalues", "eig_nsignal": "Signal eigenvalues",
         "susceptibility": "Susceptibility", "cv": "CV", "autocorr_decay": "Autocorrelation decay", "mr_m": "MR index"}


# ----------------------------------------------------------------------
def max_bayes_factor(t):
    """Edwards-Lindman-Savage / Goodman bound from the t statistic (normal-likelihood approximation)"""
    return float(np.exp(t * t / 2.0))


def max_bayes_factor_t(t, df):
    """same bound under the exact t likelihood: sup over the non-centrality of nct.pdf(t; df, ncp) / t.pdf(t; df)"""
    from scipy.optimize import minimize_scalar
    if not np.isfinite(t) or abs(t) < 1e-9:
        return 1.0
    f = lambda ncp: -sp.nct.logpdf(t, df, ncp)
    res = minimize_scalar(f, bounds=(-3 * abs(t) - 1, 3 * abs(t) + 1), method="bounded")
    return float(np.exp(-res.fun - sp.t.logpdf(t, df)))


def effect_size_r(t, df):
    return float(np.sign(t) * np.sqrt(t * t / (t * t + df)))


def fisher_ci(r, n, level=0.95):
    if n < 4 or not np.isfinite(r) or abs(r) >= 1:
        return np.nan, np.nan
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); q = sp.norm.ppf(0.5 + level / 2)
    return float(np.tanh(z - q * se)), float(np.tanh(z + q * se))


def icc31(x, y):
    """ICC(3,1): consistency of two measurements across participants (two-way mixed, single measure)"""
    d = np.column_stack([x, y]); n, k = d.shape
    gm = d.mean()
    ms_r = k * ((d.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    ss_tot = ((d - gm) ** 2).sum(); ss_r = k * ((d.mean(axis=1) - gm) ** 2).sum(); ss_c = n * ((d.mean(axis=0) - gm) ** 2).sum()
    ms_e = (ss_tot - ss_r - ss_c) / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e))


def correlations(a, b):
    ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]; n = len(a)
    r, p = sp.pearsonr(a, b); rho, prho = sp.spearmanr(a, b); lo, hi = fisher_ci(r, n)
    return dict(n=n, pearson_r=r, pearson_lo=lo, pearson_hi=hi, pearson_p=p, spearman_rho=rho, spearman_p=prho, icc31=icc31(a, b))


# ----------------------------------------------------------------------
def subject_table(df, metric):
    out = {}
    for c in ("resting", "task_geo", "task_word"):
        out[c] = st._subject_means(df, metric, c, True)
    return pd.DataFrame(out).dropna()


def run(df, outdir=None):
    metrics = [m for m in CANDIDATES if m in df.columns]
    seen = set(); metrics = [m for m in metrics if not (LABEL[m] in seen or seen.add(LABEL[m]))]
    ev_rows, corr_rows = [], []
    for m in metrics:
        S = subject_table(df, m)
        if len(S) < 5:
            continue
        a, b = S["task_geo"].values, S["task_word"].values           # t > 0: GEO higher than WORD
        n = len(S); df_ = n - 1
        t, p_t = sp.ttest_rel(a, b)
        stat, p_main, test = st.paired_test(a, b)                     # the test used in the paper's tables
        F = max_bayes_factor(t)
        ev_rows.append(dict(metric=m, n=n, mean_geo=a.mean(), mean_word=b.mean(), t=t, df=df_, p_t=p_t, test_in_paper=test, p_in_paper=p_main,
                            dz=t / np.sqrt(n), r_effect_size=effect_size_r(t, df_), F10_max=F, F10_max_t=max_bayes_factor_t(t, df_),
                            F01_min=float(np.exp(-t * t / 2)), max_P_H1_5050=F / (1 + F)))
        for (x, y, lab) in (("task_geo", "task_word", "GEO vs WORD"), ("resting", "task_geo", "Rest vs GEO"), ("resting", "task_word", "Rest vs WORD")):
            corr_rows.append(dict(metric=m, pair=lab, **correlations(S[x].values, S[y].values)))
        dg, dw = S["task_geo"] - S["resting"], S["task_word"] - S["resting"]
        corr_rows.append(dict(metric=m, pair="change from rest: GEO vs WORD", **correlations(dg.values, dw.values)))
    ev, co = pd.DataFrame(ev_rows), pd.DataFrame(corr_rows)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        ev.to_csv(op.join(outdir, "geo_word_evidence.csv"), index=False)
        co.to_csv(op.join(outdir, "between_condition_correlations.csv"), index=False)
    return ev, co


def report(ev, co):
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    ev = ev.copy(); ev["metric"] = ev.metric.map(LABEL)
    print("\n=== GEO vs WORD: paired t, maximum Bayes factor for a difference, effect-size r (t > 0: GEO higher) ===")
    print(ev[["metric", "n", "t", "df", "p_t", "test_in_paper", "p_in_paper", "dz", "r_effect_size", "F10_max", "F10_max_t", "max_P_H1_5050"]].round(3).to_string(index=False))
    print("\nReading F10_max: the data cannot favour a GEO-WORD difference by more than F10_max : 1, whatever the prior. A small value means "
          "that the data give at most weak evidence for a difference. It does NOT show that the conditions are the same (for that see BF01 and "
          "the equivalence tests), and a large value is an upper bound, not evidence: it is optimistic by construction and, with 11 metrics, "
          "some values will be large by chance. 'r_effect_size' is the size of the GEO-WORD difference, not the correlation between conditions.")
    print("\n=== Correlation ACROSS PARTICIPANTS between conditions (voxel-weighted subject values) ===")
    c = co.copy(); c["metric"] = c.metric.map(LABEL)
    piv = c.pivot_table(index="metric", columns="pair", values="pearson_r").round(2)
    print(piv.to_string())
    g = c[c.pair == "GEO vs WORD"][["metric", "n", "pearson_r", "pearson_lo", "pearson_hi", "pearson_p", "spearman_rho", "icc31"]].round(2)
    print("\nGEO vs WORD in detail:"); print(g.to_string(index=False))
    print("\nReading: a high GEO-WORD correlation means participants keep their rank order across the two tasks; it does not show that the "
          "conditions have the same mean (use the paired tests) and it must be compared with Rest-GEO and Rest-WORD (stable individual differences "
          "give high correlations across ANY two conditions) and with the reliability within a condition before it is read as shared organisation. "
          "The change-from-rest correlation shares the rest baseline between its two terms and is inflated by it.")


def crosscheck(df, stats_dir):
    p = op.join(stats_dir, "02_condition_comparisons.csv")
    if not op.exists(p):
        print(f"\n(cross-check skipped: {p} not found)"); return
    c = pd.read_csv(p); c = c[c.pair.astype(str).str.contains("Geo task vs Word")]
    rest = {m: st._subject_means(df, m, "resting", True).mean() for m in ("dfa_alpha", "hurst_H", "autocorr_decay") if m in df.columns}
    print("\n--- cross-check against the paper's tables ---")
    print("resting means (paper: DFA 0.892, Hurst 0.717, autocorrelation 12.9 ms):", {k: round(v, 3) for k, v in rest.items()})
    print("raw p of the GEO-vs-WORD rows in 02_condition_comparisons.csv:", dict(zip(c.metric, c.p_raw.round(3))) if "p_raw" in c.columns else list(c.columns))


def selftest():
    rng = np.random.default_rng(4)
    subj = [f"{i:03d}" for i in range(15)]; rows = []
    trait = rng.normal(0, 0.08, 15)
    for i, s in enumerate(subj):
        for c, k in (("resting", 0.0), ("task_geo", 1.0), ("task_word", 1.0)):
            for r in range(6):
                rows.append(dict(subject=s, condition=c, region=f"ctx_lh_r{r}", n_voxels=int(rng.integers(1, 10)),
                                 dfa_alpha=0.89 + trait[i] + 0.15 * k + 0.02 * rng.normal(), hurst_H=0.72 + 0.5 * trait[i] + 0.04 * k + 0.01 * rng.normal(),
                                 cv=1 + 0.3 * rng.normal(), autocorr_decay=13 + 25 * k + 5 * rng.normal()))
    df = pd.DataFrame(rows)
    ev, co = run(df); report(ev, co)
    # exact checks of the formulas
    print("\nformula checks: exp(t^2/2) at t = 2.145 ->", round(max_bayes_factor(2.145), 2), "(expected 9.97) | r from t=2.145, df=14 ->",
          round(effect_size_r(2.145, 14), 3), "(expected 0.497) | F10_max at t=0 ->", max_bayes_factor(0.0))
    print("t-likelihood bound at t = 2.145, df = 14:", round(max_bayes_factor_t(2.145, 14), 2), "(larger than the normal bound because of the heavier tails)" if False else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--input", default="criticality_results_voxel_v7_lm_cortical/all_subjects_all_conditions_criticality.csv")
    ap.add_argument("--stats-dir", default="criticality_statistics_v2_PRIMARY_cortical")
    ap.add_argument("--out", default="stage12_geo_word_results")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str})
    print(f"read {a.input}: {df.subject.nunique()} subjects, {df.region.nunique()} regions, conditions {sorted(df.condition.unique())}")
    ev, co = run(df, a.out)
    report(ev, co)
    crosscheck(df, a.stats_dir)
    print(f"\nWrote {a.out}/geo_word_evidence.csv and {a.out}/between_condition_correlations.csv")


if __name__ == "__main__":
    main()
