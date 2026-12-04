#!/usr/bin/env python
# coding: utf-8
"""
stage11_source_vs_sensor_difference.py
======================================

Direct test of "source space detects the rest-to-task change more sensitively than the scalp".

The paper compares a significant effect in source space with a non-significant effect at the
scalp. The difference between a significant and a non-significant result is not itself a
significant difference, so this script tests the difference between the two effect sizes
directly.

For each persistence metric (DFA exponent, Hurst exponent, autocorrelation decay, MR index) and
each rest-to-task contrast it takes the whole-cortex population signal (source space) and the
whole electrode array (scalp) of the SAME participants, computes Hedges' g in each space (the
same function as in the paper's tables), and bootstraps the participants (the same resampled
participants in both spaces, 5000 resamples) to obtain a 95% interval and a two-sided bootstrap
p-value for

        diff = g_source - g_sensor        (negative = larger task effect in source space).

Inputs (written by stage 5 and stage 6):
    stage5_lobar_results/lobar_metrics_long.csv
    stage6_sensor_results/sensor_lobar_metrics_long.csv
Output:
    stage6_sensor_results/source_vs_sensor_difference.csv   (and a printed table)

Usage
-----
    python stage11_source_vs_sensor_difference.py
    python stage11_source_vs_sensor_difference.py --source stage5_lobar_results --sensor stage6_sensor_results
    python stage11_source_vs_sensor_difference.py selftest
"""

import argparse
import os.path as op
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import criticality_voxel_statistics_v2 as st
import stage5_lobar as s5

CORE = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]


def norm_subject(s):
    """'002', 'sub-002', 2 -> '2' (the two files may format participant IDs differently)"""
    d = re.sub(r"\D", "", str(s))
    return str(int(d)) if d else str(s)


def prep(df):
    df = df.copy()
    df["subject"] = df["subject"].map(norm_subject)
    return df


def resolve_region(df, label):
    regs = sorted(df.region.astype(str).unique())
    if s5.GLOBAL in regs:
        return s5.GLOBAL
    cands = [r for r in regs if re.search(r"all|whole|global|array|total", r, re.I)]
    if cands:
        print(f"  [{label}] region '{s5.GLOBAL}' not found; using '{cands[0]}' (regions in the file: {regs[:10]})")
        return cands[0]
    print(f"  [{label}] no whole-cortex / whole-array region found. Regions in the file: {regs[:20]}")
    return s5.GLOBAL


def diagnostics(src, sen):
    print("\n--- diagnostics (the table is empty) ---")
    for name, df in (("source", src), ("sensor", sen)):
        print(f"{name}: columns {list(df.columns)[:14]}")
        print(f"        conditions {sorted(df.condition.astype(str).unique())}")
        print(f"        regions {sorted(df.region.astype(str).unique())[:12]}")
        print(f"        subjects ({df.subject.nunique()}) {sorted(df.subject.astype(str).unique())[:8]}")
    print("Send this output if the table is still empty.")


def series(df, region, cond, metric):
    d = df[(df.region == region) & (df.condition == cond)].set_index("subject")[metric]
    return d[~d.index.duplicated()]


def g_of(a, b):
    return float(st.hedges_g_paired(pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))))


def difference_table(src, sen, n_boot=5000, seed=11, region=s5.GLOBAL, region_sen=None):
    region_sen = region_sen or region
    rng = np.random.default_rng(seed)
    rows = []
    for ca, cb, label in s5.PAIRS:
        if "Geo vs Word" in label or label.startswith("Geo"):
            continue                                  # only the two rest-to-task contrasts
        for m in CORE:
            if m not in src.columns or m not in sen.columns:
                continue
            a_src, b_src = series(src, region, ca, m), series(src, region, cb, m)
            a_sen, b_sen = series(sen, region_sen, ca, m), series(sen, region_sen, cb, m)
            subj = a_src.index
            for x in (b_src, a_sen, b_sen):
                subj = subj.intersection(x.index)
            subj = [s for s in subj if np.isfinite([a_src[s], b_src[s], a_sen[s], b_sen[s]]).all()]
            n = len(subj)
            if n < 5:
                continue
            A1, B1 = a_src[subj].values, b_src[subj].values
            A2, B2 = a_sen[subj].values, b_sen[subj].values
            g1, g2 = g_of(A1, B1), g_of(A2, B2)
            d = np.empty(n_boot)
            for k in range(n_boot):
                i = rng.integers(0, n, n)
                d[k] = g_of(A1[i], B1[i]) - g_of(A2[i], B2[i])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            p = 2 * min(np.mean(d >= 0), np.mean(d <= 0))
            rows.append(dict(pair=label, metric=m, n=n, g_source=g1, g_sensor=g2, diff=g1 - g2, diff_lo=lo, diff_hi=hi,
                             p_boot=min(1.0, p), ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def report(t):
    pd.set_option("display.width", 200)
    if t.empty:
        print("\nNo (metric, contrast) combination could be matched between the two files.")
        return
    print("\n=== difference between source-space and scalp effect sizes: g_source - g_sensor "
          "(negative = larger task effect in source space) ===")
    print(t[["pair", "metric", "n", "g_source", "g_sensor", "diff", "diff_lo", "diff_hi", "p_boot", "ci_excludes_zero"]].round(2).to_string(index=False))
    print("\nReading: 'ci_excludes_zero' = True means the source-space and scalp effect sizes differ reliably for that metric and contrast. "
          "If it is False for a metric, the statement that source space detects that metric 'more sensitively' than the scalp is not supported "
          "by a direct test, even when one effect is significant and the other is not.")


def selftest():
    rng = np.random.default_rng(5)
    subj = [f"{i:03d}" for i in range(15)]
    rows_s, rows_e = [], []
    for s in subj:
        base = rng.normal(0, 1)
        for c, k in (("resting", 0.0), ("task_geo", 1.0), ("task_word", 1.0)):
            # source: strong shift in every metric; scalp: strong in dfa_alpha only, absent in the others
            rows_s.append(dict(subject=s, condition=c, region=s5.GLOBAL, dfa_alpha=.9 + .15 * k + .1 * rng.normal(), hurst_H=.72 + .04 * k + .03 * rng.normal(),
                               autocorr_decay=13 + 25 * k + 8 * rng.normal(), mr_m=.9 + .03 * k + .02 * rng.normal()))
            rows_e.append(dict(subject=s, condition=c, region=s5.GLOBAL, dfa_alpha=.9 + .15 * k + .1 * rng.normal(), hurst_H=.72 + .0 * k + .03 * rng.normal(),
                               autocorr_decay=13 + 0 * k + 30 * rng.normal(), mr_m=.9 + .03 * k + .02 * rng.normal()))
    t = difference_table(pd.DataFrame(rows_s), pd.DataFrame(rows_e), n_boot=800)
    report(t)
    ok = t.set_index(["pair", "metric"])
    print("\nexpected: DFA and MR (same effect in both spaces) -> interval includes 0; Hurst and autocorrelation (effect only in source) -> excludes 0")
    print("DFA excludes 0:", bool(ok.loc[("Rest vs Geo", "dfa_alpha"), "ci_excludes_zero"]), "| Hurst excludes 0:", bool(ok.loc[("Rest vs Geo", "hurst_H"), "ci_excludes_zero"]))


def selftest_formats():
    """the sensor file uses 'sub-001' IDs and calls the whole array 'all-sensors'"""
    rng = np.random.default_rng(2)
    rs, re_ = [], []
    for i in range(1, 16):
        for c, k in (("resting", 0.0), ("task_geo", 1.0), ("task_word", 1.0)):
            rs.append(dict(subject=f"{i:03d}", condition=c, region=s5.GLOBAL, dfa_alpha=.9 + .15 * k + .1 * rng.normal(), hurst_H=.72 + .04 * k + .03 * rng.normal(),
                           autocorr_decay=13 + 25 * k + 8 * rng.normal(), mr_m=.9 + .03 * k + .02 * rng.normal()))
            re_.append(dict(subject=f"sub-{i:03d}", condition=c, region="all-sensors", dfa_alpha=.9 + .15 * k + .1 * rng.normal(), hurst_H=.72 + .0 * k + .03 * rng.normal(),
                            autocorr_decay=13 + 30 * rng.normal(), mr_m=.9 + .03 * k + .02 * rng.normal()))
    src, sen = prep(pd.DataFrame(rs)), prep(pd.DataFrame(re_))
    t = difference_table(src, sen, n_boot=300, region=resolve_region(src, "source"), region_sen=resolve_region(sen, "sensor"))
    print("rows matched with different subject/region formats:", len(t), "(expected 8)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--source", default="stage5_lobar_results")
    ap.add_argument("--sensor", default="stage6_sensor_results")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
        selftest_formats()
        return
    src = prep(pd.read_csv(op.join(a.source, "lobar_metrics_long.csv"), dtype={"subject": str}))
    sen = prep(pd.read_csv(op.join(a.sensor, "sensor_lobar_metrics_long.csv"), dtype={"subject": str}))
    r_src, r_sen = resolve_region(src, "source"), resolve_region(sen, "sensor")
    t = difference_table(src, sen, a.n_boot, region=r_src, region_sen=r_sen)
    if t.empty:
        report(t)
        diagnostics(src, sen)
        sys.exit(1)
    t.to_csv(op.join(a.sensor, "source_vs_sensor_difference.csv"), index=False)
    report(t)
    print(f"\nWrote {a.sensor}/source_vs_sensor_difference.csv")


if __name__ == "__main__":
    main()
