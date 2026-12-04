#!/usr/bin/env python3
"""
Criticality Results — Statistical Analysis
==========================================
Input : CSV produced by run_criticality_all_subjects()
        columns: region, n_voxels, n_timepoints, sigma, dfa_alpha,
                 spectral_beta, hurst_H, av_n, av_size_alpha, av_size_ks,
                 av_dur_alpha, av_dur_mean, eig_largest, eig_ratio,
                 eig_n_signal, eig_participation_ratio, susceptibility,
                 cv, autocorr_decay, criticality_index, subject, condition

Outputs (all written to OUTPUT_DIR):
  01_descriptive_stats.csv       — mean/std/median/IQR per condition x metric
  02_condition_comparisons.csv   — paired tests, effect sizes + 95% CIs, FDR p
  03_per_region_modulation.csv   — per-region shifts (+ 95% CIs), BH-FDR
  03b_per_region_modulation_maxstat.csv
                                  — v2: same per-region shifts, but with a
                                    max-statistic sign-flip permutation test
                                    instead of BH-FDR. BH-FDR assumes the
                                    per-region tests are (near-)independent;
                                    neighbouring source voxels/regions are
                                    NOT independent because of sLORETA point
                                    spread (Reviewer 2, point 6), so this is
                                    the number to report as the primary
                                    multiplicity-corrected result, with
                                    03_per_region_modulation.csv kept as a
                                    sensitivity comparison.
  04_metric_correlations.csv     — Spearman r between metrics (pooled)
  05_subject_summary.csv         — per-subject mean per condition
  figures/                       — boxplots, volcano plots (with CI whiskers), heatmaps

Usage
-----
  python criticality_statistics.py
  python criticality_statistics.py --input results.csv
  python criticality_statistics.py --min-voxels 3
  python criticality_statistics.py --n-boot 10000

Notes on confidence intervals
------------------------------
Point estimates of effect size (Hedges' g) and mean paired differences are
reported alongside 95% bootstrap percentile confidence intervals. With
small N (e.g., N=15 subjects), a bare point estimate + p-value can make an
effect size look more precise than it is; the CI communicates the actual
sampling uncertainty. CIs are computed via case (subject-level) resampling
with replacement, BOOT_N_RESAMPLES iterations, using a fixed random seed
for reproducibility.
"""

import argparse
import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import (
    ttest_rel, wilcoxon, spearmanr, shapiro, mannwhitneyu
)

warnings.filterwarnings("ignore")

# ==============================================================
# CONFIG
# ==============================================================

DEFAULT_INPUT   = "criticality_results_voxel_v7/all_subjects_all_conditions_criticality.csv"
OUTPUT_DIR      = "criticality_statistics_v2"
MIN_VOXELS      = 0          # min voxels per region; 0 = keep every region (recommended when
                              # visualising all regions on a brain atlas, since small
                              # subcortical structures may genuinely have only 1-2 voxels)
ALPHA           = 0.05       # nominal significance threshold
FDR_METHOD      = "fdr_bh"   # Benjamini-Hochberg FDR correction

# --- Bootstrap CI config -----------------------------------------------
BOOT_N_RESAMPLES = 5000      # bootstrap resamples for CIs
BOOT_CI_LEVEL    = 0.95      # confidence level
BOOT_SEED        = 12345     # fixed seed for reproducibility

# Regions to exclude from cortical analyses (non-cortical / confound)
EXCLUDE_REGIONS = {
    "Unknown", "CSF",
    "Left_Lateral_Ventricle", "Right_Lateral_Ventricle",
    "Left_Inf_Lat_Vent",      "Right_Inf_Lat_Vent",
    "3rd_Ventricle",          "4th_Ventricle",
    "Left_choroid_plexus",    "Right_choroid_plexus",
    "CC_Anterior",    "CC_Posterior",
    "CC_Mid_Anterior","CC_Mid_Posterior",
    "Optic_Chiasm",
    "label_1035",     "label_2035",   # unlabelled parcels
}

# Metrics to analyse and their human-readable labels + critical reference
METRICS = {
    "sigma":             ("Branching ratio sigma",     1.0),
    "dfa_alpha":         ("DFA exponent alpha",        1.0),
    "spectral_beta":     ("Spectral exponent beta",    1.0),
    "hurst_H":           ("Hurst exponent H",          None),
    "av_size_alpha":     ("Avalanche size alpha",      1.5),
    "av_dur_alpha":      ("Avalanche duration alpha",  None),
    "av_dur_mean":       ("Mean avalanche duration",   None),
    "eig_largest":       ("Largest eigenvalue l1",     None),
    "eig_n_signal":      ("Signal eigenvalues (RMT)",  None),
    "susceptibility":    ("Susceptibility var(A(t))",  None),
    "cv":                ("Coefficient of variation",  None),
    "autocorr_decay":    ("Autocorr. decay (ms)",      None),
    "criticality_index": ("Criticality index",         None),
}

CONDITION_PAIRS = [
    ("resting",  "task_geo",  "Rest vs Geo task"),
    ("resting",  "task_word", "Rest vs Word task"),
    ("task_geo", "task_word", "Geo task vs Word task"),
]


# ==============================================================
# HELPERS
# ==============================================================

def fdr_bh(pvals):
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    adjusted = pvals * n / ranks
    for i in range(n - 2, -1, -1):
        adjusted[order[i]] = min(adjusted[order[i]], adjusted[order[i + 1]])
    return np.clip(adjusted, 0, 1)


def cohens_d_paired(a, b):
    """Cohen's d for paired samples."""
    diff = np.asarray(a) - np.asarray(b)
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def hedges_g_paired(a, b):
    """Hedges' g (bias-corrected Cohen's d) for paired samples."""
    n   = len(a)
    d   = cohens_d_paired(a, b)
    cf  = 1 - 3 / (4 * (n - 1) - 1)   # correction factor
    return d * cf


def interpret_d(d):
    ad = abs(d)
    if ad < 0.2:  return "negligible"
    if ad < 0.5:  return "small"
    if ad < 0.8:  return "medium"
    return "large"


def normality_ok(x, alpha=0.05):
    """True if Shapiro-Wilk does not reject normality."""
    if len(x) < 3:
        return False
    _, p = shapiro(x)
    return p > alpha


def paired_test(a, b):
    """
    Auto-select paired t-test or Wilcoxon signed-rank based on normality
    of differences.  Returns (statistic, p_value, test_name).
    """
    diff = np.asarray(a, float) - np.asarray(b, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 3:
        return np.nan, np.nan, "insufficient_data"
    if normality_ok(diff):
        stat, p = ttest_rel(a, b)
        return float(stat), float(p), "paired_t"
    else:
        try:
            stat, p = wilcoxon(diff)
            return float(stat), float(p), "wilcoxon"
        except Exception:
            return np.nan, np.nan, "wilcoxon_failed"


def bootstrap_paired_ci(a, b, n_resamples=None,
                         ci_level=BOOT_CI_LEVEL, seed=BOOT_SEED):
    """
    Case-resampling (subject-level) bootstrap 95% CI for the paired mean
    difference (b - a) and for Hedges' g, computed jointly on the same
    resamples so the two intervals are consistent with one another.

    Parameters
    ----------
    a, b : 1-D arrays, paired, same length, no NaNs (caller must clean)
    n_resamples : number of bootstrap iterations (defaults to module-level
                  BOOT_N_RESAMPLES, read at call time so --n-boot works)
    ci_level    : confidence level (e.g. 0.95)
    seed        : RNG seed for reproducibility

    Returns
    -------
    dict with keys:
      delta_ci_lo, delta_ci_hi   -- percentile CI for mean(b) - mean(a)
      g_ci_lo, g_ci_hi           -- percentile CI for Hedges' g
      n_valid_resamples          -- number of resamples that yielded a
                                     finite g (degenerate resamples with
                                     zero variance are skipped)
    """
    if n_resamples is None:
        n_resamples = BOOT_N_RESAMPLES

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)

    if n < 3:
        return {"delta_ci_lo": np.nan, "delta_ci_hi": np.nan,
                "g_ci_lo": np.nan, "g_ci_hi": np.nan,
                "n_valid_resamples": 0}

    rng = np.random.default_rng(seed)
    idx_matrix = rng.integers(0, n, size=(n_resamples, n))

    deltas = np.empty(n_resamples)
    gs     = np.full(n_resamples, np.nan)

    for i in range(n_resamples):
        idx = idx_matrix[i]
        ar, br = a[idx], b[idx]
        # mean_delta convention: b - a (positive = higher in b)
        deltas[i] = br.mean() - ar.mean()
        # Hedges' g convention MUST match hedges_g_paired(a, b), which is
        # built on cohens_d_paired(a, b) = mean(a - b) / std(a - b).
        # Using (b - a) here (the mirror image) would produce a bootstrap
        # distribution with the opposite sign of the point estimate, so the
        # "95% CI" would not even contain the point estimate it's attached
        # to. Keep this as (a - b) to stay consistent.
        diff = ar - br
        sd = diff.std(ddof=1) if n > 1 else 0.0
        if sd > 1e-12:
            d = diff.mean() / sd
            cf = 1 - 3 / (4 * (n - 1) - 1) if n > 2 else 1.0
            gs[i] = d * cf

    lo_pct = (1 - ci_level) / 2 * 100
    hi_pct = (1 + ci_level) / 2 * 100

    delta_lo, delta_hi = np.percentile(deltas, [lo_pct, hi_pct])

    valid_g = gs[np.isfinite(gs)]
    if len(valid_g) >= max(50, 0.1 * n_resamples):
        g_lo, g_hi = np.percentile(valid_g, [lo_pct, hi_pct])
    else:
        g_lo, g_hi = np.nan, np.nan

    return {
        "delta_ci_lo": float(delta_lo),
        "delta_ci_hi": float(delta_hi),
        "g_ci_lo":     float(g_lo) if np.isfinite(g_lo) else np.nan,
        "g_ci_hi":     float(g_hi) if np.isfinite(g_hi) else np.nan,
        "n_valid_resamples": int(len(valid_g)),
    }


# ==============================================================
# LOADING & PREPROCESSING
# ==============================================================

def load_and_clean(path, min_voxels=MIN_VOXELS, exclude_nonbrain=True):
    """
    Load the combined CSV, apply filters, return cleaned DataFrame.

    Filters applied
    ---------------
    - n_voxels >= min_voxels
      Default MIN_VOXELS=0 keeps every region, including 1- or 2-voxel
      subcortical structures. This matters for whole-brain atlas
      visualisations: a small structure like the amygdala or accumbens may
      genuinely only occupy 1-2 voxels at a 10mm grid spacing, and dropping
      it removes the region from the map entirely rather than just
      "cleaning noise". If you do set min_voxels > 0 for metrics that need
      multiple voxels to be meaningful (e.g. eigenspectrum-based metrics),
      that filtering happens per-analysis rather than at load time.
    - region not in EXCLUDE_REGIONS (only applied if exclude_nonbrain=True)
      This drops non-tissue regions (ventricles, CSF, corpus callosum,
      unlabeled parcels) that aren't meaningful "brain regions" for an
      atlas plot. Set exclude_nonbrain=False to keep literally everything,
      e.g. to render them as a distinct "excluded/non-tissue" category on
      the atlas rather than silently dropping them.
    """
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    print(f"  Subjects : {sorted(df['subject'].unique())}")
    print(f"  Conditions: {sorted(df['condition'].unique())}")
    print(f"  Regions  : {df['region'].nunique()} unique")

    before = len(df)
    df = df[df["n_voxels"] >= min_voxels]
    if exclude_nonbrain:
        df = df[~df["region"].isin(EXCLUDE_REGIONS)]
    print(f"  After filters: {len(df)} rows ({before - len(df)} removed)"
          f"  [min_voxels={min_voxels}, exclude_nonbrain={exclude_nonbrain}]")

    for col in METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ==============================================================
# 1. DESCRIPTIVE STATISTICS
# ==============================================================

def descriptive_stats(df):
    """
    For each condition x metric: compute mean, std, median, IQR, n_subjects,
    and a 95% CI on the mean (t-distribution based, appropriate for small N).
    """
    rows = []
    conditions = sorted(df["condition"].unique())

    for condition in conditions:
        cdf = df[df["condition"] == condition]
        for metric, (label, crit) in METRICS.items():
            if metric not in cdf.columns:
                continue
            subj_means = (cdf.groupby("subject")
                          .apply(lambda g: np.average(
                              g[metric].dropna(),
                              weights=g.loc[g[metric].notna(), "n_voxels"]))
                          .dropna())
            n = len(subj_means)
            if n == 0:
                continue
            vals = subj_means.values
            q25, q75 = np.percentile(vals, [25, 75])
            mean = float(np.mean(vals))
            sem  = float(stats.sem(vals))
            if n > 1 and sem > 0:
                tcrit = stats.t.ppf(0.975, df=n - 1)
                ci_lo, ci_hi = mean - tcrit * sem, mean + tcrit * sem
            else:
                ci_lo, ci_hi = np.nan, np.nan
            rows.append({
                "condition":       condition,
                "metric":          metric,
                "label":           label,
                "critical_value":  crit,
                "n_subjects":      n,
                "mean":            mean,
                "std":             float(np.std(vals, ddof=1)),
                "sem":             sem,
                "mean_ci_lo":      float(ci_lo),
                "mean_ci_hi":      float(ci_hi),
                "median":          float(np.median(vals)),
                "IQR_25":          float(q25),
                "IQR_75":          float(q75),
                "min":             float(vals.min()),
                "max":             float(vals.max()),
            })

    return pd.DataFrame(rows)


# ==============================================================
# 2. CONDITION PAIRWISE COMPARISONS
# ==============================================================

def _subject_means(df, metric, condition, weighted):
    """Per-subject mean of `metric` in `condition`.
    weighted=False: plain mean across regions (each region counts once).
    weighted=True : voxel-count-weighted mean (each source counts once), the
                    estimator used for the descriptive table and for the
                    paper's tables. The two can differ materially (see the
                    note in criticality_equivalence.subject_means): choose one
                    and use it for descriptives, tests and equivalence alike."""
    d = df[df["condition"] == condition]
    if not weighted:
        return d.groupby("subject")[metric].mean()
    def wm(g):
        v = g[metric].values.astype(float); w = g["n_voxels"].values.astype(float)
        ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
        return np.average(v[ok], weights=w[ok]) if ok.any() else np.nan
    return d.groupby("subject").apply(wm)


def condition_comparisons(df, weighted=False):
    """
    For each (condA, condB) pair x metric:
      - compute per-subject mean for each condition
      - run paired test on matched subjects
      - compute Cohen's d / Hedges' g
      - compute 95% bootstrap CIs for mean_delta and Hedges' g
      - return raw and FDR-corrected p-values
    """
    all_rows = []

    for cond_a, cond_b, pair_label in CONDITION_PAIRS:
        for metric, (label, crit) in METRICS.items():
            if metric not in df.columns:
                continue

            a_means = _subject_means(df, metric, cond_a, weighted)
            b_means = _subject_means(df, metric, cond_b, weighted)
            shared  = a_means.index.intersection(b_means.index)

            if len(shared) < 3:
                continue

            a_vals = a_means.loc[shared].values.astype(float)
            b_vals = b_means.loc[shared].values.astype(float)
            valid  = np.isfinite(a_vals) & np.isfinite(b_vals)
            a_vals, b_vals = a_vals[valid], b_vals[valid]

            if len(a_vals) < 3:
                continue

            stat, p, test_name = paired_test(a_vals, b_vals)
            d  = cohens_d_paired(a_vals, b_vals)
            g  = hedges_g_paired(a_vals, b_vals)
            delta = b_vals.mean() - a_vals.mean()

            ci = bootstrap_paired_ci(a_vals, b_vals)

            all_rows.append({
                "pair":           pair_label,
                "cond_a":         cond_a,
                "cond_b":         cond_b,
                "metric":         metric,
                "label":          label,
                "n_subjects":     len(a_vals),
                "mean_a":         float(a_vals.mean()),
                "std_a":          float(a_vals.std(ddof=1)),
                "mean_b":         float(b_vals.mean()),
                "std_b":          float(b_vals.std(ddof=1)),
                "mean_delta":     float(delta),
                "delta_ci_lo":    ci["delta_ci_lo"],
                "delta_ci_hi":    ci["delta_ci_hi"],
                "pct_change":     float(delta / (abs(a_vals.mean()) + 1e-12) * 100),
                "test":           test_name,
                "statistic":      stat,
                "p_raw":          p,
                "cohens_d":       float(d),
                "hedges_g":       float(g),
                "g_ci_lo":        ci["g_ci_lo"],
                "g_ci_hi":        ci["g_ci_hi"],
                "effect_size_interp": interpret_d(g),
            })

    result = pd.DataFrame(all_rows)
    if result.empty:
        return result

    result["p_fdr"] = np.nan
    for pair_label in result["pair"].unique():
        mask = result["pair"] == pair_label
        praw = result.loc[mask, "p_raw"].values.astype(float)
        ok   = np.isfinite(praw)
        padj = np.full(len(praw), np.nan)
        if ok.sum() > 0:
            padj[ok] = fdr_bh(praw[ok])
        result.loc[mask, "p_fdr"] = padj

    result["significant_raw"] = result["p_raw"] < ALPHA
    result["significant_fdr"] = result["p_fdr"] < ALPHA

    return result.sort_values(["pair", "p_raw"])


# ==============================================================
# 3. PER-REGION MODULATION
# ==============================================================

def per_region_modulation(df, focus_metric="dfa_alpha",
                           cond_a="resting", cond_b="task_geo"):
    """
    For every region x (cond_a, cond_b): test whether the metric differs
    across subjects using a paired t-test or Wilcoxon signed-rank, and
    compute 95% bootstrap CIs on the mean difference and Hedges' g.

    Requires the same region to be present in both conditions for each subject.
    Returns a DataFrame sorted by effect size.
    """
    rows = []
    regions = df["region"].unique()

    for region in regions:
        rdf = df[df["region"] == region]
        a_m = rdf[rdf["condition"] == cond_a].set_index("subject")[focus_metric]
        b_m = rdf[rdf["condition"] == cond_b].set_index("subject")[focus_metric]
        shared = a_m.index.intersection(b_m.index)

        if len(shared) < 3:
            continue

        a_vals = a_m.loc[shared].values.astype(float)
        b_vals = b_m.loc[shared].values.astype(float)
        valid  = np.isfinite(a_vals) & np.isfinite(b_vals)
        if valid.sum() < 3:
            continue

        a_vals, b_vals = a_vals[valid], b_vals[valid]
        stat, p, test  = paired_test(a_vals, b_vals)
        g = hedges_g_paired(a_vals, b_vals)
        ci = bootstrap_paired_ci(a_vals, b_vals)

        n_vox = int(df[df["region"] == region]["n_voxels"].mode().iloc[0])

        rows.append({
            "region":       region,
            "n_voxels":     n_vox,
            "n_subjects":   len(a_vals),
            "mean_a":       float(a_vals.mean()),
            "mean_b":       float(b_vals.mean()),
            "mean_delta":   float(b_vals.mean() - a_vals.mean()),
            "delta_ci_lo":  ci["delta_ci_lo"],
            "delta_ci_hi":  ci["delta_ci_hi"],
            "test":         test,
            "statistic":    stat,
            "p_raw":        p,
            "hedges_g":     float(g),
            "g_ci_lo":      ci["g_ci_lo"],
            "g_ci_hi":      ci["g_ci_hi"],
            "effect_size_interp": interpret_d(g),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    praw = result["p_raw"].values.astype(float)
    ok   = np.isfinite(praw)
    padj = np.full(len(praw), np.nan)
    if ok.sum() > 0:
        padj[ok] = fdr_bh(praw[ok])
    result["p_fdr"] = padj
    result["significant_raw"] = result["p_raw"] < ALPHA
    result["significant_fdr"] = result["p_fdr"] < ALPHA

    return result.sort_values("hedges_g", key=abs, ascending=False)


# ==============================================================
# 3b. SPATIALLY-ROBUST MULTIPLE COMPARISONS: MAX-STATISTIC SIGN-FLIP
#     PERMUTATION TEST
# ==============================================================
#
# Responds to Reviewer 2, point 6:
#   "The manuscript reports significant rest-to-task modulation of DFA in
#   55 of 56 tested regions and interprets this as evidence for a spatially
#   global state transition. However, neighboring source voxels and
#   anatomical regions are not statistically independent because of source
#   leakage and the spatial smoothness inherent to EEG inverse solutions."
#
# `per_region_modulation` above (§3) FDR-corrects the 56 per-region
# p-values with Benjamini-Hochberg, which assumes the tests are independent
# (or at least positively-regression-dependent in a specific technical
# sense) — it does NOT know that regions 10mm apart share most of their
# activity because of sLORETA point-spread. Because BH-FDR does not use
# the actual covariance between regions, it can under-correct here.
#
# Fix: Nichols & Holmes (2002)-style max-statistic sign-flip permutation.
# For a paired design this is valid because, under the null of "no
# condition effect", the sign of each SUBJECT's (cond_b - cond_a)
# difference is exchangeable. Critically, the SAME random sign flip is
# applied to a subject's difference in EVERY region simultaneously on a
# given permutation draw — so the empirical inter-region correlation
# structure (including the leakage-driven correlation the reviewer is
# pointing at) is preserved exactly in the null distribution, and the
# max-|t|-across-regions null this produces gives family-wise-error-rate
# (not merely false-discovery-rate) control that already accounts for
# however correlated the regions actually are — no explicit spatial
# adjacency matrix is needed, because the permutation reuses the real
# data's own dependence structure instead of assuming one.


def per_region_maxstat_permutation(df, focus_metric="dfa_alpha",
                                    cond_a="resting", cond_b="task_geo",
                                    n_perm=5000, seed=BOOT_SEED,
                                    alpha=ALPHA):
    """
    Spatially-robust alternative/companion to per_region_modulation's
    BH-FDR: a max-statistic sign-flip permutation test across regions.

    Returns a DataFrame with one row per region:
      t_obs           : observed paired t-statistic (cond_b - cond_a)
      p_maxstat        : FWER-corrected p-value from the max-|t| null
      significant_maxstat : p_maxstat < alpha
      p_uncorrected    : the region's own uncorrected permutation p-value
                          (fraction of |t_perm| for THIS region >= |t_obs|;
                          reported for comparison, not for inference)
    """
    # Build a subjects x regions matrix of paired differences. Only
    # subjects with the metric present in BOTH conditions for BOTH the
    # region contribute; only regions with data are included.
    a = df[df["condition"] == cond_a][["subject", "region", focus_metric]]
    b = df[df["condition"] == cond_b][["subject", "region", focus_metric]]
    wide_a = a.pivot_table(index="subject", columns="region", values=focus_metric)
    wide_b = b.pivot_table(index="subject", columns="region", values=focus_metric)

    shared_subjects = wide_a.index.intersection(wide_b.index)
    shared_regions  = wide_a.columns.intersection(wide_b.columns)
    wide_a = wide_a.loc[shared_subjects, shared_regions]
    wide_b = wide_b.loc[shared_subjects, shared_regions]

    # keep only regions with at least 3 subjects having BOTH values finite
    diff = (wide_b - wide_a)
    valid_mask = diff.notna()
    n_valid_per_region = valid_mask.sum(axis=0)
    keep_regions = n_valid_per_region[n_valid_per_region >= 3].index
    diff = diff[keep_regions]
    n_subj, n_reg = diff.shape
    if n_reg == 0 or n_subj < 3:
        return pd.DataFrame()

    # Impute remaining scattered NaNs (subject missing in just a few
    # regions) with that region's own mean difference, so every subject
    # contributes a full row to the joint sign-flip (a listwise-complete
    # subset would waste most of the sample given 56 regions).
    diff_filled = diff.apply(lambda col: col.fillna(col.mean()), axis=0)
    X = diff_filled.values.astype(float)   # (n_subj, n_reg)

    def paired_t_stats(mat):
        # mat: (n_subj, n_reg) signed differences -> per-region t-stat
        mean = mat.mean(axis=0)
        sd   = mat.std(axis=0, ddof=1)
        se   = sd / np.sqrt(mat.shape[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(se > 1e-12, mean / se, 0.0)
        return t

    t_obs = paired_t_stats(X)

    rng = np.random.default_rng(seed)
    max_abs_t_null = np.empty(n_perm)
    # store per-region null |t| distributions only if small enough;
    # otherwise just accumulate the count exceeding |t_obs| on the fly
    exceed_count = np.zeros(n_reg)

    for p in range(n_perm):
        flips = rng.choice([-1.0, 1.0], size=(n_subj, 1))   # one flip per subject, applied to ALL regions
        X_perm = X * flips
        t_perm = paired_t_stats(X_perm)
        abs_t_perm = np.abs(t_perm)
        max_abs_t_null[p] = abs_t_perm.max()
        exceed_count += (abs_t_perm >= np.abs(t_obs))

    p_uncorrected = exceed_count / n_perm
    p_maxstat = np.array([
        float(np.mean(max_abs_t_null >= abs(t))) for t in t_obs
    ])

    result = pd.DataFrame({
        "region":       keep_regions,
        "metric":       focus_metric,
        "n_subjects":   n_subj,
        "t_obs":        t_obs,
        "p_uncorrected": p_uncorrected,
        "p_maxstat":    p_maxstat,
        "significant_maxstat": p_maxstat < alpha,
    })
    return result.sort_values("t_obs", key=np.abs, ascending=False)


def compare_fdr_vs_maxstat(bh_result, maxstat_result):
    """
    Small helper for the rebuttal: reports how many regions are
    "significant" under BH-FDR (per_region_modulation) vs. under the
    spatially-robust max-stat permutation test (per_region_maxstat_permutation)
    for the same (metric, cond_a, cond_b). A large drop from BH-FDR's count
    to max-stat's count is direct quantitative evidence that the naive
    per-region multiplicity correction was too liberal given how correlated
    the regions actually are (Reviewer 2, point 6).
    """
    n_bh = int(bh_result["significant_fdr"].sum()) if "significant_fdr" in bh_result else np.nan
    n_ms = int(maxstat_result["significant_maxstat"].sum()) if "significant_maxstat" in maxstat_result else np.nan
    n_total = len(maxstat_result)
    return {
        "n_regions_tested": n_total,
        "n_significant_bh_fdr": n_bh,
        "n_significant_maxstat": n_ms,
    }


# ==============================================================
# 4. METRIC CORRELATIONS
# ==============================================================

def metric_correlations(df):
    """
    Spearman correlations between all pairs of metrics (pooled across subjects,
    regions, and conditions -- use with care; also compute per-condition).
    """
    metric_cols = [m for m in METRICS if m in df.columns]
    rows = []

    for condition in ["all"] + sorted(df["condition"].unique()):
        sub = df if condition == "all" else df[df["condition"] == condition]
        data = sub[metric_cols].dropna(how="all")

        for m1, m2 in combinations(metric_cols, 2):
            valid = data[[m1, m2]].dropna()
            if len(valid) < 10:
                continue
            r, p = spearmanr(valid[m1], valid[m2])
            rows.append({
                "condition": condition,
                "metric_a":  m1,
                "label_a":   METRICS[m1][0],
                "metric_b":  m2,
                "label_b":   METRICS[m2][0],
                "spearman_r": float(r),
                "p_value":    float(p),
                "n":          len(valid),
                "significant": p < ALPHA,
            })

    return pd.DataFrame(rows).sort_values("spearman_r", key=abs, ascending=False)


# ==============================================================
# 5. PER-SUBJECT SUMMARY
# ==============================================================

def per_subject_summary(df):
    """Mean of each metric per subject x condition (across all regions)."""
    metric_cols = [m for m in METRICS if m in df.columns]
    def _weighted_mean(g):
        result = {}
        for col in metric_cols:
            valid = g[[col, "n_voxels"]].dropna(subset=[col])
            if valid.empty:
                result[col] = np.nan
            else:
                result[col] = np.average(valid[col], weights=valid["n_voxels"])
        return pd.Series(result)

    return (df.groupby(["subject", "condition"])
            .apply(_weighted_mean)
            .round(4)
            .reset_index())


# ==============================================================
# VISUALISATION
# ==============================================================

CONDITION_COLORS = {
    "resting":   "#4878CF",
    "task_geo":  "#D65F5F",
    "task_word": "#6ACC65",
}
CONDITION_ORDER = ["resting", "task_geo", "task_word"]
CONDITION_LABELS = {
    "resting":   "Rest",
    "task_geo":  "Geo task",
    "task_word": "Word task",
}


def _ax_boxplot(ax, subj_vals_by_cond, metric, label, crit):
    """Draw paired boxplots with individual subject lines for one metric."""
    conds = [c for c in CONDITION_ORDER if c in subj_vals_by_cond]
    data  = [subj_vals_by_cond[c] for c in conds]
    cols  = [CONDITION_COLORS[c] for c in conds]
    xlabs = [CONDITION_LABELS[c] for c in conds]

    bp = ax.boxplot(data, patch_artist=True, widths=0.45,
                    medianprops=dict(color="black", lw=2))
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col); patch.set_alpha(0.65)

    if len(conds) == 2:
        shared = set(subj_vals_by_cond[conds[0]].index).intersection(
                     subj_vals_by_cond[conds[1]].index)
        for sid in shared:
            ax.plot([1, 2],
                    [subj_vals_by_cond[conds[0]][sid],
                     subj_vals_by_cond[conds[1]][sid]],
                    color="grey", alpha=0.3, lw=0.8, zorder=1)
    elif len(conds) == 3:
        shared = (set(subj_vals_by_cond[conds[0]].index)
                  .intersection(subj_vals_by_cond[conds[1]].index)
                  .intersection(subj_vals_by_cond[conds[2]].index))
        for sid in shared:
            ax.plot([1, 2, 3],
                    [subj_vals_by_cond[c][sid] for c in conds],
                    color="grey", alpha=0.3, lw=0.8, zorder=1)

    if crit is not None:
        ax.axhline(crit, color="black", ls="--", lw=1.2, alpha=0.6,
                   label=f"critical={crit}")
        ax.legend(fontsize=7)

    ax.set_xticks(range(1, len(conds) + 1))
    ax.set_xticklabels(xlabs, fontsize=9)
    ax.set_title(label, fontsize=10)
    ax.grid(axis="y", alpha=0.3)


def plot_metric_boxplots(df, out_dir):
    """One figure per metric: boxplots across conditions, per-subject lines."""
    os.makedirs(out_dir, exist_ok=True)
    conds_present = [c for c in CONDITION_ORDER if c in df["condition"].unique()]
    metric_cols   = [m for m in METRICS if m in df.columns]

    ncols = 4
    nrows = int(np.ceil(len(metric_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4.5, nrows * 4),
                             constrained_layout=True)
    fig.suptitle("Criticality metrics across conditions\n"
                 "(subjects as individual lines, boxes = population)",
                 fontsize=13)

    for idx, metric in enumerate(metric_cols):
        ax = axes.flat[idx]
        label, crit = METRICS[metric]
        subj_vals   = {}
        for cond in conds_present:
            subj_vals[cond] = (df[df["condition"] == cond]
                               .groupby("subject")[metric].mean()
                               .dropna())
        _ax_boxplot(ax, subj_vals, metric, label, crit)

    for idx in range(len(metric_cols), len(axes.flat)):
        axes.flat[idx].set_visible(False)

    path = os.path.join(out_dir, "metric_boxplots.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_volcano(comp_df, pair_label, out_dir):
    """
    Volcano plot: effect size (Hedges' g) vs -log10(p_fdr), with horizontal
    whiskers showing the 95% bootstrap CI on g for each point.
    """
    os.makedirs(out_dir, exist_ok=True)
    sub = comp_df[comp_df["pair"] == pair_label].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    sub["neg_log10_p"] = -np.log10(sub["p_fdr"].clip(lower=1e-10))

    colors = sub["hedges_g"].apply(
        lambda g: "#D65F5F" if g > 0 else "#4878CF")

    has_ci = sub["g_ci_lo"].notna() & sub["g_ci_hi"].notna()
    if has_ci.any():
        ci_sub = sub[has_ci]
        xerr = np.vstack([
            (ci_sub["hedges_g"] - ci_sub["g_ci_lo"]).values,
            (ci_sub["g_ci_hi"] - ci_sub["hedges_g"]).values,
        ])
        ax.errorbar(ci_sub["hedges_g"], ci_sub["neg_log10_p"],
                    xerr=np.clip(xerr, 0, None),
                    fmt="none", ecolor="grey", elinewidth=1.0,
                    capsize=3, alpha=0.6, zorder=1)

    ax.scatter(sub["hedges_g"], sub["neg_log10_p"],
               c=colors, s=70, alpha=0.9, edgecolors="white", lw=0.4,
               zorder=2)

    sig_line = -np.log10(ALPHA)
    ax.axhline(sig_line, color="grey", ls="--", lw=1.2, alpha=0.7,
               label=f"p_fdr = {ALPHA}")
    ax.axvline(0, color="black", lw=0.8, alpha=0.5)

    sig_sub = sub[sub["significant_fdr"]]
    for _, row in sig_sub.iterrows():
        ax.annotate(METRICS.get(row["metric"], (row["metric"],))[0],
                    (row["hedges_g"], row["neg_log10_p"]),
                    fontsize=7, ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points")

    ax.set_xlabel("Hedges' g  (positive = higher in cond B)  [whiskers = 95% bootstrap CI]",
                  fontsize=10)
    ax.set_ylabel("-log10(p_fdr)", fontsize=11)
    ax.set_title(f"Volcano plot -- {pair_label}", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    safe = pair_label.replace(" ", "_").replace("/", "-")
    path = os.path.join(out_dir, f"volcano_{safe}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_correlation_heatmap(corr_df, out_dir, condition="all"):
    """Spearman correlation matrix heatmap for a given condition."""
    os.makedirs(out_dir, exist_ok=True)
    sub = corr_df[corr_df["condition"] == condition].copy()
    if sub.empty:
        return

    metric_cols = list(METRICS.keys())
    labels      = [METRICS[m][0] for m in metric_cols]
    n           = len(metric_cols)
    mat         = np.full((n, n), np.nan)

    for _, row in sub.iterrows():
        try:
            i = metric_cols.index(row["metric_a"])
            j = metric_cols.index(row["metric_b"])
            mat[i, j] = row["spearman_r"]
            mat[j, i] = row["spearman_r"]
        except ValueError:
            pass

    np.fill_diagonal(mat, 1.0)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="Spearman r")

    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(f"Metric correlations -- condition: {condition}", fontsize=11)

    for i in range(n):
        for j in range(n):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        fontsize=6, color="black" if abs(mat[i,j]) < 0.7 else "white")

    plt.tight_layout()
    path = os.path.join(out_dir, f"correlation_heatmap_{condition}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_region_modulation_bar(region_df, metric_label, pair_label, out_dir,
                                top_n=30):
    """
    Horizontal bar chart of per-region Hedges' g, colour-coded by
    significance, with error bars showing the 95% bootstrap CI on g.
    """
    os.makedirs(out_dir, exist_ok=True)
    if region_df.empty:
        return

    sub = region_df.nlargest(top_n, "hedges_g", keep="all").copy()
    neg = region_df.nsmallest(top_n, "hedges_g", keep="all").copy()
    sub = pd.concat([sub, neg]).drop_duplicates("region")
    sub = sub.sort_values("hedges_g")

    colors = sub.apply(
        lambda r: ("#D65F5F" if r["hedges_g"] > 0 else "#4878CF")
                  if r["significant_fdr"]
                  else "#BBBBBB",
        axis=1,
    )

    has_ci = sub["g_ci_lo"].notna() & sub["g_ci_hi"].notna()
    xerr = None
    if has_ci.any():
        lo = (sub["hedges_g"] - sub["g_ci_lo"]).clip(lower=0)
        hi = (sub["g_ci_hi"] - sub["hedges_g"]).clip(lower=0)
        lo = lo.where(has_ci, 0.0)
        hi = hi.where(has_ci, 0.0)
        xerr = np.vstack([lo.values, hi.values])

    fig, ax = plt.subplots(figsize=(9, max(6, len(sub) * 0.32)))
    ax.barh(sub["region"], sub["hedges_g"], color=colors.values,
            edgecolor="none", height=0.7,
            xerr=xerr, ecolor="black", capsize=2,
            error_kw=dict(elinewidth=0.8, alpha=0.6))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Hedges' g  (error bars = 95% bootstrap CI)", fontsize=11)
    ax.set_title(f"Per-region modulation -- {metric_label}\n{pair_label}\n"
                 f"(red/blue = FDR-sig; grey = ns)", fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    safe = pair_label.replace(" ", "_").replace("/", "-")
    path = os.path.join(out_dir, f"region_modulation_{safe}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_paired_scatter(df, metric_x, metric_y, out_dir, condition="resting"):
    """Scatter of two metrics across subjects x regions for one condition."""
    os.makedirs(out_dir, exist_ok=True)
    sub = df[df["condition"] == condition][[metric_x, metric_y]].dropna()
    if len(sub) < 10:
        return

    r, p = spearmanr(sub[metric_x], sub[metric_y])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(sub[metric_x], sub[metric_y], alpha=0.3, s=12, color="#4878CF")
    ax.set_xlabel(METRICS.get(metric_x, (metric_x,))[0], fontsize=10)
    ax.set_ylabel(METRICS.get(metric_y, (metric_y,))[0], fontsize=10)
    ax.set_title(f"{condition}  |  r={r:.2f}  p={p:.4f}", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, f"scatter_{metric_x}_vs_{metric_y}_{condition}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ==============================================================
# CONSOLE SUMMARY
# ==============================================================

def print_summary(desc_df, comp_df):
    """Print a concise summary table to stdout, including 95% CIs."""
    sep = "=" * 72

    print(f"\n{sep}")
    print("  DESCRIPTIVE STATISTICS (mean +/- std across subjects)")
    print(f"{sep}")
    pivot = desc_df.pivot_table(
        index=["metric", "label"],
        columns="condition",
        values=["mean", "std"],
        aggfunc="first"
    )
    print(pivot.round(3).to_string())

    print(f"\n{sep}")
    print("  CONDITION COMPARISONS (FDR-corrected paired tests, 95% bootstrap CIs)")
    print(f"{sep}")
    if comp_df.empty:
        print("  No comparisons available.")
        return

    for pair in comp_df["pair"].unique():
        sub = comp_df[comp_df["pair"] == pair].copy()
        print(f"\n  {pair}")
        header = (f"  {'Metric':<30} {'Delta mean':>10} {'g [95% CI]':>22} "
                  f"{'p_raw':>9} {'p_fdr':>9} {'sig':>5}")
        print(header)
        print(f"  {'-'*30} {'-'*10} {'-'*22} {'-'*9} {'-'*9} {'-'*5}")
        for _, row in sub.iterrows():
            flag = "*" if row["significant_fdr"] else ""
            if np.isfinite(row.get("g_ci_lo", np.nan)) and np.isfinite(row.get("g_ci_hi", np.nan)):
                g_str = f"{row['hedges_g']:+.2f} [{row['g_ci_lo']:+.2f},{row['g_ci_hi']:+.2f}]"
            else:
                g_str = f"{row['hedges_g']:+.2f} [n/a]"
            print(f"  {row['label']:<30} "
                  f"{row['mean_delta']:>+10.3f} "
                  f"{g_str:>22} "
                  f"{row['p_raw']:>9.4f} "
                  f"{row['p_fdr']:>9.4f} "
                  f"{flag:>5}")


# ==============================================================
# MAIN
# ==============================================================

def main():
    global BOOT_N_RESAMPLES

    parser = argparse.ArgumentParser(
        description="Statistical analysis of criticality pipeline results"
    )
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help=f"Path to combined CSV (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", default=OUTPUT_DIR,
                        help=f"Output directory (default: {OUTPUT_DIR})")
    parser.add_argument("--min-voxels", type=int, default=MIN_VOXELS,
                        help=f"Min voxels per region (default: {MIN_VOXELS}, i.e. no filtering)")
    parser.add_argument("--weighted", action="store_true",
                        help="use voxel-count-weighted subject means in the condition comparisons "
                             "(matches the descriptive table and the equivalence script's --weighted)")
    parser.add_argument("--keep-nonbrain-regions", action="store_true",
                        help="Keep ventricles/CSF/CC/unlabeled parcels instead of "
                             "excluding them (default: excluded)")
    parser.add_argument("--n-boot", type=int, default=BOOT_N_RESAMPLES,
                        help=f"Bootstrap resamples for CIs (default: {BOOT_N_RESAMPLES})")
    parser.add_argument("--n-perm", type=int, default=5000,
                        help="Permutations for the max-stat spatial-robustness "
                             "test in §3b (default: 5000)")
    args = parser.parse_args()

    BOOT_N_RESAMPLES = args.n_boot

    os.makedirs(args.output, exist_ok=True)
    fig_dir = os.path.join(args.output, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = load_and_clean(args.input, min_voxels=args.min_voxels,
                        exclude_nonbrain=not args.keep_nonbrain_regions)

    print("\n[1/5] Descriptive statistics...")
    desc = descriptive_stats(df)
    path = os.path.join(args.output, "01_descriptive_stats.csv")
    desc.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print(f"\n[2/5] Condition pairwise comparisons (bootstrap n={BOOT_N_RESAMPLES})...")
    comp = condition_comparisons(df, weighted=args.weighted)
    print(f"  subject means: {'voxel-count-weighted' if args.weighted else 'unweighted across regions'}")
    path = os.path.join(args.output, "02_condition_comparisons.csv")
    comp.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print("\n[3/5] Per-region modulation...")
    region_rows = []
    for cond_a, cond_b, pair_label in CONDITION_PAIRS:
        for metric in ["dfa_alpha", "sigma", "criticality_index"]:
            rdf = per_region_modulation(df, focus_metric=metric,
                                        cond_a=cond_a, cond_b=cond_b)
            rdf["pair"]   = pair_label
            rdf["metric"] = metric
            region_rows.append(rdf)

    region_df = pd.concat(region_rows, ignore_index=True) if region_rows else pd.DataFrame()
    path = os.path.join(args.output, "03_per_region_modulation.csv")
    region_df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print(f"\n[3b/5] Per-region modulation — spatially-robust max-stat "
          f"permutation (n_perm={args.n_perm})...")
    maxstat_rows = []
    for cond_a, cond_b, pair_label in CONDITION_PAIRS:
        for metric in ["dfa_alpha", "sigma", "criticality_index"]:
            msdf = per_region_maxstat_permutation(
                df, focus_metric=metric, cond_a=cond_a, cond_b=cond_b,
                n_perm=args.n_perm)
            if msdf.empty:
                continue
            msdf["pair"] = pair_label
            maxstat_rows.append(msdf)

            bh_sub = region_df[(region_df["pair"] == pair_label) &
                                (region_df["metric"] == metric)]
            summary = compare_fdr_vs_maxstat(bh_sub, msdf)
            print(f"    {pair_label} / {metric}: "
                  f"{summary['n_significant_bh_fdr']}/{summary['n_regions_tested']} "
                  f"significant under BH-FDR vs. "
                  f"{summary['n_significant_maxstat']}/{summary['n_regions_tested']} "
                  f"under max-stat permutation")

    maxstat_df = pd.concat(maxstat_rows, ignore_index=True) if maxstat_rows else pd.DataFrame()
    path = os.path.join(args.output, "03b_per_region_modulation_maxstat.csv")
    maxstat_df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print("\n[4/5] Metric correlations...")
    corr = metric_correlations(df)
    path = os.path.join(args.output, "04_metric_correlations.csv")
    corr.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print("\n[5/5] Per-subject summary...")
    subj = per_subject_summary(df)
    path = os.path.join(args.output, "05_subject_summary.csv")
    subj.to_csv(path, index=False)
    print(f"  Saved: {path}")

    print("\n[Figures] Generating plots...")
    plot_metric_boxplots(df, fig_dir)

    for _, pair_label, _ in [(c[0], c[2], c[1]) for c in CONDITION_PAIRS]:
        plot_volcano(comp, pair_label, fig_dir)

    plot_correlation_heatmap(corr, fig_dir, condition="all")
    for cond in df["condition"].unique():
        plot_correlation_heatmap(corr, fig_dir, condition=cond)

    for cond_a, cond_b, pair_label in CONDITION_PAIRS:
        rdf = per_region_modulation(df, focus_metric="dfa_alpha",
                                    cond_a=cond_a, cond_b=cond_b)
        plot_region_modulation_bar(rdf, "DFA exponent alpha", pair_label, fig_dir)

    for cond in df["condition"].unique():
        plot_paired_scatter(df, "sigma", "dfa_alpha", fig_dir, condition=cond)
        plot_paired_scatter(df, "dfa_alpha", "spectral_beta", fig_dir, condition=cond)

    print_summary(desc, comp)

    print(f"\n{'='*60}")
    print(f"  All outputs written to: {args.output}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()