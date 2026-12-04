#!/usr/bin/env python3
"""
Criticality Results -- Equivalence & Bayes Factor Analysis
==========================================================
Companion module to criticality_voxel_statistics.py.

Adds three things the existing p-value pipeline cannot express:

1. JZS (default) Bayes factors for the paired t-test (Rouder et al. 2009).
   Unlike a p-value or the Benjamin & Berger bound, this is TWO-DIRECTIONAL:
   BF01 > 3 is positive evidence FOR the null, which is what the GEO vs WORD
   comparison actually needs to claim.

2. Two one-sided tests (TOST) equivalence testing against a pre-specified
   smallest effect size of interest (SESOI). This is the frequentist framing
   most neuroscience reviewers expect for an equivalence claim.

3. The Benjamin & Berger (2019) Bayes factor bound, BFB = 1/[-e p log p],
   applied ONLY where it is defined (p < 1/e). For p >= 1/e the bound is 1
   and carries no information -- reported as such rather than silently
   producing a meaningless number.

IMPORTANT -- on the Bayes factor bound
--------------------------------------
BFB answers "what is the MOST the data can favour H1?". It is an upper bound
on evidence AGAINST the null. It cannot provide evidence FOR the null, and it
is only defined for p < 1/e ~ 0.3679. Applying it to the GEO vs WORD p-values
(0.735-0.954) yields BFB = 1 for every metric, i.e. "no evidence against the
null" -- which restates the p-value rather than strengthening the equivalence
claim. Use the JZS BF01 and TOST columns for that. BFB is genuinely useful for
the Rest-vs-task comparisons, and especially for borderline p-values such as
spectral beta at p_FDR = 0.052.

Outputs (written to OUTPUT_DIR):
  06_equivalence_tests.csv   -- per pair x metric: t-test, JZS BF10/BF01,
                                TOST, BFB, verdict
  figures/bayes_factor_forest_<pair>.png

Usage
-----
  python criticality_equivalence.py
  python criticality_equivalence.py --input results.csv --sesoi-d 0.5
  python criticality_equivalence.py --weighted        # match Table 1's estimator
  python criticality_equivalence.py --jzs-r 1.0       # wider prior

Or import into criticality_voxel_statistics.py:

  from criticality_equivalence import equivalence_analysis, plot_bf_forest
  eq = equivalence_analysis(df, weighted=True)
  eq.to_csv(os.path.join(args.output, "06_equivalence_tests.csv"), index=False)
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import quad


def fdr_bh(pvals):
    """
    Benjamini-Hochberg FDR correction. Returns adjusted p-values.
    Same implementation as criticality_voxel_statistics_v2.py's fdr_bh, kept
    here too (rather than imported) so this script has no cross-file
    dependency and still runs standalone.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    adjusted = pvals * n / ranks
    for i in range(n - 2, -1, -1):
        adjusted[order[i]] = min(adjusted[order[i]], adjusted[order[i + 1]])
    return np.clip(adjusted, 0, 1)

warnings.filterwarnings("ignore")

# ==============================================================
# CONFIG
# ==============================================================

# v7: point at the block-boundary-aware results (see
# criticality_voxel_pipeline_v7.py / block_aware_metrics.py) rather than
# the v6 CSV, which concatenated geo1/geo2/geo3 (and word1/2/3) as if
# temporally continuous (Reviewer 1, major concern #2). No methodological
# change was needed in THIS file for that concern — TOST + JZS Bayes
# factor + Benjamin-Berger bound below are unaffected by which upstream
# CSV they're pointed at — but the equivalence claim should be re-run on
# the corrected numbers before being reported.
DEFAULT_INPUT = ("criticality_results_voxel_v7/"
                 "all_subjects_all_conditions_criticality.csv")
OUTPUT_DIR    = "criticality_statistics_v2"

# Cauchy prior scale on standardised effect size for the JZS Bayes factor.
# 0.707 is the Rouder et al. (2009) "medium" default. Report whichever you
# use, and check robustness with --jzs-r 1.0 (wide) and 1.414 (ultrawide).
JZS_R = 0.7071067811865476

# Smallest effect size of interest for TOST, in Cohen's d units.
# THIS IS A SCIENTIFIC JUDGEMENT, NOT A STATISTICAL ONE. It must be justified
# in the manuscript and ideally pre-registered. d = 0.5 says: "a difference
# smaller than half a within-subject SD is not a meaningful difference in
# criticality between two encoding tasks." Defend that, or pick another value.
SESOI_D = 0.5

ALPHA = 0.05

# Mirrors METRICS in criticality_voxel_statistics.py
METRICS = {
    "sigma":             "Branching ratio sigma",
    "dfa_alpha":         "DFA exponent alpha",
    "spectral_beta":     "Spectral exponent beta",
    "hurst_H":           "Hurst exponent H",
    "av_size_alpha":     "Avalanche size alpha",
    "av_dur_alpha":      "Avalanche duration alpha",
    "av_dur_mean":       "Mean avalanche duration",
    "eig_largest":       "Largest eigenvalue l1",
    "eig_n_signal":      "Signal eigenvalues (RMT)",
    "susceptibility":    "Susceptibility var(A(t))",
    "cv":                "Coefficient of variation",
    "autocorr_decay":    "Autocorr. decay (ms)",
    "criticality_index": "Criticality index",
}

CONDITION_PAIRS = [
    ("resting",  "task_geo",  "Rest vs Geo task"),
    ("resting",  "task_word", "Rest vs Word task"),
    ("task_geo", "task_word", "Geo task vs Word task"),
]

EXCLUDE_REGIONS = {
    "Unknown", "CSF",
    "Left_Lateral_Ventricle", "Right_Lateral_Ventricle",
    "Left_Inf_Lat_Vent",      "Right_Inf_Lat_Vent",
    "3rd_Ventricle",          "4th_Ventricle",
    "Left_choroid_plexus",    "Right_choroid_plexus",
    "CC_Anterior",    "CC_Posterior",
    "CC_Mid_Anterior","CC_Mid_Posterior",
    "Optic_Chiasm",
    "label_1035",     "label_2035",
}


# ==============================================================
# 1. JZS BAYES FACTOR (Rouder et al. 2009)
# ==============================================================

def bf10_jzs_paired(t, n, r=JZS_R):
    """
    Default Bayes factor for a paired (one-sample on differences) t-test.

    Cauchy(0, r) prior on the standardised effect size under H1, integrated
    via the Jeffreys-Zellner-Siow g-prior representation:

      BF10 = int_0^inf (1 + n g)^(-1/2)
                       (1 + t^2 / ((1 + n g) nu))^(-(nu+1)/2)
                       pi(g) dg
             / (1 + t^2/nu)^(-(nu+1)/2)

    with pi(g) an inverse-chi-square(1) density scaled by r.

    The integral is evaluated in log space after substituting g = exp(u), so
    it stays stable for the large |t| values in the Rest-vs-task comparisons
    where both numerator and denominator would otherwise underflow.

    Parameters
    ----------
    t : float   paired t statistic
    n : int     number of pairs (subjects)
    r : float   Cauchy prior scale

    Returns
    -------
    BF10 : float   evidence for H1 relative to H0.
                   BF01 = 1 / BF10 is evidence for the null.
    """
    if not np.isfinite(t) or n < 3:
        return np.nan

    nu = n - 1
    log_den = -((nu + 1) / 2.0) * np.log1p(t * t / nu)

    def log_integrand(u):
        g = np.exp(u)
        a = 1.0 + n * r * r * g
        lf = (-0.5 * np.log(a)
              - ((nu + 1) / 2.0) * np.log1p(t * t / (a * nu))
              - 0.5 * np.log(2.0 * np.pi)
              - 1.5 * np.log(g)
              - 1.0 / (2.0 * g)
              + u)                      # Jacobian dg = g du
        return lf - log_den             # subtract denominator inside

    try:
        val, _ = quad(lambda u: np.exp(log_integrand(u)), -30.0, 30.0,
                      limit=400)
    except Exception:
        # Deterministic grid fallback
        u = np.linspace(-30.0, 30.0, 20001)
        val = np.trapz(np.exp(np.array([log_integrand(ui) for ui in u])), u)

    return float(val) if np.isfinite(val) and val > 0 else np.nan


def interpret_bf(bf10):
    """
    Evidence categories (Lee & Wagenmakers 2014 adaptation of Jeffreys).
    Phrased symmetrically so the null direction is stated explicitly.
    """
    if not np.isfinite(bf10):
        return "undefined"
    if bf10 >= 100:  return "extreme evidence for H1"
    if bf10 >= 30:   return "very strong evidence for H1"
    if bf10 >= 10:   return "strong evidence for H1"
    if bf10 >= 3:    return "moderate evidence for H1"
    if bf10 > 1:     return "anecdotal evidence for H1"
    if bf10 == 1:    return "no evidence"
    bf01 = 1.0 / bf10
    if bf01 >= 100:  return "extreme evidence for H0"
    if bf01 >= 30:   return "very strong evidence for H0"
    if bf01 >= 10:   return "strong evidence for H0"
    if bf01 >= 3:    return "moderate evidence for H0"
    return "anecdotal evidence for H0"


# ==============================================================
# 2. BENJAMIN & BERGER (2019) BAYES FACTOR BOUND
# ==============================================================

def bayes_factor_bound(p):
    """
    BFB = 1 / [-e p log(p)]   (Vovk 1993; Sellke, Bayarri & Berger 2001)

    Upper bound on the Bayes factor against a point null, across a broad
    class of alternatives. Defined only for p < 1/e; the bound is minimised
    at p = 1/e and the formula is not a valid bound above it. For p >= 1/e
    we return 1.0, the correct interpretation being "the data provide no
    evidence against the null."

    Note this is an UPPER bound on evidence against H0. It can never support
    H0. Do not use it to argue for equivalence.
    """
    if not np.isfinite(p) or p <= 0:
        return np.nan
    if p >= 1.0 / np.e:
        return 1.0
    return float(1.0 / (-np.e * p * np.log(p)))


def bfb_posterior_upper(bfb):
    """Upper bound on Pr(H1 | data) assuming equal prior odds."""
    if not np.isfinite(bfb):
        return np.nan
    return float(bfb / (1.0 + bfb))


# ==============================================================
# 3. TOST EQUIVALENCE TESTING
# ==============================================================

def tost_paired(a, b, sesoi_d=SESOI_D, alpha=ALPHA):
    """
    Two one-sided tests for paired data.

    H0 (TOST): |true difference| >= bound
    H1 (TOST): |true difference| <  bound   (equivalence)

    The bound is set in standardised units and converted to raw units using
    the SD of the observed paired differences, so it scales sensibly across
    metrics that live on wildly different scales (susceptibility ~ 10^2,
    avalanche exponents ~ 1).

    Returns dict with both one-sided p-values, the TOST p (their max), the
    90% CI on the mean difference (the interval that corresponds to a TOST
    at alpha, and the one to plot against the equivalence bounds), and the
    bound itself in raw units.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    diff = b - a
    diff = diff[np.isfinite(diff)]
    n = len(diff)

    out = {"tost_p": np.nan, "tost_p_lower": np.nan, "tost_p_upper": np.nan,
           "tost_bound_raw": np.nan, "ci90_lo": np.nan, "ci90_hi": np.nan,
           "equivalent": False, "n_pairs": n}
    if n < 3:
        return out

    md = diff.mean()
    sd = diff.std(ddof=1)
    if sd <= 1e-12:
        return out
    se = sd / np.sqrt(n)
    nu = n - 1
    bound = sesoi_d * sd

    t_lo = (md + bound) / se           # H0: diff <= -bound
    t_hi = (md - bound) / se           # H0: diff >= +bound
    p_lo = 1.0 - stats.t.cdf(t_lo, nu)
    p_hi = stats.t.cdf(t_hi, nu)
    p_tost = max(p_lo, p_hi)

    tcrit90 = stats.t.ppf(1 - alpha, nu)   # 90% CI for alpha = 0.05 TOST

    out.update({
        "tost_p":         float(p_tost),
        "tost_p_lower":   float(p_lo),
        "tost_p_upper":   float(p_hi),
        "tost_bound_raw": float(bound),
        "ci90_lo":        float(md - tcrit90 * se),
        "ci90_hi":        float(md + tcrit90 * se),
        "equivalent":     bool(p_tost < alpha),
        "n_pairs":        n,
    })
    return out


# ==============================================================
# 4. SUBJECT-LEVEL AGGREGATION
# ==============================================================

def subject_means(df, metric, condition, weighted=False):
    """
    Per-subject value of one metric in one condition.

    weighted=False : plain mean across regions -- matches
                     condition_comparisons() in the existing script.
    weighted=True  : voxel-count-weighted mean -- matches
                     descriptive_stats() and Table 1 of the manuscript.

    The two estimators DISAGREE substantially (e.g. susceptibility Rest->GEO
    is +133 weighted vs +5.89 unweighted). Pick one and use it everywhere,
    or the descriptive table and the comparison table will not reconcile.
    """
    sub = df[df["condition"] == condition]
    if metric not in sub.columns:
        return pd.Series(dtype=float)

    if not weighted:
        return sub.groupby("subject")[metric].mean().dropna()

    def _w(g):
        v = g[[metric, "n_voxels"]].dropna(subset=[metric])
        if v.empty or v["n_voxels"].sum() <= 0:
            return np.nan
        return np.average(v[metric], weights=v["n_voxels"])

    return sub.groupby("subject").apply(_w).dropna()


# ==============================================================
# 5. MAIN ANALYSIS
# ==============================================================

def equivalence_analysis(df, sesoi_d=SESOI_D, jzs_r=JZS_R, weighted=False,
                         pairs=CONDITION_PAIRS, metrics=METRICS):
    """
    For every (condition pair x metric): paired t-test, JZS Bayes factor,
    TOST equivalence test, and Benjamin & Berger bound.

    Uses the paired t-test throughout rather than switching to Wilcoxon on a
    Shapiro-Wilk pre-test. Conditional test selection inflates Type I error,
    Shapiro has little power at n=15 anyway, and the JZS BF and TOST are both
    defined on the t statistic -- mixing in a rank test would leave the
    columns mutually incoherent.

    Returns a tidy DataFrame, one row per pair x metric.
    """
    rows = []

    for cond_a, cond_b, pair_label in pairs:
        for metric, label in metrics.items():
            if metric not in df.columns:
                continue

            a_m = subject_means(df, metric, cond_a, weighted)
            b_m = subject_means(df, metric, cond_b, weighted)
            shared = a_m.index.intersection(b_m.index)
            if len(shared) < 3:
                continue

            a = a_m.loc[shared].values.astype(float)
            b = b_m.loc[shared].values.astype(float)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            n = len(a)
            if n < 3:
                continue

            # --- paired t-test (b - a; positive = higher in cond_b) --------
            t_stat, p_two = stats.ttest_rel(b, a)
            diff = b - a
            sd_diff = diff.std(ddof=1)
            d = diff.mean() / (sd_diff + 1e-12)
            g = d * (1 - 3 / (4 * (n - 1) - 1))

            # --- JZS Bayes factor -----------------------------------------
            bf10 = bf10_jzs_paired(t_stat, n, r=jzs_r)
            bf01 = 1.0 / bf10 if (np.isfinite(bf10) and bf10 > 0) else np.nan

            # --- TOST ------------------------------------------------------
            tost = tost_paired(a, b, sesoi_d=sesoi_d)

            # --- Benjamin & Berger bound ----------------------------------
            bfb = bayes_factor_bound(p_two)
            bfb_defined = np.isfinite(p_two) and p_two < 1.0 / np.e

            rows.append({
                "pair":            pair_label,
                "cond_a":          cond_a,
                "cond_b":          cond_b,
                "metric":          metric,
                "label":           label,
                "n_subjects":      n,
                "mean_a":          float(a.mean()),
                "mean_b":          float(b.mean()),
                "mean_delta":      float(diff.mean()),
                "sd_diff":         float(sd_diff),
                "t":               float(t_stat),
                "p_two_sided":     float(p_two),
                "cohens_d":        float(d),
                "hedges_g":        float(g),
                # Bayesian, two-directional
                "BF10_jzs":        bf10,
                "BF01_jzs":        bf01,
                "bf_interpretation": interpret_bf(bf10),
                # Equivalence, frequentist
                "sesoi_d":         sesoi_d,
                "tost_bound_raw":  tost["tost_bound_raw"],
                "tost_p":          tost["tost_p"],
                "ci90_lo":         tost["ci90_lo"],
                "ci90_hi":         tost["ci90_hi"],
                "equivalent_tost": tost["equivalent"],
                # Benjamin & Berger upper bound on evidence AGAINST H0
                "BFB":             bfb,
                "BFB_defined":     bfb_defined,
                "BFB_post_prob_H1_upper": bfb_posterior_upper(bfb),
            })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # ── FDR correction, applied WITHIN each pair (13 metrics tested per
    # pair) — not pooled across all 3 pairs x 13 metrics = 39 tests, since
    # each pair is conceptually its own family of comparisons, matching
    # how 02_condition_comparisons.csv / 03_per_region_modulation.csv
    # already do FDR per-pair elsewhere in this codebase.
    #
    # This corrects BOTH directions of claim, which matters here:
    #   - p_two_sided_fdr: is "difference supported" still safe once you've
    #     tested 13 metrics for a difference? (the usual multiplicity worry)
    #   - tost_p_fdr: is "equivalence suggested/supported" (R1 Major #4 /
    #     R2 point 7's GEO-vs-WORD claim) still safe once you've tested 13
    #     metrics for equivalence? Equivalence claims get MORE conservative
    #     under FDR too — a low tost_p by chance across 13 tests is exactly
    #     as much a multiplicity risk as a low p_two_sided by chance.
    result["p_two_sided_fdr"] = np.nan
    result["tost_p_fdr"] = np.nan
    for pair in result["pair"].unique():
        mask = result["pair"] == pair
        result.loc[mask, "p_two_sided_fdr"] = fdr_bh(result.loc[mask, "p_two_sided"].values)
        result.loc[mask, "tost_p_fdr"] = fdr_bh(result.loc[mask, "tost_p"].values)

    result["equivalent_tost_fdr"] = result["tost_p_fdr"] < ALPHA
    result["significant_fdr"] = result["p_two_sided_fdr"] < ALPHA

    result["verdict"] = result.apply(
        lambda r: _verdict(r, sig_col="p_two_sided", equiv_col="equivalent_tost"),
        axis=1,
    )
    result["verdict_fdr"] = result.apply(
        lambda r: _verdict(r, sig_col="p_two_sided_fdr", equiv_col="equivalent_tost_fdr"),
        axis=1,
    )
    return result.sort_values(["pair", "p_two_sided"]).reset_index(drop=True)


def _verdict(row, sig_col="p_two_sided", equiv_col="equivalent_tost"):
    """
    Four-way conclusion. The key point is that 'not significant' and
    'evidence of no effect' are different findings, and 'inconclusive' is a
    legitimate third outcome that the manuscript should report honestly
    rather than collapsing into equivalence.

    sig_col / equiv_col let this run twice per row — once against the raw
    p_two_sided / equivalent_tost columns (verdict) and once against the
    FDR-corrected p_two_sided_fdr / equivalent_tost_fdr columns
    (verdict_fdr) — without duplicating the verdict logic itself.
    """
    sig  = np.isfinite(row[sig_col]) and row[sig_col] < ALPHA
    bf10 = row["BF10_jzs"]
    equiv = bool(row[equiv_col])

    if sig and np.isfinite(bf10) and bf10 >= 3:
        return "difference supported"
    if sig:
        return "difference, weak Bayesian support"
    if equiv and np.isfinite(bf10) and bf10 <= 1 / 3:
        return "equivalence supported"
    if equiv or (np.isfinite(bf10) and bf10 <= 1 / 3):
        return "equivalence suggested"
    return "inconclusive"


# ==============================================================
# 6. FIGURE
# ==============================================================

def plot_bf_forest(eq_df, pair_label, out_dir, jzs_r=JZS_R):
    """
    Two-panel figure per comparison:
      left  -- log-scale BF10 per metric with Jeffreys evidence bands
      right -- standardised mean difference with 90% CI against the
               TOST equivalence bounds
    """
    os.makedirs(out_dir, exist_ok=True)
    sub = eq_df[eq_df["pair"] == pair_label].copy()
    if sub.empty:
        return
    sub = sub.sort_values("BF10_jzs")

    y = np.arange(len(sub))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, max(4.5, 0.42 * len(sub) + 2.2)),
        gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    # ---- Panel 1: Bayes factors --------------------------------------
    bf = sub["BF10_jzs"].values
    cols = ["#D65F5F" if v >= 3 else "#4878CF" if v <= 1 / 3 else "#BBBBBB"
            for v in bf]
    ax1.barh(y, np.log10(np.clip(bf, 1e-6, None)), color=cols, height=0.68)
    ax1.axvline(0, color="black", lw=0.9)
    for thr, lab in [(3, "BF=3"), (1 / 3, "BF=1/3"),
                     (10, "BF=10"), (1 / 10, "BF=1/10")]:
        ax1.axvline(np.log10(thr), color="grey", ls=":", lw=1.0, alpha=0.75)
        ax1.text(np.log10(thr), len(sub) - 0.35, lab, fontsize=6.5,
                 ha="center", color="grey")
    ax1.set_yticks(y)
    ax1.set_yticklabels(sub["label"], fontsize=8)
    ax1.set_xlabel("log10 BF10   (right = evidence for a difference,\n"
                   "left = evidence for the null)", fontsize=9)
    ax1.set_title(f"JZS Bayes factors (Cauchy r={jzs_r:.3f})", fontsize=10)
    ax1.grid(axis="x", alpha=0.3)
    for yi, v in zip(y, bf):
        if np.isfinite(v):
            txt = f"{v:.1f}" if v >= 1 else f"1/{1/v:.1f}"
            ax1.text(np.log10(max(v, 1e-6)), yi, "  " + txt,
                     va="center", fontsize=6.5)

    # ---- Panel 2: standardised difference vs equivalence bounds -------
    d = sub["cohens_d"].values
    sd = sub["sd_diff"].values
    lo = sub["ci90_lo"].values / np.where(sd > 0, sd, np.nan)
    hi = sub["ci90_hi"].values / np.where(sd > 0, sd, np.nan)
    sesoi = float(sub["sesoi_d"].iloc[0])

    ax2.axvspan(-sesoi, sesoi, color="#6ACC65", alpha=0.15,
                label=f"equivalence region (|d| < {sesoi})")
    ax2.axvline(0, color="black", lw=0.9)
    ax2.axvline(-sesoi, color="#3A9B3A", ls="--", lw=1.1)
    ax2.axvline(sesoi, color="#3A9B3A", ls="--", lw=1.1)
    ax2.errorbar(d, y, xerr=np.vstack([np.clip(d - lo, 0, None),
                                       np.clip(hi - d, 0, None)]),
                 fmt="o", color="#333333", ecolor="#666666",
                 markersize=4.5, elinewidth=1.2, capsize=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Standardised paired difference (Cohen's d), 90% CI",
                   fontsize=9)
    ax2.set_title("TOST: equivalence holds if the CI lies inside the band",
                  fontsize=10)
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Evidence assessment -- {pair_label}  "
                 f"(N={int(sub['n_subjects'].iloc[0])})", fontsize=12)

    safe = pair_label.replace(" ", "_").replace("/", "-")
    path = os.path.join(out_dir, f"bayes_factor_forest_{safe}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ==============================================================
# 7. CONSOLE SUMMARY
# ==============================================================

def print_equivalence_summary(eq_df):
    sep = "=" * 108
    print(f"\n{sep}")
    print("  BAYES FACTORS, EQUIVALENCE TESTS, AND BAYES FACTOR BOUNDS")
    print(f"{sep}")
    if eq_df.empty:
        print("  No comparisons available.")
        return

    for pair in eq_df["pair"].unique():
        sub = eq_df[eq_df["pair"] == pair]
        print(f"\n  {pair}")
        print(f"  {'Metric':<28} {'d':>7} {'p':>8} {'p_FDR':>8} {'BF10':>9} {'BF01':>9} "
              f"{'TOST p':>8} {'TOST p_FDR':>10} {'BFB':>8}  {'Verdict (raw)':<28} {'Verdict (FDR)':<28}")
        print(f"  {'-'*28} {'-'*7} {'-'*8} {'-'*8} {'-'*9} {'-'*9} "
              f"{'-'*8} {'-'*10} {'-'*8}  {'-'*28} {'-'*28}")
        for _, r in sub.iterrows():
            bfb_s = f"{r['BFB']:.1f}" if r["BFB_defined"] else "n/a"
            print(f"  {r['label']:<28} {r['cohens_d']:>+7.2f} "
                  f"{r['p_two_sided']:>8.4f} {r['p_two_sided_fdr']:>8.4f} "
                  f"{r['BF10_jzs']:>9.2f} {r['BF01_jzs']:>9.2f} "
                  f"{r['tost_p']:>8.4f} {r['tost_p_fdr']:>10.4f} "
                  f"{bfb_s:>8}  {r['verdict']:<28} {r['verdict_fdr']:<28}")

        n_changed = (sub["verdict"] != sub["verdict_fdr"]).sum()
        if n_changed:
            print(f"  ({n_changed}/{len(sub)} verdicts changed after FDR correction — see 'Verdict (FDR)')")

    print(f"\n{sep}")
    print("  BFB 'n/a' means p >= 1/e: the Benjamin & Berger bound is 1 there")
    print("  and provides no evidence against the null. Read BF01 and TOST p")
    print("  for the equivalence claim, not BFB.")
    print("  p_FDR / TOST p_FDR: Benjamini-Hochberg correction applied within")
    print("  each pair's 13 metrics (not pooled across all 3 pairs). This")
    print("  corrects BOTH 'difference supported' and 'equivalence")
    print("  suggested/supported' claims for testing 13 metrics at once —")
    print("  read 'Verdict (FDR)' as the primary result for the manuscript,")
    print("  'Verdict (raw)' as the uncorrected sensitivity comparison.")
    print(f"{sep}")


# ==============================================================
# MAIN
# ==============================================================

def load_and_clean(path, min_voxels=0, exclude_nonbrain=True):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    df = df[df["n_voxels"] >= min_voxels]
    if exclude_nonbrain:
        df = df[~df["region"].isin(EXCLUDE_REGIONS)]
    for col in METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    print(f"  After filters: {len(df)} rows, "
          f"{df['subject'].nunique()} subjects, "
          f"{sorted(df['condition'].unique())}")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Bayes factor and equivalence analysis of criticality results")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--min-voxels", type=int, default=0)
    parser.add_argument("--keep-nonbrain-regions", action="store_true")
    parser.add_argument("--sesoi-d", type=float, default=SESOI_D,
                        help=f"TOST bound in Cohen's d (default {SESOI_D}). "
                             "Justify this in the manuscript.")
    parser.add_argument("--jzs-r", type=float, default=JZS_R,
                        help=f"Cauchy prior scale (default {JZS_R:.3f}). "
                             "Try 1.0 and 1.414 as a robustness check.")
    parser.add_argument("--weighted", action="store_true",
                        help="Use voxel-count-weighted region means, matching "
                             "descriptive_stats() / Table 1.")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    fig_dir = os.path.join(args.output, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = load_and_clean(args.input, min_voxels=args.min_voxels,
                        exclude_nonbrain=not args.keep_nonbrain_regions)

    print(f"\n[6/6] Equivalence & Bayes factor analysis "
          f"(SESOI d={args.sesoi_d}, Cauchy r={args.jzs_r:.3f}, "
          f"{'weighted' if args.weighted else 'unweighted'} region means)...")
    eq = equivalence_analysis(df, sesoi_d=args.sesoi_d, jzs_r=args.jzs_r,
                              weighted=args.weighted)

    path = os.path.join(args.output, "06_equivalence_tests.csv")
    eq.to_csv(path, index=False)
    print(f"  Saved: {path}")

    for _, _, pair_label in CONDITION_PAIRS:
        plot_bf_forest(eq, pair_label, fig_dir, jzs_r=args.jzs_r)

    print_equivalence_summary(eq)


if __name__ == "__main__":
    main()