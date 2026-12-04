#!/usr/bin/env python
# coding: utf-8
"""
make_manuscript_tables.py
=========================

Writes the LaTeX tables of the revised Results section straight from the
analysis outputs, so no number is typed by hand, plus numbers_register.txt
(every headline count and effect used in the text).

Each table file contains one `tabular` environment; the caption, label and the
revision highlighting (\\rowcoloron) are set in results_v2.tex.

Significance: Benjamini-Hochberg q over the 11 official metrics (the branching
ratio sigma and the criticality index, still present in the statistics files,
are not part of the paper and are excluded from every FDR family here).

Usage
-----
    python make_manuscript_tables.py            # run from the analysis folder
    python make_manuscript_tables.py --selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

METRICS_F = ["dfa_alpha", "hurst_H", "autocorr_decay"]
OFFICIAL = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha", "av_dur_mean",
            "eig_largest", "eig_n_signal", "susceptibility", "cv", "autocorr_decay"]
LABEL = {"dfa_alpha": r"DFA exponent $\alpha$", "spectral_beta": r"Spectral exponent $\beta$",
         "hurst_H": r"Hurst exponent $H$", "av_size_alpha": r"Avalanche size exponent $\tau$",
         "av_dur_alpha": "Avalanche duration exponent", "av_dur_mean": "Mean avalanche duration (ms)",
         "eig_largest": r"Largest eigenvalue $\lambda_1$", "eig_n_signal": "Signal eigenvalues (RMT)",
         "susceptibility": r"Susceptibility $\chi$", "cv": "Coefficient of variation (CV)",
         "autocorr_decay": "Autocorrelation decay (ms)", "mr_m": "MR index $m$", "mr_tau_ms": r"MR timescale $\tau_m$ (ms)"}
DEC = {"dfa_alpha": 3, "spectral_beta": 3, "hurst_H": 3, "av_size_alpha": 3, "av_dur_alpha": 3, "av_dur_mean": 1,
       "eig_largest": 2, "eig_n_signal": 2, "susceptibility": 3, "cv": 2, "autocorr_decay": 1, "mr_m": 3, "mr_tau_ms": 0}
PAIR_ORDER = ["Rest vs Geo task", "Rest vs Word task", "Geo task vs Word task"]
VERDICT = {"difference supported": "difference", "equivalence supported": "equivalent",
           "equivalence suggested": "equivalence suggested", "inconclusive": "inconclusive",
           "difference, weak Bayesian support": "weak difference"}
VARIANTS = [("Cortical regions incl.\\ insula (primary)", "criticality_statistics_v2_PRIMARY_cortical", 15),
            ("All regions (original definition)", "criticality_statistics_v2_SENS_allregions", 15),
            ("Brain regions, non-tissue labels removed", "criticality_statistics_v2_SENS_brain", 15)]

REG = []   # numbers register


def reg(*a):
    REG.append(" ".join(str(x) for x in a))


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fnum(x, d):
    return f"{x:.{d}f}"


def fci(v, lo, hi, d):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def sig_star(q):
    return "$^{*}$" if q < 0.05 else ""


def bh(p):
    return sp_stats.false_discovery_control(np.asarray(p, float), method="bh")


def official_q(comp):
    """add q = BH over the 11 official metrics, per pair"""
    comp = comp[comp.metric.isin(OFFICIAL)].copy()
    comp["q"] = np.nan
    for pair, idx in comp.groupby("pair").groups.items():
        comp.loc[idx, "q"] = bh(comp.loc[idx, "p_raw"].values)
    return comp


def wtex(path, text):
    import re
    text = re.sub(r"(?<=[\s\[,(])-(?=\d)", "$-$", text)       # typographic minus for negative numbers
    with open(path, "w") as f:
        f.write(text)


def tabular(colspec, header, rows):
    return ("\\begin{tabular}{@{}" + colspec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n" +
            " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")


def read(path):
    if not op.exists(path):
        print(f"  [missing] {path}")
        return None
    return pd.read_csv(path, dtype={"subject": str})


# ----------------------------------------------------------------------
def t_descriptive(P, out):
    d = read(op.join(P, "01_descriptive_stats.csv"))
    if d is None:
        return
    rows = []
    for m in OFFICIAL:
        cells = []
        for c in ("resting", "task_geo", "task_word"):
            r = d[(d.metric == m) & (d.condition == c)].iloc[0]
            cells.append(f"{r['mean']:.{DEC[m]}f} ({r['std']:.{DEC[m]}f})")
        rows.append(f"{LABEL[m]} & " + " & ".join(cells))
    wtex(op.join(out, "tab_descriptive.tex"), tabular("lccc", "Metric & REST & GEO & WORD", rows))


def t_comparison(P, out, pair, name):
    comp = read(op.join(P, "02_condition_comparisons.csv"))
    if comp is None:
        return
    comp = official_q(comp)
    desc = read(op.join(P, "01_descriptive_stats.csv"))          # across-participant SD of each condition, shown next to the means
    cond_names = {"Rest vs Geo task": ("resting", "task_geo"), "Rest vs Word task": ("resting", "task_word"), "Geo task vs Word task": ("task_geo", "task_word")}[pair]

    def mean_sd(mean, metric, cond, d):
        if desc is None:
            return f"{mean:.{d}f}"
        r_ = desc[(desc.metric == metric) & (desc.condition == cond)]
        return f"{mean:.{d}f} ({float(r_.iloc[0]['std']):.{d}f})" if len(r_) else f"{mean:.{d}f}"
    rows = []
    for m in OFFICIAL:
        r = comp[(comp.pair == pair) & (comp.metric == m)].iloc[0]
        d = DEC[m]
        test = "t" if r.test == "paired_t" else "W"
        rows.append(f"{LABEL[m]} & {mean_sd(r.mean_a, m, cond_names[0], d)} & {mean_sd(r.mean_b, m, cond_names[1], d)} & {fci(r.mean_delta, r.delta_ci_lo, r.delta_ci_hi, d)} & "
                    f"{fci(r.hedges_g, r.g_ci_lo, r.g_ci_hi, 2)} & {test} & {fp(r.p_raw)} & {fp(r.q)}{sig_star(r.q)}")
        reg(f"{pair} | {m}: mean_a {r.mean_a:.4f} mean_b {r.mean_b:.4f} delta {r.mean_delta:.4f} g {r.hedges_g:.2f} p {r.p_raw:.4g} q {r.q:.4f}")
    cond_a, cond_b = ("REST", "task") if pair.startswith("Rest") else ("GEO", "WORD")
    hdr = f"Metric & {cond_a} mean (SD) & {cond_b} mean (SD) & $\\Delta$ [95\\% CI] & Hedges' $g$ [95\\% CI] & Test & $p$ & $q$"
    wtex(op.join(out, name), tabular("lcccccrr", hdr, rows))
    reg(f"{pair}: significant at q<0.05: {int((comp[comp.pair == pair].q < 0.05).sum())}/11")


def t_equivalence(P, out):
    eq = read(op.join(P, "06_equivalence_tests.csv"))
    if eq is None:
        return
    eq = eq[(eq.pair == "Geo task vs Word task") & eq.metric.isin(OFFICIAL)]
    rows = []
    for m in OFFICIAL:
        r = eq[eq.metric == m].iloc[0]
        d = DEC[m]
        rows.append(f"{LABEL[m]} & {r.mean_delta:.{d}f} & {r.hedges_g:+.2f} & {r.BF01_jzs:.2f} & {fp(r.tost_p)} & "
                    f"{VERDICT.get(r.verdict, r.verdict)}")
    hdr = "Metric & $\\Delta$ (WORD$-$GEO) & Hedges' $g$ & BF$_{01}$ & TOST $p$ & Verdict"
    wtex(op.join(out, "tab_equivalence.tex"), tabular("lccccl", hdr, rows))


VAR_G, VAR_N = {}, []


def t_variants(out):
    rows, any_ = [], False
    for label, folder, n in VARIANTS:
        comp = read(op.join(folder, "02_condition_comparisons.csv"))
        if comp is None:
            continue
        any_ = True
        comp = official_q(comp)
        ns = comp.subject_n if "subject_n" in comp else None
        cnt = [int((comp[comp.pair == p].q < 0.05).sum()) for p in PAIR_ORDER[:2]]
        cells = [f"{label} & {int(comp.n_subjects.iloc[0])} & {cnt[0]}/11 & {cnt[1]}/11"]
        for m in ("dfa_alpha", "hurst_H", "autocorr_decay"):
            for p in PAIR_ORDER[:2]:
                r = comp[(comp.pair == p) & (comp.metric == m)].iloc[0]
                cells.append(f"{r.hedges_g:.2f}")
                VAR_G.setdefault(m, []).append(float(r.hedges_g))
        rows.append(" & ".join(cells))
        VAR_N.extend(cnt)
        reg(f"VARIANT {label}: n={int(comp.n_subjects.iloc[0])}, significant {cnt[0]}/11 (Rest-Geo), {cnt[1]}/11 (Rest-Word)")
    if any_:
        hdr = ("Analysis set & $n$ & \\multicolumn{2}{c}{Significant} & \\multicolumn{2}{c}{DFA $g$} & "
               "\\multicolumn{2}{c}{Hurst $g$} & \\multicolumn{2}{c}{Autocorr.\\ $g$} \\\\\n"
               " & & R--G & R--W & R--G & R--W & R--G & R--W & R--G & R--W")
        wtex(op.join(out, "tab_variants.tex"), tabular("lccccccccc", hdr, rows))


LOBES = ["frontal", "parietal", "temporal", "occipital", "cingulate", "insula", "cortex-all"]
GMETRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]


def t_lobar(L, out):
    s = read(op.join(L, "lobar_stats.csv"))
    if s is None:
        return
    rows = []
    for lobe in LOBES:
        cells = []
        for m in GMETRICS:
            for p in ("Rest vs Geo", "Rest vs Word"):
                r = s[(s.region == lobe) & (s.metric == m) & (s.pair == p)]
                cells.append("--" if r.empty else f"{r.iloc[0].g:.2f}{sig_star(r.iloc[0].q)}")
        rows.append(("Whole cortex" if lobe == "cortex-all" else lobe.capitalize()) + " & " + " & ".join(cells))
    hdr = ("Region & \\multicolumn{2}{c}{DFA $\\alpha$} & \\multicolumn{2}{c}{Hurst $H$} & "
           "\\multicolumn{2}{c}{Autocorr.\\ decay} & \\multicolumn{2}{c}{MR index $m$} \\\\\n"
           " & R--G & R--W & R--G & R--W & R--G & R--W & R--G & R--W")
    wtex(op.join(out, "tab_lobar.tex"), tabular("lcccccccc", hdr, rows))
    r0 = s[(s.metric == "dfa_alpha") & (s.pair == "Rest vs Geo") & (s.family == "hemispheric")][
        ["region", "res_n_voxels", "res_purity", "res_enrichment"]].drop_duplicates().sort_values("region")
    if r0.res_purity.notna().any():
        rows = [f"{r.region} & {int(r.res_n_voxels)} & {r.res_purity:.2f} & {r.res_enrichment:.2f}" for r in r0.itertuples()]
        wtex(op.join(out, "tab_lobe_resolution.tex"),
             tabular("lccc", "Lobe group & Voxels & Purity & Enrichment", rows))
        reg("lobe resolution: purity range %.2f-%.2f, enrichment range %.2f-%.2f" %
            (r0.res_purity.min(), r0.res_purity.max(), r0.res_enrichment.min(), r0.res_enrichment.max()))
    for m in GMETRICS:
        for p in ("Rest vs Geo", "Rest vs Word"):
            g = s[(s.metric == m) & (s.pair == p) & (s.family == "bilateral")]
            reg(f"lobar {m} {p}: g range {g.g.min():.2f} to {g.g.max():.2f}; q<0.05 in {int((g.q < 0.05).sum())}/{len(g)} lobes")
    h = read(op.join(L, "lobar_heterogeneity_friedman.csv"))
    if h is not None:
        rows = []
        for m in GMETRICS:
            cells = []
            for p in ("Rest vs Geo", "Rest vs Word", "Geo vs Word"):
                r = h[(h.metric == m) & (h.pair == p)]
                cells.append("--" if r.empty else fp(r.iloc[0].p))
                if not r.empty and p != "Geo vs Word":
                    reg(f"Friedman {m} {p}: chi2 {r.iloc[0].friedman_chi2:.2f} p {r.iloc[0].p:.4f}")
            rows.append(f"{LABEL[m]} & " + " & ".join(cells))
        wtex(op.join(out, "tab_heterogeneity.tex"), tabular("lccc", "Metric & Rest vs GEO & Rest vs WORD & GEO vs WORD", rows))


def t_scale(S, out):
    b = read(op.join(S, "band_slope_stats.csv"))
    if b is not None:
        b = b[b.region == "cortex-all"]
        rows = []
        for band in ["10-100 ms", "0.1-1 s", "1-3 s", "3-11.75 s"]:
            cells = [band.replace("-", "--")]
            for p in ("Rest vs Geo", "Rest vs Word"):
                r = b[(b.band == band) & (b.pair == p)].iloc[0]
                if p == "Rest vs Geo":
                    cells.append(f"{r.mean_a:.2f}")
                cells += [f"{r.mean_b:.2f}", f"{r.g:.2f} [{r.g_lo:.2f}, {r.g_hi:.2f}]", fp(r.q)]
                reg(f"band {band} {p}: rest {r.mean_a:.3f} task {r.mean_b:.3f} delta {r.delta:.3f} g {r.g:.2f} q {r.q:.4f}")
            rows.append(" & ".join(cells))
        hdr = ("Scale band & REST & GEO & $g$ [95\\% CI] & $q$ & WORD & $g$ [95\\% CI] & $q$")
        wtex(op.join(out, "tab_bands.tex"), tabular("lccccccc", hdr, rows))
    pn = read(op.join(S, "periodic_and_notched_stats.csv"))
    if pn is not None:
        pn = pn[pn.region == "cortex-all"]
        rows = []
        names = {"pdi": "Periodic-drive index (1/3 Hz harmonics)", "dfa_std": r"DFA exponent $\alpha$ (population signal)",
                 "dfa_notched": r"DFA exponent $\alpha$ after removing 1/3 Hz harmonics"}
        for k in ("pdi", "dfa_std", "dfa_notched"):
            g_ = pn[(pn.measure == k) & (pn.pair == "Rest vs Geo")].iloc[0]
            w_ = pn[(pn.measure == k) & (pn.pair == "Rest vs Word")].iloc[0]
            rows.append(f"{names[k]} & {g_.mean_a:.3f} & {g_.mean_b:.3f} & {w_.mean_b:.3f} & {fp(g_.p)} & {fp(w_.p)}")
        g1 = pn[(pn.measure == "dfa_std") & (pn.pair == "Rest vs Geo")].iloc[0].delta
        g2 = pn[(pn.measure == "dfa_notched") & (pn.pair == "Rest vs Geo")].iloc[0].delta
        w1 = pn[(pn.measure == "dfa_std") & (pn.pair == "Rest vs Word")].iloc[0].delta
        w2 = pn[(pn.measure == "dfa_notched") & (pn.pair == "Rest vs Word")].iloc[0].delta
        rows.append(f"Share of the DFA gap retained after removal (\\%) & -- & {100 * g2 / g1:.0f} & {100 * w2 / w1:.0f} & -- & --")
        reg(f"notched DFA gap retained: GEO {100 * g2 / g1:.0f}%, WORD {100 * w2 / w1:.0f}%")
        wtex(op.join(out, "tab_periodic.tex"),
             tabular("lccccc", "Measure & REST & GEO & WORD & $p$ (R--G) & $p$ (R--W)", rows))


def t_sensor(Sd, out):
    s = read(op.join(Sd, "sensor_vs_source_stats.csv"))
    if s is None:
        return
    rows = []
    for m in GMETRICS:
        cells = []
        for p in ("Rest vs Geo", "Rest vs Word"):
            for sp in ("source", "sensor"):
                r = s[(s.space == sp) & (s.metric == m) & (s.pair == p) & (s.region == "cortex-all")].iloc[0]
                cells.append(fci(r.g, r.g_lo, r.g_hi, 2))
        rows.append(f"{LABEL[m]} & " + " & ".join(cells))
    hdr = ("Metric & \\multicolumn{2}{c}{Rest vs GEO} & \\multicolumn{2}{c}{Rest vs WORD} \\\\\n"
           " & Source & Sensor & Source & Sensor")
    wtex(op.join(out, "tab_sensor_global.tex"), tabular("lcccc", hdr, rows))
    h = read(op.join(Sd, "sensor_vs_source_heterogeneity.csv"))
    pr = read(op.join(Sd, "sensor_vs_source_profile.csv"))
    if h is not None:
        rows = []
        for m in GMETRICS:
            cells = []
            for p in ("Rest vs Geo", "Rest vs Word"):
                for sp in ("source", "sensor"):
                    r = h[(h.space == sp) & (h.metric == m) & (h.pair == p)]
                    cells.append("--" if r.empty else fp(r.iloc[0].p))
            rho = []
            if pr is not None:
                for p in ("Rest vs Geo", "Rest vs Word"):
                    r = pr[(pr.metric == m) & (pr.pair == p)]
                    rho.append("--" if r.empty else f"{r.iloc[0].spearman_rho:+.2f}")
            rows.append(f"{LABEL[m]} & " + " & ".join(cells + rho))
        hdr = ("Metric & \\multicolumn{2}{c}{Friedman $p$, R--G} & \\multicolumn{2}{c}{Friedman $p$, R--W} & "
               "\\multicolumn{2}{c}{Profile $\\rho$} \\\\\n & Source & Sensor & Source & Sensor & R--G & R--W")
        wtex(op.join(out, "tab_sensor_het.tex"), tabular("lcccccc", hdr, rows))


def t_behaviour(B, out):
    t = read(op.join(B, "behaviour_tests.csv"))
    if t is None:
        return
    prim = t[t.family == "PRIMARY"]
    rows = []
    for r in prim.itertuples():
        m = [k for k in LABEL if r.x.endswith(k)][0]
        cond = "WORD" if "_word_" in r.x else "GEO"
        rows.append(f"{LABEL[m]}, {cond} & {r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] & {fp(r.p)} & {fp(r.q)}")
    reg(f"behaviour primary: |rho| max {prim.rho.abs().max():.2f}; min p {prim.p.min():.3f}; min q {prim.q.min():.3f}")
    hdr = "Change in metric vs.\\ matched recall & Spearman $\\rho$ [95\\% CI] & $p$ & $q$"
    wtex(op.join(out, "tab_behaviour.tex"), tabular("lccc", hdr, rows))



def t_focal(F, out):
    s = read(op.join(F, "focal_summary.csv"))
    d = read(op.join(F, "focal_distance_table.csv"))
    if s is not None:
        order = ["occipital", "frontal", "temporal_lh", "global", "REAL Rest vs Geo", "REAL Rest vs Word"]
        names = {"occipital": "Focal shift: occipital patch", "frontal": "Focal shift: frontal patch",
                 "temporal_lh": "Focal shift: left temporal patch", "global": "Global shift",
                 "REAL Rest vs Geo": "Real data: Rest vs.\\ GEO", "REAL Rest vs Word": "Real data: Rest vs.\\ WORD"}
        rows = []
        for sc in order:
            r = s[(s.metric == "dfa_alpha") & (s.scenario == sc)]
            if r.empty:
                continue
            r = r.iloc[0]
            f1 = lambda x, d_=1: "--" if pd.isna(x) else f"{x:.{d_}f}"
            rows.append(f"{names[sc]} & {int(r.n_outside)} & {f1(r.outside_flag_bh, 0)} & {f1(r.outside_flag_maxT, 0)} & "
                        f"{f1(r.inside_flag_bh, 0)} & {f1(r.median_g_inside, 2)} & {f1(r.median_g_outside, 2)} & "
                        f"{f1(r.gradient_rho, 2)} & {'--' if pd.isna(r.friedman_p) else fp(r.friedman_p)}")
            reg(f"focal {sc}: outside flagged BH {r.outside_flag_bh:.1f}% maxT {r.outside_flag_maxT:.1f}% gradient {r.gradient_rho:.2f}")
        hdr = ("Scenario & Regions outside & \\multicolumn{2}{c}{Outside flagged (\\%)} & Inside flagged (\\%) & "
               "\\multicolumn{2}{c}{Median $g$} & Gradient $\\rho$ & Friedman $p$ \\\\\n & & BH & max-$T$ & BH & inside & outside & & ")
        wtex(op.join(out, "tab_focal.tex"), tabular("lcccccccc", hdr, rows))
        short = {"occipital": "Occipital patch", "frontal": "Frontal patch", "temporal_lh": "Left temporal patch", "global": "Global shift",
                 "REAL Rest vs Geo": "Real: Rest vs.\\\\ GEO", "REAL Rest vs Word": "Real: Rest vs.\\\\ WORD"}
        rows = []
        for m in ("hurst_H", "autocorr_decay"):
            for sc in order:
                r = s[(s.metric == m) & (s.scenario == sc)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append(f"{LABEL[m] if sc == order[0] else ''} & {short[sc]} & {r.outside_flag_bh:.0f} & {r.outside_flag_maxT:.0f} & "
                            f"{'--' if pd.isna(r.gradient_rho) else f'{r.gradient_rho:.2f}'}")
        wtex(op.join(out, "tab_focal_other.tex"),
             tabular("llccc", "Metric & Scenario & BH (\\%) & max-$T$ (\\%) & Gradient $\\rho$", rows))
    if d is not None:
        bins = ["0-25", "25-50", "50-75", "75-100", ">100"]
        scs = [c for c in ("occipital", "frontal", "temporal_lh") if c in set(d.scenario)]
        rows = []
        for b in bins:
            cells = []
            for sc in scs:
                r = d[(d.scenario == sc) & (d.bin.astype(str) == b)]
                if r.empty or pd.isna(r.iloc[0].median_g) or r.iloc[0].regions == 0:
                    cells.append("--")
                else:
                    r = r.iloc[0]
                    cells.append(f"{r.median_g:.2f} ({r['flagged_BH_%']:.0f}\\%; {int(r.regions)})")
            rows.append(("$>$100" if b == ">100" else b.replace("-", "--")) + " & " + " & ".join(cells))
        hdr = "Distance from patch centre (mm) & " + " & ".join(n.replace("_lh", " (left)").capitalize() for n in scs)
        wtex(op.join(out, "tab_focal_distance.tex"), tabular("l" + "c" * len(scs), hdr, rows))


def t_hcp(G, out):
    r = read(op.join(G, "gate_region_stats.csv"))
    if r is None:
        return
    r = r[(r.config == "surface fixed eLORETA") & (r.atlas == "HCP-MMP1 combined") & (~r.region.astype(str).str.startswith("???"))]
    if r.empty:
        return
    r = r.sort_values("purity", ascending=False)
    rows = []
    for x in r.itertuples():
        mark = "$^{\\dagger}$" if (x.purity >= 0.2 and x.enrichment >= 5) else ""
        rows.append(f"{x.region.replace('&', chr(92) + '&')}{mark} & {int(x.n_sources)} & {x.purity:.2f} & {x.null_purity:.3f} & {x.enrichment:.1f}")
    reg(f"HCP groups: {len(r)}; interpretable (purity>=0.2 & enrichment>=5): {int(((r.purity >= .2) & (r.enrichment >= 5)).sum())}")
    wtex(op.join(out, "tab_hcp_resolution.tex"),
         tabular("lcccc", "HCP-MMP1 group & Sources & Purity & Null purity & Enrichment", rows))



def t_bayes_full(P, out):
    eq = read(op.join(P, "06_equivalence_tests.csv"))
    if eq is None:
        return
    comp = read(op.join(P, "02_condition_comparisons.csv"))
    names = {"Rest vs Geo task": "tab_bf_rest_geo.tex", "Rest vs Word task": "tab_bf_rest_word.tex",
             "Geo task vs Word task": "tab_bf_geo_word.tex"}
    for pair, fn in names.items():
        e = eq[(eq.pair == pair) & eq.metric.isin(OFFICIAL)]
        rows = []
        for m in OFFICIAL:
            r = e[e.metric == m]
            if r.empty:
                continue
            r = r.iloc[0]
            # p-value and test exactly as in the main comparison tables (Shapiro-Wilk-gated paired t or Wilcoxon)
            p_main, test = r.p_two_sided, "t"
            if comp is not None:
                c = comp[(comp.pair == pair) & (comp.metric == m)]
                if len(c):
                    p_main, test = float(c.iloc[0].p_raw), ("t" if c.iloc[0].test == "paired_t" else "W")
            bfb = f"{r.BFB:.1f}" if bool(r.BFB_defined) else "--"
            # sign convention of Hedges' g in the main tables: negative = higher in the second condition
            rows.append(f"{LABEL[m]} & {-r.cohens_d:+.2f} & {test} & {fp(p_main)} & {r.BF10_jzs:.2f} & {r.BF01_jzs:.2f} & {bfb} & "
                        f"{fp(r.tost_p)} & {VERDICT.get(r.verdict, r.verdict)}")
        hdr = "Metric & Cohen's $d$ & Test & $p$ & BF$_{10}$ & BF$_{01}$ & BFB & TOST $p$ & Verdict"
        wtex(op.join(out, fn), tabular("lcccccccl", hdr, rows))


def t_methods(G, out):
    path = op.join(G, "gate_summary.csv")
    if not op.exists(path):
        print(f"  [missing] {path}")
        return
    d = pd.read_csv(path)
    d = d.rename(columns={d.columns[0]: "config"})
    order = ["volume all voxels sLORETA", "volume all voxels eLORETA", "volume cortical voxels only sLORETA",
             "volume cortical voxels only eLORETA", "surface fixed sLORETA", "surface fixed eLORETA",
             "surface loose sLORETA", "surface loose eLORETA"]
    lab = {"volume all voxels sLORETA": "Volume, all voxels, sLORETA (pipeline)", "volume all voxels eLORETA": "Volume, all voxels, eLORETA",
           "volume cortical voxels only sLORETA": "Volume, cortical voxels only, sLORETA (reference)",
           "volume cortical voxels only eLORETA": "Volume, cortical voxels only, eLORETA",
           "surface fixed sLORETA": "Cortical surface, fixed orientation, sLORETA", "surface fixed eLORETA": "Cortical surface, fixed orientation, eLORETA",
           "surface loose sLORETA": "Cortical surface, loose orientation, sLORETA", "surface loose eLORETA": "Cortical surface, loose orientation, eLORETA"}
    rows = []
    for c in order:
        r = d[d.config == c]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(f"{lab[c]} & {int(r.n_sources)} & {r.psf_sd_mm:.1f} & {r.psf_r90_mm:.1f} & {r.ctf_r90_mm:.1f}")
    wtex(op.join(out, "tab_methods.tex"),
         tabular("lcccc", "Configuration & Sources & PSF deviation (mm) & PSF r90 (mm) & Cross-talk r90 (mm)", rows))



def screen_register(S):
    """numbers quoted in the text about the region screen, recomputed from region_screen.csv"""
    d = read(op.join(S, "region_screen.csv"))
    if d is None:
        return
    for m in ("dfa_alpha", "hurst_H", "autocorr_decay"):
        parts = {}
        for pr in ("Rest vs Geo", "Rest vs Word"):
            x = d[(d.metric == m) & (d.pair == pr)]
            if x.empty:
                continue
            up_mt = set(x[(x.p_maxT < .05) & (x.delta > 0)].region)
            up_bh = set(x[(x.q < .05) & (x.delta > 0)].region)
            down = int(((x.q < .05) & (x.delta < 0)).sum())
            sign_ok = int((x.delta > 0).sum())
            parts[pr] = (up_mt, up_bh)
            reg(f"screen {m} {pr}: regions {len(x)}, expected sign {sign_ok}, BH {len(up_bh)}, max-T {len(up_mt)}, significant opposite {down}, "
                f"g range {x.g.min():.2f} to {x.g.max():.2f}, median g {x.g.median():.2f}")
        if len(parts) == 2:
            both_mt = parts["Rest vs Geo"][0] & parts["Rest vs Word"][0]
            both_bh = parts["Rest vs Geo"][1] & parts["Rest vs Word"][1]
            reg(f"screen {m}: significant in BOTH contrasts: BH {len(both_bh)}, max-T {len(both_mt)}")


def _pick_set(d, col="regions"):
    for rs in ("cortical", "all", "gm"):
        if (d[col] == rs).any():
            return rs
    return None


def t_alpha(S1, out):
    d = read(op.join(S1, "stage1_alpha_results_alpha_log_post.csv"))
    if d is None:
        return
    use = _pick_set(d)
    names = [("dfa_alpha", "DFA exponent $\\alpha$", 3), ("hurst_H", "Hurst exponent $H$", 3), ("autocorr_decay", "Autocorrelation decay (ms)", 1),
             ("mr_m", "MR index $m$", 3), ("env_dfa_alpha_post", "Alpha-band envelope DFA (scalp)", 3), ("env_dfa_beta_post", "Beta-band envelope DFA (scalp)", 3)]
    rows = []
    for m, lab, nd in names:
        r = d[(d.regions == use) & (d.metric == m)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(f"{lab} & {fci(r.gap, r.gap_lo, r.gap_hi, nd)} & {fci(r.predicted, r.predicted_lo, r.predicted_hi, nd)} & "
                    f"{fci(r.explained, r.explained_lo, r.explained_hi, 2)}")
    wtex(op.join(out, "tab_alpha.tex"), tabular("lccc", "Metric & Observed gap & Predicted by alpha & Fraction explained", rows))
    reg(f"ALPHA table region set: {use}")
    for rs in ("cortical", "all", "gm"):
        for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"):
            r = d[(d.regions == rs) & (d.metric == m)]
            if len(r):
                r = r.iloc[0]
                reg(f"alpha [{rs}] {m}: gap {r.gap:+.3f}, predicted {r.predicted:+.3f}, explained {r.explained:+.2f} [{r.explained_lo:+.2f}, {r.explained_hi:+.2f}]")


def t_ocular(S3, out):
    d = read(op.join(S3, "stage3_ocular_compare.csv"))
    if d is None:
        return
    use = _pick_set(d)
    names = [("dfa_alpha", "DFA exponent $\\alpha$", 3), ("hurst_H", "Hurst exponent $H$", 3), ("autocorr_decay", "Autocorrelation decay (ms)", 1),
             ("mr_m", "MR index $m$", 3), ("mr_tau_ms", "MR timescale (ms)", 1)]
    rows = []
    for m, lab, nd in names:
        r = d[(d.regions == use) & (d.metric == m)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(f"{lab} & {fci(r.gap_original, r.gap_original_lo, r.gap_original_hi, nd)} & "
                    f"{fci(r.gap_cleaned, r.gap_cleaned_lo, r.gap_cleaned_hi, nd)} & {100 * r.retained:.0f}\\%")
    wtex(op.join(out, "tab_ocular.tex"), tabular("lccc", "Metric & Original gap & Cleaned gap & Retained", rows))
    reg(f"OCULAR table region set: {use}")
    for rs in ("cortical", "all", "gm"):
        x = d[(d.regions == rs) & d.metric.isin(["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"])]
        if len(x):
            reg(f"ocular retained [{rs}]: " + ", ".join(f"{m} {100 * v:.0f}%" for m, v in zip(x.metric, x.retained)) +
                f"  (range {100 * x.retained.min():.0f}-{100 * x.retained.max():.0f}%)")


def variant_ranges_register():
    """ranges quoted in the text for the analysis sets (filled by t_variants)"""
    if not VAR_G:
        return
    for m, vals in VAR_G.items():
        reg(f"VARIANT RANGE {m}: g from {min(vals):.2f} to {max(vals):.2f} across sets and contrasts")
    reg(f"VARIANT RANGE significant metrics: {min(VAR_N)} to {max(VAR_N)} of 11 across sets and contrasts")


def methods_register(G):
    d = read(op.join(G, "gate_summary.csv"))
    if d is None:
        return
    d = d.rename(columns={d.columns[0]: "config"}).set_index("config")
    def imp(a, b, col):
        return 100 * (d.loc[a, col] - d.loc[b, col]) / d.loc[a, col] if a in d.index and b in d.index else np.nan
    ref = "volume all voxels sLORETA"; cort = "volume cortical voxels only sLORETA"
    for lab, b in (("volume eLORETA", "volume all voxels eLORETA"), ("surface fixed sLORETA", "surface fixed sLORETA"), ("surface fixed eLORETA", "surface fixed eLORETA"),
                   ("surface loose sLORETA", "surface loose sLORETA"), ("surface loose eLORETA", "surface loose eLORETA")):
        reg(f"METHODS {lab}: vs volume all-voxel sLORETA: PSF SD {imp(ref, b, 'psf_sd_mm'):+.1f}%, cross-talk r90 {imp(ref, b, 'ctf_r90_mm'):+.1f}%"
            + (f"; vs cortical-only sLORETA: PSF SD {imp(cort, b, 'psf_sd_mm'):+.1f}%, cross-talk r90 {imp(cort, b, 'ctf_r90_mm'):+.1f}%" if "surface" in lab else ""))


def t_src_sens_diff(Sd, out):
    d = read(op.join(Sd, "source_vs_sensor_difference.csv"))
    if d is None:
        return
    d = d.copy()
    q = np.full(len(d), np.nan)
    ok = np.isfinite(d.p_boot.values)
    if ok.any():
        from scipy import stats as _st
        q[ok] = _st.false_discovery_control(np.clip(d.p_boot.values[ok], 1.0 / 10000, 1.0), method="bh")
    d["q_bh"] = q          # Benjamini-Hochberg across all comparisons in the table (p floored at 1e-4 for p = 0)
    pairs = {"Rest vs Geo": "Rest to GEO", "Rest vs Word": "Rest to WORD"}
    rows = []
    for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"):
        for pr, lab in pairs.items():
            r = d[(d.metric == m) & (d.pair == pr)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(f"{LABEL[m]} & {lab} & {r.g_source:+.2f} & {r.g_sensor:+.2f} & {fci(r['diff'], r.diff_lo, r.diff_hi, 2)} & {fp(r.p_boot)} & {fp(r.q_bh)}")
            reg(f"source-scalp difference {m} {pr}: g_source {r.g_source:+.2f} g_sensor {r.g_sensor:+.2f} diff {r['diff']:+.2f} [{r.diff_lo:+.2f}, {r.diff_hi:+.2f}] p {r.p_boot:.4f} q_BH {r.q_bh:.4f} CI excludes 0: {bool(r.ci_excludes_zero)}")
    reg(f"source-scalp difference: q_BH<0.05 in {int((d.q_bh < 0.05).sum())} of {len(d)} comparisons")
    wtex(op.join(out, "tab_src_sens_diff.tex"),
         tabular("llccccc", "Metric & Contrast & $g$ source & $g$ scalp & $g_{\\text{source}}-g_{\\text{scalp}}$ [95\\% CI] & $p$ & $q$", rows))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    P = "criticality_statistics_v2_PRIMARY_cortical"
    t_descriptive(P, a.out)
    t_comparison(P, a.out, "Rest vs Geo task", "tab_rest_geo.tex")
    t_comparison(P, a.out, "Rest vs Word task", "tab_rest_word.tex")
    t_comparison(P, a.out, "Geo task vs Word task", "tab_geo_word.tex")
    t_equivalence(P, a.out)
    t_variants(a.out)
    t_lobar("stage5_lobar_results", a.out)
    t_scale("stage7_scale_results", a.out)
    t_sensor("stage6_sensor_results", a.out)
    t_behaviour("stage8_behaviour_results", a.out)
    t_focal("stage10_focal_results", a.out)
    screen_register("stage9_region_screen")
    t_hcp("stage0b_results_v2", a.out)
    t_methods("stage0b_results_v2", a.out)
    t_bayes_full(P, a.out)
    t_src_sens_diff("stage6_sensor_results", a.out)
    t_alpha(a.stage1, a.out)
    t_ocular(a.stage3, a.out)
    variant_ranges_register()
    methods_register("stage0b_results_v2")
    wtex(op.join(a.out, "numbers_register.txt"), "\n".join(REG) + "\n")
    print(f"Wrote {len(os.listdir(a.out))} files to {a.out}/ (tables + numbers_register.txt)")


# ----------------------------------------------------------------------
def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(); os.chdir(tmp)
    def comp(folder, n=15, shift=0.0):
        os.makedirs(folder, exist_ok=True)
        rows, desc = [], []
        for pair, ca, cb in (("Rest vs Geo task", "resting", "task_geo"), ("Rest vs Word task", "resting", "task_word"),
                             ("Geo task vs Word task", "task_geo", "task_word")):
            for m in OFFICIAL + ["sigma", "criticality_index"]:
                a_, b_ = rng.random() + 1, rng.random() + 1.2
                p = 10 ** rng.uniform(-4, -0.5)
                rows.append(dict(pair=pair, cond_a=ca, cond_b=cb, metric=m, label=m, n_subjects=n, mean_a=a_, std_a=.1, mean_b=b_, std_b=.1,
                                 mean_delta=b_ - a_, delta_ci_lo=b_ - a_ - .1, delta_ci_hi=b_ - a_ + .1, pct_change=5, test=rng.choice(["paired_t", "wilcoxon"]),
                                 statistic=1, p_raw=p, cohens_d=-1, hedges_g=-1, g_ci_lo=-1.5, g_ci_hi=-.5, effect_size_interp="large",
                                 p_fdr=p, significant_raw=True, significant_fdr=True))
        pd.DataFrame(rows).to_csv(f"{folder}/02_condition_comparisons.csv", index=False)
        if "PRIMARY" in folder:
            for c in ("resting", "task_geo", "task_word"):
                for m in OFFICIAL:
                    desc.append(dict(condition=c, metric=m, label=m, n_subjects=15, mean=1.0 + rng.random(), std=.1, sem=.02, mean_ci_lo=0, mean_ci_hi=2))
            pd.DataFrame(desc).to_csv(f"{folder}/01_descriptive_stats.csv", index=False)
            eq = []
            for pr in ("Rest vs Geo task", "Rest vs Word task", "Geo task vs Word task"):
                for m in OFFICIAL + ["sigma"]:
                    eq.append(dict(pair=pr, metric=m, n_subjects=15, mean_a=1, mean_b=1, mean_delta=.01, hedges_g=.05, cohens_d=.4, p_two_sided=.02,
                                   BF10_jzs=2.0, BF01_jzs=3.4, BFB=2.5, BFB_defined=True, tost_p=.09,
                                   verdict=rng.choice(["equivalence suggested", "inconclusive", "equivalence supported", "difference supported"])))
            pd.DataFrame(eq).to_csv(f"{folder}/06_equivalence_tests.csv", index=False)
    for _, folder, n in VARIANTS:
        comp(folder, n)
    os.makedirs("stage5_lobar_results"); os.makedirs("stage7_scale_results"); os.makedirs("stage6_sensor_results"); os.makedirs("stage8_behaviour_results")
    srows, hrows = [], []
    for m in GMETRICS:
        for p in ("Rest vs Geo", "Rest vs Word", "Geo vs Word"):
            for reg_, fam in [(l, "bilateral") for l in LOBES[:-1]] + [("cortex-all", "global")] + \
                             [(f"{l}-{h}", "hemispheric") for l in LOBES[:-1] for h in ("lh", "rh")]:
                srows.append(dict(n=15, mean_a=1, mean_b=1.1, delta=.1, delta_lo=0, delta_hi=.2, g=-rng.random(), g_lo=-1.2, g_hi=-.2, test="paired_t",
                                  p=.01, metric=m, pair=p, region=reg_, family=fam, q=rng.choice([.01, .2]), res_n_voxels=20.0, res_purity=.3, res_enrichment=3.0))
            hrows.append(dict(metric=m, pair=p, n_subjects=15, friedman_chi2=10, p=rng.random(), lobe_mean_change_min=0, lobe_mean_change_max=1))
    pd.DataFrame(srows).to_csv("stage5_lobar_results/lobar_stats.csv", index=False)
    pd.DataFrame(hrows).to_csv("stage5_lobar_results/lobar_heterogeneity_friedman.csv", index=False)
    brows, prows = [], []
    for band in ["10-100 ms", "0.1-1 s", "1-3 s", "3-11.75 s"]:
        for p in ("Rest vs Geo", "Rest vs Word"):
            brows.append(dict(n=15, mean_a=.9, mean_b=1.1, delta=.2, delta_lo=0, delta_hi=.4, g=-1.0, g_lo=-1.6, g_hi=-.5, test="wilcoxon", p=.01,
                              region="cortex-all", band=band, pair=p, q=.02))
    pd.DataFrame(brows).to_csv("stage7_scale_results/band_slope_stats.csv", index=False)
    for k in ("pdi", "dfa_std", "dfa_notched"):
        for p in ("Rest vs Geo", "Rest vs Word"):
            prows.append(dict(n=15, mean_a=.5, mean_b=.7, delta=.2, g=-1, p=.3, region="cortex-all", measure=k, pair=p))
    pd.DataFrame(prows).to_csv("stage7_scale_results/periodic_and_notched_stats.csv", index=False)
    ss, hh, pp = [], [], []
    for sp in ("source", "sensor"):
        for m in GMETRICS:
            for p in ("Rest vs Geo", "Rest vs Word", "Geo vs Word"):
                ss.append(dict(n=15, g=-.8, g_lo=-1.3, g_hi=-.3, p=.01, metric=m, pair=p, region="cortex-all", family="global", q=.01, space=sp))
                hh.append(dict(metric=m, pair=p, n_subjects=15, friedman_chi2=3, p=.2, space=sp))
    for m in GMETRICS:
        for p in ("Rest vs Geo", "Rest vs Word"):
            pp.append(dict(metric=m, pair=p, n_groups=8, spearman_rho=.1, p=.8))
    pd.DataFrame(ss).to_csv("stage6_sensor_results/sensor_vs_source_stats.csv", index=False)
    pd.DataFrame(hh).to_csv("stage6_sensor_results/sensor_vs_source_heterogeneity.csv", index=False)
    pd.DataFrame(pp).to_csv("stage6_sensor_results/sensor_vs_source_profile.csv", index=False)
    brow = []
    for fam in ("PRIMARY",):
        for m in GMETRICS:
            for k in ("word", "geo"):
                brow.append(dict(family=fam, test="t", x=f"d_{k}_{m}", y=f"recall_{k}", n=15, rho=-.1, ci_lo=-.5, ci_hi=.3, p=.6, q=.7))
    pd.DataFrame(brow).to_csv("stage8_behaviour_results/behaviour_tests.csv", index=False)
    os.makedirs("stage6_sensor_results", exist_ok=True)
    dd = [dict(pair=pr, metric=m, n=15, g_source=-1.0, g_sensor=-0.3, diff=-0.7, diff_lo=-1.4, diff_hi=0.1, p_boot=0.08, ci_excludes_zero=False)
          for pr in ("Rest vs Geo", "Rest vs Word") for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m")]
    pd.DataFrame(dd).to_csv("stage6_sensor_results/source_vs_sensor_difference.csv", index=False)
    os.makedirs("stage1_results"); os.makedirs("stage3_results")
    ar = []
    for rs in ("cortical", "all", "gm"):
        for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "env_dfa_alpha_post", "env_dfa_beta_post"):
            ar.append(dict(regions=rs, metric=m, gap=0.11, gap_lo=0.07, gap_hi=0.16, predicted=-0.19, predicted_lo=-0.6, predicted_hi=-0.07,
                           explained=-1.7, explained_lo=-5.6, explained_hi=-0.66, rho_subject=0.1, rho_subject_lo=-1, rho_subject_hi=1, alpha_gap=-0.7, n_subjects=15))
    pd.DataFrame(ar).to_csv("stage1_results/stage1_alpha_results_alpha_log_post.csv", index=False)
    orows = []
    for rs in ("cortical", "all", "gm"):
        for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "mr_tau_ms"):
            orows.append(dict(regions=rs, metric=m, gap_original=0.11, gap_original_lo=0.07, gap_original_hi=0.16, gap_cleaned=0.10, gap_cleaned_lo=0.06,
                              gap_cleaned_hi=0.15, retained=0.94))
    pd.DataFrame(orows).to_csv("stage3_results/stage3_ocular_compare.csv", index=False)
    os.makedirs("stage10_focal_results"); os.makedirs("stage0b_results_v2")
    fr = []
    for m in METRICS_F:
        for sc in ("occipital", "frontal", "temporal_lh", "global", "REAL Rest vs Geo", "REAL Rest vs Word"):
            fr.append(dict(metric=m, scenario=sc, n_regions=67, n_inside=3.0, n_outside=64, outside_flag_bh=15.0, outside_flag_maxT=12.0, inside_flag_bh=100.0,
                           median_g_inside=-3.0, median_g_outside=-.1, gradient_rho=.7, friedman_p=.001))
    pd.DataFrame(fr).to_csv("stage10_focal_results/focal_summary.csv", index=False)
    dr = [dict(bin=b, scenario=sc, regions=5.0, median_g=-1.0, **{"flagged_BH_%": 50.0}) for b in ["0-25", "25-50", "50-75", "75-100", ">100"]
          for sc in ("occipital", "frontal", "temporal_lh")]
    pd.DataFrame(dr).to_csv("stage10_focal_results/focal_distance_table.csv", index=False)
    hr = [dict(config="surface fixed eLORETA", atlas="HCP-MMP1 combined", region=f"Group {i} & Cortex-lh" if i else "???-lh", n_sources=20,
               chance=.02, purity=.5 - .01 * i, null_purity=.05, enrichment=10 - .2 * i) for i in range(12)]
    pd.DataFrame(hr).to_csv("stage0b_results_v2/gate_region_stats.csv", index=False)
    gs = pd.DataFrame({"n_sources": [1821, 1821, 295, 295, 1284, 1284, 1284, 1284], "psf_sd_mm": [48.6, 47.4, 45.1, 44, 44.1, 42.2, 44.7, 43.3],
                       "psf_r90_mm": [72.8, 70.7, 70, 69, 66.3, 63.1, 66.9, 64.1], "ctf_r90_mm": [66.3, 66.3, 64.0, 63, 60.9, 59.4, 61.8, 60.7]},
                      index=["volume all voxels sLORETA", "volume all voxels eLORETA", "volume cortical voxels only sLORETA", "volume cortical voxels only eLORETA",
                             "surface fixed sLORETA", "surface fixed eLORETA", "surface loose sLORETA", "surface loose eLORETA"])
    gs.to_csv("stage0b_results_v2/gate_summary.csv")
    class A:
        out = "tables"; stage1 = "stage1_results"; stage3 = "stage3_results"
    main(A)
    print(sorted(os.listdir("tables")))
    print(open("tables/tab_rest_geo.tex").read()[:600])
    return tmp


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="tables")
    ap.add_argument("--stage1", default="stage1_results", help="folder with stage1_alpha_results_alpha_log_post.csv")
    ap.add_argument("--stage3", default="stage3_results", help="folder with stage3_ocular_compare.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
