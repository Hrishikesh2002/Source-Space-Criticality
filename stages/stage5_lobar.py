#!/usr/bin/env python
# coding: utf-8
"""
stage5_lobar.py
===============

Lobar and regional analysis of the rest-to-task effects, at the spatial scale
the resolution analysis supports (stage 0 / 0b): cortical regions are pooled
into 12 hemispheric lobe groups (frontal, parietal, temporal, occipital,
cingulate, insula x lh/rh), 6 bilateral lobes, and the whole cortex as a
global reference. Each group is analysed exactly as in the main analysis:
all of the group's voxels are thresholded and pooled into one population
signal, block-aware, with rest length-matched to the task blocks.

Questions the output answers
  1. Does the persistence increase appear in every lobe, and how large is it?
  2. Is it regionally heterogeneous? (Friedman test on lobe effects; and each
     lobe's change compared with the whole-cortex change, BH-FDR across lobes)
  3. Is there hemispheric asymmetry? (lh vs rh change within each lobe)
  4. Do any lobes separate geometric from word encoding, which the global
     analysis could not? (exploratory; FDR within each metric and family)
  5. How well is each lobe resolved from the others (purity and enrichment
     from stage 0b), so that readers can weigh each regional statement?

Only metrics that are comparable across groups of different size are tested:
DFA, Hurst, autocorrelation decay, mean avalanche duration, spectral exponent
and avalanche exponents. Largest eigenvalue, susceptibility, CV and the
eigenspectrum count depend on the number of voxels in the group and are not
compared across lobes.

Usage
-----
    python stage5_lobar.py extract --n-jobs 8
    python stage5_lobar.py analyse
    python stage5_lobar.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
import stage0b_gate as g

PAIRS = [("resting", "task_geo", "Rest vs Geo"), ("resting", "task_word", "Rest vs Word"),
         ("task_geo", "task_word", "Geo vs Word")]
METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "av_dur_mean", "mr_m", "mr_tau_ms",
           "spectral_beta", "av_size_alpha", "av_dur_alpha"]
CORE = ["dfa_alpha", "hurst_H", "autocorr_decay", "av_dur_mean"]
GLOBAL = "cortex-all"


# ======================================================================
# Groups and extraction
# ======================================================================

def build_groups(region_map, coords_all):
    """12 hemispheric lobes + 6 bilateral lobes + whole cortex, as unions of
    the cortical regions' voxels. Non-cortical regions are not used."""
    hemi = g.lobes_from({k: v for k, v in region_map.items() if g.lobe_hemi(k)[0] is not None})
    groups = {k: np.unique(np.asarray(v["voxel_indices"], int)) for k, v in hemi.items()}
    by_lobe = {}
    for k, idx in list(groups.items()):
        by_lobe.setdefault(k.rsplit("-", 1)[0], []).append(idx)
    for lobe, arrs in by_lobe.items():
        groups[lobe] = np.unique(np.concatenate(arrs))
    groups[GLOBAL] = np.unique(np.concatenate(list(hemi_idx for hemi_idx in
                                                   [groups[k] for k in hemi])))
    return {k: {"voxel_indices": v, "coords": coords_all[v]} for k, v in groups.items()}


def _analyse_group(name, X, coords, blocks):
    import criticality_voxel_pipeline_v7 as pl
    return pl.analyse_region(name, X, coords, blocks, extras=True)


def analyse_condition_groups(stc, coords, region_map, cond, rest_chunk, n_jobs=1):
    """Group-level metrics for one subject x condition. Rest is analysed as
    floor(T / rest_chunk) task-length blocks, as in stage 4."""
    from joblib import Parallel, delayed
    if cond == "resting":
        nb = stc.shape[1] // rest_chunk
        data, blocks = np.ascontiguousarray(stc[:, :nb * rest_chunk]), [int(rest_chunk)] * nb
    else:
        data, blocks = stc, None
    groups = build_groups(region_map, coords)
    return groups, data, blocks


def extract(args):
    import criticality_voxel_pipeline_v7 as pl
    from joblib import Parallel, delayed
    os.makedirs(args.output, exist_ok=True)
    rows = []
    for sid in (args.subjects or pl.SUBJECT_IDS):
        lens = []
        for c in ("task_geo", "task_word"):
            lens += np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
        L = int(min(lens))
        for cond in ("resting", "task_geo", "task_word"):
            stc, coords, times, rmap, bl = pl.load_subject_voxel_data(sid, cond)
            groups, data, blocks = analyse_condition_groups(stc, coords, rmap, cond, L)
            blocks = blocks or list(bl)
            res = Parallel(n_jobs=args.n_jobs)(
                delayed(_analyse_group)(name, np.ascontiguousarray(data[info["voxel_indices"], :]),
                                        info["coords"], blocks) for name, info in groups.items())
            for r in res:
                r["subject"], r["condition"] = sid, cond
                rows.append(r)
            print(f"  {sid} {cond}: {len(groups)} groups, blocks {len(blocks)}", flush=True)
    pd.DataFrame(rows).to_csv(op.join(args.output, "lobar_metrics_long.csv"), index=False)
    print(f"Wrote {args.output}/lobar_metrics_long.csv")


# ======================================================================
# Statistics
# ======================================================================

def _vals(df, region, cond, metric):
    d = df[(df.region == region) & (df.condition == cond)].set_index("subject")[metric]
    return d[~d.index.duplicated()]


def _paired(a, b, n_boot):
    import criticality_voxel_statistics_v2 as st
    stat, p, test = st.paired_test(a, b)
    ci = st.bootstrap_paired_ci(a, b, n_resamples=n_boot)
    return {"n": len(a), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "delta": float((b - a).mean()), "delta_lo": ci["delta_ci_lo"], "delta_hi": ci["delta_ci_hi"],
            "g": float(st.hedges_g_paired(a, b)), "g_lo": ci["g_ci_lo"], "g_hi": ci["g_ci_hi"],
            "test": test, "p": float(p)}


def _bh(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.sum():
        out[ok] = sp_stats.false_discovery_control(p[ok], method="bh")
    return out


def group_family(name):
    if name == GLOBAL:
        return "global"
    return "hemispheric" if name.endswith(("-lh", "-rh")) else "bilateral"


def lobar_stats(df, metrics=METRICS, n_boot=2000):
    """Per group x metric x contrast: effect (Hedges' g, bootstrap CI), p, and
    BH-FDR within (metric, contrast, family)."""
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        for ca, cb, label in PAIRS:
            for region in sorted(df.region.unique()):
                a, b = _vals(df, region, ca, metric), _vals(df, region, cb, metric)
                sh = a.index.intersection(b.index)
                a, b = a.loc[sh].values.astype(float), b.loc[sh].values.astype(float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 5:
                    continue
                r = _paired(a[ok], b[ok], n_boot)
                r.update(metric=metric, pair=label, region=region, family=group_family(region))
                rows.append(r)
    out = pd.DataFrame(rows)
    out["q"] = np.nan
    for _, idx in out.groupby(["metric", "pair", "family"]).groups.items():
        out.loc[idx, "q"] = _bh(out.loc[idx, "p"].values)
    return out


def _delta(df, region, ca, cb, metric):
    a, b = _vals(df, region, ca, metric), _vals(df, region, cb, metric)
    sh = a.index.intersection(b.index)
    return (b.loc[sh] - a.loc[sh]).astype(float)


def heterogeneity(df, metrics=METRICS):
    """(i) Friedman test across the 12 hemispheric lobes on each subject's
    change; (ii) each hemispheric lobe's change minus the whole-cortex change
    (paired, BH-FDR across lobes)."""
    import criticality_voxel_statistics_v2 as st
    hemis = sorted(r for r in df.region.unique() if group_family(r) == "hemispheric")
    fr, vs = [], []
    for metric in metrics:
        if metric not in df.columns:
            continue
        for ca, cb, label in PAIRS:
            D = pd.concat({h: _delta(df, h, ca, cb, metric) for h in hemis}, axis=1).dropna()
            if len(D) >= 5 and D.shape[1] >= 3:
                chi, p = sp_stats.friedmanchisquare(*[D[h].values for h in hemis if h in D])
                fr.append({"metric": metric, "pair": label, "n_subjects": len(D), "friedman_chi2": chi, "p": p,
                           "lobe_mean_change_min": D.mean().min(), "lobe_mean_change_max": D.mean().max()})
            glob = _delta(df, GLOBAL, ca, cb, metric)
            part = []
            for h in hemis:
                d = _delta(df, h, ca, cb, metric)
                sh = d.index.intersection(glob.index)
                x, y = d.loc[sh].values, glob.loc[sh].values
                if len(sh) < 5:
                    continue
                diff = x - y
                _, p, test = st.paired_test(y, x)
                part.append({"metric": metric, "pair": label, "region": h, "lobe_change": x.mean(),
                             "cortex_change": y.mean(), "difference": diff.mean(),
                             "g": st.hedges_g_paired(y, x), "test": test, "p": p})
            if part:
                q = _bh([r["p"] for r in part])
                for r, qq in zip(part, q):
                    r["q"] = qq
                vs.extend(part)
    return pd.DataFrame(fr), pd.DataFrame(vs)


def laterality(df, metrics=METRICS):
    """lh minus rh change within each bilateral lobe (paired; BH-FDR across lobes)."""
    import criticality_voxel_statistics_v2 as st
    lobes = sorted({r.rsplit("-", 1)[0] for r in df.region.unique() if group_family(r) == "hemispheric"})
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        for ca, cb, label in PAIRS:
            part = []
            for lobe in lobes:
                dl, dr = _delta(df, f"{lobe}-lh", ca, cb, metric), _delta(df, f"{lobe}-rh", ca, cb, metric)
                sh = dl.index.intersection(dr.index)
                if len(sh) < 5:
                    continue
                x, y = dl.loc[sh].values, dr.loc[sh].values
                _, p, test = st.paired_test(y, x)
                part.append({"metric": metric, "pair": label, "lobe": lobe, "lh_change": x.mean(),
                             "rh_change": y.mean(), "lh_minus_rh": (x - y).mean(), "test": test, "p": p})
            if part:
                for r, qq in zip(part, _bh([r["p"] for r in part])):
                    r["q"] = qq
                rows.extend(part)
    return pd.DataFrame(rows)


def attach_resolution(stats, gate_csv):
    if not op.exists(gate_csv):
        return stats
    r = pd.read_csv(gate_csv)
    r = r[(r.config == "volume cortical voxels only sLORETA") & (r.atlas == "lobes (from aparc+aseg)")]
    r = r[["region", "n_sources", "purity", "enrichment"]].rename(
        columns={"n_sources": "res_n_voxels", "purity": "res_purity", "enrichment": "res_enrichment"})
    return stats.merge(r, on="region", how="left")


# ======================================================================
# Figure and report
# ======================================================================

def forest(stats, metric, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = stats[(stats.metric == metric) & stats.family.isin(["hemispheric", "global"])]
    order = [GLOBAL] + sorted(r for r in s.region.unique() if r != GLOBAL)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    for ax, (_, _, label) in zip(axes, PAIRS):
        t = s[s.pair == label].set_index("region")
        for i, reg in enumerate(order):
            if reg not in t.index:
                continue
            r = t.loc[reg]
            col = "k" if reg == GLOBAL else ("C0" if reg.endswith("-lh") else "C3")
            ax.plot([r.g_lo, r.g_hi], [i, i], color=col, lw=1.4)
            ax.plot(r.g, i, "o", color=col, mfc=col if r.q < 0.05 else "white", ms=6)
        ax.axvline(0, color="grey", lw=0.8); ax.set_title(label)
        ax.set_xlabel("Hedges' g (negative = higher in the second condition)")
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order); axes[0].invert_yaxis()
    fig.suptitle(f"{metric}: effect by cortical lobe (filled = FDR q<0.05 within the 12 hemispheric lobes; "
                 f"blue = left, red = right, black = whole cortex)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def report(stats, het, vs, lat):
    fmt = lambda r: f"{r.delta:+.3g} (g {r.g:+.2f} [{r.g_lo:+.2f},{r.g_hi:+.2f}]) q={r.q:.3f}"
    for metric in CORE:
        print(f"\n=== {metric}: rest -> task change by bilateral lobe (Hedges' g, bootstrap CI; q = BH-FDR across the 6 lobes) ===")
        print(f"{'lobe':12s} {'Rest vs Geo':>46s}   {'Rest vs Word':>46s}")
        for reg in ["frontal", "parietal", "temporal", "occipital", "cingulate", "insula", GLOBAL]:
            row = []
            for _, _, label in PAIRS[:2]:
                t = stats[(stats.metric == metric) & (stats.pair == label) & (stats.region == reg)]
                row.append(fmt(t.iloc[0]) if len(t) else "n/a")
            print(f"{reg:12s} {row[0]:>46s}   {row[1]:>46s}")
    print("\n=== Heterogeneity of the rest->task change across the 12 hemispheric lobes (Friedman) ===")
    t = het[het.metric.isin(CORE)][["metric", "pair", "n_subjects", "friedman_chi2", "p"]]
    print(t.round(4).to_string(index=False))
    print("\n=== Lobes whose change differs from the whole-cortex change (q < 0.05) ===")
    s = vs[(vs.q < 0.05) & vs.metric.isin(CORE)]
    print(s[["metric", "pair", "region", "lobe_change", "cortex_change", "difference", "q"]].round(4).to_string(index=False)
          if len(s) else "none")
    print("\n=== Hemispheric asymmetry (lh minus rh change), q < 0.05 ===")
    s = lat[(lat.q < 0.05) & lat.metric.isin(CORE)]
    print(s.round(4).to_string(index=False) if len(s) else "none")
    print("\n=== Geometric vs word encoding: lobes with q < 0.05 (exploratory) ===")
    s = stats[(stats.pair == "Geo vs Word") & (stats.q < 0.05) & stats.metric.isin(CORE)]
    print(s[["metric", "region", "delta", "g", "q"]].round(4).to_string(index=False) if len(s) else "none")


def analyse(args):
    df = pd.read_csv(op.join(args.input, "lobar_metrics_long.csv"), dtype={"subject": str})
    stats = lobar_stats(df, n_boot=args.n_boot)
    stats = attach_resolution(stats, args.gate_csv)
    het, vs = heterogeneity(df)
    lat = laterality(df)
    stats.to_csv(op.join(args.input, "lobar_stats.csv"), index=False)
    het.to_csv(op.join(args.input, "lobar_heterogeneity_friedman.csv"), index=False)
    vs.to_csv(op.join(args.input, "lobar_vs_cortex.csv"), index=False)
    lat.to_csv(op.join(args.input, "lobar_laterality.csv"), index=False)
    for m in CORE:
        forest(stats, m, op.join(args.input, f"forest_{m}.png"))
    if "res_purity" in stats.columns:
        r = stats[(stats.metric == "dfa_alpha") & (stats.pair == "Rest vs Geo") & (stats.family == "hemispheric")]
        print("Resolution of each hemispheric lobe group (volume, cortical voxels, sLORETA; stage 0b):")
        print(r[["region", "res_n_voxels", "res_purity", "res_enrichment"]].round(2).to_string(index=False))
    report(stats, het, vs, lat)
    print(f"\nFiles in {args.input}/: lobar_stats.csv, lobar_heterogeneity_friedman.csv, lobar_vs_cortex.csv, "
          f"lobar_laterality.csv, forest_*.png")


# ======================================================================
# Self-test
# ======================================================================

def selftest():
    rng = np.random.default_rng(0)
    print("1. group construction from region maps (hyphen and underscore names)")
    rmap = {"ctx-lh-precentral": {"voxel_indices": [0, 1]}, "ctx_lh_superiorfrontal": {"voxel_indices": [2]},
            "ctx-rh-lingual": {"voxel_indices": [5, 6]}, "ctx_rh_precentral": {"voxel_indices": [7]},
            "label_1035": {"voxel_indices": [8]}, "Left-Thalamus": {"voxel_indices": [9]},
            "Unknown": {"voxel_indices": [10, 11]}}
    gr = build_groups(rmap, rng.uniform(0, 1, (12, 3)))
    print("   ", {k: v["voxel_indices"].tolist() for k, v in gr.items()})
    assert gr["frontal-lh"]["voxel_indices"].tolist() == [0, 1, 2] and 9 not in gr[GLOBAL]["voxel_indices"]

    print("2. statistics on a planted pattern: all lobes +0.15, occipital +0.30, no lh/rh difference, "
          "geo = word except one planted left-temporal difference")
    lobes = ["frontal", "parietal", "temporal", "occipital", "cingulate", "insula"]
    effect = {"frontal": 0.15, "parietal": 0.15, "temporal": 0.15, "occipital": 0.30, "cingulate": 0.15, "insula": 0.15}
    rows = []
    for s in range(15):
        subj_shift = 0.03 * rng.standard_normal()
        for lobe in lobes:
            for h in ("lh", "rh"):
                for cond, add in (("resting", 0.0), ("task_geo", effect[lobe]), ("task_word", effect[lobe])):
                    extra = 0.20 if (lobe == "temporal" and h == "lh" and cond == "task_word") else 0.0
                    v = 0.88 + add + extra + subj_shift + 0.04 * rng.standard_normal()
                    rows.append({"subject": f"{s:03d}", "condition": cond, "region": f"{lobe}-{h}", "dfa_alpha": v})
    tab = pd.DataFrame(rows)
    glob = tab.groupby(["subject", "condition"]).dfa_alpha.mean().reset_index().assign(region=GLOBAL)
    bil = tab.assign(region=tab.region.str.rsplit("-", n=1).str[0]).groupby(["subject", "condition", "region"]).dfa_alpha.mean().reset_index()
    full = pd.concat([tab, bil, glob], ignore_index=True)
    st_ = lobar_stats(full, metrics=["dfa_alpha"], n_boot=300)
    het, vs = heterogeneity(full, ["dfa_alpha"]); lat = laterality(full, ["dfa_alpha"])
    rg = st_[(st_.pair == "Rest vs Geo") & (st_.family == "bilateral")].set_index("region")
    print("    rest->geo g by lobe:", {k: round(v, 2) for k, v in rg.g.items()})
    f = het[het.pair == "Rest vs Geo"].iloc[0]
    print(f"    Friedman across lobes (rest vs geo): chi2 {f.friedman_chi2:.1f}, p {f.p:.4f}   (planted occipital excess -> small p)")
    flagged = vs[(vs.pair == "Rest vs Geo") & (vs.q < 0.05)].region.tolist()
    print("    lobes differing from whole-cortex change (rest vs geo):", flagged, "(expect occipital-lh/rh)")
    gw = st_[(st_.pair == "Geo vs Word") & (st_.q < 0.05) & (st_.family == "hemispheric")].region.tolist()
    print("    geo vs word lobes at q<0.05:", gw, "(expect temporal-lh)")
    print("    laterality flagged:", sorted(set(lat[lat.q < 0.05].lobe)), "(expect temporal only: the planted left-temporal word effect is, by construction, a hemispheric asymmetry in the contrasts that involve word encoding)")
    forest(st_.assign(metric="dfa_alpha"), "dfa_alpha", "/tmp/forest_selftest.png")
    print("    figure written: /tmp/forest_selftest.png")

    print("3. homogeneous control: every lobe +0.15")
    effect2 = {l: 0.15 for l in lobes}
    rows = []
    for s in range(15):
        shift = 0.03 * rng.standard_normal()
        for lobe in lobes:
            for h in ("lh", "rh"):
                for cond, add in (("resting", 0.0), ("task_geo", 0.15), ("task_word", 0.15)):
                    rows.append({"subject": f"{s:03d}", "condition": cond, "region": f"{lobe}-{h}",
                                 "dfa_alpha": 0.88 + add + shift + 0.04 * rng.standard_normal()})
    t2 = pd.DataFrame(rows)
    gl = t2.groupby(["subject", "condition"]).dfa_alpha.mean().reset_index().assign(region=GLOBAL)
    full2 = pd.concat([t2, gl], ignore_index=True)
    het2, vs2 = heterogeneity(full2, ["dfa_alpha"])
    print(f"    Friedman p (rest vs geo) = {het2[het2.pair == 'Rest vs Geo'].iloc[0].p:.3f} (expect large); "
          f"lobes flagged vs cortex: {vs2[(vs2.q < .05)].region.tolist()} (expect none)")

    print("4. extraction plumbing on simulated source data")
    import criticality_validation_v3 as v
    hm = v.build_head_model("sphere", grid_mm=20.0, n_pseudo_regions=10, n_coarse=4, n_sensor_clusters=4)
    net = v.build_network(hm["pos"], 30.0)
    v.MODEL.update(tau_ms=10.0, source_snr=3.0, sensor_snr=10.0, sensor_lowpass_hz=120.0)
    sim = v.run_condition(hm, net, 0.9, n_blocks=3, block_s=8.0, seed=2)
    names = ["ctx-lh-precentral", "ctx-lh-lingual", "ctx-lh-superiortemporal", "ctx-rh-precentral", "ctx-rh-lingual",
             "ctx-rh-superiortemporal", "label_1035", "label_2035", "Left-Thalamus", "Unknown"]
    rm = {nm: {"voxel_indices": x["voxel_indices"]} for nm, x in zip(names, hm["region_map"].values())}
    groups, data, blocks = analyse_condition_groups(sim["S"], hm["pos"], rm, "resting", 8000)
    print(f"    rest chunking: {sim['S'].shape[1]} samples -> {data.shape[1]} used in {len(blocks)} blocks of 8000")
    res = [_analyse_group(n, np.ascontiguousarray(data[i['voxel_indices']]), i['coords'], blocks)
           for n, i in list(groups.items())[:3]]
    print("    metrics computed for", [r["region"] for r in res], "| dfa", [round(r["dfa_alpha"], 2) for r in res],
          "| mr_m present:", all("mr_m" in r for r in res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--subjects", nargs="+", default=None)
    e.add_argument("--n-jobs", type=int, default=4)
    e.add_argument("--output", default="stage5_lobar_results")
    a = sub.add_parser("analyse")
    a.add_argument("--input", default="stage5_lobar_results")
    a.add_argument("--gate-csv", default="stage0b_results_v2/gate_region_stats.csv")
    a.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"extract": extract, "analyse": analyse}.get(args.cmd, lambda a: selftest())(args)
