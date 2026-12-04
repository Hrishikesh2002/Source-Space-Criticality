#!/usr/bin/env python
# coding: utf-8
"""
stage6_sensor_lobar.py
======================

Does source-space analysis show anything that the scalp signals do not?

The same persistence metrics are computed from the 64 scalp electrodes, pooled
into the four lobar groups that have a counterpart in source space (frontal,
parietal, temporal, occipital; left and right) plus the whole array, with the
same condition handling as the main analysis (rest length-matched to the task
blocks, block-aware metrics) and sensor-appropriate settings (|z| thresholding
of the signed EEG, 45 mm neighbour radius for avalanches; the settings used in
the validation simulations).

`compare` then sets the sensor-space effects beside the source-space lobar
effects from stage 5:
  * whole array vs whole cortex: effect size and CI
  * each shared lobe: effect size and CI in both spaces
  * regional heterogeneity (Friedman across the 8 hemispheric groups) in each
  * agreement of the regional PROFILE across the 8 groups (Spearman)

How to read it (decided before the run)
  * Same overall effect and no regional structure in either space: source space
    adds no spatial discrimination in this dataset.
  * Regional structure in sensors that source space does not show (or the
    reverse) is reported as such; it is a real difference between the two
    representations, whichever way it points.
  * A source-space advantage would have to appear as regional structure that is
    absent from the scalp signals AND is supported by the resolution analysis.

Usage
-----
    python stage6_sensor_lobar.py extract --n-jobs 8
    python stage6_sensor_lobar.py compare
    python stage6_sensor_lobar.py selftest
"""

import argparse
import os
import os.path as op
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
import stage5_lobar as s5

SENSOR_ADJ_RADIUS_M = 0.045
SHARED = ["frontal", "parietal", "temporal", "occipital"]
METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "mr_tau_ms"]
CORE = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"]
ALL_SENSORS = "all-sensors"


# ======================================================================
# Sensor groups
# ======================================================================

def sensor_lobe(ch):
    if re.fullmatch(r"Fp\d|AF\d|F\d+|Fz", ch):
        return "frontal"
    if re.fullmatch(r"FC\d|FCz|C\d|Cz|CP\d|CPz", ch):
        return "central"
    if re.fullmatch(r"T\d+|FT\d+|TP\d+", ch):
        return "temporal"
    if re.fullmatch(r"P\d+|Pz", ch):
        return "parietal"
    if re.fullmatch(r"PO\d+|POz|O\d|Oz|Iz", ch):
        return "occipital"
    return None


def sensor_hemisphere(ch):
    m = re.search(r"(\d+)$", ch)
    return None if m is None else ("lh" if int(m.group(1)) % 2 else "rh")


def sensor_groups(ch_names, positions, min_channels=3):
    """name -> channel indices. Only channels with a known scalp position are used."""
    ok = [i for i, c in enumerate(ch_names) if c in positions]
    groups = {ALL_SENSORS: np.array(ok, int)}
    for i in ok:
        lobe, h = sensor_lobe(ch_names[i]), sensor_hemisphere(ch_names[i])
        if lobe is None:
            continue
        groups.setdefault(lobe, []).append(i)
        if h is not None:
            groups.setdefault(f"{lobe}-{h}", []).append(i)
    out = {}
    for k, v in groups.items():
        v = np.array(sorted(set(v)), int)
        if len(v) >= min_channels:
            out[k] = v
    return out


def standard_positions():
    import mne
    return mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]


# ======================================================================
# Extraction
# ======================================================================

def _analyse_sensor_group(name, X, coords, blocks):
    """analyse_region(abs_threshold=True) takes |signal - mean| and thresholds it at mean + k SD, i.e. the same
    rectified representation and threshold rule as the source magnitudes."""
    import criticality_voxel_pipeline_v7 as pl
    return pl.analyse_region(name, X, coords, blocks, adj_radius_m=SENSOR_ADJ_RADIUS_M,
                             abs_threshold=True, extras=True)


def analyse_condition_sensors(eeg_blocks, ch_names, positions, n_jobs=1):
    from joblib import Parallel, delayed
    groups = sensor_groups(ch_names, positions)
    X = np.concatenate(eeg_blocks, axis=1)
    blocks = [b.shape[1] for b in eeg_blocks]
    res = Parallel(n_jobs=n_jobs)(
        delayed(_analyse_sensor_group)(name, np.ascontiguousarray(X[idx]),
                                       np.array([positions[ch_names[i]] for i in idx]), blocks)
        for name, idx in groups.items())
    return res


def extract(args):
    import criticality_voxel_pipeline_v7 as pl
    import stage1_alpha_fieldstandard as s1
    import stage2_artifacts as s2
    os.makedirs(args.output, exist_ok=True)
    loader = s2.real_loader()
    rest_chunk_len, blocks_for, raw_blocks = loader
    positions = standard_positions()
    rows = []
    for sid in (args.subjects or pl.SUBJECT_IDS):
        for cond in ("resting", "task_geo", "task_word"):
            blocks = s1.rest_chunks(120001, rest_chunk_len(sid)) if cond == "resting" else blocks_for(sid, cond)
            eeg, aux, ch, fs = raw_blocks(sid, cond, blocks)
            res = analyse_condition_sensors(eeg, ch, positions, args.n_jobs)
            for r in res:
                r["subject"], r["condition"] = sid, cond
                rows.append(r)
            print(f"  {sid} {cond}: {len(res)} sensor groups", flush=True)
    pd.DataFrame(rows).to_csv(op.join(args.output, "sensor_lobar_metrics_long.csv"), index=False)
    print(f"Wrote {args.output}/sensor_lobar_metrics_long.csv")


# ======================================================================
# Comparison
# ======================================================================

def prepare(src, sen, metrics):
    sen = sen.copy()
    sen["region"] = sen["region"].replace({ALL_SENSORS: s5.GLOBAL})
    keep = [s5.GLOBAL] + SHARED + [f"{l}-{h}" for l in SHARED for h in ("lh", "rh")]
    return src[src.region.isin(keep)].copy(), sen[sen.region.isin(keep)].copy()


def compare_spaces(src, sen, metrics=CORE, n_boot=1000):
    src, sen = prepare(src, sen, metrics)
    st_src = s5.lobar_stats(src, metrics, n_boot).assign(space="source")
    st_sen = s5.lobar_stats(sen, metrics, n_boot).assign(space="sensor")
    het_src, _ = s5.heterogeneity(src, metrics)
    het_sen, _ = s5.heterogeneity(sen, metrics)
    het = pd.concat([het_src.assign(space="source"), het_sen.assign(space="sensor")])
    rows = []
    for metric in metrics:
        for _, _, label in s5.PAIRS:
            a = st_src[(st_src.metric == metric) & (st_src.pair == label) & (st_src.family == "hemispheric")].set_index("region").g
            b = st_sen[(st_sen.metric == metric) & (st_sen.pair == label) & (st_sen.family == "hemispheric")].set_index("region").g
            sh = a.index.intersection(b.index)
            if len(sh) >= 5:
                rho, p = sp_stats.spearmanr(a.loc[sh], b.loc[sh])
                rows.append({"metric": metric, "pair": label, "n_groups": len(sh), "spearman_rho": rho, "p": p})
    return pd.concat([st_src, st_sen]), het, pd.DataFrame(rows)


def _cell(t, metric, pair, region, space):
    r = t[(t.space == space) & (t.metric == metric) & (t.pair == pair) & (t.region == region)]
    if r.empty:
        return "n/a"
    r = r.iloc[0]
    return f"{r.g:+.2f} [{r.g_lo:+.2f},{r.g_hi:+.2f}]"


def report(stats, het, prof):
    for metric in CORE:
        print(f"\n=== {metric}: effect size (Hedges' g [bootstrap CI]) in source and sensor space ===")
        print(f"{'':12s} {'Rest vs Geo: source':>24s} {'sensor':>24s}   {'Rest vs Word: source':>24s} {'sensor':>24s}")
        for reg, lab in ((s5.GLOBAL, "whole array"), *[(l, l) for l in SHARED]):
            print(f"{lab:12s} " + " ".join(
                f"{_cell(stats, metric, pair, reg, sp):>24s}" for pair in ("Rest vs Geo", "Rest vs Word")
                for sp in ("source", "sensor")))
    print("\n=== Regional heterogeneity across the 8 hemispheric groups (Friedman p) ===")
    t = het[het.metric.isin(CORE) & (het.pair != "Geo vs Word")].pivot_table(
        index=["metric", "pair"], columns="space", values="p")
    print(t.round(3).to_string())
    print("\n=== Agreement of the regional profile between spaces (Spearman across 8 groups) ===")
    print(prof[prof.pair != "Geo vs Word"].round(3).to_string(index=False))
    g = stats[(stats.region == s5.GLOBAL) & (stats.metric == "dfa_alpha") & (stats.pair != "Geo vs Word")]
    print("\nReading: compare the whole-array and whole-cortex rows first. If the overall effects agree and "
          "neither space shows regional structure (Friedman n.s.), source space adds no spatial discrimination "
          "for these data. Regional structure present in only one space is reported as a difference between "
          "representations; it counts as an advantage of source space only if the resolution analysis supports "
          "those lobes (stage 0b).")


def forest_compare(stats, metric, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [s5.GLOBAL] + [f"{l}-{h}" for l in SHARED for h in ("lh", "rh")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, (_, _, label) in zip(axes, s5.PAIRS):
        for k, (sp, col, off) in enumerate((("source", "C0", -0.12), ("sensor", "C1", 0.12))):
            t = stats[(stats.space == sp) & (stats.metric == metric) & (stats.pair == label)].set_index("region")
            for i, reg in enumerate(order):
                if reg in t.index:
                    r = t.loc[reg]
                    ax.plot([r.g_lo, r.g_hi], [i + off] * 2, color=col, lw=1.3)
                    ax.plot(r.g, i + off, "o", color=col, ms=5, label=sp if i == 0 else None)
        ax.axvline(0, color="grey", lw=0.8); ax.set_title(label)
        ax.set_xlabel("Hedges' g (negative = higher in the second condition)")
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(["whole array / cortex"] + order[1:])
    axes[0].invert_yaxis(); axes[0].legend(loc="lower left")
    fig.suptitle(f"{metric}: source space (blue) vs scalp sensors (orange), same participants and conditions")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def compare(args):
    src = pd.read_csv(op.join(args.source, "lobar_metrics_long.csv"), dtype={"subject": str})
    sen = pd.read_csv(op.join(args.sensor, "sensor_lobar_metrics_long.csv"), dtype={"subject": str})
    stats, het, prof = compare_spaces(src, sen, CORE, args.n_boot)
    stats.to_csv(op.join(args.sensor, "sensor_vs_source_stats.csv"), index=False)
    het.to_csv(op.join(args.sensor, "sensor_vs_source_heterogeneity.csv"), index=False)
    prof.to_csv(op.join(args.sensor, "sensor_vs_source_profile.csv"), index=False)
    for m in CORE:
        forest_compare(stats, m, op.join(args.sensor, f"compare_{m}.png"))
    report(stats, het, prof)
    print(f"\nFiles in {args.sensor}/: sensor_vs_source_stats.csv, ..._heterogeneity.csv, ..._profile.csv, compare_*.png")


# ======================================================================
# Self-test
# ======================================================================

def selftest():
    rng = np.random.default_rng(0)
    print("1. sensor grouping on Neuroscan-style names")
    names = ["Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8", "FC1", "FC2", "C3", "Cz", "C4", "CP1", "CP2",
             "T7", "T8", "FT9", "FT10", "TP9", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO3", "PO4", "O1", "Oz", "O2",
             "M1", "M2", "CB1", "CB2"]
    pos = standard_positions()
    present = [n for n in names if n in pos]
    print(f"   {len(present)} of {len(names)} names have positions; without: {sorted(set(names) - set(present))}")
    g = sensor_groups(present, pos)
    print("   groups:", {k: [present[i] for i in v][:4] + (["..."] if len(v) > 4 else []) for k, v in g.items() if k in
          ("frontal-lh", "occipital-rh", "temporal-lh", ALL_SENSORS)})
    assert "CB1" not in present and "M1" in [present[i] for i in g[ALL_SENSORS]]
    print("   (channels without a standard scalp position, e.g. the cerebellar CB1/CB2, are left out of the sensor "
          "analysis; the mastoid channels M1/M2 stay in the whole array and in no lobe)")
    print("   temporal-lh:", [present[i] for i in g["temporal-lh"]], "| temporal-rh:", [present[i] for i in g["temporal-rh"]])

    print("2. extraction plumbing on synthetic EEG")
    L = 8000
    eeg = [rng.standard_normal((len(present), L)) * 1e-5 for _ in range(3)]
    res = analyse_condition_sensors(eeg, present, pos, n_jobs=1)
    print("   groups analysed:", [r["region"] for r in res][:6], "...  dfa:", [round(r["dfa_alpha"], 2) for r in res][:4],
          "| mr_m present:", all("mr_m" in r for r in res))

    print("3. comparison on constructed tables")
    def table(effect, occ_extra, space_shift=0.0):
        rows = []
        regions = [s5.GLOBAL] + [f"{l}-{h}" for l in SHARED for h in ("lh", "rh")] + SHARED
        for s in range(15):
            sh = 0.03 * rng.standard_normal()
            for reg in regions:
                for cond, add in (("resting", 0.0), ("task_geo", effect), ("task_word", effect)):
                    extra = occ_extra if (reg.startswith("occipital") and cond != "resting") else 0.0
                    rows.append({"subject": f"{s:03d}", "condition": cond, "region": reg,
                                 "dfa_alpha": 0.88 + add + extra + sh + space_shift + 0.04 * rng.standard_normal(),
                                 "hurst_H": 0.72 + 0.04 * (add > 0) + sh * 0.1 + 0.01 * rng.standard_normal(),
                                 "autocorr_decay": 12 + 30 * (add > 0) + 3 * rng.standard_normal(),
                                 "mr_m": 0.9 + 0.06 * (add > 0) + 0.01 * rng.standard_normal()})
        return pd.DataFrame(rows)
    for label, src_t, sen_t in (("same homogeneous effect in both", table(0.15, 0.0), table(0.15, 0.0)),
                                ("sensors have an occipital excess that source space lacks", table(0.15, 0.0), table(0.15, 0.15))):
        stats, het, prof = compare_spaces(src_t, sen_t, ["dfa_alpha"], n_boot=200)
        d = stats[(stats.region == s5.GLOBAL) & (stats.pair == "Rest vs Geo")].set_index("space").g.round(2).to_dict()
        h = het[(het.pair == "Rest vs Geo")].set_index("space").p.round(3).to_dict()
        p = prof[prof.pair == "Rest vs Geo"].spearman_rho.round(2).tolist()
        print(f"   {label}: global g {d}; Friedman p {h}; profile rho {p}")
    stats, het, prof = compare_spaces(src_t, sen_t, ["dfa_alpha"], n_boot=100)
    forest_compare(stats, "dfa_alpha", "/tmp/compare_selftest.png")
    print("   figure: /tmp/compare_selftest.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--subjects", nargs="+", default=None)
    e.add_argument("--n-jobs", type=int, default=4)
    e.add_argument("--output", default="stage6_sensor_results")
    c = sub.add_parser("compare")
    c.add_argument("--source", default="stage5_lobar_results")
    c.add_argument("--sensor", default="stage6_sensor_results")
    c.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"extract": extract, "compare": compare}.get(args.cmd, lambda a: selftest())(args)
