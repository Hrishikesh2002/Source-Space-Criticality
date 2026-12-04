#!/usr/bin/env python
"""
Quick health check of criticality_validation_v3 outputs.
Usage:  python check_validation_outputs.py criticality_validation_v3_results
Prints a compact report (paste it back) instead of sending the large CSVs.
"""
import sys, os.path as op
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
M11 = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha",
       "av_dur_mean", "eig_largest", "eig_n_signal", "susceptibility", "cv",
       "autocorr_decay"]
d = sys.argv[1] if len(sys.argv) > 1 else "criticality_validation_v3_results"


def nan_report(path, label):
    if not op.exists(path):
        print(f"\n[{label}] not found: {path}")
        return
    df = pd.read_csv(path, usecols=lambda c: c in M11 + ["level", "region", "n_voxels",
                                                       "condition", "repeat"])
    print(f"\n========== {label}: {len(df)} rows ==========")
    print("conditions x repeats completed:")
    print(df.groupby("condition")["repeat"].nunique().to_string())
    print("\nunits per level:", df.groupby("level")["region"].nunique().to_dict())

    nan = df.groupby("level")[M11].apply(lambda g: g.isna().mean()).round(2)
    print("\nNaN fraction per level x metric (problem if large at truth/source):")
    print(nan.T.to_string())

    src = df[df["level"].isin(["truth", "source"])].copy()
    if len(src):
        src["size"] = pd.cut(src["n_voxels"], [0, 1, 2, 5, 1e9],
                             labels=["1 vox", "2 vox", "3-5 vox", ">5 vox"])
        by = src.groupby("size", observed=True)[M11].apply(lambda g: g.isna().mean()).round(2)
        print("\nNaN fraction at truth+source by region size "
              "(expected: NaNs concentrated in 1-2 voxel regions):")
        print(by.T.to_string())

    big = df[df["level"].isin(["truth", "source"]) & (df["n_voxels"] >= 3)]
    nb = big.groupby("level")[M11].apply(lambda g: g.isna().mean())
    bad = [(lv, m) for lv in nb.index for m in M11 if nb.loc[lv, m] > 0.3]
    print("\nFLAGGED (>30% NaN at truth/source among regions with >= 3 voxels; "
          "1-2 voxel regions cannot have an eigenspectrum):", bad if bad else "none")


nan_report(op.join(d, "experiment_D_metrics_long.csv"), "Experiment D long")
nan_report(op.join(d, "experiment_F_metrics_long.csv"), "Experiment F long")

p = op.join(d, "experiment_D_summary.csv")
if op.exists(p):
    s = pd.read_csv(p)
    print("\n========== D summary ==========")
    print("sensitivity to sigma (median per-unit Spearman rho):")
    print(s.pivot(index="metric", columns="level", values="median_rho_vs_sigma").round(2).to_string())
    for c in ("stim", "arousal"):
        print(f"\n{c}: shift as fraction of the sigma 0.80->1.00 change")
        print(s.pivot(index="metric", columns="level", values=f"shift_frac_{c}").round(2).to_string())
        col = f"sigma_equiv_{c}_status"
        if col in s:
            print(f"{c} sigma-equivalent status counts:", s[col].value_counts().to_dict())
    if "median_rho_with_truth" in s:
        f = s[s["median_rho_with_truth"].notna()]
        print("\nfidelity to regional ground truth:")
        print(f.pivot(index="metric", columns="level", values="median_rho_with_truth").round(2).to_string())

p = op.join(d, "experiment_D_shuffle.csv")
if op.exists(p):
    sh = pd.read_csv(p)
    print("\n========== D shuffle control (slow-scale DFA excess, mean over repeats) ==========")
    print(sh.pivot_table(index="condition", columns="level", values="dfa_slow_excess").round(3).to_string())
    print("NaN fraction:", sh[["dfa_fast", "dfa_slow", "dfa_slow_shuffled"]].isna().mean().round(2).to_dict())

p = op.join(d, "experiment_F_discrimination.csv")
if op.exists(p):
    di = pd.read_csv(p)
    print("\n========== F discrimination ==========")
    print("detection AUC (mean of patches A,B; 0.5 = chance):")
    print(di[di.test == "detection_auc"].pivot_table(index="metric", columns="level", values="value").round(2).to_string())
    print("\nwhich-patch accuracy (chance 0.5):")
    print(di[di.test == "which_patch_accuracy"].pivot_table(index="metric", columns="level", values="value").round(2).to_string())

p = op.join(d, "experiment_F_spillover.csv")
if op.exists(p):
    sp = pd.read_csv(p)
    print("\n========== F spillover, DFA (outside / inside patch) ==========")
    print(sp[sp.metric == "dfa_alpha"].pivot_table(index="dist_bin_mm", columns="level",
                                                   values="spill_ratio").round(2).to_string())
    if "leak_excess" in sp:
        keep = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha", "eig_largest"]
        s2 = sp[(sp.level == "source") & sp.metric.isin(keep)]
        print("\nleakage excess at source level (extra change beyond the true network's, "
              "in units of the true inside-patch change; 0 = no leakage):")
        print(s2.pivot_table(index="metric", columns="dist_bin_mm", values="leak_excess").round(2).to_string())
        print("\nattenuation inside patch (reconstructed / true inside change; 1 = faithful):")
        print(s2.groupby("metric")["attenuation_inside"].mean().round(2).to_string())
    print("units per distance bin:", sp[sp.metric == "dfa_alpha"].groupby("dist_bin_mm")["n_units"].max().to_dict())

p = op.join(d, "calibration_grid.csv")
if op.exists(p):
    g = pd.read_csv(p)
    print("\n========== calibration ==========")
    b = g.loc[g["loss_resting"].idxmin()]
    keys = [k for k in ["tau_ms", "source_snr", "sensor_snr", "lowpass"] if k in g]
    print("best:", b[keys + ["sigma", "loss_resting"]].to_dict())
    same = g[np.logical_and.reduce([g[k] == b[k] for k in keys])]
    print(same[["sigma", "loss_resting", "loss_task_geo", "loss_task_word"]].round(3).to_string(index=False))
    print(b.drop(["loss_resting", "loss_task_geo", "loss_task_word"]).round(3).to_string())
