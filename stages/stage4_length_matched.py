#!/usr/bin/env python
# coding: utf-8
"""
stage4_length_matched.py
========================

The paper's main analysis compares a 120-s continuous resting recording with
task conditions made of three 47-s blocks. The two differ in length, in the
longest DFA scale (25% of the record: 30 s vs 11.75 s) and in the number of
spectral segments, all of which can bias exponent estimates. This script
re-analyses REST exactly like the task conditions: the first N task-length
blocks (N = floor(120 s / block length) = 2), analysed block-aware with the
same function and settings, thresholds taken from the data analysed.

Output: a copy of the combined results CSV in which only the resting rows
are replaced. It can be fed unchanged to the existing scripts:

    python stage4_length_matched.py --input criticality_results_voxel_v7/all_subjects_all_conditions_criticality.csv \
           --output criticality_results_voxel_v7_lengthmatched
    python criticality_voxel_statistics_v2.py \
           --input criticality_results_voxel_v7_lengthmatched/all_subjects_all_conditions_criticality.csv \
           --output criticality_statistics_v2_lengthmatched
    python criticality_equivalence.py \
           --input criticality_results_voxel_v7_lengthmatched/all_subjects_all_conditions_criticality.csv \
           --output criticality_statistics_v2_lengthmatched

Usage
-----
    python stage4_length_matched.py --n-jobs 8
    python stage4_length_matched.py --selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def rest_rows(sid, stc, region_map, block_len, n_blocks, sweep, n_jobs, pl):
    """Region-level metrics of the first n_blocks*block_len samples of rest,
    analysed as n_blocks contiguous blocks of block_len samples."""
    from joblib import Parallel, delayed
    data = np.ascontiguousarray(stc[:, :n_blocks * block_len])
    bl = [int(block_len)] * int(n_blocks)

    def one(name, info):
        r = pl.analyse_region(name, data[info["voxel_indices"], :], info["coords"], bl,
                              threshold_sweep=sweep)
        r["subject"], r["condition"] = sid, "resting"
        r["n_blocks"], r["block_lengths"] = len(bl), ";".join(str(b) for b in bl)
        return r

    rows = Parallel(n_jobs=n_jobs)(delayed(one)(n, i) for n, i in region_map.items())
    return pd.DataFrame(rows)


def replace_resting(original, new_rest):
    """Original combined table with its resting rows replaced; columns and
    order are kept, so downstream scripts see an identical schema."""
    keep = original[original["condition"] != "resting"]
    new = new_rest.reindex(columns=original.columns)
    out = pd.concat([new, keep], ignore_index=True)
    return out.sort_values(["subject", "condition", "region"], kind="stable").reset_index(drop=True)


def run(args):
    import criticality_voxel_pipeline_v7 as pl
    os.makedirs(args.output, exist_ok=True)
    orig = pd.read_csv(args.input, dtype={"subject": str})
    parts = []
    for sid in pl.SUBJECT_IDS:
        lens = []
        for c in ("task_geo", "task_word"):
            lens += np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
        L = int(min(lens))
        stc, coords, times, region_map, bl = pl.load_subject_voxel_data(sid, "resting")
        n_blocks = stc.shape[1] // L
        df = rest_rows(sid, stc, region_map, L, n_blocks, pl.THRESHOLD_K_SWEEP, args.n_jobs, pl)
        parts.append(df)
        print(f"  {sid}: rest analysed as {n_blocks} blocks of {L} samples "
              f"({stc.shape[1] - n_blocks * L} samples discarded)", flush=True)
    new_rest = pd.concat(parts, ignore_index=True)
    out = replace_resting(orig, new_rest)
    path = op.join(args.output, "all_subjects_all_conditions_criticality.csv")
    out.to_csv(path, index=False)
    # side-by-side summary of what changed
    def wmean(d, m):
        return d.groupby("subject").apply(lambda g: np.average(g[m][g[m].notna()],
                                          weights=g["n_voxels"][g[m].notna()])).mean()
    print("\nResting means (voxel-weighted, across subjects): 120 s original -> length-matched")
    o = orig[orig.condition == "resting"]
    for m in ["dfa_alpha", "hurst_H", "spectral_beta", "autocorr_decay", "susceptibility",
              "eig_largest", "av_dur_mean", "cv"]:
        print(f"  {m:16s} {wmean(o, m):10.3f} -> {wmean(new_rest, m):10.3f}")
    print(f"\nWrote {path}")


def selftest():
    import types
    import criticality_validation_v3 as v
    import criticality_voxel_pipeline_v7 as pl
    hm = v.build_head_model("sphere", grid_mm=20.0, n_pseudo_regions=12, n_coarse=4, n_sensor_clusters=4)
    net = v.build_network(hm["pos"], 30.0)
    v.MODEL.update(tau_ms=10.0, source_snr=3.0, sensor_snr=10.0, sensor_lowpass_hz=120.0)
    sim = v.run_condition(hm, net, 0.85, n_blocks=1, block_s=36.0, seed=2)          # "rest": 36 s
    L = 14000
    rm = {k: {"voxel_indices": v_["voxel_indices"], "coords": hm["pos"][v_["voxel_indices"]]}
          for k, v_ in hm["region_map"].items()}
    new = rest_rows("001", sim["S"], rm, L, 2, [1.5, 2.5], 1, pl)
    print(f"rest analysed as 2 blocks of {L}: {len(new)} regions; block_lengths column = {new['block_lengths'].iloc[0]}")
    # direct check: the metrics equal a direct call on the same slice
    k0 = next(iter(rm))
    direct = pl.analyse_region(k0, sim["S"][rm[k0]["voxel_indices"], :2 * L], rm[k0]["coords"], [L, L],
                               threshold_sweep=[1.5, 2.5])
    row = new[new.region == k0].iloc[0]
    same = all(np.isclose(direct[c], row[c], equal_nan=True) for c in ("dfa_alpha", "hurst_H", "autocorr_decay", "sigma"))
    print(f"metrics identical to a direct block-aware call on the first {2 * L} samples: {same}")
    # schema: replacing rest in a table keeps columns, order and the non-rest rows
    orig = pd.DataFrame({"region": ["a", "b", "a", "b"], "subject": ["001"] * 4,
                         "condition": ["resting", "resting", "task_geo", "task_geo"],
                         "dfa_alpha": [0.8, 0.9, 1.0, 1.1], "n_voxels": [3, 4, 3, 4], "extra": [1, 2, 3, 4]})
    nr = pd.DataFrame({"region": ["a", "b"], "subject": ["001"] * 2, "condition": ["resting"] * 2,
                       "dfa_alpha": [0.95, 0.97], "n_voxels": [3, 4]})
    out = replace_resting(orig, nr)
    print("replace_resting keeps schema:", list(out.columns) == list(orig.columns),
          "| task rows untouched:", out[out.condition == "task_geo"]["dfa_alpha"].tolist() == [1.0, 1.1],
          "| rest replaced:", out[out.condition == "resting"]["dfa_alpha"].tolist() == [0.95, 0.97])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="criticality_results_voxel_v7/all_subjects_all_conditions_criticality.csv")
    ap.add_argument("--output", default="criticality_results_voxel_v7_lengthmatched")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
