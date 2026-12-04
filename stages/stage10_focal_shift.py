#!/usr/bin/env python
# coding: utf-8
"""
stage10_focal_shift.py
======================

Matched focal-shift simulation (E1').

Reviewer 1 (points 1, 3, 6) asks whether leakage could explain the spatial
breadth of the rest-to-task change, and for regional ground truths and a test
of spatially restricted changes. The question is answered with the same
machinery as the real data:

  * the calibrated branching-network model on the real fsaverage source grid
    and the real atlas (the same 1821 dipoles and regions as the pipeline),
    forward-projected, noise-added and reconstructed with the pipeline's
    inverse;
  * 15 simulated participants, each with a baseline condition (sigma 0.80
    everywhere, the model-based estimate for rest) and a shifted condition
    (sigma 0.95, the estimate for task) that is applied
        - globally                         ("global"),
        - to one lobe-sized patch only     ("occipital", "frontal",
                                            "temporal_lh"; 35 mm radius);
  * the SAME region-by-region screen as in stage 9 (paired t, BH, exact
    max-T across regions), applied to the cortical regions, plus the lobar
    heterogeneity test of stage 5.

Regional ground truth is explicit: a region is INSIDE a patch if at least
half of its voxels are, and every region has a distance to the patch centre.

Summary statistics, computed identically for simulations and real data
  * share of regions flagged (BH, max-T), inside and outside the patch;
  * median effect size inside and outside;
  * gradient statistic: Spearman rho between a region's effect and its
    closeness to the patch centre (about 0 for a uniform change, positive for
    a focal one);
  * Friedman heterogeneity across the 12 hemispheric lobe groups.

Decision rule (fixed before the run): leakage of a focal shift is rejected as
the explanation of the observed breadth if, in every focal scenario, the share
of OUTSIDE regions flagged is clearly below the observed share and the
gradient statistic is clearly positive, while the real data show a
near-uniform profile (|gradient| small) like the global scenario. If a focal
scenario reproduces the observed breadth and flat profile, we say so and the
breadth cannot be attributed to a global change.

Added in the third version
--------------------------
  * scalp-level screen: the same metrics on the electrode clusters of the simulated
    scalp signals (k-means clusters of electrode positions, the rectified-threshold rule
    of the real sensor analysis), analysed with the same paired tests;
  * a participant-bootstrap classification: how often would an experiment with this
    design be classified as "widespread" (at least 80% of the units flagged, BH), for
    source units and for scalp clusters, in every scenario. This is the test of whether
    source-space analysis discriminates a focal from a widespread change better than the
    scalp signals;
  * --mismatch: the simulated scalp signals are generated with a perturbed lead field
    (source-position blur, electrode-position blur, electrode gain error), while the
    inverse keeps the nominal lead field, to avoid the "inverse crime" of generating and
    inverting with the same model.

Usage
-----
    python stage10_focal_shift.py simulate --params <calibrated.json> --n-jobs 8
    python stage10_focal_shift.py analyse \
        --real-screen stage9_region_screen/region_screen.csv \
        --real-het stage5_lobar_results/lobar_heterogeneity_friedman.csv
    python stage10_focal_shift.py selftest
"""

import argparse
import json
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
import criticality_validation_v3 as v
import criticality_voxel_pipeline_v7 as pl
import stage0b_gate as g
import stage5_lobar as s5
import stage9_region_screen as s9

SIG_BG, SIG_SHIFT, RADIUS_MM = 0.80, 0.95, 35.0
METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay"]
CALIBRATED = dict(tau_ms=10.0, source_snr=3.0, sensor_snr=10.0, sensor_lowpass_hz=120.0, line_noise_db=7.8,
                  sensor_floor_db=-56.9)


def norm(name):
    return str(name).replace("-", "_")


# ----------------------------------------------------------------------
# Geometry, ground truth
# ----------------------------------------------------------------------

def region_sets(hm, mode):
    """cortical regions (real atlas) or all regions (sphere test), and lobe groups"""
    rm = hm["region_map"]
    if mode == "fsaverage":
        regions = {k: np.asarray(x["voxel_indices"], int) for k, x in rm.items() if g.lobe_hemi(k)[0] is not None}
        grp = s5.build_groups(rm, hm["pos"])
        groups = {k: x["voxel_indices"] for k, x in grp.items() if k.endswith(("-lh", "-rh")) or k == s5.GLOBAL}
    else:
        regions = {k: np.asarray(x["voxel_indices"], int) for k, x in rm.items() if len(x["voxel_indices"]) >= 3}
        groups = {k: np.asarray(x["voxel_indices"], int) for k, x in hm["coarse_map"].items()}
        groups[s5.GLOBAL] = np.arange(hm["n"])
    return regions, groups


def scenario_centres(hm, mode):
    pos, rm = hm["pos"], hm["region_map"]
    if mode != "fsaverage":
        c = v.pick_patch_centres(pos)
        return {"A": c[0], "B": c[1]}
    def centre(lobe, hemi=None):
        idx = []
        for k, x in rm.items():
            l, h = g.lobe_hemi(k)
            if l == lobe and (hemi is None or h == hemi):
                idx.append(np.asarray(x["voxel_indices"], int))
        idx = np.unique(np.concatenate(idx))
        cen = pos[idx].mean(axis=0)
        return int(idx[np.argmin(np.linalg.norm(pos[idx] - cen, axis=1))])
    return {"occipital": centre("occipital"), "frontal": centre("frontal"), "temporal_lh": centre("temporal", "lh")}


def patch_info(hm, regions, centres):
    pos = hm["pos"]
    info = {"centroid": {norm(k): pos[i].mean(axis=0).tolist() for k, i in regions.items()},
            "n_voxels": {norm(k): int(len(i)) for k, i in regions.items()}, "scenario": {}}
    for sc, c in centres.items():
        d = np.linalg.norm(pos - pos[c], axis=1) * 1000.0
        mask = d <= RADIUS_MM
        info["scenario"][sc] = {
            "sensor_sensitivity": sensor_sensitivity(hm, mask),
            "centre": pos[c].tolist(), "patch_voxels": int(mask.sum()),
            "inside_fraction": {norm(k): float(mask[i].mean()) for k, i in regions.items()},
            "distance_mm": {norm(k): float(np.linalg.norm(pos[i].mean(axis=0) - pos[c]) * 1000.0) for k, i in regions.items()}}
    return info


# ----------------------------------------------------------------------
# Forward-model mismatch (avoids generating and inverting with the same lead field)
# ----------------------------------------------------------------------

def mismatched_gain(hm, src_mm=10.0, sens_mm=10.0, gain_sd=0.15, seed=11):
    """Emulated forward-model error: (i) each source's lead field is a Gaussian blur (src_mm) of the nominal
    lead fields of its neighbours, i.e. a position error of the dipole model; (ii) each electrode's row is a
    Gaussian blur (sens_mm) of neighbouring electrodes, i.e. an electrode-position error; (iii) log-normal
    electrode gain error (gain_sd). Rows of both kernels are normalised, so amplitudes are preserved."""
    G = np.asarray(hm["G_fixed"], float)
    pos, spos = np.asarray(hm["pos"], float), np.asarray(hm["sensor_pos"], float)
    def kernel(x, mm):
        d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        W = np.exp(-d2 / (2.0 * (mm / 1000.0) ** 2))
        return W / W.sum(axis=1, keepdims=True)
    G2 = G @ kernel(pos, src_mm).T
    G2 = kernel(spos, sens_mm) @ G2
    rng = np.random.default_rng(seed)
    G2 = np.exp(rng.normal(0.0, gain_sd, size=(G2.shape[0], 1))) * G2
    return G2


def sensor_sensitivity(hm, mask):
    """RMS lead-field amplitude from the patch dipoles into each sensor cluster (a physical 'closeness' for scalp units)"""
    G = np.asarray(hm["G_fixed"], float)
    out = {}
    for name, x in hm["sensor_cluster_map"].items():
        idx = np.asarray(x["voxel_indices"], int)
        out[name] = float(np.sqrt((G[np.ix_(idx, np.where(mask)[0])] ** 2).mean()))
    return out


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------

def simulate(args):
    mode = args.head
    if args.params:
        v.MODEL.update(json.load(open(args.params)))
    else:
        v.MODEL.update(CALIBRATED)
    print("model:", {k: v.MODEL[k] for k in ("tau_ms", "source_snr", "sensor_snr", "sensor_lowpass_hz")}, flush=True)
    hm = v.build_head_model(mode, **({"grid_mm": args.grid_mm, "n_pseudo_regions": 12, "n_coarse": 6, "n_sensor_clusters": 4}
                                    if mode == "sphere" else {}))
    net = v.build_network(hm["pos"], conn_radius_mm=args.conn_radius_mm)
    regions, groups = region_sets(hm, mode)
    centres = scenario_centres(hm, mode)
    os.makedirs(op.join(args.output, "parts"), exist_ok=True)
    info = patch_info(hm, regions, centres)
    json.dump(info, open(op.join(args.output, "patch_info.json"), "w"))
    print(f"{len(regions)} regions, {len(groups)} groups; patches: " +
          ", ".join(f"{k} ({info['scenario'][k]['patch_voxels']} dipoles)" for k in centres), flush=True)
    scen = list(centres) + ["global"]
    if args.scenarios:
        scen = [s for s in scen if s in args.scenarios]
    masks = {k: np.linalg.norm(hm["pos"] - hm["pos"][c], axis=1) <= RADIUS_MM / 1000.0 for k, c in centres.items()}
    hm_gen = hm
    if args.mismatch:
        hm_gen = dict(hm)
        hm_gen["G_fixed"] = mismatched_gain(hm, args.mm_src, args.mm_sens, args.mm_gain)
        print(f"forward-model mismatch ON (source blur {args.mm_src} mm, electrode blur {args.mm_sens} mm, gain sd {args.mm_gain}); "
              "scalp signals generated with the perturbed lead field, inverse uses the nominal one", flush=True)
    for pid in range(args.pid_start, args.pid_end):
        out = op.join(args.output, "parts", f"p{pid:02d}.csv")
        if op.exists(out):
            print(f"[skip] participant {pid}"); continue
        rows = []
        for ci, cond in enumerate(["baseline"] + scen):
            sig = np.full(hm["n"], SIG_BG)
            if cond == "global":
                sig[:] = SIG_SHIFT
            elif cond in masks:
                sig[masks[cond]] = SIG_SHIFT
            sim = v.run_condition(hm_gen, net, sigma=sig, n_blocks=args.n_blocks, block_s=args.block_s,
                                  seed=700000 + 1000 * pid + ci)
            blocks = sim["block_lengths"]
            for name, idx in regions.items():
                r = pl.analyse_region(norm(name), np.ascontiguousarray(sim["S"][idx]), hm["pos"][idx], blocks)
                r.update(participant=pid, condition=cond, level="region"); rows.append(r)
            for name, idx in groups.items():
                r = pl.analyse_region(name, np.ascontiguousarray(sim["S"][idx]), hm["pos"][idx], blocks)
                r.update(participant=pid, condition=cond, level="group"); rows.append(r)
            sens = v.analyse_levels(hm, sim, ["sensor_cluster", "sensor_global"], n_jobs=1)
            for r in sens.to_dict("records"):
                r.update(participant=pid, condition=cond, level="sensor" if r["level"] == "sensor_cluster" else "sensor_global")
                rows.append(r)
            del sim
            print(f"  participant {pid} {cond} done", flush=True)
        pd.DataFrame(rows)[["participant", "condition", "level", "region", "n_voxels"] + METRICS].to_csv(out, index=False)


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

def paired_screen(base, scen, metric):
    """base, scen: wide DataFrames (participant x region). Returns per-region stats."""
    regs = base.columns.intersection(scen.columns)
    A, B = base[regs], scen[regs]
    D = (B - A).values
    complete = np.isfinite(D).all(axis=0)
    t_abs, p_adj = np.full(len(regs), np.nan), np.full(len(regs), np.nan)
    if complete.sum() >= 2:
        t_abs[complete], p_adj[complete] = s9.maxt_adjusted(D[:, complete])
    rows = []
    for j, r in enumerate(regs):
        ok = np.isfinite(A[r].values) & np.isfinite(B[r].values)
        if ok.sum() < 5:
            continue
        a, b = A[r].values[ok], B[r].values[ok]
        t, p = sp_stats.ttest_rel(b, a)
        rows.append({"region": r, "delta": (b - a).mean(), "g": s9.hedges_g_ab(a, b), "p": p, "p_maxT": p_adj[j]})
    out = pd.DataFrame(rows)
    ok = np.isfinite(out["p"].values)
    q = np.full(len(out), np.nan)
    if ok.any():
        q[ok] = sp_stats.false_discovery_control(out["p"].values[ok], method="bh")
    out["q"] = q
    return out


def gradient(g_vals, dist):
    """Spearman rho between effect strength (-g) and closeness (-distance)"""
    return sp_stats.spearmanr(-np.asarray(g_vals), -np.asarray(dist))[0]


def load_long(out):
    parts = [pd.read_csv(op.join(out, "parts", f)) for f in sorted(os.listdir(op.join(out, "parts"))) if f.endswith(".csv")]
    return pd.concat(parts, ignore_index=True)


def wide(df, level, cond, metric):
    d = df[(df.level == level) & (df.condition == cond)]
    return d.pivot_table(index="participant", columns="region", values=metric)


def summarise(long, info, real_screen=None, real_het=None, metrics=("dfa_alpha",)):
    sc_names = [c for c in long.condition.unique() if c != "baseline"]
    rows, lines = [], []
    for metric in metrics:
        base_r = wide(long, "region", "baseline", metric)
        base_g = wide(long, "group", "baseline", metric)
        for sc in sc_names:
            res = paired_screen(base_r, wide(long, "region", sc, metric), metric)
            if sc == "global":
                cen_list = list(info["scenario"])
                dist = {c: res.region.map(info["scenario"][c]["distance_mm"]) for c in cen_list}
                inside = pd.Series(False, index=res.index)
                grad = np.nanmean([gradient(res.g.values, dist[c].values) for c in cen_list])
            else:
                inside = res.region.map(info["scenario"][sc]["inside_fraction"]) >= 0.5
                grad = gradient(res.g.values, res.region.map(info["scenario"][sc]["distance_mm"]).values)
            up_bh = (res.q < .05) & (res.delta > 0); up_mt = (res.p_maxT < .05) & (res.delta > 0)
            out = ~inside
            dg = wide(long, "group", sc, metric) - base_g
            hem = [c for c in dg.columns if c.endswith(("-lh", "-rh"))] or [c for c in dg.columns if c != s5.GLOBAL]
            fried = sp_stats.friedmanchisquare(*[dg[c].dropna().values for c in hem])[1] if len(hem) >= 3 else np.nan
            rows.append(dict(metric=metric, scenario=sc, n_regions=len(res), n_inside=int(inside.sum()), n_outside=int(out.sum()),
                             outside_flag_bh=100 * up_bh[out].mean() if out.any() else np.nan,
                             outside_flag_maxT=100 * up_mt[out].mean() if out.any() else np.nan,
                             inside_flag_bh=100 * up_bh[inside].mean() if inside.any() else np.nan,
                             median_g_inside=res.g[inside].median() if inside.any() else np.nan,
                             median_g_outside=res.g[out].median(), gradient_rho=grad, friedman_p=fried))
        if real_screen is not None:
            rs = real_screen[(real_screen.metric == metric) & (real_screen.pair.isin(["Rest vs Geo", "Rest vs Word"]))]
            for pair, gg in rs.groupby("pair"):
                gg = gg.assign(region=gg.region.map(norm))
                grads = {c: gradient(gg.g.values, gg.region.map(info["scenario"][c]["distance_mm"]).values)
                         for c in info["scenario"] if gg.region.map(info["scenario"][c]["distance_mm"]).notna().all()}
                rows.append(dict(metric=metric, scenario=f"REAL {pair}", n_regions=len(gg), n_inside=np.nan, n_outside=len(gg),
                                 outside_flag_bh=100 * ((gg.q < .05) & (gg.delta > 0)).mean(),
                                 outside_flag_maxT=100 * ((gg.p_maxT < .05) & (gg.delta > 0)).mean(), inside_flag_bh=np.nan,
                                 median_g_inside=np.nan, median_g_outside=gg.g.median(),
                                 gradient_rho=np.nanmean(list(grads.values())) if grads else np.nan,
                                 friedman_p=(real_het[(real_het.metric == metric) & (real_het.pair == pair)].p.iloc[0]
                                             if real_het is not None and len(real_het[(real_het.metric == metric) & (real_het.pair == pair)]) else np.nan)))
    return pd.DataFrame(rows)


def distance_table(long, info, metric="dfa_alpha"):
    base = wide(long, "region", "baseline", metric)
    out = []
    for sc in [c for c in long.condition.unique() if c not in ("baseline", "global")]:
        res = paired_screen(base, wide(long, "region", sc, metric), metric)
        res["dist"] = res.region.map(info["scenario"][sc]["distance_mm"])
        res["bin"] = pd.cut(res.dist, [-1, 25, 50, 75, 100, 1000], labels=["0-25", "25-50", "50-75", "75-100", ">100"])
        t = res.groupby("bin").apply(lambda d: pd.Series({"regions": len(d), "median_g": d.g.median(),
                                                          "flagged_BH_%": 100 * ((d.q < .05) & (d.delta > 0)).mean()}))
        t.insert(0, "scenario", sc)
        out.append(t.reset_index())
    return pd.concat(out)


def figure(long, info, path, real_screen=None, metric="dfa_alpha"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scs = [c for c in long.condition.unique() if c not in ("baseline", "global")]
    fig, ax = plt.subplots(1, len(scs) + 1, figsize=(4.3 * (len(scs) + 1), 4.2), sharey=True)
    base = wide(long, "region", "baseline", metric)
    for a, sc in zip(ax, scs):
        res = paired_screen(base, wide(long, "region", sc, metric), metric)
        a.scatter(res.region.map(info["scenario"][sc]["distance_mm"]), res.g, s=14, c="C0", label="simulated focal shift")
        if real_screen is not None:
            rs = real_screen[(real_screen.metric == metric) & (real_screen.pair == "Rest vs Word")].copy()
            rs["region"] = rs.region.map(norm)
            a.scatter(rs.region.map(info["scenario"][sc]["distance_mm"]), rs.g, s=14, c="C3", alpha=.6, label="real, Rest vs WORD")
        a.set_title(f"focal shift: {sc}"); a.set_xlabel("distance of region from patch centre (mm)")
    res = paired_screen(base, wide(long, "region", "global", metric), metric)
    ref = scs[0]
    ax[-1].scatter(res.region.map(info["scenario"][ref]["distance_mm"]), res.g, s=14, c="C2", label="simulated global shift")
    if real_screen is not None:
        ax[-1].scatter(rs.region.map(info["scenario"][ref]["distance_mm"]), rs.g, s=14, c="C3", alpha=.6)
    ax[-1].set_title(f"global shift (distance from {ref} centre)"); ax[-1].set_xlabel("distance (mm)")
    ax[0].set_ylabel("Hedges' g (negative = higher in shifted condition)"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)



# ----------------------------------------------------------------------
# Source versus scalp: can the screen tell a focal change from a widespread one?
# ----------------------------------------------------------------------

def classify(base, scen, thr=0.8, n_boot=1000, seed=3):
    """participant bootstrap: share of units flagged (BH, task higher) and how often an experiment of this design
    would be classified as 'widespread' (share >= thr)"""
    regs = base.columns.intersection(scen.columns)
    A, B = base[regs].values, scen[regs].values
    ok = np.isfinite(A).all(axis=0) & np.isfinite(B).all(axis=0)
    D = (B - A)[:, ok]
    n, k = D.shape
    rng = np.random.default_rng(seed)
    shares = np.zeros(n_boot)
    for b in range(n_boot):
        d = D[rng.integers(0, n, n)]
        m, sd = d.mean(axis=0), d.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = m / (sd / np.sqrt(n))
        p = 2 * sp_stats.t.sf(np.abs(t), n - 1)
        p = np.where(np.isfinite(p), p, 1.0)
        q = sp_stats.false_discovery_control(p, method="bh")
        shares[b] = ((q < 0.05) & (m > 0)).mean()
    return 100.0 * (shares >= thr).mean(), shares, k


def scalp_summary(long, info, metrics=("dfa_alpha", "hurst_H", "autocorr_decay"), thr=0.8, n_boot=1000):
    rows = []
    if not (long.level == "sensor").any():
        return pd.DataFrame()
    scen = [c for c in long.condition.unique() if c != "baseline"]
    for metric in metrics:
        b_src, b_sen = wide(long, "region", "baseline", metric), wide(long, "sensor", "baseline", metric)
        b_grp, b_all = wide(long, "group", "baseline", metric), wide(long, "sensor_global", "baseline", metric)
        for sc in scen:
            s_src, s_sen = wide(long, "region", sc, metric), wide(long, "sensor", sc, metric)
            r_src, r_sen = paired_screen(b_src, s_src, metric), paired_screen(b_sen, s_sen, metric)
            f = lambda r: 100 * ((r.q < .05) & (r.delta > 0)).mean() if len(r) else np.nan
            rate_src, _, k_src = classify(b_src, s_src, thr, n_boot)
            rate_sen, _, k_sen = classify(b_sen, s_sen, thr, n_boot)
            if sc == "global":
                g_src = g_sen = np.nan
            else:
                g_src = gradient(r_src.g.values, r_src.region.map(info["scenario"][sc]["distance_mm"]).values)
                sens = r_sen.region.map(info["scenario"][sc].get("sensor_sensitivity", {}))
                g_sen = sp_stats.spearmanr(-r_sen.g.values, sens.values)[0] if sens.notna().all() and len(r_sen) >= 4 else np.nan
            ca = paired_screen(b_grp[[c for c in b_grp.columns if c == s5.GLOBAL]], wide(long, "group", sc, metric)[[s5.GLOBAL]], metric)
            sa = paired_screen(b_all, wide(long, "sensor_global", sc, metric), metric)
            rows.append(dict(metric=metric, scenario=sc, source_units=k_src, scalp_units=k_sen,
                             source_flagged=f(r_src), scalp_flagged=f(r_sen),
                             source_widespread_rate=rate_src, scalp_widespread_rate=rate_sen,
                             source_gradient=g_src, scalp_gradient=g_sen,
                             g_whole_cortex=ca.g.iloc[0] if len(ca) else np.nan, g_whole_array=sa.g.iloc[0] if len(sa) else np.nan))
    return pd.DataFrame(rows)


def figure_scalp(sm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [m for m in ("dfa_alpha", "hurst_H", "autocorr_decay") if m in set(sm.metric)]
    fig, ax = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), sharey=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, metrics):
        d = sm[sm.metric == m].set_index("scenario")
        order = [c for c in d.index if c != "global"] + (["global"] if "global" in d.index else [])
        x = np.arange(len(order))
        a.bar(x - 0.2, [d.loc[c, "source_flagged"] for c in order], 0.38, color="C3", label="source: units flagged (%)")
        a.bar(x + 0.2, [d.loc[c, "scalp_flagged"] for c in order], 0.38, color="0.55", label="scalp: units flagged (%)")
        for i, c in enumerate(order):
            a.text(i - 0.2, d.loc[c, "source_flagged"] + 2, f"{d.loc[c, 'source_widespread_rate']:.0f}", ha="center", fontsize=7, color="C3")
            a.text(i + 0.2, d.loc[c, "scalp_flagged"] + 2, f"{d.loc[c, 'scalp_widespread_rate']:.0f}", ha="center", fontsize=7, color="0.35")
        a.set_xticks(x); a.set_xticklabels([c.replace("_lh", "\n(left)") for c in order], fontsize=8)
        a.set_title({"dfa_alpha": "DFA exponent", "hurst_H": "Hurst exponent", "autocorr_decay": "Autocorrelation decay"}[m], fontsize=10)
        a.set_ylim(0, 118); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Units flagged, BH (%)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.text(0.5, -0.03, "Numbers above bars: percentage of bootstrap cohorts classified as 'widespread' (at least 80% of units flagged).", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def analyse(args):
    long = load_long(args.output)
    info = json.load(open(op.join(args.output, "patch_info.json")))
    real = pd.read_csv(args.real_screen) if args.real_screen and op.exists(args.real_screen) else None
    het = pd.read_csv(args.real_het) if args.real_het and op.exists(args.real_het) else None
    n = long.participant.nunique()
    print(f"{n} simulated participants; scenarios: {sorted(long.condition.unique())}")
    summ = summarise(long, info, real, het, metrics=METRICS)
    summ.to_csv(op.join(args.output, "focal_summary.csv"), index=False)
    dt = distance_table(long, info)
    dt.to_csv(op.join(args.output, "focal_distance_table.csv"), index=False)
    pd.set_option("display.width", 220)
    for metric in METRICS:
        print(f"\n=== {metric}: share of regions flagged and profile, simulated focal / global shifts vs real data ===")
        t = summ[summ.metric == metric][["scenario", "n_inside", "n_outside", "outside_flag_bh", "outside_flag_maxT",
                                         "inside_flag_bh", "median_g_inside", "median_g_outside", "gradient_rho", "friedman_p"]]
        print(t.round(2).to_string(index=False))
    print("\n=== DFA exponent: effect and detection by distance from the patch centre (simulated focal shifts) ===")
    print(dt.round(2).to_string(index=False))
    figure(long, info, op.join(args.output, "focal_vs_real.png"), real)
    sm = scalp_summary(long, info, n_boot=args.n_boot)
    if len(sm):
        sm.to_csv(op.join(args.output, "focal_scalp.csv"), index=False)
        figure_scalp(sm, op.join(args.output, "focal_source_vs_scalp.png"))
        print("\n=== Source versus scalp: share of units flagged (BH), and how often a cohort of this size would be classified as 'widespread' ===")
        print("(source units: cortical regions; scalp units: electrode clusters; widespread = at least 80% of units flagged)")
        print(sm[["metric", "scenario", "source_units", "scalp_units", "source_flagged", "scalp_flagged", "source_widespread_rate",
                  "scalp_widespread_rate", "source_gradient", "scalp_gradient", "g_whole_cortex", "g_whole_array"]].round(2).to_string(index=False))
        print("\nReading: a method discriminates a focal from a widespread change if the focal scenarios are rarely classified as 'widespread' while the "
              "global scenario nearly always is. Compare the two '_widespread_rate' columns: if the scalp rate for focal scenarios is as low as the source rate, "
              "source space has no advantage in discriminating focal from widespread changes in this model.")
    print("\nReading: 'outside_flag' is the share of regions OUTSIDE the patch that the screen flags; 'gradient_rho' is the "
          "Spearman correlation between a region's effect and its closeness to the patch centre (about 0 for a uniform "
          "change); 'friedman_p' tests heterogeneity across the 12 hemispheric lobe groups. Compare the REAL rows with "
          "the focal and global rows: a real profile that matches the global rows and not the focal rows rejects "
          "leakage of a focal shift as the explanation of the observed breadth.")
    print(f"\nFiles in {args.output}/: focal_summary.csv, focal_distance_table.csv, focal_vs_real.png, focal_scalp.csv, focal_source_vs_scalp.png")


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------

def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    print("1. analysis logic on constructed data: a focal shift decays with distance; a global shift does not")
    regions = [f"r{i}" for i in range(40)]
    dist_a = {r: float(20 + 6 * i) for i, r in enumerate(regions)}                      # 20 .. 254 mm from centre A
    info = {"scenario": {"A": {"distance_mm": dist_a, "inside_fraction": {r: float(dist_a[r] <= 35) for r in regions}},
                         "B": {"distance_mm": {r: dist_a[r][::-1] if False else 260 - dist_a[r] for r in regions},
                                "inside_fraction": {r: 0.0 for r in regions}}}}
    rows = []
    P = 15
    for p in range(P):
        sh = 0.03 * rng.standard_normal()
        for cond in ("baseline", "A", "global"):
            for i, r in enumerate(regions):
                eff = 0.0
                if cond == "global": eff = 0.15
                if cond == "A": eff = 0.18 * np.exp(-dist_a[r] / 40.0)
                rows.append(dict(participant=p, condition=cond, level="region", region=r, n_voxels=5,
                                 dfa_alpha=0.88 + eff + sh + 0.05 * rng.standard_normal(), hurst_H=.72, autocorr_decay=13.0))
            for k in range(12):
                eff = 0.0
                if cond == "global": eff = 0.15
                if cond == "A": eff = 0.18 * np.exp(-(20 + 20 * k) / 40.0)
                rows.append(dict(participant=p, condition=cond, level="group", region=f"g{k}-{'lh' if k % 2 else 'rh'}", n_voxels=20,
                                 dfa_alpha=0.88 + eff + sh + 0.03 * rng.standard_normal(), hurst_H=.72, autocorr_decay=13.0))
    long = pd.DataFrame(rows)
    summ = summarise(long, info, None, None, metrics=("dfa_alpha",))
    print(summ[["scenario", "n_outside", "outside_flag_bh", "outside_flag_maxT", "median_g_outside", "gradient_rho", "friedman_p"]].round(2).to_string(index=False))
    A = summ[summ.scenario == "A"].iloc[0]; G = summ[summ.scenario == "global"].iloc[0]
    print(f"   focal: gradient {A.gradient_rho:+.2f}, outside flagged {A.outside_flag_bh:.0f}%, Friedman p {A.friedman_p:.4f}   |   "
          f"global: gradient {G.gradient_rho:+.2f}, flagged {G.outside_flag_bh:.0f}%, Friedman p {G.friedman_p:.3f}")
    d = tempfile.mkdtemp(); figure(long, info, op.join(d, "f.png"))
    print("   figure written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--head", choices=["fsaverage", "sphere"], default="fsaverage")
    s.add_argument("--params", default=None, help="calibrated generative-model parameters (JSON, as used for D/F)")
    s.add_argument("--pid-start", type=int, default=0)
    s.add_argument("--pid-end", type=int, default=15)
    s.add_argument("--scenarios", nargs="+", default=None)
    s.add_argument("--n-blocks", type=int, default=3)
    s.add_argument("--block-s", type=float, default=47.0)
    s.add_argument("--conn-radius-mm", type=float, default=15.0)
    s.add_argument("--grid-mm", type=float, default=20.0)
    s.add_argument("--n-jobs", type=int, default=1)
    s.add_argument("--output", default="stage10_focal_results")
    s.add_argument("--mismatch", action="store_true", help="generate scalp signals with a perturbed lead field")
    s.add_argument("--mm-src", type=float, default=10.0, help="source-position blur (mm)")
    s.add_argument("--mm-sens", type=float, default=10.0, help="electrode-position blur (mm)")
    s.add_argument("--mm-gain", type=float, default=0.15, help="electrode gain error (log-normal sd)")
    a = sub.add_parser("analyse")
    a.add_argument("--output", default="stage10_focal_results")
    a.add_argument("--real-screen", default="stage9_region_screen/region_screen.csv")
    a.add_argument("--real-het", default="stage5_lobar_results/lobar_heterogeneity_friedman.csv")
    a.add_argument("--n-boot", type=int, default=1000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"simulate": simulate, "analyse": analyse}.get(args.cmd, lambda x: selftest())(args)


if __name__ == "__main__":
    main()
