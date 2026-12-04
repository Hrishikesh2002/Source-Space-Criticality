#!/usr/bin/env python
# coding: utf-8
"""
make_manuscript_figures.py
==========================

Result figures for the manuscript, built from analysis outputs that already exist
(no new analysis):

  fig_brain_<metric>.png      cortex-level glass-brain map of the rest-to-task change
                              of one metric, one disc per cortical region (centroid),
                              disc area proportional to the number of source voxels,
                              ring = significant under the max-T family-wise test.
  fig_subject_paired.png      every participant's whole-cortex DFA exponent, Hurst
                              exponent and autocorrelation decay in the three conditions
                              (voxel-count-weighted subject means), with group means
                              and 95% bootstrap intervals.
  fig_source_vs_sensor.png    effect sizes (Hedges' g, 95% CI) of the same metrics at
                              source level and at the scalp, whole cortex / whole array.

Honest-display notes
  * discs are region CENTROIDS, not localised sources: leakage is 5-7 cm (Appendix B),
    and the map is a display of region-level statistics, not an image of activity;
  * the centroids are in fsaverage surface-RAS (metres), which is close to MNI space;
    if discs sit systematically off the glass-brain outline use --shift X Y Z (mm).

Usage
-----
    python make_manuscript_figures.py --out figures
    python make_manuscript_figures.py selftest
"""

import argparse
import json
import os
import os.path as op
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = ["Rest vs Geo", "Rest vs Word"]
PAIR_LABEL = {"Rest vs Geo": "Rest to GEO", "Rest vs Word": "Rest to WORD"}
METRIC_LABEL = {"dfa_alpha": "DFA exponent", "hurst_H": "Hurst exponent", "autocorr_decay": "Autocorrelation decay (ms)",
                "mr_m": "MR index"}
UNIT = {"dfa_alpha": "", "hurst_H": "", "autocorr_decay": " (ms)"}


def norm(x):
    return str(x).replace("-", "_")


# ----------------------------------------------------------------------
# 1. brain maps
# ----------------------------------------------------------------------

def brain_maps(screen, patch_info, metric, out, shift=(0, 0, 0), vmax=None):
    from nilearn import plotting
    cen = patch_info["centroid"]
    s = screen[screen.metric == metric].copy()
    s["region"] = s["region"].map(norm)
    miss = sorted(set(s.region) - set(cen))
    if miss:
        print(f"  [warning] no centroid for {len(miss)} regions: {miss[:5]}")
    s = s[s.region.isin(cen)]
    xyz_all = {r: np.asarray(cen[r], float) * 1000.0 + np.asarray(shift, float) for r in s.region.unique()}
    allv = np.abs(s[s.pair.isin(PAIRS)].delta.values)
    vmax = vmax or float(np.nanquantile(allv, 0.98))
    cmap = plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(11.5, 6.4))
    rows = [(PAIRS[0], [0.00, 0.52, 0.88, 0.41]), (PAIRS[1], [0.00, 0.06, 0.88, 0.41])]
    for pair, rect in rows:
        d = s[s.pair == pair]
        ax = fig.add_axes(rect)
        disp = plotting.plot_glass_brain(None, display_mode="lzr", figure=fig, axes=ax, black_bg=False, annotate=False)
        xyz = np.array([xyz_all[r] for r in d.region])
        size = 30 + 9 * d.n_voxels.values.astype(float)
        sig = ((d.p_maxT < 0.05) & (d.delta > 0)).values
        for flag, edge, scale in ((True, "black", 1.75), (False, "0.65", 1.45)):
            m = sig == flag
            if m.any():
                disp.add_markers(xyz[m], marker_color=edge, marker_size=size[m] * scale)
        cols = [cmap(0.5 + 0.5 * np.clip(v / vmax, -1, 1)) for v in d.delta.values]
        disp.add_markers(xyz, marker_color=cols, marker_size=size)
        fig.text(0.005, rect[1] + rect[3] + 0.045, f"{PAIR_LABEL[pair]}: {int(sig.sum())} of {len(d)} regions significant "
                 f"(family-wise)", fontsize=10, weight="bold", va="top")
    cax = fig.add_axes([0.915, 0.25, 0.014, 0.5])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(f"Change in {METRIC_LABEL.get(metric, metric)}{'' if metric != 'autocorr_decay' else ''} (task minus rest)", fontsize=9)
    fig.text(0.005, 0.0, "Discs: cortical regions (centroids); area proportional to the number of source voxels. Black ring: significant "
             "(max-T, p<0.05, task higher); grey ring: not significant. Regional estimates overlap (spread 5-7 cm).",
             fontsize=7.5, va="bottom")
    path = op.join(out, f"fig_brain_{metric}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path



# ----------------------------------------------------------------------
# 1b. region-coloured cortical surface maps (Desikan-Killiany partition)
# ----------------------------------------------------------------------

def _find_subjects_dir(arg):
    if arg and op.isdir(op.join(arg, "fsaverage")):
        return arg
    env = os.environ.get("SUBJECTS_DIR")
    if env and op.isdir(op.join(env, "fsaverage")):
        return env
    try:
        import mne
        from pathlib import Path
        return str(Path(mne.datasets.fetch_fsaverage(verbose=False)).parent)
    except Exception as e:
        raise RuntimeError("fsaverage not found: pass --subjects-dir (folder that contains 'fsaverage')") from e


def _region_key(hemi, name):
    name = name.decode() if isinstance(name, bytes) else str(name)
    if name == "insula":
        return "label_1035" if hemi == "lh" else "label_2035"      # insula carries its numeric FreeSurfer code
    return f"ctx_{hemi}_{name}"


def load_surfaces(subjects_dir):
    """fsaverage5 inflated meshes (bundled with nilearn) + DK labels of the user's fsaverage mapped by nearest
    neighbour on the registered sphere. Returns {hemi: dict(coords, faces, curv, vlabel (region key or None))}."""
    import nibabel as nib
    from nilearn import datasets, surface
    from scipy.spatial import cKDTree
    m5 = datasets.fetch_surf_fsaverage("fsaverage5")
    out = {}
    for hemi, side in (("lh", "left"), ("rh", "right")):
        coords, faces = surface.load_surf_mesh(m5[f"infl_{side}"])
        sph5, _ = surface.load_surf_mesh(m5[f"sphere_{side}"])
        curv = np.asarray(surface.load_surf_data(m5[f"curv_{side}"]), float)
        sdir = op.join(subjects_dir, "fsaverage")
        sph_full, _ = nib.freesurfer.read_geometry(op.join(sdir, "surf", f"{hemi}.sphere.reg"))
        labels, ctab, names = nib.freesurfer.read_annot(op.join(sdir, "label", f"{hemi}.aparc.annot"))
        unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
        dist, idx = cKDTree(unit(sph_full)).query(unit(np.asarray(sph5, float)))
        print(f"  {hemi}: fsaverage5 -> fsaverage nearest-vertex distance on the sphere: max {dist.max():.4f} (unit sphere; ~0 = identical vertices)")
        lab = labels[idx]
        vkey = np.array([None if l < 0 else _region_key(hemi, names[l]) for l in lab], dtype=object)
        out[hemi] = dict(coords=np.asarray(coords, float), faces=np.asarray(faces, int), curv=curv, vkey=vkey)
    return out


def _view_geometry(hemi, view):
    """screen coordinates (u: right, v: up), depth (smaller = nearer), camera direction"""
    lateral = view == "lateral"
    cam_minus_x = (hemi == "lh") == lateral          # lh lateral and rh medial are seen from the left (-x)
    sign = -1.0 if cam_minus_x else 1.0               # camera at sign*x
    return sign


def render_panel(ax, surf, hemi, view, vcolor, border_dark=0.22):
    from matplotlib.collections import PolyCollection
    X, F = surf["coords"], surf["faces"]
    cam = np.array([_view_geometry(hemi, view), 0.0, 0.0])
    # orthographic projection: anterior to the left for views from the left, to the right for views from the right
    u = X[:, 1] * (-1.0 if cam[0] < 0 else 1.0)
    v = X[:, 2]
    depth = -X[:, 0] * cam[0]                         # larger = nearer to the camera
    tri = X[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    centre = X.mean(axis=0)
    if np.mean(np.einsum("ij,ij->i", n, tri.mean(1) - centre)) < 0:
        n = -n                                         # make normals point outward
    facing = n @ cam
    keep = facing > 0.0
    light = cam + np.array([0.0, 0.0, 0.5]); light /= np.linalg.norm(light)
    shade = 0.62 + 0.38 * np.clip(n @ light, 0, 1)
    fc = vcolor[F].mean(axis=1) * shade[:, None]
    # darken faces whose vertices belong to different regions (region borders)
    vk = surf["vkey"][F]
    border = (vk[:, 0] != vk[:, 1]) | (vk[:, 0] != vk[:, 2])
    fc[border] = fc[border] * (1 - 0.55) + border_dark * 0.55
    order = np.argsort(depth[F].mean(axis=1))          # far first
    order = order[keep[order]]
    polys = np.stack([u[F][order], v[F][order]], axis=2)
    ax.add_collection(PolyCollection(polys, facecolors=np.clip(fc[order], 0, 1), edgecolors="none", linewidths=0, antialiaseds=False))
    ax.set_xlim(u.min() - 2, u.max() + 2); ax.set_ylim(v.min() - 2, v.max() + 2)
    ax.set_aspect("equal"); ax.axis("off")


def surface_maps(screen, surfaces, metric, out, vmax=None, sig_alpha=0.38):
    s = screen[screen.metric == metric].copy()
    s["region"] = s["region"].map(norm)
    allv = np.abs(s[s.pair.isin(PAIRS)].delta.values)
    vmax = vmax or float(np.nanquantile(allv, 0.98))
    cmap = plt.get_cmap("RdBu_r")
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.0))
    order = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    summ = []
    for r_i, pair in enumerate(PAIRS):
        d = s[s.pair == pair].set_index("region")
        n_sig = int(((d.p_maxT < 0.05) & (d.delta > 0)).sum())
        summ.append((pair, n_sig, len(d)))
        for c_i, (hemi, view) in enumerate(order):
            surf = surfaces[hemi]
            curv = surf["curv"]
            bg = 0.80 - 0.14 * (curv > 0)                            # grey curvature background (medial wall / unknown)
            vcol = np.repeat(bg[:, None], 3, axis=1)
            for k in np.unique([x for x in surf["vkey"] if x is not None]):
                m = surf["vkey"] == k
                if k in d.index and np.isfinite(d.loc[k, "delta"]):
                    rgb = np.array(cmap(0.5 + 0.5 * np.clip(d.loc[k, "delta"] / vmax, -1, 1))[:3])
                    if not ((d.loc[k, "p_maxT"] < 0.05) and (d.loc[k, "delta"] > 0)):
                        rgb = rgb * sig_alpha + (1 - sig_alpha) * 0.97          # not significant: washed out
                else:
                    rgb = np.array([0.93, 0.93, 0.96])                          # no source voxel in the region
                vcol[m] = rgb
            render_panel(axes[r_i, c_i], surf, hemi, view, vcol)
            if r_i == 0:
                axes[r_i, c_i].set_title(f"{'Left' if hemi == 'lh' else 'Right'} hemisphere, {view}", fontsize=9)
        axes[r_i, 0].text(-0.02, 0.5, f"{PAIR_LABEL[pair]}\n{n_sig} of {len(d)} regions\nsignificant\n(family-wise)", transform=axes[r_i, 0].transAxes,
                          ha="right", va="center", fontsize=9, weight="bold")
    fig.subplots_adjust(left=0.13, right=0.90, wspace=0.02, hspace=0.02, bottom=0.12, top=0.93)
    cax = fig.add_axes([0.925, 0.25, 0.013, 0.5])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(-vmax, vmax))
    fig.colorbar(sm, cax=cax).set_label(f"Change in {METRIC_LABEL.get(metric, metric)} (task minus rest)", fontsize=9)
    fig.text(0.13, 0.012, "Regions of the Desikan-Killiany cortical partition. Saturated: significant under the max-T family-wise test (task higher); pale: not significant;\n"
             "light grey: region without source voxels; dark lines: region borders. Each region's value is a mixture of activity from a large part of the cortex.", fontsize=7.5, va="bottom")
    path = op.join(out, f"fig_brain_{metric}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    for pair, n_sig, n in summ:
        print(f"  {metric} {pair}: {n_sig}/{n} regions significant (max-T)")
    return path

# ----------------------------------------------------------------------
# 2. subject-level paired lines
# ----------------------------------------------------------------------

def subject_means(data):
    d = data.copy()
    d["region"] = d["region"].astype(str).str.replace("-", "_")
    d = d[d["region"].str.startswith(("ctx_", "label_"))]
    out = {}
    for metric in ("dfa_alpha", "hurst_H", "autocorr_decay"):
        g = d.dropna(subset=[metric]).groupby(["subject", "condition"])
        out[metric] = g.apply(lambda x: np.average(x[metric], weights=x["n_voxels"])).unstack("condition")
    return out


def subject_paired(data, out, n_boot=5000, seed=7):
    means = subject_means(data)
    rng = np.random.default_rng(seed)
    conds = ["resting", "task_geo", "task_word"]
    labels = ["Rest", "GEO", "WORD"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    summary = []
    for ax, metric in zip(axes, ("dfa_alpha", "hurst_H", "autocorr_decay")):
        w = means[metric][conds].dropna()
        for sid, row in w.iterrows():
            ax.plot(range(3), row.values, color="0.55", lw=0.9, alpha=0.8, zorder=1)
            ax.scatter(range(3), row.values, s=16, facecolors="0.55", edgecolors="0.35", linewidths=0.8, zorder=2)
        for k in range(3):
            v = w[conds[k]].values
            bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ax.errorbar(k, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color="C3", ms=8, capsize=4, lw=1.8, zorder=4)
        up = [(w[c] > w["resting"]).sum() for c in conds[1:]]
        summary.append((metric, up, len(w)))
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_title(f"{METRIC_LABEL[metric]}", fontsize=10)
        ax.text(0.97, 0.04, f"higher than rest in task:\nGEO {up[0]}/{len(w)}, WORD {up[1]}/{len(w)} participants",
                transform=ax.transAxes, va="bottom", ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Subject value (cortex, voxel-weighted)")
    fig.text(0.5, -0.02, "Grey: participants; red: group mean with 95% bootstrap interval.", ha="center", fontsize=8)
    fig.tight_layout()
    path = op.join(out, "fig_subject_paired.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    for m, up, n in summary:
        print(f"  {m}: increase in {up[0]}/{n} (GEO) and {up[1]}/{n} (WORD) participants")
    return path


# ----------------------------------------------------------------------
# 3. source versus sensor
# ----------------------------------------------------------------------

def source_vs_sensor(stats, out):
    metrics = [m for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m") if m in set(stats.metric)]
    d = stats[(stats.region == "cortex-all") & stats.pair.isin(PAIRS) & stats.metric.isin(metrics)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ypos, yl = 0, []
    for m in metrics:
        for pair in PAIRS:
            for k, (space, col, fill) in enumerate((("source", "C3", True), ("sensor", "0.35", False))):
                r = d[(d.metric == m) & (d.pair == pair) & (d.space == space)]
                if r.empty:
                    continue
                r = r.iloc[0]; y = ypos + (0.17 if k == 0 else -0.17)
                ax.errorbar(r.g, y, xerr=[[r.g - r.g_lo], [r.g_hi - r.g]], fmt="o", color=col, mfc=col if fill else "white",
                            ms=7, capsize=3, lw=1.5, label=f"{space}" if (m == metrics[0] and pair == PAIRS[0]) else None)
            yl.append((ypos, f"{METRIC_LABEL[m].replace(' (ms)', '')}, {PAIR_LABEL[pair]}")); ypos -= 1
        ypos -= 0.35
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks([y for y, _ in yl]); ax.set_yticklabels([l for _, l in yl], fontsize=8)
    ax.set_xlabel("Hedges' g (negative: higher during task)\n95% bootstrap interval")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = op.join(out, "fig_source_vs_sensor.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------

def main(a):
    os.makedirs(a.out, exist_ok=True)
    made = []
    scr = pd.read_csv(a.screen) if op.exists(a.screen) else None
    info = json.load(open(a.patch_info)) if op.exists(a.patch_info) else None
    if scr is not None:
        done = False
        if a.style == "surface":
            try:
                surfaces = load_surfaces(_find_subjects_dir(a.subjects_dir))
                for metric in ("dfa_alpha", "hurst_H", "autocorr_decay"):
                    made.append(surface_maps(scr, surfaces, metric, a.out))
                done = True
            except Exception as e:
                print(f"  [surface maps failed: {type(e).__name__}: {str(e)[:160]}] -> falling back to the glass-brain version")
        if not done and info is not None:
            for metric in ("dfa_alpha", "hurst_H", "autocorr_decay"):
                made.append(brain_maps(scr, info, metric, a.out, shift=a.shift))
    else:
        print(f"[missing] region screen ({a.screen})")
    if op.exists(a.data):
        made.append(subject_paired(pd.read_csv(a.data), a.out))
    else:
        print(f"[missing] {a.data}")
    if op.exists(a.sensor_stats):
        made.append(source_vs_sensor(pd.read_csv(a.sensor_stats), a.out))
    else:
        print(f"[missing] {a.sensor_stats}")
    print("written:\n  " + "\n  ".join(made))


def selftest():
    import tempfile
    rng = np.random.default_rng(3)
    d = tempfile.mkdtemp(); os.chdir(d)
    regs = [f"ctx_{h}_{n}" for h in ("lh", "rh") for n in ["superiorfrontal", "precentral", "postcentral", "lateraloccipital", "lingual",
            "superiortemporal", "middletemporal", "inferiorparietal", "supramarginal", "fusiform", "insula", "precuneus", "cuneus",
            "caudalmiddlefrontal", "rostralmiddlefrontal", "parsopercularis", "paracentral"]]
    n = len(regs)
    sign = np.array([-1 if r.startswith("ctx_lh") else 1 for r in regs])
    cen = {r: [sign[i] * rng.uniform(0.005, 0.05), rng.uniform(-0.09, 0.07), rng.uniform(-0.01, 0.07)] for i, r in enumerate(regs)}
    json.dump({"centroid": cen}, open("patch_info.json", "w"))
    rows = []
    for m, base in (("dfa_alpha", 0.16), ("hurst_H", 0.04), ("autocorr_decay", 25.0)):
        for pair in PAIRS:
            for r in regs:
                dl = base * rng.uniform(0.3, 1.4)
                rows.append(dict(metric=m, pair=pair, region=r, n_voxels=int(rng.integers(1, 14)), delta=dl, g=-dl / base * 0.9,
                                 p_maxT=float(rng.choice([0.02, 0.2], p=[0.7, 0.3])), q=0.01))
    scr = pd.DataFrame(rows)
    subj = [f"{i:03d}" for i in range(2, 17)]
    rows = []
    for s in subj:
        off = rng.normal(0, 0.03)
        for c, k in (("resting", 0), ("task_geo", 1), ("task_word", 1.2)):
            for r in regs:
                rows.append(dict(subject=s, condition=c, region=r.replace("_", "-", 2) if rng.random() < .5 else r, n_voxels=int(rng.integers(1, 14)),
                                 dfa_alpha=0.89 + 0.16 * k + off + rng.normal(0, 0.04), hurst_H=0.72 + 0.04 * k + rng.normal(0, 0.02),
                                 autocorr_decay=13 + 25 * k + rng.normal(0, 8)))
    data = pd.DataFrame(rows)
    st = []
    for m in ("dfa_alpha", "hurst_H", "autocorr_decay", "mr_m"):
        for pair in PAIRS:
            for sp, gg in (("source", -1.0), ("sensor", -0.3 if m != "dfa_alpha" else -0.6)):
                g = gg + rng.normal(0, 0.05)
                st.append(dict(space=sp, metric=m, pair=pair, region="cortex-all", g=g, g_lo=g - 0.5, g_hi=g + 0.5))
    stats = pd.DataFrame(st)
    os.makedirs("figures")
    p1 = brain_maps(scr, json.load(open("patch_info.json")), "dfa_alpha", "figures")
    p2 = subject_paired(data, "figures")
    p3 = source_vs_sensor(stats, "figures")
    print("selftest figures:", p1, p2, p3)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--screen", default="stage9_region_screen/region_screen.csv")
    ap.add_argument("--patch-info", default="stage10_focal_results/patch_info.json")
    ap.add_argument("--data", default="criticality_results_voxel_v7_lm_cortical/all_subjects_all_conditions_criticality.csv")
    ap.add_argument("--sensor-stats", default="stage6_sensor_results/sensor_vs_source_stats.csv")
    ap.add_argument("--style", choices=["surface", "glass"], default="surface", help="surface: parcels coloured on the cortex (default)")
    ap.add_argument("--subjects-dir", default=None, help="FreeSurfer/MNE subjects dir that contains fsaverage")
    ap.add_argument("--shift", nargs=3, type=float, default=[0.0, 0.0, 0.0], help="mm offset added to centroids")
    a = ap.parse_args()
    if a.cmd == "selftest":
        print(selftest())
    else:
        main(a)
