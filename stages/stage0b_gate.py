#!/usr/bin/env python
# coding: utf-8
"""
stage0b_gate.py
===============

Gate test before any rebuild of the pipeline: would a cortical-surface source
space, a different linear inverse (eLORETA) or a coarser atlas (HCP-MMP1,
22 groups per hemisphere) give materially better spatial resolution than the
current volumetric sLORETA pipeline?  Uses the same model-free resolution
analysis as stage 0 (point-spread / cross-talk functions from the resolution
matrix); no activity is simulated.

Configurations (same forward model family, same channel montage, same data
covariance as the pipeline):
  volume, all voxels      sLORETA, eLORETA   (the current pipeline)
  volume, cortical only   the same inverse, but evaluated on cortical voxels
                          only -- the FAIR baseline for a cortical source
                          space, because a cortical source space excludes deep
                          sources by construction and that alone shrinks
                          measured spread
  surface, fixed          fsaverage cortical surface, orientation normal to the
                          cortex; sLORETA, eLORETA
  surface, loose (0.2)    the same with loose orientation

Atlases: aparc+aseg (current), Desikan-Killiany (aparc) and HCP-MMP1 combined
(Glasser) where the source space allows.

Per configuration: median PSF spatial deviation, PSF r90, cross-talk r90, and
per atlas region: own-region purity (share of the region's estimate power that
comes from its own sources) and its ENRICHMENT over a label-shuffled null (the
same region sizes with sources assigned to regions at random; 1 = no spatial
information beyond each estimate's own source).

Decision rule fixed in advance (reference = volume, cortical voxels only,
sLORETA): a surface configuration PASSES only if
  (a) its PSF spatial deviation AND its cross-talk r90 are both >= 30% lower
      than the reference, and
  (b) at least half of the HCP-MMP1 groups are 'interpretable' (purity >= 0.20
      and enrichment >= 5).
Otherwise the rebuild is not justified by resolution.

Usage
-----
    python stage0b_gate.py --subject 002 --spacing ico3 --output stage0b_results
    python stage0b_gate.py --selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import stage0_resolution as s0

LAMBDA2 = 1.0 / 9.0
METHODS = ("sLORETA", "eLORETA")


# ======================================================================
# Generic resolution evaluation
# ======================================================================

def power_any(R, n):
    """Orientation-averaged reconstructed power matrix for fixed-orientation
    (n x n) or 3-component (3n x 3n) resolution matrices."""
    R = np.asarray(R)
    if R.shape == (n, n):
        return R.astype(np.float64) ** 2
    return s0.power_matrix(R, n)


def evaluate(P, pos, atlases, subset=None, n_perm=10):
    """
    P       (n, n) power matrix        pos (n, 3) metres
    atlases {atlas_name: {region: {"voxel_indices": ...}}}
    subset  optional index array: evaluate only these sources (rows and
            columns of P restricted, shares renormalised)
    Returns (summary dict, region DataFrame)
    """
    from scipy.spatial.distance import cdist
    if subset is not None:
        subset = np.asarray(subset, int)
        remap = -np.ones(P.shape[0], int); remap[subset] = np.arange(len(subset))
        P, pos = P[np.ix_(subset, subset)], pos[subset]
    else:
        remap = None
    n = P.shape[0]
    D = cdist(pos, pos)
    dip = s0.dipole_metrics(P, D)
    summ = {"n_sources": n}
    for c in ("psf_peak_err_mm", "psf_sd_mm", "psf_r90_mm", "ctf_sd_mm", "ctf_r90_mm", "ctf_self_share"):
        summ[c] = float(dip[c].median())
    rows = []
    for aname, rmap in atlases.items():
        names, labels = [], -np.ones(n, int)
        for nm, info in rmap.items():
            idx = np.asarray(info["voxel_indices"], int)
            if remap is not None:
                idx = remap[idx]; idx = idx[idx >= 0]
            if len(idx) == 0:
                continue
            names.append(nm); labels[idx] = len(names) - 1
        if not names:
            continue
        unassigned = labels < 0
        all_names = names + (["_unassigned"] if unassigned.any() else [])
        labels[unassigned] = len(all_names) - 1
        cont, _ = s0.region_matrices(P, labels, len(all_names))
        # Null: the same region sizes with sources assigned to regions at random.
        # This keeps each estimate's strong self-term, which inflates the purity
        # of small regions even when there is no spatial resolution at all, so
        # the share of sources (n_region / n) is NOT the right baseline.
        rng = np.random.default_rng(0)
        null = np.zeros(len(all_names))
        for _ in range(n_perm):
            nc, _ = s0.region_matrices(P, labels[rng.permutation(n)], len(all_names))
            null += np.diag(nc)
        null /= n_perm
        for k, nm in enumerate(names):
            cnt = int((labels == k).sum())
            purity = float(cont[k, k])
            rows.append({"atlas": aname, "region": nm, "n_sources": cnt, "purity": purity,
                         "chance": cnt / n, "null_purity": float(null[k]),
                         "enrichment": purity / float(null[k])})
    return summ, pd.DataFrame(rows)


def interpretable(reg, min_purity=0.20, min_enrichment=5.0):
    return int(((reg["purity"] >= min_purity) & (reg["enrichment"] >= min_enrichment)).sum())



LOBES = {
    "frontal": ["caudalmiddlefrontal", "frontalpole", "lateralorbitofrontal", "medialorbitofrontal",
                "parsopercularis", "parsorbitalis", "parstriangularis", "precentral",
                "rostralmiddlefrontal", "superiorfrontal", "paracentral"],
    "parietal": ["inferiorparietal", "postcentral", "precuneus", "superiorparietal", "supramarginal"],
    "temporal": ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal",
                 "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"],
    "occipital": ["cuneus", "lateraloccipital", "lingual", "pericalcarine"],
    "cingulate": ["caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate", "rostralanteriorcingulate"],
    "insula": ["insula"],
}
_LOBE_OF = {n: l for l, ns in LOBES.items() for n in ns}


def lobe_hemi(name):
    """('frontal','lh') from 'ctx-lh-precentral', 'ctx_rh_precentral', 'precentral-lh', or the
    pipeline's numeric insula labels 'label_1035' / 'label_2035'."""
    n = str(name).lower().replace("-", "_")
    if n in ("label_1035", "label_2035"):
        return "insula", "lh" if n.endswith("1035") else "rh"
    for h in ("lh", "rh"):
        if n.startswith(f"ctx_{h}_"):
            return _LOBE_OF.get(n[len(f"ctx_{h}_"):]), h
        if n.endswith(f"_{h}"):
            return _LOBE_OF.get(n[: -len(f"_{h}")]), h
    return None, None


def lobes_from(region_map):
    """Aggregate cortical regions (any naming style) into lobe x hemisphere groups."""
    groups = {}
    for nm, info in region_map.items():
        lobe, h = lobe_hemi(nm)
        if lobe is None:
            continue
        groups.setdefault(f"{lobe}-{h}", []).append(np.asarray(info["voxel_indices"], int))
    return {k: {"voxel_indices": np.unique(np.concatenate(v))} for k, v in groups.items()}


def labels_to_region_map(src, labels):
    """Map surface labels onto the concatenated source ordering (lh then rh).
    src: list of two source-space dicts with 'vertno'; labels: mne Label objects."""
    off = {"lh": 0, "rh": len(src[0]["vertno"])}
    out = {}
    for lab in labels:
        h = 0 if lab.hemi == "lh" else 1
        vn = src[h]["vertno"]
        idx = np.where(np.isin(vn, lab.vertices))[0] + off[lab.hemi]
        if len(idx):
            out[lab.name] = {"voxel_indices": idx}
    return out


def verdict(summary, regtab, ref_key):
    ref = summary[ref_key]
    if summary[ref_key].get("n_sources", 1000) < 150:
        return f"REFERENCE INVALID: {ref_key} has only {summary[ref_key]['n_sources']} sources"
    lines = [f"reference: {ref_key}: PSF SD {ref['psf_sd_mm']:.1f} mm, cross-talk r90 {ref['ctf_r90_mm']:.1f} mm"]
    ref_all = summary.get("volume all voxels sLORETA")
    if ref_all:
        for key, s_ in summary.items():
            if key.startswith("surface"):
                lines.append(f"  (vs unrestricted volume sLORETA: {key}: PSF SD "
                             f"{100 * (1 - s_['psf_sd_mm'] / ref_all['psf_sd_mm']):+.0f}%, cross-talk r90 "
                             f"{100 * (1 - s_['ctf_r90_mm'] / ref_all['ctf_r90_mm']):+.0f}%)")
    for key, s in summary.items():
        if not key.startswith("surface"):
            continue
        dsd = 1 - s["psf_sd_mm"] / ref["psf_sd_mm"]
        dr90 = 1 - s["ctf_r90_mm"] / ref["ctf_r90_mm"]
        hcp = regtab[(regtab["config"] == key) & (regtab["atlas"] == "HCP-MMP1 combined")]
        hcp = hcp[~hcp["region"].str.startswith("???")]
        n_int, n_tot = interpretable(hcp), len(hcp)
        ok_a = dsd >= 0.30 and dr90 >= 0.30
        if n_tot == 0:
            lines.append(f"  {key:32s} PSF SD {100 * dsd:+5.0f}%  cross-talk r90 {100 * dr90:+5.0f}%   "
                         f"-> INCOMPLETE: HCP-MMP1 groups unavailable, group criterion not evaluable "
                         f"({'spread criterion met' if ok_a else 'spread criterion NOT met'})")
            continue
        ok_b = n_int >= 0.5 * n_tot
        lines.append(f"  {key:32s} PSF SD {100 * dsd:+5.0f}%  cross-talk r90 {100 * dr90:+5.0f}%   "
                     f"interpretable HCP groups {n_int}/{n_tot}   -> "
                     f"{'PASS' if (ok_a and ok_b) else 'FAIL'}"
                     f" ({'spread criterion met' if ok_a else 'spread criterion NOT met'}; "
                     f"{'group criterion met' if ok_b else 'group criterion NOT met'})")
    return "\n".join(lines)


# ======================================================================
# Inverse + resolution for one configuration
# ======================================================================

def resolution(info, fwd, cov, orientation, method):
    """
    free   : volume source space, 3 components per source (the pipeline)
    fixed  : orientation normal to the cortex. MNE requires the inverse to be
             built from the free-orientation, surface-oriented forward; the
             resolution matrix then uses the fixed-orientation forward.
    loose  : loose orientation constraint 0.2 (3 components per source)
    """
    import mne
    f_res = fwd
    if orientation == "fixed":
        f_inv = mne.convert_forward_solution(fwd, surf_ori=True, verbose=False)
        f_res = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
        loose = 0.0
    elif orientation == "loose":
        f_inv = mne.convert_forward_solution(fwd, surf_ori=True, verbose=False)
        f_res, loose = f_inv, 0.2
    else:
        f_inv, loose = fwd, 1.0
    inv = mne.minimum_norm.make_inverse_operator(info, f_inv, cov, loose=loose, depth=0.8, verbose=False)
    return np.asarray(mne.minimum_norm.make_inverse_resolution_matrix(f_res, inv, method=method,
                                                                      lambda2=LAMBDA2))


# ======================================================================
# Real run
# ======================================================================

def get_labels(s_dir, parc):
    import mne
    if parc == "HCPMMP1_combined":
        mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=s_dir, combine=True, accept=True, verbose=False)
    labs = mne.read_labels_from_annot("fsaverage", parc=parc, subjects_dir=s_dir, hemi="both", verbose=False)
    return labs


def run(args):
    import mne
    from mne.datasets import fetch_fsaverage
    import criticality_voxel_pipeline_v7 as pl
    mne.set_log_level("WARNING")
    os.makedirs(args.output, exist_ok=True)
    raw = pl.load_raw_resting(pl._find_cnt(pl.RESTING_FOLDER, args.subject))
    raw = pl.rename_channels(raw)
    raw, vol_src, s_dir = pl.load_template_mri_and_set_montage(raw)
    if not op.isdir(op.join(s_dir, "fsaverage")):
        raise RuntimeError(f"fsaverage not found under {s_dir}")
    bem = op.join(fetch_fsaverage(verbose=False), "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    cov = mne.compute_raw_covariance(raw, verbose=False)
    summary, regs = {}, []

    def add(key, P, pos, atlases, subset=None):
        s, r = evaluate(P, pos, atlases, subset)
        summary[key] = s; r.insert(0, "config", key); regs.append(r)
        print(f"  {key:32s} n={s['n_sources']:5d}  PSF SD {s['psf_sd_mm']:5.1f}  PSF r90 {s['psf_r90_mm']:5.1f}  "
              f"cross-talk r90 {s['ctf_r90_mm']:5.1f} mm", flush=True)

    # ---- volume (the current pipeline) ----
    print("Volume source space (current pipeline) ...", flush=True)
    fwd_v = mne.make_forward_solution(raw.info, trans="fsaverage", src=vol_src, bem=bem, eeg=True, meg=False,
                                      mindist=5.0, n_jobs=1, verbose=False)
    vertno = fwd_v["src"][0]["vertno"]
    pos_v = vol_src[0]["rr"][vertno].astype(float)
    dummy = mne.VolSourceEstimate(np.zeros((len(vertno), 1)), [vertno], 0.0, 1e-3)
    rmap_v, _ = pl.build_region_voxel_map(dummy, vol_src, s_dir)
    cort = {k: v for k, v in rmap_v.items() if k.lower().replace("-", "_").startswith(("ctx_", "label_"))}
    cort_idx = np.unique(np.concatenate([v["voxel_indices"] for v in cort.values()]))
    print(f"  cortical voxels in the volume source space: {len(cort_idx)} of {len(vertno)} "
          f"({len(cort)} cortical regions)")
    if len(cort_idx) < 150:
        raise RuntimeError(f"only {len(cort_idx)} cortical voxels identified; region names: "
                           f"{list(rmap_v)[:5]} -- the cortical filter does not match them")
    lobes_v = lobes_from(cort)
    s0.check_leadfield_layout(fwd_v)
    for m in METHODS:
        try:
            P = power_any(resolution(raw.info, fwd_v, cov, "free", m), len(vertno))
            add(f"volume all voxels {m}", P, pos_v, {"aparc+aseg": rmap_v})
            add(f"volume cortical voxels only {m}", P, pos_v,
                {"aparc+aseg (cortex)": cort, "lobes (from aparc+aseg)": lobes_v}, subset=cort_idx)
        except Exception as e:
            print(f"  volume {m} FAILED: {type(e).__name__}: {e}")

    # ---- cortical surface ----
    print(f"\nCortical surface source space ({args.spacing}) ...", flush=True)
    src_s = mne.setup_source_space("fsaverage", spacing=args.spacing, subjects_dir=s_dir, add_dist=False,
                                   verbose=False)
    fwd_s = mne.make_forward_solution(raw.info, trans="fsaverage", src=src_s, bem=bem, eeg=True, meg=False,
                                      mindist=0.0, n_jobs=1, verbose=False)
    pos_s = np.vstack([s["rr"][s["vertno"]] for s in src_s]).astype(float)
    n_s = len(pos_s)
    atlases = {}
    for name, parc in (("DK (aparc)", "aparc"), ("HCP-MMP1 combined", "HCPMMP1_combined")):
        try:
            atlases[name] = labels_to_region_map(src_s, get_labels(s_dir, parc))
            print(f"  atlas {name}: {len(atlases[name])} labels with sources")
            if parc == "aparc":
                atlases["lobes (from DK)"] = lobes_from(atlases[name])
        except Exception as e:
            print(f"  atlas {name} UNAVAILABLE: {type(e).__name__}: {str(e)[:150]}")
    if "HCP-MMP1 combined" not in atlases:
        print("  (HCP-MMP1 needs a one-time download; if it failed, run\n"
              "   python -c \"import mne; mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir='<SUBJECTS_DIR>', "
              "combine=True, accept=True)\"  and retry)")
    for orient in ("fixed", "loose"):
        for m in METHODS:
            key = f"surface {orient} {m}"
            try:
                R = resolution(raw.info, fwd_s, cov, orient, m)
                if R.shape[0] == 3 * n_s:
                    a, b = s0.row_layout_ratios(R, n_s)
                    print(f"  [{key}] row-layout ratios {a:.2f} / {b:.2f}")
                add(key, power_any(R, n_s), pos_s, atlases)
            except Exception as e:
                print(f"  {key} FAILED: {type(e).__name__}: {str(e)[:200]}")

    reg = pd.concat(regs, ignore_index=True)
    reg.to_csv(op.join(args.output, "gate_region_stats.csv"), index=False)
    pd.DataFrame(summary).T.to_csv(op.join(args.output, "gate_summary.csv"))
    report(summary, reg)


def report(summary, reg):
    print("\n=== SUMMARY (medians over sources) ===")
    print(pd.DataFrame(summary).T[["n_sources", "psf_sd_mm", "psf_r90_mm", "ctf_r90_mm"]].round(1).to_string())
    print("\n=== PER ATLAS: median enrichment over the shuffled-label null, and regions with purity >= 0.20 and enrichment >= 5 ===")
    g = reg.groupby(["config", "atlas"]).apply(lambda d: pd.Series({
        "regions": len(d), "median_purity": d.purity.median(), "median_enrichment": d.enrichment.median(),
        "interpretable": interpretable(d)})).round(2)
    print(g.to_string())
    ref = "volume cortical voxels only sLORETA"
    if ref in summary:
        print("\n=== DECISION (rule fixed before the run) ===")
        print(verdict(summary, reg, ref))
    hcp = reg[(reg.atlas == "HCP-MMP1 combined")]
    if len(hcp):
        best = hcp.groupby("config").apply(interpretable).idxmax()
        t = hcp[hcp.config == best].sort_values("purity", ascending=False)
        print(f"\n=== HCP-MMP1 groups under the configuration with the most interpretable groups: {best} ===")
        print(t[["region", "n_sources", "purity", "null_purity", "enrichment"]].round(3).to_string(index=False))


# ======================================================================
# Self-test (sphere model; surface-specific parts use fake labels)
# ======================================================================

def selftest():
    import types
    import mne
    import criticality_validation_v3 as v
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(0)
    print("1. label mapping (fake source space and labels)")
    src = [{"vertno": np.array([2, 5, 7, 9, 11])}, {"vertno": np.array([1, 4, 6])}]
    L = lambda nm, h, vs: mne.Label(vertices=np.array(vs), pos=np.zeros((len(vs), 3)), hemi=h, name=nm)
    labs = [L("A-lh", "lh", [2, 5, 100]), L("B-lh", "lh", [7, 9, 11]), L("C-rh", "rh", [1, 6]), L("D-rh", "rh", [999])]
    rm = labels_to_region_map(src, labs)
    print("   ", {k: v["voxel_indices"].tolist() for k, v in rm.items()},
          "(expect A:[0,1] B:[2,3,4] C:[5,7]; D absent)")

    print("2. evaluate() on the sphere model: free, fixed and loose orientation; cortical-subset baseline")
    hm = v.build_head_model("sphere", grid_mm=20.0, n_pseudo_regions=12, n_coarse=4, n_sensor_clusters=4)
    n, fwd = hm["n"], hm["fwd"]
    net = v.build_network(hm["pos"], 30.0)
    v.MODEL.update(tau_ms=10.0, source_snr=3.0, sensor_snr=10.0, sensor_lowpass_hz=120.0)
    sim = v.run_condition(hm, net, 0.9, n_blocks=1, block_s=8.0, seed=1)
    raw = mne.io.RawArray(sim["Y"], hm["info"], verbose=False)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    cov = mne.compute_raw_covariance(raw, verbose=False)
    rmap = {k: {"voxel_indices": x["voxel_indices"]} for k, x in hm["region_map"].items()}
    cort_idx = np.sort(np.concatenate([x["voxel_indices"] for k, x in list(rmap.items())[:8]]))
    for orient in ("free", "fixed", "loose"):
        for m in ("sLORETA", "eLORETA"):
            R = resolution(raw.info, fwd, cov, orient, m)
            P = power_any(R, n)
            s, r = evaluate(P, hm["pos"], {"pseudo": rmap})
            s2, r2 = evaluate(P, hm["pos"], {"pseudo (subset)": {k: rmap[k] for k in list(rmap)[:8]}}, subset=cort_idx)
            print(f"   {orient:5s} {m:8s} R {R.shape}  PSF SD {s['psf_sd_mm']:5.1f}  cross-talk r90 {s['ctf_r90_mm']:5.1f}  | "
                  f"cortical-subset PSF SD {s2['psf_sd_mm']:5.1f}  median enrichment {r.enrichment.median():.2f}")
    print("   (volume source space here; fixed/loose conversions exercised, surface geometry is not)")

    print("3. synthetic fixed-orientation system with known structure")
    G = rng.standard_normal((64, 300)); lam = 1.0
    K = G.T @ np.linalg.inv(G @ G.T + lam * np.eye(64)); R = K @ G
    pos = rng.uniform(0, 0.15, (300, 3))
    rmap2 = {f"r{k}": {"voxel_indices": ix} for k, ix in enumerate(np.array_split(np.arange(300), 10))}
    s, r = evaluate(power_any(R, 300), pos, {"x": rmap2})
    print(f"   random system: median enrichment over the shuffled-label null {r.enrichment.median():.2f} "
          f"(should be ~1); versus the naive share-of-sources baseline {(r.purity / r.chance).median():.2f}")
    # a system WITH spatial structure: sources on a line, Gaussian-blurred resolution
    xs = np.linspace(0, 1, 300)
    Rb = np.exp(-0.5 * ((xs[:, None] - xs[None, :]) / 0.03) ** 2); Rb /= Rb.sum(axis=1, keepdims=True)
    posb = np.c_[xs * 0.15, np.zeros(300), np.zeros(300)]
    rline = {f"r{k}": {"voxel_indices": ix} for k, ix in enumerate(np.array_split(np.arange(300), 10))}
    sb, rb = evaluate(Rb ** 2, posb, {"x": rline})
    print(f"   blurred line (spatially organised): median enrichment {rb.enrichment.median():.2f}, "
          f"median purity {rb.purity.median():.2f}")

    print("4. decision rule on constructed numbers")
    summary = {"volume cortical voxels only sLORETA": {"psf_sd_mm": 50.0, "ctf_r90_mm": 70.0},
               "surface fixed sLORETA": {"psf_sd_mm": 30.0, "ctf_r90_mm": 40.0},
               "surface loose eLORETA": {"psf_sd_mm": 48.0, "ctf_r90_mm": 68.0}}
    names = [f"G{i}" for i in range(20)]
    rows = []
    for key, good in (("surface fixed sLORETA", True), ("surface loose eLORETA", False)):
        for i, nm in enumerate(names):
            ok = good and i < 14
            rows.append({"config": key, "atlas": "HCP-MMP1 combined", "region": nm,
                         "purity": 0.3 if ok else 0.05, "enrichment": 8.0 if ok else 1.5, "n_sources": 10, "chance": .04})
    print(verdict(summary, pd.DataFrame(rows), "volume cortical voxels only sLORETA"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="002")
    ap.add_argument("--spacing", default="ico3", help="surface source space: ico3 (1284 sources, quick), "
                                                       "ico4 (5124) or ico5")
    ap.add_argument("--output", default="stage0b_results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
