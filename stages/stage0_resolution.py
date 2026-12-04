#!/usr/bin/env python
# coding: utf-8
"""
stage0_resolution.py
====================

Model-free resolution analysis of the sLORETA inverse operator used in the
pipeline (Hauk, Stenroos & Treder 2022, NeuroImage 255:119177). No
simulation of brain activity is involved: for a linear inverse the
resolution matrix R = K G (K = inverse kernel, G = leadfield) completely
describes how activity at any source leaks into every estimate.

For each of the n grid dipoles (3 orientation components each), with
P[i, j] = (1/3) * sum over orientations of R[i, j]**2 = the reconstructed
power at location i produced by a unit-power source at location j
(orientation averaged):

  point-spread function (PSF) of source j  = column j of P
        "where does activity at j show up?"            -> spillover
  cross-talk function (CTF) of estimate i  = row i of P
        "what contributes to the estimate at i?"       -> contamination

Per dipole it reports, for PSF and CTF:
  peak localisation error    distance between the peak and the true location
  spatial deviation (SD)     amplitude-weighted RMS spread around the location
  half-max radius            largest distance with amplitude >= 50% of peak
  r50 / r90                  radii containing 50% / 90% of the total power
Per atlas region it reports:
  purity   (CTF)  share of the region's estimate power that comes from the
                  region's own sources (1 = no contamination)
  retention (PSF) share of the region's source power that lands in its own
                  estimate
and the full region x region contamination and spillover matrices.

Assumptions of the power-share measures: independent sources of equal
power with isotropic orientation. Real sources are correlated, which makes
actual mixing at least as large as reported here, so these are favourable
(lower-bound) estimates of contamination.

The inverse is rebuilt exactly as in the pipeline: forward model with
mindist 5 mm on fsaverage, data covariance of the recording as noise
covariance, loose=1, depth=0.8, lambda2 = 1/9, sLORETA. With --cov adhoc
MNE's diagonal EEG covariance is used instead, to show sensitivity to that
choice.

Usage
-----
    python stage0_resolution.py --subjects 002 003 004 --condition resting
    python stage0_resolution.py --subjects 002 --condition resting --cov adhoc \
           --output stage0_results_adhoc
    python stage0_resolution.py --selftest          # sphere model, no data needed
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FS = 1000.0
LAMBDA2 = 1.0 / 9.0


# ======================================================================
# Core computations (independent of how the inverse was obtained)
# ======================================================================

def row_layout_ratios(R, n):
    """
    Check how R's ROWS are ordered, given that its columns follow the
    leadfield (orientation components of a dipole consecutive; verified
    separately from fwd['source_nn'] by check_leadfield_layout).
    A source's own 3x3 block is diagonal-dominant (an x-oriented source is
    read mainly as x) only when the rows are ordered like the columns. With
    mismatched ordering the entries are unrelated and the ratio is ~1.
    (A comparison of R's main diagonal would be uninformative: it is large
    under any ordering.)
    Returns (ratio if rows are orientation-consecutive, ratio if rows are
    orientation-blocked); the correct one is clearly larger.
    """
    i = np.arange(n)
    col = lambda b: 3 * i + b
    out = []
    for row in (lambda a: 3 * i + a, lambda a: a * n + i):
        diag = np.mean([np.abs(R[row(a), col(a)]).mean() for a in range(3)])
        off = np.mean([np.abs(R[row(a), col(b)]).mean() for a in range(3) for b in range(3) if a != b])
        out.append(float(diag / off))
    return tuple(out)


def check_leadfield_layout(fwd):
    """The leadfield columns must run x,y,z per dipole for the reshape in
    power_matrix to be valid."""
    nn = np.asarray(fwd["source_nn"])[:9].round(6)
    expected = np.tile(np.eye(3), (3, 1))
    if not np.allclose(nn, expected):
        raise RuntimeError("unexpected leadfield orientation layout; "
                           "power_matrix assumes x,y,z consecutive per dipole")


def power_matrix(R, n):
    """P[i, j]: orientation-averaged reconstructed power at i from unit
    power at j. R is (3n, 3n) with the 3 orientations of each dipole
    consecutive along both axes."""
    if R.shape != (3 * n, 3 * n):
        raise ValueError(f"expected resolution matrix {(3 * n, 3 * n)}, got {R.shape}")
    return (R.astype(np.float64) ** 2).reshape(n, 3, n, 3).sum(axis=(1, 3)) / 3.0


def _cum_radius(D, share, frac):
    """For each row of `share` (rows sum to 1), the distance within which a
    cumulative `frac` of the share lies, given distances D (same shape)."""
    order = np.argsort(D, axis=1)
    Ds = np.take_along_axis(D, order, axis=1)
    cs = np.cumsum(np.take_along_axis(share, order, axis=1), axis=1)
    idx = (cs >= frac).argmax(axis=1)
    return Ds[np.arange(D.shape[0]), idx]


def dipole_metrics(P, D):
    """PSF/CTF localisation and spread metrics per dipole. D in metres."""
    n = P.shape[0]
    out = {}
    for name, M in (("psf", P.T), ("ctf", P)):
        # M[k, :] is the function belonging to dipole k (over the other index)
        A = np.sqrt(M)
        peak = A.argmax(axis=1)
        out[f"{name}_peak_err_mm"] = 1000 * D[np.arange(n), peak]
        out[f"{name}_sd_mm"] = 1000 * np.sqrt((D ** 2 * M).sum(axis=1) / M.sum(axis=1))
        hm = (A >= 0.5 * A.max(axis=1, keepdims=True))
        out[f"{name}_halfmax_radius_mm"] = 1000 * (D * hm).max(axis=1)
        share = M / M.sum(axis=1, keepdims=True)
        out[f"{name}_r50_mm"] = 1000 * _cum_radius(D, share, 0.5)
        out[f"{name}_r90_mm"] = 1000 * _cum_radius(D, share, 0.9)
        out[f"{name}_self_share"] = share[np.arange(n), np.arange(n)]
    return pd.DataFrame(out)


def region_matrices(P, labels, n_regions):
    """
    Region x region contamination (CTF) and spillover (PSF) matrices.
      contamination[r, s]: share of region r's estimate power contributed by
                           sources in region s (rows sum to 1)
      spillover[s, r]:     share of region s's source power that appears in
                           estimates of region r (rows sum to 1)
    """
    n = P.shape[0]
    L = np.zeros((n, n_regions))
    L[np.arange(n), labels] = 1.0
    ctf_share = P / P.sum(axis=1, keepdims=True)            # rows: estimate i
    psf_share = P / P.sum(axis=0, keepdims=True)            # cols: source j
    cnt = L.sum(axis=0)
    contamination = (L.T @ (ctf_share @ L)) / cnt[:, None]  # mean over voxels i in r
    spillover = ((L.T @ (psf_share.T @ L)) / cnt[:, None])  # mean over sources j in s
    return contamination, spillover


def analyse_resolution(R, pos_m, region_map):
    """
    R         (3n, 3n) resolution matrix
    pos_m     (n, 3)   dipole positions in metres (any rigid frame)
    region_map {name: {"voxel_indices": array}} covering dipoles 0..n-1
    Returns dipole_df, region_df, contamination (DataFrame), spillover (DataFrame)
    """
    from scipy.spatial.distance import cdist
    n = pos_m.shape[0]
    r_ok, r_alt = row_layout_ratios(R, n)
    print(f"  layout check (rows): diagonal/off-diagonal ratio {r_ok:.2f} for the assumed "
          f"orientation-consecutive layout vs {r_alt:.2f} for the alternative")
    if r_ok < 2.0 * r_alt:
        raise RuntimeError("resolution-matrix layout check failed: the assumed ordering of "
                           "orientation components is not supported by the matrix")
    P = power_matrix(R, n)
    D = cdist(pos_m, pos_m)
    dip = dipole_metrics(P, D)

    names = list(region_map)
    labels = -np.ones(n, dtype=int)
    for k, nm in enumerate(names):
        labels[np.asarray(region_map[nm]["voxel_indices"], int)] = k
    if (labels < 0).any():
        # dipoles outside the atlas map form their own pseudo-region so the
        # shares still sum to 1
        names = names + ["_unassigned"]
        labels[labels < 0] = len(names) - 1
    dip["region"] = [names[k] for k in labels]
    cont, spill = region_matrices(P, labels, len(names))

    rows = []
    for k, nm in enumerate(names):
        sel = labels == k
        top = np.argsort(-np.where(np.arange(len(names)) == k, -1, cont[k]))[:3]
        rows.append({
            "region": nm, "n_voxels": int(sel.sum()),
            "purity_ctf": cont[k, k], "retention_psf": spill[k, k],
            "ctf_r90_mm_median": dip.loc[sel, "ctf_r90_mm"].median(),
            "psf_r90_mm_median": dip.loc[sel, "psf_r90_mm"].median(),
            "ctf_sd_mm_median": dip.loc[sel, "ctf_sd_mm"].median(),
            "psf_peak_err_mm_median": dip.loc[sel, "psf_peak_err_mm"].median(),
            "top_contaminators": "; ".join(f"{names[t]} {cont[k, t]:.2f}" for t in top),
        })
    reg = pd.DataFrame(rows)
    return (dip, reg, pd.DataFrame(cont, index=names, columns=names),
            pd.DataFrame(spill, index=names, columns=names))


def summarise(dip, reg, label=""):
    big = reg[reg["n_voxels"] >= 5]
    lines = [f"=== resolution summary {label} ===",
             f"dipoles {len(dip)}   regions {len(reg)} ({len(big)} with >= 5 voxels)",
             "per-dipole medians (IQR):"]
    for col, txt in (("psf_peak_err_mm", "PSF peak localisation error (mm)"),
                     ("psf_sd_mm", "PSF spatial deviation (mm)"),
                     ("psf_halfmax_radius_mm", "PSF half-maximum radius (mm)"),
                     ("psf_r90_mm", "PSF r90: radius holding 90% of spilled power (mm)"),
                     ("ctf_r90_mm", "CTF r90: radius holding 90% of contaminating power (mm)"),
                     ("ctf_self_share", "CTF share from the voxel's own source")):
        q = dip[col].quantile([0.25, 0.5, 0.75]).values
        lines.append(f"  {txt:58s} {q[1]:7.2f}  ({q[0]:.2f}-{q[2]:.2f})")
    lines += ["per-region:",
              f"  purity (own-region share of estimate power), regions >= 5 voxels: "
              f"median {big['purity_ctf'].median():.2f}  "
              f"min {big['purity_ctf'].min():.2f}  max {big['purity_ctf'].max():.2f}",
              f"  regions with purity < 0.5: {(big['purity_ctf'] < 0.5).sum()} of {len(big)}",
              f"  regions with purity < 0.25: {(big['purity_ctf'] < 0.25).sum()} of {len(big)}"]
    return "\n".join(lines)


# ======================================================================
# Real-data path: rebuild the pipeline's inverse
# ======================================================================

def build_pipeline_inverse(subject_id, condition, cov_mode="data"):
    import mne
    from mne.datasets import fetch_fsaverage
    import criticality_voxel_pipeline_v7 as pl
    mne.set_log_level("WARNING")
    if condition == "resting":
        raw = pl.load_raw_resting(pl._find_cnt(pl.RESTING_FOLDER, subject_id))
    else:
        seg = "geo1" if condition == "task_geo" else "word1"
        t0, t1 = pl.get_task_windows(int(subject_id))[seg]
        raw = pl.load_raw_task_segment(pl._find_cnt(pl.TASK_FOLDER, subject_id), t0, t1)
    raw = pl.rename_channels(raw)
    raw, vol_src, s_dir = pl.load_template_mri_and_set_montage(raw)
    fs_dir = fetch_fsaverage(verbose=False)
    bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd = mne.make_forward_solution(raw.info, trans="fsaverage", src=vol_src, bem=bem,
                                    eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose=False)
    cov = (mne.make_ad_hoc_cov(raw.info, verbose=False) if cov_mode == "adhoc"
           else mne.compute_raw_covariance(raw, verbose=False))
    inv = mne.minimum_norm.make_inverse_operator(raw.info, fwd, cov, loose=1, depth=0.8,
                                                 verbose=False)
    vertno = fwd["src"][0]["vertno"]
    dummy = mne.VolSourceEstimate(np.zeros((len(vertno), 1)), [vertno], 0.0, 1.0 / FS)
    region_map, _ = pl.build_region_voxel_map(dummy, vol_src, s_dir)
    pos = vol_src[0]["rr"][vertno].astype(float)          # MRI frame, metres
    return fwd, inv, pos, region_map


def resolution_for_subject(subject_id, condition, cov_mode, out_dir):
    import mne
    fwd, inv, pos, region_map = build_pipeline_inverse(subject_id, condition, cov_mode)
    check_leadfield_layout(fwd)
    R = mne.minimum_norm.make_inverse_resolution_matrix(fwd, inv, method="sLORETA",
                                                        lambda2=LAMBDA2)
    dip, reg, cont, spill = analyse_resolution(np.asarray(R), pos, region_map)
    tag = f"sub{subject_id}_{condition}_{cov_mode}"
    dip.to_csv(op.join(out_dir, f"dipole_resolution_{tag}.csv"), index=False)
    reg.to_csv(op.join(out_dir, f"region_resolution_{tag}.csv"), index=False)
    cont.to_csv(op.join(out_dir, f"contamination_matrix_{tag}.csv"))
    spill.to_csv(op.join(out_dir, f"spillover_matrix_{tag}.csv"))
    print(summarise(dip, reg, tag))
    return dip, reg


def plot_summary(dip, reg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(dip["psf_r90_mm"], bins=30, alpha=0.6, label="PSF r90 (spillover)")
    ax[0].hist(dip["ctf_r90_mm"], bins=30, alpha=0.6, label="CTF r90 (contamination)")
    ax[0].set_xlabel("radius holding 90% of the power (mm)"); ax[0].set_ylabel("dipoles")
    ax[0].legend(); ax[0].set_title("Spatial scale of leakage")
    ax[1].scatter(reg["n_voxels"], reg["purity_ctf"], s=14)
    ax[1].set_xscale("log"); ax[1].axhline(0.5, color="r", ls="--", lw=0.8)
    ax[1].set_xlabel("voxels in region"); ax[1].set_ylabel("purity")
    ax[1].set_title("Own-region share of estimate power")
    ax[2].hist(dip["psf_peak_err_mm"], bins=30, color="C2")
    ax[2].set_xlabel("PSF peak localisation error (mm)"); ax[2].set_ylabel("dipoles")
    ax[2].set_title("Localisation error")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ======================================================================
# Self-test on a sphere head model (no data, no downloads)
# ======================================================================

def selftest():
    import mne
    import criticality_validation_v3 as v
    from mne.minimum_norm import make_inverse_operator, make_inverse_resolution_matrix
    mne.set_log_level("ERROR")
    hm = v.build_head_model("sphere", grid_mm=15.0, n_pseudo_regions=30, n_coarse=4,
                            n_sensor_clusters=4)
    n = hm["n"]
    check_leadfield_layout(hm["fwd"])
    print(f"sphere model: {n} dipoles, 15 mm grid, {len(hm['region_map'])} pseudo-regions")
    net = v.build_network(hm["pos"], 22.0)
    sim = v.run_condition(hm, net, 0.9, n_blocks=1, block_s=10.0, seed=1)
    raw = mne.io.RawArray(sim["Y"], hm["info"], verbose=False)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    for mode in ("data", "adhoc"):
        cov = (mne.make_ad_hoc_cov(raw.info, verbose=False) if mode == "adhoc"
               else mne.compute_raw_covariance(raw, verbose=False))
        inv = make_inverse_operator(raw.info, hm["fwd"], cov, loose=1, depth=0.8, verbose=False)
        R = np.asarray(make_inverse_resolution_matrix(hm["fwd"], inv, method="sLORETA",
                                                      lambda2=LAMBDA2))
        dip, reg, cont, spill = analyse_resolution(R, hm["pos"], hm["region_map"])
        print(summarise(dip, reg, f"[{mode} covariance]"))
        assert np.allclose(cont.values.sum(axis=1), 1.0, atol=1e-6)
        assert np.allclose(spill.values.sum(axis=1), 1.0, atol=1e-6)
    # negative control: if rows are scrambled the check must refuse
    Rshuf = R[np.random.default_rng(0).permutation(3 * n)]
    a, b = row_layout_ratios(Rshuf, n)
    print(f"negative control (rows scrambled): ratios {a:.2f} / {b:.2f}  -> "
          f"{'would be refused' if a < 2.0 * b else 'NOT refused (check is weak)'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", default=["002", "003", "004"])
    ap.add_argument("--condition", default="resting",
                    choices=["resting", "task_geo", "task_word"])
    ap.add_argument("--cov", default="data", choices=["data", "adhoc"])
    ap.add_argument("--output", default="stage0_results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    os.makedirs(args.output, exist_ok=True)
    dips, regs = [], []
    for sid in args.subjects:
        print(f"\n--- subject {sid} ({args.condition}, {args.cov} covariance) ---", flush=True)
        d, r = resolution_for_subject(sid, args.condition, args.cov, args.output)
        d["subject"], r["subject"] = sid, sid
        dips.append(d); regs.append(r)
    dip, reg = pd.concat(dips), pd.concat(regs)
    plot_summary(dip, reg, op.join(args.output, "resolution_summary.png"))
    print("\n" + summarise(dip, reg, f"[all subjects pooled, {args.cov} covariance]"))
    if len(args.subjects) > 1:
        w = reg[reg.n_voxels >= 5].groupby("region")["purity_ctf"].agg(["median", "min", "max"])
        print(f"\nsubject-to-subject spread of region purity: median range "
              f"{(w['max'] - w['min']).median():.3f}")
    print(f"\nFiles in {args.output}/")


if __name__ == "__main__":
    main()
