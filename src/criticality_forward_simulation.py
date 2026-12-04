#!/usr/bin/env python
# coding: utf-8
"""
criticality_forward_simulation.py
==================================

Responds to Reviewer 1 / Major concern #1 — the top-priority item:

    "Source leakage can directly bias the primary metrics ... The authors
    should provide source-resolution characterization and, ideally, an
    end-to-end forward -> inverse simulation using the exact montage,
    inverse solution, thresholding, and metric pipeline. Crucially, this
    simulation should compare each recovered result against known ground
    truth. For example, simulated independent sources with known
    continuous DFA or Hurst properties should be forward-projected to the
    64-channel sensors, reconstructed, thresholded, and then re-analysed
    ... A particularly informative test would hold intrinsic source
    dynamics identical between resting-state and on-task-state while
    adding only a stimulus-locked response at the observed 3-second
    schedule."

This script implements exactly that, reusing the real pipeline's montage,
forward/inverse machinery, atlas mapping, thresholding, and metrics (all
imported from `criticality_voxel_pipeline_v7.py` and `block_aware_metrics.py`
— NOT reimplemented, so the validation is actually testing the pipeline
you run on real data, not a parallel copy of it).

Two experiments
----------------
Experiment A — "does the pipeline recover the true exponent?"
    Draw independent fractional-Gaussian-noise (fGn) waveforms with a
    KNOWN target Hurst exponent H_true for a subset of source-space
    dipoles, forward-project to the 64-channel montage, add sensor noise,
    invert with sLORETA (same settings as the real pipeline), assign
    voxels to regions with the same aparc+aseg mapping, threshold, and
    recompute DFA/Hurst on the reconstructed population signal. Compare
    recovered vs. H_true, per region, to characterise leakage- and
    point-spread-induced bias as a function of region size / eccentricity.

Experiment B — "does adding ONLY a stimulus-locked response reproduce the
                 empirical rest-vs-task shift?"
    Two simulated conditions share IDENTICAL per-voxel fGn intrinsic
    dynamics (same random seed per voxel). "sim_task" additionally gets a
    deterministic evoked bump added to every source's waveform every
    STIM_CYCLE_S seconds (matching the real 2-s-on/3-s-cycle design);
    "sim_rest" gets nothing added. Both go through the identical
    forward -> inverse -> threshold -> block-aware-metric pipeline. If
    sim_task's reconstructed DFA/Hurst/autocorr shift look like the real
    rest-vs-task shift even though intrinsic dynamics never changed, the
    real effect cannot be attributed to intrinsic criticality change
    without further evidence (this mirrors run_stimulus_confound_analysis
    in the main pipeline, but tests it at the level of KNOWN ground truth
    rather than on real, dynamics-unknown data).

Usage
-----
    python criticality_forward_simulation.py --experiment A
    python criticality_forward_simulation.py --experiment B
    python criticality_forward_simulation.py --experiment both --n-voxels 40

Requirements
------------
Needs a working MNE environment with fsaverage fetchable (`mne.datasets.
fetch_fsaverage`) exactly like the main pipeline — this is NOT a toy
simulation with a synthetic head model; it uses the SAME BEM, source
space, and montage as the real analysis, because a validation that uses a
different forward model doesn't tell you anything about leakage in the
pipeline you actually ran. The pure-numpy fGn generator and the ground-
truth recovery check (that our own metric functions correctly recover
H_true from a KNOWN fGn series, with no forward/inverse in the loop) is
independently testable without MNE or any real data — see
`self_test_fgn_generator()` at the bottom, which is exercised in CI/dev
without needing a montage at all.
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Reuse the REAL pipeline's building blocks — this is the whole point of
# the exercise: validate what you actually ran, not a parallel toy copy.
import criticality_voxel_pipeline_v7 as pl
from block_aware_metrics import dfa_ba, hurst_exponent_ba, autocorr_decay_ba

RESULTS_DIR = "criticality_forward_simulation_results"
STIM_CYCLE_S = pl.STIM_CYCLE_S


# ─────────────────────────────────────────────────────────────────────────
# 1. Fractional Gaussian noise generator with a KNOWN Hurst exponent
# ─────────────────────────────────────────────────────────────────────────

def generate_fgn(n_samples, hurst, seed=None):
    """
    Exact fractional Gaussian noise via circulant embedding (Davies-Harte,
    1987). Produces a stationary Gaussian process with autocovariance
    gamma(k) = 0.5*(|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H}), whose long-range
    dependence exponent is exactly `hurst` by construction — this is
    ground truth, not an approximation fit after the fact.

    Falls back to a simple spectral (1/f) approximation if the exact
    method's circulant matrix is not positive semi-definite for the
    requested (n_samples, hurst) combination (can happen for H very close
    to 1 with small n); a warning is printed when this happens.
    """
    rng = np.random.default_rng(seed)
    if hurst <= 0 or hurst >= 1:
        raise ValueError("hurst must be in (0, 1) for fGn (H=0.5 = white noise)")

    n = n_samples
    # autocovariance of fGn
    def gamma(k):
        k = np.abs(k)
        return 0.5 * (np.abs(k + 1) ** (2 * hurst) - 2 * np.abs(k) ** (2 * hurst)
                      + np.abs(k - 1) ** (2 * hurst))

    m = 2 * (n - 1)
    while True:
        k = np.arange(m)
        row = np.concatenate([gamma(np.arange(n)), gamma(np.arange(n - 2, 0, -1))])
        # pad/trim row to length m if needed
        if len(row) != m:
            row = np.resize(row, m)
        eigs = np.fft.fft(row).real
        if np.all(eigs > -1e-8):
            eigs = np.clip(eigs, 0, None)
            break
        m *= 2   # embed in a larger circulant matrix and retry
        if m > 2 ** 22:
            warnings.warn(
                f"generate_fgn: circulant embedding failed to become PSD for "
                f"H={hurst}, n={n}; falling back to spectral approximation."
            )
            return _generate_fgn_spectral_approx(n_samples, hurst, rng)

    w = rng.normal(size=m) + 1j * rng.normal(size=m)
    z = np.fft.fft(np.sqrt(eigs / m) * w)
    fgn = z.real[:n]
    return (fgn - fgn.mean()) / (fgn.std() + 1e-12)


def _generate_fgn_spectral_approx(n_samples, hurst, rng):
    """Fallback: generate a 1/f^beta series with beta = 2H-1 via spectral
    synthesis. Not exact fGn but has the correct asymptotic scaling —
    adequate for a fallback path only."""
    beta = 2 * hurst - 1
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = freqs[1]  # avoid divide-by-zero at DC
    amp = 1.0 / (freqs ** (beta / 2.0))
    phases = rng.uniform(0, 2 * np.pi, size=len(freqs))
    spectrum = amp * np.exp(1j * phases)
    series = np.fft.irfft(spectrum, n=n_samples)
    return (series - series.mean()) / (series.std() + 1e-12)


def self_test_fgn_generator(hursts=(0.3, 0.5, 0.7, 0.9), n_samples=40000,
                             n_reps=5, verbose=True):
    """
    Sanity check with NO forward/inverse model involved: generate fGn at
    several target H, measure H back out with the pipeline's own
    hurst_exponent_ba / dfa_ba (single block = whole series), and report
    recovered vs. target. This isolates "is our synthetic-source generator
    correct" from "does the EEG forward/inverse chain introduce bias" —
    Experiment A tests the combination; this tests the generator alone.
    """
    rows = []
    for h in hursts:
        for rep in range(n_reps):
            x = generate_fgn(n_samples, h, seed=1000 * rep + int(h * 100))
            block_lengths = [n_samples]
            h_hat = hurst_exponent_ba(x, block_lengths)
            # DFA alpha relates to Hurst H by alpha ~= H for fGn
            dfa_hat = dfa_ba(x, block_lengths)
            rows.append({"H_true": h, "rep": rep,
                         "H_recovered": h_hat, "dfa_alpha_recovered": dfa_hat})
    df = pd.DataFrame(rows)
    if verbose:
        summary = df.groupby("H_true")[["H_recovered", "dfa_alpha_recovered"]].agg(["mean", "std"])
        print("=== fGn generator self-test (no forward/inverse involved) ===")
        print(summary)
    return df


# ─────────────────────────────────────────────────────────────────────────
# 2. Experiment A — forward -> inverse -> threshold -> metric recovery
# ─────────────────────────────────────────────────────────────────────────

def build_synthetic_raw(info, vol_src, active_dipole_positions, waveforms, fs=pl.FS):
    """
    Build an mne.io.RawArray of SENSOR data by forward-projecting known
    source waveforms through the real forward operator, then adding
    realistic sensor noise.

    Parameters
    ----------
    info : mne.Info  (from a real or template raw, after set_montage)
    vol_src : the SAME volume source space used by the real pipeline
    active_dipole_positions : (n_active,) POSITIONS in [0, n_used) — i.e.
        indices into vol_src[0]['vertno'] / the gain matrix's dipole
        ordering, NOT indices into vol_src[0]['rr'].

        IMPORTANT: vol_src[0]['rr'] holds every CANDIDATE grid point,
        including ones later omitted for being outside the BEM surface or
        within mindist of it (see the "N source space points omitted"
        lines MNE prints when building the source space — e.g. thousands
        of candidates, only ~1821 survive for a typical 64-channel/10mm
        setup). Only the SURVIVING points appear as columns in the gain
        matrix, in the order given by vol_src[0]['vertno']. An earlier
        version of this function divided the gain matrix's column count
        by len(vol_src[0]['rr']) (the candidate count) instead of
        len(vol_src[0]['vertno']) (the surviving count) to get n_orient,
        which for a typical omission rate rounds DOWN to 0 via integer
        division — turning every per-dipole column slice into an empty
        array and silently zeroing the entire simulated signal. That
        produced an exactly-zero noise covariance and a NaN inside
        MNE's inverse-operator SVD. Fixed by using vertno's length and by
        renaming this parameter to make the required index space explicit
        — callers must pass positions from rng.choice(len(vertno), ...),
        not raw grid indices.
    waveforms : (n_active, T) — one fGn (or fGn + evoked bump) waveform
        per active dipole
    """
    import mne
    from mne.datasets import fetch_fsaverage

    fs_dir = fetch_fsaverage(verbose=False)
    bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd = mne.make_forward_solution(
        info, trans="fsaverage", src=vol_src, bem=bem,
        eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose=False
    )
    fwd = mne.convert_forward_solution(fwd, force_fixed=False, surf_ori=False)
    gain = fwd["sol"]["data"]   # (n_sensors, n_used_dipoles * n_orient) for free orientation

    n_used = len(vol_src[0]["vertno"])   # <-- fix: surviving dipoles, not all candidates
    n_orient = gain.shape[1] // n_used   # 3 for free orientation
    assert gain.shape[1] % n_used == 0, (
        f"gain has {gain.shape[1]} columns, not divisible by {n_used} used "
        f"dipoles — n_orient assumption (fixed orientation count) is wrong "
        f"for this forward solution."
    )
    T = waveforms.shape[1]

    # project: sum, for each active dipole, its waveform through a random
    # but fixed orientation (arbitrary but consistent — independent
    # sources don't need a "true" orientation, just SOME orientation)
    rng = np.random.default_rng(0)
    sensor_data = np.zeros((gain.shape[0], T))
    for i, pos in enumerate(active_dipole_positions):
        orient = rng.normal(size=n_orient)
        orient /= np.linalg.norm(orient)
        col_start = pos * n_orient
        g_dip = gain[:, col_start: col_start + n_orient] @ orient   # (n_sensors,)
        assert g_dip.std() > 0, (
            f"g_dip is exactly zero for position {pos} — gain column "
            f"indexing is still wrong; this should never happen after the "
            f"n_used fix above."
        )
        sensor_data += np.outer(g_dip, waveforms[i])

    # sensor (measurement) noise — SNR chosen so reconstruction is neither
    # trivially perfect nor impossible; adjust NOISE_SCALE to explore
    signal_rms = sensor_data.std()
    NOISE_SCALE = 0.5
    sensor_data += rng.normal(0, NOISE_SCALE * signal_rms, sensor_data.shape)

    raw = mne.io.RawArray(sensor_data, info, verbose=False)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    return raw, fwd


def run_experiment_a(n_active_voxels=40, duration_s=120.0, hurst_values=(0.3, 0.5, 0.7, 0.9),
                      output_dir=RESULTS_DIR, seed=0):
    """
    Ground-truth recovery: independent fGn sources -> forward -> sLORETA
    inverse -> aparc+aseg region mapping -> threshold -> DFA/Hurst.

    Requires a working MNE + fsaverage environment (same as the main
    pipeline). Produces one row per active voxel: H_true, region assigned,
    H_recovered (from the reconstructed, thresholded region signal),
    dfa_alpha_recovered, and the region's total voxel count (more voxels
    in a region = more averaging/leakage mixing = expect more bias).
    """
    import mne

    os.makedirs(output_dir, exist_ok=True)
    fs = pl.FS
    T = int(duration_s * fs)

    # 1. minimal template raw+montage+vol_src exactly like the real pipeline.
    # IMPORTANT: channel names must start as the numeric-string labels
    # ("1".."64") that rename_channels() expects to find in ELECTRODE_TXT —
    # load_template_mri_and_set_montage() assumes rename_channels() already
    # ran and the channel names match the standard_1005 montage nomenclature.
    # Skipping rename_channels() (as an earlier version of this script did)
    # leaves placeholder names like "EEG000" that set_montage() can't match
    # to anything, raising "DigMontage is only a subset of info".
    info = mne.create_info(
        ch_names=[str(i) for i in range(1, 65)], sfreq=fs, ch_types="eeg"
    )
    dummy_raw = mne.io.RawArray(np.zeros((64, 10)), info, verbose=False)
    dummy_raw = pl.rename_channels(dummy_raw)
    dummy_raw, vol_src, subjects_dir = pl.load_template_mri_and_set_montage(dummy_raw)

    # active_positions indexes into vol_src[0]['vertno'] (the surviving,
    # actually-in-use dipoles / gain matrix columns — see the docstring in
    # build_synthetic_raw for why this must NOT be len(vol_src[0]['rr'])).
    # active_idx (the corresponding grid-point indices, i.e. the actual
    # values in vertno) is what dip_to_row below needs, since stc.vertices
    # holds grid indices, not gain-column positions.
    used_vertno = vol_src[0]["vertno"]
    n_used = len(used_vertno)
    rng = np.random.default_rng(seed)
    active_positions = rng.choice(n_used, size=n_active_voxels, replace=False)
    active_idx = used_vertno[active_positions]

    # 2. assign each active dipole a target Hurst, generate its waveform
    h_targets = rng.choice(hurst_values, size=n_active_voxels)
    waveforms = np.stack([
        generate_fgn(T, h, seed=int(1e6 + i)) for i, h in enumerate(h_targets)
    ])

    # 3. forward-project + noise
    raw, fwd = build_synthetic_raw(dummy_raw.info, vol_src, active_positions, waveforms, fs=fs)

    # 4. invert with the SAME settings as the real pipeline
    noise_cov = mne.compute_raw_covariance(raw, verbose=False)
    inv = mne.minimum_norm.make_inverse_operator(
        raw.info, fwd, noise_cov, loose=1, depth=0.8, verbose=False
    )
    stc = mne.minimum_norm.apply_inverse_raw(
        raw, inv, lambda2=1.0 / 9.0, method=pl.SL_METHOD, verbose=False
    )

    # 5. region mapping — identical to the real pipeline
    region_map, all_coords = pl.build_region_voxel_map(stc, vol_src, subjects_dir)
    verts = stc.vertices[0]   # row indices into vol_src[0]['rr'] represented in stc.data

    # map each ACTIVE dipole (by its index into vol_src[0]['rr']) to its
    # row in stc.data (if it survived source-space downsampling), then to
    # its assigned region
    dip_to_row = {int(v): row for row, v in enumerate(verts)}
    row_to_region = {}
    for rname, info_r in region_map.items():
        for row in info_r["voxel_indices"]:
            row_to_region[int(row)] = rname

    block_lengths = [stc.data.shape[1]]
    rows = []
    for i, dip_idx in enumerate(active_idx):
        row_idx = dip_to_row.get(int(dip_idx))
        if row_idx is None:
            continue
        rname = row_to_region.get(row_idx, "unassigned")
        region_voxel_rows = region_map.get(rname, {}).get("voxel_indices", [row_idx])
        region_signal = stc.data[region_voxel_rows, :]
        binary, active_t = pl.binarise_voxels(region_signal)
        h_hat = hurst_exponent_ba(active_t, block_lengths)
        dfa_hat = dfa_ba(active_t, block_lengths)
        rows.append({
            "dipole_idx": int(dip_idx), "region": rname,
            "n_voxels_in_region": len(region_voxel_rows),
            "H_true": float(h_targets[i]),
            "H_recovered": h_hat, "dfa_alpha_recovered": dfa_hat,
        })

    df = pd.DataFrame(rows)
    path = op.join(output_dir, "experiment_a_ground_truth_recovery.csv")
    df.to_csv(path, index=False)
    print(f"Saved -> {path}  ({len(df)} sources)")
    if len(df):
        bias = (df["H_recovered"] - df["H_true"])
        print(f"Mean bias (recovered - true H): {bias.mean():+.3f}  "
              f"(0 = no leakage bias; systematically positive = pipeline "
              f"inflates apparent long-range dependence)")
        corr_with_n_voxels = df[["n_voxels_in_region"]].assign(bias=bias).corr().iloc[0, 1]
        print(f"Correlation of bias with region voxel count: {corr_with_n_voxels:+.3f} "
              f"(positive = larger/leakier regions show more inflation)")
    return df


# ─────────────────────────────────────────────────────────────────────────
# 2b. Experiment C — differential (paired) ground-truth recovery
# ─────────────────────────────────────────────────────────────────────────

def _run_experiment_c_once(dummy_raw_info, vol_src, subjects_dir,
                            n_active_voxels, duration_s, h_baseline, h_shift,
                            seed, repeat_idx):
    """
    ONE full three-condition (baseline / shift_all / shift_half) simulation
    and region-level analysis — see run_experiment_c's docstring for the
    design rationale. Factored out so run_experiment_c can call this
    n_repeats times with different seeds (different random source
    positions, different shift_mask, different noise realizations every
    time) and pool the results, rather than trusting a single random draw.

    Returns the per-region DataFrame for this one repeat, with a "repeat"
    column added.
    """
    import mne

    fs = pl.FS
    T = int(duration_s * fs)
    used_vertno = vol_src[0]["vertno"]
    n_used = len(used_vertno)

    rng = np.random.default_rng(seed)
    active_positions = rng.choice(n_used, size=n_active_voxels, replace=False)
    active_grid_idx = used_vertno[active_positions]
    shift_mask = rng.random(n_active_voxels) < 0.5   # which sources get shifted in "sim_shift_half"

    def make_waveforms(h_values, cond_seed):
        # cond_seed folds in repeat_idx so every repeat's waveforms are a
        # genuinely independent draw, not a retiling of repeat 0's noise.
        return np.stack([
            generate_fgn(T, h, seed=int(1e7 * cond_seed + 1e4 * repeat_idx + i))
            for i, h in enumerate(h_values)
        ])

    conditions = {
        "sim_baseline":   np.full(n_active_voxels, h_baseline),
        "sim_shift_all":  np.full(n_active_voxels, h_baseline + h_shift),
        "sim_shift_half": np.where(shift_mask, h_baseline + h_shift, h_baseline),
    }

    stc_by_condition = {}
    region_map = None
    dip_to_row = None
    for cond_idx, (cond_name, h_values) in enumerate(conditions.items()):
        waveforms = make_waveforms(h_values, cond_seed=cond_idx + 1)
        raw, fwd = build_synthetic_raw(dummy_raw_info, vol_src, active_positions, waveforms, fs=fs)
        noise_cov = mne.compute_raw_covariance(raw, verbose=False)
        inv = mne.minimum_norm.make_inverse_operator(
            raw.info, fwd, noise_cov, loose=1, depth=0.8, verbose=False
        )
        stc = mne.minimum_norm.apply_inverse_raw(
            raw, inv, lambda2=1.0 / 9.0, method=pl.SL_METHOD, verbose=False
        )
        stc_by_condition[cond_name] = stc
        if region_map is None:
            region_map, _ = pl.build_region_voxel_map(stc, vol_src, subjects_dir)
            verts = stc.vertices[0]
            dip_to_row = {int(v): row for row, v in enumerate(verts)}

    shifted_grid_idx = set(int(g) for g, s in zip(active_grid_idx, shift_mask) if s)
    shifted_rows = {dip_to_row[g] for g in shifted_grid_idx if g in dip_to_row}

    block_lengths = [T]
    rows = []
    for rname, info_r in region_map.items():
        voxel_rows = info_r["voxel_indices"]
        if len(voxel_rows) == 0:
            continue
        has_shifted = any(int(r) in shifted_rows for r in voxel_rows)
        n_shifted_in_region = sum(1 for r in voxel_rows if int(r) in shifted_rows)

        row_result = {"repeat": repeat_idx, "region": rname, "n_voxels": len(voxel_rows),
                      "has_shifted_source": has_shifted,
                      "n_shifted_sources_in_region": n_shifted_in_region}
        for cond_name, stc in stc_by_condition.items():
            region_signal = stc.data[voxel_rows, :]
            binary, active_t = pl.binarise_voxels(region_signal)
            row_result[f"dfa_alpha_{cond_name}"] = dfa_ba(active_t, block_lengths)
            row_result[f"H_{cond_name}"] = hurst_exponent_ba(active_t, block_lengths)
        rows.append(row_result)

    df = pd.DataFrame(rows)
    df["delta_dfa_shift_all"]  = df["dfa_alpha_sim_shift_all"]  - df["dfa_alpha_sim_baseline"]
    df["delta_dfa_shift_half"] = df["dfa_alpha_sim_shift_half"] - df["dfa_alpha_sim_baseline"]
    df["delta_H_shift_all"]    = df["H_sim_shift_all"]  - df["H_sim_baseline"]
    df["delta_H_shift_half"]   = df["H_sim_shift_half"] - df["H_sim_baseline"]
    return df


def run_experiment_c(n_active_voxels=40, duration_s=120.0,
                      h_baseline=0.5, h_shift=0.3,
                      output_dir=RESULTS_DIR, seed=3, n_repeats=1):
    """
    Experiment C — differential (paired) ground-truth recovery.

    Motivated directly by Experiment A's finding: a region's ABSOLUTE
    recovered Hurst/DFA value is dominated by fixed, region-specific
    leakage/mixing geometry (in the Experiment A run, correlation between
    H_true and H_recovered was ~0.12 — regions with multiple different
    true-H sources mapped to them returned IDENTICAL recovered values
    regardless of which source's H was nominally "theirs"). That finding
    tests absolute recovery from a single static snapshot. It does NOT
    directly test the manuscript's actual claim, which is about
    WITHIN-REGION REST-VS-TASK CHANGE, holding the same leakage geometry
    fixed across both conditions (same subject, same montage, same head
    model — only the intrinsic source dynamics differ between rest and
    task). This experiment tests that more relevant claim directly.

    SAME set of active dipole positions (SAME leakage/mixing geometry
    within a given repeat) across THREE simulated conditions:

      - "sim_baseline"   : all n_active_voxels sources at H = h_baseline
      - "sim_shift_all"  : ALL sources shifted to H = h_baseline + h_shift
                           (uniform/global shift — does the region-level
                           DIFFERENCE correctly detect it, with the right
                           sign, in most/all regions, despite Experiment
                           A's absolute-value contamination?)
      - "sim_shift_half" : only a random HALF of the sources shifted, the
                           other half stay at h_baseline (SPATIAL
                           SPECIFICITY test — do regions containing a
                           shifted source show a LARGER recovered delta
                           than regions containing only unshifted
                           sources?)

    n_repeats : int
        Runs the entire three-condition simulation this many times, each
        with an independently drawn set of active dipole positions,
        shift_mask, and noise realizations (seed = base seed + repeat
        index), and pools the per-region results before computing summary
        statistics. A single repeat (n_repeats=1, the old behaviour)
        answers "what happened in this one particular random draw" — with
        n_repeats>1 the spatial-specificity test (regions with vs without
        a shifted source) is run two ways: POOLED across all
        (repeat, region) rows (more data points, but rows from the same
        region across repeats aren't fully independent), and PAIRED BY
        REPEAT (one with-vs-without median difference per repeat, then a
        Wilcoxon signed-rank test across the n_repeats paired differences
        — the more statistically defensible version, since each repeat
        is a genuinely independent simulation).
    """
    import mne

    os.makedirs(output_dir, exist_ok=True)
    fs = pl.FS

    info = mne.create_info(
        ch_names=[str(i) for i in range(1, 65)], sfreq=fs, ch_types="eeg"
    )
    dummy_raw = mne.io.RawArray(np.zeros((64, 10)), info, verbose=False)
    dummy_raw = pl.rename_channels(dummy_raw)
    dummy_raw, vol_src, subjects_dir = pl.load_template_mri_and_set_montage(dummy_raw)

    all_dfs = []
    for r in range(n_repeats):
        print(f"\n--- repeat {r+1}/{n_repeats} (seed={seed + r}) ---")
        df_r = _run_experiment_c_once(
            dummy_raw.info, vol_src, subjects_dir,
            n_active_voxels=n_active_voxels, duration_s=duration_s,
            h_baseline=h_baseline, h_shift=h_shift,
            seed=seed + r, repeat_idx=r,
        )
        n_shifted_this_repeat = df_r["n_shifted_sources_in_region"].astype(bool)
        print(f"    {len(df_r)} regions, "
              f"{df_r['has_shifted_source'].sum()} contain a shifted source")
        all_dfs.append(df_r)

    df = pd.concat(all_dfs, ignore_index=True)
    path = op.join(output_dir, "experiment_c_differential_recovery.csv")
    df.to_csv(path, index=False)
    print(f"\nSaved -> {path}  ({len(df)} rows = {n_repeats} repeats x ~{len(df)//n_repeats} regions)")

    from scipy import stats as sp_stats

    print("\n" + "="*70)
    print("TEST 1 — sim_shift_all: does the region-level DIFFERENCE detect a "
          "genuine UNIFORM/GLOBAL shift, with the right sign, despite "
          "Experiment A's absolute-value contamination?")
    print("="*70)
    d_all = df["delta_dfa_shift_all"].dropna()
    print(f"Pooled across all {n_repeats} repeat(s), {len(d_all)} region-repeat rows:")
    print(f"  Median delta_dfa (shift_all - baseline): {d_all.median():+.4f} "
          f"(true intrinsic H shift was +{h_shift})")
    print(f"  Fraction of rows with delta_dfa > 0: {(d_all > 0).mean():.1%}")
    if n_repeats > 1:
        per_repeat_frac_pos = df.groupby("repeat")["delta_dfa_shift_all"].apply(lambda x: (x.dropna() > 0).mean())
        print(f"  Per-repeat fraction-positive: {per_repeat_frac_pos.round(3).tolist()}")
        print(f"  Min/max across repeats: {per_repeat_frac_pos.min():.1%} / {per_repeat_frac_pos.max():.1%}")

    print("\n" + "="*70)
    print("TEST 2 — sim_shift_half: SPATIAL SPECIFICITY — do regions "
          "containing a shifted source show a LARGER delta than regions "
          "that don't?")
    print("="*70)
    with_src = df.loc[df["has_shifted_source"], "delta_dfa_shift_half"].dropna()
    without_src = df.loc[~df["has_shifted_source"], "delta_dfa_shift_half"].dropna()
    print(f"[POOLED across all repeats — more data, but same-region rows "
          f"across repeats are not fully independent]")
    print(f"  Regions WITH a shifted source    (n={len(with_src)}): "
          f"median delta_dfa = {with_src.median():+.4f}")
    print(f"  Regions WITHOUT a shifted source (n={len(without_src)}): "
          f"median delta_dfa = {without_src.median():+.4f}")
    if len(with_src) > 0 and len(without_src) > 0:
        u_stat, p_val = sp_stats.mannwhitneyu(with_src, without_src, alternative="greater")
        print(f"  Mann-Whitney U (with > without), one-sided p = {p_val:.4f}")

    if n_repeats > 1:
        print(f"\n[PAIRED BY REPEAT — one (with-median - without-median) per "
              f"repeat, the more defensible version since each repeat is a "
              f"genuinely independent simulation]")
        per_repeat_diffs = []
        for r in range(n_repeats):
            df_r = df[df["repeat"] == r]
            w = df_r.loc[df_r["has_shifted_source"], "delta_dfa_shift_half"].dropna()
            wo = df_r.loc[~df_r["has_shifted_source"], "delta_dfa_shift_half"].dropna()
            if len(w) > 0 and len(wo) > 0:
                per_repeat_diffs.append(w.median() - wo.median())
        per_repeat_diffs = np.array(per_repeat_diffs)
        print(f"  Per-repeat (with-median - without-median): {np.round(per_repeat_diffs, 4).tolist()}")
        print(f"  Mean of per-repeat differences: {per_repeat_diffs.mean():+.4f}")
        print(f"  Fraction of repeats where with > without: {(per_repeat_diffs > 0).mean():.1%}")
        if len(per_repeat_diffs) >= 5:
            try:
                w_stat, p_wilcoxon = sp_stats.wilcoxon(per_repeat_diffs, alternative="greater")
                print(f"  Wilcoxon signed-rank test (with > without across "
                      f"repeats), one-sided p = {p_wilcoxon:.4f}")
            except ValueError as e:
                print(f"  Wilcoxon test not computable: {e}")
        else:
            print(f"  (Need >=5 repeats for a meaningful Wilcoxon signed-rank "
                  f"test; only {len(per_repeat_diffs)} usable here.)")

    print(
        "\nIf the with/without medians are similar and p-values are not "
        "small, that means leakage smears the shift roughly EQUALLY across "
        "the whole head regardless of which source actually changed — "
        "direct evidence for Reviewer 2's concern that widespread regional "
        "significance may not reflect genuine spatial breadth. If regions "
        "WITH a shifted source consistently show a larger delta, that's "
        "evidence the pipeline retains meaningful spatial specificity for "
        "DETECTING CHANGE even though Experiment A showed its ABSOLUTE "
        "values are leakage-contaminated."
    )
    return df


# ─────────────────────────────────────────────────────────────────────────
# 3. Experiment B — stimulus-only injection, ground-truth intrinsic
#    dynamics held IDENTICAL between "sim_rest" and "sim_task"
# ─────────────────────────────────────────────────────────────────────────

def build_evoked_kernel(fs=pl.FS, amplitude=3.0, latency_s=0.25, width_s=0.08):
    """A simple Gaussian bump evoked kernel, one per stimulus cycle."""
    step = int(round(STIM_CYCLE_S * fs))
    t = np.arange(step) / fs
    return amplitude * np.exp(-0.5 * ((t - latency_s) / width_s) ** 2)


def run_experiment_b(n_active_voxels=40, duration_s=120.0, hurst_true=0.5,
                      output_dir=RESULTS_DIR, seed=1):
    """
    Two conditions, IDENTICAL intrinsic per-voxel fGn dynamics (same
    waveform draw). "sim_task" additionally has the evoked kernel added
    every STIM_CYCLE_S seconds; "sim_rest" does not. Everything else
    (forward operator, inverse, thresholding, block-aware metrics) is
    identical. Any DFA/Hurst/autocorr difference between the two
    reconstructed conditions is, by construction, ENTIRELY attributable
    to the added stimulus timing — there is no other explanation available
    in this simulation, because intrinsic dynamics never changed.
    """
    import mne

    os.makedirs(output_dir, exist_ok=True)
    fs = pl.FS
    T = int(duration_s * fs)
    step = int(round(STIM_CYCLE_S * fs))

    # See the matching comment in run_experiment_a: rename_channels() must
    # run before load_template_mri_and_set_montage() so channel names match
    # the standard_1005 montage.
    info = mne.create_info(
        ch_names=[str(i) for i in range(1, 65)], sfreq=fs, ch_types="eeg"
    )
    dummy_raw = mne.io.RawArray(np.zeros((64, 10)), info, verbose=False)
    dummy_raw = pl.rename_channels(dummy_raw)
    dummy_raw, vol_src, subjects_dir = pl.load_template_mri_and_set_montage(dummy_raw)
    # positions into vol_src[0]['vertno'] (surviving/in-use dipoles, which
    # is what the gain matrix's columns correspond to) — NOT
    # len(vol_src[0]['rr']) (all candidate points, most of which are
    # omitted by the BEM inside/outside and mindist checks). See the
    # docstring in build_synthetic_raw for why using 'rr' here silently
    # zeroed the entire simulated signal. Experiment B pools all
    # reconstructed voxels into one whole-brain signal, so unlike
    # Experiment A we never need to map these positions back to grid
    # indices afterward.
    n_used = len(vol_src[0]["vertno"])

    rng = np.random.default_rng(seed)
    active_positions = rng.choice(n_used, size=n_active_voxels, replace=False)

    # IDENTICAL intrinsic waveforms for both conditions
    intrinsic = np.stack([
        generate_fgn(T, hurst_true, seed=int(2e6 + i)) for i in range(n_active_voxels)
    ])

    kernel = build_evoked_kernel(fs=fs)
    task_waveforms = intrinsic.copy()
    onsets = pl.get_stim_onsets_samples(T, fs=fs, cycle_s=STIM_CYCLE_S)
    for o in onsets:
        end = min(o + step, T)
        task_waveforms[:, o:end] += kernel[: end - o]

    results = {}
    for cond_name, waveforms in [("sim_rest", intrinsic), ("sim_task", task_waveforms)]:
        raw, fwd = build_synthetic_raw(dummy_raw.info, vol_src, active_positions, waveforms, fs=fs)
        noise_cov = mne.compute_raw_covariance(raw, verbose=False)
        inv = mne.minimum_norm.make_inverse_operator(
            raw.info, fwd, noise_cov, loose=1, depth=0.8, verbose=False
        )
        stc = mne.minimum_norm.apply_inverse_raw(
            raw, inv, lambda2=1.0 / 9.0, method=pl.SL_METHOD, verbose=False
        )
        region_map, _ = pl.build_region_voxel_map(stc, vol_src, subjects_dir)
        # pool ALL reconstructed voxels into one whole-brain population
        # signal for a simple headline comparison (per-region breakdown
        # follows the same pattern as analyse_region if needed)
        block_lengths = [stc.data.shape[1]]
        binary, active_t = pl.binarise_voxels(stc.data)
        results[cond_name] = {
            "dfa_alpha": dfa_ba(active_t, block_lengths),
            "hurst_H": hurst_exponent_ba(active_t, block_lengths),
            "autocorr_decay": autocorr_decay_ba(active_t, block_lengths)[1],
        }

    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "condition"})
    path = op.join(output_dir, "experiment_b_stimulus_only_injection.csv")
    df.to_csv(path, index=False)
    print(f"Saved -> {path}")
    print(df.to_string(index=False))
    print(
        "\nInterpretation: intrinsic source dynamics were IDENTICAL between "
        "sim_rest and sim_task by construction (hurst_true="
        f"{hurst_true} for both). Any DFA/Hurst/autocorr difference shown "
        "above is produced ENTIRELY by the injected stimulus timing, not "
        "by any change in intrinsic criticality. Compare the SIZE of this "
        "simulated, stimulus-only shift to the size of the real rest-vs-"
        "task shift reported in Table 1/Fig ~3 of the manuscript."
    )
    return df


# ─────────────────────────────────────────────────────────────────────────
# 4. CLI
# ─────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["A", "B", "C", "both", "all", "selftest"],
                        default="selftest",
                        help="'both' runs A+B (original pair); 'all' runs A+B+C.")
    parser.add_argument("--n-voxels", type=int, default=40)
    parser.add_argument("--duration-s", type=float, default=120.0)
    parser.add_argument("--h-shift", type=float, default=0.3,
                        help="Experiment C only: intrinsic H shift applied "
                             "to 'shifted' sources (default 0.3).")
    parser.add_argument("--n-repeats", type=int, default=1,
                        help="Experiment C only: number of independent "
                             "simulation repeats to pool (default 1). Use "
                             "e.g. 8-10 for a statistically defensible "
                             "spatial-specificity test before it goes in a "
                             "rebuttal — see run_experiment_c's docstring.")
    parser.add_argument("--output", default=RESULTS_DIR)
    args = parser.parse_args()

    if args.experiment == "selftest":
        self_test_fgn_generator()
        return
    if args.experiment in ("A", "both", "all"):
        run_experiment_a(n_active_voxels=args.n_voxels, duration_s=args.duration_s,
                         output_dir=args.output)
    if args.experiment in ("B", "both", "all"):
        run_experiment_b(n_active_voxels=args.n_voxels, duration_s=args.duration_s,
                         output_dir=args.output)
    if args.experiment in ("C", "all"):
        run_experiment_c(n_active_voxels=args.n_voxels, duration_s=args.duration_s,
                         h_shift=args.h_shift, output_dir=args.output,
                         n_repeats=args.n_repeats)


if __name__ == "__main__":
    main()
