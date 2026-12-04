#!/usr/bin/env python
# coding: utf-8

# # EEG Criticality Pipeline — Voxel-Level Spatial Analysis (v7)
#
# **Bugs fixed in v6**
#
# | Bug | Root cause | Fix |
# |-----|-----------|-----|
# | `IndexError: vol_src[1]` | Volume source space has **one** element `[0]`, not lh/rh split | All coords from `vol_src[0]` only |
# | `stc.vertices` treated as `[lh, rh]` | `VolSourceEstimate.vertices` is a **single flat array** | Use `stc.vertices` directly as row indices |
# | HCPMMP1 atlas on volume space | HCPMMP1 is a *surface* atlas; volume STC has no surface vertices | Switch to `mne.get_volume_labels_from_src` with `aparc+aseg` |
# | Kernel crash / OOM | `apply_inverse_raw` on 321 seconds (321 960 samples) with free orientations | Crop raw to `MAX_DURATION_S` before inversion |
#
# **v7 changes — responses to peer review**
#
# | Reviewer concern | Fix |
# |---|---|
# | R1-Major-2: geo1/geo2/geo3 (and word1/2/3) concatenated as if temporally continuous, contaminating DFA/Hurst/spectral/autocorr/avalanches | Every sequential metric now routed through `block_aware_metrics.py`, which never lets a window, lag, or avalanche link cross a block splice. `block_lengths` is saved/loaded alongside the voxel data. Resting (1 block) is numerically unchanged. |
# | R1-Major-3: task vs rest confounded with periodic 2s-on/3s-cycle stimulation | New §9: trial-locked averaging, residualised (stimulus-subtracted) metrics, and a rest-data surrogate with an injected stimulus-locked component at the task cadence, to test whether stimulus timing alone can produce the rest→task shift. |
# | R1-Minor-1/2/3: thresholded counts aren't continuous dynamics; no threshold-sensitivity or active-fraction/zero-count reporting | New §10: threshold sweep over `THRESHOLD_K_SWEEP`, `active_fraction`/`zero_count_fraction` reporting, and a parallel **continuous** (non-thresholded, Hilbert-envelope) DFA/Hurst computed alongside the thresholded-count versions. |
# | R1-Major-1 (forward/inverse leakage validation) | Not addressed in this file — see the separate `criticality_forward_simulation.py`, which imports the region-mapping and metric functions defined here. |
#
# **Pipeline overview**
#
# 1. Imports & config
# 2. EEG loading helpers (with crop)
# 3. Source localisation
# 4. Voxel extraction with `aparc+aseg` atlas (correct vol-space labels)
# 5. Criticality metric functions (voxel-level, spatially-aware, block-aware)
# 6. Per-region analysis (thresholded + continuous + threshold-sweep)
# 7. Multi-subject runner
# 8. Visualisation
# 9. Trial-locked / residualised / stimulus-surrogate analysis (task confound)
# 10. Threshold-sensitivity sweep runner

# ## 1. Imports & configuration

# In[ ]:


import mne
import numpy as np
import os
import os.path as op
import warnings
from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
from mne.datasets import fetch_fsaverage
from mne.minimum_norm import apply_inverse_raw

# v7: block-boundary-aware replacements for every sequential metric.
# See block_aware_metrics.py docstring for why this matters (R1-Major-2).
from block_aware_metrics import (
    branching_ratio_ba, dfa_ba, spectral_exponent_ba, hurst_exponent_ba,
    find_avalanches_ba, susceptibility_and_cv_ba, autocorr_decay_ba,
    block_slices, validate_block_lengths,
)

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────
# Every path can be overridden with an environment variable, so nothing needs
# to be edited in this file (see README, "Data layout"). Defaults are the
# paths used for the paper.
RESTING_FOLDER = os.environ.get("CRIT_RESTING_DIR",   "/data/eeg_data/resting files/")   # resting .cnt files
TASK_FOLDER    = os.environ.get("CRIT_TASK_DIR",      "/data/eeg_data/task files/")      # task .cnt files
PARADIGM_CSV   = os.environ.get("CRIT_PARADIGM_CSV",  "/data/eeg_data/metadata/paradigm_file_EEG_experiment.csv")
ELECTRODE_TXT  = os.environ.get("CRIT_ELECTRODE_TXT", "/data/eeg_data/metadata/Electrode_Names.txt")
SL_OUTPUT_DIR  = os.environ.get("CRIT_SL_DIR",        "/data/sl_data/sl_voxel_raw")      # source time courses (.npy)
RESULTS_DIR    = os.environ.get("CRIT_RESULTS_DIR",   "criticality_results_voxel_v7")

# ── Source localisation ────────────────────────────────────────────────
SL_METHOD        = "sLORETA"
VOL_SRC_POS_MM   = 10.0
MAX_DURATION_S   = 120.0     # resting: crop to this; task: set per-condition

# ── Criticality ────────────────────────────────────────────────────────
FS                      = 1000   # Hz
THRESHOLD_K             = 2.0
GRID_SPACING_M          = VOL_SRC_POS_MM * 1e-3
ADJ_RADIUS_M            = GRID_SPACING_M * 1.5
MIN_AVALANCHES          = 10
DFA_N_SCALES            = 20
DFA_MAX_SCALE_FRAC      = 0.25
SPEC_F_LOW, SPEC_F_HIGH = 1.0, 100.0
MAX_LAG_AUTOCORR        = 200
SUBJECT_IDS = [f"{i:03d}" for i in range(2, 17)]
print(SUBJECT_IDS)

# ── v7: threshold sensitivity (R1-Minor-1/3) ───────────────────────────
# THRESHOLD_K is still the "primary" threshold reported in METRICS_CONFIG;
# THRESHOLD_K_SWEEP additionally re-runs every thresholded metric at each
# of these k values so the paper can report/plot sensitivity to the
# arbitrary threshold choice, rather than reporting one k with no
# justification (R1-Minor-1).
THRESHOLD_K_SWEEP = [1.5, 2.0, 2.5, 3.0]

# ── v7: stimulus / trial timing (R1-Major-3) ───────────────────────────
# Both task conditions present a 2-s stimulus every 3-s cycle. Used by
# §9 to build trial-locked averages, residualised signals, and
# schedule-matched surrogates for the rest condition.
STIM_CYCLE_S   = 3.0
STIM_ON_S      = 2.0
TRIAL_WINDOW_S = (-0.5, 2.5)   # window around each stim onset for ERP-style averaging

# ── Conditions to analyse ──────────────────────────────────────────────
# Each entry: (condition_name, source_type)
# source_type = "resting"  → load from RESTING_FOLDER, crop to MAX_DURATION_S
#             = "task_geo" → concatenate geo1+geo2+geo3 from task file
#             = "task_word"→ concatenate word1+word2+word3 from task file
CONDITIONS = ["resting", "task_geo", "task_word"]


# ## 2. EEG loading helpers

# In[17]:


# ── Paradigm utilities ────────────────────────────────────────────────

def load_paradigm():
    """Return dict: {participant_id (int): {col: value}}"""
    df = pd.read_csv(PARADIGM_CSV)
    result = {}
    for _, row in df.iterrows():
        pid = int(row["Participant ID"])
        result[pid] = row.to_dict()
    return result

_PARADIGM = None   # loaded on first use

def get_task_windows(subject_number):
    """
    Return the six (start, end) windows (seconds) within the task .cnt file.
    Keys: geo1, word1, geo2, word2, geo3, word3
    """
    global _PARADIGM
    if _PARADIGM is None:
        _PARADIGM = load_paradigm()
    row = _PARADIGM[subject_number]
    windows = {}
    for seg in ["geo1", "word1", "geo2", "word2", "geo3", "word3"]:
        windows[seg] = (float(row[f"start {seg}"]), float(row[f"end {seg}"]))
    return windows


def get_cnt_files(folder):
    """Yield sorted full paths of all .cnt files in folder."""
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".cnt"):
            yield os.path.join(folder, fname)


def subject_id_from_path(path):
    """Extract zero-padded 3-digit subject code from a .cnt filename."""
    return op.basename(path).split(" ")[0].split("_")[0].zfill(3)


# ── Raw loading ────────────────────────────────────────────────────────

def load_raw_resting(filename, max_duration_s=MAX_DURATION_S):
    """
    Load a resting .cnt file.
    Crops to the first max_duration_s seconds (enough for all metrics).
    """
    raw = mne.io.read_raw_cnt(filename, preload=False)
    raw.set_eeg_reference("average", projection=True)
    end_t = min(max_duration_s, raw.n_times / raw.info["sfreq"])
    raw.crop(tmin=0.0, tmax=end_t)
    raw.load_data()
    print(f"  [rest] Cropped 0 → {end_t:.1f}s  ({raw.n_times} samples)")
    return raw


def load_raw_task_segment(filename, tmin, tmax):
    """
    Load a single time window from a task .cnt file.
    Used to source-localise one geo or word block.
    """
    raw = mne.io.read_raw_cnt(filename, preload=False)
    raw.set_eeg_reference("average", projection=True)
    tmax_safe = min(tmax, raw.n_times / raw.info["sfreq"])
    raw.crop(tmin=tmin, tmax=tmax_safe)
    raw.load_data()
    print(f"  [task] Cropped {tmin:.2f} → {tmax_safe:.2f}s  ({raw.n_times} samples)")
    return raw


def rename_channels(raw):
    """Map integer channel labels → standard 10-05 names; drop aux channels."""
    with open(ELECTRODE_TXT, "r") as f:
        electrodes = (
            f.read().upper()
            .replace("Z", "z")
            .replace("FP", "Fp")
            .split("\n")
        )
    mapping = {str(i + 1): name for i, name in enumerate(electrodes)}
    mapping["60"] = "POO7"
    mapping["64"] = "POO8"
    raw.rename_channels(mapping)
    aux = [ch for ch in ["BP1","BP2","BP3","BP4","HL1","HL2"]
           if ch in raw.ch_names]
    raw.drop_channels(aux)
    return raw


# ## 3. Source localisation

# In[18]:


def load_template_mri_and_set_montage(raw):
    """Build volume source space and apply standard_1005 montage."""
    fs_dir       = fetch_fsaverage(verbose=True)
    subjects_dir = op.dirname(fs_dir)
    bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    mri = op.join(fs_dir, "mri", "T1.mgz")
    vol_src = mne.setup_volume_source_space(
        "fsaverage", mri=mri, pos=VOL_SRC_POS_MM, bem=bem,
        subjects_dir=subjects_dir, add_interpolator=True, verbose=True
    )
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"))
    return raw, vol_src, subjects_dir


def perform_source_localization(raw, vol_src, method=SL_METHOD):
    """
    Forward → noise cov → inverse → VolSourceEstimate.
    stc.vertices is a list-of-one-array: use stc.vertices[0].
    """
    fs_dir = fetch_fsaverage(verbose=False)
    bem    = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd    = mne.make_forward_solution(
        raw.info, trans="fsaverage", src=vol_src, bem=bem,
        eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose=False
    )
    print("  Forward computed.")
    noise_cov = mne.compute_raw_covariance(raw, verbose=False)
    inv = mne.minimum_norm.make_inverse_operator(
        raw.info, fwd, noise_cov, loose=1, depth=0.8, verbose=False
    )
    print("  Inverse computed.")
    stc = apply_inverse_raw(raw, inv, lambda2=1.0/9.0, method=method, verbose=False)
    verts = stc.vertices[0]   # list-of-one-array → unwrap
    print(f"  STC done. shape={stc.data.shape}  n_verts={len(verts)}")
    return stc


# ## 4. Voxel extraction and atlas labelling
# 
# ### Why `aparc+aseg` instead of `HCPMMP1_combined`
# 
# `HCPMMP1_combined` is a **surface** parcellation — it assigns labels to
# vertices on the cortical surface mesh.  A volume source space has no
# surface vertices; its sources are points on a regular 3-D grid inside
# the skull.  Trying to match surface vertex IDs to grid indices produces
# empty regions or wrong assignments.
# 
# `mne.get_volume_labels_from_src` reads the subject's `aparc+aseg.mgz`
# MRI segmentation and maps each source grid point to the anatomical
# region whose voxel it falls inside.  The returned labels have
# `.vertices` that are **direct row indices into `stc.data`** — no
# further index arithmetic needed.

# In[19]:


def get_volume_coords(vol_src, stc):
    """
    MRI coordinates (metres) of the active source voxels.
    stc.vertices is a list-of-one-array for VolSourceEstimate: use stc.vertices[0].
    """
    all_rr = vol_src[0]["rr"]
    coords = all_rr[stc.vertices[0]]
    return coords.astype(np.float32)


# Embedded FreeSurfer aparc+aseg label look-up table.
# Avoids mne.get_volume_labels_from_src which requires vol_src to have
# been built from the segmentation volume (ours was built from T1.mgz).
_ASEG_LUT = {
    0:"Unknown", 2:"Left-Cerebral-White-Matter", 3:"Left-Cerebral-Cortex",
    4:"Left-Lateral-Ventricle", 5:"Left-Inf-Lat-Vent",
    7:"Left-Cerebellum-White-Matter", 8:"Left-Cerebellum-Cortex",
    10:"Left-Thalamus", 11:"Left-Caudate", 12:"Left-Putamen",
    13:"Left-Pallidum", 14:"3rd-Ventricle", 15:"4th-Ventricle",
    16:"Brain-Stem", 17:"Left-Hippocampus", 18:"Left-Amygdala",
    24:"CSF", 26:"Left-Accumbens", 28:"Left-VentralDC",
    31:"Left-choroid-plexus",
    41:"Right-Cerebral-White-Matter", 42:"Right-Cerebral-Cortex",
    43:"Right-Lateral-Ventricle", 44:"Right-Inf-Lat-Vent",
    46:"Right-Cerebellum-White-Matter", 47:"Right-Cerebellum-Cortex",
    49:"Right-Thalamus", 50:"Right-Caudate", 51:"Right-Putamen",
    52:"Right-Pallidum", 53:"Right-Hippocampus", 54:"Right-Amygdala",
    58:"Right-Accumbens", 60:"Right-VentralDC", 63:"Right-choroid-plexus",
    85:"Optic-Chiasm",
    251:"CC-Posterior", 252:"CC-Mid-Posterior", 253:"CC-Central",
    254:"CC-Mid-Anterior", 255:"CC-Anterior",
}
_DK = [
    "bankssts","caudalanteriorcingulate","caudalmiddlefrontal","cuneus",
    "entorhinal","fusiform","inferiorparietal","inferiortemporal",
    "isthmuscingulate","lateraloccipital","lateralorbitofrontal","lingual",
    "medialorbitofrontal","middletemporal","parahippocampal","paracentral",
    "parsopercularis","parsorbitalis","parstriangularis","pericalcarine",
    "postcentral","posteriorcingulate","precentral","precuneus",
    "rostralanteriorcingulate","rostralmiddlefrontal","superiorfrontal",
    "superiorparietal","superiortemporal","supramarginal","frontalpole",
    "temporalpole","transversetemporal","insula",
]
for _i, _n in enumerate(_DK):
    _ASEG_LUT[1000 + _i] = f"ctx-lh-{_n}"
    _ASEG_LUT[2000 + _i] = f"ctx-rh-{_n}"


def build_region_voxel_map(stc, vol_src, subjects_dir):
    """
    Assign each source voxel to an anatomical region using aparc+aseg.mgz.

    Method: load the segmentation with nibabel, convert source RAS coords
    (metres) to voxel indices via the affine inverse, read the label ID
    at each voxel, map to names via _ASEG_LUT.

    Returns
    -------
    region_map : dict  {name: {voxel_indices, coords}}
    all_coords : (n_used, 3) float32
    """
    import nibabel as nib

    all_coords = get_volume_coords(vol_src, stc)
    n_used = all_coords.shape[0]

    aseg_path = op.join(subjects_dir, "fsaverage", "mri", "aparc+aseg.mgz")
    aseg_img  = nib.load(aseg_path)
    aseg_data = np.asarray(aseg_img.dataobj, dtype=np.int32)
    inv_aff   = np.linalg.inv(aseg_img.affine)

    coords_mm = all_coords * 1000.0
    ones      = np.ones((n_used, 1), dtype=np.float32)
    vox_f     = (inv_aff @ np.hstack([coords_mm, ones]).T).T[:, :3]
    vox_idx   = np.clip(np.round(vox_f).astype(int), 0,
                        np.array(aseg_data.shape) - 1)

    label_ids   = aseg_data[vox_idx[:, 0], vox_idx[:, 1], vox_idx[:, 2]]
    label_names = np.array([_ASEG_LUT.get(int(lid), f"label_{lid}")
                             for lid in label_ids])

    region_map = {}
    for rname in np.unique(label_names):
        row_idx = np.where(label_names == rname)[0].astype(np.int32)
        region_map[rname] = {
            "voxel_indices": row_idx,
            "coords":        all_coords[row_idx],
        }

    n_total = sum(len(v["voxel_indices"]) for v in region_map.values())
    print(f"  Region map: {len(region_map)} regions, "
          f"{n_total}/{n_used} voxels assigned")
    return region_map, all_coords


def save_subject_voxel_data(stc, vol_src, subjects_dir, sub_code,
                             condition="resting", block_lengths=None):
    """
    Save raw voxel data and region map to disk.

    Parameters
    ----------
    block_lengths : list[int] or None
        Samples contributed by each physically-contiguous recording block
        that makes up stc.data along the time axis, in order, summing to
        stc.data.shape[1]. For "resting" this is naturally a single block.
        For "task_geo"/"task_word" this MUST be the three per-segment
        lengths from source_localise_task_condition — passing None here
        for a task condition silently collapses to a single block and
        re-introduces the R1-Major-2 concatenation artifact, so callers
        for task conditions must supply it explicitly.
    """
    os.makedirs(SL_OUTPUT_DIR, exist_ok=True)
    prefix = op.join(SL_OUTPUT_DIR, f"sub_{sub_code}_{condition}")

    region_map, all_coords = build_region_voxel_map(stc, vol_src, subjects_dir)

    if block_lengths is None:
        block_lengths = [stc.data.shape[1]]
    block_lengths = [int(b) for b in block_lengths]
    if sum(block_lengths) != stc.data.shape[1]:
        raise ValueError(
            f"block_lengths {block_lengths} sum to {sum(block_lengths)} "
            f"but stc.data has {stc.data.shape[1]} samples"
        )
    np.save(f"{prefix}_block_lengths.npy", np.array(block_lengths, dtype=int))

    np.save(f"{prefix}_stc_data.npy", stc.data.astype(np.float32))
    np.save(f"{prefix}_coords.npy",   all_coords.astype(np.float32))
    np.save(f"{prefix}_times.npy",    stc.times.astype(np.float32))

    npz_dict = {}
    for name, info in region_map.items():
        safe = name.replace("-", "_").replace(" ", "_").replace("+", "PLUS")
        npz_dict[f"{safe}__idx"]    = info["voxel_indices"]
        npz_dict[f"{safe}__coords"] = info["coords"]
    np.savez_compressed(f"{prefix}_region_map.npz", **npz_dict)

    print(f"  Saved: stc_data {stc.data.shape}, "
          f"coords {all_coords.shape}, {len(region_map)} regions, "
          f"block_lengths={block_lengths}")
    return region_map, all_coords


def load_subject_voxel_data(sub_code, condition="resting"):
    """
    Load previously saved voxel-level data.

    Returns
    -------
    stc_data, all_coords, times, region_map, block_lengths
        block_lengths : list[int] — see save_subject_voxel_data. Falls back
        to a single block (whole-series) if a legacy v6 cache (saved before
        this field existed) is found, so old .npy caches remain loadable —
        they just don't get the concatenation fix until re-run.
    """
    prefix = op.join(SL_OUTPUT_DIR, f"sub_{sub_code}_{condition}")
    stc_data   = np.load(f"{prefix}_stc_data.npy")
    all_coords = np.load(f"{prefix}_coords.npy")
    times      = np.load(f"{prefix}_times.npy")

    npz = np.load(f"{prefix}_region_map.npz", allow_pickle=True)
    safe_names = {k.rsplit("__", 1)[0] for k in npz.files}
    region_map = {}
    for safe in safe_names:
        region_map[safe] = {
            "voxel_indices": npz[f"{safe}__idx"],
            "coords":        npz[f"{safe}__coords"],
        }

    bl_path = f"{prefix}_block_lengths.npy"
    if op.exists(bl_path):
        block_lengths = np.load(bl_path).astype(int).tolist()
    else:
        print(f"  [warn] no block_lengths cache for sub_{sub_code}_{condition} "
              f"(legacy v6 data) — treating as a single block. Re-run "
              f"source localisation to get the block-aware fix.")
        block_lengths = [stc_data.shape[1]]

    print(f"Loaded sub_{sub_code}_{condition}: "
          f"stc_data {stc_data.shape}, {len(region_map)} regions, "
          f"block_lengths={block_lengths}")
    return stc_data, all_coords, times, region_map, block_lengths


# ## 5. Criticality metric functions
#
# All metrics operate on the raw voxels of one region at a time.
#
# **Population activity** `active_t[t]` = number of voxels active at
# timestep t (after per-voxel thresholding) is the 1-D signal fed to DFA,
# branching ratio, spectral exponent, Hurst, susceptibility, and
# autocorrelation.  This is the Beggs & Plenz (2003) framework applied
# directly to the source-space grid.
#
# **v7 note:** the naive whole-series versions of `branching_ratio`, `dfa`,
# `spectral_exponent`, `hurst_exponent`, `autocorr_decay`, `find_avalanches`
# and `susceptibility_and_cv` below are kept ONLY as a reference (they are
# what the block-aware self-test in `block_aware_metrics.py` compares
# against to show the concatenation artifact). `analyse_region` in §6 calls
# the block-boundary-aware versions (`*_ba`, imported from
# `block_aware_metrics.py`) exclusively — the functions below are not part
# of the main analysis path anymore.

# ### 5a. Binarisation and population activity

# In[20]:


def binarise_voxels(voxel_data, k=THRESHOLD_K, ref=None):
    """
    Per-voxel threshold at mean + k*std.

    Parameters
    ----------
    voxel_data : (n_vox, T)

    Returns
    -------
    binary   : (n_vox, T) int8
    active_t : (T,) float32  — count of active voxels per timestep
    """
    # v4: `ref` = (means, stds), each (n_vox, 1), lets a short window be
    # thresholded with the statistics of the whole condition, so windows of
    # one recording share one threshold instead of each re-normalising itself.
    if ref is None:
        means = voxel_data.mean(axis=1, keepdims=True)
        stds  = voxel_data.std(axis=1,  keepdims=True)
    else:
        means, stds = ref
    binary   = (voxel_data > means + k * stds).astype(np.int8)
    active_t = binary.sum(axis=0).astype(np.float32)
    return binary, active_t


def threshold_diagnostics(binary, active_t):
    """
    v7 — R1-Minor-3: "report the threshold sensitivity, event rate, active
    fraction, zero-count proportion, and number of source voxels per
    region or condition."

    Returns
    -------
    dict with active_fraction (mean fraction of voxels active per
    timestep), zero_count_fraction (fraction of timesteps with NO active
    voxel at all — the population count is degenerate there), and
    event_rate_hz (active events per voxel per second, at FS).
    """
    n_vox, T = binary.shape
    if n_vox == 0 or T == 0:
        return {"active_fraction": np.nan, "zero_count_fraction": np.nan,
                "event_rate_hz": np.nan}
    active_fraction = float(binary.mean())
    zero_count_fraction = float(np.mean(active_t == 0))
    event_rate_hz = float(binary.sum() / (n_vox * T) * FS)
    return {"active_fraction": active_fraction,
            "zero_count_fraction": zero_count_fraction,
            "event_rate_hz": event_rate_hz}


def continuous_envelope(voxel_data):
    """
    v7 — R1-Minor-1: "distinguish [thresholded-count DFA/Hurst] from
    continuous-signal DFA or Hurst, and provide threshold-sensitivity and
    parallel continuous regional-signal or amplitude-envelope analyses."

    Builds a single continuous regional signal WITHOUT thresholding: the
    analytic-signal (Hilbert) amplitude envelope of each voxel, averaged
    across voxels in the region. This retains amplitude information that
    binarise_voxels discards, and is not dependent on threshold k or
    event rate — it is fed to dfa_ba/hurst_exponent_ba exactly like
    active_t, so the two are directly comparable region-by-region.

    Parameters
    ----------
    voxel_data : (n_vox, T) raw source amplitudes

    Returns
    -------
    envelope : (T,) float32 — mean Hilbert amplitude envelope across voxels
    """
    if voxel_data.shape[0] == 0:
        return np.zeros(voxel_data.shape[1], dtype=np.float32)
    analytic = sp_signal.hilbert(voxel_data.astype(float), axis=1)
    env = np.abs(analytic).mean(axis=0)
    return env.astype(np.float32)


def build_spatial_adjacency(coords, radius_m=ADJ_RADIUS_M):
    """
    Boolean adjacency matrix: True where distance < radius_m.

    Parameters
    ----------
    coords : (n_vox, 3) MRI coordinates in metres

    Returns
    -------
    adj : (n_vox, n_vox) bool
    """
    n = len(coords)
    if n == 0:
        return np.zeros((0, 0), dtype=bool)
    d2  = np.sum((coords[:, None] - coords[None, :]) ** 2, axis=2)
    adj = (d2 < radius_m ** 2) & ~np.eye(n, dtype=bool)
    return adj


# ### 5b. Branching ratio σ
# 
# σ = ⟨ A(t+1) / A(t) ⟩  over timesteps where A(t) > 0.
# 
# σ = 1 → critical (each active voxel spawns exactly one active descendant).  
# σ < 1 → subcritical (activity decays).  σ > 1 → supercritical (runaway).

# In[21]:


def branching_ratio(active_t):
    a_now, a_next = active_t[:-1], active_t[1:]
    valid = a_now > 0
    if valid.sum() < 10:
        return np.nan
    return float((a_next[valid] / a_now[valid]).mean())


# ### 5c. Detrended Fluctuation Analysis (DFA)
# 
# Run on `active_t`.  Exponent α ≈ 1.0 → pink noise (critical).

# In[22]:


def dfa(active_t, n_scales=DFA_N_SCALES, max_frac=DFA_MAX_SCALE_FRAC):
    ts = active_t.astype(float) - active_t.mean()
    y  = np.cumsum(ts)
    T  = len(ts)

    min_sc = 10
    max_sc = max(min_sc + 1, int(T * max_frac))
    scales = np.unique(
        np.logspace(np.log10(min_sc), np.log10(max_sc), n_scales).astype(int)
    )

    flucts, valid_sc = [], []
    for sc in scales:
        n_seg = T // sc
        if n_seg < 2:
            continue
        yc   = y[: n_seg * sc].reshape(n_seg, sc)
        x    = np.arange(sc, dtype=float)
        A    = np.column_stack([np.ones(sc), x])
        coef = np.linalg.lstsq(A, yc.T, rcond=None)[0]
        rms  = np.sqrt(np.mean((yc.T - A @ coef) ** 2, axis=0)).mean()
        if rms > 0:
            flucts.append(rms); valid_sc.append(sc)

    if len(valid_sc) < 4:
        return np.nan
    ls, lf = np.log10(valid_sc), np.log10(flucts)
    ok = np.isfinite(ls) & np.isfinite(lf)
    return float(np.polyfit(ls[ok], lf[ok], 1)[0]) if ok.sum() >= 4 else np.nan


# ### 5d. Spectral exponent β and Hurst exponent H

# In[23]:


def spectral_exponent(active_t, fs=FS, f_low=SPEC_F_LOW, f_high=SPEC_F_HIGH):
    nperseg = min(512, len(active_t) // 4)
    if nperseg < 32:
        return np.nan
    freqs, psd = sp_signal.welch(active_t.astype(float), fs=fs, nperseg=nperseg)
    mask = (freqs >= f_low) & (freqs <= f_high)
    if mask.sum() < 10:
        return np.nan
    slope, *_ = np.polyfit(np.log10(freqs[mask]),
                            np.log10(psd[mask] + 1e-30), 1)
    return float(-slope)


def hurst_exponent(active_t):
    ts = active_t.astype(float) - active_t.mean()
    T  = len(ts)
    min_w, max_w = 10, T // 4
    if max_w < min_w * 2:
        return np.nan

    windows = np.unique(
        np.logspace(np.log10(min_w), np.log10(max_w), 10).astype(int)
    )
    rs_vals = []
    for w in windows:
        n_win = T // w
        if n_win < 1:
            continue
        segs   = ts[: n_win * w].reshape(n_win, w)
        cumdev = np.cumsum(segs - segs.mean(axis=1, keepdims=True), axis=1)
        R      = cumdev.max(axis=1) - cumdev.min(axis=1)
        S      = segs.std(axis=1)
        ok     = S > 0
        if ok.sum() > 0:
            rs_vals.append((R[ok] / S[ok]).mean())

    if len(rs_vals) < 4:
        return np.nan
    lw  = np.log10(windows[:len(rs_vals)])
    lrs = np.log10(rs_vals)
    ok  = np.isfinite(lw) & np.isfinite(lrs)
    return float(np.polyfit(lw[ok], lrs[ok], 1)[0]) if ok.sum() >= 4 else np.nan


# ### 5e. Neuronal avalanches — spatiotemporal connected components
# 
# Two active events `(vox_i, t)` and `(vox_j, t')` belong to the same
# avalanche if they are both spatially adjacent (distance < `ADJ_RADIUS_M`)
# **and** temporally adjacent (|t − t'| = 1), or the same voxel across
# consecutive timesteps.  Uses union-find for efficiency.

# In[24]:


def find_avalanches(binary, adj):
    """
    Spatiotemporal connected-component avalanche detection.

    Parameters
    ----------
    binary : (n_vox, T) int8
    adj    : (n_vox, n_vox) bool

    Returns
    -------
    sizes     : (n_avalanches,) int  — total active (voxel, t) events per avalanche
    durations : (n_avalanches,) int  — timespan in steps
    """
    n_vox, T = binary.shape
    active_vox, active_t_arr = np.where(binary)
    if len(active_vox) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # (vox, t) → linear id
    idx_map = {}
    for vox, t in zip(active_vox, active_t_arr):
        idx_map[(int(vox), int(t))] = len(idx_map)
    N = len(idx_map)

    parent = list(range(N))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b

    neighbours = {v: list(np.where(adj[v])[0]) for v in range(n_vox)}

    for vox, t in zip(active_vox, active_t_arr):
        i = idx_map[(vox, t)]
        # same-timestep spatial neighbours
        for vox2 in neighbours[vox]:
            key = (vox2, t)
            if key in idx_map:
                union(i, idx_map[key])
        # next-timestep: same voxel + spatial neighbours
        if t + 1 < T:
            key = (vox, t + 1)
            if key in idx_map:
                union(i, idx_map[key])
            for vox2 in neighbours[vox]:
                key2 = (vox2, t + 1)
                if key2 in idx_map:
                    union(i, idx_map[key2])

    clusters = defaultdict(list)
    for (vox, t), i in idx_map.items():
        clusters[find(i)].append(t)

    sizes, durations = [], []
    for members_t in clusters.values():
        sizes.append(len(members_t))
        durations.append(max(members_t) - min(members_t) + 1)

    return np.array(sizes, dtype=int), np.array(durations, dtype=int)


def fit_power_law(data):
    data = np.asarray(data, dtype=float)
    data = data[data > 0]
    if len(data) < MIN_AVALANCHES:
        return np.nan, np.nan
    xmin  = data.min()
    n     = len(data)
    alpha = 1.0 + n / np.sum(np.log(data / xmin))
    sd    = np.sort(data)
    ecdf  = np.arange(1, n + 1) / n
    tcdf  = 1.0 - (sd / xmin) ** (1.0 - alpha)
    return float(alpha), float(np.max(np.abs(ecdf - tcdf)))


# ### 5f. Correlation eigenspectrum, susceptibility, autocorrelation, criticality index

# In[25]:


def correlation_eigenspectrum(voxel_data):
    """
    Eigenvalue spectrum of (n_vox × n_vox) inter-voxel correlation matrix.
    Compares against Marchenko-Pastur bulk edge (random matrix theory null).

    At criticality the largest eigenvalue diverges above the MP edge,
    analogous to magnetic susceptibility at a phase transition.
    """
    n_vox, T = voxel_data.shape
    if n_vox < 3:
        return {k: np.nan for k in ["largest_eigenvalue","eigenvalue_ratio",
                                    "n_signal_components","participation_ratio",
                                    "lambda_max_mp"]}
    C    = np.corrcoef(voxel_data)
    eigs = np.linalg.eigvalsh(C)[::-1]
    q    = n_vox / T
    lmp  = (1.0 + np.sqrt(q)) ** 2
    n_sig = int((eigs > lmp).sum())
    pr    = float(np.sum(eigs) ** 2 / np.sum(eigs ** 2))
    return {
        "eigenvalues":          eigs,
        "largest_eigenvalue":   float(eigs[0]),
        "eigenvalue_ratio":     float(eigs[0] / eigs[1]) if eigs[1] > 1e-10 else np.nan,
        "n_signal_components":  n_sig,
        "participation_ratio":  pr,
        "lambda_max_mp":        float(lmp),
    }


def susceptibility_and_cv(active_t):
    susc = float(active_t.var())
    mean = float(active_t.mean())
    cv   = float(active_t.std() / mean) if mean > 1e-10 else np.nan
    return susc, cv


def autocorr_decay(active_t, max_lag=MAX_LAG_AUTOCORR):
    ts  = active_t.astype(float) - active_t.mean()
    ac  = np.correlate(ts, ts, "full")
    ac  = ac[len(ac) // 2:][:max_lag]
    if ac[0] == 0:
        return ac, 0
    ac  /= ac[0]
    below = np.where(ac < 1.0 / np.e)[0]
    return ac, int(below[0]) if len(below) else max_lag


def criticality_index(sigma, alpha_dfa, alpha_av, beta):
    """Composite score in [0,1]; each metric scored by proximity to critical value."""
    pairs = [(sigma, 1.0, 0.5), (alpha_dfa, 1.0, 0.5),
             (alpha_av, 1.5, 0.5), (beta, 1.0, 0.5)]
    scores = [max(0.0, 1.0 - abs(v - c) / hw)
              for v, c, hw in pairs
              if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(scores)) if scores else np.nan


# ## 6. Per-region analysis

# In[26]:


_BASE_METRIC_KEYS = [
    "sigma","dfa_alpha","spectral_beta","hurst_H",
    "av_size_alpha","av_size_ks","av_n","av_dur_alpha","av_dur_mean",
    "eig_largest","eig_ratio","eig_n_signal","eig_participation_ratio",
    "susceptibility","cv","autocorr_decay","criticality_index",
    # v7 additions:
    "active_fraction","zero_count_fraction","event_rate_hz",
    "dfa_alpha_continuous","hurst_H_continuous",
    # v4 extras (only filled when analyse_region(extras=True)):
    "mr_m","mr_tau_ms","av_scaling_gamma","av_scaling_pred","av_scaling_dev",
]



def mr_branching_ba(active_t, block_lengths, kmax=40, min_pairs=2000):
    """
    Multistep-regression estimator of the branching parameter m and the
    implied intrinsic timescale tau = -1/ln(m) (in bins; bins are 1 ms here),
    after Wilting & Priesemann (2018, Nat Commun). For lags k = 1..kmax the
    regression slope r_k of A(t+k) on A(t) is computed using only pairs that
    lie inside one block; r_k = b * m**k is then fitted. Unlike the one-step
    estimator it is designed to be robust to subsampling, the situation of
    any EEG-based analysis.
    """
    from scipy.optimize import curve_fit
    A = np.asarray(active_t, float)
    # demean within each block first: blocks differ in mean activity, and a
    # pooled regression would otherwise read that level difference as
    # temporal persistence (the same reason DFA demeans per block)
    blocks = [A[st:en] - A[st:en].mean() for st, en in block_slices(block_lengths) if en - st > 60]
    ks, rs = [], []
    for k in range(1, kmax + 1):
        num = den = 0.0; npairs = 0
        for b in blocks:
            if len(b) > k + 10:
                x, y = b[:-k], b[k:]
                num += float(np.dot(x, y)); den += float(np.dot(x, x)); npairs += len(x)
        if npairs < min_pairs or den <= 1e-9:
            continue
        ks.append(k); rs.append(num / den)
    if len(ks) < 8 or max(rs) <= 0:
        return np.nan, np.nan
    ks, rs = np.array(ks, float), np.array(rs)
    try:
        popt, _ = curve_fit(lambda k, b, m: b * m ** k, ks, rs,
                            p0=[max(rs[0], 1e-3), 0.9],
                            bounds=([0.0, 0.0], [10.0, 1.2]), maxfev=4000)
    except Exception:
        return np.nan, np.nan
    m = float(popt[1])
    tau = -1.0 / np.log(m) if 0.0 < m < 1.0 else np.nan
    return m, float(tau)


def crackling_noise(sizes, durs, tau_size, alpha_dur, min_events=20, min_durations=4):
    """
    Crackling-noise scaling relation (Sethna et al. 2001; Friedman et al. 2012):
    the mean size <S>(T) of avalanches of duration T scales as T**gamma, and
    at criticality gamma = (alpha_dur - 1) / (tau_size - 1). Returns the
    gamma fitted from the data and the value predicted from the separately
    fitted exponents; |difference| has been used as a distance-to-criticality
    measure (Ma et al. 2019).

    The conditional size is summarised by the mean of log(size) at each
    duration (geometric mean), not the arithmetic mean: avalanche sizes are
    so heavy-tailed that the arithmetic mean of a sparse duration bin is
    biased low and rises with the bin count, which tilts the fitted slope
    even when sizes and durations are unrelated. Under multiplicative
    scaling, size = T**gamma * noise, the log-mean slope estimates gamma
    without that bias.
    """
    durs = np.asarray(durs); sizes = np.asarray(sizes, float)
    xs, ys = [], []
    for d in np.unique(durs):
        sel = durs == d
        if sel.sum() >= min_events and d >= 1:
            xs.append(np.log(d)); ys.append(np.mean(np.log(np.maximum(sizes[sel], 1e-12))))
    if len(xs) < min_durations:
        return np.nan, np.nan
    gamma = float(np.polyfit(xs, ys, 1)[0])
    pred = (alpha_dur - 1.0) / (tau_size - 1.0) if (np.isfinite(tau_size) and tau_size > 1.001
                                                    and np.isfinite(alpha_dur)) else np.nan
    return gamma, float(pred)


def analyse_region(region_name, voxel_data, coords, block_lengths,
                    k=THRESHOLD_K, threshold_sweep=None, adj_radius_m=None,
                    abs_threshold=False, thr_ref=None, extras=False):
    """
    All criticality metrics for one brain region. v7: every metric that
    depends on temporal sequence is now block-boundary-aware (see
    block_aware_metrics.py) — required because task conditions concatenate
    3 non-contiguous recording segments (R1-Major-2).

    Parameters
    ----------
    region_name : str
    voxel_data  : (n_vox, T)   raw source amplitudes
    coords      : (n_vox, 3)   MRI coords in metres
    block_lengths : list[int]  samples per contiguous block, summing to T.
        Pass [T] for a genuinely continuous recording (e.g. resting).
    k : float
        Primary threshold (mean + k*std) used for the headline thresholded
        metrics — kept as THRESHOLD_K=2.0 for continuity with prior results.
    threshold_sweep : list[float] or None
        If given (e.g. THRESHOLD_K_SWEEP), also compute sigma/dfa_alpha/
        active_fraction/zero_count_fraction at each k in this list, stored
        under `sigma_k{k}`, `dfa_alpha_k{k}`, etc. (R1-Minor-1/3: threshold
        sensitivity reporting). None skips the sweep (faster).

    Returns
    -------
    row : dict  flat scalars for one DataFrame row
    """
    n_vox, T = voxel_data.shape
    row = {"region": region_name, "n_voxels": n_vox, "n_timepoints": T}

    if n_vox == 0 or T < 500:
        for kk in _BASE_METRIC_KEYS:
            row[kk] = np.nan
        return row

    validate_block_lengths(np.zeros(T), block_lengths)

    # v3 (validation): signed signals such as raw sensor EEG are thresholded
    # on |z| so both polarities count as events, the usual sensor-level
    # avalanche convention. Source magnitudes are non-negative, so the
    # default (False) is unchanged for every existing analysis.
    if abs_threshold:
        z = voxel_data - voxel_data.mean(axis=1, keepdims=True)
        voxel_data = np.abs(z)

    # ── primary thresholded population signal ──────────────────────────
    binary, active_t = binarise_voxels(voxel_data, k=k, ref=thr_ref)

    row["sigma"]          = branching_ratio_ba(active_t, block_lengths)
    row["dfa_alpha"]      = dfa_ba(active_t, block_lengths)
    row["spectral_beta"]  = spectral_exponent_ba(active_t, block_lengths)
    row["hurst_H"]        = hurst_exponent_ba(active_t, block_lengths)

    # spatiotemporal avalanches — never link across a block boundary
    # v3: adj_radius_m lets sensor-space or coarse analyses use a neighbour
    # radius matched to their own spacing; None keeps the voxel default.
    adj = build_spatial_adjacency(coords, radius_m=adj_radius_m or ADJ_RADIUS_M)
    sizes, durs = find_avalanches_ba(binary, adj, block_lengths)
    row["av_n"] = len(sizes)
    if len(sizes) >= MIN_AVALANCHES:
        a_s, ks_s = fit_power_law(sizes)
        a_d, _    = fit_power_law(durs)
        row.update({"av_size_alpha": a_s, "av_size_ks": ks_s,
                    "av_dur_alpha":  a_d, "av_dur_mean": float(durs.mean())})
    else:
        row.update({"av_size_alpha": np.nan, "av_size_ks": np.nan,
                    "av_dur_alpha":  np.nan, "av_dur_mean": np.nan})

    if extras:
        # v4 field-standard additions (Wilting & Priesemann 2018 MR estimator;
        # crackling-noise scaling relation, Friedman et al. 2012)
        row["mr_m"], row["mr_tau_ms"] = mr_branching_ba(active_t, block_lengths)
        if len(sizes) >= MIN_AVALANCHES:
            row["av_scaling_gamma"], row["av_scaling_pred"] = crackling_noise(
                sizes, durs, row.get("av_size_alpha", np.nan), row.get("av_dur_alpha", np.nan))
        else:
            row["av_scaling_gamma"], row["av_scaling_pred"] = np.nan, np.nan
        row["av_scaling_dev"] = abs(row["av_scaling_gamma"] - row["av_scaling_pred"])

    # correlation eigenspectrum (per-timepoint statistic; not sequential,
    # so it is unaffected by block splices and is left as in v6)
    eig = correlation_eigenspectrum(voxel_data)
    row["eig_largest"]            = eig["largest_eigenvalue"]
    row["eig_ratio"]              = eig["eigenvalue_ratio"]
    row["eig_n_signal"]           = eig["n_signal_components"]
    row["eig_participation_ratio"]= eig["participation_ratio"]

    row["susceptibility"], row["cv"] = susceptibility_and_cv_ba(active_t, block_lengths)
    _, row["autocorr_decay"] = autocorr_decay_ba(active_t, block_lengths)

    row["criticality_index"] = criticality_index(
        row["sigma"], row["dfa_alpha"],
        row.get("av_size_alpha", np.nan), row["spectral_beta"]
    )

    # ── v7: threshold diagnostics (R1-Minor-3) ─────────────────────────
    diag = threshold_diagnostics(binary, active_t)
    row.update(diag)

    # ── v7: parallel continuous (non-thresholded) DFA/Hurst (R1-Minor-1) ─
    env = continuous_envelope(voxel_data)
    row["dfa_alpha_continuous"] = dfa_ba(env, block_lengths)
    row["hurst_H_continuous"]   = hurst_exponent_ba(env, block_lengths)

    # ── v7: threshold-sensitivity sweep (R1-Minor-1/3) ─────────────────
    if threshold_sweep:
        for kk in threshold_sweep:
            b_kk, a_kk = binarise_voxels(voxel_data, k=kk)
            d_kk = threshold_diagnostics(b_kk, a_kk)
            row[f"sigma_k{kk}"]              = branching_ratio_ba(a_kk, block_lengths)
            row[f"dfa_alpha_k{kk}"]          = dfa_ba(a_kk, block_lengths)
            row[f"active_fraction_k{kk}"]    = d_kk["active_fraction"]
            row[f"zero_count_fraction_k{kk}"]= d_kk["zero_count_fraction"]

    return row


def analyse_subject(sub_code, condition="resting", verbose=True,
                     threshold_sweep=None):
    """
    Load and analyse all regions for one subject.

    Returns
    -------
    df : pd.DataFrame  one row per region
    """
    stc_data, all_coords, times, region_map, block_lengths = \
        load_subject_voxel_data(sub_code, condition)
    rows = []
    n_reg = len(region_map)

    for i, (rname, info) in enumerate(region_map.items()):
        idx    = info["voxel_indices"]
        coords = info["coords"]
        if verbose:
            print(f"  [{i+1:3d}/{n_reg}] {rname:40s} ({len(idx):3d} vox)",
                  end=" ... ", flush=True)

        row = analyse_region(rname, stc_data[idx, :], coords, block_lengths,
                              threshold_sweep=threshold_sweep)
        row["subject"]       = sub_code
        row["condition"]     = condition
        row["n_blocks"]       = len(block_lengths)
        row["block_lengths"]  = ";".join(str(b) for b in block_lengths)
        rows.append(row)

        if verbose:
            ci = row.get("criticality_index", np.nan)
            print(f"CI={ci:.3f}" if not np.isnan(ci) else "CI=nan")

    return pd.DataFrame(rows)


# In[27]:


# ── Source-localise all subjects, all conditions ──────────────────────

def _find_cnt(folder, subject_id):
    """Find the .cnt file for subject_id in folder. subject_id is '002' etc."""
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".cnt") and fname.startswith(subject_id + " "):
            return op.join(folder, fname)
    raise FileNotFoundError(
        f"No .cnt file for subject {subject_id} in {folder}"
    )


def source_localise_resting(subject_id):
    """Source-localise the resting .cnt file for one subject (120s crop)."""
    prefix = op.join(SL_OUTPUT_DIR, f"sub_{subject_id}_resting")
    if op.exists(f"{prefix}_stc_data.npy"):
        print(f"  [skip] sub_{subject_id} resting already done.")
        return
    cnt = _find_cnt(RESTING_FOLDER, subject_id)
    print(f"  Resting: {op.basename(cnt)}")
    raw = load_raw_resting(cnt)
    raw = rename_channels(raw)
    raw, vol_src, s_dir = load_template_mri_and_set_montage(raw)
    stc = perform_source_localization(raw, vol_src)
    save_subject_voxel_data(stc, vol_src, s_dir, subject_id, "resting")
    del raw, vol_src, stc


def source_localise_task_condition(subject_id, condition):
    """
    Source-localise concatenated task blocks for one subject.

    condition = "task_geo"  → geo1 + geo2 + geo3 (3 x ~47s)
    condition = "task_word" → word1 + word2 + word3 (3 x ~47s)

    Each 47s block is source-localised independently (memory-safe),
    then stc.data arrays are concatenated along the time axis.
    The forward and inverse operator are built once from the first block
    and reused for the other two (same electrode positions, same anatomy).
    """
    prefix = op.join(SL_OUTPUT_DIR, f"sub_{subject_id}_{condition}")
    if op.exists(f"{prefix}_stc_data.npy"):
        print(f"  [skip] sub_{subject_id} {condition} already done.")
        return

    cnt     = _find_cnt(TASK_FOLDER, subject_id)
    windows = get_task_windows(int(subject_id))
    segs    = ["geo1","geo2","geo3"] if condition == "task_geo" else ["word1","word2","word3"]

    print(f"  {condition}: {op.basename(cnt)}  segments={segs}")

    # Build forward + inverse from the first block
    tmin0, tmax0 = windows[segs[0]]
    raw0 = load_raw_task_segment(cnt, tmin0, tmax0)
    raw0 = rename_channels(raw0)
    raw0, vol_src, s_dir = load_template_mri_and_set_montage(raw0)

    fs_dir = fetch_fsaverage(verbose=False)
    bem    = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd    = mne.make_forward_solution(
        raw0.info, trans="fsaverage", src=vol_src, bem=bem,
        eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose=False
    )
    noise_cov = mne.compute_raw_covariance(raw0, verbose=False)
    inv = mne.minimum_norm.make_inverse_operator(
        raw0.info, fwd, noise_cov, loose=1, depth=0.8, verbose=False
    )
    print(f"  Forward + inverse built from {segs[0]}")

    # Source-localise each block and concatenate
    stc_arrays    = []
    block_lengths = []          # v7 — R1-Major-2: samples per segment,
                                 # saved so downstream metrics never treat
                                 # the geo1|geo2|geo3 (or word1|2|3) splices
                                 # as temporally continuous.
    ref_stc       = None
    for seg in segs:
        tmin, tmax = windows[seg]
        raw_seg = load_raw_task_segment(cnt, tmin, tmax)
        raw_seg = rename_channels(raw_seg)
        raw_seg.set_montage(mne.channels.make_standard_montage("standard_1005"))
        stc_seg = apply_inverse_raw(raw_seg, inv, lambda2=1.0/9.0,
                                    method=SL_METHOD, verbose=False)
        stc_arrays.append(stc_seg.data)
        block_lengths.append(stc_seg.data.shape[1])
        print(f"  {seg}: {stc_seg.data.shape}")
        if ref_stc is None:
            ref_stc = stc_seg   # keep first as template for metadata
        del raw_seg, stc_seg

    combined = np.concatenate(stc_arrays, axis=1)   # (n_vox, 3*T)
    print(f"  Combined: {combined.shape}  block_lengths={block_lengths}")

    # Override data in template stc and save
    ref_stc.data   = combined
    ref_stc._times = np.arange(combined.shape[1]) / FS
    save_subject_voxel_data(ref_stc, vol_src, s_dir, subject_id, condition,
                             block_lengths=block_lengths)
    del raw0, vol_src, inv, fwd, ref_stc


def run_source_localization_all(subject_ids=SUBJECT_IDS,
                                 conditions=CONDITIONS):
    """
    Source-localise all subjects x all conditions.
    Skips any (subject, condition) pair whose .npy already exists.
    """
    os.makedirs(SL_OUTPUT_DIR, exist_ok=True)
    for sid in subject_ids:
        print(f"\n{'='*60}\n  Subject {sid}\n{'='*60}")
        for condition in conditions:
            try:
                if condition == "resting":
                    source_localise_resting(sid)
                elif condition in ("task_geo", "task_word"):
                    source_localise_task_condition(sid, condition)
                else:
                    raise ValueError(f"Unknown condition: {condition}")
            except FileNotFoundError as e:
                print(f"  [skip] {e}")
            except Exception as e:
                import traceback
                print(f"  ERROR sub_{sid} {condition}: {e}")
                traceback.print_exc()


# ## 7. Multi-subject runner

# In[28]:


def run_criticality_all_subjects(subject_ids=SUBJECT_IDS,
                                  conditions=CONDITIONS,
                                  output_dir=RESULTS_DIR,
                                  threshold_sweep=None):
    """
    Run per-region criticality analysis for all subjects × all conditions.
    Saves per-subject-condition CSV and one combined CSV.

    threshold_sweep : list[float] or None
        Passed through to analyse_region on every region. Leave None for a
        fast headline run at the primary THRESHOLD_K; pass
        THRESHOLD_K_SWEEP for the full threshold-sensitivity columns
        (slower — repeats binarisation + sigma/dfa for each k).
    """
    os.makedirs(output_dir, exist_ok=True)
    all_dfs = []

    for sid in subject_ids:
        for condition in conditions:
            print(f"\n{'='*60}\n  sub_{sid}  {condition}\n{'='*60}")
            try:
                df = analyse_subject(sid, condition,
                                      threshold_sweep=threshold_sweep)
                path = op.join(output_dir,
                               f"sub_{sid}_{condition}_criticality.csv")
                df.to_csv(path, index=False)
                print(f"  Saved → {path}")
                all_dfs.append(df)
            except FileNotFoundError:
                print(f"  [skip] sub_{sid} {condition}: voxel data not found.")
            except Exception as e:
                import traceback
                print(f"  ERROR: {e}"); traceback.print_exc()

    if not all_dfs:
        print("No results."); return pd.DataFrame()

    df_all = pd.concat(all_dfs, ignore_index=True)
    cpath  = op.join(output_dir, "all_subjects_all_conditions_criticality.csv")
    df_all.to_csv(cpath, index=False)
    print(f"\nCombined → {cpath}  ({len(df_all)} rows)")
    return df_all


# ## 8. Visualisation

# In[29]:


METRICS_CONFIG = [
    ("sigma",             "Branching ratio σ",           1.0),
    ("dfa_alpha",         "DFA exponent α",              1.0),
    ("spectral_beta",     "Spectral exponent β",         1.0),
    ("hurst_H",           "Hurst exponent H",            None),
    ("av_size_alpha",     "Avalanche size exponent",     1.5),
    ("av_dur_mean",       "Mean avalanche duration",     None),
    ("eig_largest",       "Largest eigenvalue λ₁",       None),
    ("eig_ratio",         "Eigenvalue ratio λ₁/λ₂",      None),
    ("eig_n_signal",      "Signal eigenvalues (RMT)",    None),
    ("susceptibility",    "Susceptibility var(A(t))",    None),
    ("cv",                "Coefficient of variation",    None),
    ("autocorr_decay",    "Autocorr. decay (steps)",     None),
    ("criticality_index", "Criticality index",           None),
]


def plot_region_metrics(df, subject_id, condition="resting",
                        output_dir=RESULTS_DIR):
    """Bar chart of every metric per region for one subject."""
    os.makedirs(output_dir, exist_ok=True)
    d = df[(df["subject"] == subject_id) &
           (df["condition"] == condition)].sort_values("region")
    if d.empty:
        print(f"No data for sub {subject_id}"); return

    regions = d["region"].tolist()
    x = np.arange(len(regions))
    ncols = 3
    nrows = int(np.ceil(len(METRICS_CONFIG) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 7, nrows * 3.5),
                             constrained_layout=True)
    fig.suptitle(f"Per-region criticality — sub {subject_id} — {condition}",
                 fontsize=12)

    for idx, (col, label, crit) in enumerate(METRICS_CONFIG):
        ax = axes.flat[idx]
        if col not in d.columns:
            ax.set_visible(False); continue
        ax.bar(x, d[col].values.astype(float), color="steelblue",
               alpha=0.75, edgecolor="none")
        if crit is not None:
            ax.axhline(crit, color="red", lw=1.2, linestyle="--",
                       label=f"critical={crit}")
            ax.legend(fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(regions, rotation=90, fontsize=5)
        ax.set_title(label, fontsize=9); ax.grid(axis="y", alpha=0.3)

    for idx in range(len(METRICS_CONFIG), len(axes.flat)):
        axes.flat[idx].set_visible(False)

    path = op.join(output_dir,
                   f"sub_{subject_id}_{condition}_region_metrics.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(); print(f"Saved → {path}")


def plot_group_comparison(df_all, condition="resting",
                           output_dir=RESULTS_DIR):
    """Box plots across subjects."""
    os.makedirs(output_dir, exist_ok=True)
    df = df_all[df_all["condition"] == condition]
    subjects = sorted(df["subject"].unique())

    ncols = 4
    nrows = int(np.ceil(len(METRICS_CONFIG) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 5, nrows * 4),
                              constrained_layout=True)
    fig.suptitle(f"Group criticality ({condition})", fontsize=12)

    for idx, (col, label, crit) in enumerate(METRICS_CONFIG):
        ax = axes.flat[idx]
        if col not in df.columns:
            ax.set_visible(False); continue
        data = [df.loc[df["subject"] == s, col].dropna().values
                for s in subjects]
        bp = ax.boxplot(data, labels=subjects, patch_artist=True, widths=0.5)
        for p in bp["boxes"]:
            p.set_facecolor("steelblue"); p.set_alpha(0.6)
        if crit is not None:
            ax.axhline(crit, color="red", lw=1.5, linestyle="--",
                       label=f"critical={crit}")
            ax.legend(fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(axis="y", alpha=0.3)

    for idx in range(len(METRICS_CONFIG), len(axes.flat)):
        axes.flat[idx].set_visible(False)

    path = op.join(output_dir, f"group_{condition}_criticality.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(); print(f"Saved → {path}")

def plot_task_vs_rest(df_all, output_dir=RESULTS_DIR):
    """
    Paired scatter + box plots comparing task conditions to resting
    for each metric, across all subjects.

    Rows: metrics
    Cols: resting vs task_geo vs task_word
    """
    os.makedirs(output_dir, exist_ok=True)
    conditions = [c for c in df_all["condition"].unique() if c != "resting"]
    if not conditions:
        print("No task conditions found."); return

    scalar_metrics = [
        ("sigma",          "Branching ratio σ",        1.0),
        ("dfa_alpha",      "DFA exponent α",           1.0),
        ("spectral_beta",  "Spectral β",               1.0),
        ("eig_largest",    "Largest eigenvalue λ₁",    None),
        ("susceptibility", "Susceptibility",           None),
        ("criticality_index", "Criticality index",     None),
    ]

    for cond in conditions:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
        fig.suptitle(f"Task vs Rest — {cond}", fontsize=13)

        rest_df = df_all[df_all["condition"] == "resting"]
        task_df = df_all[df_all["condition"] == cond]

        for idx, (col, label, crit) in enumerate(scalar_metrics):
            ax = axes.flat[idx]
            if col not in rest_df.columns:
                ax.set_visible(False); continue

            # Paired by (subject, region)
            merged = pd.merge(
                rest_df[["subject", "region", col]].dropna(),
                task_df[["subject", "region", col]].dropna(),
                on=["subject", "region"], suffixes=("_rest", "_task")
            )
            if merged.empty:
                ax.set_visible(False); continue

            x = merged[f"{col}_rest"].values
            y = merged[f"{col}_task"].values

            ax.scatter(x, y, alpha=0.25, s=12, color="steelblue")
            lims = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lims, lims, "k--", lw=1.2, alpha=0.6, label="y=x")

            # Regression
            if len(x) > 3:
                z = np.polyfit(x, y, 1)
                xr = np.array(lims)
                ax.plot(xr, np.polyval(z, xr), "r-", lw=1.5, alpha=0.8,
                        label=f"slope={z[0]:.2f}")

            if crit:
                ax.axhline(crit, color="green", lw=1, ls=":", alpha=0.7)
                ax.axvline(crit, color="green", lw=1, ls=":", alpha=0.7)

            # Paired t-test p-value
            from scipy.stats import ttest_rel
            try:
                _, p = ttest_rel(x, y)
                ax.text(0.03, 0.97, f"p={p:.4f}",
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(boxstyle="round", fc="wheat", alpha=0.7))
            except Exception:
                pass

            ax.set_xlabel(f"Rest {label}", fontsize=8)
            ax.set_ylabel(f"Task {label}", fontsize=8)
            ax.set_title(label, fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        path = op.join(output_dir, f"task_vs_rest_{cond}.png")
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {path}")


# ## 9. Trial-locked / residualised / stimulus-surrogate analysis
#
# Responds to R1-Major-3: "Task versus rest is confounded with periodic
# external stimulation. Both task conditions involve 2-s stimuli every 3 s,
# which is not introduced in rest ... The authors should show trial-locked
# (post-stimulus, within-trial) activity, ACF, PSD, DFA curves with task
# timescales marked, test residual activity after removing the trial-average
# response, and use task-schedule-matched surrogate analyses."
#
# Three pieces, each addressing one of the reviewer's asks directly:
#   9a. Trial-locked average of the population-activity signal, time-locked
#       to each assumed stimulus onset (every STIM_CYCLE_S within a block).
#   9b. Residualised metrics: subtract the trial-average template from
#       active_t (per block, tiled to that block's length) and recompute
#       DFA/Hurst/autocorr/spectral on what's left. If the rest-vs-task
#       effect survives residualisation, it is not fully explained by the
#       evoked response alone.
#   9c. Stimulus-schedule-matched surrogate: inject the task's own
#       trial-average template into RESTING data at the same STIM_CYCLE_S
#       cadence (intrinsic dynamics held fixed = the real resting series),
#       and recompute the same metrics. If this alone reproduces the
#       empirical rest→task shift, the shift cannot be attributed to
#       intrinsic criticality change without further evidence.

# In[ ]:


def get_stim_onsets_samples(block_len_samples, fs=FS, cycle_s=STIM_CYCLE_S):
    """Sample indices of assumed stimulus onsets within one block, every
    cycle_s seconds starting at t=0 (block onset)."""
    step = int(round(cycle_s * fs))
    if step <= 0:
        return np.array([], dtype=int)
    return np.arange(0, block_len_samples, step, dtype=int)


def trial_locked_average(signal_1d, block_lengths, fs=FS,
                          cycle_s=STIM_CYCLE_S, window_s=TRIAL_WINDOW_S):
    """
    Average signal_1d (e.g. active_t, or a continuous envelope) in a window
    around every assumed stimulus onset, across ALL blocks. Never averages
    a window that would extend past its own block's edges (so, like every
    other v7 metric, this does not leak across the geo1|geo2 splice).

    Returns
    -------
    t_rel   : (n_samples_in_window,) seconds relative to stim onset
    erp     : (n_samples_in_window,) trial-averaged signal
    n_trials: int  number of trials actually averaged
    """
    validate_block_lengths(signal_1d, block_lengths)
    pre_samp  = int(round(-window_s[0] * fs))
    post_samp = int(round(window_s[1] * fs))
    t_rel = (np.arange(-pre_samp, post_samp) / fs)

    trials = []
    for (s, e) in block_slices(block_lengths):
        block_len = e - s
        onsets = get_stim_onsets_samples(block_len, fs=fs, cycle_s=cycle_s)
        for onset in onsets:
            lo, hi = onset - pre_samp, onset + post_samp
            if lo < 0 or hi > block_len:
                continue   # would spill outside this block — skip, don't leak
            trials.append(signal_1d[s + lo: s + hi])

    if not trials:
        return t_rel, np.full(len(t_rel), np.nan), 0
    erp = np.mean(np.vstack(trials), axis=0)
    return t_rel, erp, len(trials)


def residualize_signal(signal_1d, block_lengths, fs=FS,
                        cycle_s=STIM_CYCLE_S):
    """
    Subtract the trial-average response from signal_1d, block by block.

    For each block: tile the (whole-block, i.e. window = one full cycle)
    trial-average waveform at every stimulus onset and subtract it. What
    remains is the "residual after removing the trial-average response"
    the reviewer asks for. Samples before the first onset / after the
    coverage of the last full cycle keep their original value (no template
    to subtract there).
    """
    validate_block_lengths(signal_1d, block_lengths)
    step = int(round(cycle_s * fs))
    residual = signal_1d.copy().astype(float)

    for (s, e) in block_slices(block_lengths):
        block_len = e - s
        onsets = get_stim_onsets_samples(block_len, fs=fs, cycle_s=cycle_s)
        full_onsets = onsets[onsets + step <= block_len]
        if len(full_onsets) == 0:
            continue
        cycles = np.stack([signal_1d[s + o: s + o + step] for o in full_onsets])
        template = cycles.mean(axis=0)
        for o in full_onsets:
            residual[s + o: s + o + step] -= template

    return residual


def stimulus_surrogate(rest_signal_1d, rest_block_lengths, template_cycle,
                        fs=FS, cycle_s=STIM_CYCLE_S):
    """
    Inject a task-derived trial-average cycle (`template_cycle`, length
    round(cycle_s*fs), e.g. from trial_locked_average on a TASK condition
    reshaped/retiled to one cycle) into resting-state data at the task's
    stimulus cadence, holding the intrinsic resting dynamics fixed.

    This directly implements the reviewer's requested test: "hold intrinsic
    source dynamics identical between resting-state and on-task-state while
    adding only a stimulus-locked response at the observed 3-second
    schedule."

    Returns
    -------
    surrogate : (T,) — rest_signal_1d + tiled template at each cycle onset
    """
    validate_block_lengths(rest_signal_1d, rest_block_lengths)
    step = int(round(cycle_s * fs))
    template_cycle = np.asarray(template_cycle, dtype=float)
    if len(template_cycle) != step:
        # resample template to the target cycle length if needed
        template_cycle = np.interp(
            np.linspace(0, 1, step),
            np.linspace(0, 1, len(template_cycle)),
            template_cycle,
        )

    surrogate = rest_signal_1d.copy().astype(float)
    for (s, e) in block_slices(rest_block_lengths):
        block_len = e - s
        onsets = get_stim_onsets_samples(block_len, fs=fs, cycle_s=cycle_s)
        full_onsets = onsets[onsets + step <= block_len]
        for o in full_onsets:
            surrogate[s + o: s + o + step] += template_cycle
    return surrogate


def run_stimulus_confound_analysis(sub_code, output_dir=RESULTS_DIR,
                                    fs=FS, cycle_s=STIM_CYCLE_S):
    """
    For one subject: for each region present in BOTH resting and task_geo
    (and task_word, if present), compute
      - trial-locked ERP of active_t in the task condition
      - residualised dfa_alpha / autocorr_decay / spectral_beta (task,
        after removing the trial-average response)
      - the stimulus-surrogate dfa_alpha / autocorr_decay / spectral_beta
        (resting data + injected task-derived template)
    and returns one row per region x task_condition comparing:
      dfa_alpha_task_raw, dfa_alpha_task_residualised,
      dfa_alpha_rest_raw, dfa_alpha_rest_surrogate
    If dfa_alpha_rest_surrogate ~= dfa_alpha_task_raw, the rest→task DFA
    shift is largely explainable by stimulus timing alone. If
    dfa_alpha_task_residualised stays far from dfa_alpha_rest_raw, the
    effect survives removing the evoked response.
    """
    stc_rest, coords_rest, _, region_map_rest, bl_rest = \
        load_subject_voxel_data(sub_code, "resting")

    rows = []
    for condition in ["task_geo", "task_word"]:
        try:
            stc_task, coords_task, _, region_map_task, bl_task = \
                load_subject_voxel_data(sub_code, condition)
        except FileNotFoundError:
            continue

        shared_regions = set(region_map_rest) & set(region_map_task)
        for rname in sorted(shared_regions):
            idx_rest = region_map_rest[rname]["voxel_indices"]
            idx_task = region_map_task[rname]["voxel_indices"]
            if len(idx_rest) == 0 or len(idx_task) == 0:
                continue

            _, active_rest = binarise_voxels(stc_rest[idx_rest, :])
            _, active_task = binarise_voxels(stc_task[idx_task, :])

            # 9a. trial-locked ERP (task) and one-cycle template
            t_rel, erp, n_trials = trial_locked_average(
                active_task, bl_task, fs=fs, cycle_s=cycle_s)
            if n_trials == 0:
                continue
            step = int(round(cycle_s * fs))
            # build a one-cycle template from the ERP window that best
            # covers [0, cycle_s): use the post-onset portion of the ERP
            onset_idx = np.argmin(np.abs(t_rel))
            template_cycle = erp[onset_idx: onset_idx + step]
            if len(template_cycle) < step:
                template_cycle = np.pad(template_cycle,
                                        (0, step - len(template_cycle)),
                                        mode="edge")

            # 9b. residualised task metrics
            resid_task = residualize_signal(active_task, bl_task, fs=fs, cycle_s=cycle_s)
            dfa_task_raw   = dfa_ba(active_task, bl_task)
            dfa_task_resid = dfa_ba(resid_task, bl_task)
            ac_task_raw    = autocorr_decay_ba(active_task, bl_task)[1]
            ac_task_resid  = autocorr_decay_ba(resid_task, bl_task)[1]

            # 9c. stimulus surrogate on rest
            surrogate = stimulus_surrogate(active_rest, bl_rest, template_cycle,
                                            fs=fs, cycle_s=cycle_s)
            dfa_rest_raw   = dfa_ba(active_rest, bl_rest)
            dfa_rest_surr  = dfa_ba(surrogate, bl_rest)
            ac_rest_raw    = autocorr_decay_ba(active_rest, bl_rest)[1]
            ac_rest_surr   = autocorr_decay_ba(surrogate, bl_rest)[1]

            rows.append({
                "subject": sub_code, "region": rname, "task_condition": condition,
                "n_trials": n_trials,
                "dfa_task_raw": dfa_task_raw, "dfa_task_residualised": dfa_task_resid,
                "dfa_rest_raw": dfa_rest_raw, "dfa_rest_stimulus_surrogate": dfa_rest_surr,
                "autocorr_decay_task_raw": ac_task_raw,
                "autocorr_decay_task_residualised": ac_task_resid,
                "autocorr_decay_rest_raw": ac_rest_raw,
                "autocorr_decay_rest_stimulus_surrogate": ac_rest_surr,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        os.makedirs(output_dir, exist_ok=True)
        path = op.join(output_dir, f"sub_{sub_code}_stimulus_confound.csv")
        df.to_csv(path, index=False)
        print(f"  Saved → {path}")
    return df


def run_stimulus_confound_all(subject_ids=SUBJECT_IDS, output_dir=RESULTS_DIR):
    dfs = []
    for sid in subject_ids:
        try:
            dfs.append(run_stimulus_confound_analysis(sid, output_dir=output_dir))
        except FileNotFoundError as e:
            print(f"  [skip] sub_{sid}: {e}")
    if not dfs:
        return pd.DataFrame()
    df_all = pd.concat(dfs, ignore_index=True)
    path = op.join(output_dir, "all_subjects_stimulus_confound.csv")
    df_all.to_csv(path, index=False)
    print(f"Combined stimulus-confound analysis → {path}  ({len(df_all)} rows)")

    # headline number for the rebuttal: what fraction of the raw rest→task
    # DFA gap is still present in dfa_task_residualised vs. how far the
    # surrogate alone travels from dfa_rest_raw toward dfa_task_raw.
    d = df_all.dropna(subset=["dfa_task_raw", "dfa_rest_raw",
                              "dfa_task_residualised", "dfa_rest_stimulus_surrogate"])
    if len(d):
        raw_gap  = (d["dfa_task_raw"] - d["dfa_rest_raw"])
        surrogate_gap = (d["dfa_rest_stimulus_surrogate"] - d["dfa_rest_raw"])
        residual_gap  = (d["dfa_task_residualised"] - d["dfa_rest_raw"])
        pct_explained_by_stimulus_alone = float((surrogate_gap / raw_gap).median() * 100)
        pct_remaining_after_residualising = float((residual_gap / raw_gap).median() * 100)
        print(f"\nMedian % of raw rest->task DFA gap reproduced by stimulus-only "
              f"surrogate: {pct_explained_by_stimulus_alone:.1f}%")
        print(f"Median % of raw rest->task DFA gap remaining after residualising "
              f"the task signal: {pct_remaining_after_residualising:.1f}%")
    return df_all


if __name__ == "__main__":
    # ## Run: source localisation

    # In[30]:


    DO_SOURCE_LOCALIZATION = True   # ← set True on first run

    if DO_SOURCE_LOCALIZATION:
        run_source_localization_all(
            subject_ids=SUBJECT_IDS,
            conditions=CONDITIONS,   # ["resting", "task_geo", "task_word"]
        )
    else:
        print("Source localisation skipped — loading existing .npy files.")
        print(f"Expected files in: {SL_OUTPUT_DIR}")
        print("Conditions:", CONDITIONS)


    # ## Run: criticality analysis

    # In[32]:


    # RUN_THRESHOLD_SWEEP=True reproduces the full R1-Minor-1/3 sensitivity
    # columns (sigma_k*, dfa_alpha_k*, active_fraction_k*, zero_count_fraction_k*)
    # at the cost of re-binarising + re-running DFA/branching-ratio at every k
    # in THRESHOLD_K_SWEEP for every region. Set False for a quick headline run.
    RUN_THRESHOLD_SWEEP = True

    df_all = run_criticality_all_subjects(
        subject_ids=SUBJECT_IDS,
        conditions=CONDITIONS,
        output_dir=RESULTS_DIR,
        threshold_sweep=THRESHOLD_K_SWEEP if RUN_THRESHOLD_SWEEP else None,
    )
    df_all.head(10)


    # ## Run: stimulus-confound analysis (R1-Major-3)

    # In[ ]:


    RUN_STIMULUS_CONFOUND_ANALYSIS = True

    if RUN_STIMULUS_CONFOUND_ANALYSIS:
        df_stim_confound = run_stimulus_confound_all(
            subject_ids=SUBJECT_IDS, output_dir=RESULTS_DIR
        )


    # ## Run: visualisation

    # In[33]:


    # Group-level box plots
    plot_group_comparison(df_all, output_dir=RESULTS_DIR)

    # Task vs Rest comparison scatter/regression plots
    plot_task_vs_rest(df_all, output_dir=RESULTS_DIR)

    # Per-region bar chart for all subjects, all conditions
    for sid in SUBJECT_IDS:
        for cond in CONDITIONS:
            plot_region_metrics(df_all, subject_id=sid,
                                condition=cond, output_dir=RESULTS_DIR)






    # In[ ]:




