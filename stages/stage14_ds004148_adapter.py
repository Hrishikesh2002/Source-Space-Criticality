#!/usr/bin/env python
# coding: utf-8
"""
stage14_ds004148_adapter.py
===========================

Runs the paper's source-space persistence analysis on the open test-retest EEG dataset of
Wang, Duan, Dong, Ding & Lei (2022), Scientific Data 9:566, doi 10.1038/s41597-022-01607-9
(OpenNeuro ds004148 v1.0.1; an earlier release appears as ds003685).

What the dataset contains (from the data paper)
  * 60 students, 18-28 years; three sessions (baseline, +90 min, +1 month);
  * five ~5-min states per session: eyes-open rest (fixation), eyes-closed rest, and three
    SUBJECT-DRIVEN cognitive states with the EYES CLOSED and no external stimulus: serial
    subtraction (from 5000 by 7), retrieval of the day's events (memory), and silent singing of
    favourite songs (music). Order counterbalanced (see participants.tsv). The subtraction state
    was probed by the experimenter (the participant is asked to say the current number);
  * Brain Products 63/64 active electrodes, extended 10-20, FCz online reference, 500 Hz, two
    channels used as EOG; channels unified to 62; one file per state (BIDS).
  * The eyes-open state was ICA-cleaned of eye-movement components before sharing.

Why it matters for the paper
  Task-versus-rest with the SAME eye state (eyes closed), no visual input, no stimulus schedule;
  eyes-open versus eyes-closed rest; three task contents (cf. GEO versus WORD); and three
  sessions to quantify the test-retest reliability of individual persistence estimates.

What this script does (the SAME functions as the paper's pipeline)
  1. reads each recording, keeps EEG channels, standard_1005 montage, band-pass 0.1-100 Hz
     (mimicking the acquisition band of the paper's recordings), resamples to 1000 Hz, average
     reference (projection), exactly as criticality_voxel_pipeline_v7 expects;
  2. sLORETA on the fsaverage template with the pipeline's settings (loose 1, depth 0.8,
     lambda^2 = 1/9, noise covariance from the recording), forward model computed once,
     applied in 60-s chunks and kept for the cortical voxels only (295 grid points);
  3. the persistence metrics of the pipeline (DFA exponent, Hurst exponent, autocorrelation
     decay, MR index, and the continuous DFA/Hurst) per cortical region, block-aware, for
        scope 'first2' : the first two 47-s blocks (94 s), as for the paper's rest;
        scope 'all'    : all complete 47-s blocks (up to --max-blocks, default 6 = 282 s);
        scope 'bK'     : each 47-s block on its own (for within-recording reliability).
Output: <out>/parts/*.csv (one per recording; reruns skip finished ones) and, after
`merge`, <out>/region_metrics_long.csv.

Usage
-----
    python stage14_ds004148_adapter.py inspect --bids /path/to/ds004148
    python stage14_ds004148_adapter.py run --bids /path/to/ds004148 --subjects 1-10 --out stage14_results
    python stage14_ds004148_adapter.py merge --out stage14_results
    python stage14_ds004148_adapter.py selftest
"""

import argparse
import glob
import os
import os.path as op
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import mne

mne.set_log_level("ERROR")

STATE_PATTERNS = [("EO", r"open|^eo$|eo$"), ("EC", r"closed|^ec$"), ("SUB", r"subtract|math|calc|arith"),
                  ("MUSIC", r"music|song|sing"), ("MEM", r"memor|episod|recall")]
NONEEG = re.compile(r"eog|ecg|emg|status|sti|trigger|misc|bp\d|hl\d", re.I)
BLOCK_S = 47.0
TARGET_FS = 1000.0
CHUNK_S = 60.0


# ----------------------------------------------------------------------
# discovery
# ----------------------------------------------------------------------

def parse_name(path):
    b = op.basename(path)
    m = re.search(r"sub-([^_]+)", b); s = re.search(r"ses-([^_]+)", b); t = re.search(r"task-([^_]+)", b)
    return (m.group(1) if m else None, s.group(1) if s else "1", t.group(1) if t else None)


def state_of(task):
    for code, pat in STATE_PATTERNS:
        if task and re.search(pat, task, re.I):
            return code
    return None


def discover(bids_root):
    files = []
    for ext in ("vhdr", "edf", "bdf", "set", "fif"):
        files += glob.glob(op.join(bids_root, "sub-*", "**", f"*_eeg.{ext}"), recursive=True)
    rows = []
    for f in sorted(set(files)):
        sub, ses, task = parse_name(f)
        rows.append(dict(path=f, subject=sub, session=ses, task=task, state=state_of(task)))
    return pd.DataFrame(rows)


def select(df, subjects=None, sessions=None, states=None):
    if subjects:
        a, b = (subjects.split("-") + [None])[:2]
        ids = sorted(df.subject.dropna().unique(), key=lambda x: (len(x), x))
        if b is None:
            ids = [i for i in ids if re.sub(r"\D", "", i).lstrip("0") == a.lstrip("0")]
        else:
            ids = [i for i in ids if int(re.sub(r"\D", "", i) or 0) in range(int(a), int(b) + 1)]
        df = df[df.subject.isin(ids)]
    if sessions:
        df = df[df.session.isin(sessions)]
    if states:
        df = df[df.state.isin(states)]
    return df


# ----------------------------------------------------------------------
# channels: the electrode set differs between recordings (60, 61 or 64 in ds004148), but source
# estimates must come from ONE common set or participants are not comparable
# ----------------------------------------------------------------------

def standard_names(names):
    mon = mne.channels.make_standard_montage("standard_1005")
    keep = {c.lower(): c for c in mon.ch_names}
    out = []
    for c in names:
        if NONEEG.search(c) or c.lower() not in keep:
            continue
        out.append(keep[c.lower()])
    return out


def recording_channels(path):
    """EEG channel names (standard_1005 spelling) of one recording, from channels.tsv or, failing that, the file header"""
    tsv = re.sub(r"_eeg\.\w+$", "_channels.tsv", path)
    if op.exists(tsv):
        t = pd.read_csv(tsv, sep="\t")
        names = t[t["type"].astype(str).str.upper().isin(["EEG"])]["name"].astype(str).tolist() if "type" in t.columns else t["name"].astype(str).tolist()
    else:
        names = mne.io.read_raw(path, preload=False).ch_names
    return standard_names(names)


def common_channel_list(paths):
    chans = None
    for p in paths:
        c = recording_channels(p)
        chans = c if chans is None else [x for x in chans if x in set(c)]
    return chans


# ----------------------------------------------------------------------
# preprocessing and source localisation
# ----------------------------------------------------------------------

def load_preprocessed(path, bandpass=(0.1, 100.0), drop=(), channels=None):
    raw = mne.io.read_raw(path, preload=True)
    drop = [c for c in raw.ch_names if NONEEG.search(c) or c in drop]
    raw.drop_channels(drop)
    flat = [c for c, sd in zip(raw.ch_names, raw.get_data().std(axis=1)) if sd == 0]
    if channels is None:
        raw.drop_channels(flat)                                 # no common list: drop flat channels (e.g. an online reference)
    elif any(c in set(standard_names(flat)) for c in channels):
        raise ValueError(f"flat channel(s) inside the common set: {flat[:5]}")
    raw.pick("eeg")
    mon = mne.channels.make_standard_montage("standard_1005")
    keep = {c.lower(): c for c in mon.ch_names}
    ren = {c: keep[c.lower()] for c in raw.ch_names if c.lower() in keep}
    raw.rename_channels(ren)
    raw.pick([c for c in raw.ch_names if c in mon.ch_names])
    if channels:
        missing = [c for c in channels if c not in raw.ch_names]
        if missing:
            raise ValueError(f"recording lacks {len(missing)} of the common channels: {missing[:6]}")
        raw.pick(channels)
        raw.reorder_channels(channels)
    raw.set_montage(mon)
    if bandpass:
        raw.filter(bandpass[0], bandpass[1], method="fir", phase="zero", verbose=False)
    if abs(raw.info["sfreq"] - TARGET_FS) > 1e-6:
        raw.resample(TARGET_FS, verbose=False)
    raw.set_eeg_reference("average", projection=True)
    return raw


class Localiser:
    """forward model computed once; sLORETA applied in chunks, cortical voxels only"""

    def __init__(self, raw_for_forward):
        import criticality_voxel_pipeline_v7 as pl
        self.pl = pl
        raw, self.vol_src, self.subjects_dir = pl.load_template_mri_and_set_montage(raw_for_forward.copy())
        from mne.datasets import fetch_fsaverage
        fs_dir = fetch_fsaverage(verbose=False)
        bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
        self.ch_names = list(raw_for_forward.ch_names)
        self.fwd = mne.make_forward_solution(raw_for_forward.info, trans="fsaverage", src=self.vol_src, bem=bem, eeg=True, meg=False,
                                             mindist=5.0, n_jobs=1, verbose=False)
        # a short stc gives the vertex set; region map and the cortical selection follow from it
        cov = mne.compute_raw_covariance(raw_for_forward, verbose=False)
        inv = mne.minimum_norm.make_inverse_operator(raw_for_forward.info, self.fwd, cov, loose=1, depth=0.8, verbose=False)
        stc0 = mne.minimum_norm.apply_inverse_raw(raw_for_forward, inv, lambda2=1.0 / 9.0, method="sLORETA", start=0, stop=1000, verbose=False)
        region_map, _ = pl.build_region_voxel_map(stc0, self.vol_src, self.subjects_dir)
        cort = {}
        for name, v in region_map.items():
            n = name.replace("-", "_")
            if n.startswith("ctx_") or n in ("label_1035", "label_2035"):
                cort[name] = v
        self.cort_idx = np.sort(np.concatenate([v["voxel_indices"] for v in cort.values()]))
        pos = {int(g): i for i, g in enumerate(self.cort_idx)}
        self.regions = {n: dict(local=np.array([pos[int(g)] for g in v["voxel_indices"]]), coords=v["coords"]) for n, v in cort.items()}
        self.all_coords = np.zeros((len(self.cort_idx), 3))
        for v in self.regions.values():
            self.all_coords[v["local"]] = np.asarray(v["coords"], float)
        print(f"  cortical voxels: {len(self.cort_idx)} (the paper's analysis set has 295), regions: {len(self.regions)}")

    def source_data(self, raw):
        raw = raw.copy().pick(self.ch_names)
        raw.reorder_channels(self.ch_names)
        cov = mne.compute_raw_covariance(raw, verbose=False)
        inv = mne.minimum_norm.make_inverse_operator(raw.info, self.fwd, cov, loose=1, depth=0.8, verbose=False)
        n, step = raw.n_times, int(CHUNK_S * raw.info["sfreq"])
        out = []
        for a in range(0, n, step):
            stc = mne.minimum_norm.apply_inverse_raw(raw, inv, lambda2=1.0 / 9.0, method="sLORETA", start=a, stop=min(n, a + step), verbose=False)
            out.append(stc.data[self.cort_idx].astype(np.float32))
        return np.concatenate(out, axis=1)


# ----------------------------------------------------------------------
# metrics (the paper's own functions)
# ----------------------------------------------------------------------

def sensor_signals(raw):
    """average-referenced scalp EEG (projection applied), channels x samples"""
    return raw.copy().apply_proj().get_data()


def persistence_metrics_sensor(X, block_lengths):
    """stage-6 convention: demean each channel, rectify, then the same mean + k SD threshold rule as for source magnitudes"""
    return persistence_metrics(np.abs(X - X.mean(axis=1, keepdims=True)), block_lengths)


def scalp_group_coords(ch_names, groups):
    import stage6_sensor_lobar as s6
    pos = s6.standard_positions()
    return {g: np.array([pos[ch_names[i]] for i in idx], float) for g, idx in groups.items()}


def scalp_groups(ch_names):
    """whole array plus the lobar electrode groups of stage 6 (needs stage6_sensor_lobar.py on the path); falls back to the whole array"""
    try:
        import stage6_sensor_lobar as s6
        return s6.sensor_groups(list(ch_names), s6.standard_positions())
    except Exception as e:
        print(f"  [scalp groups: stage6_sensor_lobar not usable ({type(e).__name__}); whole array only]")
        return {"all-sensors": np.arange(len(ch_names))}


def _numeric(res):
    return {k: v for k, v in res.items() if isinstance(v, (int, float, np.integer, np.floating)) and k not in ("n_voxels",)}


def _add_mr(r, data, block_lengths, sensor=False):
    """analyse_region does not return the MR index; add it with the same function as the persistence-only path"""
    import criticality_voxel_pipeline_v7 as pl
    d = np.abs(data - data.mean(axis=1, keepdims=True)) if sensor else data
    _, active_t = pl.binarise_voxels(d, k=pl.THRESHOLD_K, ref=None)
    r["mr_m"], r["mr_tau_ms"] = pl.mr_branching_ba(active_t, block_lengths)
    return r


def persistence_metrics(voxel_data, block_lengths):
    import block_aware_metrics as bam
    import criticality_voxel_pipeline_v7 as pl
    _, active_t = pl.binarise_voxels(voxel_data, k=pl.THRESHOLD_K, ref=None)
    env = pl.continuous_envelope(voxel_data)
    m, tau = pl.mr_branching_ba(active_t, block_lengths)
    return dict(dfa_alpha=bam.dfa_ba(active_t, block_lengths), hurst_H=bam.hurst_exponent_ba(active_t, block_lengths),
                autocorr_decay=bam.autocorr_decay_ba(active_t, block_lengths)[1], mr_m=m, mr_tau_ms=tau,
                dfa_alpha_continuous=bam.dfa_ba(env, block_lengths), hurst_H_continuous=bam.hurst_exponent_ba(env, block_lengths))


def analyse_recording(Y, regions, fs, meta, max_blocks=6, block_s=BLOCK_S, per_block=True, full=False, X=None, groups=None, pooled=True,
                      all_coords=None, group_coords=None, scope_names=None):
    bl = int(round(block_s * fs))
    n_blocks = min(max_blocks, Y.shape[1] // bl)
    if n_blocks < 2:
        return pd.DataFrame(), n_blocks
    scopes = {"first2": (0, 2), "all": (0, n_blocks)}
    if per_block:
        scopes.update({f"b{k + 1}": (k, k + 1) for k in range(n_blocks)})
    if scope_names:
        scopes = {k: v for k, v in scopes.items() if k in scope_names}
    rows = []
    for name, info in regions.items():
        vd = Y[info["local"]]
        for sc, (a, b) in scopes.items():
            seg = vd[:, a * bl: b * bl]
            if full:      # all 11 pipeline metrics (plus extras) with the pipeline's own analyse_region
                import criticality_voxel_pipeline_v7 as pl
                res = pl.analyse_region(name, seg.astype(float), info["coords"], [bl] * (b - a))
                r = _add_mr({k: v for k, v in res.items() if isinstance(v, (int, float, np.integer, np.floating)) and k not in ("n_voxels",)},
                            seg.astype(float), [bl] * (b - a))
            else:
                r = persistence_metrics(seg.astype(float), [bl] * (b - a))
            rows.append(dict(**meta, scope=sc, level="region", region=name.replace("-", "_"), n_voxels=len(info["local"]), n_blocks=b - a, **r))
    # whole-cortex population signal (all cortical voxels pooled into one signal), as in the paper's lobar / scalp comparisons
    if pooled:
        for sc, (a, b) in scopes.items():
            seg = Y[:, a * bl: b * bl].astype(float)
            if full:
                import criticality_voxel_pipeline_v7 as pl
                r = _add_mr(_numeric(pl.analyse_region("cortex-all", seg, all_coords, [bl] * (b - a))), seg, [bl] * (b - a))
            else:
                r = persistence_metrics(seg, [bl] * (b - a))
            rows.append(dict(**meta, scope=sc, level="pooled", region="cortex-all", n_voxels=Y.shape[0], n_blocks=b - a, **r))
    # scalp: whole array and lobar electrode groups, the same blocks and scopes
    if X is not None and groups:
        for gname, idx in groups.items():
            for sc, (a, b) in scopes.items():
                if full:
                    import criticality_voxel_pipeline_v7 as pl
                    xs = X[idx][:, a * bl: b * bl]
                    r = _add_mr(_numeric(pl.analyse_region(gname, xs, group_coords[gname], [bl] * (b - a), adj_radius_m=0.045, abs_threshold=True)),
                                xs, [bl] * (b - a), sensor=True)
                else:
                    r = persistence_metrics_sensor(X[idx][:, a * bl: b * bl], [bl] * (b - a))
                rows.append(dict(**meta, scope=sc, level="sensor", region=gname, n_voxels=len(idx), n_blocks=b - a, **r))
    return pd.DataFrame(rows), n_blocks


# ----------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------

def cmd_inspect(a):
    df = discover(a.bids)
    if df.empty:
        print("no *_eeg.(vhdr|edf|bdf|set|fif) files found under", a.bids); return
    print(f"{len(df)} recordings; subjects {df.subject.nunique()}, sessions {sorted(df.session.unique())}")
    print("\ntask label -> state (None = not recognised; fix STATE_PATTERNS or pass --state-map):")
    print(df.groupby(["task", "state"], dropna=False).size().to_string())
    r = mne.io.read_raw(df.iloc[0].path, preload=False)
    print(f"\nfirst file: {op.basename(df.iloc[0].path)}\n  channels {len(r.ch_names)} {r.ch_names[:8]}...\n  sfreq {r.info['sfreq']} Hz, duration {r.n_times / r.info['sfreq']:.1f} s")
    cnt = [len(recording_channels(p)) for p in df.path]
    print(f"usable EEG channels per recording: min {min(cnt)}, median {int(np.median(cnt))}, max {max(cnt)}; common to all downloaded: {len(common_channel_list(df.path.tolist()))}")
    d = []
    for p in df.sample(min(12, len(df)), random_state=1).path:
        rr = mne.io.read_raw(p, preload=False); d.append(rr.n_times / rr.info["sfreq"])
    print(f"durations of 12 random files (s): min {min(d):.0f}, median {np.median(d):.0f}, max {max(d):.0f}  (a 47-s block needs >= 94 s for 'first2')")


def cmd_channels(a):
    df = discover(a.bids)
    paths = df.path.tolist()
    counts = [len(recording_channels(p)) for p in paths]
    chans = common_channel_list(paths)
    print(f"{len(paths)} recordings; usable EEG channels per recording: min {min(counts)}, median {int(np.median(counts))}, max {max(counts)}")
    print(f"channels present in EVERY recording: {len(chans)}")
    allc = pd.Series([c for p in paths for c in recording_channels(p)]).value_counts()
    lacking = allc[allc < len(paths)]
    if len(lacking):
        print("channels missing from some recordings (count present):", dict(lacking.head(15)))
    with open(a.out, "w") as f:
        f.write("\n".join(chans) + "\n")
    print(f"wrote {a.out}  ({len(chans)} channels). Use it with: run --channel-list {a.out}")
    if len(chans) < 55:
        print("WARNING: fewer than 55 common channels; consider dropping the few recordings that lack the most channels.")


def cmd_run(a):
    df = select(discover(a.bids), a.subjects, a.sessions, a.states)
    df = df[df.state.notna()]
    if df.empty:
        sys.exit("nothing to process (check --bids, --subjects, --states; run 'inspect' first)")
    if a.channel_list:
        chan_list = [l.strip() for l in open(a.channel_list) if l.strip()]
    else:
        chan_list = common_channel_list(discover(a.bids).path.tolist())
        print(f"[warning] no --channel-list given: using the {len(chan_list)} channels common to ALL downloaded recordings; "
              "run 'channels' on the complete metadata and pass --channel-list so that every batch uses the same set")
    print(f"common electrode set: {len(chan_list)} channels")
    os.makedirs(op.join(a.out, "parts"), exist_ok=True)
    loc, log = None, []
    for _, r in df.iterrows():
        name = f"sub-{r.subject}_ses-{r.session}_{r.state}"
        part = op.join(a.out, "parts", name + ".csv")
        target = part
        if a.extras_only:
            os.makedirs(op.join(a.out, "parts_extra"), exist_ok=True)
            target = op.join(a.out, "parts_extra", name + ".csv")
            done = op.exists(part) and "level" in pd.read_csv(part, nrows=0).columns and (pd.read_csv(part, usecols=["level"]).level == "sensor").any()
            if op.exists(target) or done:
                print(f"[skip] {name} (scalp rows already present)"); continue
        elif op.exists(part):
            print(f"[skip] {name}"); continue
        try:
            t0 = time.perf_counter()
            raw = load_preprocessed(r.path, tuple(a.bandpass) if a.bandpass else None, drop=a.drop, channels=chan_list)
            if loc is None:
                loc = Localiser(raw)
            t1 = time.perf_counter()
            Y = loc.source_data(raw)
            t1b = time.perf_counter()
            X, groups = (None, None) if a.no_scalp else (sensor_signals(raw), scalp_groups(raw.ch_names))
            gcoords = scalp_group_coords(raw.ch_names, groups) if (a.full_metrics and groups) else None
            meta = dict(subject=r.subject, session=r.session, state=r.state)
            t2 = time.perf_counter()
            out, nb = analyse_recording(Y, ({} if a.extras_only else loc.regions), raw.info["sfreq"], meta, a.max_blocks, BLOCK_S, not a.no_per_block, a.full_metrics, X=X, groups=groups,
                                        all_coords=loc.all_coords, group_coords=gcoords, scope_names=a.scopes)
            t3 = time.perf_counter()
            out.to_csv(target, index=False)
            print(f"[done] {name}: {raw.n_times / raw.info['sfreq']:.0f} s, {nb} blocks, {len(raw.ch_names)} channels | "
                  f"load+filter {t1 - t0:.0f}s, source {t1b - t1:.0f}s, metrics {t3 - t2:.0f}s", flush=True)
        except Exception as e:
            print(f"[FAILED] {name}: {type(e).__name__}: {str(e)[:150]}", flush=True)


def cmd_merge(a):
    parts = sorted(glob.glob(op.join(a.out, "parts", "*.csv"))) + sorted(glob.glob(op.join(a.out, "parts_extra", "*.csv")))
    d = pd.concat([pd.read_csv(p, dtype={"subject": str, "session": str}) for p in parts], ignore_index=True)
    d.to_csv(op.join(a.out, "region_metrics_long.csv"), index=False)
    print(f"merged {len(parts)} recordings -> {a.out}/region_metrics_long.csv ({len(d)} rows)")
    print(d.groupby(["state", "scope"]).subject.nunique().unstack().to_string())


# ----------------------------------------------------------------------
# self-test: synthetic BIDS-like tree, source step replaced by a fixed random mapping
# ----------------------------------------------------------------------

def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp()
    names = [c for c in mne.channels.make_standard_montage("standard_1005").ch_names][:62]
    for sub in ("001", "002"):
        for ses in ("1", "2"):
            for task, gain in (("eyesclosed", 1.0), ("mathematic", 1.6)):
                d = op.join(root, f"sub-{sub}", f"ses-{ses}", "eeg"); os.makedirs(d, exist_ok=True)
                fs, T = 500.0, 110
                nch = 62 if (sub, ses, task) != ("002", "2", "mathematic") else 58      # one recording lacks 4 channels
                x = rng.normal(size=(nch, int(fs * T)))
                for k in range(1, x.shape[1]):                          # AR(1): task has longer memory
                    x[:, k] = (0.90 + 0.05 * (gain - 1)) * x[:, k - 1] + x[:, k]
                x = np.vstack([x, rng.normal(size=(2, x.shape[1]))])               # two EOG channels, stored as 'eeg'
                info = mne.create_info(names[:nch] + ["HEOG", "VEOG"], fs, "eeg")
                mne.io.RawArray(x * 1e-6, info).save(op.join(d, f"sub-{sub}_ses-{ses}_task-{task}_eeg.fif"), overwrite=True)
    df = discover(root); print("discovered:", len(df), "| states:", df.state.value_counts().to_dict())
    assert df.state.notna().all()
    sel = select(df, "1-2", ["1"], ["EC", "SUB"]); print("selection '1-2', session 1, EC+SUB:", len(sel), "(expected 4)")
    allc = common_channel_list(df.path.tolist())
    print("common channels over all recordings:", len(allc), "(expected 58: the smallest set; EOG channels excluded)")
    assert len(allc) == 58
    # fake source step: 4 pseudo-regions of 8 voxels, random sensor-to-voxel mapping
    M = rng.normal(size=(32, 58))
    regions = {f"ctx-lh-r{k}": dict(local=np.arange(8 * k, 8 * k + 8), coords=None) for k in range(4)}
    rows = []
    for _, r in sel.iterrows():
        raw = load_preprocessed(r.path, channels=allc)
        print(f"  preprocessed {r.state} sub-{r.subject}: {len(raw.ch_names)} channels (EOG dropped, common set), {raw.info['sfreq']:.0f} Hz, {raw.n_times / raw.info['sfreq']:.0f} s")
        Y = np.abs(M[:, :len(raw.ch_names)] @ raw.get_data())
        grp = {"all-sensors": np.arange(len(raw.ch_names)), "half": np.arange(len(raw.ch_names) // 2)}
        out, nb = analyse_recording(Y, regions, raw.info["sfreq"], dict(subject=r.subject, session=r.session, state=r.state), 6, BLOCK_S, True,
                                    X=sensor_signals(raw), groups=grp)
        rows.append(out)
    d = pd.concat(rows)
    rng2 = np.random.default_rng(3)
    regions_c = {k: dict(local=v["local"], coords=rng2.uniform(-0.05, 0.05, (8, 3))) for k, v in regions.items()}
    t_full = time.perf_counter()
    full_out, _ = analyse_recording(Y[:, :95000], regions_c, 1000.0, dict(subject="x", session="1", state="EC"), 2, BLOCK_S, False, True, pooled=False)
    nm = [c for c in full_out.columns if c not in ("subject", "session", "state", "scope", "region", "n_voxels", "n_blocks")]
    gc = {k: rng2.uniform(-0.09, 0.09, (len(v), 3)) for k, v in grp.items()}
    allc_ = rng2.uniform(-0.05, 0.05, (Y.shape[0], 3))
    fo, _ = analyse_recording(Y[:, :95000], regions_c, 1000.0, dict(subject="x", session="1", state="EC"), 2, BLOCK_S, False, True,
                              X=sensor_signals(raw)[:, :95000], groups=grp, all_coords=allc_, group_coords=gc, scope_names=["first2"])
    nf = {lv: len([c for c in fo[fo.level == lv].dropna(axis=1, how="all").columns if c not in ("subject", "session", "state", "scope", "level", "region", "n_voxels", "n_blocks")]) for lv in ("region", "pooled", "sensor")}
    print("full metrics at every level (metric columns per level, scope first2 only):", nf)
    assert min(nf.values()) >= 20 and set(fo.scope) == {"first2"}
    assert fo["mr_m"].notna().all(), "MR index missing from the full-metrics path"
    pers = analyse_recording(Y[:, :95000], {}, 1000.0, dict(subject="x", session="1", state="EC"), 2, BLOCK_S, False, False, scope_names=["first2"])[0]
    d_mr = abs(fo[(fo.level == "pooled")].mr_m.values[0] - pers[pers.level == "pooled"].mr_m.values[0])
    print("MR index, full path minus persistence-only path (pooled row):", d_mr)
    assert d_mr < 1e-12
    print(f"--full-metrics path: {len(nm)} metric columns in {time.perf_counter() - t_full:.0f} s for 4 regions x 2 scopes, e.g. {nm[:8]}")
    ex, _ = analyse_recording(Y, {}, 1000.0, dict(subject="x", session="1", state="EC"), 6, BLOCK_S, False, False, X=sensor_signals(raw), groups=grp)
    assert set(ex.level) == {"pooled", "sensor"}, "extras-only should give pooled + sensor rows only"
    print("extras-only rows:", ex.level.value_counts().to_dict())
    print("levels:", d.level.value_counts().to_dict(), "| sensor groups:", sorted(d[d.level == "sensor"].region.unique()))
    assert set(d.level) == {"region", "pooled", "sensor"}
    g = d[(d.scope == "first2") & (d.level == "region")].groupby("state")[["dfa_alpha", "hurst_H", "autocorr_decay"]].mean().round(3)
    print("\nmean persistence metrics, scope 'first2' (the AR(1) task signals have longer memory, so SUB should exceed EC):\n", g.to_string())
    print("scopes produced:", sorted(d.scope.unique()), "| rows:", len(d))
    assert g.loc["SUB", "dfa_alpha"] > g.loc["EC", "dfa_alpha"], "persistence ordering not recovered"
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect"); i.add_argument("--bids", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bids", required=True); r.add_argument("--out", default="stage14_results")
    r.add_argument("--subjects", default=None, help="e.g. 1-10 or 7"); r.add_argument("--sessions", nargs="+", default=None)
    r.add_argument("--states", nargs="+", default=None, choices=["EO", "EC", "SUB", "MUSIC", "MEM"])
    r.add_argument("--max-blocks", type=int, default=6); r.add_argument("--no-per-block", action="store_true")
    r.add_argument("--full-metrics", action="store_true", help="all pipeline metrics (slow: use on a subset)")
    r.add_argument("--scopes", nargs="+", default=None, help="restrict the scopes, e.g. --scopes all (halves the cost); default: first2 all [b1..b6]")
    r.add_argument("--no-scalp", action="store_true", help="skip the scalp (sensor) and pooled whole-cortex analyses")
    r.add_argument("--extras-only", action="store_true", help="only the pooled whole-cortex and scalp rows (no 67 regions), for recordings that lack them; writes parts_extra/")
    r.add_argument("--bandpass", nargs=2, type=float, default=[0.1, 100.0]); r.add_argument("--drop", nargs="*", default=[])
    r.add_argument("--channel-list", default=None, help="text file with one channel per line (from the 'channels' command)")
    c = sub.add_parser("channels"); c.add_argument("--bids", required=True); c.add_argument("--out", default="common_channels.txt")
    m = sub.add_parser("merge"); m.add_argument("--out", default="stage14_results")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "run": cmd_run, "merge": cmd_merge, "channels": cmd_channels}.get(a.cmd, lambda x: selftest())(a)


if __name__ == "__main__":
    main()
