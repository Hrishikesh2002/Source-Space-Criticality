#!/usr/bin/env python
# coding: utf-8
"""
stage3_cleaned_rerun.py
=======================

Do the rest-to-task differences survive removal of ocular activity?

Matching windows on blink rate (stage 2b) cannot settle this: blink rate is
also a marker of attentional state, and the conditions barely overlap. Here
the ocular component is removed from the signal itself.

Per subject
  1. All recordings the pipeline uses (the 120 s rest and the six task
     blocks) are loaded with the pipeline's own loaders, renamed, and
     average-referenced.
  2. ICA is fitted on the concatenation (1 Hz high-passed copy, FastICA,
     99% variance). Ocular components are those whose time course correlates
     with the frontopolar signal (Fp1/Fp2, 1-10 Hz) at |r| >= 0.30 AND whose
     scalp map is frontally concentrated (>= 20% of squared weight on
     frontal channels); at most 3 per subject.
  3. The components are projected out of every recording (applied to the
     unfiltered data).
  4. The UNCHANGED pipeline then source-localises the cleaned recordings
     (forward model, noise covariance, inverse exactly as before): its raw
     loaders and its save step are swapped, nothing else. Source estimates are
     not written to disk; window metrics are computed in memory with the same
     windows and condition-wide thresholds as stage 1.
  5. A cleaning report records, per recording, blink rate, frontal slow
     power and the share of epochs over 100 uV before and after.

`compare` then sets the cleaned rest-to-task gaps beside the original ones.

Usage
-----
    python stage3_cleaned_rerun.py run --n-jobs 8 --output stage3_results
    python stage3_cleaned_rerun.py run --subjects 002 --output stage3_test
    python stage3_cleaned_rerun.py compare --stage1 stage1_results --stage3 stage3_results
    python stage3_cleaned_rerun.py selftest
"""

import argparse
import os
import os.path as op
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

warnings.filterwarnings("ignore")

import stage1_alpha_fieldstandard as s1
import stage2_artifacts as s2
import stage2b_discriminate as s2b

FRONTAL = ["Fp1", "Fp2", "AF3", "AF4", "AF7", "AF8", "F7", "F8"]
AUX = ["BP1", "BP2", "BP3", "BP4", "HL1", "HL2"]
SEGS = ["geo1", "geo2", "geo3", "word1", "word2", "word3"]


# ======================================================================
# Ocular ICA
# ======================================================================

def fit_ocular_ica(arrays, ch_names, fs, r_thr=0.30, front_thr=0.20, max_remove=3,
                   n_components=0.99, seed=97):
    """arrays: list of (n_ch, L) average-referenced EEG in volts.
    Returns (ica, exclude, table) where table lists every component's
    correlation with the frontopolar signal and frontal weight share."""
    import mne
    from mne.preprocessing import ICA
    mne.set_log_level("ERROR")
    X = np.concatenate(arrays, axis=1)
    info = mne.create_info(list(ch_names), fs, "eeg")
    raw = mne.io.RawArray(X.copy(), info, verbose=False)
    raw.filter(1.0, None, verbose=False)
    ica = ICA(n_components=n_components, method="fastica", random_state=seed, max_iter=1000)
    ica.fit(raw, verbose=False)
    src = ica.get_sources(raw).get_data()
    fp = [ch_names.index(c) for c in ("Fp1", "Fp2") if c in ch_names]
    sos = sp_signal.butter(2, [1.0 / (fs / 2), 10.0 / (fs / 2)], btype="band", output="sos")
    ref = sp_signal.sosfiltfilt(sos, raw.get_data()[fp].mean(axis=0))
    comp = ica.get_components()
    fr_idx = [ch_names.index(c) for c in FRONTAL if c in ch_names]
    rows = []
    for i in range(src.shape[0]):
        s = sp_signal.sosfiltfilt(sos, src[i])
        r = float(np.corrcoef(s, ref)[0, 1])
        share = float((comp[fr_idx, i] ** 2).sum() / (comp[:, i] ** 2).sum())
        rows.append({"component": i, "r_frontopolar": r, "frontal_share": share})
    tab = pd.DataFrame(rows)
    cand = tab[(tab.r_frontopolar.abs() >= r_thr) & (tab.frontal_share >= front_thr)]
    exclude = cand.reindex(cand.r_frontopolar.abs().sort_values(ascending=False).index)["component"].tolist()[:max_remove]
    return ica, [int(e) for e in exclude], tab


def apply_ica(ica, exclude, X, ch_names, fs):
    import mne
    if not exclude:
        return X.copy()
    raw = mne.io.RawArray(X.copy(), mne.create_info(list(ch_names), fs, "eeg"), verbose=False)
    ica.apply(raw, exclude=list(exclude), verbose=False)
    return raw.get_data()


# ======================================================================
# Subject cleaner: loads with the pipeline's own loaders, returns cleaned raws
# ======================================================================

class SubjectCleaner:
    def __init__(self, sid, pl, orig_rest, orig_task, **ica_kw):
        import mne
        self.sid, self.pl = sid, pl
        cnt_r = pl._find_cnt(pl.RESTING_FOLDER, sid)
        cnt_t = pl._find_cnt(pl.TASK_FOLDER, sid)
        win = pl.get_task_windows(int(sid))
        self.keys, self.orig = [], {}
        self.orig[("rest",)] = orig_rest(cnt_r); self.keys.append(("rest",))
        for sg in SEGS:
            t0, t1 = win[sg]
            k = ("task", round(t0, 3), round(t1, 3))
            self.orig[k] = orig_task(cnt_t, t0, t1); self.keys.append(k)
        X, self.names = {}, None
        for k in self.keys:
            r = self.orig[k].copy()
            r = pl.rename_channels(r)
            r.apply_proj()
            X[k] = r.get_data(); self.names = list(r.ch_names); self.fs = r.info["sfreq"]
        self.ica, self.exclude, self.ica_table = fit_ocular_ica(
            [X[k] for k in self.keys], self.names, self.fs, **ica_kw)
        self.cleaned, self.report = {}, []
        for k in self.keys:
            Xc = apply_ica(self.ica, self.exclude, X[k], self.names, self.fs)
            raw = self.orig[k]
            data = raw.get_data().copy()
            eeg_idx = [i for i, n in enumerate(raw.ch_names) if n not in AUX]
            if len(eeg_idx) != Xc.shape[0]:
                raise RuntimeError("EEG channel count changed between loading and renaming")
            data[eeg_idx] = Xc
            self.cleaned[k] = mne.io.RawArray(data, raw.info.copy(), verbose=False)
            for tag, arr in (("before", X[k]), ("after", Xc)):
                f = s2.artifact_features(arr, self.names, None, self.fs)
                self.report.append({"subject": sid, "recording": "_".join(map(str, k)), "stage": tag,
                                    "n_removed": len(self.exclude), "removed": ";".join(map(str, self.exclude)),
                                    **{c: f[c] for c in ("blink_rate_fp", "frontal_slow_log", "epoch_reject_frac")}})

    def get(self, key):
        return self.cleaned[key].copy()


def run_subject(sid, out_dir, pl, n_split=1, n_jobs=1, **ica_kw):
    """Clean, re-localise with the unchanged pipeline, compute window metrics."""
    parts = op.join(out_dir, "parts"); os.makedirs(parts, exist_ok=True)
    done = all(op.exists(op.join(parts, f"m_{sid}_{c}.csv")) for c in ("resting", "task_geo", "task_word"))
    if done:
        print(f"  [skip] {sid}"); return
    orig_dir = pl.SL_OUTPUT_DIR
    lens = []
    for c in ("task_geo", "task_word"):
        lens += np.load(op.join(orig_dir, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
    chunk = int(min(lens))

    orig_rest, orig_task, orig_save, orig_dir_attr = (pl.load_raw_resting, pl.load_raw_task_segment,
                                                      pl.save_subject_voxel_data, pl.SL_OUTPUT_DIR)
    cleaner = SubjectCleaner(sid, pl, orig_rest, orig_task, **ica_kw)
    print(f"  {sid}: removed ICA components {cleaner.exclude}", flush=True)
    pd.DataFrame(cleaner.report).to_csv(op.join(parts, f"clean_report_{sid}.csv"), index=False)
    cleaner.ica_table.assign(subject=sid).to_csv(op.join(parts, f"ica_table_{sid}.csv"), index=False)

    def rest_loader(filename, max_duration_s=getattr(pl, "MAX_DURATION_S", 120.0)):
        return cleaner.get(("rest",))

    def task_loader(filename, tmin, tmax):
        return cleaner.get(("task", round(tmin, 3), round(tmax, 3)))

    def save_hook(stc, vol_src, s_dir, sub_code, condition="resting", block_lengths=None):
        region_map, coords = pl.build_region_voxel_map(stc, vol_src, s_dir)
        data = np.asarray(stc.data, dtype=np.float32)
        blocks = s1.rest_chunks(data.shape[1], chunk) if condition == "resting" else list(block_lengths)
        wins = s1.build_windows(blocks, n_split)
        m = s1.window_region_metrics(data, coords, region_map, wins, n_jobs=n_jobs)
        m.insert(0, "condition", condition); m.insert(0, "subject", sub_code)
        m.to_csv(op.join(parts, f"m_{sub_code}_{condition}.csv"), index=False)
        print(f"  {sub_code} {condition}: {len(wins)} windows, cleaned", flush=True)

    tmp = tempfile.mkdtemp(prefix="stage3_empty_")
    try:
        pl.load_raw_resting, pl.load_raw_task_segment = rest_loader, task_loader
        pl.save_subject_voxel_data, pl.SL_OUTPUT_DIR = save_hook, tmp
        pl.source_localise_resting(sid)
        for cond in ("task_geo", "task_word"):
            pl.source_localise_task_condition(sid, cond)
    finally:
        pl.load_raw_resting, pl.load_raw_task_segment = orig_rest, orig_task
        pl.save_subject_voxel_data, pl.SL_OUTPUT_DIR = orig_save, orig_dir_attr


def run(args):
    import criticality_voxel_pipeline_v7 as pl
    os.makedirs(args.output, exist_ok=True)
    for sid in (args.subjects or pl.SUBJECT_IDS):
        run_subject(sid, args.output, pl, args.split, args.n_jobs)
    parts = op.join(args.output, "parts")
    pd.concat([pd.read_csv(op.join(parts, f), dtype={"subject": str}) for f in sorted(os.listdir(parts))
               if f.startswith("m_")]).to_csv(op.join(args.output, "stage3_window_metrics.csv"), index=False)
    pd.concat([pd.read_csv(op.join(parts, f), dtype={"subject": str}) for f in sorted(os.listdir(parts))
               if f.startswith("clean_report_")]).to_csv(op.join(args.output, "stage3_cleaning_report.csv"), index=False)
    print(f"Wrote {args.output}/stage3_window_metrics.csv and stage3_cleaning_report.csv")


# ======================================================================
# Comparison
# ======================================================================

def run_compare(args):
    wdf = pd.read_csv(op.join(args.stage1, "stage1_windows.csv"), dtype={"subject": str})
    m1 = pd.read_csv(op.join(args.stage1, "stage1_window_metrics.csv"), dtype={"subject": str})
    m3 = pd.read_csv(op.join(args.stage3, "stage3_window_metrics.csv"), dtype={"subject": str})
    rep = pd.read_csv(op.join(args.stage3, "stage3_cleaning_report.csv"), dtype={"subject": str})
    print("=== CLEANING REPORT (mean over recordings) ===")
    g = rep.groupby("stage")[["blink_rate_fp", "frontal_slow_log", "epoch_reject_frac"]].mean().loc[["before", "after"]]
    print(g.round(3).to_string())
    per = rep[rep.stage == "after"].drop_duplicates("subject")[["subject", "n_removed", "removed"]]
    print(f"components removed per subject: {per.n_removed.value_counts().sort_index().to_dict()} "
          f"(0 = no ocular component found for that subject)")
    print("subjects with none removed:", per[per.n_removed == 0].subject.tolist())
    keys = ["subject", "condition", "window"]
    out_rows = []
    for rs, title in (("cortical", "CORTICAL REGIONS (primary analysis set)"), ("gm", "GREY MATTER ONLY"), ("all", "ALL REGIONS")):
        a1 = s1.aggregate_windows(m1, wdf, rs)
        a3 = s1.aggregate_windows(m3, wdf, rs)
        print(f"\n=== {title}: rest -> task gap, original vs ocular-cleaned (95% bootstrap CI over subjects) ===")
        print(f"{'metric':22s} {'original':>26s} {'cleaned':>26s} {'retained':>9s}")
        for m in ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "mr_tau_ms", "dfa_alpha_continuous",
                  "hurst_H_continuous", "av_dur_mean", "cv", "eig_largest", "susceptibility", "spectral_beta"]:
            if m not in a1.columns or m not in a3.columns:
                continue
            g1, l1, h1, _ = s2b.gap_ci(a1, m, args.n_boot)
            g3, l3, h3, _ = s2b.gap_ci(a3, m, args.n_boot)
            ret = f"{g3 / g1:5.0%}" if np.isfinite(g1) and abs(g1) > 1e-12 else "  n/a"
            nd = 1 if m in ("autocorr_decay", "mr_tau_ms") else 3
            print(f"{m:22s} {s2b._fmt(g1, l1, h1, nd):>26s} {s2b._fmt(g3, l3, h3, nd):>26s} {ret:>9s}")
            out_rows.append(dict(regions=rs, metric=m, gap_original=g1, gap_original_lo=l1, gap_original_hi=h1,
                                 gap_cleaned=g3, gap_cleaned_lo=l3, gap_cleaned_hi=h3,
                                 retained=(g3 / g1) if np.isfinite(g1) and abs(g1) > 1e-12 else np.nan))
    pd.DataFrame(out_rows).to_csv(op.join(args.stage3, "stage3_ocular_compare.csv"), index=False)
    print(f"Wrote {args.stage3}/stage3_ocular_compare.csv")
    print("\nReading: 'retained' = cleaned gap / original gap. A gap that stays clearly above 0 after ocular "
          "removal is not an ocular artifact. ICA removes only the components it identifies as ocular; "
          "residual ocular and non-ocular artifacts (drift, muscle) can remain.")


# ======================================================================
# Self-test: synthetic EEG with planted blinks + mock pipeline
# ======================================================================

NAMES = (["Fp1", "Fp2", "AF3", "AF4", "AF7", "AF8", "F7", "F8", "F3", "F4", "Fz", "FC1", "FC2", "C3", "C4", "Cz",
          "T7", "T8", "CP1", "CP2", "P3", "P4", "Pz", "P7", "P8", "O1", "O2", "Oz", "PO3", "PO4"]
         + [f"X{i}" for i in range(34)])


def synth_eeg(rng, L, fs=1000.0, blink_per_min=15.0, n_src=18):
    n = len(NAMES)
    ant = np.array([1.0 if c in FRONTAL else (0.5 if c.startswith(("F", "C")) else 0.1) for c in NAMES])
    topo = rng.standard_normal((n, n_src))
    F = np.fft.rfftfreq(L, 1 / fs); F[0] = F[1]
    S = np.fft.irfft(np.fft.rfft(rng.standard_normal((n_src, L)), axis=1) / F ** 0.9, n=L, axis=1)
    S = S / S.std(axis=1, keepdims=True) * 5e-6
    t = np.arange(L)
    s = np.zeros(L)
    for pos in rng.choice(np.arange(500, L - 500, 700), int(blink_per_min * L / fs / 60), replace=False) if blink_per_min else []:
        s += 200e-6 * np.exp(-0.5 * ((t - pos) / 90.0) ** 2)
    blink_topo = np.exp(-2.0 * (1 - ant)) * (1 + 0.1 * rng.standard_normal(n))
    brain = topo @ S
    return brain, brain + np.outer(blink_topo, s)


def selftest():
    rng = np.random.default_rng(0)
    fs, L = 1000.0, 60000
    print("1. ocular ICA on synthetic EEG (planted frontal blink component)")
    for rate in (0.0, 15.0):
        arrays, truths = [], []
        for _ in range(3):
            b, x = synth_eeg(rng, L, blink_per_min=rate)
            ref = x.mean(axis=0, keepdims=True)
            arrays.append(x - ref); truths.append(b - b.mean(axis=0, keepdims=True))
        ica, ex, tab = fit_ocular_ica(arrays, NAMES, fs)
        clean = [apply_ica(ica, ex, a, NAMES, fs) for a in arrays]
        f0 = s2.artifact_features(arrays[0], NAMES, None, fs); f1 = s2.artifact_features(clean[0], NAMES, None, fs)
        post = [NAMES.index(c) for c in ("O1", "O2", "Oz", "Pz")]
        cor = lambda a, b: np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in post])
        print(f"   planted {rate:4.1f} blinks/min: removed components {ex}; blink rate {f0['blink_rate_fp']:.1f} -> "
              f"{f1['blink_rate_fp']:.1f}/min; frontal slow {f0['frontal_slow_log']:.2f} -> {f1['frontal_slow_log']:.2f}; "
              f"posterior-channel correlation with true brain signal {cor(arrays[0], truths[0]):.3f} -> {cor(clean[0], truths[0]):.3f}")

    print("2. pipeline swap mechanics with a mock pipeline (no MNE source space, no real data)")
    import types, mne
    tmp = tempfile.mkdtemp(); orig = op.join(tmp, "orig"); os.makedirs(orig)
    sid = "001"
    Lb = 6000
    for c in ("task_geo", "task_word"):
        np.save(op.join(orig, f"sub_{sid}_{c}_block_lengths.npy"), np.array([Lb, Lb, Lb]))
    mk_names = [str(i) for i in range(1, 65)] + AUX
    id2name = dict(zip(mk_names[:64], NAMES))
    store = {}

    def make_raw(tmin, L_):
        _, x = synth_eeg(rng, L_, blink_per_min=18.0)
        data = np.vstack([x, 1e-4 * rng.standard_normal((6, L_))])
        info = mne.create_info(mk_names, fs, ["eeg"] * 70)
        raw = mne.io.RawArray(data, info, verbose=False)
        raw.set_eeg_reference("average", projection=True, verbose=False)
        return raw

    seen = {}
    pl = types.SimpleNamespace(
        SL_OUTPUT_DIR=orig, RESTING_FOLDER="r", TASK_FOLDER="t", MAX_DURATION_S=120.0,
        SUBJECT_IDS=[sid],
        _find_cnt=lambda folder, s: f"{folder}/{s}.cnt",
        get_task_windows=lambda s: {sg: (10.0 * i, 10.0 * i + Lb / fs - 0.0) for i, sg in enumerate(SEGS)},
        load_raw_resting=lambda fn, max_duration_s=120.0: make_raw(0, 3 * Lb + 800),
        load_raw_task_segment=lambda fn, a, b_: make_raw(a, Lb),
    )
    def rename(raw):
        raw.drop_channels([a for a in AUX if a in raw.ch_names]); raw.rename_channels(id2name); return raw
    pl.rename_channels = rename
    pl.subject_id_from_path = lambda p: sid
    def fake_regions(stc, vol_src, s_dir):
        n = stc.data.shape[0]
        idx = np.array_split(np.arange(n), 6)
        rm = {f"r{k}": {"voxel_indices": ix, "coords": rng.uniform(0, 0.05, (len(ix), 3))} for k, ix in enumerate(idx)}
        return rm, rng.uniform(0, 0.05, (n, 3))
    pl.build_region_voxel_map = fake_regions

    def fake_localise(raws):
        blocks = []
        for r in raws:
            r = pl.rename_channels(r); r.apply_proj()
            d = r.get_data()
            seen.setdefault("blink", []).append(s2.artifact_features(d, NAMES, None, fs)["blink_rate_fp"])
            blocks.append(np.abs(rng.standard_normal((36, d.shape[1]))).astype(np.float32))
        return blocks

    def src_rest(s):
        raw = pl.load_raw_resting("x")
        data = fake_localise([raw])[0]
        pl.save_subject_voxel_data(types.SimpleNamespace(data=data), None, None, s, "resting")
    def src_task(s, cond):
        raws = [pl.load_raw_task_segment("x", *pl.get_task_windows(int(s))[sg]) for sg in (SEGS[:3] if cond == "task_geo" else SEGS[3:])]
        blocks = fake_localise(raws)
        pl.save_subject_voxel_data(types.SimpleNamespace(data=np.concatenate(blocks, axis=1)), None, None, s, cond,
                                   block_lengths=[b.shape[1] for b in blocks])
    pl.source_localise_resting, pl.source_localise_task_condition = src_rest, src_task
    pl.save_subject_voxel_data = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("original save must be swapped out"))

    # blink rate the pipeline would see WITHOUT cleaning
    raw_plain = [pl.load_raw_task_segment("x", 0, 1) for _ in range(3)]
    plain = np.mean([s2.artifact_features(pl.rename_channels(r).apply_proj().get_data(), NAMES, None, fs)["blink_rate_fp"] for r in raw_plain])
    out = op.join(tmp, "out")
    run_subject(sid, out, pl, n_split=1, n_jobs=1)
    cleaned_seen = np.mean(seen["blink"])
    print(f"   blink rate the localisation step received: uncleaned {plain:.1f}/min -> cleaned {cleaned_seen:.1f}/min")
    parts = sorted(os.listdir(op.join(out, "parts")))
    print(f"   files written: {parts}")
    m = pd.read_csv(op.join(out, "parts", f"m_{sid}_task_geo.csv"))
    print(f"   task_geo windows: {sorted(m.window.unique())}, regions {m.region.nunique()}, "
          f"loaders restored: {pl.load_raw_resting.__name__ == '<lambda>' and pl.load_raw_task_segment.__name__ == '<lambda>'}, "
          f"SL_OUTPUT_DIR restored: {pl.SL_OUTPUT_DIR == orig}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--subjects", nargs="+", default=None)
    r.add_argument("--split", type=int, default=1)
    r.add_argument("--n-jobs", type=int, default=4)
    r.add_argument("--output", default="stage3_results")
    c = sub.add_parser("compare")
    c.add_argument("--stage1", default="stage1_results")
    c.add_argument("--stage3", default="stage3_results")
    c.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"run": run, "compare": run_compare}.get(args.cmd, lambda a: selftest())(args)
