#!/usr/bin/env python
# coding: utf-8
"""
stage1_alpha_fieldstandard.py
=============================

Real-data tests of two questions raised by Reviewer 1 (#5) and by the
literature (Becker et al. 2018 J Neurosci; Priesemann & Shriki 2018 PLoS CB):

  Q1. Is the rest-to-task shift in the reported metrics explained by the
      alpha difference between eyes-closed rest and eyes-open task?
  Q2. Do field-standard measures (alpha- and beta-band envelope DFA at the
      sensors; the multistep-regression branching estimator; the
      crackling-noise scaling relation) show the same rest-to-task pattern?

Design
------
Each recording is cut into windows that never cross a block boundary:
  * task conditions: the three recorded blocks (optionally split further)
  * rest: consecutive chunks of the same length as a task block, so rest and
    task are length-matched (rest is 120 s; two task-length chunks are used)
Per window:
  * all source-space metrics, computed from the cached source estimates with
    every voxel thresholded at mean + 2 SD of the WHOLE condition (as in the
    main analysis) rather than of the window itself
  * sensor-level alpha features from the raw EEG (average reference): log
    alpha power (8-13 Hz) over posterior channels and over all channels,
    alpha peak height over a 1/f baseline, aperiodic slope
Per block (sensors):
  * envelope DFA of the alpha band (8-13 Hz) and beta band (15-25 Hz),
    Hilbert amplitude, fit range 1-8 s

Analysis (command `analyse`)
----------------------------
For each metric, subjects are the unit of inference (bootstrap over
subjects). Reported:
  gap          mean rest-to-task change
  alpha slope  how much the metric changes per unit of alpha across windows
               *within* a condition (so it is not confounded with condition)
  predicted    alpha slope x the rest-to-task alpha difference: the part of
               the gap that alpha alone would produce, if the within-condition
               slope also holds across conditions (stated assumption)
  explained    predicted / gap
  adjusted     rest-to-task change after regressing out alpha (subject fixed
               effects); identifiable only to the extent that alpha varies
               independently of condition, so it carries wide intervals
  rho          Spearman correlation across subjects between change in metric
               and change in alpha

Usage
-----
    python stage1_alpha_fieldstandard.py extract --n-jobs 8
    python stage1_alpha_fieldstandard.py extract --n-jobs 8 --split 3 --output stage1_split3
    python stage1_alpha_fieldstandard.py analyse
    python stage1_alpha_fieldstandard.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

FS = 1000.0
ALPHA_BAND = (8.0, 13.0)
BETA_BAND = (15.0, 25.0)
POSTERIOR = ["O1", "Oz", "O2", "POz", "PO3", "PO4", "PO7", "PO8", "Pz", "P3", "P4",
             "P1", "P2", "P5", "P6", "POO7", "POO8"]

METRICS_11 = ["dfa_alpha", "spectral_beta", "hurst_H", "av_size_alpha", "av_dur_alpha",
              "av_dur_mean", "eig_largest", "eig_n_signal", "susceptibility", "cv",
              "autocorr_decay"]
REGION_METRICS = METRICS_11 + ["dfa_alpha_continuous", "hurst_H_continuous", "mr_m",
                               "mr_tau_ms", "av_scaling_dev", "active_fraction"]
SENSOR_METRICS = ["env_dfa_alpha_post", "env_dfa_alpha_all", "env_dfa_beta_post",
                  "env_dfa_beta_all"]

NON_GM = {"Unknown", "Left_Cerebral_White_Matter", "Right_Cerebral_White_Matter",
          "Left_Lateral_Ventricle", "Right_Lateral_Ventricle", "Left_Inf_Lat_Vent",
          "Right_Inf_Lat_Vent", "3rd_Ventricle", "4th_Ventricle", "CSF",
          "Left_choroid_plexus", "Right_choroid_plexus", "CC_Posterior", "CC_Mid_Posterior",
          "CC_Central", "CC_Mid_Anterior", "CC_Anterior", "Left_Cerebellum_White_Matter",
          "Right_Cerebellum_White_Matter", "Optic_Chiasm"}


# ======================================================================
# Windows
# ======================================================================

def build_windows(block_lengths, n_split=1):
    """Windows inside blocks: dicts with global start/end (into the
    concatenated series), block index, window index."""
    wins, off, w = [], 0, 0
    for b, L in enumerate(block_lengths):
        edges = np.linspace(0, L, n_split + 1).astype(int)
        for k in range(n_split):
            wins.append({"window": w, "block": b, "start": off + int(edges[k]),
                         "end": off + int(edges[k + 1])})
            w += 1
        off += int(L)
    return wins


def rest_chunks(total_samples, chunk_len):
    """Block lengths for rest: as many full chunks of the task block length
    as fit (the remainder is discarded to keep rest and task length-matched)."""
    return [int(chunk_len)] * int(total_samples // chunk_len)


# ======================================================================
# Sensor features
# ======================================================================

def _channel_groups(ch_names):
    post = [i for i, c in enumerate(ch_names) if c in POSTERIOR]
    return (post if post else list(range(len(ch_names)))), list(range(len(ch_names)))


def alpha_features(data, ch_names, fs=FS):
    """
    Sensor-level alpha features of one window. `data` is (n_ch, L), average
    referenced. Welch PSD with 4-s segments; aperiodic baseline = log-log
    line through 3-6 Hz and 15-25 Hz (flanking the alpha peak).
    """
    nper = int(min(4 * fs, data.shape[1]))
    f, P = sp_signal.welch(data, fs=fs, nperseg=nper, axis=-1)
    post, allc = _channel_groups(ch_names)
    band = (f >= ALPHA_BAND[0]) & (f <= ALPHA_BAND[1])
    out = {}
    for tag, idx in (("post", post), ("all", allc)):
        Pm = P[idx].mean(axis=0)
        out[f"alpha_log_{tag}"] = float(np.log10(Pm[band].mean()))
    Pm = P[post].mean(axis=0)
    flank = ((f >= 3) & (f <= 6)) | ((f >= 15) & (f <= 25))
    slope, icpt = np.polyfit(np.log10(f[flank]), np.log10(Pm[flank]), 1)
    base = 10 ** (icpt + slope * np.log10(f[band]))
    out["alpha_peak_db_post"] = float(10 * np.log10(Pm[band].mean() / base.mean()))
    out["aperiodic_slope_post"] = float(slope)
    out["beta_log_post"] = float(np.log10(Pm[(f >= BETA_BAND[0]) & (f <= BETA_BAND[1])].mean()))
    return out


def envelope_dfa(data, ch_names, fs=FS, trim_s=2.0, fit_s=(1.0, 8.0)):
    """
    Field-standard envelope DFA at the sensors (Linkenkaer-Hansen et al.
    2001; Hardstone et al. 2012): band-pass (zero-phase FIR), Hilbert
    amplitude, DFA over 1-8 s (the longest range a 47-s block supports),
    per channel; median over posterior and over all channels.
    """
    import mne
    from block_aware_metrics import dfa_ba
    post, allc = _channel_groups(ch_names)
    out = {}
    for tag, (lo, hi) in (("alpha", ALPHA_BAND), ("beta", BETA_BAND)):
        x = mne.filter.filter_data(data.astype(np.float64), fs, lo, hi, method="fir",
                                   verbose=False)
        tr = int(trim_s * fs)
        env = np.abs(sp_signal.hilbert(x[:, tr:-tr], axis=1))
        L = env.shape[1]
        d = np.array([dfa_ba(env[c], [L], n_scales=10, min_sc=int(fit_s[0] * fs),
                             max_frac=min(0.25, fit_s[1] * fs / L)) for c in range(env.shape[0])])
        out[f"env_dfa_{tag}_post"] = float(np.nanmedian(d[post]))
        out[f"env_dfa_{tag}_all"] = float(np.nanmedian(d[allc]))
    return out


# ======================================================================
# Per-window region metrics
# ======================================================================

def _region_job(name, X, coords, thr_ref, wins, pl):
    rows = []
    for w in wins:
        seg = X[:, w["start"]:w["end"]]
        r = pl.analyse_region(name, seg, coords, [seg.shape[1]], thr_ref=thr_ref, extras=True)
        r["window"] = w["window"]
        rows.append(r)
    return rows


def window_region_metrics(stc, coords_all, region_map, wins, n_jobs=1):
    import criticality_voxel_pipeline_v7 as pl
    from joblib import Parallel, delayed
    jobs = []
    for name, info in region_map.items():
        idx = np.asarray(info["voxel_indices"], int)
        X = np.ascontiguousarray(stc[idx, :])
        thr = (X.mean(axis=1, keepdims=True), X.std(axis=1, keepdims=True))
        jobs.append((name, X, np.asarray(info["coords"]), thr))
    res = Parallel(n_jobs=n_jobs)(delayed(_region_job)(n, X, c, t, wins, pl) for n, X, c, t in jobs)
    keep = ["region", "n_voxels", "window"] + REGION_METRICS
    df = pd.DataFrame([r for rr in res for r in rr])
    return df[[c for c in keep if c in df.columns]]


# ======================================================================
# Extraction for one subject x condition
# ======================================================================

def extract_condition(sid, cond, providers, n_split=1, n_jobs=1, verbose=True):
    """Returns (metrics_df, windows_df)."""
    stc, coords, region_map, block_lengths = providers["cache"](sid, cond)
    if cond == "resting":
        chunk = providers["rest_chunk_len"](sid)
        blocks = rest_chunks(stc.shape[1], chunk)
    else:
        blocks = list(block_lengths)
    wins = build_windows(blocks, n_split)

    raw_blocks, ch_names, fs = providers["raw"](sid, cond, blocks)
    rows, blk_dfa = [], {}
    for b, data in enumerate(raw_blocks):
        blk_dfa[b] = envelope_dfa(data, ch_names, fs)
    off = 0
    for w in wins:
        data = raw_blocks[w["block"]]
        block_start = sum(blocks[:w["block"]])
        seg = data[:, w["start"] - block_start:w["end"] - block_start]
        r = {"subject": sid, "condition": cond, **w, **alpha_features(seg, ch_names, fs),
             **blk_dfa[w["block"]]}
        rows.append(r)
    wdf = pd.DataFrame(rows)
    mdf = window_region_metrics(stc, coords, region_map, wins, n_jobs=n_jobs)
    mdf.insert(0, "condition", cond)
    mdf.insert(0, "subject", sid)
    if verbose:
        print(f"  {sid} {cond}: {len(wins)} windows, {mdf['region'].nunique()} regions", flush=True)
    return mdf, wdf


def real_providers():
    import criticality_voxel_pipeline_v7 as pl

    def cache(sid, cond):
        stc, coords, times, region_map, bl = pl.load_subject_voxel_data(sid, cond)
        return stc, coords, region_map, bl

    def rest_chunk_len(sid):
        lens = []
        for c in ("task_geo", "task_word"):
            lens += np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
        return int(min(lens))

    def raw(sid, cond, blocks):
        if cond == "resting":
            r = pl.load_raw_resting(pl._find_cnt(pl.RESTING_FOLDER, sid))
            raws = [r]
        else:
            segs = ["geo1", "geo2", "geo3"] if cond == "task_geo" else ["word1", "word2", "word3"]
            cnt = pl._find_cnt(pl.TASK_FOLDER, sid)
            win = pl.get_task_windows(int(sid))
            raws = [pl.load_raw_task_segment(cnt, *win[s]) for s in segs]
        arrays = []
        for r in raws:
            r = pl.rename_channels(r)
            r.apply_proj()                       # average reference, as the inverse sees it
            arrays.append(r.get_data())
        ch, fs = r.ch_names, r.info["sfreq"]
        if cond == "resting":
            full = arrays[0]
            arrays, off = [], 0
            for L in blocks:
                arrays.append(full[:, off:off + L]); off += L
        for a, L in zip(arrays, blocks):
            if a.shape[1] != L:
                raise RuntimeError(f"raw block has {a.shape[1]} samples, cache has {L}; "
                                   f"cannot align sensor and source windows for sub {sid} {cond}")
        return arrays, ch, fs
    return {"cache": cache, "rest_chunk_len": rest_chunk_len, "raw": raw}


def run_extract(args):
    out = args.output
    parts = op.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    import criticality_voxel_pipeline_v7 as pl
    prov = real_providers()
    subs = args.subjects or pl.SUBJECT_IDS
    for sid in subs:
        for cond in ("resting", "task_geo", "task_word"):
            fm, fw = op.join(parts, f"m_{sid}_{cond}.csv"), op.join(parts, f"w_{sid}_{cond}.csv")
            if op.exists(fm) and op.exists(fw):
                print(f"  [skip] {sid} {cond}"); continue
            m, w = extract_condition(sid, cond, prov, args.split, args.n_jobs)
            m.to_csv(fm, index=False); w.to_csv(fw, index=False)
    mfiles = sorted(f for f in os.listdir(parts) if f.startswith("m_"))
    wfiles = sorted(f for f in os.listdir(parts) if f.startswith("w_"))
    pd.concat([pd.read_csv(op.join(parts, f), dtype={"subject": str}) for f in mfiles]).to_csv(
        op.join(out, "stage1_window_metrics.csv"), index=False)
    pd.concat([pd.read_csv(op.join(parts, f), dtype={"subject": str}) for f in wfiles]).to_csv(
        op.join(out, "stage1_windows.csv"), index=False)
    print(f"Wrote {out}/stage1_window_metrics.csv and stage1_windows.csv")


# ======================================================================
# Analysis
# ======================================================================

def aggregate_windows(mdf, wdf, region_set="all"):
    """Voxel-weighted mean over regions per window, merged with window features."""
    if region_set == "all":
        d = mdf
    elif region_set == "cortical":                      # the primary analysis set of the paper
        rn = mdf["region"].astype(str).str.replace("-", "_")
        d = mdf[rn.str.startswith("ctx_") | rn.isin(["label_1035", "label_2035"])]
    else:
        d = mdf[~mdf["region"].isin(NON_GM) & (mdf["n_voxels"] >= 3)]
    cols = [c for c in REGION_METRICS if c in d.columns]
    def wmean(g):
        out = {}
        for c in cols:
            v = g[c].values.astype(float); w = g["n_voxels"].values.astype(float)
            ok = np.isfinite(v)
            out[c] = np.average(v[ok], weights=w[ok]) if ok.any() else np.nan
        return pd.Series(out)
    agg = d.groupby(["subject", "condition", "window"]).apply(wmean).reset_index()
    return agg.merge(wdf, on=["subject", "condition", "window"], how="inner")


def _subject_arrays(df, y, x):
    d = df.dropna(subset=[y, x])
    subs = {}
    for s, g in d.groupby("subject"):
        subs[s] = {"y": g[y].values.astype(float), "x": g[x].values.astype(float),
                   "task": (g["condition"] != "resting").values,
                   "grp": g["condition"].values}
    return subs


def alpha_stats(subs):
    """All Q1 quantities from a dict of per-subject arrays."""
    gap, dx = [], []
    xs_t, ys_t = [], []                   # within-(subject,condition) deviations
    xs_a, ys_a, tk_a = [], [], []         # within-subject deviations for the adjusted model
    d_y, d_x = [], []
    for a in subs.values():
        t = a["task"]
        if t.all() or (~t).all():
            continue
        gy = a["y"][t].mean() - a["y"][~t].mean()
        gx = a["x"][t].mean() - a["x"][~t].mean()
        gap.append(gy); dx.append(gx); d_y.append(gy); d_x.append(gx)
        for c in np.unique(a["grp"]):
            m = a["grp"] == c
            if m.sum() >= 2:
                xs_t.append(a["x"][m] - a["x"][m].mean()); ys_t.append(a["y"][m] - a["y"][m].mean())
        xs_a.append(a["x"] - a["x"].mean()); ys_a.append(a["y"] - a["y"].mean())
        tk_a.append(t.astype(float) - t.mean())
    if len(gap) < 4 or not xs_t:
        return None
    X, Y = np.concatenate(xs_t), np.concatenate(ys_t)
    beta_w = float((X * Y).sum() / (X ** 2).sum())
    gap_m, dx_m = float(np.mean(gap)), float(np.mean(dx))
    pred = beta_w * dx_m
    Xa = np.c_[np.concatenate(tk_a), np.concatenate(xs_a)]
    Ya = np.concatenate(ys_a)
    coef = np.linalg.lstsq(Xa, Ya, rcond=None)[0]
    unadj = float(np.linalg.lstsq(Xa[:, :1], Ya, rcond=None)[0][0])
    rho = sp_stats.spearmanr(d_x, d_y).correlation if len(d_x) >= 4 else np.nan
    return {"gap": gap_m, "alpha_gap": dx_m, "beta_within": beta_w, "predicted": pred,
            "explained": pred / gap_m if abs(gap_m) > 1e-12 else np.nan,
            "task_coef_unadjusted": unadj, "task_coef_adjusted": float(coef[0]),
            "rho_subject": float(rho) if np.isfinite(rho) else np.nan,
            "n_subjects": len(gap)}


def bootstrap_alpha(subs, n_boot=2000, seed=0):
    base = alpha_stats(subs)
    if base is None:
        return None, {}
    ids = list(subs)
    rng = np.random.default_rng(seed)
    keys = ["gap", "beta_within", "predicted", "explained", "task_coef_adjusted", "rho_subject"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        st = alpha_stats({i: subs[ids[j]] for i, j in enumerate(pick)})
        if st is None:
            continue
        for k in keys:
            draws[k].append(st[k])
    ci = {k: tuple(np.nanpercentile(v, [2.5, 97.5])) if len(v) > 50 else (np.nan, np.nan)
          for k, v in draws.items()}
    # A ratio of two noisy quantities is meaningless when the denominator is
    # indistinguishable from zero: report "explained" only if the gap's
    # bootstrap interval excludes 0.
    lo, hi = ci["gap"]
    if not (np.isfinite(lo) and (lo > 0 or hi < 0)):
        base = dict(base, explained=np.nan)
        ci["explained"] = (np.nan, np.nan)
    return base, ci


def run_analyse(args):
    d = args.input
    mdf = pd.read_csv(op.join(d, "stage1_window_metrics.csv"), dtype={"subject": str})
    wdf = pd.read_csv(op.join(d, "stage1_windows.csv"), dtype={"subject": str})
    print(f"{wdf['subject'].nunique()} subjects, {len(wdf)} windows "
          f"({wdf.groupby('condition').size().to_dict()})")
    xcol = args.alpha
    rows = []
    for region_set in ("cortical", "all", "gm"):
        agg = aggregate_windows(mdf, wdf, region_set)
        for m in REGION_METRICS + SENSOR_METRICS:
            if m not in agg.columns:
                continue
            subs = _subject_arrays(agg, m, xcol)
            base, ci = bootstrap_alpha(subs, args.n_boot)
            if base is None:
                continue
            row = {"regions": region_set, "metric": m, **base}
            for k, (lo, hi) in ci.items():
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            rows.append(row)
    res = pd.DataFrame(rows)
    os.makedirs(d, exist_ok=True)
    res.to_csv(op.join(d, f"stage1_alpha_results_{xcol}.csv"), index=False)

    def fmt(v, lo, hi, nd=3):
        if not np.isfinite(v):
            return "n/a (no clear gap)"
        return f"{v:+.{nd}f} [{lo:+.{nd}f},{hi:+.{nd}f}]"
    for rs in ("cortical", "all", "gm"):
        sub = res[res["regions"] == rs]
        title = {"cortical": "CORTICAL REGIONS (primary analysis set, voxel-weighted)",
                 "all": "ALL REGIONS (voxel-weighted, original definition)",
                 "gm": "GREY MATTER ONLY (regions >= 3 voxels)"}[rs]
        print(f"\n=== {title}; alpha covariate = {xcol} ===")
        print(f"{'metric':22s} {'rest->task gap':>26s} {'predicted by alpha':>26s} "
              f"{'explained':>24s} {'rho(subj)':>22s}")
        for _, r in sub.iterrows():
            print(f"{r['metric']:22s} {fmt(r['gap'], r['gap_lo'], r['gap_hi']):>26s} "
                  f"{fmt(r['predicted'], r['predicted_lo'], r['predicted_hi']):>26s} "
                  f"{fmt(r['explained'], r['explained_lo'], r['explained_hi'], 2):>24s} "
                  f"{fmt(r['rho_subject'], r['rho_subject_lo'], r['rho_subject_hi'], 2):>22s}")
        a = sub.iloc[0] if len(sub) else None
        if a is not None:
            print(f"(alpha {xcol}: rest->task change {a['alpha_gap']:+.3f}; "
                  f"n subjects {int(a['n_subjects'])})")
    print("\nHow to read: 'explained' is the fraction of the gap that the within-condition alpha "
          "slope would produce over the observed alpha difference. Near 0 or with an interval "
          "spanning 0: alpha does not account for it. Near 1: alpha could account for all of it. "
          "The assumption that the within-condition slope extends across conditions is not testable here.")


# ======================================================================
# Self-test with synthetic data of known structure
# ======================================================================

def _synth_eeg(rng, n_ch, L, alpha_amp, fs=FS, env_H=None):
    from criticality_forward_simulation import generate_fgn
    F = np.fft.rfftfreq(L, 1 / fs); F[0] = F[1]
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal((n_ch, L)), axis=1) / F ** 0.9, n=L, axis=1)
    x = x / x.std() * 1.0
    t = np.arange(L) / fs
    if env_H is None:
        env = np.ones(L)
    else:
        env = np.exp(0.8 * generate_fgn(L, env_H, seed=int(rng.integers(1e6))))
    osc = np.sin(2 * np.pi * 10.0 * t[None, :] + rng.uniform(0, 6.28, (n_ch, 1)))
    return x + alpha_amp * env[None, :] * osc


def selftest():
    rng = np.random.default_rng(0)
    names = ["O1", "Oz", "O2", "Pz", "Cz", "Fz", "F3", "F4"]

    print("1. alpha features track alpha amplitude")
    for amp in (0.0, 0.5, 1.0, 2.0):
        f = alpha_features(_synth_eeg(rng, 8, 20000, amp), names)
        print(f"   amp {amp}: alpha_log_post {f['alpha_log_post']:.2f}  peak_db {f['alpha_peak_db_post']:+.1f}")

    print("2. envelope DFA recovers the envelope's long-range correlation (true H: 0.5 vs 0.9)")
    for H in (0.5, 0.9):
        v = [envelope_dfa(_synth_eeg(rng, 4, 47000, 1.5, env_H=H), names[:4])["env_dfa_alpha_post"]
             for _ in range(3)]
        print(f"   envelope H={H}: sensor alpha-envelope DFA {np.mean(v):.2f} (n=3)")

    print("3. windows")
    print("   rest chunks of a 120001-sample recording, task block 47001:", rest_chunks(120001, 47001))
    w = build_windows([47001, 47001, 47001], 3)
    print(f"   3 blocks x 3 splits -> {len(w)} windows; last window ends at {w[-1]['end']} "
          f"(expect {3 * 47001}); no window crosses a block: "
          f"{all(w[i]['block'] == (w[i]['start'] // 47001) == ((w[i]['end'] - 1) // 47001) for i in range(len(w)))}")

    print("4. alpha analysis recovers known structure")
    def synth_table(b_alpha, true_gap=0.20, n_sub=15, noise=0.05):
        rows = []
        for s in range(n_sub):
            for cond, nwin, cond_alpha in (("resting", 6, 1.0), ("task_geo", 9, 0.0), ("task_word", 9, 0.0)):
                a = cond_alpha + 0.4 * rng.standard_normal(nwin) + 0.2 * rng.standard_normal()
                y = true_gap * (cond != "resting") + b_alpha * a + noise * rng.standard_normal(nwin)
                for k in range(nwin):
                    rows.append({"subject": f"{s:03d}", "condition": cond, "y": y[k], "alpha": a[k]})
        return pd.DataFrame(rows)
    for b_alpha, label in ((0.0, "metric independent of alpha"), (-0.15, "alpha drives part of the gap")):
        tab = synth_table(b_alpha)
        base, ci = bootstrap_alpha(_subject_arrays(tab, "y", "alpha"), n_boot=400)
        truth_gap = 0.20 + b_alpha * (0.0 - 1.0)       # alpha falls by ~1 from rest to task
        truth_pred = b_alpha * (-1.0)
        print(f"   {label}: observed gap {base['gap']:+.3f} (true {truth_gap:+.3f}); "
              f"predicted by alpha {base['predicted']:+.3f} (true {truth_pred:+.3f}); "
              f"explained {base['explained']:+.2f} [{ci['explained'][0]:+.2f},{ci['explained'][1]:+.2f}] "
              f"(true {truth_pred / truth_gap:+.2f}); adjusted task coefficient "
              f"{base['task_coef_adjusted']:+.3f} (true +0.200)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--subjects", nargs="+", default=None)
    e.add_argument("--split", type=int, default=1, help="split each block into this many windows")
    e.add_argument("--n-jobs", type=int, default=4)
    e.add_argument("--output", default="stage1_results")
    a = sub.add_parser("analyse")
    a.add_argument("--input", default="stage1_results")
    a.add_argument("--alpha", default="alpha_log_post",
                   choices=["alpha_log_post", "alpha_log_all", "alpha_peak_db_post"])
    a.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    elif args.cmd == "analyse":
        run_analyse(args)
    else:
        selftest()
