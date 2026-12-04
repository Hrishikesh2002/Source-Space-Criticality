#!/usr/bin/env python
# coding: utf-8
"""
stage2_artifacts.py
===================

Are the rest-to-task differences in the criticality-related metrics
accompanied -- and possibly produced -- by artifacts that differ between
eyes-closed rest and the eyes-open task?

The pipeline analyses continuous blocks and applies no artifact rejection
or correction of its own; the manuscript states that data were filtered at
0.15-100 Hz and that trials exceeding +-100 uV at non-ocular sites were
excluded. Whether the .cnt files already reflect that is a property of the
data, not of the code, so it is measured here.

Per window (the same windows as stage 1) it computes, from the raw EEG
(average reference) and the auxiliary channels the pipeline drops:
  blink_rate_fp       blinks/min from Fp1/Fp2 (0.5-10 Hz, |amplitude| > 75 uV)
  frontal_slow_log    log10 power 0.5-4 Hz over frontal channels (ocular + drift)
  emg_log             log10 power 25-45 Hz over temporal channels (muscle)
  line_db             60 Hz peak above its neighbours (dB)
  drift_log           log10 power 0.15-0.5 Hz over all channels
  epoch_reject_frac   share of 1-s epochs with |deviation| > 100 uV at any
                      non-ocular channel (the manuscript's own criterion)
  aux_<name>_logrms   log10 RMS of each auxiliary channel (BP1-4, HL1-2)

Analysis: for every covariate, the rest-to-task change, and for each metric
the share of its rest-to-task gap that the covariate's within-condition
slope would produce (as in stage 1), singly and jointly with alpha.

Usage
-----
    python stage2_artifacts.py extract --output stage2_results
    python stage2_artifacts.py analyse --stage1 stage1_results --input stage2_results
    python stage2_artifacts.py selftest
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

import stage1_alpha_fieldstandard as s1

FS = 1000.0
FRONTAL = ["Fp1", "Fp2", "AF3", "AF4", "AF7", "AF8", "F7", "F8"]
OCULAR_SITES = FRONTAL + ["FT9", "FT10"]
TEMPORAL = ["T7", "T8", "FT7", "FT8", "TP7", "TP8", "TP9", "TP10"]
AUX = ["BP1", "BP2", "BP3", "BP4", "HL1", "HL2"]
KEY_METRICS = ["dfa_alpha", "hurst_H", "autocorr_decay", "mr_m", "dfa_alpha_continuous",
               "av_dur_mean", "cv", "eig_largest", "susceptibility", "spectral_beta",
               "env_dfa_alpha_post"]
JOINT = ["alpha_log_post", "blink_rate_fp", "frontal_slow_log", "emg_log", "epoch_reject_frac"]


def _idx(ch_names, names):
    return [ch_names.index(c) for c in names if c in ch_names]


def _band_psd(f, P, lo, hi):
    return P[..., (f >= lo) & (f <= hi)].mean(axis=-1)


def artifact_features(eeg, ch_names, aux=None, fs=FS, blink_uv=75.0, reject_uv=100.0):
    """Artifact descriptors of one window. eeg (n_ch, L) in volts."""
    L = eeg.shape[1]
    out = {}
    fp, fr, te = _idx(ch_names, ["Fp1", "Fp2"]), _idx(ch_names, FRONTAL), _idx(ch_names, TEMPORAL)
    non_oc = [i for i, c in enumerate(ch_names) if c not in OCULAR_SITES]

    # blinks: large, slow frontopolar deflections
    if fp:
        sos = sp_signal.butter(2, [0.5 / (fs / 2), 10.0 / (fs / 2)], btype="band", output="sos")
        x = sp_signal.sosfiltfilt(sos, eeg[fp].mean(axis=0)) * 1e6
        pk, _ = sp_signal.find_peaks(np.abs(x), height=blink_uv, distance=int(0.3 * fs))
        out["blink_rate_fp"] = float(len(pk) / (L / fs / 60.0))
    else:
        out["blink_rate_fp"] = np.nan

    # spectral descriptors
    nper = int(min(4 * fs, L))
    f, P = sp_signal.welch(eeg, fs=fs, nperseg=nper, axis=-1)
    out["frontal_slow_log"] = float(np.log10(_band_psd(f, P[fr], 0.5, 4.0).mean())) if fr else np.nan
    out["emg_log"] = float(np.log10(_band_psd(f, P[te], 25.0, 45.0).mean())) if te else np.nan
    Pm = P.mean(axis=0)
    pk60 = Pm[np.abs(f - 60) <= 1].max()
    nb = np.median(Pm[((f >= 55) & (f <= 57)) | ((f >= 63) & (f <= 65))])
    out["line_db"] = float(10 * np.log10(pk60 / nb))
    nper_slow = int(min(10 * fs, L))
    fs_, Ps = sp_signal.welch(eeg, fs=fs, nperseg=nper_slow, axis=-1)
    out["drift_log"] = float(np.log10(_band_psd(fs_, Ps, 0.15, 0.5).mean()))

    # the manuscript's rejection criterion applied to continuous data
    n_ep = L // int(fs)
    E = eeg[non_oc, :n_ep * int(fs)].reshape(len(non_oc), n_ep, int(fs))
    dev = np.abs(E - E.mean(axis=2, keepdims=True)).max(axis=2)       # (ch, epochs)
    out["epoch_reject_frac"] = float((dev.max(axis=0) > reject_uv * 1e-6).mean())

    for name, sig in (aux or {}).items():
        out[f"aux_{name}_logrms"] = float(np.log10(np.std(sig) + 1e-30))
    return out


# ----------------------------------------------------------------------
# Extraction on the real recordings
# ----------------------------------------------------------------------

def real_loader():
    import criticality_voxel_pipeline_v7 as pl

    def rest_chunk_len(sid):
        lens = []
        for c in ("task_geo", "task_word"):
            lens += np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
        return int(min(lens))

    def blocks_for(sid, cond):
        if cond == "resting":
            return None
        return np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{cond}_block_lengths.npy")).astype(int).tolist()

    def raw_blocks(sid, cond, blocks):
        if cond == "resting":
            raws = [pl.load_raw_resting(pl._find_cnt(pl.RESTING_FOLDER, sid))]
        else:
            segs = ["geo1", "geo2", "geo3"] if cond == "task_geo" else ["word1", "word2", "word3"]
            cnt, win = pl._find_cnt(pl.TASK_FOLDER, sid), pl.get_task_windows(int(sid))
            raws = [pl.load_raw_task_segment(cnt, *win[s]) for s in segs]
        eeg, aux = [], []
        for r in raws:
            a = {n: r.get_data(picks=[n])[0] for n in AUX if n in r.ch_names}   # before they are dropped
            r = pl.rename_channels(r)
            r.apply_proj()
            eeg.append(r.get_data()); aux.append(a)
        ch, fs = r.ch_names, r.info["sfreq"]
        if cond == "resting":
            full, afull = eeg[0], aux[0]
            eeg, aux, off = [], [], 0
            for L in blocks:
                eeg.append(full[:, off:off + L]); aux.append({k: v[off:off + L] for k, v in afull.items()}); off += L
        return eeg, aux, ch, fs
    return rest_chunk_len, blocks_for, raw_blocks


def extract_condition(sid, cond, loader, n_split=1):
    rest_chunk_len, blocks_for, raw_blocks = loader
    if cond == "resting":
        total = 120001
        blocks = s1.rest_chunks(total, rest_chunk_len(sid))
    else:
        blocks = blocks_for(sid, cond)
    wins = s1.build_windows(blocks, n_split)
    eeg, aux, ch, fs = raw_blocks(sid, cond, blocks)
    rows = []
    for w in wins:
        b0 = sum(blocks[:w["block"]])
        sl = slice(w["start"] - b0, w["end"] - b0)
        a = {k: v[sl] for k, v in aux[w["block"]].items()}
        rows.append({"subject": sid, "condition": cond, "window": w["window"],
                     **artifact_features(eeg[w["block"]][:, sl], ch, a, fs)})
    return pd.DataFrame(rows)


def run_extract(args):
    import criticality_voxel_pipeline_v7 as pl
    os.makedirs(args.output, exist_ok=True)
    loader = real_loader()
    parts = []
    for sid in (args.subjects or pl.SUBJECT_IDS):
        for cond in ("resting", "task_geo", "task_word"):
            parts.append(extract_condition(sid, cond, loader, args.split))
            print(f"  {sid} {cond}: {len(parts[-1])} windows", flush=True)
    df = pd.concat(parts)
    df.to_csv(op.join(args.output, "stage2_artifact_features.csv"), index=False)
    print(f"Wrote {args.output}/stage2_artifact_features.csv")


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

def _subjects_multi(df, y, xs):
    d = df.dropna(subset=[y] + xs)
    out = {}
    for s, g in d.groupby("subject"):
        out[s] = {"y": g[y].values.astype(float), "X": g[xs].values.astype(float),
                  "task": (g["condition"] != "resting").values, "grp": g["condition"].values}
    return out


def joint_stats(subs):
    """Within-(subject,condition) multiple regression of y on k covariates;
    predicted gap = beta . (mean rest-to-task covariate change)."""
    gaps, dX, Xs, Ys = [], [], [], []
    for a in subs.values():
        t = a["task"]
        if t.all() or (~t).all():
            continue
        gaps.append(a["y"][t].mean() - a["y"][~t].mean())
        dX.append(a["X"][t].mean(axis=0) - a["X"][~t].mean(axis=0))
        for c in np.unique(a["grp"]):
            m = a["grp"] == c
            if m.sum() >= 2:
                Xs.append(a["X"][m] - a["X"][m].mean(axis=0)); Ys.append(a["y"][m] - a["y"][m].mean())
    if len(gaps) < 4 or not Xs:
        return None
    X, Y = np.vstack(Xs), np.concatenate(Ys)
    sd = X.std(axis=0); sd[sd == 0] = 1.0
    beta = np.linalg.lstsq(X / sd, Y, rcond=None)[0] / sd
    gap, dx = float(np.mean(gaps)), np.mean(dX, axis=0)
    pred = float(beta @ dx)
    r2 = 1 - ((Y - X @ beta) ** 2).sum() / (Y ** 2).sum()
    return {"gap": gap, "predicted": pred, "explained": pred / gap if abs(gap) > 1e-12 else np.nan,
            "within_r2": float(r2)}


def bootstrap_joint(subs, n_boot=1000, seed=0):
    base = joint_stats(subs)
    if base is None:
        return None, (np.nan, np.nan)
    ids = list(subs); rng = np.random.default_rng(seed); ex, gp = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        st = joint_stats({i: subs[ids[j]] for i, j in enumerate(pick)})
        if st:
            ex.append(st["explained"]); gp.append(st["gap"])
    lo, hi = np.nanpercentile(gp, [2.5, 97.5])
    ci = tuple(np.nanpercentile(ex, [2.5, 97.5])) if (lo > 0 or hi < 0) else (np.nan, np.nan)
    if not (lo > 0 or hi < 0):
        base = dict(base, explained=np.nan)
    return base, ci


def run_analyse(args):
    mdf = pd.read_csv(op.join(args.stage1, "stage1_window_metrics.csv"), dtype={"subject": str})
    wdf = pd.read_csv(op.join(args.stage1, "stage1_windows.csv"), dtype={"subject": str})
    art = pd.read_csv(op.join(args.input, "stage2_artifact_features.csv"), dtype={"subject": str})
    keys = ["subject", "condition", "window"]
    covs = [c for c in art.columns if c not in keys]
    print(f"{art['subject'].nunique()} subjects, {len(art)} windows; covariates: {len(covs)}")

    base = wdf.merge(art, on=keys)
    print("\n=== rest -> task change of each covariate (subject means, 95% bootstrap CI) ===")
    rng = np.random.default_rng(0); rows = []
    for c in ["alpha_log_post"] + covs:
        per = base.groupby(["subject", "condition"])[c].mean().unstack()
        d = (per[["task_geo", "task_word"]].mean(axis=1) - per["resting"]).dropna().values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        p = sp_stats.wilcoxon(d).pvalue if len(d) > 5 else np.nan
        rows.append((c, per["resting"].mean(), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p))
        print(f"  {c:26s} rest {per['resting'].mean():9.3f}   change {d.mean():+9.3f} "
              f"[{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]   Wilcoxon p={p:.4f}")
    pd.DataFrame(rows, columns=["covariate", "rest_mean", "change", "lo", "hi", "p"]).to_csv(
        op.join(args.input, "stage2_covariate_changes.csv"), index=False)

    out_rows = []
    singles = ["alpha_log_post", "blink_rate_fp", "frontal_slow_log", "emg_log", "epoch_reject_frac"]
    for region_set in ("gm", "all"):
        agg = s1.aggregate_windows(mdf, wdf, region_set).merge(art, on=keys)
        print(f"\n=== {'GREY MATTER ONLY' if region_set == 'gm' else 'ALL REGIONS'}: share of the "
              f"rest->task gap each covariate's within-condition slope would produce ===")
        print(f"{'metric':22s} {'gap':>10s} " + " ".join(f"{c[:12]:>12s}" for c in singles) +
              f" {'JOINT [95% CI]':>26s} {'within R2':>10s}")
        for m in KEY_METRICS:
            if m not in agg.columns:
                continue
            line, rec = [], {"regions": region_set, "metric": m}
            gap = np.nan
            for c in singles:
                st = s1.alpha_stats(s1._subject_arrays(agg, m, c))
                if st is None:
                    line.append(f"{'n/a':>12s}"); continue
                gap = st["gap"]
                v = st["explained"]
                # report only when the gap is clear (checked via the joint bootstrap below)
                rec[f"explained_{c}"] = v
                line.append(f"{v:+12.2f}")
            subs = _subjects_multi(agg, m, JOINT)
            jb, jci = bootstrap_joint(subs, args.n_boot)
            if jb is None:
                continue
            gap_txt = f"{jb['gap']:+10.3g}"
            jtxt = (f"{jb['explained']:+.2f} [{jci[0]:+.2f},{jci[1]:+.2f}]"
                    if np.isfinite(jb["explained"]) else "n/a (no clear gap)")
            if not np.isfinite(jb["explained"]):
                line = [f"{'--':>12s}"] * len(singles)
            print(f"{m:22s} {gap_txt} " + " ".join(line) + f" {jtxt:>26s} {jb['within_r2']:10.2f}")
            rec.update(gap=jb["gap"], joint_explained=jb["explained"], joint_lo=jci[0], joint_hi=jci[1],
                       within_r2=jb["within_r2"])
            out_rows.append(rec)
    pd.DataFrame(out_rows).to_csv(op.join(args.input, "stage2_explained.csv"), index=False)
    print("\nNegative: the covariate's within-condition relation predicts a change OPPOSITE to the "
          "observed one. 0: no contribution. 1: could account for all of it. The joint model uses "
          "all five covariates at once, so correlated covariates are not double counted.")


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(0)
    names = ["Fp1", "Fp2", "AF3", "F7", "Fz", "Cz", "Pz", "O1", "Oz", "T7", "T8", "TP7"]
    n, L = len(names), 30000
    F = np.fft.rfftfreq(L, 1 / FS); F[0] = F[1]
    base = np.fft.irfft(np.fft.rfft(rng.standard_normal((n, L)), axis=1) / F ** 0.8, n=L, axis=1)
    base = base / base.std() * 8e-6

    print("1. blink detector: planted blinks of 150 uV at Fp1/Fp2 (rate per minute)")
    for rate in (0, 6, 15):
        x = base.copy(); t = np.arange(L)
        k = int(rate * L / FS / 60)
        for pos in rng.choice(np.arange(1000, L - 1000, 600), k, replace=False) if k else []:
            blink = 150e-6 * np.exp(-0.5 * ((t - pos) / 80.0) ** 2)
            x[0] += blink; x[1] += blink; x[2] += 0.4 * blink
        f = artifact_features(x - x.mean(axis=0, keepdims=True), names)
        print(f"   planted {rate:2d}/min -> detected {f['blink_rate_fp']:5.1f}/min;  "
              f"frontal slow {f['frontal_slow_log']:.2f};  epochs over 100 uV {f['epoch_reject_frac']:.2f}")

    print("2. line noise, muscle and drift register in their own descriptors")
    t = np.arange(L) / FS
    for label, add in (("clean", 0), ("60 Hz line 20 uV", 1), ("30 Hz temporal EMG", 2), ("slow drift", 3)):
        x = base.copy()
        if add == 1: x += 20e-6 * np.sin(2 * np.pi * 60 * t)
        if add == 2: x[[9, 10, 11]] += 15e-6 * rng.standard_normal((3, L)) * np.sin(2 * np.pi * 0.2 * t) ** 2 \
            + 12e-6 * np.sin(2 * np.pi * 33 * t)
        if add == 3: x += 40e-6 * np.sin(2 * np.pi * 0.3 * t)
        f = artifact_features(x, names)
        print(f"   {label:20s} line {f['line_db']:5.1f} dB   emg {f['emg_log']:.2f}   drift {f['drift_log']:.2f}")

    print("3. joint model: the metric depends on blinks only; alpha merely co-varies with condition")
    rows = []
    for s in range(15):
        for cond, nwin, blink_mu, alpha_mu in (("resting", 6, 0.0, 1.0), ("task_geo", 9, 1.0, 0.0), ("task_word", 9, 1.0, 0.0)):
            blink = blink_mu + 0.5 * rng.standard_normal(nwin) + 0.2 * rng.standard_normal()
            alpha = alpha_mu + 0.5 * rng.standard_normal(nwin)
            y = 0.30 * blink + 0.05 * rng.standard_normal(nwin)
            for k in range(nwin):
                rows.append({"subject": f"{s:03d}", "condition": cond, "y": y[k], "alpha_log_post": alpha[k],
                             "blink_rate_fp": blink[k], "frontal_slow_log": rng.standard_normal(),
                             "emg_log": rng.standard_normal(), "epoch_reject_frac": rng.standard_normal()})
    tab = pd.DataFrame(rows)
    jb, ci = bootstrap_joint(_subjects_multi(tab, "y", JOINT), n_boot=300)
    sa = s1.alpha_stats(s1._subject_arrays(tab, "y", "alpha_log_post"))
    print(f"   true gap +0.300, true explained by blinks 1.00;  joint: gap {jb['gap']:+.3f}, explained "
          f"{jb['explained']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}], within R2 {jb['within_r2']:.2f}")
    print(f"   alpha alone (irrelevant to the metric by construction): explained {sa['explained']:+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--subjects", nargs="+", default=None)
    e.add_argument("--split", type=int, default=1)
    e.add_argument("--output", default="stage2_results")
    a = sub.add_parser("analyse")
    a.add_argument("--stage1", default="stage1_results")
    a.add_argument("--input", default="stage2_results")
    a.add_argument("--n-boot", type=int, default=1000)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"extract": run_extract, "analyse": run_analyse}.get(args.cmd, lambda a: selftest())(args)
