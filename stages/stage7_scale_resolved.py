#!/usr/bin/env python
# coding: utf-8
"""
stage7_scale_resolved.py
========================

Where in time-scale does the rest-to-task increase in persistence live, and is
there a signature of the 3-s stimulus cycle in it?

The task presents an item for 2 s and rests for 1 s (a 3-s cycle in both task
conditions). Two accounts of a higher DFA exponent make different predictions
about WHERE on the time-scale axis the increase sits:

  * a stimulus-locked periodic drive adds structure at scales comparable to or
    longer than the cycle (about 1.5 s and above), and concentrates power at
    1/3 Hz and its harmonics;
  * an internal change in persistence (slower intrinsic dynamics, a longer
    correlation time, a more scale-free process) shifts the fluctuation function
    at scales well below the cycle (tens to hundreds of milliseconds) as well.

For the whole cortex and the six bilateral lobes this script computes, per
participant and condition, with the same population signal A(t) and the same
block-aware handling as the main analysis (rest as task-length blocks):

  1. the pooled fluctuation function F(s) on 40 log-spaced scales
     (10 ms to 25% of a 47-s block);
  2. its log-log slope in four bands: 10-100 ms, 0.1-1 s, 1-3 s, 3-11.75 s;
  3. a periodic-drive index: spectral power at 1/3, 2/3 and 1 Hz relative to the
     neighbouring frequencies;
  4. DFA after the 1/3-Hz harmonics (up to 10, +-0.04 Hz) are removed from A(t),
     applied identically to rest and task, and the share of the rest-to-task DFA
     gap that survives.

Decision rule (fixed before the run)
  * The increase is present in the sub-cycle bands (10 ms - 1 s) with a
    magnitude comparable to the long bands, AND the notched-DFA gap retains most
    of the original gap: the periodic stimulus cycle is not what drives the
    increase.
  * The increase is confined to bands of 1 s and above, the periodic-drive index
    rises in task, and the notched gap collapses: a stimulus-locked component
    accounts for much of it.

If lobar_metrics_long.csv from stage 5 is available, the crackling-noise scaling
relation (distance to criticality, Friedman et al. 2012) is also tested.

Usage
-----
    python stage7_scale_resolved.py extract --n-jobs 8
    python stage7_scale_resolved.py analyse
    python stage7_scale_resolved.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
import stage5_lobar as s5
import block_aware_metrics as bam

FS = 1000.0
BANDS = {"10-100 ms": (10, 100), "0.1-1 s": (100, 1000), "1-3 s": (1000, 3000), "3-11.75 s": (3000, 11750)}
F0 = 1.0 / 3.0
GROUPS = [s5.GLOBAL, "frontal", "parietal", "temporal", "occipital", "cingulate", "insula"]


# ======================================================================
# Core computations
# ======================================================================

def log_scales(block_len, n=40, min_sc=10, frac=0.25):
    top = int(frac * block_len)
    return np.unique(np.round(np.logspace(np.log10(min_sc), np.log10(top), n)).astype(int))


def fluctuation_function(active_t, block_lengths, scales):
    """Block-aware pooled fluctuation function; identical arithmetic to
    block_aware_metrics.dfa_ba, returned at every scale instead of as a slope."""
    blocks = [np.asarray(active_t[s:e], float) for s, e in bam.block_slices(block_lengths)
              if e - s >= bam.MIN_BLOCK_SAMPLES]
    out = np.full(len(scales), np.nan)
    for k, sc in enumerate(scales):
        x = np.arange(sc, dtype=float); xc = x - x.mean(); Sxx = xc @ xc
        rms_sum, n_tot = 0.0, 0
        for seg in blocks:
            n_seg = len(seg) // sc
            if n_seg < 2:
                continue
            y = np.cumsum(seg - seg.mean())[: n_seg * sc].reshape(n_seg, sc)
            ym = y.mean(axis=1); yc = y - ym[:, None]
            b = (yc @ xc) / Sxx; a = ym - b * x.mean()
            rms_sum += np.sqrt(np.mean((y - (a[:, None] + b[:, None] * x[None, :])) ** 2, axis=1)).sum()
            n_tot += n_seg
        if n_tot >= 2 and rms_sum > 0:
            out[k] = rms_sum / n_tot
    return out


def band_slope(scales, F, lo, hi):
    sel = (scales >= lo) & (scales <= hi) & np.isfinite(F) & (F > 0)
    if sel.sum() < 4:
        return np.nan
    return float(np.polyfit(np.log10(scales[sel]), np.log10(F[sel]), 1)[0])


def periodic_index(active_t, block_lengths, fs=FS, n_harm=3, f0=F0):
    """Mean log10 ratio of power at the first harmonics of f0 to the median power
    of neighbouring frequencies (0.06-0.30 Hz either side), averaged over blocks."""
    P, freqs = None, None
    for s, e in bam.block_slices(block_lengths):
        x = np.asarray(active_t[s:e], float); x = x - x.mean()
        if len(x) < bam.MIN_BLOCK_SAMPLES:
            continue
        w = np.hanning(len(x)); sp = np.abs(np.fft.rfft(x * w)) ** 2
        fr = np.fft.rfftfreq(len(x), 1 / fs)
        if P is None:
            P, freqs, n = sp.copy(), fr, 1
        elif len(sp) == len(P):
            P += sp; n += 1
    if P is None:
        return np.nan
    vals = []
    for h in range(1, n_harm + 1):
        fh = h * f0
        k = np.argmin(np.abs(freqs - fh))
        nb = ((np.abs(freqs - fh) > 0.06) & (np.abs(freqs - fh) <= 0.30))
        base = np.median(P[nb])
        vals.append(np.log10(P[k] / base) if base > 0 and P[k] > 0 else np.nan)
    return float(np.nanmean(vals))


def notch_harmonics(active_t, block_lengths, fs=FS, f0=F0, n_harm=10, half_width=0.04):
    out = np.asarray(active_t, float).copy()
    for s, e in bam.block_slices(block_lengths):
        x = out[s:e]; X = np.fft.rfft(x - x.mean()); fr = np.fft.rfftfreq(len(x), 1 / fs)
        for h in range(1, n_harm + 1):
            X[np.abs(fr - h * f0) <= half_width] = 0
        out[s:e] = np.fft.irfft(X, n=len(x)) + x.mean()
    return out


def summarise_signal(active_t, block_lengths, scales):
    F = fluctuation_function(active_t, block_lengths, scales)
    notched = notch_harmonics(active_t, block_lengths)
    return {"F": F, "pdi": periodic_index(active_t, block_lengths),
            "dfa_std": bam.dfa_ba(active_t, block_lengths), "dfa_notched": bam.dfa_ba(notched, block_lengths)}


# ======================================================================
# Extraction on real data
# ======================================================================

def extract(args):
    import criticality_voxel_pipeline_v7 as pl
    os.makedirs(args.output, exist_ok=True)
    frows, srows = [], []
    for sid in (args.subjects or pl.SUBJECT_IDS):
        lens = []
        for c in ("task_geo", "task_word"):
            lens += np.load(op.join(pl.SL_OUTPUT_DIR, f"sub_{sid}_{c}_block_lengths.npy")).tolist()
        L = int(min(lens)); scales = log_scales(L)
        for cond in ("resting", "task_geo", "task_word"):
            stc, coords, times, rmap, bl = pl.load_subject_voxel_data(sid, cond)
            groups, data, blocks = s5.analyse_condition_groups(stc, coords, rmap, cond, L)
            blocks = blocks or list(bl)
            for name, info in groups.items():
                if name not in GROUPS:
                    continue
                _, active_t = pl.binarise_voxels(np.ascontiguousarray(data[info["voxel_indices"], :]), k=pl.THRESHOLD_K)
                r = summarise_signal(active_t, blocks, scales)
                srows.append({"subject": sid, "condition": cond, "region": name, "pdi": r["pdi"],
                              "dfa_std": r["dfa_std"], "dfa_notched": r["dfa_notched"]})
                frows += [{"subject": sid, "condition": cond, "region": name, "scale_ms": int(s), "F": float(f)}
                          for s, f in zip(scales, r["F"])]
            print(f"  {sid} {cond}", flush=True)
    pd.DataFrame(frows).to_csv(op.join(args.output, "fluctuation_long.csv"), index=False)
    pd.DataFrame(srows).to_csv(op.join(args.output, "signal_summary.csv"), index=False)
    print(f"Wrote {args.output}/fluctuation_long.csv and signal_summary.csv")


# ======================================================================
# Analysis
# ======================================================================

def band_table(fl):
    rows = []
    for (sid, cond, reg), g in fl.groupby(["subject", "condition", "region"]):
        g = g.sort_values("scale_ms")
        for band, (lo, hi) in BANDS.items():
            rows.append({"subject": sid, "condition": cond, "region": reg, "band": band,
                         "slope": band_slope(g.scale_ms.values, g.F.values, lo, hi)})
    return pd.DataFrame(rows)


def paired_rows(df, value, keys):
    """Rest vs Geo / Rest vs Word paired statistics for `value`, per key combination."""
    rows = []
    for key, g in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        for ca, cb, label in s5.PAIRS[:2]:
            a = g[g.condition == ca].set_index("subject")[value]; b = g[g.condition == cb].set_index("subject")[value]
            sh = a.index.intersection(b.index)
            a, b = a.loc[sh].values.astype(float), b.loc[sh].values.astype(float)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 5:
                continue
            r = s5._paired(a[ok], b[ok], 1000); r.update(dict(zip(keys, key)), pair=label)
            rows.append(r)
    return pd.DataFrame(rows)


def analyse(args):
    fl = pd.read_csv(op.join(args.input, "fluctuation_long.csv"), dtype={"subject": str})
    sm = pd.read_csv(op.join(args.input, "signal_summary.csv"), dtype={"subject": str})
    bt = band_table(fl)
    bs = paired_rows(bt, "slope", ["region", "band"])
    bs["q"] = np.nan
    for _, idx in bs.groupby(["region", "pair"]).groups.items():
        bs.loc[idx, "q"] = s5._bh(bs.loc[idx, "p"].values)
    bs.to_csv(op.join(args.input, "band_slope_stats.csv"), index=False)
    print("=== Whole cortex: log-log slope of the fluctuation function by time-scale band "
          "(rest -> task; Hedges' g, q across the 4 bands) ===")
    print(f"{'band':12s} {'rest slope':>10s} {'Rest vs Geo: change':>22s} {'g [CI]':>22s} {'q':>7s}   "
          f"{'Rest vs Word: change':>22s} {'g [CI]':>22s} {'q':>7s}")
    for band in BANDS:
        parts = []
        for label in ("Rest vs Geo", "Rest vs Word"):
            r = bs[(bs.region == s5.GLOBAL) & (bs.band == band) & (bs.pair == label)]
            r = r.iloc[0] if len(r) else None
            parts.append(("n/a",) * 3 if r is None else
                         (f"{r.delta:+.3f}", f"{r.g:+.2f} [{r.g_lo:+.2f},{r.g_hi:+.2f}]", f"{r.q:.4f}"))
        rest = bt[(bt.region == s5.GLOBAL) & (bt.band == band) & (bt.condition == "resting")].slope.mean()
        print(f"{band:12s} {rest:10.3f} {parts[0][0]:>22s} {parts[0][1]:>22s} {parts[0][2]:>7s}   "
              f"{parts[1][0]:>22s} {parts[1][1]:>22s} {parts[1][2]:>7s}")
    print("\n=== Bands by bilateral lobe: Rest vs Word change in slope (q < 0.05 marked *) ===")
    piv = bs[(bs.pair == "Rest vs Word")].assign(
        cell=lambda d: d.delta.map("{:+.3f}".format) + np.where(d.q < 0.05, "*", " ")).pivot(
        index="region", columns="band", values="cell")
    print(piv[[b for b in BANDS if b in piv.columns]].to_string())

    ps = paired_rows(sm.melt(id_vars=["subject", "condition", "region"], value_vars=["pdi", "dfa_std", "dfa_notched"],
                             var_name="measure", value_name="value"), "value", ["region", "measure"])
    ps.to_csv(op.join(args.input, "periodic_and_notched_stats.csv"), index=False)
    print("\n=== Periodic-drive signature and notched DFA, whole cortex ===")
    for label in ("Rest vs Geo", "Rest vs Word"):
        d = ps[(ps.region == s5.GLOBAL) & (ps.pair == label)].set_index("measure")
        if {"pdi", "dfa_std", "dfa_notched"} <= set(d.index):
            ret = d.loc["dfa_notched", "delta"] / d.loc["dfa_std", "delta"]
            print(f"{label}: periodic index rest {d.loc['pdi', 'mean_a']:+.2f} -> task {d.loc['pdi', 'mean_b']:+.2f} "
                  f"(g {d.loc['pdi', 'g']:+.2f}, p {d.loc['pdi', 'p']:.4f});  DFA gap {d.loc['dfa_std', 'delta']:+.3f} -> "
                  f"{d.loc['dfa_notched', 'delta']:+.3f} after notching ({100 * ret:.0f}% retained; "
                  f"g {d.loc['dfa_notched', 'g']:+.2f} [{d.loc['dfa_notched', 'g_lo']:+.2f},{d.loc['dfa_notched', 'g_hi']:+.2f}])")
    forest_curves(fl, op.join(args.input, "fluctuation_curves.png"))

    lob = op.join(args.lobar, "lobar_metrics_long.csv")
    if op.exists(lob):
        ld = pd.read_csv(lob, dtype={"subject": str})
        cols = [c for c in ("av_scaling_dev", "av_scaling_gamma", "av_scaling_pred") if c in ld.columns]
        if cols:
            print("\n=== Crackling-noise scaling relation (distance to criticality; smaller deviation = closer), cortex ===")
            for c in cols:
                r = paired_rows(ld[ld.region.isin([s5.GLOBAL, "frontal", "parietal", "temporal", "occipital"])],
                                c, ["region"])
                r = r[r.region == s5.GLOBAL]
                for _, x in r.iterrows():
                    print(f"{c:18s} {x.pair}: rest {x.mean_a:.3f} -> {x.mean_b:.3f} (delta {x.delta:+.3f}, "
                          f"g {x.g:+.2f} [{x.g_lo:+.2f},{x.g_hi:+.2f}], p {x.p:.3f})")
    print("\nReading: an increase in the sub-cycle bands (10 ms - 1 s) of similar size to the long bands, with the "
          "notched-DFA gap largely retained, argues against the 3-s stimulus cycle as the driver. An increase confined "
          "to 1 s and above, with a higher periodic index in task and a collapsed notched gap, points to a "
          "stimulus-locked component. Neither outcome identifies criticality as such.")


def forest_curves(fl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = fl[fl.region == s5.GLOBAL]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for cond, col in (("resting", "k"), ("task_geo", "C0"), ("task_word", "C3")):
        t = g[g.condition == cond].pivot(index="scale_ms", columns="subject", values="F")
        comp = t.div(np.sqrt(t.index.values), axis=0)                       # F / s^0.5: flat for uncorrelated noise
        m, se = comp.mean(axis=1), comp.sem(axis=1)
        ax[0].plot(t.index, m, color=col, label=cond); ax[0].fill_between(t.index, m - se, m + se, color=col, alpha=0.15)
        lg = np.log10(t.mean(axis=1)); ls = np.log10(t.index.values.astype(float))
        loc = np.gradient(lg.values, ls)
        ax[1].plot(t.index, loc, color=col, label=cond)
    for a in ax:
        a.set_xscale("log"); a.axvline(2000, color="grey", ls=":", lw=1); a.axvline(3000, color="grey", ls="--", lw=1)
        a.set_xlabel("scale (ms); dotted = 2 s item, dashed = 3 s cycle")
    ax[0].set_yscale("log"); ax[0].set_ylabel("F(s) / s^0.5 (flat = uncorrelated)"); ax[0].legend()
    ax[1].set_ylabel("local log-log slope of F(s)"); ax[0].set_title("Fluctuation function, whole cortex")
    ax[1].set_title("Local slope")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ======================================================================
# Self-test: does the band analysis separate the three accounts?
# ======================================================================

def _noise(rng, L, kind, fs=FS):
    w = rng.standard_normal(L)
    if kind == "ar":            # fast intrinsic persistence
        return w
    f = np.fft.rfftfreq(L, 1 / fs); f[0] = f[1]
    return np.fft.irfft(np.fft.rfft(w) / f ** 0.35, n=L)


def selftest():
    rng = np.random.default_rng(3)
    L, nb = 47001, 3
    blocks = [L] * nb; scales = log_scales(L)
    t = np.arange(L) / FS
    square = ((t % 3.0) < 2.0).astype(float)

    def ar1(tau_ms):
        phi = np.exp(-1.0 / tau_ms); x = np.zeros(L); w = rng.standard_normal(L)
        for i in range(1, L):
            x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * w[i]
        return x

    def make(kind):
        segs = []
        for _ in range(nb):
            if kind == "rest":        base = ar1(5)
            elif kind == "intrinsic": base = ar1(40)                         # same variance, longer correlation time
            elif kind == "drive":     base = ar1(5) + 0.9 * (square - square.mean()) / square.std()
            elif kind == "scalefree": base = _noise(rng, L, "pink")
            segs.append(base / base.std())
        return np.concatenate(segs)
    print("1. fluctuation function reproduces dfa_ba")
    x = make("scalefree")
    F = fluctuation_function(x, blocks, bam._dfa_scales_for_block(L, bam.DFA_N_SCALES, bam.DFA_MAX_SCALE_FRAC, bam.DFA_MIN_SCALE))
    sc = bam._dfa_scales_for_block(L, bam.DFA_N_SCALES, bam.DFA_MAX_SCALE_FRAC, bam.DFA_MIN_SCALE)
    slope = np.polyfit(np.log10(sc), np.log10(F), 1)[0]
    print(f"   slope from F(s): {slope:.6f}   dfa_ba: {bam.dfa_ba(x, blocks):.6f}")

    print("2. which bands move, and what do the periodic index and notched DFA do? (rest-like noise as reference)")
    ref = summarise_signal(make("rest"), blocks, scales)
    print(f"   {'scenario':34s} " + " ".join(f"{b:>10s}" for b in BANDS) + f" {'PDI':>6s} {'DFA':>6s} {'notched':>8s} {'retained':>9s}")
    base = {b: band_slope(scales, ref["F"], *BANDS[b]) for b in BANDS}
    print(f"   {'rest (reference)':34s} " + " ".join(f"{base[b]:10.2f}" for b in BANDS) +
          f" {ref['pdi']:6.2f} {ref['dfa_std']:6.2f} {ref['dfa_notched']:8.2f}")
    for label, kind in (("A: intrinsic, 40 ms correlation time", "intrinsic"), ("B: 3-s periodic stimulus drive", "drive"),
                        ("C: scale-free (1/f^0.7) fluctuations", "scalefree")):
        r = summarise_signal(make(kind), blocks, scales)
        d = {b: band_slope(scales, r["F"], *BANDS[b]) - base[b] for b in BANDS}
        ret = (r["dfa_notched"] - ref["dfa_notched"]) / (r["dfa_std"] - ref["dfa_std"]) if abs(r["dfa_std"] - ref["dfa_std"]) > 1e-9 else np.nan
        print(f"   {label:34s} " + " ".join(f"{d[b]:+10.2f}" for b in BANDS) +
              f" {r['pdi']:6.2f} {r['dfa_std']:6.2f} {r['dfa_notched']:8.2f} {100 * ret:8.0f}%")
    print("   (entries under the bands are the change in slope versus the rest-like reference)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--subjects", nargs="+", default=None)
    e.add_argument("--n-jobs", type=int, default=1)
    e.add_argument("--output", default="stage7_scale_results")
    a = sub.add_parser("analyse")
    a.add_argument("--input", default="stage7_scale_results")
    a.add_argument("--lobar", default="stage5_lobar_results")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"extract": extract, "analyse": analyse}.get(args.cmd, lambda a: selftest())(args)
