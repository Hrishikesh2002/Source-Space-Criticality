#!/usr/bin/env python
# coding: utf-8
"""
stage20_bandpower.py
====================

Does alpha power, or muscle (high-frequency) power, explain the persistence effects?

1. `extract`  per recording (subject, session, state) and scope (first2 = first 94 s; all = all complete 47-s blocks),
              the log10 power of six bands from the scalp EEG, with the SAME preprocessing as the persistence analysis
              (stage14's load_preprocessed: common electrode set, 0.1-100 Hz, 1000 Hz, average reference):
                  delta 1-4, theta 4-8, alpha 8-13, beta 13-30, low gamma 30-45, 'muscle' 55-95 Hz   (Welch, 2-s windows)
              averaged over electrode groups: all channels; posterior (O, PO, P series; where alpha is largest);
              peripheral (frontal-pole, frontal and temporal edge electrodes; where scalp-muscle activity is largest).
              Pre-specified covariates: alpha_posterior, hf_muscle_peripheral (and beta, low gamma, theta, delta over all channels).
2. `merge`    -> bandpower_long.csv
3. `analyse`  models of the rest -> task contrasts (session-adjusted, subject-clustered; the same estimate as stage18's mixed model) with and without the band-power DIFFERENCE between the two
              conditions as covariates (per subject and session): the intercept of the adjusted model is the persistence effect that
              remains when the band-power difference is zero. Reports the unadjusted and adjusted effect, as fractions of the eyes-closed ->
              eyes-open effect, and the proportion explained (1 - adjusted / unadjusted) with a subject-bootstrap 95% CI (only where the
              unadjusted effect is significant). Covariate sets: alpha, muscle, alpha + muscle, all bands.

How to read it
  * Alpha is neural, not an artifact: if alpha 'explains' an effect, that is an alternative NEURAL account (a less alpha-dominated state),
    not a contamination. The muscle band (55-95 Hz at peripheral electrodes) is the artifact proxy.
  * A covariate can also be a consequence of the same state (a mediator). 'Explained' means 'statistically accounted for', not 'caused by'.
  * Band power is measured at the scalp, the persistence metrics in source space after reconstruction, which spreads high-frequency
    activity across sources; so the muscle covariate is a proxy, not a complete control.

Usage
-----
    python stage20_bandpower.py extract --bids ds004148 --subjects 1-20 --channel-list common_channels.txt --out stage20_results
    python stage20_bandpower.py merge --out stage20_results
    python stage20_bandpower.py analyse --input stage14_results/region_metrics_long.csv --bandpower stage20_results/bandpower_long.csv
    python stage20_bandpower.py selftest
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
from scipy import signal as sg
from scipy.integrate import trapezoid
from scipy import stats as sp

warnings.filterwarnings("ignore")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma_low": (30, 45), "hf_muscle": (55, 95)}
POSTERIOR = re.compile(r"^(O|PO|P)(\d|z)")
PERIPHERAL = ["Fp1", "Fp2", "Fpz", "AF7", "AF8", "F7", "F8", "FT7", "FT8", "T7", "T8", "TP7", "TP8", "TP9", "TP10", "P7", "P8", "PO7", "PO8"]
COV_SETS = {"alpha": ["alpha_posterior"], "muscle": ["hf_muscle_peripheral"], "alpha+muscle": ["alpha_posterior", "hf_muscle_peripheral"],
            "all bands": ["delta_all", "theta_all", "alpha_posterior", "beta_all", "gamma_low_all", "hf_muscle_peripheral"]}


# ----------------------------------------------------------------------
# extraction
# ----------------------------------------------------------------------
def channel_groups(ch_names):
    idx = np.arange(len(ch_names))
    return {"all": idx, "posterior": np.array([i for i, c in enumerate(ch_names) if POSTERIOR.match(c)], int),
            "peripheral": np.array([i for i, c in enumerate(ch_names) if c in PERIPHERAL], int)}


def band_rows(X, fs, ch_names, meta, block_s=47.0, max_blocks=6):
    """log10 band power per channel group for the scopes first2 and all"""
    bl = int(round(block_s * fs)); nb = min(max_blocks, X.shape[1] // bl)
    if nb < 2:
        return []
    groups = channel_groups(ch_names); rows = []
    for scope, (a, b) in (("first2", (0, 2)), ("all", (0, nb))):
        seg = X[:, a * bl: b * bl]
        f, P = sg.welch(seg, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=-1)
        for band, (lo, hi) in BANDS.items():
            m = (f >= lo) & (f < hi)
            lp = np.log10(trapezoid(P[:, m], f[m], axis=1))                 # log power per channel
            for g, idx in groups.items():
                if len(idx):
                    rows.append(dict(**meta, scope=scope, band=band, group=g, logpower=float(lp[idx].mean()), n_channels=len(idx)))
    return rows


def cmd_extract(a):
    import stage14_ds004148_adapter as ad
    df = ad.select(ad.discover(a.bids), a.subjects, a.sessions, a.states)
    df = df[df.state.notna()]
    chan_list = [l.strip() for l in open(a.channel_list) if l.strip()] if a.channel_list else ad.common_channel_list(ad.discover(a.bids).path.tolist())
    os.makedirs(op.join(a.out, "parts"), exist_ok=True)
    for _, r in df.iterrows():
        name = f"sub-{r.subject}_ses-{r.session}_{r.state}"; part = op.join(a.out, "parts", name + ".csv")
        if op.exists(part):
            print(f"[skip] {name}"); continue
        try:
            t0 = time.perf_counter()
            raw = ad.load_preprocessed(r.path, tuple(a.bandpass), channels=chan_list)
            X = ad.sensor_signals(raw)
            rows = band_rows(X, raw.info["sfreq"], list(raw.ch_names), dict(subject=r.subject, session=r.session, state=r.state))
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"[done] {name}: {time.perf_counter() - t0:.0f} s", flush=True)
        except Exception as e:
            print(f"[FAILED] {name}: {type(e).__name__}: {str(e)[:150]}", flush=True)


def cmd_merge(a):
    parts = sorted(glob.glob(op.join(a.out, "parts", "*.csv")))
    d = pd.concat([pd.read_csv(p, dtype={"subject": str, "session": str}) for p in parts], ignore_index=True)
    d.to_csv(op.join(a.out, "bandpower_long.csv"), index=False)
    print(f"merged {len(parts)} recordings -> {a.out}/bandpower_long.csv ({len(d)} rows)")


# ----------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------
def covariate_table(bp, scope, z=True):
    """subject x session x state rows, one column per (band, group), z-scored over all recordings"""
    d = bp[bp.scope == scope]
    W = d.pivot_table(index=["subject", "session", "state"], columns=["band", "group"], values="logpower")
    W.columns = [f"{b}_{g}" for b, g in W.columns]
    if z:
        W = (W - W.mean()) / W.std(ddof=1)
    return W.reset_index()


def _long_diffs(sv, metric, a, b, covars):
    P = sv.pivot_table(index="subject", columns=["session", "state"], values=[metric] + covars)
    rows = []
    for ses in sorted(sv.session.unique()):
        if (metric, ses, a) in P.columns and (metric, ses, b) in P.columns:
            for s in P.index:
                r = {"subject": s, "session": ses, "eff": P.loc[s, (metric, ses, a)] - P.loc[s, (metric, ses, b)]}
                for c in covars:
                    r[f"d_{c}"] = P.loc[s, (c, ses, a)] - P.loc[s, (c, ses, b)]
                rows.append(r)
    return pd.DataFrame(rows).dropna()


def _design(D, covars, with_cov):
    """intercept, sum-coded session dummies, optionally the band-power differences; the intercept is the grand mean over sessions at zero covariate difference"""
    ses = sorted(D.session.unique()); cols = [np.ones(len(D))]
    for jx in range(len(ses) - 1):
        cols.append(np.where(D.session == ses[jx], 1.0, np.where(D.session == ses[-1], -1.0, 0.0)))
    k = len(cols)
    if with_cov:
        cols += [D[f"d_{c}"].values for c in covars]
    return np.column_stack(cols), k


def adjust(sv, metric, a, b, covars, n_boot=0, seed=0):
    """OLS with subject-clustered standard errors (equal to the random-intercept model when the random-effect variance is ~0, as observed for these
    effects, and robust at that boundary where mixed-model optimisers fail); the bootstrap resamples subjects."""
    import statsmodels.api as sm
    D = _long_diffs(sv, metric, a, b, covars).reset_index(drop=True)
    if D.subject.nunique() < 10:
        return None
    y = D.eff.values; codes = pd.factorize(D.subject)[0]
    X0, k = _design(D, covars, False); X1, _ = _design(D, covars, True)
    r0 = sm.OLS(y, X0).fit(cov_type="cluster", cov_kwds={"groups": codes}); r1 = sm.OLS(y, X1).fit(cov_type="cluster", cov_kwds={"groups": codes})
    e0, e1 = float(r0.params[0]), float(r1.params[0]); p0, p1 = float(r0.pvalues[0]), float(r1.pvalues[0])
    out = dict(n=D.subject.nunique(), est_unadj=e0, p_unadj=p0, est_adj=e1, p_adj=p1, prop_explained=(1 - e1 / e0) if abs(e0) > 1e-12 else np.nan,
               **{f"coef_{c}": float(r1.params[k + i]) for i, c in enumerate(covars)}, **{f"p_{c}": float(r1.pvalues[k + i]) for i, c in enumerate(covars)})
    lo = hi = np.nan
    if n_boot and p0 < 0.05:
        rng = np.random.default_rng(seed); n_s = codes.max() + 1; rows = [np.where(codes == s_)[0] for s_ in range(n_s)]; props = []
        for _ in range(n_boot):
            idx = np.concatenate([rows[s_] for s_ in rng.integers(0, n_s, n_s)])
            b0 = np.linalg.lstsq(X0[idx], y[idx], rcond=None)[0][0]; b1 = np.linalg.lstsq(X1[idx], y[idx], rcond=None)[0][0]
            if abs(b0) > 1e-12: props.append(1 - b1 / b0)
        if len(props) > 20:
            lo, hi = np.percentile(props, [2.5, 97.5])
    out.update(prop_lo=lo, prop_hi=hi)
    return out


def analyse(df, bp, n_boot=100, scopes=("first2", "all"), contrasts=(("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC"), ("EC", "EO")), cov_sets=None):
    import stage15_ds004148_analysis as s15
    import stage18_mixed_effects as s18
    cov_sets = cov_sets or COV_SETS
    metrics = [m for m in s15.METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    out, desc = [], []
    for scope in scopes:
        if not ((df.scope == scope).any() and (bp.scope == scope).any()):
            continue
        sv = s18.long_values(df, scope, metrics)
        sv, _, _ = s18.add_composite(sv, metrics, "persistence")
        cov = covariate_table(bp, scope)
        sv = sv.merge(cov, on=["subject", "session", "state"], how="inner")
        tests = metrics + ["composite"]
        anchor = {}
        for m in tests:
            P = sv.pivot_table(index="subject", columns=["session", "state"], values=m)
            anchor[m] = float(np.nanmean([(P[(s, "EC")] - P[(s, "EO")]).mean() for s in sv.session.unique() if (s, "EC") in P and (s, "EO") in P]))
        # descriptive: how do the band powers differ between the conditions (z units, mean over sessions)?
        cols = [c for c in cov.columns if c not in ("subject", "session", "state")]
        Pc = sv.groupby(["subject", "state"])[cols].mean().reset_index()
        for a_, b_ in contrasts:
            A = Pc[Pc.state == a_].set_index("subject")[cols]; B = Pc[Pc.state == b_].set_index("subject")[cols]
            for c in cols:
                x = (A[c] - B[c]).dropna(); t, p = sp.ttest_1samp(x, 0)
                desc.append(dict(scope=scope, contrast=f"{a_} -> {b_}", covariate=c, diff_z=x.mean(), lo=x.mean() - 1.96 * x.sem(), hi=x.mean() + 1.96 * x.sem(), p=p))
        for m in tests:
            for a_, b_ in contrasts:
                for cs, covars in cov_sets.items():
                    covars = [c for c in covars if c in sv.columns]
                    if not covars:
                        continue
                    r = adjust(sv, m, a_, b_, covars, n_boot)
                    if r is None:
                        continue
                    eye = abs(anchor[m])
                    out.append(dict(scope=scope, metric=m, contrast=f"{a_} -> {b_}", cov_set=cs, frac_unadj=r["est_unadj"] / eye, frac_adj=r["est_adj"] / eye, **r))
    return pd.DataFrame(out), pd.DataFrame(desc)


def report(res, desc):
    pd.set_option("display.width", 230)
    if len(desc):
        d = desc.copy(); d["cell"] = d.apply(lambda r: f"{r.diff_z:+.2f}{'*' if r.p < 0.05 / 6 else ' '}", axis=1)
        for scope in d.scope.unique():
            print(f"\n=== band-power differences between conditions (first minus second, z units, mean over sessions; * = p < .05/6), scope '{scope}' ===")
            print(d[d.scope == scope].pivot_table(index="covariate", columns="contrast", values="cell", aggfunc="first").to_string())
    for scope in res.scope.unique():
        g = res[(res.scope == scope) & (res.metric == "composite")].copy()
        g["unadj"] = g.frac_unadj.round(2); g["adj"] = g.frac_adj.round(2)
        g["explained [95% CI]"] = g.apply(lambda r: "" if not np.isfinite(r.prop_explained) or r.p_unadj >= .05 else
                                           f"{r.prop_explained:+.2f} [{r.prop_lo:+.2f}, {r.prop_hi:+.2f}]" if np.isfinite(r.prop_lo) else f"{r.prop_explained:+.2f}", axis=1)
        print(f"\n=== composite persistence, scope '{scope}': effect (fraction of the eye-state effect) before / after adjusting for band-power differences ===")
        print(g[["contrast", "cov_set", "n", "unadj", "p_unadj", "adj", "p_adj", "explained [95% CI]"]].round(3).to_string(index=False))
    sig = res[(res.p_unadj < .05) & res.contrast.isin(["EC -> SUB", "EC -> MEM", "EC -> MUSIC"])]
    if len(sig):
        print("\n=== proportion of the (significant) rest -> task effects explained, by covariate set: median over metrics and contrasts ===")
        print(sig.groupby(["scope", "cov_set"]).prop_explained.median().unstack().round(2).to_string())
    print("\nReading: 'explained' near 0 = the persistence effect is not accounted for by that band power; near 1 = it is. Alpha is neural (an alternative state account), "
          "muscle power is the artifact proxy; a covariate may also be a mediator, so 'explained' is statistical, not causal.")


# ----------------------------------------------------------------------
def selftest():
    import tempfile
    import mne
    import stage14_ds004148_adapter as ad
    rng = np.random.default_rng(0); root = tempfile.mkdtemp()
    names = [c for c in mne.channels.make_standard_montage("standard_1005").ch_names][:62]
    names = [n for n in names if n in ("Fp1", "Fp2", "Fpz", "AF7", "AF8", "F7", "F8", "FT7", "FT8", "T7", "T8", "TP7", "TP8", "O1", "O2", "Oz", "PO3", "PO4", "P3", "P4", "Pz", "Cz", "Fz", "C3", "C4", "F3", "F4", "P7", "P8", "PO7", "PO8")]
    fs, T = 500.0, 110; t = np.arange(int(fs * T)) / fs
    for sub in ("001", "002"):
        for ses in ("1", "2"):
            for task, alpha_amp, hf_amp in (("eyesclosed", 3.0, 0.2), ("mathematic", 1.2, 1.0)):
                d = op.join(root, f"sub-{sub}", f"ses-{ses}", "eeg"); os.makedirs(d, exist_ok=True)
                x = rng.normal(size=(len(names), len(t)))
                post = [i for i, n in enumerate(names) if POSTERIOR.match(n)]; per = [i for i, n in enumerate(names) if n in PERIPHERAL]
                x[post] += alpha_amp * np.sin(2 * np.pi * 10 * t)
                x[per] += hf_amp * rng.normal(size=(len(per), len(t))) * np.sin(2 * np.pi * 75 * t + rng.uniform(0, 6))
                mne.io.RawArray(x * 1e-6, mne.create_info(names, fs, "eeg")).save(op.join(d, f"sub-{sub}_ses-{ses}_task-{task}_eeg.fif"), overwrite=True)
    df = ad.discover(root); chan = ad.common_channel_list(df.path.tolist()); rows = []
    for _, r in df.iterrows():
        raw = ad.load_preprocessed(r.path, channels=chan)
        rows += band_rows(ad.sensor_signals(raw), raw.info["sfreq"], list(raw.ch_names), dict(subject=r.subject, session=r.session, state=r.state))
    bp = pd.DataFrame(rows)
    g = bp[(bp.scope == "first2")].pivot_table(index=["band", "group"], columns="state", values="logpower").loc[[("alpha", "posterior"), ("hf_muscle", "peripheral"), ("beta", "all")]]
    print("extraction test (log10 power; EC vs SUB): alpha_posterior should fall, hf_muscle_peripheral should rise, beta ~ unchanged\n", g.round(2).to_string())
    assert g.loc[("alpha", "posterior"), "EC"] > g.loc[("alpha", "posterior"), "SUB"] and g.loc[("hf_muscle", "peripheral"), "SUB"] > g.loc[("hf_muscle", "peripheral"), "EC"]
    # analysis test. persistence = 1 + c_a * alpha + c_m * muscle + (state-specific extra) + noise, with c_a = -0.5, c_m = +0.4.
    # EC -> SUB: SUB has less alpha, no extra  => fully explained by alpha
    # EC -> MEM: same alpha and muscle as EC, extra +0.5 => NOT explained by the bands
    # EC -> MUSIC: more muscle power, no extra => fully explained by muscle
    rows, brows = [], []
    alpha_z = {"EC": 1.0, "EO": -1.0, "SUB": -0.5, "MEM": 1.0, "MUSIC": 1.0}; mus_z = {"EC": 0.0, "EO": 0.0, "SUB": 0.0, "MEM": 0.0, "MUSIC": 1.0}
    extra = {"EC": 0.0, "EO": -1.5, "SUB": 0.0, "MEM": 0.5, "MUSIC": 0.0}
    for i in range(60):
        for ses in ("session1", "session2", "session3"):
            for st_ in ("EC", "EO", "SUB", "MEM", "MUSIC"):
                al = alpha_z[st_] + .4 * rng.normal(); mu = mus_z[st_] + .4 * rng.normal()
                pers = 1 - 0.5 * al + 0.4 * mu + extra[st_] + .4 * rng.normal()
                for sc in ("first2", "all"):
                    rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope=sc, level="region", region="r", n_voxels=3,
                                     dfa_alpha=pers, hurst_H=pers + .3 * rng.normal(), autocorr_decay=pers + .3 * rng.normal(), mr_m=pers + .3 * rng.normal()))
                    for band, grp, v in (("alpha", "posterior", al), ("hf_muscle", "peripheral", mu), ("beta", "all", .3 * rng.normal()), ("delta", "all", .3 * rng.normal()),
                                         ("theta", "all", .3 * rng.normal()), ("gamma_low", "all", .3 * rng.normal())):
                        brows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope=sc, band=band, group=grp, logpower=v))
    res, desc = analyse(pd.DataFrame(rows), pd.DataFrame(brows), n_boot=30, scopes=("first2",), contrasts=(("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC"), ("EC", "EO")))
    report(res, desc)
    g = lambda c, cs: res[(res.metric == "dfa_alpha") & (res.contrast == c) & (res.cov_set == cs)].iloc[0]
    print(f"\ncheck: EC->SUB explained by alpha {g('EC -> SUB', 'alpha').prop_explained:.2f} (expect high) | EC->MEM by alpha+muscle {g('EC -> MEM', 'alpha+muscle').prop_explained:.2f} (expect ~0) | "
          f"EC->MUSIC by muscle {g('EC -> MUSIC', 'muscle').prop_explained:.2f} (expect high)")
    assert g("EC -> SUB", "alpha").prop_explained > .6 and abs(g("EC -> MEM", "alpha+muscle").prop_explained) < .4 and g("EC -> MUSIC", "muscle").prop_explained > .5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--bids", required=True); e.add_argument("--out", default="stage20_results")
    e.add_argument("--subjects", default=None); e.add_argument("--sessions", nargs="+", default=None); e.add_argument("--states", nargs="+", default=None)
    e.add_argument("--channel-list", default=None); e.add_argument("--bandpass", nargs=2, type=float, default=[0.1, 100.0])
    m = sub.add_parser("merge"); m.add_argument("--out", default="stage20_results")
    n = sub.add_parser("analyse"); n.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    n.add_argument("--bandpower", default="stage20_results/bandpower_long.csv"); n.add_argument("--out", default="stage20_results"); n.add_argument("--n-boot", type=int, default=100)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "extract": cmd_extract(a)
    elif a.cmd == "merge": cmd_merge(a)
    elif a.cmd == "selftest": selftest()
    else:
        df = pd.read_csv(a.input, dtype={"subject": str, "session": str}); bp = pd.read_csv(a.bandpower, dtype={"subject": str, "session": str})
        os.makedirs(a.out, exist_ok=True)
        res, desc = analyse(df, bp, a.n_boot); res.to_csv(op.join(a.out, "covariate_adjustment.csv"), index=False); desc.to_csv(op.join(a.out, "bandpower_differences.csv"), index=False)
        report(res, desc); print(f"\nWrote {a.out}/covariate_adjustment.csv and bandpower_differences.csv")


if __name__ == "__main__":
    main()
