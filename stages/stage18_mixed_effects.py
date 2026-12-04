#!/usr/bin/env python
# coding: utf-8
"""
stage18_mixed_effects.py
========================

All sessions, one model per contrast, effects in a FIXED unit, equivalence margin anchored to the eye-state effect.

Why
  * 60 participants x 3 sessions: the sessions are not 180 participants, but they reduce each person's measurement
    noise. A random-intercept model uses all of them, gives the effect averaged over sessions with an honest standard
    error, and separates (i) the variation of the effect ACROSS SESSIONS within a person, (ii) stable individual
    differences in the effect (between-subject SD) and (iii) the average effect.
  * stage17's equivalence margin was set as a fraction of the SD of the difference scores, which shrinks when sessions
    are averaged (the same 'd = 0.3' then means a smaller raw difference). Here the margin is a fraction of a FIXED
    reference: the eyes-closed -> eyes-open effect of the same metric, in raw units. An effect is reported as a fraction
    of that eye-state effect ('0.10 = one tenth of what opening the eyes does').

For each scope (first2 / all), metric and contrast (first, second):
    effect = value(first) - value(second) per subject and session (same sign as Hedges' g in the paper: NEGATIVE = higher
    in the second condition), model   effect ~ session (sum-coded) + (1 | subject), fitted by REML.
    reports: grand-mean effect over sessions with 95% CI and p; the effect as a fraction of the eye-state effect with its CI;
    TOST against +/- (sesoi_frac x eye-state effect) [default sesoi_frac = 1/3, plus 1/2]; the heterogeneity of the effect across
    sessions (likelihood-ratio test); the between-subject SD of the effect, the within-subject (residual) SD, and the ICC of the effect.
    Verdicts: 'different' (p < .05 after BH across metrics), 'smaller than margin' (significant but 90% CI inside the margin),
    'equivalent within margin' (TOST p < .05, not significant), 'inconclusive'.

Composite (pre-specified, to gain reliability; never chosen by looking at task contrasts)
    --composite persistence : the mean of the z-scored, eye-state-oriented DFA, Hurst, autocorrelation decay and MR index
    --composite icc         : all available metrics, weighted by the test-retest ICC of the eyes-closed state across sessions
                              (reliability measured on rest only, so it cannot be tuned to the task contrasts)
    Metrics are oriented so that eyes closed > eyes open (the eye-state effect is large and is not a task contrast).

Usage
-----
    pip install statsmodels
    python stage18_mixed_effects.py --input stage14_results/region_metrics_long.csv --out stage18_results
    python stage18_mixed_effects.py --composite icc --sesoi-frac 0.33 0.5
    python stage18_mixed_effects.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")
import statsmodels.formula.api as smf

import stage15_ds004148_analysis as s15

CONTRASTS = {"A rest -> task": [("EC", "SUB"), ("EC", "MEM"), ("EC", "MUSIC")],
             "B eye state (anchor)": [("EC", "EO")],
             "C task content": [("SUB", "MEM"), ("SUB", "MUSIC"), ("MEM", "MUSIC")]}


# ----------------------------------------------------------------------
def long_values(df, scope, metrics):
    return s15.subject_values(df, scope, metrics)            # voxel-weighted cortical means per subject x session x state


def add_composite(sv, metrics, mode):
    """oriented, z-scored composite; orientation from the eye-state effect, weights from rest reliability (mode 'icc')"""
    P = sv.pivot_table(index=["subject", "session"], columns="state", values=metrics)
    sign, w, z = {}, {}, {}
    for m in metrics:
        sign[m] = 1.0 if (P[(m, "EC")] - P[(m, "EO")]).mean() >= 0 else -1.0
        x = sv[m]; z[m] = (x - x.mean()) / x.std(ddof=1)
        if mode == "icc":
            ec = sv[sv.state == "EC"].pivot_table(index="subject", columns="session", values=m)
            w[m] = max(s15.icc(ec.values)[0], 0.0) if ec.shape[1] >= 2 else 1.0
        else:
            w[m] = 1.0
    tot = sum(w.values()) or 1.0
    sv = sv.copy(); sv["composite"] = sum(w[m] * sign[m] * z[m] for m in metrics) / tot
    return sv, sign, w


def fit_contrast(sv, metric, a, b):
    P = sv.pivot_table(index="subject", columns=["session", "state"], values=metric)
    rows = []
    for ses in sorted(sv.session.unique()):
        if (ses, a) in P and (ses, b) in P:
            d = (P[(ses, a)] - P[(ses, b)]).dropna()
            rows += [dict(subject=s, session=ses, eff=v) for s, v in d.items()]
    D = pd.DataFrame(rows)
    if D.subject.nunique() < 10:
        return None
    ns = D.session.nunique()
    full = smf.mixedlm("eff ~ C(session, Sum)" if ns > 1 else "eff ~ 1", D, groups=D["subject"]).fit(reml=True)
    est, se = float(full.params["Intercept"]), float(full.bse["Intercept"])
    df_ = D.subject.nunique() - 1
    ci = (est - sp.t.ppf(.975, df_) * se, est + sp.t.ppf(.975, df_) * se); p = 2 * sp.t.sf(abs(est / se), df_)
    het_p = np.nan
    if ns > 1:                                                # LR test of the session terms (ML fits)
        f1 = smf.mixedlm("eff ~ C(session, Sum)", D, groups=D["subject"]).fit(reml=False)
        f0 = smf.mixedlm("eff ~ 1", D, groups=D["subject"]).fit(reml=False)
        het_p = float(sp.chi2.sf(max(2 * (f1.llf - f0.llf), 0), ns - 1))
    gvar = float(full.cov_re.iloc[0, 0]); rvar = float(full.scale)
    per = D.groupby("session").eff.mean()
    return dict(n=D.subject.nunique(), est=est, se=se, ci_lo=ci[0], ci_hi=ci[1], p=p, df=df_, het_p=het_p,
                sd_between=np.sqrt(max(gvar, 0)), sd_within=np.sqrt(rvar), icc_effect=gvar / (gvar + rvar) if gvar + rvar > 0 else np.nan,
                **{f"eff_{s}": v for s, v in per.items()})


def analyse(df, sesoi_fracs=(1 / 3, 1 / 2), composite="persistence", scopes=("first2", "all")):
    metrics = [m for m in s15.ALL_METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    out = []
    for scope in scopes:
        if not (df.scope == scope).any():
            continue
        sv = long_values(df, scope, metrics)
        use = [m for m in (s15.METRICS if composite == "persistence" else metrics) if m in metrics]
        sv, sign, w = add_composite(sv, use, composite)
        tests = metrics + ["composite"]
        # the anchor: eyes-closed minus eyes-open, grand mean over sessions, in raw units
        anchor = {}
        for m in tests:
            P = sv.pivot_table(index="subject", columns=["session", "state"], values=m)
            anchor[m] = float(np.nanmean([(P[(s, "EC")] - P[(s, "EO")]).mean() for s in sv.session.unique() if (s, "EC") in P and (s, "EO") in P]))
        for fam, pairs in CONTRASTS.items():
            fam_rows = []
            for m in tests:
                for a_, b_ in pairs:
                    r = fit_contrast(sv, m, a_, b_)
                    if r is None:
                        continue
                    eye = anchor[m]
                    r.update(scope=scope, family=fam, metric=m, contrast=f"{a_} -> {b_}", eye_effect=eye, frac=r["est"] / abs(eye),
                             frac_lo=r["ci_lo"] / abs(eye), frac_hi=r["ci_hi"] / abs(eye))
                    fam_rows.append(r)
            if fam_rows:
                for c in {r["contrast"] for r in fam_rows}:
                    idx = [i for i, r in enumerate(fam_rows) if r["contrast"] == c]
                    q = sp.false_discovery_control(np.array([fam_rows[i]["p"] for i in idx]), method="bh")
                    for i, qq in zip(idx, q): fam_rows[i]["q"] = qq
            for r in fam_rows:
                for sf in sesoi_fracs:
                    marg = sf * abs(r["eye_effect"]); t_lo = (r["est"] + marg) / r["se"]; t_hi = (r["est"] - marg) / r["se"]
                    p_t = max(sp.t.sf(t_lo, r["df"]), sp.t.cdf(t_hi, r["df"]))
                    inside = (r["est"] - sp.t.ppf(.95, r["df"]) * r["se"] > -marg) and (r["est"] + sp.t.ppf(.95, r["df"]) * r["se"] < marg)
                    sig = r["q"] < .05
                    v = ("different" if (sig and not inside) else "smaller than margin" if (sig and inside)
                         else "equivalent within margin" if p_t < .05 else "inconclusive")
                    rr = dict(r); rr.update(sesoi_frac=sf, margin_raw=marg, tost_p=p_t, verdict=v)
                    out.append(rr)
    return pd.DataFrame(out), (sign, w)


def report(t, w=None):
    pd.set_option("display.width", 230)
    t = t.copy(); t["metric"] = t.metric.map(lambda m: s15.LABEL.get(m, m))
    t["effect as fraction of eye-state effect [95% CI]"] = t.apply(lambda r: f"{r.frac:+.2f} [{r.frac_lo:+.2f}, {r.frac_hi:+.2f}]", axis=1)
    for scope in t.scope.unique():
        for fam in ("A rest -> task", "C task content"):
            g = t[(t.scope == scope) & (t.family == fam) & (np.isclose(t.sesoi_frac, t.sesoi_frac.min() if fam else 0))]
            if not len(g): continue
            print(f"\n=== {fam}, scope '{scope}', margin = {g.sesoi_frac.iloc[0]:.2f} x the eye-state effect (negative = higher in the second condition) ===")
            print(g[["metric", "contrast", "n", "effect as fraction of eye-state effect [95% CI]", "p", "q", "het_p", "icc_effect", "tost_p", "verdict"]].round(3).to_string(index=False))
    s = t[(t.family == "C task content")].groupby(["scope", "sesoi_frac"]).verdict.value_counts().unstack(fill_value=0)
    print("\n=== task-content verdicts (all metrics and the composite x 3 task pairs) ==="); print(s.to_string())
    print("\nReading: 'het_p' tests whether the effect differs across sessions; 'icc_effect' is the share of the effect's variance that is stable within a person "
          "(near 0 = the effect is not a stable individual trait). A margin anchored to the eye-state effect is a fixed, interpretable unit; report more than one.")


def selftest():
    rng = np.random.default_rng(3); rows = []
    for i in range(60):
        tr = rng.normal(0, .5, 3)
        for ses in ("session1", "session2", "session3"):
            for st_, e in (("EC", 0.0), ("EO", -1.0), ("SUB", .35 if ses == "session1" else .02), ("MEM", .35 if ses == "session1" else .02), ("MUSIC", .02)):
                for sc in ("first2", "all"):
                    for r in range(3):
                        rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope=sc, level="region", region=f"r{r}", n_voxels=3,
                                         dfa_alpha=1 + tr[0] + e + .5 * rng.normal(), hurst_H=.8 + tr[1] / 2 + .3 * e + .2 * rng.normal(),
                                         autocorr_decay=50 + 20 * tr[2] + 20 * e + 15 * rng.normal(), mr_m=1 + tr[0] / 3 + .2 * e + .2 * rng.normal()))
    t, (sign, w) = analyse(pd.DataFrame(rows), sesoi_fracs=(1 / 3,), composite="icc", scopes=("first2",))
    report(t)
    g = lambda c, m, k="verdict": t[(t.contrast == c) & (t.metric == m)].iloc[0][k]
    print(f"\ncheck: EC->EO (anchor) frac = {g('EC -> EO', 'dfa_alpha', 'frac'):+.2f} (expected ~ +1.0); SUB->MEM verdict = {g('SUB -> MEM', 'dfa_alpha')}; "
          f"EC->SUB session heterogeneity p = {g('EC -> SUB', 'dfa_alpha', 'het_p'):.4f}; composite weights {({k: round(v, 2) for k, v in w.items()})}")
    assert g("EC -> EO", "dfa_alpha", "frac") > .9 and g("SUB -> MEM", "dfa_alpha") == "equivalent within margin" and g("EC -> SUB", "dfa_alpha", "het_p") < .05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage18_results"); ap.add_argument("--sesoi-frac", nargs="+", type=float, default=[1 / 3, 1 / 2])
    ap.add_argument("--composite", choices=["persistence", "icc"], default="persistence")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str})
    os.makedirs(a.out, exist_ok=True)
    t, (sign, w) = analyse(df, tuple(a.sesoi_frac), a.composite)
    t.to_csv(op.join(a.out, f"mixed_effects_{a.composite}.csv"), index=False)
    print("composite orientation (+1: eyes closed > eyes open) and weights:", {m: (sign[m], round(w[m], 2)) for m in sign})
    report(t, w); print(f"\nWrote {a.out}/mixed_effects_{a.composite}.csv")


if __name__ == "__main__":
    main()
