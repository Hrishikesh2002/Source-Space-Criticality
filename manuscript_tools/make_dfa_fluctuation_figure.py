#!/usr/bin/env python
# coding: utf-8
"""
make_dfa_fluctuation_figure.py
==============================

DFA fluctuation functions for rest, GEO and WORD, with the fitted scaling range and the task time scales marked.

Question (reviewer): is the higher task DFA exponent a consistent slope difference across scales, or is it driven by curvature
or crossovers near the time scales of the repeated stimulus presentation? This script shows the fluctuation functions and
quantifies where on the scale axis the slope difference sits. It does not establish the SOURCE of a difference.

Input   stage7_scale_results/fluctuation_long.csv  (written by stage7_scale_resolved.py extract): per participant, condition and
        group, the block-aware pooled fluctuation function F(s) of the population signal, with arithmetic identical to the DFA of the
        main analysis, at 40 log-spaced scales from 10 ms to 25% of a 47-s block (11.75 s). Default group: the whole cortex ('cortex-all').

Figure  A  log-log F(s), geometric mean across participants with a 95% bootstrap interval; the straight lines are least-squares fits over
           the fitting range of the DFA exponent (10-25% of a 47-s block = 4.7-11.75 s, shaded), with their slopes;
        B  local log-log slope (five-point sliding fit per participant), mean and 95% interval;
        C  paired difference in local slope, task minus rest, with 95% interval (zero = no difference).
        Vertical lines: 1 s (interval between items), 2 s (item), 3 s (stimulus cycle) and 6 and 9 s (multiples of the cycle).

Numbers printed (and written to dfa_fluctuation_summary.csv): per-participant slope over the fitting range and over its two halves
(4.7-7.4 s and 7.4-11.75 s), paired task-minus-rest differences with bootstrap intervals, the local-slope difference at 1, 2, 3, 6
and 9 s, the quadratic coefficient of log F against log s over 1-11.75 s (curvature) and its paired difference, and the scale at which
the mean F curves of task and rest cross.

The population signal is the thresholded active-voxel count of the whole cortex, as in the scale-resolved analysis; its fitted slopes
are therefore not identical to the DFA exponents of Tables 1-3 (voxel-weighted means of regional exponents).

Usage
-----
    python make_dfa_fluctuation_figure.py --input stage7_scale_results/fluctuation_long.csv --out figures
    python make_dfa_fluctuation_figure.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

GLOBAL = "cortex-all"
CONDS = [("resting", "Rest", "0.15"), ("task_geo", "GEO", "#1f77b4"), ("task_word", "WORD", "#d62728")]
FIT_LO, FIT_HI = 4.7, 11.75                    # s: 10-25% of a 47-s block, the range of the DFA exponent
FIT_MID = float(np.sqrt(FIT_LO * FIT_HI))      # geometric midpoint, 7.4 s
MARKS = [(1.0, ":", "1 s interval"), (2.0, ":", "2 s item"), (3.0, "--", "3 s cycle"), (6.0, "-.", "6 s"), (9.0, "-.", "9 s")]
SPECIFIC = (1.0, 2.0, 3.0, 6.0, 9.0)


# ----------------------------------------------------------------------
def load(path, group=GLOBAL):
    d = pd.read_csv(path, dtype={"subject": str})
    d = d[d.region == group]
    out = {}
    for c, _, _ in CONDS:
        P = d[d.condition == c].pivot(index="scale_ms", columns="subject", values="F").sort_index()
        out[c] = P
    common = None
    for P in out.values():
        idx = P.dropna().index
        common = idx if common is None else common.intersection(idx)
    subj = sorted(set.intersection(*[set(P.columns) for P in out.values()]))
    return {c: P.loc[common, subj] for c, P in out.items()}, np.asarray(common, float) / 1000.0, subj


def boot_ci(X, n_boot=2000, seed=0):
    """X: (n_points, n_subjects); mean over subjects with a 95% bootstrap interval from resampling subjects"""
    rng = np.random.default_rng(seed); n = X.shape[1]
    bm = np.array([X[:, rng.integers(0, n, n)].mean(axis=1) for _ in range(n_boot)])
    return X.mean(axis=1), np.percentile(bm, 2.5, axis=0), np.percentile(bm, 97.5, axis=0)


def boot_ci_scalar(x, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(x)
    b = np.array([x[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def local_slope(ls, lf, half=2):
    out = np.empty(len(ls))
    for i in range(len(ls)):
        a, b = max(0, i - half), min(len(ls), i + half + 1)
        out[i] = np.polyfit(ls[a:b], lf[a:b], 1)[0]
    return out


def slope_in(ls, LF, s, lo, hi):
    sel = (s >= lo) & (s <= hi)
    return np.array([np.polyfit(ls[sel], LF[sel, j], 1)[0] for j in range(LF.shape[1])])


def curvature_in(ls, LF, s, lo, hi):
    sel = (s >= lo) & (s <= hi); x = ls[sel] - ls[sel].mean()
    return np.array([np.polyfit(x, LF[sel, j], 2)[0] for j in range(LF.shape[1])])


# ----------------------------------------------------------------------
def analyse(F, s, subj, n_boot=2000):
    ls = np.log10(s)
    LF = {c: np.log10(F[c].values) for c, _, _ in CONDS}
    SL = {c: np.column_stack([local_slope(ls, LF[c][:, j]) for j in range(len(subj))]) for c in LF}
    rows, summ = [], {}
    for c, name, _ in CONDS:
        fit = slope_in(ls, LF[c], s, FIT_LO, FIT_HI)
        summ[c] = dict(name=name, fit=fit, fit_lo=slope_in(ls, LF[c], s, FIT_LO, FIT_MID), fit_hi=slope_in(ls, LF[c], s, FIT_MID, FIT_HI),
                       curv=curvature_in(ls, LF[c], s, 1.0, FIT_HI))
    for c, name, _ in CONDS[1:]:
        r = summ["resting"]; t = summ[c]
        for key, label in (("fit", f"slope over the fitting range {FIT_LO}-{FIT_HI} s"), ("fit_lo", f"slope over {FIT_LO}-{FIT_MID:.1f} s"),
                           ("fit_hi", f"slope over {FIT_MID:.1f}-{FIT_HI} s"), ("curv", "quadratic coefficient (curvature) over 1-11.75 s")):
            d = t[key] - r[key]; m, lo, hi = boot_ci_scalar(d, n_boot * 2)
            rows.append(dict(contrast=f"{name} minus Rest", quantity=label, rest=float(np.mean(r[key])), task=float(np.mean(t[key])), diff=m, ci_lo=lo, ci_hi=hi,
                             participants_positive=int((d > 0).sum()), n=len(d)))
        D = SL[c] - SL["resting"]
        for sp in SPECIFIC:
            k = [np.interp(np.log10(sp), ls, D[:, j]) for j in range(D.shape[1])]
            m, lo, hi = boot_ci_scalar(np.array(k), n_boot * 2)
            r_loc = float(np.mean([np.interp(np.log10(sp), ls, SL["resting"][:, j]) for j in range(D.shape[1])]))
            t_loc = float(np.mean([np.interp(np.log10(sp), ls, SL[c][:, j]) for j in range(D.shape[1])]))
            rows.append(dict(contrast=f"{name} minus Rest", quantity=f"local-slope difference at {sp:g} s", rest=r_loc, task=t_loc, diff=m, ci_lo=lo, ci_hi=hi,
                             participants_positive=int((np.array(k) > 0).sum()), n=len(k)))
        dm = (LF[c] - LF["resting"]).mean(axis=1)
        cross = [10 ** ((ls[i] * dm[i + 1] - ls[i + 1] * dm[i]) / (dm[i + 1] - dm[i])) for i in range(len(s) - 1) if dm[i] < 0 <= dm[i + 1]]
        rows.append(dict(contrast=f"{name} minus Rest", quantity="scale at which the mean F curves cross (s)", rest=np.nan, task=np.nan,
                         diff=float(cross[0]) if cross else np.nan, ci_lo=np.nan, ci_hi=np.nan, participants_positive=-1, n=len(subj)))
    return LF, SL, summ, pd.DataFrame(rows)


def draw(F, s, subj, LF, SL, summ, out, n_boot=2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ls = np.log10(s)
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.9))
    def decorate(a, ylab, ttl, labels=False):
        a.axvspan(FIT_LO, FIT_HI, color="0.5", alpha=0.13, lw=0)
        for x, ls_, lab in MARKS:
            a.axvline(x, color="0.35", ls=ls_, lw=0.9)
        a.set_xscale("log"); a.set_xlabel("scale s (seconds)"); a.set_ylabel(ylab); a.set_title(ttl, fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
        if labels:
            ymax = a.get_ylim()[1]
            for x, _, lab in MARKS:
                a.text(x * 1.03, ymax, lab, rotation=90, va="top", ha="left", fontsize=7, color="0.25")
            a.text(np.sqrt(FIT_LO * FIT_HI), a.get_ylim()[0], "DFA fit range", ha="center", va="bottom", fontsize=7.5, color="0.25")
    # A: log-log F(s)
    for c, name, col in CONDS:
        m, lo, hi = boot_ci(LF[c], n_boot)
        ax[0].plot(s, 10 ** m, color=col, lw=1.8, label=f"{name} (fit slope {np.mean(summ[c]['fit']):.2f})")
        ax[0].fill_between(s, 10 ** lo, 10 ** hi, color=col, alpha=0.18, lw=0)
        sel = (s >= FIT_LO) & (s <= FIT_HI); p = np.polyfit(ls[sel], m[sel], 1)
        xx = np.array([FIT_LO * 0.8, FIT_HI * 1.25]); ax[0].plot(xx, 10 ** np.polyval(p, np.log10(xx)), color=col, ls="--", lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8, loc="upper left", frameon=False)
    decorate(ax[0], "fluctuation function F(s)", "A  Fluctuation functions (log-log)", labels=True)
    # B: local slope
    for c, name, col in CONDS:
        m, lo, hi = boot_ci(SL[c], n_boot)
        ax[1].plot(s, m, color=col, lw=1.8, label=name); ax[1].fill_between(s, lo, hi, color=col, alpha=0.18, lw=0)
    ax[1].axhline(0.5, color="0.6", lw=0.7); ax[1].axhline(1.0, color="0.6", lw=0.7)
    ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    decorate(ax[1], "local log-log slope of F(s)", "B  Local slope", labels=True)
    # C: paired difference in local slope
    for c, name, col in CONDS[1:]:
        D = SL[c] - SL["resting"]; m, lo, hi = boot_ci(D, n_boot)
        ax[2].plot(s, m, color=col, lw=1.8, label=f"{name} minus Rest"); ax[2].fill_between(s, lo, hi, color=col, alpha=0.18, lw=0)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].legend(fontsize=8, frameon=False, loc="upper left")
    decorate(ax[2], "difference in local slope (task - rest)", "C  Paired difference in local slope", labels=True)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    png, pdf = op.join(out, "fig_dfa_fluctuation.png"), op.join(out, "fig_dfa_fluctuation.pdf")
    fig.savefig(png, dpi=300); fig.savefig(pdf); plt.close(fig)
    return png, pdf


def report(tab):
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
    t = tab.copy()
    for c in ("rest", "task", "diff", "ci_lo", "ci_hi"):
        t[c] = t[c].astype(float).round(3)
    t["diff [95% CI]"] = t.apply(lambda r: "" if not np.isfinite(r["ci_lo"]) else f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", axis=1)
    for con, g in t.groupby("contrast"):
        print(f"\n=== {con} ===")
        print(g[["quantity", "rest", "task", "diff [95% CI]", "participants_positive", "n"]].to_string(index=False))
        cr = g[g.quantity.str.startswith("scale at which")]["diff"].iloc[0]
        print(f"  the mean F curves cross at about {cr:.2f} s" if np.isfinite(cr) else "  the mean F curves do not cross within the range")
    print("\nReading: a consistent slope difference shows as a positive local-slope difference at all scales above the crossover (panel C), similar slope "
          "differences in the two halves of the fitting range, and a curvature difference close to zero. A bump or a sign change near 2-3 s or at multiples of the "
          "3-s cycle would point to structure at the stimulus time scales. None of this identifies the source of a difference.")


# ----------------------------------------------------------------------
def synthetic(path, bump=False, n_sub=15, seed=0):
    rng = np.random.default_rng(seed)
    scales = np.unique(np.round(np.logspace(1, np.log10(11750), 40)).astype(int)); rows = []
    for k in range(n_sub):
        off = rng.normal(0, 0.05)
        for c, a in (("resting", 0.90), ("task_geo", 1.05), ("task_word", 1.07)):
            for sc in scales:
                x = np.log10(sc / 1000.0)
                lf = a * x + 0.15 * (a - 0.9) * 0 + (0.8 * (a - 0.9)) * np.log10(0.7 / 1) * 0 + off + rng.normal(0, 0.01)
                lf += (a - 0.90) * (-np.log10(0.7))          # F curves cross at 0.7 s
                if bump and c != "resting":
                    lf += 0.25 * np.exp(-0.5 * ((x - np.log10(3.0)) / 0.12) ** 2)
                rows.append(dict(subject=f"{k+1:02d}", condition=c, region=GLOBAL, scale_ms=int(sc), F=10 ** (lf - 3)))
    pd.DataFrame(rows).to_csv(path, index=False)


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    for bump in (False, True):
        p = op.join(d, f"fl_{bump}.csv"); synthetic(p, bump)
        F, s, subj = load(p); LF, SL, summ, tab = analyse(F, s, subj, n_boot=300)
        png, pdf = draw(F, s, subj, LF, SL, summ, op.join(d, f"fig_{bump}"), n_boot=300)
        g = tab[tab.contrast == "GEO minus Rest"].set_index("quantity")
        print(f"\n--- scenario: {'bump at 3 s' if bump else 'consistent slope difference'} ---")
        print("fit-range slope difference:", round(g.loc[f'slope over the fitting range {FIT_LO}-{FIT_HI} s', 'diff'], 3),
              "| curvature difference:", round(g.loc['quadratic coefficient (curvature) over 1-11.75 s', 'diff'], 4),
              "| local-slope difference at 3 s:", round(g.loc['local-slope difference at 3 s', 'diff'], 3),
              "| crossover (s):", round(g.loc['scale at which the mean F curves cross (s)', 'diff'], 2))
        print("figure written:", op.exists(png), op.exists(pdf), png)
        if not bump:
            assert abs(g.loc["scale at which the mean F curves cross (s)", "diff"] - 0.7) < 0.15
            assert g.loc[f"slope over the fitting range {FIT_LO}-{FIT_HI} s", "ci_lo"] > 0 and abs(g.loc["quadratic coefficient (curvature) over 1-11.75 s", "diff"]) < 0.02
        else:
            assert g.loc["local-slope difference at 3 s", "diff"] > 0.05
    print("selftest passed; last figure:", png)
    return png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--input", default="stage7_scale_results/fluctuation_long.csv")
    ap.add_argument("--out", default="figures"); ap.add_argument("--group", default=GLOBAL)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    F, s, subj = load(a.input, a.group)
    print(f"{len(subj)} participants, {len(s)} scales from {s[0] * 1000:.0f} ms to {s[-1]:.2f} s, group '{a.group}'")
    LF, SL, summ, tab = analyse(F, s, subj, a.n_boot)
    png, pdf = draw(F, s, subj, LF, SL, summ, a.out, a.n_boot)
    tab.to_csv(op.join(a.out, "dfa_fluctuation_summary.csv"), index=False)
    report(tab)
    print(f"\nWrote {png}, {pdf} and {a.out}/dfa_fluctuation_summary.csv")


if __name__ == "__main__":
    main()
