#!/usr/bin/env python
# coding: utf-8
"""
stage21_region_maps.py
======================

WHICH cortical regions drive the difference between subtraction (SUB) and memory (MEM) / music (MUSIC)?

Two complementary maps from the region rows of region_metrics_long.csv (each recording expressed relative to the same subject's
mean over the five states of that session; sessions averaged per subject for the univariate maps):

  1. Univariate maps. For every region and metric, the paired standardised difference (Hedges' g; POSITIVE = HIGHER IN THE FIRST-NAMED
     CONDITION, i.e. subtraction) over the 60 subjects for  SUB vs MEM,  SUB vs MUSIC,  SUB vs the other two tasks (mean of MEM and MUSIC)
     and, as a comparator, MEM vs MUSIC; Benjamini-Hochberg q across the 67 regions within each metric and problem.
  2. Single-region decoding. 'SUB vs the other tasks' is decoded from one region's metrics at a time (leave-subjects-out, balanced accuracy);
     a label-permutation null on the MAXIMUM accuracy across regions gives a family-wise p for every region.

--bandpower / --cov-set removes the effect of the band-power covariates (stage20) from every feature first (pooled linear regression), to see whether the
map survives removal of alpha and muscle power. Summaries by lobe and hemisphere are printed: a map concentrated in the temporal pole, inferior temporal and
frontal-pole / orbitofrontal regions (the cortex nearest the temporal and frontalis muscles) would point to muscle contamination, not cortical dynamics.
Regions are Desikan-Killiany parcels of a template head with a 10-mm grid and ~64 electrodes: values are mixtures from neighbouring sources (see the
resolution analysis), so the maps are descriptive.

Usage
-----
    python stage21_region_maps.py --input stage14_results/region_metrics_long.csv --out stage21_results
    python stage21_region_maps.py --bandpower stage20_results/bandpower_long.csv --cov-set alpha+muscle --tag adjusted
    python stage21_region_maps.py --n-perm 200 --scope first2 --no-figure
    python stage21_region_maps.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import stage15_ds004148_analysis as s15
import stage19_decoding as s19

LOBE = {"frontal": ["caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis",
                    "precentral", "rostralmiddlefrontal", "superiorfrontal", "frontalpole"],
        "parietal": ["inferiorparietal", "postcentral", "precuneus", "superiorparietal", "supramarginal"],
        "temporal": ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal", "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"],
        "occipital": ["cuneus", "lateraloccipital", "lingual", "pericalcarine"],
        "cingulate": ["caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate", "rostralanteriorcingulate"]}
BASE2LOBE = {r: l for l, rs in LOBE.items() for r in rs}
MUSCLE_PRONE = ["temporalpole", "inferiortemporal", "middletemporal", "frontalpole", "lateralorbitofrontal", "parsorbitalis", "entorhinal", "fusiform"]
PROBLEMS = {"SUB vs MEM": (["SUB"], ["MEM"]), "SUB vs MUSIC": (["SUB"], ["MUSIC"]), "SUB vs other tasks": (["SUB"], ["MEM", "MUSIC"]), "MEM vs MUSIC": (["MEM"], ["MUSIC"])}


def region_info(region):
    r = str(region)
    if r in ("label_1035", "label_2035"):
        return ("lh" if r == "label_1035" else "rh"), "insula", "insula"
    parts = r.split("_", 2)
    return (parts[1], BASE2LOBE.get(parts[2], "other"), parts[2]) if len(parts) == 3 and parts[0] == "ctx" else ("?", "other", r)


def hedges_g(d):
    n = len(d); sd = d.std(ddof=1)
    return float((1 - 3 / (4 * (n - 1) - 1)) * d.mean() / sd) if sd > 0 else np.nan


# ----------------------------------------------------------------------
def features(df, scope, metrics, cov=None, cov_cols=None):
    W = s19.build_features(df, scope, metrics, center=True)
    if cov is not None:                                    # pooled linear removal of the band-power covariates (descriptive maps; stage19 does it in-fold)
        Z = s19.covariate_matrix(cov, W.index, cov_cols).values
        Zc = np.column_stack([np.ones(len(Z)), Z]); B = np.linalg.lstsq(Zc, W.values, rcond=None)[0]
        W = pd.DataFrame(W.values - Zc @ B, index=W.index, columns=W.columns)
    return W


def univariate(W, metrics):
    Wm = W.groupby(level=["subject", "state"]).mean()      # sessions averaged
    rows = []
    for prob, (A, B) in PROBLEMS.items():
        a = pd.concat([Wm.xs(s, level="state") for s in A]).groupby(level=0).mean(); b = pd.concat([Wm.xs(s, level="state") for s in B]).groupby(level=0).mean()
        for col in W.columns:
            m, reg = col.split("|", 1); d = (a[col] - b[col]).dropna()
            t, p = sp.ttest_1samp(d, 0.0); hemi, lobe, base = region_info(reg)
            rows.append(dict(problem=prob, metric=m, region=reg, hemi=hemi, lobe=lobe, base=base, n=len(d), g=hedges_g(d), p=p))
    r = pd.DataFrame(rows)
    r["q"] = r.groupby(["problem", "metric"]).p.transform(lambda x: sp.false_discovery_control(np.clip(x.values, 1e-300, 1), method="bh"))
    return r


def single_region_decoding(W, metrics, n_perm=50, seed=0, C=1.0):
    """SUB vs the other tasks, one region at a time; family-wise p from the maximum accuracy over regions under label permutation within subject x session"""
    R = W[W.index.get_level_values("state").isin(["SUB", "MEM", "MUSIC"])]
    subj = R.index.get_level_values("subject").values; ses = R.index.get_level_values("session").values
    y = (R.index.get_level_values("state").values == "SUB").astype(int)
    regions = sorted({c.split("|", 1)[1] for c in R.columns})
    fl = list(GroupKFold(n_splits=10).split(np.arange(len(y)), groups=subj))
    cols = {r: [f"{m}|{r}" for m in metrics if f"{m}|{r}" in R.columns] for r in regions}
    Xs = {r: R[c].values for r, c in cols.items()}

    def acc_of(X, yy):
        pred = np.empty(len(yy), dtype=int)
        for tr, te in fl:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=500)); clf.fit(X[tr], yy[tr]); pred[te] = clf.predict(X[te])
        return 0.5 * (np.mean(pred[yy == 1] == 1) + np.mean(pred[yy == 0] == 0))
    obs = {r: acc_of(Xs[r], y) for r in regions}
    rng = np.random.default_rng(seed); grp = pd.Series(range(len(y))).groupby([subj, ses]).apply(list).values; maxnull = []
    for _ in range(n_perm):
        yp = y.copy()
        for g in grp:
            yp[g] = rng.permutation(y[g])
        maxnull.append(max(acc_of(Xs[r], yp) for r in regions))
    maxnull = np.array(maxnull)
    out = pd.DataFrame([dict(region=r, accuracy=obs[r], p_fwe=(1 + np.sum(maxnull >= obs[r])) / (1 + n_perm)) for r in regions])
    out[["hemi", "lobe", "base"]] = [region_info(r) for r in out.region]
    out.attrs["null_max_95"] = float(np.percentile(maxnull, 95))
    return out


def summarise(uni, dec):
    pd.set_option("display.width", 200)
    for prob in ("SUB vs MEM", "SUB vs MUSIC", "SUB vs other tasks", "MEM vs MUSIC"):
        u = uni[uni.problem == prob]
        s = u.groupby(["metric", "lobe"]).apply(lambda g: pd.Series(dict(regions=len(g), mean_g=g.g.mean(), n_sig_q05=int((g.q < .05).sum())))).reset_index()
        print(f"\n=== {prob}: mean standardised difference (g; positive = higher in the first-named condition) and number of regions with q < .05, by lobe ===")
        print(s.pivot_table(index="lobe", columns="metric", values=["mean_g", "n_sig_q05"]).round(2).to_string())
        top = u.reindex(u.g.abs().sort_values(ascending=False).index).head(8)[["metric", "region", "g", "q"]]
        print("   largest |g|:", "; ".join(f"{r.region.replace('ctx_', '')} [{r.metric}] g={r.g:+.2f} q={r.q:.3f}" for r in top.itertuples()))
    sig = uni[(uni.problem == "SUB vs other tasks") & (uni.q < .05)]
    mp = uni[uni.problem == "SUB vs other tasks"].assign(prone=lambda d: d.base.isin(MUSCLE_PRONE))
    print(f"\nSUB vs other tasks: {len(sig)} of {len(mp)} region x metric cells with q < .05; muscle-prone regions (temporal pole, inferior/middle temporal, frontal pole, "
          f"orbitofrontal, ...) hold {int(sig.base.isin(MUSCLE_PRONE).sum())} of them (they are {mp.prone.mean() * 100:.0f}% of all cells).")
    d = dec.sort_values("accuracy", ascending=False)
    print(f"\n=== single-region decoding, SUB vs the other tasks (balanced accuracy; chance 0.5; family-wise 95% null of the maximum = {dec.attrs.get('null_max_95', np.nan):.3f}) ===")
    print(d.head(10)[["region", "lobe", "accuracy", "p_fwe"]].round(3).to_string(index=False))
    print(f"regions with family-wise p < .05: {int((dec.p_fwe < .05).sum())} of {len(dec)}; by lobe:", dec[dec.p_fwe < .05].lobe.value_counts().to_dict())


# ----------------------------------------------------------------------
def draw(surfaces, tables, out, title_fmt, cmap_name, vmin, vmax, sig_fn, label, tag):
    """tables: list of (row_label, DataFrame[region, value, sig]); one row per table, four views per row"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_manuscript_figures as mf
    cmap = plt.get_cmap(cmap_name)
    fig, axes = plt.subplots(len(tables), 4, figsize=(11.5, 2.5 * len(tables) + 0.8), squeeze=False)
    order = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    for r_i, (row_label, T) in enumerate(tables):
        T = T.assign(region=T.region.map(mf.norm)).set_index("region")
        for c_i, (hemi, view) in enumerate(order):
            surf = surfaces[hemi]; bg = 0.80 - 0.14 * (surf["curv"] > 0); vcol = np.repeat(bg[:, None], 3, axis=1)
            for k in np.unique([x for x in surf["vkey"] if x is not None]):
                m = surf["vkey"] == k
                if k in T.index and np.isfinite(T.loc[k, "value"]):
                    rgb = np.array(cmap((T.loc[k, "value"] - vmin) / (vmax - vmin))[:3])
                    if not T.loc[k, "sig"]:
                        rgb = rgb * 0.38 + 0.62 * 0.97
                else:
                    rgb = np.array([0.93, 0.93, 0.96])
                vcol[m] = rgb
            mf.render_panel(axes[r_i, c_i], surf, hemi, view, vcol)
            if r_i == 0:
                axes[r_i, c_i].set_title(f"{'Left' if hemi == 'lh' else 'Right'} hemisphere, {view}", fontsize=9)
        axes[r_i, 0].text(-0.02, 0.5, row_label, transform=axes[r_i, 0].transAxes, ha="right", va="center", fontsize=9, weight="bold")
    fig.subplots_adjust(left=0.15, right=0.90, wspace=0.02, hspace=0.02, bottom=0.10, top=0.93)
    cax = fig.add_axes([0.925, 0.25, 0.013, 0.5])
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(vmin, vmax)), cax=cax).set_label(label, fontsize=9)
    fig.text(0.15, 0.015, "Saturated: " + title_fmt + "; washed out: not; light grey: no source voxel. Desikan-Killiany parcels; values are mixtures from neighbouring sources.", fontsize=7)
    path = op.join(out, f"fig_{tag}.png"); fig.savefig(path, dpi=200); plt.close(fig)
    return path


def figures(uni, dec, out, subjects_dir, metric, tag):
    import make_manuscript_figures as mf
    surfaces = mf.load_surfaces(mf._find_subjects_dir(subjects_dir))
    u = uni[uni.metric == metric]
    tabs = [(p, u[u.problem == p].assign(value=lambda d: d.g, sig=lambda d: d.q < .05)[["region", "value", "sig"]]) for p in ("SUB vs MEM", "SUB vs MUSIC", "SUB vs other tasks")]
    vmax = float(np.nanquantile(np.abs(u[u.problem.isin(["SUB vs MEM", "SUB vs MUSIC", "SUB vs other tasks"])].g), 0.98))
    p1 = draw(surfaces, tabs, out, "q < .05 across regions", "RdBu_r", -vmax, vmax, None, f"{metric}: standardised difference (g), subtraction minus other", f"regions_{tag}_{metric}")
    d = dec.assign(value=dec.accuracy, sig=dec.p_fwe < .05)[["region", "value", "sig"]]
    p2 = draw(surfaces, [("SUB vs other tasks\n(single-region decoding)", d)], out, "family-wise p < .05", "viridis", 0.5, max(0.65, float(dec.accuracy.max())), None, "balanced accuracy", f"regions_{tag}_decoding")
    return [p1, p2]


# ----------------------------------------------------------------------
def fake_surfaces(regions):
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(0); out = {}
    for hemi in ("lh", "rh"):
        P = rng.normal(size=(600, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True); P *= 70
        F = ConvexHull(P).simplices
        keys = [regions[(int((np.arctan2(p[1], p[0]) + np.pi) / (2 * np.pi) * len(regions)) % len(regions))] for p in P]
        out[hemi] = dict(coords=P, faces=F, curv=np.zeros(len(P)), vkey=np.array([k.replace("lh", hemi) for k in keys], dtype=object))
    return out


def selftest():
    import tempfile
    rng = np.random.default_rng(0); bases = ["temporalpole", "inferiortemporal", "frontalpole", "superiorfrontal", "precuneus", "cuneus", "supramarginal", "insula_x"][:7]
    regs = [f"ctx_{h}_{b}" for h in ("lh", "rh") for b in bases]; rows = []
    for i in range(40):
        tr = rng.normal(0, 1, (3, len(regs)))
        for si, ses in enumerate(("session1", "session2", "session3")):
            for st_ in ("EC", "EO", "SUB", "MEM", "MUSIC"):
                for k, r in enumerate(regs):
                    eff = 0.7 if (st_ == "SUB" and any(x in r for x in ("temporalpole", "inferiortemporal", "frontalpole"))) else 0.0     # SUB differs in 'muscle-prone' regions only
                    rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope="all", level="region", region=r, n_voxels=3,
                                     dfa_alpha=1 + tr[si, k] + eff + .5 * rng.normal(), hurst_H=.8 + .1 * tr[si, k] + .05 * eff + .05 * rng.normal()))
    df = pd.DataFrame(rows); metrics = ["dfa_alpha", "hurst_H"]
    W = features(df, "all", metrics); uni = univariate(W, metrics); dec = single_region_decoding(W, metrics, n_perm=20)
    summarise(uni, dec)
    sig = uni[(uni.problem == "SUB vs other tasks") & (uni.metric == "dfa_alpha") & (uni.q < .05)]
    print("\ncheck: significant regions for SUB vs other tasks (dfa_alpha):", sorted(set(sig.base)), "(expected: temporalpole, inferiortemporal, frontalpole)")
    assert set(sig.base) == {"temporalpole", "inferiortemporal", "frontalpole"}
    top = dec.sort_values("accuracy", ascending=False).head(6).base
    assert all(b in ("temporalpole", "inferiortemporal", "frontalpole") for b in top.head(6).tolist()[:6] if b)
    tmp = tempfile.mkdtemp(); import make_manuscript_figures as mf
    surfaces = fake_surfaces(regs)
    u = uni[uni.metric == "dfa_alpha"]
    p = draw(surfaces, [("SUB vs other tasks", u[u.problem == "SUB vs other tasks"].assign(value=lambda d: d.g, sig=lambda d: d.q < .05)[["region", "value", "sig"]])],
             tmp, "q < .05", "RdBu_r", -1, 1, None, "g", "test")
    print("figure drawn:", op.exists(p), p)
    assert op.exists(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage21_results"); ap.add_argument("--scope", default="all", choices=["all", "first2"])
    ap.add_argument("--metrics", default="persistence", choices=["persistence", "all"]); ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--bandpower", default=None); ap.add_argument("--cov-set", default="alpha+muscle", choices=["alpha", "muscle", "alpha+muscle", "all bands"])
    ap.add_argument("--tag", default="raw"); ap.add_argument("--subjects-dir", default=None); ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--figure-metric", default="dfa_alpha")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str}); os.makedirs(a.out, exist_ok=True)
    metrics = [m for m in (s15.METRICS if a.metrics == "persistence" else s15.ALL_METRICS) if m in df.columns and df[m].notna().mean() > .5]
    cov = cols = None
    if a.bandpower:
        import stage20_bandpower as s20
        cov = s20.covariate_table(pd.read_csv(a.bandpower, dtype={"subject": str, "session": str}), a.scope); cols = s20.COV_SETS[a.cov_set]
        print(f"removing {cols} from every feature before mapping")
    W = features(df, a.scope, metrics, cov, cols); uni = univariate(W, metrics); dec = single_region_decoding(W, metrics, a.n_perm)
    uni.to_csv(op.join(a.out, f"region_effects_{a.tag}_{a.scope}.csv"), index=False); dec.to_csv(op.join(a.out, f"region_decoding_{a.tag}_{a.scope}.csv"), index=False)
    summarise(uni, dec)
    if not a.no_figure:
        try:
            for p in figures(uni, dec, a.out, a.subjects_dir, a.figure_metric, f"{a.tag}_{a.scope}"):
                print("figure:", p)
        except Exception as e:
            print(f"[figure skipped: {type(e).__name__}: {str(e)[:150]}]  (the CSV tables were written)")
    print(f"\nWrote tables to {a.out}/")


if __name__ == "__main__":
    main()
