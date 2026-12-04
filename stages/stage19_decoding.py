#!/usr/bin/env python
# coding: utf-8
"""
stage19_decoding.py
===================

Is there ANY information about the task in the region x metric profile, even if no single mean differs?
A multivariate test is more sensitive than 11 separate mean comparisons: two tasks may differ in the PATTERN of the
metrics across the 67 regions. A classifier is trained on some recordings and tested on others never seen in training.

Features  one vector per recording (subject, session, state): the metrics (columns) of the 67 cortical regions, from the
          region rows of region_metrics_long.csv. Each vector is expressed relative to the same subject's mean over the five
          states of that session (removes stable individual and session offsets; uses no labels).
Classifier standardised features + L2-regularised logistic regression (strong regularisation, --C).
Schemes   'subjects' : leave-subjects-out (GroupKFold, all sessions of a subject together) -> does the pattern generalise across people?
          'sessions' : train on two sessions, test on the held-out session (same people) -> is it reproducible within people over time?
Inference balanced accuracy with a 95% bootstrap CI over subjects, and a permutation p-value (labels shuffled within each
          subject x session, the same folds). Chance = 1 / number of classes.
Contrasts positive controls (EC vs EO should decode near perfectly), rest vs each task, the three task pairs and the 3-way task problem.
--by-metric repeats the task problems with one metric at a time (which metrics carry task information?).

Usage
-----
    pip install scikit-learn
    python stage19_decoding.py --input stage14_results/region_metrics_long.csv --out stage19_results
    python stage19_decoding.py --scope first2 --n-perm 500
    python stage19_decoding.py --input stage14_full/region_metrics_long.csv --by-metric        # with all 11 metrics
    python stage19_decoding.py selftest
"""

import argparse
import os
import os.path as op
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import stage15_ds004148_analysis as s15

PROBLEMS = {"control: EC vs EO": ["EC", "EO"], "EC vs SUB": ["EC", "SUB"], "EC vs MEM": ["EC", "MEM"], "EC vs MUSIC": ["EC", "MUSIC"],
            "SUB vs MEM": ["SUB", "MEM"], "SUB vs MUSIC": ["SUB", "MUSIC"], "MEM vs MUSIC": ["MEM", "MUSIC"], "3-way: SUB/MEM/MUSIC": ["SUB", "MEM", "MUSIC"]}
TASK_PROBLEMS = ["SUB vs MEM", "SUB vs MUSIC", "MEM vs MUSIC", "3-way: SUB/MEM/MUSIC"]


# ----------------------------------------------------------------------
def build_features(df, scope, metrics, center=True):
    d = df[df.scope == scope]
    if "level" in d.columns:
        d = d[(d.level == "region") | d.level.isna()]
    W = d.pivot_table(index=["subject", "session", "state"], columns="region", values=metrics, aggfunc="mean")
    W.columns = [f"{m}|{r}" for m, r in W.columns]
    W = W.loc[:, W.isna().mean() < 0.2]
    W = W.fillna(W.median())
    if center:
        W = W - W.groupby(level=["subject", "session"]).transform("mean")
    return W


class CovRemover(BaseEstimator, TransformerMixin):
    """removes the linear effect of covariates (the last columns of X) from the features (the first n_feat columns); fitted on the training fold only"""
    def __init__(self, n_feat):
        self.n_feat = n_feat

    def fit(self, X, y=None):
        F, Z = X[:, :self.n_feat], X[:, self.n_feat:]
        self.B_ = np.linalg.lstsq(np.column_stack([np.ones(len(Z)), Z]), F, rcond=None)[0]
        return self

    def transform(self, X):
        F, Z = X[:, :self.n_feat], X[:, self.n_feat:]
        return F - np.column_stack([np.ones(len(Z)), Z]) @ self.B_


def covariate_matrix(cov, index, cov_cols):
    """covariates aligned to the feature rows, centred within subject x session across the states (like the features) and z-scored"""
    Z = cov.set_index(["subject", "session", "state"])[cov_cols].loc[index]
    Z = Z - Z.groupby(level=["subject", "session"]).transform("mean")
    return (Z - Z.mean()) / Z.std(ddof=1)


def balanced_acc(y, p, classes):
    return float(np.mean([np.mean(p[y == c] == c) for c in classes if (y == c).any()]))


def folds(groups, sessions, scheme, n_splits=10):
    idx = np.arange(len(groups))
    if scheme == "subjects":
        return [(tr, te) for tr, te in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(idx, groups=groups)]
    return [(idx[sessions != s], idx[sessions == s]) for s in sorted(set(sessions))]


def cv_predict(X, y, fold_list, C, n_feat=None):
    pred = np.empty(len(y), dtype=object)
    for tr, te in fold_list:
        steps = ([CovRemover(n_feat)] if n_feat else []) + [StandardScaler(), LogisticRegression(C=C, max_iter=3000)]
        clf = make_pipeline(*steps)
        clf.fit(X[tr], y[tr]); pred[te] = clf.predict(X[te])
    return pred


def decode(W, states, scheme, C=0.01, n_perm=200, n_boot=1000, seed=0, Z=None):
    rng = np.random.default_rng(seed)
    R = W[W.index.get_level_values("state").isin(states)]
    subj = R.index.get_level_values("subject").values; ses = R.index.get_level_values("session").values
    y = R.index.get_level_values("state").values; X = R.values
    n_feat = None
    if Z is not None:
        n_feat = X.shape[1]; X = np.hstack([X, Z.loc[R.index].values])
    fl = folds(subj, ses, scheme)
    pred = cv_predict(X, y, fl, C, n_feat); acc = balanced_acc(y, pred, states)
    # bootstrap over subjects of the out-of-fold predictions
    us = np.unique(subj); by = {s: np.where(subj == s)[0] for s in us}
    boots = []
    for _ in range(n_boot):
        ii = np.concatenate([by[s] for s in rng.choice(us, len(us))]); boots.append(balanced_acc(y[ii], pred[ii], states))
    # permutation: shuffle labels within each subject x session
    grp = pd.Series(range(len(y))).groupby([subj, ses]).apply(list).values
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for g in grp:
            yp[g] = rng.permutation(y[g])
        null.append(balanced_acc(yp, cv_predict(X, yp, fl, C, n_feat), states))
    p = (1 + np.sum(np.array(null) >= acc)) / (1 + n_perm)
    return dict(n_samples=len(y), n_features=(n_feat or X.shape[1]), accuracy=acc, ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
                p_perm=float(p), chance=1.0 / len(states), null_95=float(np.percentile(null, 95)))


def run(df, scope="all", metrics=None, C=0.01, n_perm=200, by_metric=False, center=True, schemes=("subjects", "sessions"), cov=None, cov_cols=None, problems=None):
    metrics = metrics or [m for m in s15.ALL_METRICS if m in df.columns and df[m].notna().mean() > 0.5]
    rows = []
    sets = {"all metrics": metrics}
    if by_metric:
        sets.update({s15.LABEL.get(m, m): [m] for m in metrics})
    for name, ms in sets.items():
        W = build_features(df, scope, ms, center)
        Z = covariate_matrix(cov, W.index, cov_cols) if cov is not None else None
        for prob, states in PROBLEMS.items():
            if problems and prob not in problems:
                continue
            if name != "all metrics" and prob not in TASK_PROBLEMS:
                continue
            for sch in schemes:
                r = decode(W, states, sch, C, n_perm if name == "all metrics" else max(n_perm // 2, 50), Z=Z)
                rows.append(dict(scope=scope, feature_set=name, problem=prob, scheme=sch, covariates_removed=("+".join(cov_cols) if cov is not None else "none"), **r))
    return pd.DataFrame(rows)


def report(t):
    pd.set_option("display.width", 220)
    x = t.copy(); x["accuracy [95% CI]"] = x.apply(lambda r: f"{r.accuracy:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1)
    for fs, g in x.groupby("feature_set", sort=False):
        print(f"\n=== decoding, feature set: {fs} (balanced accuracy; chance = 0.5, or 0.333 for the 3-way problem) ===")
        cols = ["problem", "scheme"] + (["covariates_removed"] if "covariates_removed" in g.columns else []) + ["n_samples", "n_features", "accuracy [95% CI]", "null_95", "p_perm"]
        print(g.sort_values(["problem", "scheme"], kind="stable")[cols].round(3).to_string(index=False))
    print("\nReading: above chance with a permutation p < .05 shows that the tasks differ in the metric PATTERN, even if no mean differs. At chance, the CI's upper bound "
          "says how much information could still be hiding (e.g. an upper bound of 0.58 rules out accuracies above 58%). 'subjects' tests generalisation across people, "
          "'sessions' reproducibility within people over time. The control (EC vs EO) must be near 1; if it is not, the features are inadequate.")


def selftest():
    rng = np.random.default_rng(0); rows = []
    regs = [f"r{k}" for k in range(20)]
    for i in range(40):
        tr = rng.normal(0, 1, (3, 20))
        for ses_i, ses in enumerate(("session1", "session2", "session3")):
            for st_ in ("EC", "EO", "SUB", "MEM", "MUSIC"):
                eff = np.zeros(20)
                if st_ == "EO": eff += 1.2
                if st_ == "MUSIC": eff[:5] += 0.6                      # a weak pattern in 5 of 20 regions
                for k, r in enumerate(regs):
                    rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope="all", level="region", region=r, n_voxels=3,
                                     dfa_alpha=1 + tr[ses_i, k] + eff[k] + .5 * rng.normal(), hurst_H=.8 + .1 * tr[ses_i, k] + .1 * eff[k] + .05 * rng.normal()))
    t = run(pd.DataFrame(rows), "all", n_perm=30)
    report(t)
    g = lambda p, s: t[(t.problem == p) & (t.scheme == s)].iloc[0]
    print(f"\ncheck: EC vs EO {g('control: EC vs EO', 'subjects').accuracy:.2f} (expect ~1) | SUB vs MEM {g('SUB vs MEM', 'subjects').accuracy:.2f} (expect ~0.5) | "
          f"SUB vs MUSIC {g('SUB vs MUSIC', 'subjects').accuracy:.2f} (expect > 0.5)")
    assert g("control: EC vs EO", "subjects").accuracy > .95 and g("SUB vs MUSIC", "subjects").accuracy > g("SUB vs MEM", "subjects").accuracy


def selftest_covariates():
    """SUB vs MUSIC separable ONLY through a muscle-like covariate; SUB vs MEM separable through an independent pattern"""
    rng = np.random.default_rng(1); rows, crow = [], []
    regs = [f"r{k}" for k in range(20)]; load = np.zeros(20); load[:8] = 1.0
    for i in range(40):
        tr = rng.normal(0, 1, (3, 20))
        for si, ses in enumerate(("session1", "session2", "session3")):
            for st_ in ("EC", "EO", "SUB", "MEM", "MUSIC"):
                mu = (1.0 if st_ == "MUSIC" else 0.0) + 0.3 * rng.normal()
                ind = np.zeros(20)
                if st_ == "MEM": ind[10:15] = 0.9
                for k, r in enumerate(regs):
                    rows.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, scope="all", level="region", region=r, n_voxels=3,
                                     dfa_alpha=1 + tr[si, k] + 0.9 * mu * load[k] + ind[k] + .5 * rng.normal(), hurst_H=.8 + .05 * rng.normal()))
                crow.append(dict(subject=f"{i+1:02d}", session=ses, state=st_, hf_muscle_peripheral=mu, alpha_posterior=rng.normal()))
    df, cov = pd.DataFrame(rows), pd.DataFrame(crow)
    probs = ["SUB vs MEM", "SUB vs MUSIC"]
    t0 = run(df, "all", n_perm=20, problems=probs, schemes=("subjects",))
    t1 = run(df, "all", n_perm=20, problems=probs, schemes=("subjects",), cov=cov, cov_cols=["hf_muscle_peripheral"])
    g = lambda t, p: t[t.problem == p].iloc[0].accuracy
    print(f"covariate-removal test: SUB vs MUSIC {g(t0, 'SUB vs MUSIC'):.2f} -> {g(t1, 'SUB vs MUSIC'):.2f} (expect high -> ~0.5); SUB vs MEM {g(t0, 'SUB vs MEM'):.2f} -> {g(t1, 'SUB vs MEM'):.2f} (expect high -> still high)")
    assert g(t0, "SUB vs MUSIC") > .85 and g(t1, "SUB vs MUSIC") < .65 and g(t1, "SUB vs MEM") > .8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--input", default="stage14_results/region_metrics_long.csv")
    ap.add_argument("--out", default="stage19_results"); ap.add_argument("--scope", default="all", choices=["all", "first2"])
    ap.add_argument("--C", type=float, default=0.01); ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--by-metric", action="store_true"); ap.add_argument("--no-center", action="store_true")
    ap.add_argument("--bandpower", default=None, help="bandpower_long.csv from stage20: remove band-power covariates inside each training fold")
    ap.add_argument("--cov-set", default="alpha+muscle", choices=["alpha", "muscle", "alpha+muscle", "all bands"])
    ap.add_argument("--compare", action="store_true", help="run without AND with covariate removal and print both")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(); selftest_covariates(); return
    df = pd.read_csv(a.input, dtype={"subject": str, "session": str})
    os.makedirs(a.out, exist_ok=True)
    if a.bandpower:
        import stage20_bandpower as s20
        bp = pd.read_csv(a.bandpower, dtype={"subject": str, "session": str}); cov = s20.covariate_table(bp, a.scope); cols = s20.COV_SETS[a.cov_set]
        parts = ([run(df, a.scope, None, a.C, a.n_perm, a.by_metric, not a.no_center)] if a.compare else [])
        parts.append(run(df, a.scope, None, a.C, a.n_perm, a.by_metric, not a.no_center, cov=cov, cov_cols=cols))
        t = pd.concat(parts, ignore_index=True)
    else:
        t = run(df, a.scope, None, a.C, a.n_perm, a.by_metric, not a.no_center)
    t.to_csv(op.join(a.out, f"decoding_{a.scope}.csv"), index=False)
    report(t); print(f"\nWrote {a.out}/decoding_{a.scope}.csv")


if __name__ == "__main__":
    main()
