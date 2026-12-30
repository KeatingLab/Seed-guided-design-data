#!/usr/bin/env python3
"""Does ESM3dG explain the amino-acid-composition signal?

Amino-acid composition discriminates enriched designs while structural metrics
do not. One explanation is that composition proxies for a stability or
expression term, which this tests directly: how strongly ESM3dG tracks the
composition features that carry signal, whether it adds anything on top of
composition, and whether composition still works once ESM3dG is accounted for.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))

FEATURES = os.path.join(SECTIONS, "features", "outputs")
OUT_DIR = os.path.join(SECTIONS, "discrimination_models", "outputs")

SEED, N_SPLITS, PRIMARY = 0, 5, "ER_S2>4"

df = pd.read_csv(os.path.join(FEATURES, "master_features.csv"), low_memory=False)
esm = pd.read_csv(os.path.join(FEATURES, "esm3dg_scores.csv"))
df = df.merge(esm[["design", "esm3dg_mean", "esm3dg_aug_mean", "n_res_esm"]],
              on="design", how="inner", validate="one_to_one")
assert len(df) == 1402
d = df[df["active__" + PRIMARY].notna() & df.esm3dg_mean.notna()].copy()
y = d["active__" + PRIMARY].astype(int).values
groups = d.new_backbone_name.values
print("n=%d actives=%d prevalence=%.4f" % (len(d), y.sum(), y.mean()))

AAS = list("ACDEFGHIKLMNPQRSTVWY")
AA = ["aa_frac_" + a for a in AAS]

print("\n=== 1. ESM3dG vs the composition features that carry signal ===")
rows = []
for c in AA + ["aa_frac_hydrophobic", "aa_frac_aromatic", "aa_net_charge_per_res",
               "Alpha_Helix_Percent", "Protein_Length", "plddt_binder",
               "apo_chainA_plddt", "rmsd_holo_apo_backbone"]:
    if c not in d:
        continue
    r, p = stats.spearmanr(d.esm3dg_mean, d[c], nan_policy="omit")
    rows.append({"feature": c, "spearman_vs_esm3dg": round(float(r), 4),
                 "p": float("%.3g" % p)})
corr = pd.DataFrame(rows).reindex(
    pd.DataFrame(rows).spearman_vs_esm3dg.abs().sort_values(ascending=False).index)
print(corr.head(14).to_string(index=False))
corr.to_csv(os.path.join(OUT_DIR, "esm3dg_vs_composition_correlations.csv"), index=False)

print("\n=== 2. how much of ESM3dG is predictable from AA composition alone? ===")
X = d[AA].fillna(d[AA].median()).values
lin = LinearRegression().fit(X, d.esm3dg_mean.values)
r2 = lin.score(X, d.esm3dg_mean.values)
print("  linear R^2 of AA composition predicting ESM3dG (in-sample): %.4f" % r2)
resid = d.esm3dg_mean.values - lin.predict(X)
d["esm3dg_resid_vs_aa"] = resid
print("  AUROC of raw ESM3dG            : %.4f" % roc_auc_score(y, d.esm3dg_mean))
print("  AUROC of ESM3dG residual (AA removed): %.4f"
      % roc_auc_score(y, resid))

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
splits = list(cv.split(np.zeros((len(d), 1)), y, groups))


def make_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=5000,
                                                solver="lbfgs", random_state=SEED))])


def cv_eval(feats):
    X = d[feats].values
    au, ap = [], []
    for tr, te in splits:
        p = make_pipe().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(y[te], p))
        ap.append(average_precision_score(y[te], p))
    return float(np.mean(au)), float(np.std(au)), float(np.mean(ap))


print("\n=== 3. nested comparison (same folds) ===")
tests = {
    "AA composition only": AA,
    "ESM3dG only": ["esm3dg_mean", "esm3dg_aug_mean"],
    "AA + ESM3dG": AA + ["esm3dg_mean", "esm3dg_aug_mean"],
    "ESM3dG residual (AA removed) only": ["esm3dg_resid_vs_aa"],
}
out = []
for nm, fs in tests.items():
    a, s, p = cv_eval(fs)
    out.append({"model": nm, "n_features": len(fs), "cv_auroc": round(a, 4),
                "cv_auroc_sd": round(s, 4), "cv_auprc": round(p, 4)})
res = pd.DataFrame(out)
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT_DIR, "esm3dg_vs_composition_models.csv"), index=False)

aa = res.loc[res.model == "AA composition only", "cv_auroc"].iloc[0]
both = res.loc[res.model == "AA + ESM3dG", "cv_auroc"].iloc[0]
sd = res.loc[res.model == "AA + ESM3dG", "cv_auroc_sd"].iloc[0]
print("\ndelta (AA + ESM3dG) - (AA only) = %+.4f  (CV SD of the larger model = %.4f)"
      % (both - aa, sd))
print("AUPRC baseline = %.4f" % y.mean())

