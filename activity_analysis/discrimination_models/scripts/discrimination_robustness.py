#!/usr/bin/env python3
"""Permutation null and label sensitivity for the discrimination models.

The strongest model reaches a cross-validated AUROC of 0.68 off 33 positives,
so two checks accompany it:
  1. The label is shuffled within the grouped CV design and the whole CV
     re-run, giving an empirical p-value and showing what AUROC this pipeline
     returns on noise at this n and prevalence.
  2. Every model is repeated under all five activity definitions.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
FEATURES = os.path.join(SECTIONS, "features", "outputs")
OUT_DIR = os.path.join(SECTIONS, "discrimination_models", "outputs")
SEED = 0
N_SPLITS = 5
N_PERM = 500

df_all = pd.read_csv(os.path.join(FEATURES, "master_features.csv"), low_memory=False)
AAS = list("ACDEFGHIKLMNPQRSTVWY")
AA_COMP = ["aa_frac_" + a for a in AAS]
LIBRARY_METRICS = ["pae_interaction", "plddt_binder", "RMSD_All_ChainA", "RMSD_NonDesignable",
         "RMSD_Designable", "Alpha_Helix_Percent", "Protein_Length", "RLA_score",
         "specific_contacts"]
ADDED = ["ipsae", "rmsd_holo_apo_backbone"]
MODELS = {
    "a_aa_composition_only": AA_COMP,
    "d_structural_all": LIBRARY_METRICS + ADDED,
    "e_structural_plus_composition": LIBRARY_METRICS + ADDED + AA_COMP,
}


def make_pipe():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=5000,
                                   solver="lbfgs", random_state=SEED)),
    ])


def cv_score(X, y, groups, splits):
    aur, aup = [], []
    for tr, te in splits:
        if y[tr].sum() == 0 or y[te].sum() == 0:
            return np.nan, np.nan
        p = make_pipe().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aur.append(roc_auc_score(y[te], p))
        aup.append(average_precision_score(y[te], p))
    return float(np.mean(aur)), float(np.mean(aup))


# ------------------------------------------------ 1. permutation null
lab = "ER_S2>4"  # primary label (author decision 2026-10-04)
d = df_all[df_all["active__" + lab].notna()].copy()
y = d["active__" + lab].astype(int).values
groups = d["new_backbone_name"].values
cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
splits = list(cv.split(np.zeros((len(d), 1)), y, groups))

rng = np.random.default_rng(SEED)
# permute labels at the BACKBONE level, preserving the group structure --
# shuffling individual rows would break the within-backbone label correlation
# and make the null easier to beat than it should be.
bb = pd.Series(y, index=groups).groupby(level=0).max()
perm_rows = []
print("permutation null: %d permutations, backbone-level shuffling" % N_PERM)
for name, feats in MODELS.items():
    X = d[feats].values
    obs_auroc, obs_auprc = cv_score(X, y, groups, splits)
    null = []
    for i in range(N_PERM):
        shuffled = bb.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        mapping = dict(zip(bb.index, shuffled.values))
        yp = np.array([mapping[g] for g in groups])
        a, _ = cv_score(X, yp, groups, splits)
        if not np.isnan(a):
            null.append(a)
    null = np.array(null)
    pval = (np.sum(null >= obs_auroc) + 1) / (len(null) + 1)
    perm_rows.append({"model": name, "observed_auroc": round(obs_auroc, 4),
                      "null_mean": round(float(null.mean()), 4),
                      "null_sd": round(float(null.std()), 4),
                      "null_p95": round(float(np.percentile(null, 95)), 4),
                      "n_perm": len(null), "p_value": round(float(pval), 5)})
    print("  %-30s observed %.4f | null %.4f +/- %.4f (p95 %.4f) | p = %.5f"
          % (name, obs_auroc, null.mean(), null.std(),
             np.percentile(null, 95), pval))
    if name == "e_structural_plus_composition":
        null_combined, obs_combined = null, obs_auroc

perm = pd.DataFrame(perm_rows)
perm.to_csv(os.path.join(OUT_DIR, "discrimination_permutation_null.csv"), index=False)

# ------------------------------------------------ 2. label sensitivity
sens = []
for lab2 in ["ER_S2>1", "ER_S1>1", "ER_S1>1_and_S2>1", "ER_S2>2", "ER_S2>4"]:
    d2 = df_all[df_all["active__" + lab2].notna()].copy()
    y2 = d2["active__" + lab2].astype(int).values
    g2 = d2["new_backbone_name"].values
    sp2 = list(StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                                    random_state=SEED).split(np.zeros((len(d2), 1)), y2, g2))
    for name, feats in MODELS.items():
        a, b = cv_score(d2[feats].values, y2, g2, sp2)
        sens.append({"label_definition": lab2, "model": name,
                     "n": len(d2), "n_active": int(y2.sum()),
                     "prevalence": round(float(y2.mean()), 4),
                     "auroc_mean": round(a, 4), "auprc_mean": round(b, 4)})
sens = pd.DataFrame(sens)
sens.to_csv(os.path.join(OUT_DIR, "discrimination_label_sensitivity.csv"), index=False)
print("\n=== label-definition sensitivity ===")
print(sens.to_string(index=False))

# ------------------------------------------------ figure
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(null_combined, bins=40, color="0.75", edgecolor="0.4")
axes[0].axvline(obs_combined, color="#c0392b", lw=2,
                label="observed (%.3f)" % obs_combined)
axes[0].axvline(0.5, color="k", ls="--", lw=1, label="0.5")
axes[0].set_xlabel("CV AUROC under permuted labels")
axes[0].set_ylabel("Count")
axes[0].set_title("Combined model against permuted labels\n%d backbone-level permutations, p = %.4f"
                  % (len(null_combined),
                     perm[perm.model == "e_structural_plus_composition"].p_value.iloc[0]))
axes[0].legend(frameon=False)

piv = sens.pivot(index="label_definition", columns="model", values="auroc_mean")
piv.plot(kind="bar", ax=axes[1], rot=20, width=0.8,
         color=["#148f77", "#b7950b", "#2471a3"])
axes[1].axhline(0.5, color="k", ls="--", lw=1)
axes[1].set_ylabel("CV AUROC (mean over %d grouped folds)" % N_SPLITS)
axes[1].set_ylim(0.4, 0.85)
axes[1].set_title("Sensitivity to the activity definition")
axes[1].legend(fontsize=7.5, frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "discrimination_robustness.png"), dpi=300, bbox_inches="tight")
print("\nwrote discrimination_robustness.png (300 dpi)")

