#!/usr/bin/env python3
"""Can activity be predicted from design features?

Cross-validated logistic regression over several pre-specified feature sets,
reporting mean +/- SD AUROC and AUPRC per model and the standardized
coefficients of the combined model.

Guards against leakage:
  * Every feature set is pre-specified. No feature is chosen by looking at its
    full-data AUROC.
  * Folds are grouped by `new_backbone_name` (StratifiedGroupKFold, 5 splits,
    seed 0). 946 of the 1,402 designs are reseq variants sharing only 456
    backbones; random folds would put near-identical sequences in both train
    and test.
  * The label and anything derived from it are excluded from every feature set.
  * Imputation and scaling are fit inside each training fold via a Pipeline,
    never on the full dataset.
"""
import json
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
# Primary label: ER_S2>4 == log2(ER) > 2 (author decision 2026-10-04).
# n = 33 actives on the full seed library.
PRIMARY = "ER_S2>4"

df = pd.read_csv(os.path.join(FEATURES, "master_features.csv"), low_memory=False)
df = df[df["active__" + PRIMARY].notna()].copy()
y = df["active__" + PRIMARY].astype(int).values
groups = df["new_backbone_name"].values
print("n = %d, actives = %d, prevalence = %.4f, backbones = %d"
      % (len(df), y.sum(), y.mean(), df.new_backbone_name.nunique()))

AAS = list("ACDEFGHIKLMNPQRSTVWY")
AA_COMP = ["aa_frac_" + a for a in AAS]

# The library structural metrics, plus ipSAE and the bound-vs-unbound RMSD.
# Pre-specified; not selected on performance.
LIBRARY_METRICS = ["pae_interaction", "plddt_binder", "RMSD_All_ChainA", "RMSD_NonDesignable",
         "RMSD_Designable", "Alpha_Helix_Percent", "Protein_Length", "RLA_score",
         "specific_contacts"]
ADDED = ["ipsae", "rmsd_holo_apo_backbone"]

# Four metrics specified in advance, not chosen on their observed AUROC.
NAMED4 = ["Alpha_Helix_Percent", "RMSD_NonDesignable", "pae_interaction", "ipsae"]

MODELS = {
    "a_aa_composition_only": AA_COMP,
    "b_bound_unbound_rmsd_only": ["rmsd_holo_apo_backbone"],
    "c_prespecified_four": NAMED4,
    "d_structural_all": LIBRARY_METRICS + ADDED,
    "e_structural_plus_composition": LIBRARY_METRICS + ADDED + AA_COMP,
    "f_active_site_contacts_only": ["specific_contacts"],
    "g_ipsae_only": ["ipsae"],
}

forbidden = [c for c in df.columns
             if "nrich" in c or "Count" in c or "RPM" in c or c.startswith("active__")]
for name, feats in MODELS.items():
    bad = set(feats) & set(forbidden)
    assert not bad, (name, bad)
    missing = [f for f in feats if f not in df.columns]
    assert not missing, (name, missing)
print("leakage guard: no label-derived column in any feature set "
      "(%d forbidden columns checked)" % len(forbidden))

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
splits = list(cv.split(df[AA_COMP].values, y, groups))

# persist the exact folds
fold_rows = []
for k, (tr, te) in enumerate(splits):
    for i in te:
        fold_rows.append({"design": df.design.iloc[i], "fold": k,
                          "backbone": df.new_backbone_name.iloc[i],
                          "active": int(y[i])})
folds_df = pd.DataFrame(fold_rows)
folds_df.to_csv(os.path.join(OUT_DIR, "cv_fold_indices.csv"), index=False)
print("\nfold sizes / actives per fold:")
for k, (tr, te) in enumerate(splits):
    print("  fold %d: n_test=%4d actives=%2d | train backbones=%3d test backbones=%3d | overlap=%d"
          % (k, len(te), int(y[te].sum()),
             len(set(groups[tr])), len(set(groups[te])),
             len(set(groups[tr]) & set(groups[te]))))
assert all(len(set(groups[tr]) & set(groups[te])) == 0 for tr, te in splits), \
    "backbone leaked across folds"
print("verified: zero backbone overlap between train and test in every fold")


def make_pipe():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=5000,
                                   solver="lbfgs", random_state=SEED)),
    ])


results, per_fold = [], []
oof = {}
for name, feats in MODELS.items():
    X = df[feats].values
    aurocs, auprcs = [], []
    oof_pred = np.full(len(df), np.nan)
    for k, (tr, te) in enumerate(splits):
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        p = pipe.predict_proba(X[te])[:, 1]
        oof_pred[te] = p
        a, b = roc_auc_score(y[te], p), average_precision_score(y[te], p)
        aurocs.append(a); auprcs.append(b)
        per_fold.append({"model": name, "fold": k, "n_test": len(te),
                         "n_active_test": int(y[te].sum()),
                         "auroc": round(a, 4), "auprc": round(b, 4)})
    oof[name] = oof_pred
    results.append({
        "model": name, "n_features": len(feats), "n": len(df),
        "n_active": int(y.sum()), "prevalence": round(float(y.mean()), 4),
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_std": round(float(np.std(aurocs)), 4),
        "auprc_mean": round(float(np.mean(auprcs)), 4),
        "auprc_std": round(float(np.std(auprcs)), 4),
        "auroc_oof": round(roc_auc_score(y, oof_pred), 4),
        "auprc_oof": round(average_precision_score(y, oof_pred), 4),
        "features": ";".join(feats),
    })

res = pd.DataFrame(results).sort_values("auroc_mean", ascending=False)
res.to_csv(os.path.join(OUT_DIR, "discrimination_results.csv"), index=False)
pd.DataFrame(per_fold).to_csv(os.path.join(OUT_DIR, "discrimination_results_per_fold.csv"), index=False)

print("\n=== cross-validated results (%d-fold StratifiedGroupKFold by backbone, seed=%d) ==="
      % (N_SPLITS, SEED))
print(res[["model", "n_features", "auroc_mean", "auroc_std",
           "auprc_mean", "auprc_std", "auroc_oof", "auprc_oof"]].to_string(index=False))

best_single = res[res.n_features == 1].sort_values("auroc_mean", ascending=False).iloc[0]
combined = res[res.model == "e_structural_plus_composition"].iloc[0]
print("\ncombined (%.4f +/- %.4f) vs best single-feature model %s (%.4f +/- %.4f): delta AUROC = %+.4f"
      % (combined.auroc_mean, combined.auroc_std, best_single.model,
         best_single.auroc_mean, best_single.auroc_std,
         combined.auroc_mean - best_single.auroc_mean))
print("prevalence baseline for AUPRC = %.4f" % y.mean())

# ------------------------------------------------- coefficients (full fit)
feats = MODELS["e_structural_plus_composition"]
pipe = make_pipe()
pipe.fit(df[feats].values, y)
coef = pipe.named_steps["clf"].coef_[0]
cdf = pd.DataFrame({"feature": feats, "coef_standardized": coef})
cdf["abs"] = cdf.coef_standardized.abs()
cdf = cdf.sort_values("abs", ascending=False)
cdf.drop(columns="abs").to_csv(os.path.join(OUT_DIR, "discrimination_coefficients.csv"), index=False)
print("\ntop 15 standardized coefficients (combined model, full-data fit):")
print(cdf.head(15)[["feature", "coef_standardized"]].to_string(index=False))

top = cdf.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 9))
colors = ["#c0392b" if v < 0 else "#2471a3" for v in top.coef_standardized]
ax.barh(top.feature, top.coef_standardized, color=colors)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Standardized logistic-regression coefficient\n"
              "(positive = associated with ER > 2)")
ax.set_title("Combined model coefficients\n"
             "bound-unbound RMSD + AA composition), full-data fit\n"
             "CV AUROC %.3f +/- %.3f  |  n=%d, %d active (%.1f%%)"
             % (combined.auroc_mean, combined.auroc_std, len(df), y.sum(), 100 * y.mean()),
             fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "discrimination_coefficients.png"), dpi=300, bbox_inches="tight")
print("\nwrote discrimination_coefficients.png (300 dpi)")

# ------------------------------------------------------- model comparison fig
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
r = res.sort_values("auroc_mean")
axes[0].barh(r.model, r.auroc_mean, xerr=r.auroc_std, color="#2471a3",
             error_kw={"ecolor": "0.3", "capsize": 3})
axes[0].axvline(0.5, color="k", ls="--", lw=1, label="chance")
axes[0].set_xlabel("CV AUROC (mean +/- SD over %d grouped folds)" % N_SPLITS)
axes[0].set_xlim(0.4, 0.8); axes[0].legend(frameon=False)
axes[0].set_title("Discrimination of ER > 2 by model")

r2 = res.sort_values("auprc_mean")
axes[1].barh(r2.model, r2.auprc_mean, xerr=r2.auprc_std, color="#148f77",
             error_kw={"ecolor": "0.3", "capsize": 3})
axes[1].axvline(y.mean(), color="k", ls="--", lw=1,
                label="prevalence baseline (%.4f)" % y.mean())
axes[1].set_xlabel("CV AUPRC (mean +/- SD)")
axes[1].legend(frameon=False)
axes[1].set_title("AUPRC vs prevalence baseline")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "discrimination_model_comparison.png"), dpi=300, bbox_inches="tight")
print("wrote discrimination_model_comparison.png (300 dpi)")

meta = {"seed": SEED, "n_splits": N_SPLITS, "cv": "StratifiedGroupKFold",
        "group": "new_backbone_name", "label": PRIMARY,
        "n": int(len(df)), "n_active": int(y.sum()),
        "prevalence": float(y.mean()),
        "sklearn_pipeline": "SimpleImputer(median) -> StandardScaler -> "
                            "LogisticRegression(l2, C=1.0, lbfgs, max_iter=5000)"}
with open(os.path.join(OUT_DIR, "discrimination_run_metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=2)
print("\nwrote discrimination_run_metadata.json")

