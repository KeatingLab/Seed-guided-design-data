#!/usr/bin/env python3
"""Do the Rosetta monomer score or ESM3dG improve discrimination?

Models built on the structural and composition features alone against the same
models plus the Rosetta monomer terms and the ESM3dG terms, under the CV design,
estimator and leakage guards of discrimination_logreg.py:
StratifiedGroupKFold(5, shuffle, seed 0) grouped by backbone, and
Pipeline(median impute -> standardize -> l2 logistic regression).

Rosetta energies of unrelaxed predicted structures are heavily right-skewed by
clashes, so every Rosetta feature is winsorized at the 1st/99th percentile - a
fixed, label-independent transform applied to the whole column.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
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
SEED, N_SPLITS, N_PERM = 0, 5, 500
PRIMARY = "ER_S2>4"

df = pd.read_csv(os.path.join(FEATURES, "master_features.csv"), low_memory=False)
assert df.design.is_unique and len(df) == 1402

ros = pd.read_csv(os.path.join(FEATURES, "rosetta_scores.csv"))
assert ros.design.is_unique and len(ros) == 1402
ROS_FEATS = ["rosetta_score_per_res", "rosetta_score_repacked_per_res"]
ROS_TERMS = [c for c in ros.columns if c.startswith("ros_") and c.endswith("_per_res")]
df = df.merge(ros[["design"] + ROS_FEATS + ROS_TERMS], on="design",
              how="inner", validate="one_to_one")
assert len(df) == 1402

HAS_ESM = os.path.exists(os.path.join(FEATURES, "esm3dg_scores.csv"))
ESM_FEATS, ESM_EXTRA = [], []
if HAS_ESM:
    esm = pd.read_csv(os.path.join(FEATURES, "esm3dg_scores.csv"))
    assert esm.design.is_unique and len(esm) == 1402
    keep = [c for c in ["esm3dg_mean", "esm3dg_aug_mean", "esm3dg_sd",
                        "esm3dg_aug_sd", "n_res_esm"] if c in esm.columns]
    df = df.merge(esm[["design"] + keep], on="design", how="left", validate="one_to_one")
    assert len(df) == 1402
    # ESM3dG_predict returns the per-residue MEAN dG; the domain-total dG is
    # that times the chain length. Both are tested, since which one is the
    # meaningful quantity is a modelling choice, not a given.
    if "n_res_esm" in df:
        df["esm3dg_total"] = df.esm3dg_mean * df.n_res_esm
        if "esm3dg_aug_mean" in df:
            df["esm3dg_aug_total"] = df.esm3dg_aug_mean * df.n_res_esm
    # model features: the two ensemble means only (the 6 per-checkpoint columns
    # are near-collinear and would just add variance)
    ESM_FEATS = [c for c in ["esm3dg_mean", "esm3dg_aug_mean"] if c in df.columns]
    ESM_EXTRA = [c for c in ["esm3dg_total", "esm3dg_aug_total", "esm3dg_sd"]
                 if c in df.columns]
print("esm3dg present:", HAS_ESM, "| model feats:", ESM_FEATS, "| extra:", ESM_EXTRA)


def winsorize(s, lo=0.01, hi=0.99):
    a, b = s.quantile(lo), s.quantile(hi)
    return s.clip(a, b)


for c in ROS_FEATS + ROS_TERMS:
    df[c + "_w"] = winsorize(df[c])
ROS_W = [c + "_w" for c in ROS_FEATS]
ROS_ALL_W = [c + "_w" for c in ROS_FEATS + ROS_TERMS]

d = df[df["active__" + PRIMARY].notna()].copy()
y = d["active__" + PRIMARY].astype(int).values
groups = d.new_backbone_name.values
print("n=%d actives=%d prevalence=%.4f" % (len(d), y.sum(), y.mean()))

AAS = list("ACDEFGHIKLMNPQRSTVWY")
AA = ["aa_frac_" + a for a in AAS]
LIBRARY_METRICS = ["pae_interaction", "plddt_binder", "RMSD_All_ChainA", "RMSD_NonDesignable",
         "RMSD_Designable", "Alpha_Helix_Percent", "Protein_Length", "RLA_score",
         "specific_contacts"]
ADDED = ["ipsae", "rmsd_holo_apo_backbone"]
STRUCT = LIBRARY_METRICS + ADDED

MODELS = {
    "composition_only": AA,
    "structural": STRUCT,
    "combined": STRUCT + AA,
    "rosetta_monomer_only": ROS_W,
    "rosetta_terms_only": ROS_ALL_W,
    "structural_plus_rosetta": STRUCT + ROS_W,
    "combined_plus_rosetta": STRUCT + AA + ROS_W,
}
if HAS_ESM:
    MODELS.update({
        "esm3dg_only": ESM_FEATS,
        "structural_plus_esm3dg": STRUCT + ESM_FEATS,
        "combined_plus_esm3dg": STRUCT + AA + ESM_FEATS,
        "combined_plus_both": STRUCT + AA + ROS_W + ESM_FEATS,
    })

forbidden = [c for c in d.columns if "nrich" in c or "Count" in c or "RPM" in c
             or c.startswith("active__")]
for nm, fs in MODELS.items():
    assert not (set(fs) & set(forbidden)), nm
    assert all(f in d.columns for f in fs), (nm, [f for f in fs if f not in d.columns])

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
splits = list(cv.split(np.zeros((len(d), 1)), y, groups))
assert all(not (set(groups[a]) & set(groups[b])) for a, b in splits)


def make_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=5000,
                                                solver="lbfgs", random_state=SEED))])


def cv_eval(X, yy):
    """Returns nan if any fold is degenerate (no positives in train or test),
    so that such permutations are dropped from the null rather than silently
    contributing nan / undefined AUROC."""
    au, ap = [], []
    for tr, te in splits:
        if yy[tr].sum() == 0 or yy[te].sum() == 0 or yy[te].sum() == len(te):
            return np.nan, np.nan, np.nan, np.nan
        p = make_pipe().fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(yy[te], p))
        ap.append(average_precision_score(yy[te], p))
    return np.mean(au), np.std(au), np.mean(ap), np.std(ap)


rows = []
for nm, fs in MODELS.items():
    X = d[fs].values
    a, asd, p, psd = cv_eval(X, y)
    rows.append({"model": nm, "n_features": len(fs),
                 "auroc_mean": round(float(a), 4), "auroc_std": round(float(asd), 4),
                 "auprc_mean": round(float(p), 4), "auprc_std": round(float(psd), 4),
                 "features": ";".join(fs)})
res = pd.DataFrame(rows)

base = {r.model: r.auroc_mean for r in res.itertuples()}
def delta(a, b):
    return round(base[a] - base[b], 4)
res["delta_vs_baseline"] = [
    delta("structural_plus_rosetta", "structural") if m == "structural_plus_rosetta"
    else delta("combined_plus_rosetta", "combined") if m == "combined_plus_rosetta"
    else (delta("structural_plus_esm3dg", "structural") if m == "structural_plus_esm3dg" and HAS_ESM
          else (delta("combined_plus_esm3dg", "combined") if m == "combined_plus_esm3dg" and HAS_ESM
                else (delta("combined_plus_both", "combined") if m == "combined_plus_both" and HAS_ESM
                      else np.nan)))
    for m in res.model]
res = res.sort_values("auroc_mean", ascending=False)
res.to_csv(os.path.join(OUT_DIR, "stability_feature_results.csv"), index=False)
print("\n=== extended models, primary label %s (prevalence %.4f) ===" % (PRIMARY, y.mean()))
print(res[["model", "n_features", "auroc_mean", "auroc_std", "auprc_mean",
           "delta_vs_baseline"]].to_string(index=False))

# single-feature AUROC for each new feature
sf_rows = []
for c in ROS_ALL_W + ESM_FEATS + ESM_EXTRA:
    s = d[c]
    ok = s.notna()
    if ok.sum() < 50 or s[ok].nunique() < 2:
        continue
    raw = roc_auc_score(y[ok.values], s[ok])
    direction = 1 if raw >= 0.5 else -1
    sf_rows.append({"feature": c, "auroc_oriented": round(max(raw, 1 - raw), 4),
                    "auroc_raw_as_given": round(raw, 4), "direction": direction,
                    "auprc": round(average_precision_score(y[ok.values], s[ok] * direction), 4),
                    "n": int(ok.sum())})
sfdf = pd.DataFrame(sf_rows).sort_values("auroc_oriented", ascending=False)
sfdf.to_csv(os.path.join(OUT_DIR, "stability_single_feature_auc.csv"), index=False)
print("\n=== single-feature discrimination of the added features ===")
print(sfdf.to_string(index=False))
print("(AUPRC baseline = %.4f)" % y.mean())

# permutation null for the best extended model
bb = pd.Series(y, index=groups).groupby(level=0).max()
rng = np.random.default_rng(SEED)
best = res.iloc[0].model
Xb = d[MODELS[best]].values
obs = base[best]
null = []
for _ in range(N_PERM):
    sh = bb.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    mp = dict(zip(bb.index, sh.values))
    yp = np.array([mp[g] for g in groups])
    if yp.sum() == 0:
        continue
    try:
        a, _, _, _ = cv_eval(Xb, yp)
        if not np.isnan(a):
            null.append(a)
    except Exception:
        pass
null = np.array(null, dtype=float)
null = null[~np.isnan(null)]
pv = (np.sum(null >= obs) + 1) / (len(null) + 1)
print("\npermutation null for best model (%s): observed %.4f | null %.4f +/- %.4f "
      "| %d valid perms | p = %.4f"
      % (best, obs, null.mean(), null.std(), len(null), pv))
pd.DataFrame([{"model": best, "observed_auroc": round(obs, 4),
               "null_mean": round(float(null.mean()), 4),
               "null_sd": round(float(null.std()), 4),
               "n_perm": len(null), "p_value": round(float(pv), 5)}]).to_csv(
    os.path.join(OUT_DIR, "stability_permutation_null.csv"), index=False)

# figure
fig, ax = plt.subplots(figsize=(10, 6))
r = res.sort_values("auroc_mean")
BASELINE = {"composition_only", "structural", "combined"}
colors = ["#2471a3" if m in BASELINE else "#148f77" for m in r.model]
ax.barh(r.model, r.auroc_mean, xerr=r.auroc_std, color=colors,
        error_kw={"ecolor": "0.3", "capsize": 3})
ax.axvline(0.5, color="k", ls="--", lw=1, label="chance")
ax.set_xlim(0.35, 0.85)
ax.set_xlabel("CV AUROC (mean +/- SD, %d grouped folds)" % N_SPLITS)
ax.set_title("Stability features against the baseline models\n%s: n = %d, %d active, prevalence %.4f"
             % (PRIMARY, len(d), y.sum(), y.mean()), fontsize=11)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "stability_feature_comparison.png"), dpi=300, bbox_inches="tight")
print("\nwrote stability_feature_comparison.png (300 dpi)")

