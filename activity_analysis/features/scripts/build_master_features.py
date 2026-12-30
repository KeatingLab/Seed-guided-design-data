#!/usr/bin/env python3
"""Master feature table, and per-feature AUROC / AUPRC against each label.

Assembles one row per design from the library table, the AF3 analysis table,
ipSAE, and amino-acid composition features derived from the design sequence,
then scores each feature's discrimination of active from inactive under each
candidate activity cutoff and draws the ROC and precision-recall curves for the
library metric set.

Joins on the full design name only, never a backbone or base name, and asserts
row count and uniqueness after every merge. Many designs share a backbone
prefix, so a join on anything shorter than the full name silently fans out.

Outputs, into the sibling outputs/ directory:
  master_features.csv        1,402 x 102
  feature_auc.csv            one row per (label definition, feature)
  feature_roc_pr_curves.png  ROC and PR panels, 300 dpi
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, precision_recall_curve,
                             roc_auc_score, average_precision_score)

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

OUT_DIR = os.path.join(SECTIONS, "features", "outputs")
FEATURES = OUT_DIR
LIB = os.path.join(REPO, "library_analysis", "library_data.csv")
AF3 = os.path.join(SECTIONS, "input_data", "af3_analysis_merged.csv")
IPSAE = os.path.join(FEATURES, "ipsae_af3_holo_pae10_dist15.csv")

KEY = "design"
AAS = list("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AVILMFWC")
AROMATIC = set("FWY")
POSITIVE = set("KR")
NEGATIVE = set("DE")

# ---------------------------------------------------------------- load + join
lib = pd.read_csv(LIB, low_memory=False)
af3 = pd.read_csv(AF3, low_memory=False)
ips = pd.read_csv(IPSAE)

assert lib.new_structure_name.is_unique and len(lib) == 1402
assert af3.name.is_unique and len(af3) == 1402
assert ips.name.is_unique and len(ips) == 1402

lib = lib.rename(columns={"new_structure_name": KEY})
af3 = af3.rename(columns={"name": KEY})
ips = ips.rename(columns={"name": KEY})

af3_cols = [KEY, "rmsd_holo_apo_backbone", "ipae_all", "ipae_designable",
            "holo_iptm", "holo_ptm", "holo_chainA_plddt", "apo_chainA_plddt",
            "holo_mean_plddt", "apo_mean_plddt", "num_designable_residues",
            "holo_chainA_fraction_disordered_rasa", "apo_chainA_fraction_disordered_rasa"]
ips_cols = [KEY, "ipsae", "ipsae_d0chn", "ipsae_d0dom", "pdockq", "pdockq2", "lis"]

df = lib.merge(af3[af3_cols], on=KEY, how="inner", validate="one_to_one")
assert len(df) == 1402, len(df)
df = df.merge(ips[ips_cols], on=KEY, how="inner", validate="one_to_one")
assert len(df) == 1402, len(df)
assert df[KEY].is_unique

# ------------------------------------------------------------ AA composition
pep = df.Peptide.fillna("")
for aa in AAS:
    df["aa_frac_" + aa] = [(s.count(aa) / len(s)) if len(s) else np.nan for s in pep]


def frac_of(seq, group):
    if not len(seq):
        return np.nan
    return sum(1 for ch in seq if ch in group) / len(seq)


df["aa_frac_hydrophobic"] = [frac_of(s, HYDROPHOBIC) for s in pep]
df["aa_frac_aromatic"] = [frac_of(s, AROMATIC) for s in pep]
df["aa_frac_positive"] = [frac_of(s, POSITIVE) for s in pep]
df["aa_frac_negative"] = [frac_of(s, NEGATIVE) for s in pep]
df["aa_net_charge_per_res"] = df.aa_frac_positive - df.aa_frac_negative

# ------------------------------------------------------------------- labels
LABELS = {
    "ER_S2>1": df.Enrichment_S2 > 1,
    "ER_S1>1": df.Enrichment_S1 > 1,
    "ER_S1>1_and_S2>1": (df.Enrichment_S1 > 1) & (df.Enrichment_S2 > 1),
    "ER_S2>2": df.Enrichment_S2 > 2,
    "ER_S2>4": df.Enrichment_S2 > 4,            # log2(ER) > 2
}
PRIMARY = "ER_S2>4"
# designs with no NGS data (undetected in the naive library) are dropped rather
# than treated as inactive
has_ngs = df.Enrichment_S2.notna() & df.Enrichment_S1.notna()
df["has_ngs"] = has_ngs
for name, mask in LABELS.items():
    df["active__" + name] = np.where(has_ngs, mask.astype(float), np.nan)

df.to_csv(os.path.join(FEATURES, "master_features.csv"), index=False)
print("wrote master_features.csv:", df.shape)

# --------------------------------------------------- feature specification
# direction: +1 = larger is expected to be MORE active; -1 = smaller is.
# "a_priori" = sign fixed from physical expectation before looking at the data.
SPEC = [
    ("pae_interaction",       "ipAE (AF2-IG, interface PAE)",             -1, "a_priori"),
    ("plddt_binder",          "pLDDT binder (AF2-IG, in-complex)",        +1, "a_priori"),
    ("RMSD_All_ChainA",       "RMSD full design (chain A backbone)",      -1, "a_priori"),
    ("RMSD_NonDesignable",    "RMSD seeds (non-designable)",              -1, "a_priori"),
    ("RMSD_Designable",       "RMSD scaffold (designable)",               -1, "a_priori"),
    ("Alpha_Helix_Percent",   "alpha-helix %",                            +1, "a_priori"),
    ("Protein_Length",        "binder length",                          None, "data_driven"),
    ("RLA_score",             "RLA score",                                +1, "a_priori"),
    ("specific_contacts",     "active-site contacts",                     +1, "a_priori"),
    ("ipsae",                 "ipSAE (AF3 holo) [ADDED]",                   +1, "a_priori"),
    ("rmsd_holo_apo_backbone", "bound-unbound RMSD (AF3) [ADDED]",          -1, "a_priori"),
]
EXTRA = [
    ("ipae_all",              "ipAE all (AF3)",                           -1, "a_priori"),
    ("ipae_designable",       "ipAE designable (AF3)",                    -1, "a_priori"),
    ("holo_iptm",             "ipTM (AF3 holo)",                          +1, "a_priori"),
    ("holo_chainA_plddt",     "pLDDT binder (AF3, in-complex)",           +1, "a_priori"),
    ("apo_chainA_plddt",      "pLDDT binder (AF3, monomer alone)",        +1, "a_priori"),
    ("pdockq",                "pDockQ (AF3 holo)",                        +1, "a_priori"),
    ("lis",                   "LIS (AF3 holo)",                           +1, "a_priori"),
    ("total_contacts",        "total contacts",                           +1, "a_priori"),
]
AA_FEATS = [("aa_frac_" + a, "AA fraction %s" % a, None, "data_driven") for a in AAS] + [
    ("aa_frac_hydrophobic", "AA fraction hydrophobic", None, "data_driven"),
    ("aa_frac_aromatic", "AA fraction aromatic", None, "data_driven"),
    ("aa_frac_positive", "AA fraction K/R", None, "data_driven"),
    ("aa_frac_negative", "AA fraction D/E", None, "data_driven"),
    ("aa_net_charge_per_res", "net charge per residue", None, "data_driven"),
]

ALL_FEATS = [(c, l, d, s, "library_metrics") for c, l, d, s in SPEC] + \
            [(c, l, d, s, "added_metrics") for c, l, d, s in EXTRA] + \
            [(c, l, d, s, "aa_composition") for c, l, d, s in AA_FEATS]


def auc_row(col, label, direction, src, group, y, x):
    ok = x.notna() & y.notna()
    xx, yy = x[ok].astype(float), y[ok].astype(int)
    if yy.nunique() < 2 or xx.nunique() < 2:
        return None
    auroc_raw = roc_auc_score(yy, xx)
    d = direction
    flipped_by_data = False
    if d is None:
        d = 1 if auroc_raw >= 0.5 else -1
        flipped_by_data = True
    s = xx * d
    return {
        "feature": col, "feature_label": label, "group": group,
        "direction": d, "direction_source": src,
        "oriented_by_data": flipped_by_data,
        "auroc_raw_as_given": round(auroc_raw, 4),
        "auroc": round(roc_auc_score(yy, s), 4),
        "auprc": round(average_precision_score(yy, s), 4),
        "n": int(len(yy)), "n_active": int(yy.sum()),
        "prevalence": round(float(yy.mean()), 4),
        "mean_active": round(float(xx[yy == 1].mean()), 4),
        "mean_inactive": round(float(xx[yy == 0].mean()), 4),
    }


rows = []
for lab_name in LABELS:
    y = df["active__" + lab_name]
    for col, label, direction, src, group in ALL_FEATS:
        r = auc_row(col, label, direction, src, group, y, df[col])
        if r:
            r["label_definition"] = lab_name
            r["is_primary_label"] = (lab_name == PRIMARY)
            rows.append(r)

auc = pd.DataFrame(rows)
front = ["label_definition", "is_primary_label", "feature", "feature_label", "group",
         "auroc", "auprc", "prevalence", "direction", "direction_source",
         "oriented_by_data", "auroc_raw_as_given", "n", "n_active",
         "mean_active", "mean_inactive"]
auc = auc[front].sort_values(["label_definition", "auroc"], ascending=[True, False])
auc.to_csv(os.path.join(FEATURES, "feature_auc.csv"), index=False)
print("wrote feature_auc.csv:", auc.shape)

prim = auc[auc.label_definition == PRIMARY]
print("\n=== primary label %s : n=%d actives=%d prevalence=%.4f ===" % (
    PRIMARY, prim.n.iloc[0], prim.n_active.iloc[0], prim.prevalence.iloc[0]))
print(prim[prim.group == "library_metrics"][["feature_label", "auroc", "auprc", "direction",
                                   "oriented_by_data"]].to_string(index=False))
print("\ntop 12 AA-composition features:")
print(prim[prim.group == "aa_composition"].head(12)[
    ["feature_label", "auroc", "auprc", "direction"]].to_string(index=False))
print("\nextras:")
print(prim[prim.group == "extra"][["feature_label", "auroc", "auprc"]].to_string(index=False))

# ------------------------------------------------------------------- figure
y = df["active__" + PRIMARY]
prevalence = float(y.dropna().mean())
feats = [f for f in SPEC]
cmap = plt.get_cmap("tab20")

fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
ax1, ax2 = axes

order = (prim[prim.group == "library_metrics"].sort_values("auroc", ascending=False)
         .feature.tolist())
lookup = {c: (l, d) for c, l, d, s in feats}

for i, col in enumerate(order):
    label, direction = lookup[col]
    r = prim[prim.feature == col].iloc[0]
    d = r.direction
    ok = df[col].notna() & y.notna()
    yy = y[ok].astype(int)
    s = df.loc[ok, col].astype(float) * d
    fpr, tpr, _ = roc_curve(yy, s)
    ax1.plot(fpr, tpr, color=cmap(i), lw=1.7,
             label="%s (%.3f)" % (label, r.auroc))
    pr, rc, _ = precision_recall_curve(yy, s)
    ax2.plot(rc, pr, color=cmap(i), lw=1.7,
             label="%s (%.3f)" % (label, r.auprc))

ax1.plot([0, 1], [0, 1], "k--", lw=1, label="chance (0.500)")
ax1.set_xlabel("False positive rate")
ax1.set_ylabel("True positive rate")
ax1.set_title("ROC\n"
              "active = %s  (n=%d, %d active)" % (PRIMARY, int(y.notna().sum()), int(y.sum())))
ax1.legend(fontsize=7.5, loc="lower right", frameon=False)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

ax2.axhline(prevalence, color="k", ls="--", lw=1,
            label="prevalence baseline (%.4f)" % prevalence)
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_title("Precision-recall\n"
              "AUPRC must be read against prevalence = %.4f (%.2f%%)"
              % (prevalence, 100 * prevalence))
ax2.legend(fontsize=7.5, loc="upper right", frameon=False)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, max(0.35, prevalence * 6))

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("Single-feature discrimination of active designs",
             fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "feature_roc_pr_curves.png"), dpi=300, bbox_inches="tight")
print("\nwrote feature_roc_pr_curves.png (300 dpi)")
print("prevalence stated on PR panel: %.4f" % prevalence)

