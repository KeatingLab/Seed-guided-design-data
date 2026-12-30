#!/usr/bin/env python3
"""Does per-position enrichment-ddG correlation strength track dynamic range?

For each DMS position, the Spearman correlation between measured log2 enrichment
and PottsMPNN-predicted ddGbind is compared against measures of how much room
that position had to vary - the SD and range of predicted ddGbind, and the SD
and mean of |dER|. Positions are also split at the median of each measure and
the two halves compared.

Upstream definitions are taken verbatim from
DMS_analysis/dms_potts_analysis.ipynb (cells 4, 6, 8, 20): variant parsing, the
`<position>_<wt><mut>` merge key, wildtype and synonymous rows forced to
ddG = 0, the -15 floor on log2_enrichment, per-position Spearman across all rows
at the position (n > 2), abs_delta_er relative to the position's wildtype, and
SELECTED_MODEL = potts_ft_bound_minus_unbound.
"""
import math
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

DMS_DIR = os.path.join(REPO, "DMS_analysis") + os.sep
OUT_DIR = os.path.join(SECTIONS, "dynamic_range", "outputs")

DMS_FILE = DMS_DIR + "db2_dms_results_flexible_smart_300bp.csv"
POTTS_FILE = DMS_DIR + "potts_ft_DB2_RelE_minus_db2_only.csv"
PDB_FILE = DMS_DIR + "DB2_RelE.pdb"

SELECTED_MODEL = "potts_ft_bound_minus_unbound"
selected_model_col = "potts_ddG_" + SELECTED_MODEL
DB2_SEQUENCE = ("SALEKALEELKKEFEGYDVRVITREQLTPEEIEALERLRELAWKAADGEEVDEEEARRLVERLKEALARIYAK")
ENRICHMENT_FLOOR = -15
SEED_POSITIONS = set(range(16, 23)) | set(range(42, 49))
INTERFACE_CUTOFF_A = 4.0
MIN_N = 3  # author's rule: len(pos_data) > 2


# ---------------------------------------------- author's parsing (verbatim)
def parse_dms_variant(variant_id):
    if variant_id == "DB2_DMS_WT":
        return None, None, None, True
    m = re.search(r"DB2_DMS_(\d+)([A-Z])([A-Z])", variant_id)
    if m:
        return int(m.group(1)), m.group(2), m.group(3), False
    return None, None, None, False


def extract_mutation_from_sequences(mutant_seq, wildtype_seq):
    m_parts, w_parts = mutant_seq.split(":"), wildtype_seq.split(":")
    if len(m_parts) != 2 or len(w_parts) != 2:
        return None, None, None
    m_db2, w_db2 = m_parts[0], w_parts[0]
    if len(m_db2) != len(w_db2):
        return None, None, None
    diffs = [(i + 1, w, m) for i, (m, w) in enumerate(zip(m_db2, w_db2)) if m != w]
    return diffs[0] if len(diffs) == 1 else (None, None, None)


dms_df = pd.read_csv(DMS_FILE)
dms_parsed = dms_df["variant_id"].apply(
    lambda x: pd.Series(parse_dms_variant(x),
                        index=["position", "wildtype", "mutant", "is_wildtype"]))
dms_df = pd.concat([dms_df, dms_parsed], axis=1)
dms_df["merge_key"] = dms_df.apply(
    lambda r: "%d_%s%s" % (int(r["position"]), r["wildtype"], r["mutant"])
    if pd.notna(r["position"]) else "wildtype", axis=1)

potts_df = pd.read_csv(POTTS_FILE)
potts_parsed = potts_df.apply(
    lambda r: pd.Series(extract_mutation_from_sequences(r["mutant"], r["wildtype"]),
                        index=["position", "wt_aa", "mut_aa"]), axis=1)
potts_df = pd.concat([potts_df, potts_parsed], axis=1)
potts_df = potts_df[potts_df["position"].notna()].copy()
potts_df["merge_key"] = potts_df.apply(
    lambda r: "%d_%s%s" % (int(r["position"]), r["wt_aa"], r["mut_aa"]), axis=1)

df = dms_df.merge(
    potts_df[["merge_key", "ddG_pred"]].rename(columns={"ddG_pred": selected_model_col}),
    on="merge_key", how="left")
mask_wt = df["is_wildtype"] | (df["wildtype"] == df["mutant"])
df.loc[mask_wt, selected_model_col] = 0.0
df["log2_enrichment"] = df["log2_enrichment"].clip(lower=ENRICHMENT_FLOOR)
print("merged rows: %d, with ddG: %d" % (len(df), int(df[selected_model_col].notna().sum())))

# WT reference per position (author's logic)
wt_er = (df[df["wildtype"] == df["mutant"]].set_index("position")["log2_enrichment"].to_dict())
if df["is_wildtype"].any():
    global_er = df.loc[df["is_wildtype"], "log2_enrichment"].iloc[0]
    for pos in range(1, len(DB2_SEQUENCE) + 1):
        wt_er.setdefault(pos, global_er)

non_wt = df[(df["wildtype"] != df["mutant"]) & df["position"].notna()].copy()
non_wt["position_int"] = non_wt["position"].astype(int)
non_wt["abs_delta_er"] = (non_wt["log2_enrichment"] - non_wt["position"].map(wt_er)).abs()
non_wt["abs_ddg"] = non_wt[selected_model_col].abs()

# ------------------------------------------- interface positions (author's)
interface_positions = set()
try:
    from Bio.PDB import PDBParser
    st = PDBParser(QUIET=True).get_structure("x", PDB_FILE)[0]
    A = [a for a in st["A"].get_atoms()]
    B = [a for a in st["B"].get_atoms()]
    bcoord = np.array([a.coord for a in B])
    for a in A:
        d = np.linalg.norm(bcoord - a.coord, axis=1)
        if (d <= INTERFACE_CUTOFF_A).any():
            interface_positions.add(a.get_parent().id[1])
    print("interface positions (<=%.1f A): %d" % (INTERFACE_CUTOFF_A, len(interface_positions)))
except Exception as exc:  # noqa: BLE001
    print("interface calc skipped:", exc)

# ------------------------------- per-position rho + dynamic-range measures
all_data = df.dropna(subset=["position"]).copy()
all_data["position_int"] = all_data["position"].astype(int)

rows = []
for pos in sorted(all_data["position_int"].unique()):
    pd_all = (all_data[all_data["position_int"] == pos]
              [["log2_enrichment", selected_model_col]].dropna())
    n = len(pd_all)
    rho = np.nan
    if n > 2:
        rho, _ = stats.spearmanr(pd_all["log2_enrichment"], pd_all[selected_model_col])
    ddg = pd_all[selected_model_col].values
    er = pd_all["log2_enrichment"].values
    sub = non_wt[non_wt["position_int"] == pos]
    rows.append({
        "position": pos,
        "wt_aa": DB2_SEQUENCE[pos - 1] if pos <= len(DB2_SEQUENCE) else "?",
        "n": n,
        "spearman_rho": rho,
        "abs_rho": abs(rho) if not np.isnan(rho) else np.nan,
        # dynamic range of the PREDICTOR
        "ddg_sd": ddg.std(ddof=1) if n > 1 else np.nan,
        "ddg_range": (ddg.max() - ddg.min()) if n else np.nan,
        "ddg_iqr": (np.percentile(ddg, 75) - np.percentile(ddg, 25)) if n else np.nan,
        "mean_abs_ddg": sub["abs_ddg"].dropna().mean(),
        # dynamic range of the EXPERIMENT
        "er_sd": er.std(ddof=1) if n > 1 else np.nan,
        "er_range": (er.max() - er.min()) if n else np.nan,
        "er_iqr": (np.percentile(er, 75) - np.percentile(er, 25)) if n else np.nan,
        "abs_der_sd": sub["abs_delta_er"].dropna().std(ddof=1),
        "abs_der_range": (sub["abs_delta_er"].max() - sub["abs_delta_er"].min())
        if len(sub) else np.nan,
        "mean_abs_der": sub["abs_delta_er"].dropna().mean(),
        "is_seed": pos in SEED_POSITIONS,
        "is_interface": pos in interface_positions,
    })

pos_df = pd.DataFrame(rows)
valid = pos_df[pos_df.abs_rho.notna()].copy()
print("positions: %d total, %d with rho (n>%d)" % (len(pos_df), len(valid), MIN_N - 1))

# ------------------------------------------------------ quantification
MEASURES = [
    ("ddg_sd", "SD of predicted ddGbind"),
    ("ddg_range", "range of predicted ddGbind"),
    ("ddg_iqr", "IQR of predicted ddGbind"),
    ("mean_abs_ddg", "mean |ddGbind|"),
    ("er_sd", "SD of log2 ER"),
    ("er_range", "range of log2 ER"),
    ("abs_der_sd", "SD of |dER|"),
    ("mean_abs_der", "mean |dER|"),
]

stat_rows = []
for col, label in MEASURES:
    sub = valid[[col, "abs_rho", "spearman_rho", "n"]].dropna()
    if len(sub) < 5:
        continue
    r_abs, p_abs = stats.spearmanr(sub[col], sub.abs_rho)
    r_sgn, p_sgn = stats.spearmanr(sub[col], sub.spearman_rho)
    # median split
    thr = sub[col].median()
    lo, hi = sub[sub[col] <= thr].abs_rho, sub[sub[col] > thr].abs_rho
    u, p_mw = stats.mannwhitneyu(hi, lo, alternative="two-sided")
    # control for n: does the measure just track how many mutations were assayed?
    r_n, p_n = stats.spearmanr(sub[col], sub["n"])
    stat_rows.append({
        "measure": col, "measure_label": label, "n_positions": len(sub),
        "spearman_vs_abs_rho": round(float(r_abs), 4), "p_vs_abs_rho": float("%.4g" % p_abs),
        "spearman_vs_signed_rho": round(float(r_sgn), 4), "p_vs_signed_rho": float("%.4g" % p_sgn),
        "median_split_threshold": round(float(thr), 4),
        "abs_rho_low_median": round(float(lo.median()), 4),
        "abs_rho_high_median": round(float(hi.median()), 4),
        "mannwhitney_p": float("%.4g" % p_mw),
        "spearman_measure_vs_n": round(float(r_n), 4), "p_measure_vs_n": float("%.4g" % p_n),
    })

stats_df = pd.DataFrame(stat_rows)
pos_df.to_csv(os.path.join(OUT_DIR, "per_position_dynamic_range.csv"), index=False)
stats_df.to_csv(os.path.join(OUT_DIR, "dynamic_range_correlations.csv"), index=False)

print("\n=== |rho| vs dynamic-range measures (across %d positions) ===" % len(valid))
print(stats_df[["measure_label", "n_positions", "spearman_vs_abs_rho", "p_vs_abs_rho",
                "abs_rho_low_median", "abs_rho_high_median", "mannwhitney_p",
                "spearman_measure_vs_n"]].to_string(index=False))

# ------------------------------------------------------------- figure
primary = [("ddg_sd", "SD of predicted $\\Delta\\Delta G_{bind}$"),
           ("ddg_range", "range of predicted $\\Delta\\Delta G_{bind}$"),
           ("abs_der_sd", "SD of |$\\Delta$ER|"),
           ("mean_abs_der", "mean |$\\Delta$ER| (effect magnitude)")]
fig, axes = plt.subplots(2, 4, figsize=(19, 9))

for j, (col, label) in enumerate(primary):
    ax = axes[0, j]
    sub = valid[[col, "abs_rho", "is_interface", "is_seed", "n"]].dropna()
    sc = ax.scatter(sub[col], sub.abs_rho, c=sub.n, cmap="viridis", s=38,
                    edgecolor="0.3", linewidth=0.4)
    if len(sub) > 2:
        z = np.polyfit(sub[col], sub.abs_rho, 1)
        xs = np.linspace(sub[col].min(), sub[col].max(), 50)
        ax.plot(xs, np.polyval(z, xs), "r--", lw=1.4)
    r = stats_df.loc[stats_df.measure == col, "spearman_vs_abs_rho"]
    p = stats_df.loc[stats_df.measure == col, "p_vs_abs_rho"]
    ax.set_xlabel(label)
    ax.set_ylabel("|Spearman $\\rho$| (ER vs $\\Delta\\Delta G$) per position")
    if len(r):
        ax.set_title("$\\rho_s$ = %.3f, p = %.3g  (n = %d positions)"
                     % (r.iloc[0], p.iloc[0], len(sub)), fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    if j == len(primary) - 1:
        plt.colorbar(sc, ax=ax, label="n variants at position")

    ax2 = axes[1, j]
    thr = sub[col].median()
    lo = sub[sub[col] <= thr].abs_rho.values
    hi = sub[sub[col] > thr].abs_rho.values
    bp = ax2.boxplot([lo, hi], labels=["low\n(<= median)", "high\n(> median)"],
                     patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], ["lavender", "slateblue"]):
        patch.set_facecolor(c)
    for i, arr in enumerate([lo, hi], start=1):
        ax2.scatter(np.random.normal(i, 0.055, len(arr)), arr, s=14,
                    color="0.25", alpha=0.65, zorder=3)
    pmw = stats_df.loc[stats_df.measure == col, "mannwhitney_p"]
    ax2.set_ylabel("|Spearman $\\rho$|")
    ax2.set_xlabel("Dynamic range: " + label)
    if len(pmw):
        ax2.set_title("Median split, Mann-Whitney p = %.3g" % pmw.iloc[0], fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)

fig.suptitle("Per-position correlation of enrichment with predicted "
             "$\\Delta\\Delta G_{bind}$, against dynamic range\n"
             "%s; Spearman per position across all variants (n > 2)"
             % SELECTED_MODEL, fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(OUT_DIR, "per_position_dynamic_range.png"), dpi=300, bbox_inches="tight")
print("\nwrote per_position_dynamic_range.png (300 dpi)")
print("wrote per_position_dynamic_range.csv (%d positions)" % len(pos_df))
print("wrote dynamic_range_correlations.csv")

