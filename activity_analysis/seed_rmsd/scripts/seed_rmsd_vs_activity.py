#!/usr/bin/env python3
"""Seed RMSD against enrichment, for every design carrying both.

A joint plot: seed backbone RMSD on x, ER on y, points coloured by ipAE,
marginal count histograms on both axes, the five characterised binders ringed
and labelled, and dashed guides at the activity cutoff and the seed-RMSD bound.
The per-design table behind it is written alongside.

`RMSD_NonDesignable` is the backbone (N, CA, C) RMSD of the non-designable
(seed) residues of chain A between the RFdiffusion backbone and the AF2
initial-guess model. It is independently superimposed, so it measures deviation
of the seed geometry rather than docking-pose accuracy.

Guides are drawn at ER > 2 and at 3.3 A. The design that sets the maximum seed
RMSD among actives is DB3, at 3.218 A, and it is active under both the ER > 1
and the ER > 2 cutoff, so "< 3.3 A" holds under either; per-cutoff numbers are
in seed_rmsd_threshold.py.

Design-name matching uses `normalize_for_matching`, verbatim from
library_analysis.ipynb, and asserts exactly one hit per binder: many designs
share a backbone prefix, so a looser match would pick up siblings.
"""
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

LIB = os.path.join(REPO, "library_analysis", "library_data.csv")
OUT_DIR = os.path.join(SECTIONS, "seed_rmsd", "outputs")

ER_CUT = 2.0
RMSD_BOUND = 3.3

LABEL_SIZE = 26
TICK_SIZE = 22
HIST_COLOR = "lightblue"
ACCENT = "red"

# verbatim from library_analysis.ipynb cell 4
TARGET_STRUCTURES = [
    "S10_4FXE_3312_13_95_0001_0001_m_4FXE_14395_200_248_0001_0001_m_combined_0_dldesign_0_af2pred",
    "S9_4FXE_19800_130_232_0001_0001_m_4FXE_14423_1003_1126_0001_0001_m_combined_0_dldesign_4_af2pred",
    "S11_4FXE_1226_54_24_0001_0001_m_4FXE_2307_203_251_0001_0001_m_combined_3_dldesign_1_af2pred",
    "S6_4FXE_12201_273_348_0001_0001_m_4FXE_10940_224_349_0001_0001_m_combined_0_dldesign_1_af2pred",
    "S9_4FXE_22415_5_75_0001_0001_m_4FXE_14395_200_248_0001_0001_m_combined_0_dldesign_1_af2pred",
]
TARGET_LABELS = ["DB1", "DB2", "DB3", "DB4", "DB5"]
TARGET_COLORS = {"DB1": "lightblue", "DB2": "orange", "DB3": "lightgreen",
                 "DB4": "plum", "DB5": "tomato"}
# label offsets in points, matched by eye
# DB4 (ER 6.62) and DB5 (ER 7.32) sit only 0.7 units apart on an axis spanning
# ~23 units, so their labels are pushed in opposite directions to separate them
DB_OFFSET = {"DB1": (-80, 0), "DB2": (-74, -36), "DB3": (36, 14),
             "DB4": (44, -20), "DB5": (44, 18)}


def normalize_for_matching(name):
    """Verbatim from library_analysis.ipynb cell 6."""
    if pd.isna(name):
        return ''
    name = str(name)
    name = re.sub(r'_reseq\d+$', '', name)
    name = re.sub(r'_af2pred$', '', name)
    return name


df = pd.read_csv(LIB, low_memory=False)
d = df[df.Sequence_ID.notna() & df.RMSD_NonDesignable.notna()
       & df.pae_interaction.notna()].copy()
d["normalized_name"] = d.new_structure_name.apply(normalize_for_matching)
act = d[d.Log2_Enrichment_S2 > ER_CUT]

print("designs with all three metrics: %d   active (ER > %g): %d"
      % (len(d), ER_CUT, len(act)))
print("seed RMSD among actives: median %.3f   max %.3f A"
      % (act.RMSD_NonDesignable.median(), act.RMSD_NonDesignable.max()))
print("actives at or above %.1f A: %d"
      % (RMSD_BOUND, int((act.RMSD_NonDesignable >= RMSD_BOUND).sum())))

DB = {}
for tgt, lab in zip(TARGET_STRUCTURES, TARGET_LABELS):
    hit = d[d.normalized_name == normalize_for_matching(tgt)]
    assert len(hit) == 1, "%s matched %d rows" % (lab, len(hit))
    DB[lab] = hit.iloc[0]
print()
for lab in TARGET_LABELS:
    r = DB[lab]
    print("  %-4s seed RMSD %6.3f A   ER %5.2f   ipAE %5.2f"
          % (lab, r.RMSD_NonDesignable, r.Log2_Enrichment_S2, r.pae_interaction))

# ════════════════════════════════════════════════════════════════════════════
# Figure: joint plot with marginal count histograms and an ipAE colorbar
# ════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 12.5))
gs = fig.add_gridspec(2, 3, width_ratios=[4.0, 0.85, 0.22],
                      height_ratios=[0.78, 4.0], hspace=0.04, wspace=0.04)
ax_top = fig.add_subplot(gs[0, 0])
ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
ax_cbar = fig.add_subplot(gs[1, 2])


def bold(axis, size=TICK_SIZE):
    axis.tick_params(axis="both", which="major", labelsize=size, width=2)
    for lb in axis.get_xticklabels() + axis.get_yticklabels():
        lb.set_fontweight("bold")


# ── main scatter, coloured by ipAE ─────────────────────────────────────────
sc = ax.scatter(d.RMSD_NonDesignable, d.Log2_Enrichment_S2,
                c=d.pae_interaction, cmap="viridis", s=70, alpha=0.75,
                edgecolors="none", zorder=2)
ax.axhline(ER_CUT, color=ACCENT, ls="--", lw=2.5, zorder=3)
ax.axvline(RMSD_BOUND, color=ACCENT, ls="--", lw=2.5, zorder=3)

for lab in TARGET_LABELS:
    r = DB[lab]
    ax.scatter([r.RMSD_NonDesignable], [r.Log2_Enrichment_S2],
               c=[r.pae_interaction], cmap="viridis",
               vmin=d.pae_interaction.min(), vmax=d.pae_interaction.max(),
               s=150, edgecolors="black", linewidths=2.5, zorder=5)
    dx, dy = DB_OFFSET[lab]
    ax.annotate(lab, xy=(r.RMSD_NonDesignable, r.Log2_Enrichment_S2),
                xytext=(dx, dy), textcoords="offset points",
                ha="left", va="center", fontsize=20, fontweight="bold",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor=TARGET_COLORS[lab], edgecolor="black",
                          alpha=0.95))

ax.set_xlabel("RMSD, seed residues (Å)", fontsize=LABEL_SIZE, fontweight="bold")
ax.set_ylabel("ER (selection round 2)", fontsize=LABEL_SIZE, fontweight="bold")
bold(ax)
for sp in ax.spines.values():
    sp.set_linewidth(1.5)

# ── marginal histograms ────────────────────────────────────────────────────
ax_top.hist(d.RMSD_NonDesignable, bins=45, color=HIST_COLOR, edgecolor="none")
ax_top.set_ylabel("Count", fontsize=LABEL_SIZE, fontweight="bold")
ax_top.tick_params(axis="x", labelbottom=False)
bold(ax_top)
for sp in ax_top.spines.values():
    sp.set_linewidth(1.5)

ax_right.hist(d.Log2_Enrichment_S2, bins=45, color=HIST_COLOR,
              edgecolor="none", orientation="horizontal")
ax_right.set_xlabel("Count", fontsize=LABEL_SIZE, fontweight="bold")
ax_right.tick_params(axis="y", labelleft=False)
bold(ax_right)
for sp in ax_right.spines.values():
    sp.set_linewidth(1.5)

# ── colorbar ───────────────────────────────────────────────────────────────
cbar = fig.colorbar(sc, cax=ax_cbar)
cbar.set_label("ipAE (AF2 complex)", rotation=270, labelpad=38,
               fontsize=LABEL_SIZE, fontweight="bold")
cbar.ax.tick_params(labelsize=TICK_SIZE)
for lb in cbar.ax.get_yticklabels():
    lb.set_fontweight("bold")

plt.savefig(os.path.join(OUT_DIR, "seed_rmsd_vs_activity.png"), dpi=300, bbox_inches="tight")
plt.close()
print()
print("wrote seed_rmsd_vs_activity.png")

d[["new_structure_name", "new_backbone_name", "Log2_Enrichment_S2",
   "RMSD_NonDesignable", "pae_interaction"]].to_csv(
    os.path.join(OUT_DIR, "seed_rmsd_vs_activity.csv"), index=False)
print("wrote seed_rmsd_vs_activity.csv  (%d rows)" % len(d))
