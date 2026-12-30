#!/usr/bin/env python3
"""How well each single metric separates active from inactive designs.

AUROC and AUPRC for each of the sixteen candidate features, with ROC and
precision-recall curves, over the metric set and grouping of
correlation_matrix_all_metrics.py.

Layout (2 x 2):
    top-left     ROC curves
    top-right    precision-recall curves
    bottom-left  AUROC bars
    bottom-right AUPRC bars

Colour follows the same grouping: hue identifies the structure a metric was
computed on, lightness distinguishes members within a group (the AF2 group has
eight members, so one flat colour would make its curves indistinguishable).
AUPRC is read against the positive-class prevalence, printed on the panel.
"""
import colorsys
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from sklearn.metrics import (roc_curve, precision_recall_curve,
                             roc_auc_score, average_precision_score)

matplotlib.rcParams['mathtext.default'] = 'bf'
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

DATA_FILE = os.path.join(REPO, "library_analysis", "library_data.csv")
FEATURES = os.path.join(SECTIONS, "features", "outputs")
INPUTS = os.path.join(SECTIONS, "input_data")
OUT_DIR = os.path.join(SECTIONS, "feature_discrimination", "outputs")

LABEL_SIZE = 24
TICK_SIZE = 20
LEGEND_SIZE = 15

G_SEQ = "Design sequence"
G_AF2 = "AF2 initial-guess model"
G_AF3C = "AF3 complex (holo)"
G_AF3M = "AF3 monomer (apo)"
G_AF3HA = "AF3 holo vs apo"      # needs both states, so it is its own group
GROUP_COLOR = {G_SEQ: "#6b6b6b", G_AF2: "#1f6fb4",
               G_AF3C: "#b5271e", G_AF3M: "#d97b16", G_AF3HA: "#6a3d9a"}
GROUP_ORDER = [G_AF2, G_SEQ, G_AF3C, G_AF3M, G_AF3HA]

#        column,                label,                                group, direction
SPEC = [
    ('pae_interaction',      'ipAE (AF2 complex)',                    G_AF2,  -1),
    ('plddt_binder',         'Binder pLDDT (AF2 complex)',            G_AF2,  +1),
    ('RMSD_All_ChainA',      'RMSD, all binder residues',             G_AF2,  -1),
    ('RMSD_NonDesignable',   'RMSD, seed residues',                   G_AF2,  -1),
    ('total_contacts',       'Target residues contacted (≤4 Å)',   G_AF2,  +1),
    ('specific_contacts',    'Binder atoms at active site (≤3 Å)', G_AF2,  +1),
    ('Alpha_Helix_Percent',  'α-Helix content (%)',              G_AF2,  +1),
    ('RLA_score',            'RLA score (interface)',                 G_AF2,  +1),
    ('Protein_Length',       'Binder length (residues)',              G_SEQ,  +1),
    ('ipsae',                'ipSAE (AF3 complex)',                   G_AF3C, +1),
    ('holo_chainA_plddt',    'Binder pLDDT (AF3 complex)',            G_AF3C, +1),
    ('holo_ipae',            'ipAE (AF3 complex)',                    G_AF3C, -1),
    ('rosetta_ddg_bind',     r'Rosetta interface $\Delta\Delta G$',   G_AF3C, -1),
    ('rosetta_score',        'Rosetta monomer score',                 G_AF3M, -1),
    ('esm3dg_mean',          'ESM3ΔG (per residue)',             G_AF3M, +1),
    # less conformational change on binding is expected to be better, so -1
    ('rmsd_holo_apo_backbone', 'RMSD, bound vs unbound',              G_AF3HA, -1),
]


def shades(hex_color, n, lo=0.32, hi=0.74):
    """n tints of one hue, dark -> light, so group members stay distinguishable."""
    r, g, b = mcolors.to_rgb(hex_color)
    h, _, s = colorsys.rgb_to_hls(r, g, b)
    if n == 1:
        return [hex_color]
    return [mcolors.to_hex(colorsys.hls_to_rgb(h, lo + (hi - lo) * i / (n - 1), s))
            for i in range(n)]


# ── data ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE, low_memory=False)
assert df.new_structure_name.is_unique


def join(frame, path, key, cols):
    d = pd.read_csv(path, low_memory=False)
    assert d[key].is_unique
    d = d[[key] + cols].rename(columns={key: "new_structure_name"})
    out = frame.merge(d, on="new_structure_name", how="left", validate="one_to_one")
    assert len(out) == len(frame)
    for c in cols:
        assert out[c].notna().all(), "%s missing after join" % c
    return out


df = join(df, os.path.join(FEATURES, "ipsae_af3_holo_pae10_dist15.csv"),
          "name", ["ipsae"])
df = join(df, os.path.join(INPUTS, "af3_analysis_merged.csv"), "name",
          ["holo_chainA_plddt", "holo_ipae", "rmsd_holo_apo_backbone"])
df = join(df, os.path.join(FEATURES, "rosetta_interface.csv"),
          "design", ["rosetta_ddg_bind"])
df = join(df, os.path.join(FEATURES, "rosetta_scores.csv"),
          "design", ["rosetta_score"])
df = join(df, os.path.join(FEATURES, "esm3dg_scores.csv"),
          "design", ["esm3dg_mean"])

work = df[df.Sequence_ID.notna()].copy()
y = (work.Log2_Enrichment_S2 > 2).astype(int).values
prevalence = y.mean()
print("n = %d   active (ER > 2) = %d   prevalence = %.4f (%.2f%%)"
      % (len(work), y.sum(), prevalence, 100 * prevalence))

# ── per-feature discrimination ─────────────────────────────────────────────
rows = []
for col, lab, grp, direction in SPEC:
    ok = work[col].notna()
    score = work.loc[ok, col].astype(float).values * direction
    yy = y[ok.values]
    rows.append(dict(feature=col, label=lab, group=grp, direction=direction,
                     AUROC=roc_auc_score(yy, score),
                     AUPRC=average_precision_score(yy, score),
                     n=int(ok.sum()), n_active=int(yy.sum())))
auc_df = pd.DataFrame(rows).sort_values("AUROC", ascending=False).reset_index(drop=True)

# colour: one tint per member, assigned in AUROC order within each group
color_of = {}
for grp in GROUP_ORDER:
    members = [f for f in auc_df.feature if
               auc_df.set_index('feature').loc[f, 'group'] == grp]
    for f, c in zip(members, shades(GROUP_COLOR[grp], len(members))):
        color_of[f] = c

print()
print("%-34s %-26s %7s %7s %5s" % ("feature", "group", "AUROC", "AUPRC", "dir"))
for _, r in auc_df.iterrows():
    print("%-34s %-26s %7.3f %7.3f %+5d"
          % (r.feature, r.group, r.AUROC, r.AUPRC, r.direction))
below = auc_df[auc_df.AUROC < 0.5]
if len(below):
    print()
    print("below 0.5 under the a-priori direction (NOT flipped): %s"
          % ", ".join(below.label))

# ════════════════════════════════════════════════════════════════════════════
# Figure
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(26, 21),
                         gridspec_kw={'height_ratios': [1.0, 0.82],
                                      'hspace': 0.42, 'wspace': 0.18})
ax_roc, ax_pr, ax_bar1, ax_bar2 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]


def style(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=LABEL_SIZE, fontweight='bold')
    ax.set_ylabel(yl, fontsize=LABEL_SIZE, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, width=2)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontweight('bold')
    ax.grid(False)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_linewidth(1.5)


# ── top: ROC and PR curves ─────────────────────────────────────────────────
for _, r in auc_df.iterrows():
    ok = work[r.feature].notna()
    yy = y[ok.values]
    score = work.loc[ok, r.feature].astype(float).values * r.direction
    c = color_of[r.feature]

    fpr, tpr, _ = roc_curve(yy, score)
    ax_roc.plot(fpr, tpr, color=c, lw=3.2,
                label='%s  (%.3f)' % (r.label, r.AUROC))

    prec, rec, _ = precision_recall_curve(yy, score)
    ax_pr.plot(rec, prec, color=c, lw=3.2,
               label='%s  (%.3f)' % (r.label, r.AUPRC))

ax_roc.plot([0, 1], [0, 1], 'k--', lw=2, label='Chance  (0.500)')
ax_roc.set_xlim(0, 1); ax_roc.set_ylim(0, 1)
style(ax_roc, 'False positive rate', 'True positive rate')
ax_roc.legend(fontsize=LEGEND_SIZE, loc='lower right', frameon=False,
              prop={'weight': 'bold', 'size': LEGEND_SIZE}, labelspacing=0.3)

ax_pr.axhline(prevalence, color='k', ls='--', lw=2,
              label='Prevalence  (%.4f)' % prevalence)
# at 2.4% prevalence every curve spikes near zero recall and then sits below
# 0.08; capping at 0.15 keeps the informative region legible (the spikes clip)
ax_pr.set_xlim(0, 1); ax_pr.set_ylim(0, 0.15)
style(ax_pr, 'Recall', 'Precision')
ax_pr.legend(fontsize=LEGEND_SIZE, loc='upper right', frameon=False,
             prop={'weight': 'bold', 'size': LEGEND_SIZE}, labelspacing=0.3)

# ── bottom: AUROC and AUPRC bars, same feature order ───────────────────────
xs = np.arange(len(auc_df))
cols = [color_of[f] for f in auc_df.feature]
ticklabels = list(auc_df.label)
tickcolors = [GROUP_COLOR[g] for g in auc_df.group]

for ax, metric, baseline, blabel, ylim in (
        (ax_bar1, 'AUROC', 0.5, 'Chance (0.500)', (0.40, 0.72)),
        (ax_bar2, 'AUPRC', prevalence, 'Prevalence (%.4f)' % prevalence, (0, 0.085))):
    ax.bar(xs, auc_df[metric], color=cols, edgecolor='black', linewidth=1.2)
    ax.axhline(baseline, color='red', ls='--', lw=2, label=blabel)
    for x, v in zip(xs, auc_df[metric]):
        ax.text(x, v + (ylim[1] - ylim[0]) * 0.015, '%.3f' % v, ha='center',
                va='bottom', fontsize=15, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels(ticklabels, rotation=90)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.7, len(auc_df) - 0.3)
    style(ax, '', metric)
    for lb, c in zip(ax.get_xticklabels(), tickcolors):
        lb.set_color(c)
    ax.legend(fontsize=17, loc='upper right', frameon=False,
              prop={'weight': 'bold', 'size': 17})

# ── group key, above the whole figure ──────────────────────────────────────
counts = {g: int((auc_df.group == g).sum()) for g in GROUP_ORDER}
fig.legend(handles=[Patch(facecolor=GROUP_COLOR[g], edgecolor='none',
                          label='%s  (%d)' % (g, counts[g])) for g in GROUP_ORDER],
           title='Metric computed on',
           loc='upper center', bbox_to_anchor=(0.5, 0.965), ncol=4,
           frameon=False, handlelength=1.3, handletextpad=0.6, columnspacing=2.2,
           prop={'weight': 'bold', 'size': 21},
           title_fontproperties={'weight': 'bold', 'size': 24})

plt.savefig(os.path.join(OUT_DIR, "single_feature_auc_panels.png"), dpi=300, bbox_inches='tight')
plt.close()
print()
print("wrote single_feature_auc_panels.png")

# ════════════════════════════════════════════════════════════════════════════
# Bars-only variant: the same two bar panels stacked vertically.
# Rendered from the SAME auc_df as the four-panel figure, so the two can never
# disagree. With a shared x axis the feature names are written once instead of
# twice, which is most of why this version is easier to read than the bars
# inside the four-panel layout.
# ════════════════════════════════════════════════════════════════════════════
figb, (bx1, bx2) = plt.subplots(2, 1, figsize=(15, 14), sharex=True,
                                gridspec_kw={'hspace': 0.10})

for ax, metric, baseline, blabel, ylim in (
        (bx1, 'AUROC', 0.5, 'Chance (0.500)', (0.40, 0.70)),
        (bx2, 'AUPRC', prevalence, 'Prevalence (%.4f)' % prevalence, (0, 0.078))):
    ax.bar(xs, auc_df[metric], color=cols, edgecolor='black', linewidth=1.2)
    ax.axhline(baseline, color='red', ls='--', lw=2, label=blabel)
    for x, v in zip(xs, auc_df[metric]):
        ax.text(x, v + (ylim[1] - ylim[0]) * 0.015, '%.3f' % v, ha='center',
                va='bottom', fontsize=16, fontweight='bold')
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.7, len(auc_df) - 0.3)
    style(ax, '', metric)
    ax.legend(fontsize=18, loc='upper right', frameon=False,
              prop={'weight': 'bold', 'size': 18})

bx2.set_xticks(xs)
bx2.set_xticklabels(ticklabels, rotation=90)
for lb, c in zip(bx2.get_xticklabels(), tickcolors):
    lb.set_color(c)

figb.legend(handles=[Patch(facecolor=GROUP_COLOR[g], edgecolor='none',
                           label='%s  (%d)' % (g, counts[g])) for g in GROUP_ORDER],
            title='Metric computed on',
            loc='upper center', bbox_to_anchor=(0.5, 0.975), ncol=2,
            frameon=False, handlelength=1.3, handletextpad=0.6, columnspacing=2.2,
            prop={'weight': 'bold', 'size': 19},
            title_fontproperties={'weight': 'bold', 'size': 22})

figb.savefig(os.path.join(OUT_DIR, "single_feature_auc_bars.png"), dpi=300, bbox_inches='tight')
plt.close(figb)
print("wrote single_feature_auc_bars.png  (bars only, stacked)")

out = auc_df[['feature', 'label', 'group', 'direction', 'AUROC', 'AUPRC',
              'n', 'n_active']].copy()
out['label_definition'] = 'ER_S2>4'
out['prevalence'] = round(float(prevalence), 4)
out.to_csv(os.path.join(OUT_DIR, "single_feature_auc.csv"), index=False)
print("wrote single_feature_auc.csv  (%d features)" % len(out))
