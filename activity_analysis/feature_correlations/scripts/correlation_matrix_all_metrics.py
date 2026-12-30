#!/usr/bin/env python3
"""Correlation matrix over the full metric set.

The ten library metrics of correlation_matrix_library_metrics.py, kept in
their original order and position, plus ipSAE, two Rosetta terms, ESM3dG, the
AF3 twins of the two AF2 confidence metrics and the bound-vs-unbound RMSD, with
the metrics grouped by the structure each was computed on. The top-left 10x10
block is therefore directly comparable with the ten-metric version.

The two Rosetta quantities are kept distinct; they are not the same thing and
are not computed on the same structure:

  rosetta_score      ref2015 total of the AF3 unbound monomer, scored as
                     predicted. A stability term.
  rosetta_ddg_bind   InterfaceAnalyzerMover dG_separated on the AF3 complex,
                     both states repacked. An interface term.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr

# the Rosetta label needs a subscript, and mathtext ignores fontweight, so the
# default mathtext style is set to bold to match the plain-text labels
matplotlib.rcParams['mathtext.default'] = 'bf'
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

DATA_FILE = os.path.join(REPO, "library_analysis", "library_data.csv")
FEATURES = os.path.join(SECTIONS, "features", "outputs")
INPUTS = os.path.join(SECTIONS, "input_data")
OUT_DIR = os.path.join(SECTIONS, "feature_correlations", "outputs")

df = pd.read_csv(DATA_FILE, low_memory=False)
print("library_data.csv: %d rows" % len(df))
assert df.new_structure_name.is_unique


def join(frame, path, key, cols):
    d = pd.read_csv(path, low_memory=False)
    assert d[key].is_unique, "%s: %s is not unique" % (path, key)
    d = d[[key] + cols].rename(columns={key: "new_structure_name"})
    before = len(frame)
    out = frame.merge(d, on="new_structure_name", how="left", validate="one_to_one")
    assert len(out) == before, "%s changed the row count" % path
    for c in cols:
        n = out[c].notna().sum()
        print("  %-24s from %-34s  %d / %d non-null"
              % (c, os.path.basename(path), n, len(out)))
        assert n == len(out), "%s has missing values after the join" % c
    return out


print("merging computed features:")
df = join(df, os.path.join(FEATURES, "ipsae_af3_holo_pae10_dist15.csv"),
          "name", ["ipsae"])
# AF3 twins of the two AF2 confidence metrics, already present in the AF3
# analysis table. `holo_ipae` is bit-identical to `ipae_all` there.
df = join(df, os.path.join(INPUTS, "af3_analysis_merged.csv"), "name",
          ["holo_chainA_plddt", "holo_ipae", "rmsd_holo_apo_backbone"])
df = join(df, os.path.join(FEATURES, "rosetta_interface.csv"),
          "design", ["rosetta_ddg_bind"])
df = join(df, os.path.join(FEATURES, "rosetta_scores.csv"),
          "design", ["rosetta_score"])
df = join(df, os.path.join(FEATURES, "esm3dg_scores.csv"),
          "design", ["esm3dg_mean"])

# ── groups ─────────────────────────────────────────────────────────────────
G_EXP = "Experimental (NGS selection)"
G_SEQ = "Design sequence"
G_AF2 = "AF2 initial-guess model"
G_AF3C = "AF3 complex (holo)"
G_AF3M = "AF3 monomer (apo)"
G_AF3HA = "AF3 holo vs apo"      # needs both states, so it is its own group

GROUP_COLOR = {
    G_EXP:  "#111111",
    G_SEQ:  "#6b6b6b",
    G_AF2:  "#1f6fb4",
    G_AF3C: "#b5271e",
    G_AF3M: "#d97b16",
    G_AF3HA: "#6a3d9a",
}

#        column,                 label,                                 group
SPEC = [
    ('Log2_Enrichment_S2',    'ER (selection round 2)',                 G_EXP),
    # both predictors are present, so these two say which one they come from;
    # "complex" also makes explicit that the binder is not scored alone
    ('pae_interaction',       'ipAE (AF2 complex)',                     G_AF2),
    ('plddt_binder',          'Binder pLDDT (AF2 complex)',             G_AF2),
    ('RMSD_All_ChainA',       'RMSD, all binder residues (Å)',     G_AF2),
    ('RMSD_NonDesignable',    'RMSD, seed residues (Å)',           G_AF2),
    ('total_contacts',        'Target residues contacted (≤4 Å)',    G_AF2),
    ('specific_contacts',     'Binder atoms at active site (≤3 Å)',  G_AF2),
    ('Protein_Length',        'Binder length (residues)',               G_SEQ),
    ('Alpha_Helix_Percent',   'α-Helix content (%)',               G_AF2),
    ('RLA_score',             'RLA score (interface)',                  G_AF2),
    # ── added metrics, ordered so each source structure is contiguous ──────
    ('ipsae',                 'ipSAE (AF3 complex)',                    G_AF3C),
    ('holo_chainA_plddt',     'Binder pLDDT (AF3 complex)',             G_AF3C),
    ('holo_ipae',             'ipAE (AF3 complex)',                     G_AF3C),
    ('rosetta_ddg_bind',      r'Rosetta interface $\Delta\Delta G$ (REU)', G_AF3C),
    ('rosetta_score',         'Rosetta monomer score (REU)',            G_AF3M),
    ('esm3dg_mean',           'ESM3ΔG (per residue)',              G_AF3M),
    ('rmsd_holo_apo_backbone', 'RMSD, bound vs unbound (Å)',       G_AF3HA),
]
METRICS = [s[0] for s in SPEC]
METRIC_LABELS = [s[1] for s in SPEC]
METRIC_GROUP = [s[2] for s in SPEC]

for c in ('ipsae', 'rosetta_ddg_bind', 'rosetta_score', 'esm3dg_mean',
          'rmsd_holo_apo_backbone'):
    s = df[c]
    print("  %-20s min %9.3f  q1 %8.3f  median %8.3f  q3 %8.3f  p99 %9.3f  max %10.3f"
          % (c, s.min(), s.quantile(.25), s.median(), s.quantile(.75),
             s.quantile(.99), s.max()))

# ── display clipping ───────────────────────────────────────────────────────
# Applied only where a long tail would collapse the row/column to a line.
# Each rho is computed on the designs where both metrics of the pair are present
# (n runs 1,397-1,402), before any clipping, so clipping changes no reported
# number - only how much of the tail is drawn.
# rosetta_score (monomer, unrelaxed) runs to +2778 REU from clashes while its
# q3 is near zero; drawn in full it collapses its whole row and column to a
# line. The interface ddG needs no clip (sd 18 REU, no tail).
CLIP_METRICS = ('rosetta_score',)
CLIP_PCT = 99.0
DISPLAY_CLIP = {}
for c in CLIP_METRICS:
    lo, hi = df[c].min(), np.percentile(df[c], CLIP_PCT)
    DISPLAY_CLIP[METRICS.index(c)] = (lo, hi)
    print("  display clip on %-20s [%.3f, %.3f]  (%d of %d above the shown range)"
          % (c, lo, hi, int((df[c] > hi).sum()), len(df)))

n_metrics = len(METRICS)

# ── sizing ─────────────────────────────────────────────────────────────────
# Panel geometry and in-matrix text are the original cell-10 values: the figure
# side grows with the metric count so every subplot keeps the same physical
# size, and the metric labels, per-cell ticks and markers follow it.
#
# The colorbar and the group key are the exception. Those are read as a block,
# not per-cell, so they carry the enlarged sizes from the pass that matched
# single_feature_auc_bars.png (that figure is 15 in wide with 24 pt labels,
# 20 pt ticks and a 19/22 pt legend; scaled by 20/15).
FIGSIDE = 24.0 * len(METRICS) / 10.0
LABEL_SIZE = 25                  # metric names: 20 in the ten-metric version
CELL_TICK = 20                   # per-cell numeric ticks
MARKER_S = 10                    # scatter marker area
CBAR_LABEL = 24 * 20.0 / 15.0    # enlarged
CBAR_TICK = 20 * 20.0 / 15.0     # enlarged
LEGEND_SIZE = 19 * 20.0 / 15.0   # enlarged
LEGEND_TITLE = 22 * 20.0 / 15.0  # enlarged

fig, axes = plt.subplots(n_metrics, n_metrics, figsize=(FIGSIDE, FIGSIDE))
fig.subplots_adjust(hspace=0.05, wspace=0.05)

cmap = plt.cm.viridis
norm = plt.Normalize(vmin=-1, vmax=1)
# cell 10 used 2 decimals for RLA alone; ipSAE spans 0-1 too and is unreadable
# at 1 decimal, so it joins the 2-decimal set
TWO_DP = {METRICS.index('RLA_score'), METRICS.index('ipsae')}

rho = np.full((n_metrics, n_metrics), np.nan)
npair = np.zeros((n_metrics, n_metrics), dtype=int)

for i in range(n_metrics):
    for j in range(n_metrics):
        ax = axes[i, j]

        if j > i:
            ax.axis('off')
            continue

        x_data = df[METRICS[j]].dropna()
        y_data = df[METRICS[i]].dropna()
        common_idx = x_data.index.intersection(y_data.index)
        x_plot = x_data.loc[common_idx]
        y_plot = y_data.loc[common_idx]

        if len(x_plot) > 0:
            x_decimals = 2 if j in TWO_DP else 1
            y_decimals = 2 if i in TWO_DP else 1
            xr = DISPLAY_CLIP.get(j, (x_plot.min(), x_plot.max()))
            yr = DISPLAY_CLIP.get(i, (y_plot.min(), y_plot.max()))

            if i == j:
                color = cmap(norm(1.0))
                ax.hist(x_plot, bins=30, range=xr, color=color, alpha=0.7,
                        edgecolor='black')
                ax.set_yticks([])
                x_ticks = [xr[0], (xr[0] + xr[1]) / 2]
                ax.set_xticks(x_ticks)
                ax.set_xticklabels(['%.*f' % (x_decimals, t) for t in x_ticks])
                ax.set_xlim(*xr)
                ax.tick_params(axis='x', labelsize=CELL_TICK)
            else:
                # rho always on the full data, never on the clipped view
                corr, _ = spearmanr(x_plot, y_plot)
                rho[i, j] = corr
                npair[i, j] = len(x_plot)
                color = cmap(norm(corr))
                ax.scatter(x_plot, y_plot, alpha=0.3, s=MARKER_S, c=[color],
                           rasterized=True)

                x_ticks = [xr[0], (xr[0] + xr[1]) / 2]
                y_ticks = [yr[0], (yr[0] + yr[1]) / 2]
                ax.set_xticks(x_ticks); ax.set_yticks(y_ticks)
                ax.set_xticklabels(['%.*f' % (x_decimals, t) for t in x_ticks])
                ax.set_yticklabels(['%.*f' % (y_decimals, t) for t in y_ticks])
                ax.set_xlim(*xr); ax.set_ylim(*yr)
                ax.tick_params(axis='x', labelsize=CELL_TICK)
                ax.tick_params(axis='y', labelsize=CELL_TICK)

        # edge labels only, coloured by group
        if i == n_metrics - 1:
            ax.set_xlabel(METRIC_LABELS[j], fontsize=LABEL_SIZE, fontweight='bold',
                          rotation=90, va='top',
                          color=GROUP_COLOR[METRIC_GROUP[j]])
        else:
            ax.set_xticklabels([])

        if j == 0:
            ax.set_ylabel(METRIC_LABELS[i], fontsize=LABEL_SIZE, fontweight='bold',
                          rotation=0, ha='right', va='center',
                          color=GROUP_COLOR[METRIC_GROUP[i]])
        else:
            ax.set_yticklabels([])

# ── group key, in the blank upper triangle ─────────────────────────────────
order = [G_EXP, G_SEQ, G_AF2, G_AF3C, G_AF3M, G_AF3HA]
counts = {g: METRIC_GROUP.count(g) for g in order}
fig.legend(
    handles=[Patch(facecolor=GROUP_COLOR[g], edgecolor='none',
                   label='%s  (%d)' % (g, counts[g])) for g in order],
    title='Metric computed on',
    loc='upper left', bbox_to_anchor=(0.46, 0.90), frameon=False,
    prop={'weight': 'bold', 'size': LEGEND_SIZE}, handlelength=1.3,
    handletextpad=0.7, labelspacing=0.7,
    title_fontproperties={'weight': 'bold', 'size': LEGEND_TITLE},
)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Spearman Correlation', rotation=270, labelpad=38,
               fontsize=CBAR_LABEL, fontweight='bold')
cbar.ax.tick_params(labelsize=CBAR_TICK)

# No suptitle: the figure is titled by its caption.
plt.savefig(os.path.join(OUT_DIR, "correlation_matrix_all_metrics.png"), dpi=300, bbox_inches='tight')
plt.close()
print()
print("wrote correlation_matrix_all_metrics.png  (%d x %d, %.1f in)"
      % (n_metrics, n_metrics, FIGSIDE))

rows = []
for i in range(n_metrics):
    for j in range(i):
        rows.append(dict(metric_y=METRICS[i], label_y=METRIC_LABELS[i],
                         group_y=METRIC_GROUP[i],
                         metric_x=METRICS[j], label_x=METRIC_LABELS[j],
                         group_x=METRIC_GROUP[j],
                         spearman_rho=rho[i, j], n=npair[i, j]))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "spearman_all_metrics.csv"), index=False)
print("wrote spearman_all_metrics.csv  (%d pairs)" % len(out))

print()
print("strongest |rho| involving each new feature:")
for new in ('ipsae', 'rosetta_ddg_bind', 'rosetta_score', 'esm3dg_mean'):
    sub = out[(out.metric_x == new) | (out.metric_y == new)].copy()
    sub['other'] = np.where(sub.metric_x == new, sub.label_y, sub.label_x)
    sub = sub.reindex(sub.spearman_rho.abs().sort_values(ascending=False).index)
    print("  %s:" % new)
    for _, r in sub.head(4).iterrows():
        print("     %-38s rho %+.3f" % (r.other, r.spearman_rho))
    er = sub[(sub.metric_x == 'Log2_Enrichment_S2') | (sub.metric_y == 'Log2_Enrichment_S2')]
    if len(er):
        print("     %-38s rho %+.3f   <- vs ER" % ("(ER)", er.iloc[0].spearman_rho))
