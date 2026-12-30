#!/usr/bin/env python3
"""Correlation matrix of the ten library metrics.

Pairwise Spearman correlations over the designs where both metrics of a pair are
present, drawn as a scatter matrix: histogram on the diagonal, scatter below it
coloured by the pair's rho. Reproduces library_analysis.ipynb cell 10 - same
viridis Normalize(-1, 1), figsize, histogram-on-diagonal layout, tick formatting
and colorbar - with METRIC_LABELS naming each quantity as it is computed.

Every label was checked against the code that produced the column rather than
against the existing label. One worth stating: `plddt_binder` is the mean pLDDT
over the binder residues of the COMPLEX prediction, not of a separate
binder-alone prediction
(dl_binder_design/af2_initial_guess/predict.py:183, `plddt_binder =
np.mean(plddt_array[:binderlen])`).
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

DATA_FILE = os.path.join(REPO, "library_analysis", "library_data.csv")
OUT_DIR = os.path.join(SECTIONS, "feature_correlations", "outputs")

# library_analysis.ipynb cell 2 imports only; it sets no rcParams, so cell 10
# runs on matplotlib defaults. Nothing to restore here.

df = pd.read_csv(DATA_FILE, low_memory=False)
print("Loaded %d rows from library_data.csv" % len(df))

# ── unchanged from cell 10 ─────────────────────────────────────────────────
METRICS = [
    'Log2_Enrichment_S2',
    'pae_interaction',
    'plddt_binder',
    'RMSD_All_ChainA',
    'RMSD_NonDesignable',
    'total_contacts',
    'specific_contacts',
    'Protein_Length',
    'Alpha_Helix_Percent',
    'RLA_score',
]

# ── THE ONLY CHANGE: self-explanatory labels ───────────────────────────────
# old: ['ER', 'ipAE', 'pLDDT Binder', 'RMSD Full Design', 'RMSD Seeds',
#       'Total Contacts (≤4 Å)', 'Active Site Contacts (≤3 Å)', 'Binder Length',
#       'α-Helix %', 'RLA']
METRIC_LABELS = [
    'ER (selection round 2)',
    'ipAE (interface PAE)',
    'Binder pLDDT (in complex)',
    'RMSD, all binder residues (Å)',
    'RMSD, seed residues (Å)',
    'Target residues contacted (≤4 Å)',
    'Binder atoms at active site (≤3 Å)',
    'Binder length (residues)',
    'α-Helix content (%)',
    'RLA score (interface)',
]

assert len(METRICS) == len(METRIC_LABELS)

n_metrics = len(METRICS)
fig, axes = plt.subplots(n_metrics, n_metrics, figsize=(24, 24))
fig.subplots_adjust(hspace=0.05, wspace=0.05)

cmap = plt.cm.viridis
norm = plt.Normalize(vmin=-1, vmax=1)
RLA_IDX = METRICS.index('RLA_score')   # only metric formatted to 2 decimals

rho = np.full((n_metrics, n_metrics), np.nan)
npair = np.zeros((n_metrics, n_metrics), dtype=int)

for i in range(n_metrics):
    for j in range(n_metrics):
        ax = axes[i, j]

        if j > i:                     # upper triangle hidden
            ax.axis('off')
            continue

        x_data = df[METRICS[j]].dropna()
        y_data = df[METRICS[i]].dropna()
        common_idx = x_data.index.intersection(y_data.index)
        x_plot = x_data.loc[common_idx]
        y_plot = y_data.loc[common_idx]

        if len(x_plot) > 0:
            x_decimals = 2 if j == RLA_IDX else 1
            y_decimals = 2 if i == RLA_IDX else 1

            if i == j:                # diagonal: histogram
                color = cmap(norm(1.0))
                ax.hist(x_plot, bins=30, color=color, alpha=0.7, edgecolor='black')
                ax.set_yticks([])
                x_min, x_max = x_plot.min(), x_plot.max()
                x_ticks = [x_min, (x_min + x_max) / 2]
                ax.set_xticks(x_ticks)
                ax.set_xticklabels(['%.*f' % (x_decimals, t) for t in x_ticks])
                ax.tick_params(axis='x', labelsize=20)
            else:                     # lower triangle: scatter colored by Spearman rho
                corr, _ = spearmanr(x_plot, y_plot)
                rho[i, j] = corr
                npair[i, j] = len(x_plot)
                color = cmap(norm(corr))
                ax.scatter(x_plot, y_plot, alpha=0.3, s=10, c=[color], rasterized=True)

                x_min, x_max = x_plot.min(), x_plot.max()
                y_min, y_max = y_plot.min(), y_plot.max()
                x_ticks = [x_min, (x_min + x_max) / 2]
                y_ticks = [y_min, (y_min + y_max) / 2]
                ax.set_xticks(x_ticks); ax.set_yticks(y_ticks)
                ax.set_xticklabels(['%.*f' % (x_decimals, t) for t in x_ticks])
                ax.set_yticklabels(['%.*f' % (y_decimals, t) for t in y_ticks])
                ax.tick_params(axis='x', labelsize=20)
                ax.tick_params(axis='y', labelsize=20)

        # Edge labels only
        if i == n_metrics - 1:
            ax.set_xlabel(METRIC_LABELS[j], fontsize=20, fontweight='bold',
                          rotation=90, va='top')
        else:
            ax.set_xticklabels([])

        if j == 0:
            ax.set_ylabel(METRIC_LABELS[i], fontsize=20, fontweight='bold',
                          rotation=0, ha='right', va='center')
        else:
            ax.set_yticklabels([])

# Shared colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Spearman Correlation', rotation=270, labelpad=25,
               fontsize=20, fontweight='bold')
cbar.ax.tick_params(labelsize=20)

plt.suptitle('Metric correlation matrix',
             fontsize=20, fontweight='bold', y=0.995)
plt.savefig(os.path.join(OUT_DIR, "correlation_matrix_library_metrics.png"), dpi=300, bbox_inches='tight')
plt.close()
print("wrote correlation_matrix_library_metrics.png")

# ── the Spearman values behind the panel, for the caption ──────────────────
rows = []
for i in range(n_metrics):
    for j in range(i):
        rows.append(dict(metric_y=METRICS[i], label_y=METRIC_LABELS[i],
                         metric_x=METRICS[j], label_x=METRIC_LABELS[j],
                         spearman_rho=rho[i, j], n=npair[i, j]))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "spearman_library_metrics.csv"), index=False)
print("wrote spearman_library_metrics.csv  (%d pairs)" % len(out))

print()
print("old label -> new label")
OLD = ['ER', 'ipAE', 'pLDDT Binder', 'RMSD Full Design', 'RMSD Seeds',
       'Total Contacts (≤4 Å)', 'Active Site Contacts (≤3 Å)',
       'Binder Length', 'α-Helix %', 'RLA']
for o, n_, col in zip(OLD, METRIC_LABELS, METRICS):
    print("  %-28s -> %-36s [%s]" % (o, n_, col))
