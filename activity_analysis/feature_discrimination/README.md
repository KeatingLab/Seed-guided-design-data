# feature_discrimination

How well each single metric separates active from inactive designs.

| Script | What it produces |
|---|---|
| `single_feature_auc.py` | `single_feature_auc.csv`, `single_feature_auc_panels.png`, `single_feature_auc_bars.png` |
| `single_feature_roc_pr.ipynb` | `single_feature_roc_pr.png` |

AUROC and AUPRC for each of the sixteen candidate features, with ROC and
precision-recall curves, over the metric set and the source-structure grouping of
`feature_correlations/`.

Each feature is oriented by the sign expected of it, fixed in advance and never
chosen by looking at the result, so a feature whose expected sign is wrong can
still land below 0.5. One does: `RMSD_NonDesignable`, at 0.478. The orientation
applied is recorded in the CSV.

AUPRC must be read against the positive-class prevalence, 2.36% under the
primary ER > 2 label. That baseline is printed on the precision-recall panel.
