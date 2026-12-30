# feature_correlations

How the design metrics relate to one another, as pairwise Spearman correlations
over the designs where both metrics of a pair are present.

| Script | What it produces |
|---|---|
| `correlation_matrix_library_metrics.py` | `spearman_library_metrics.csv`, `correlation_matrix_library_metrics.png` |
| `correlation_matrix_all_metrics.py` | `spearman_all_metrics.csv`, `correlation_matrix_all_metrics.png` |

The first reproduces the ten-metric scatter matrix of
`library_analysis/library_analysis.ipynb` cell 10 exactly - same colormap,
normalisation, figsize, layout, tick formatting and colorbar - with labels that
name each quantity as it is actually computed.

The second extends that set with ipSAE, the two Rosetta terms, ESM3dG, the AF3
twins of the two AF2 confidence metrics and the bound-vs-unbound RMSD, grouped
by the structure each was computed on. The ten original metrics keep their order
and position, so the top-left 10x10 block is directly comparable between the two
figures.

Each metric label was checked against the code that produced the column. One
worth noting: `plddt_binder` is the mean pLDDT over the binder residues of the
**complex** prediction, not of a separate binder-alone prediction.
