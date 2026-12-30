# dynamic_range

Whether the per-position agreement between measured enrichment and predicted
ddGbind depends on how much room that position had to vary.

| Script | What it produces |
|---|---|
| `per_position_dynamic_range.py` | `per_position_dynamic_range.csv`, `dynamic_range_correlations.csv`, `per_position_dynamic_range.png` |

For each DMS position, the Spearman correlation between measured log2 enrichment
and PottsMPNN-predicted ddGbind is compared against four measures of dynamic
range: the SD and the range of predicted ddGbind, and the SD and the mean of
|dER|. Positions are also split at the median of each measure and the two halves
compared.

Upstream definitions are verbatim from `DMS_analysis/dms_potts_analysis.ipynb`
(cells 4, 6, 8, 20), including the `<position>_<wt><mut>` merge key, wildtype and
synonymous rows forced to ddG = 0, the -15 floor on log2 enrichment, and
`SELECTED_MODEL = potts_ft_bound_minus_unbound`.
