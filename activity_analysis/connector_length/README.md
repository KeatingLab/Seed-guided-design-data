# connector_length

How much RFdiffusion built, and where, against whether the design succeeded.

Each backbone has three built regions - an N-terminal extension, the inter-seed
connector, and a C-terminal extension - framing the two scaffolded seeds. Their
lengths come from the backbone PDBs, not from predicted structures.

| Script | What it produces |
|---|---|
| `connector_length_tables.py` | `connector_length_results.csv` (per design), `connector_length_backbone.csv` (per backbone) |
| `connector_length_models.py` | `connector_length_models.csv`, `connector_length_quintiles.csv`, `connector_length_seedgeom.csv`, `connector_length_verification.csv`, `connector_length_run_metadata.json`, `connector_length_diagnostics.png` |
| `connector_length_binned_models.py` | `connector_length_binned_models.csv`, `connector_length_binned_quintiles.csv`, `connector_length_binshift.csv`, `connector_length_binned.png` |
| `connector_length_outcome_curves.py` | `connector_length_outcome_points.csv`, `connector_length_outcomes.png` |
| `connector_length_sweep.py` | `connector_length_sweep_stats.csv`, `connector_length_sweep_quintiles.csv` |

Run `connector_length_tables.py` first; the rest read its two tables.

## Statistical unit

Built lengths are a property of the backbone, not of the sequence: every design
on a given backbone has identical lengths (asserted in
`connector_length_tables.py`). Designs on a backbone are therefore not
independent observations of length, so the models are fitted at the design level
with **CR1 cluster-robust standard errors clustered on backbone**.

## Binning

Equal-n quintiles throughout, so every plotted point rests on a comparable
number of designs (251-302 for the inter-seed connector). Fixed-width bins are
not used: at 5-residue width the inter-seed counts run from n = 29 to n = 345,
and the apparent peak moves with the bin origin. `connector_length_binshift.csv`
records that bin-origin sensitivity.

## Multiplicity

The inter-seed quadratic was pre-specified and is reported unadjusted.
`connector_length_sweep.py` puts all four lengths against both outcomes under
one model - 8 quadratic tests - and reports Holm-adjusted p alongside raw p.
