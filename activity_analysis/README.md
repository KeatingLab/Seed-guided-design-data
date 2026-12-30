# Design metrics and activity

What distinguishes an active RelE binder from an inactive one, across the 1,402
screened designs, with the biophysical checks on the characterised binders.

## 1. Layout

One directory per question, each holding `README.md`, `scripts/` and `outputs/`.

| Directory | Question |
|---|---|
| `features/` | the master feature table, and each feature's AUROC and AUPRC |
| `feature_correlations/` | how the design metrics relate to one another |
| `feature_discrimination/` | how well each single metric separates active from inactive |
| `discrimination_models/` | whether the metrics together predict activity |
| `seed_rmsd/` | how closely active designs hold the docked seed geometry |
| `secondary_structure/` | helix, sheet and coil composition by activity |
| `interface_ddG/` | predicted mutational cost by interface class |
| `dynamic_range/` | whether per-position correlation strength tracks dynamic range |
| `connector_length/` | how much RFdiffusion built, and where, against design success |
| `remd_cd_checks/` | REMD frame accounting and the design-only CD correction |
| `input_data/` | inputs not already held elsewhere in this repository |

## 2. Running the analysis

Scripts resolve their own paths, so they can be run from anywhere:

```
python <directory>/scripts/<script>.py
```

`tools/run_all.sh` runs them in dependency order, and `tools/run_all.sh --list`
prints that order without running anything.

Each script writes its tables into the `outputs/` directory beside it. Figures
are written there as 300 dpi PNG and are not tracked; the scripts redraw them.

## 3. External inputs

Four scripts in `features/` read predictions and model weights that are too
large for this repository. Set these variables before running them:

| Variable | Default | Points to |
|---|---|---|
| `AF3_DIR` | `/path/to/af3_predictions` | the directory holding `output_holo/` and `output_apo/` |
| `IPSAE_PY` | `/path/to/IPSAE/ipsae.py` | the Dunbrack `ipsae.py` |
| `ESM3DG_DIR` | `/path/to/absolute-stability-predictor` | the checkout holding `esm3dg_weights/` |

The two Rosetta scripts additionally need PyRosetta. All four scripts have their
outputs committed, so the rest of the analysis runs without them.

## 4. Activity label

ER is log2(post-selection frequency / input frequency). The primary label is
**ER > 2**, the column `active__ER_S2>4`: 33 of the 1,397 designs with NGS data,
a prevalence of 2.36%. Four further definitions are tabulated alongside it: ER > 0
and ER > 1 on the second selection round, enrichment in the first round, and
enrichment in both rounds. The models carry a label-sensitivity run across all
five.

Designs with no NGS data are dropped rather than treated as inactive.

## 5. Conventions

**Joins.** Design tables are joined on the full design name only. 946 of the
1,402 designs are `reseq` variants sharing just 456 backbones, so a join on a
backbone or base name silently fans rows out. Every merge asserts row count and
uniqueness.

**Grouping.** For the same reason, cross-validation folds are grouped by
backbone and the connector-length models use standard errors clustered on
backbone.

**Randomness** is pinned: fixed seeds, fixed folds, and the realised fold
assignment saved to `discrimination_models/outputs/cv_fold_indices.csv`.

## 6. Definitions reused

| Definition | Source |
|---|---|
| Enrichment ratio, design-name matching | `library_analysis/library_analysis.ipynb` |
| AF2-IG quality filter (ipAE < 10, contacts >= 26) | `seed_vs_noseed_analysis/seed_vs_no_seed_analysis.ipynb` cell 8 |
| Secondary-structure composition, ternary plotting | `seed_vs_noseed_analysis/seed_vs_no_seed_analysis.ipynb` cell 4 |
| DMS variant parsing, ddG model, significance styling | `DMS_analysis/dms_potts_analysis.ipynb` cells 4, 6, 8, 20-24 |
| Designable residues | a run of >= 7 consecutive glycines in the backbone PDB marks built residues; everything else is seed |
