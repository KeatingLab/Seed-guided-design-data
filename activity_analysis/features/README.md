# features

The master feature table: one row per design, assembled from the library table,
a subset of the AF3 analysis columns, ipSAE, and amino-acid composition derived
from the design sequence.

The Rosetta and ESM3dG scores are in their own tables, joined where they are
used. Two places read `master_features.csv`: `discrimination_models/` and
`connector_length/scripts/connector_length_tables.py`. `feature_correlations/`
and `feature_discrimination/` instead start from
`library_analysis/library_data.csv` and merge the AF3 and external tables
themselves. The two routes agree: for the twelve features both compute, the
AUROCs match to rounding.

| Script | Produces |
|---|---|
| `build_master_features.py` | `master_features.csv` (1,402 x 102), `feature_auc.csv`, `feature_roc_pr_curves.png` |
| `run_ipsae_af3.py` | `ipsae_af3_holo.csv`, and the two alternative cutoff runs |
| `run_rosetta_apo.py` | `rosetta_scores.csv`, ref2015 on the AF3 unbound monomer |
| `run_rosetta_interface.py` | `rosetta_interface.csv`, InterfaceAnalyzer `dG_separated` on the AF3 complex |
| `run_esm3dg_apo.py` | `esm3dg_scores.csv`, the six-checkpoint ensemble mean and SD |

Only `build_master_features.py` is part of `tools/run_all.sh`. The four
`run_*.py` scripts read the AlphaFold 3 predictions and external model weights,
set through `AF3_DIR`, `IPSAE_PY` and `ESM3DG_DIR` (see the parent README); the
two Rosetta scripts also need PyRosetta. Their outputs are committed, so the
rest of the analysis runs without them.

ipSAE is computed with the Dunbrack `ipsae.py` at PAE and distance cutoffs of
10/10. That repository is internally inconsistent about cutoffs, so 10/15 and
15/15 are computed as well and kept for comparison.

The two Rosetta quantities are different things on different structures: a
monomer stability term (`rosetta_score`, on the unbound monomer) and an
interface term (`rosetta_ddg_bind`, on the complex with both states repacked).
They are never summed or substituted for one another.
