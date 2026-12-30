# input_data

Inputs that are read by the analysis and are **not** already present elsewhere
in this repository. Nothing here was produced by this work.

| File | Description |
|---|---|
| `af3_analysis_merged.csv` | AlphaFold 3 holo/apo analysis, 1,402 × 58. Source of `holo_chainA_plddt`, `holo_ipae` and `rmsd_holo_apo_backbone` |
| `remd/remd_helicity_per_frame.csv` | per-frame STRIDE helicity for the DB2 REMD trajectory, **10,000 rows**. `frame` runs 0 → 49,995 in steps of 5 (every fifth frame of 50,000). `cluster` is **−1 for the first 1,000 rows**, the equilibration period, and 0–5 for the 9,000 clustered frames |
| `remd/db2_expressed.pdb` | the DB2 expression construct, 108 residues — a 35-residue pET28a tag (`MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSM`) plus the 73-residue design. The only expressed-construct model available, and the reason DB2's CD correction factor can be verified on both halves |

## Inputs from elsewhere in this repository

Not duplicated here; the scripts resolve them relative to the repository root.

| Path | Used by |
|---|---|
| `library_analysis/library_data.csv` | the authoritative per-design table, 1,402 rows. Join key `new_structure_name`, grouping key `new_backbone_name`. Carries the AF2 initial-guess metrics, STRIDE secondary structure, contact counts, RLA score and the NGS enrichment columns |
| `library_backbones/` | 456 RFdiffusion backbone PDBs, poly-glycine through the built regions. Needed to derive connector lengths and seed-block geometry |
| `DMS_analysis/db2_dms_results_flexible_smart_300bp.csv` | the DB2 deep mutational scan |
| `DMS_analysis/potts_ft_DB2_RelE_minus_db2_only.csv` | the PottsMPNN ddG predictions |
| `DMS_analysis/DB2_RelE.pdb` | the DB2–RelE complex, for the interface definition |
| `REMD_analysis/DB1_unbound.pdb`, `DB1_bound.pdb` | the DB1 design, 84 residues (`PTVTK…LAAKKK`) |
| `REMD_analysis/DB2_alone.pdb` | the DB2 design, 73 residues (`SALEK…IYAK`) |

## Inputs not included

The AlphaFold 3 prediction tree, roughly 8,400 mmCIF files, is too large to
include. Only the four `features/scripts/run_*.py` read it, and every quantity
derived from it is already a column in `af3_analysis_merged.csv` or one of the
tables in `features/outputs/`, so the rest of the analysis runs without it.
