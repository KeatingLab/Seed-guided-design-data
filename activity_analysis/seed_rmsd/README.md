# seed_rmsd

How closely active designs hold the originally docked seed geometry.

| Script | What it produces |
|---|---|
| `seed_rmsd_vs_activity.py` | `seed_rmsd_vs_activity.csv`, `seed_rmsd_vs_activity.png` |
| `seed_rmsd_threshold.py` | `seed_rmsd_by_cutoff.csv` |

Seed backbone RMSD is `RMSD_NonDesignable` in `library_analysis/library_data.csv`:
the backbone (N, CA, C) RMSD of the non-designable (seed) residues of chain A
between the RFdiffusion backbone - the originally docked seed positions - and
the AF2 initial-guess model. It is independently superimposed, so it measures
deviation of the seed geometry rather than docking-pose accuracy.

Among active designs the maximum is set by DB3, at 3.218 A, so a bound of
**< 3.3 A** covers every active design under both the ER > 1 and the ER > 2
cutoff. `seed_rmsd_by_cutoff.csv` gives the median, 95th percentile, maximum and
the tightest one-decimal covering bound at each candidate cutoff.
