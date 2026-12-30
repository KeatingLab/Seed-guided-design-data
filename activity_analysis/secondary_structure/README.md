# secondary_structure

Helix / beta-sheet / coil composition of active versus inactive designs.

| Script | What it produces |
|---|---|
| `secondary_structure_vs_activity.py` | `secondary_structure_by_design.csv`, `secondary_structure_tests.csv`, `secondary_structure_by_activity.png` |

A ternary plot of the STRIDE-derived composition coloured by activity, with
boxplots per component and Mann-Whitney brackets, Holm-corrected across the
three components.

`secondary_structure_tests.csv` reports three populations: all designs with NGS
data (n = 1,397, 33 active), the quality-filtered subset (n = 1,074, 28 active),
and one design per backbone (n = 454, 26 active). The figure shows the first;
the other two are sensitivity checks.

The composition definition and the ternary are those of the ensemble-level
ternary in `seed_vs_noseed_analysis/seed_vs_no_seed_analysis.ipynb` cell 4:

    Helix      = Alpha_Helix_Percent
    Beta_Sheet = Beta_Strand_Percent + Beta_Bridge_Percent
    Coil       = Coil_Percent + Turn_Percent + 3-10_Helix_Percent

each then renormalised to sum to 100%. What is added here is the split by
activity and the distributional comparison.
