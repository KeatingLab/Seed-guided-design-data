# discrimination_models

Whether the design metrics, taken together, predict activity.

| Script | Produces |
|---|---|
| `discrimination_logreg.py` / `.ipynb` | `discrimination_results.csv`, `discrimination_results_per_fold.csv`, `discrimination_coefficients.csv`, `cv_fold_indices.csv`, `discrimination_coefficients.png`, `discrimination_model_comparison.png` |
| `discrimination_robustness.py` | `discrimination_permutation_null.csv`, `discrimination_label_sensitivity.csv`, `discrimination_robustness.png` |
| `stability_feature_models.py` | `stability_feature_results.csv`, `stability_single_feature_auc.csv`, `stability_permutation_null.csv`, `stability_feature_comparison.png` |
| `esm3dg_vs_composition.py` | `esm3dg_vs_composition_correlations.csv`, `esm3dg_vs_composition_models.csv` |

Cross-validated l2 logistic regression,
`Pipeline(median impute -> standardize -> LogisticRegression)`, over
pre-specified feature sets: amino-acid composition alone, bound-unbound RMSD
alone, four metrics named in advance, the structural metrics, and the
combination of structural metrics with composition.

## Cross-validation

Folds are `StratifiedGroupKFold(5, shuffle=True, random_state=0)` **grouped by
`new_backbone_name`**. 946 of the 1,402 designs are `reseq` variants sharing
just 456 backbones, so ungrouped folds would place near-identical sequences in
both train and test and inflate CV AUROC. The realised assignment is saved to
`cv_fold_indices.csv`.

Imputation and scaling are fit inside each training fold, never on the full
dataset. No feature is selected on its full-data AUROC, and the label and
anything derived from it are excluded from every feature set.

Keeping backbones intact costs balance: the 33 positives fall 17, 4, 2, 5, 5
across the five folds, because one backbone carries many of them. That is why
the fold-to-fold spread is wide and why the permutation null below matters more
than any single point estimate.

## Interpretation

Under the ER > 2 label there are 33 positives among 1,397 designs, so every
model here rests on very few events. Amino-acid composition alone is the
strongest, at a cross-validated AUROC of 0.68 +/- 0.13. The structural metrics
alone sit at chance, 0.51, and adding them to composition does not improve on
composition by itself, 0.62.

`discrimination_robustness.py` is what those figures should be read against. It
re-runs the whole cross-validation on shuffled labels, giving an empirical
p-value and showing what this pipeline returns on noise at this sample size and
prevalence, and it repeats every model under all five activity definitions.

`stability_feature_models.py` asks whether the Rosetta monomer score or ESM3dG,
both stability terms, add anything on top. `esm3dg_vs_composition.py` asks
whether ESM3dG explains the composition signal, since composition carries signal
where the structural metrics do not.
