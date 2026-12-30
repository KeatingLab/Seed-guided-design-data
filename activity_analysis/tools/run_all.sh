#!/bin/bash
# Run every analysis script in dependency order, from anywhere.
#
# Each script writes its tables into the outputs/ directory beside it, so after
# a clean run `git status` reports any table that has changed.
#
#   bash tools/run_all.sh            # run everything
#   bash tools/run_all.sh --list     # just print the order
#
# The four features/scripts/run_*.py are not included: they need PyRosetta, the
# ESM3dG checkpoints, the Dunbrack ipsae.py and the AlphaFold 3 predictions,
# none of which ship with this repository. Their outputs are committed.
#
# The two notebooks are not run either - they reproduce figures that the .py
# scripts beside them already draw. Run them in Jupyter if you want their
# executed form.

set -u
A=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

ORDER=(
  features/scripts/build_master_features.py
  connector_length/scripts/connector_length_tables.py
  connector_length/scripts/connector_length_models.py
  connector_length/scripts/connector_length_binned_models.py
  connector_length/scripts/connector_length_outcome_curves.py
  connector_length/scripts/connector_length_sweep.py
  feature_correlations/scripts/correlation_matrix_library_metrics.py
  feature_correlations/scripts/correlation_matrix_all_metrics.py
  feature_discrimination/scripts/single_feature_auc.py
  seed_rmsd/scripts/seed_rmsd_vs_activity.py
  seed_rmsd/scripts/seed_rmsd_threshold.py
  secondary_structure/scripts/secondary_structure_vs_activity.py
  interface_ddG/scripts/ddG_by_contact_class.py
  dynamic_range/scripts/per_position_dynamic_range.py
  discrimination_models/scripts/discrimination_logreg.py
  discrimination_models/scripts/discrimination_robustness.py
  discrimination_models/scripts/stability_feature_models.py
  discrimination_models/scripts/esm3dg_vs_composition.py
  remd_cd_checks/scripts/remd_frame_audit.py
  remd_cd_checks/scripts/cd_mre_correction.py
)

if [ "${1:-}" = "--list" ]; then
  printf '%s\n' "${ORDER[@]}"
  exit 0
fi

log=$(mktemp -d)
fail=0
for rel in "${ORDER[@]}"; do
  printf '  %-58s ' "$rel"
  d=$A/$(dirname "$rel"); b=$(basename "$rel")
  if ( cd "$d" && python "$b" > "$log/$b.out" 2> "$log/$b.err" ); then
    echo ok
  else
    echo FAILED
    sed 's/^/      /' "$log/$b.err" | tail -15
    fail=1
  fi
done

echo
echo "stdout and stderr per script: $log"
if [ $fail -ne 0 ]; then
  echo 'at least one script failed'
  exit 1
fi
echo 'all scripts completed; `git status` now shows any table that changed'
