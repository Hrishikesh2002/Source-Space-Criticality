#!/usr/bin/env bash
# Checks the installation WITHOUT any EEG data: runs every script's built-in self-test on
# synthetic data (a few minutes). A clean run means the environment is set up correctly.
set -uo pipefail
cd "$(dirname "$0")/.."
# make the modules in src/ importable even if `pip install -e .` was not run
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
W=$(mktemp -d); fail=0
run() { n=$1; shift; if timeout 600 "$@" >"$W/$n.log" 2>&1; then echo "PASS  $n"; else echo "FAIL  $n  (log: $W/$n.log)"; fail=1; fi; }
run block_aware_metrics python src/block_aware_metrics.py
run import_modules     python -c "import block_aware_metrics, criticality_voxel_pipeline_v7, criticality_voxel_statistics_v2, criticality_equivalence"
for s in stage2_artifacts stage2b_discriminate stage3_cleaned_rerun stage6_sensor_lobar stage7_scale_resolved stage20_bandpower stage14_ds004148_adapter stage5_lobar stage1_alpha_fieldstandard stage10_focal_shift stage15_ds004148_analysis; do
  run $s python stages/$s.py selftest; done
for s in stage0_resolution stage0b_gate stage4_length_matched stage8_behaviour stage9_region_screen; do
  run $s python stages/$s.py --selftest; done
run tables python manuscript_tools/make_manuscript_tables.py --selftest --out "$W/tables"
[ $fail -eq 0 ] && echo "ALL PASSED" || echo "SOME FAILED"; exit $fail
