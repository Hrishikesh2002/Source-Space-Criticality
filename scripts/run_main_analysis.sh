#!/usr/bin/env bash
# Main analysis on the authors' own 64-channel EEG (N = 15). Requires the private data;
# without it use scripts/smoke_test.sh and scripts/run_ds004148_replication.sh.
# Long-running: each numbered step can also be run alone. Outputs go to the current directory.
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/config.sh
S=stages; N=$NJOBS

echo "== 1. Source localisation + per-region criticality metrics (block-aware) =="
python src/criticality_voxel_pipeline_v7.py            # -> $CRIT_RESULTS_DIR/all_subjects_all_conditions_criticality.csv

echo "== 2. Length-matched rest (primary analysis) =="
python $S/stage4_length_matched.py --input "$CRIT_RESULTS_DIR/all_subjects_all_conditions_criticality.csv" \
       --output "$LM_DIR" --n-jobs $N

echo "== 3. Group statistics, equivalence/Bayes factors =="
python src/criticality_voxel_statistics_v2.py --input "$LM_DIR/all_subjects_all_conditions_criticality.csv" --output "$STATS_DIR"
python src/criticality_equivalence.py         --input "$LM_DIR/all_subjects_all_conditions_criticality.csv" --output "$STATS_DIR"

echo "== 4. Validation: calibrated simulations (needed by stage 10) =="
python src/criticality_validation_v3.py --experiment calibrate --output criticality_validation_v3_cal
python src/criticality_validation_v3.py --experiment all --n-jobs $N --output criticality_validation_v3_results \
       --params criticality_validation_v3_cal/calibrated_params.json
python src/criticality_forward_simulation.py --experiment both --n-voxels 40
python utils/check_validation_outputs.py criticality_validation_v3_results

echo "== 5. Robustness / control stages =="
python $S/stage0_resolution.py --output stage0_results
python $S/stage0b_gate.py --subject 002 --spacing ico3 --output "$GATE_DIR"
python $S/stage1_alpha_fieldstandard.py extract --n-jobs $N && python $S/stage1_alpha_fieldstandard.py analyse
python $S/stage2_artifacts.py extract && python $S/stage2_artifacts.py analyse
python $S/stage2b_discriminate.py analyse
python $S/stage3_cleaned_rerun.py run --n-jobs $N && python $S/stage3_cleaned_rerun.py compare
python $S/stage5_lobar.py extract --n-jobs $N && python $S/stage5_lobar.py analyse --gate-csv "$GATE_DIR/gate_region_stats.csv"
python $S/stage6_sensor_lobar.py extract --n-jobs $N && python $S/stage6_sensor_lobar.py compare
python $S/stage7_scale_resolved.py extract --n-jobs $N && python $S/stage7_scale_resolved.py analyse
python $S/stage8_behaviour.py --scores cognitive_scores.csv      # needs the private behavioural scores
python $S/stage9_region_screen.py --input "$LM_DIR/all_subjects_all_conditions_criticality.csv" \
       --gate-csv "$GATE_DIR/gate_region_stats.csv" --output stage9_region_screen
python $S/stage10_focal_shift.py simulate --params criticality_validation_v3_cal/calibrated_params.json --n-jobs $N
python $S/stage10_focal_shift.py analyse --real-screen stage9_region_screen/region_screen.csv \
       --real-het stage5_lobar_results/lobar_heterogeneity_friedman.csv
python $S/stage11_source_vs_sensor_difference.py
python $S/stage12_geo_word_evidence.py --input "$LM_DIR/all_subjects_all_conditions_criticality.csv" --stats-dir "$STATS_DIR"

echo "== 6. Manuscript tables and figures =="
python manuscript_tools/make_manuscript_tables.py --out tables
python manuscript_tools/make_manuscript_figures.py --out figures
python manuscript_tools/make_dfa_fluctuation_figure.py --input stage7_scale_results/fluctuation_long.csv --out figures
echo "Done."
