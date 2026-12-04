# Shared settings, sourced by the run scripts. Edit here OR export the variables beforehand.
# Run all scripts from the repository root, with the conda env active and `pip install -e .` done.

# --- own EEG data (not distributed; see README "Data") -------------------------------
export CRIT_RESTING_DIR="${CRIT_RESTING_DIR:-/data/eeg_data/resting files/}"
export CRIT_TASK_DIR="${CRIT_TASK_DIR:-/data/eeg_data/task files/}"
export CRIT_PARADIGM_CSV="${CRIT_PARADIGM_CSV:-/data/eeg_data/metadata/paradigm_file_EEG_experiment.csv}"
export CRIT_ELECTRODE_TXT="${CRIT_ELECTRODE_TXT:-/data/eeg_data/metadata/Electrode_Names.txt}"
export CRIT_SL_DIR="${CRIT_SL_DIR:-$PWD/work/sl_voxel_raw}"            # source time courses written here
export CRIT_RESULTS_DIR="${CRIT_RESULTS_DIR:-criticality_results_voxel_v7}"

# --- open dataset ---------------------------------------------------------------------
export DS004148_DIR="${DS004148_DIR:-$PWD/ds004148}"

# --- parallelism ------------------------------------------------------------------------
export NJOBS="${NJOBS:-8}"

# --- folder names used by the manuscript scripts (do not rename) --------------------
export LM_DIR="criticality_results_voxel_v7_lm_cortical"         # length-matched results CSV
export STATS_DIR="criticality_statistics_v2_PRIMARY_cortical"    # group statistics
export GATE_DIR="stage0b_results_v2"                             # surface-source gate test

# make the modules in src/ importable even if `pip install -e .` was not run
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
