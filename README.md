# Source-space criticality-related EEG measures during memory encoding

Official implementation of

> Pable H., Pham M. D., D'Angiulli A., Chhabra R. (2026). **Temporal persistence of cortical activity increases during memory encoding: a validated source-space analysis of criticality-related EEG measures.** *Frontiers in Computational Neuroscience*, 20. https://doi.org/10.3389/fncom.2026.1986869

## What this repository contains

A voxel-level, source-space pipeline that estimates criticality-related measures from EEG, plus the validation and robustness analyses reported in the paper.

- **Source localisation.** 64-channel EEG is projected with sLORETA (free orientation, depth 0.8, λ² = 1/9) onto a 10 mm volumetric grid on the `fsaverage` template (3-layer BEM). The 295 cortical grid points are labelled with 67 Desikan–Killiany regions; `aparc+aseg` is used only to label grid points.
- **Metrics (11).** Branching ratio / MR index, avalanche exponents, DFA exponent, Hurst exponent, autocorrelation decay, spectral exponent, susceptibility, CV, and eigenvalue-based measures. All sequential metrics are **block-aware**: block boundaries (GEO 1–3, WORD 1–3) are never treated as continuous time.
- **Statistics.** Shapiro-gated paired tests, Hedges' g (negative = higher in the second condition), BH-FDR and max-T sign-flip permutation, JZS Bayes factors, TOST equivalence, mixed models, cross-validated decoding with permutation tests, ICC reliability and bootstrap.
- **Validation.** Forward→inverse ground-truth simulations, stimulus-locked-response controls, artefact/ocular/length-matching controls, and replication on the open dataset **OpenNeuro ds004148**.

The paper describes the findings as consistent with, not specific to, criticality.

## Repository layout

```
src/               core pipeline, metrics, statistics, simulations   (installed as modules)
stages/            numbered analysis stages (stage0 ... stage22)
manuscript_tools/  build the manuscript tables and figures
utils/             helpers (acquisition-filter estimate, validation output check)
scripts/           config.sh, smoke_test.sh, run_main_analysis.sh, run_ds004148_replication.sh
environment.yml    conda environment (recommended)
requirements.txt   pip alternative
```

## 1. Installation

```bash
git clone https://github.com/<user>/source-space-criticality-eeg.git
cd source-space-criticality-eeg
conda env create -f environment.yml      # creates env "criticality" and installs this repo (editable)
conda activate criticality
```

Without conda: create a Python 3.10 virtual environment, then `python -m pip install -r requirements.txt && python -m pip install -e .`.

The stage scripts import the modules in `src/`. The editable install makes that work everywhere, and the scripts in `scripts/` also add `src/` to `PYTHONPATH` themselves. If you run a stage script by hand in an environment where the repo was not installed, either run `python -m pip install -e .` first or `export PYTHONPATH=$PWD/src`. Run all commands **from the repository root**.

## 2. Check the installation (no data needed)

```bash
bash scripts/smoke_test.sh
```

This runs every script's built-in self-test on synthetic data (about 2.5 minutes on a laptop-class CPU) and ends with `ALL PASSED`. Some self-tests download the `fsaverage` template through MNE on first use, so internet access is needed once.

## 3. Reproduce the open-data replication (no private data needed)

```bash
bash scripts/run_ds004148_replication.sh
```

Downloads OpenNeuro **ds004148** (N = 60, 3 sessions; eyes closed/open, subtraction, memory, music) with `aws s3 sync --no-sign-request` (needs the AWS CLI; set `DS004148_DIR` to reuse an existing copy), runs the source-space pipeline on it (stage 14, the slow step: hours on 10–12 cores) and then the group analyses (stages 15–22). Results are written to `stage14_results/` … `stage22`/`tables/`.

## 4. Reproduce the main analysis (own data, N = 15)

The 64-channel EEG recordings (Neuroscan `.cnt`), the paradigm file and the behavioural scores are **not public** (ethics approval does not cover open release). Researchers who obtain equivalent data can point the pipeline at it with environment variables, with no code edits:

| Variable | Meaning |
|---|---|
| `CRIT_RESTING_DIR` / `CRIT_TASK_DIR` | folders with resting and task `.cnt` files |
| `CRIT_PARADIGM_CSV` | paradigm file defining the rest, GEO and WORD blocks |
| `CRIT_ELECTRODE_TXT` | electrode names |
| `CRIT_SL_DIR` | where source time courses are written (large) |
| `CRIT_RESULTS_DIR` | where per-region metrics are written |

Subject IDs (`SUBJECT_IDS`) and analysis constants are at the top of `src/criticality_voxel_pipeline_v7.py`. Then:

```bash
bash scripts/run_main_analysis.sh        # all steps in order; each step can also be run alone
```

Steps: (1) source localisation and per-region metrics → (2) length-matched rest → (3) group statistics, equivalence and Bayes factors → (4) validation simulations → (5) robustness stages 0–12 → (6) manuscript tables and figures. Each script documents its inputs and outputs in its docstring and accepts `--help`.

### Stage index

| Stage | Question |
|---|---|
| `stage0_resolution`, `stage0b_gate` | Resolution of the sLORETA operator; cortical-surface gate test |
| `stage1_alpha_fieldstandard` | Alpha-band and field-standard checks |
| `stage2_artifacts`, `stage2b_discriminate`, `stage3_cleaned_rerun` | Do effects survive artefact and ocular removal? |
| `stage4_length_matched` | Rest vs task with matched lengths |
| `stage5_lobar`, `stage6_sensor_lobar` | Lobar and regional effects; source vs scalp |
| `stage7_scale_resolved` | Time-scale-resolved persistence |
| `stage8_behaviour` | Relation to memory performance |
| `stage9_region_screen`, `stage10_focal_shift` | Region screen; matched focal-shift simulation |
| `stage11_source_vs_sensor_difference` | Direct source-vs-scalp sensitivity test |
| `stage12_geo_word_evidence` | Evidence regarding GEO vs WORD |
| `stage14` → `stage15` → `stage16` (ds004148) | Replication on the open dataset |
| `stage17_task_equivalence`, `stage18_mixed_effects` | Task equivalence; all-session mixed models |
| `stage19_decoding`, `stage20_bandpower`, `stage21_region_maps`, `stage22_ds_descriptives` | Decoding, band-power controls, region maps, descriptives |

## Compute and reproducibility notes

- Developed on a Linux server with 31 GB RAM, one GPU (not required by the code) and 10–12 CPU cores. Use `NJOBS=<n>` (default 8) to set parallelism.
- Random procedures (bootstrap, permutation, simulation) are not guaranteed to reproduce digit for digit across library versions or core counts; point estimates and conclusions should agree, resampling-based intervals and p-values may differ slightly.
- Pinned versions (the ones used for the paper): Python 3.10.20, numpy 2.2.5, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.9, MNE 1.12.1, scikit-learn 1.7.2, statsmodels 0.15.0, joblib 1.5.3, nibabel 5.4.2, nilearn 0.14.0. These are set in `environment.yml` and `requirements.txt`. Newer versions should work but were not used for the reported results.
- Manuscript scripts read intermediate folders by fixed names (set in `scripts/config.sh`); do not rename them.

## Citation

See `CITATION.cff`, or:

```bibtex
@article{pable_criticality_eeg,
  author  = {Pable, Hrishikesh and Pham, Martin D. and D'Angiulli, Amedeo and Chhabra, Robin},
  title   = {Temporal persistence of cortical activity increases during memory encoding: a validated source-space analysis of criticality-related {EEG} measures},
  journal = {Frontiers in Computational Neuroscience},
  volume  = {20},
  year    = {2026},
  issn    = {1662-5188},
  doi     = {10.3389/fncom.2026.1986869},
  url     = {https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2026.1986869}
}
```

## Licence

MIT (see `LICENSE`). Please cite the paper if you use this code.
