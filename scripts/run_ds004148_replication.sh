#!/usr/bin/env bash
# Replication on the public OpenNeuro dataset ds004148 (N = 60, 3 sessions). Needs no private data.
# Download is ~tens of GB; stage 14 is the slow step (hours on 10-12 cores).
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/config.sh
S=stages
OUT14=stage14_results

if [ ! -d "$DS004148_DIR" ]; then
  echo "== Downloading ds004148 (anonymous S3) =="
  aws s3 sync --no-sign-request s3://openneuro.org/ds004148 "$DS004148_DIR"
fi

echo "== 14. Source-space metrics on ds004148 =="
python $S/stage14_ds004148_adapter.py inspect  --bids "$DS004148_DIR"
python $S/stage14_ds004148_adapter.py channels --bids "$DS004148_DIR" --out common_channels.txt
python $S/stage14_ds004148_adapter.py run      --bids "$DS004148_DIR" --out $OUT14 --channel-list common_channels.txt
python $S/stage14_ds004148_adapter.py merge    --out $OUT14

IN=$OUT14/region_metrics_long.csv
echo "== 15-22. Analyses =="
python $S/stage15_ds004148_analysis.py          --input $IN --out stage15_results
python $S/stage16_scalp_vs_source_ds004148.py   --input $IN --out stage16_results
python $S/stage17_task_equivalence.py           --input $IN --out stage17_results
python $S/stage18_mixed_effects.py              --input $IN --out stage18_results
python $S/stage20_bandpower.py extract --bids "$DS004148_DIR" --out stage20_results --channel-list common_channels.txt
python $S/stage20_bandpower.py merge   --out stage20_results
python $S/stage20_bandpower.py analyse --input $IN --bandpower stage20_results/bandpower_long.csv --out stage20_results
python $S/stage19_decoding.py --input $IN --out stage19_results --bandpower stage20_results/bandpower_long.csv --compare
python $S/stage21_region_maps.py --input $IN --out stage21_results --bandpower stage20_results/bandpower_long.csv
python $S/stage22_ds_descriptives.py --input $IN --out tables
echo "Done."
