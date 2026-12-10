#!/usr/bin/env bash
# TAPFM inference on the held-out val/test slides of the BLCA manifest.
# Evaluates every periodic checkpoint, selects the best on val macro-AUC,
# and reports its test metrics. Run AFTER training finishes (needs the GPU).
set -euo pipefail
cd "$(dirname "$0")/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python

"$PY" inference_blca.py \
    --pfm hopt \
    --splits_csv_path ../BLCA/manifest_withsplits.csv \
    --tile_coords_csv_path ../BLCA/tile_coords_20x.csv \
    --slides_dir_path /run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image \
    --model_dir /home/iit-du/tapfm_results/blca_hopt_shrink \
    --outdir /home/iit-du/tapfm_results/blca_hopt_shrink/inference \
    --k 512 \
    --batch_size 128 \
    "$@"