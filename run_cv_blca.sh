#!/usr/bin/env bash
# 5-fold patient-grouped cross-validation of TAPFM (adaptive-shrinkage tile attention score) on TCGA-BLCA.
# Usage: ./run_cv_blca.sh [-- extra training args]   e.g.  FOLDS="0 1" ./run_cv_blca.sh
# Env: FOLDS (default "0 1 2 3 4"), TARGETS (default FGFR3_Binary), CV_OUT (output root)
# Each fold trains, then selects the checkpoint on val macro-AUC and reports test metrics.
# Re-running resumes: finished folds (inference/summary.json present) are skipped and
# interrupted training resumes from its checkpoint.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image
FOLDS=${FOLDS:-"0 1 2 3 4"}
TARGETS=${TARGETS:-"FGFR3_Binary"}
CV_OUT=${CV_OUT:-/home/iit-du/tapfm_results/blca_hopt_shrink_cv}

"$PY" ../make_cv_folds.py

for f in $FOLDS; do
    OUT="$CV_OUT/fold$f"
    MAN="$ROOT/BLCA/cv/manifest_fold$f.csv"
    if [ -f "$OUT/inference/summary.json" ]; then echo "fold $f done, skipping"; continue; fi
    echo "=== fold $f: training ==="
    "$PY" training_tapfm.py \
        --pfm hopt --target_list $TARGETS \
        --splits_csv_path "$MAN" \
        --tile_coords_csv_path ../BLCA/tile_coords_20x.csv \
        --slides_dir_path "$SLIDES" \
        --outdir "$OUT" \
        --nepochs 20 --lr 1e-6 --k_per_gpu 64 --tilesize 224 --drop 0.0 \
        --use_8bit_adam 1 --grad_checkpointing 1 --save_freq 5 "$@" 2>&1 | tee -a "$OUT.train.log"
    echo "=== fold $f: inference ==="
    "$PY" inference_blca.py \
        --pfm hopt --target_list $TARGETS \
        --splits_csv_path "$MAN" \
        --tile_coords_csv_path ../BLCA/tile_coords_20x.csv \
        --slides_dir_path "$SLIDES" \
        --model_dir "$OUT" --outdir "$OUT/inference" \
        --k 512 --batch_size 128 2>&1 | tee -a "$OUT.inference.log"
done

"$PY" ../aggregate_cv.py --cv_dir "$CV_OUT" --targets $TARGETS
