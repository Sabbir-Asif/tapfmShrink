#!/usr/bin/env bash
# TAPFM training on TCGA-BLCA (PIK3CA + FGFR3 multi-label) with H-Optimus-0
# Hardware: single NVIDIA RTX A4000 16GB
#   --use_8bit_adam 1     : 8-bit AdamW states (bitsandbytes) -> fits ViT-giant optimizer in 16GB
#   --grad_checkpointing 1: recompute activations in backward -> fits K=64 tile graphs in 16GB
# Data prepared by ../prepare_blca_data.py from the pathology_image_processing project:
#   BLCA/manifest_withsplits.csv : 309 slides, patient-grouped 70/15/15 split
#   BLCA/tile_coords_20x.csv     : level-0 coords + mult for 224px tiles at ~0.5 mpp (20x)
# NOTE: outdir is on the internal ext4 disk because the external data disk is FAT32
#       (4GB max file size; encoder checkpoints are ~7GB)
set -euo pipefail
cd "$(dirname "$0")/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image

"$PY" training_tapfm.py \
    --pfm hopt \
    --target_list PIK3CA_Binary FGFR3_Binary \
    --splits_csv_path ../BLCA/manifest_withsplits.csv \
    --tile_coords_csv_path ../BLCA/tile_coords_20x.csv \
    --slides_dir_path "$SLIDES" \
    --outdir /home/iit-du/tapfm_results/blca_hopt_shrink \
    --nepochs 20 \
    --lr 1e-6 \
    --k_per_gpu 64 \
    --tilesize 224 \
    --drop 0.0 \
    --use_8bit_adam 1 \
    --grad_checkpointing 1 \
    --save_freq 5 \
    "$@"