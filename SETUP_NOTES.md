# TAPFM on TCGA-BLCA — setup notes

> **This folder (`tapfmShrink`) = the BLCA TAPFM baseline (`tapfmMs/old/`) with one change: the tile attention score.**
> Baseline: CLS row of `softmax(QKᵀ/√d)` in the last block, mean over heads and patches.
> Here: CLS row of the adaptive ridge-shrinkage attention `softmax(τ·R̂)` (q, k standardized; `R` = their correlation;
> `R̂ = (1−δ)R + δ·diag(R)`, δ the within-domain shrinkage intensity clamped to [1e-4, 0.95]), from the same pretrained
> last-block qkv, then the same mean over heads and patches. The ViT forward and features are unchanged.
> τ is learnable per head (`score_log_tau` on the encoder, init √d = 8, saved in the tile checkpoints), trained through
> the existing attention loss in its own optimizer group: `--tau_lr` (default 1e-3), no weight decay.
> Code: `training_tapfm.shrinkage_cls_attention`, `utils_tapfm.add_score_tau`; CPU tests: `cd tapfm && python -m pytest tests -q`.
> Results go to `/home/iit-du/tapfm_results/blca_hopt_shrink{,_cv}`. The results below and in CV_NOTES.md are the **baseline's**.

Repo: `tapfm/` (cloned from https://github.com/pfmadaptation/tapfm.git)
Task: multi-label mutation prediction **PIK3CA + FGFR3** from H&E WSIs (TCGA-BLCA).

## Run training

```bash
bash run_training_blca.sh
```

- Python env: `/home/iit-du/miniconda3/envs/pathology` (torch 2.14 + CUDA, timm, openslide, bitsandbytes)
- Logs: `/home/iit-du/tapfm_results/blca_hopt/train.log`
- Checkpoints + metrics: `/home/iit-du/tapfm_results/blca_hopt/`
  (on the internal ext4 disk — the external data disk is **FAT32, 4GB max file size**,
  and encoder checkpoints are ~7GB)
- Resume: just re-run the same command; it picks up `checkpoint_tile.pth` / `checkpoint_slide.pth`.

## Data format (what TAPFM expects, and where it came from)

| Input | File | Built from |
|---|---|---|
| Splits manifest | `BLCA/manifest_withsplits.csv` | `results/labels.csv` (FGFR3), `data/*/cbioportal_*_mutations.json` (PIK3CA, any non-silent mutation) |
| Tile coordinates | `BLCA/tile_coords_20x.csv` | `results/tiles_out/*/coords.npy` + `metadata.json`, re-centered to 0.5 µm/px (20x) |
| Slides | `/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image/*.svs` | used as-is |

Manifest columns: `slide_id, slide, patient_id, set, PIK3CA_Binary, FGFR3_Binary`
- `slide` = filename without `.svs`; `set` ∈ {train, val, test}
- 309 slides / 278 patients, **patient-grouped** stratified 70/15/15 split (seed 1634):
  209 train / 51 val / 49 test slides
- Train positives: FGFR3 28/209 (13.4%), PIK3CA 49/209 (23.4%)

Coords columns: `slide_id, x, y, mult` — (x, y) is the level-0 top-left; the loader reads
`224*mult` px at level 0 and resizes to 224. `mult = 0.5 / native_mpp` per slide.

Regenerate both CSVs any time with:
```bash
/home/iit-du/miniconda3/envs/pathology/bin/python prepare_blca_data.py
```

## Model choice & hardware adaptations

Paper used a single H100 80GB. This machine has an **RTX A4000 16GB**, so:

- **PFM = H-Optimus-0** (`--pfm hopt`). UNI and GigaPath weights are gated on HuggingFace
  and the local HF account is not authorized (H-Optimus-0 is). To use them later, request
  access at https://huggingface.co/MahmoodLab/UNI and
  https://huggingface.co/prov-gigapath/prov-gigapath, then run with `--pfm uni` / `--pfm gpath`.
- `--use_8bit_adam 1`: 8-bit AdamW states (bitsandbytes) — optimizer memory 8.8GB → 2.2GB
- `--grad_checkpointing 1`: activation recomputation — K=64 tile graphs fit in 16GB
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: less fragmentation
- `--save_freq 5`: periodic checkpoints every 5 epochs (disk space); latest always saved
- `--drop 0.0`: use all training slides (repo default 0.95 keeps only 5% — demo mode)

These are the only deviations from the paper's recipe (which used full-precision AdamW
on an 80GB GPU); the TAPFM dual-graph training logic is unchanged.

## Code changes made to the repo (all in `tapfm/`)

1. `utils_tapfm.py`: `cucim` import made optional (unused dependency, not installed).
2. `utils_tapfm.py`: normalization selected per PFM (H-Optimus stats vs ImageNet for UNI/GigaPath);
   `SlideSequentialDataset` takes a `pfm` argument.
3. `training_tapfm.py`: CLS-attention extraction rewritten to capture the last block's input
   via a pre-hook and compute attention **outside** the checkpointed region (the original
   forward-hook version crashes with gradient checkpointing; math is identical).
   Head counts / register tokens are taken from the model (works for uni/gpath/hopt).
4. `training_tapfm.py`: loss class weights & alpha computed from the training manifest
   instead of hardcoded BLCA values.
5. `training_tapfm.py`: `--use_8bit_adam`, `--grad_checkpointing` flags; gradients freed
   after each optimizer step (`set_to_none=True`) to fit 16GB; autocast weight cache
   disabled for the tile forward.

## Final results (20 epochs, H-Optimus-0, 16GB A4000)

Training: 7h37m. Model selection on validation macro-AUC (best = epoch 20).

Held-out **test set** (49 slides; 12 PIK3CA+, 6 FGFR3+):

| Gene | Test AUC | FPR | FNR |
|---|---|---|---|
| PIK3CA | 0.559 | 0.216 | 0.583 |
| FGFR3 | **0.942** | 0.140 | 0.000 |
| macro | 0.750 | — | — |

Validation/test macro-AUC by checkpoint: ep5 0.675/0.634, ep10 0.701/0.715,
ep15 0.700/0.748, ep20 **0.716/0.750** (no overfitting across checkpoints).

FGFR3 matches the paper's TCGA-BLCA benchmark (0.902 AUC with H-Optimus-0 + TAPFM).
PIK3CA is at chance level; its validation AUC is flat across all checkpoints
(0.54-0.58), i.e. the model never learns it in this joint multi-label setup —
likely label heterogeneity / weak morphological signal / the shared attention being
dominated by the strong FGFR3 signal, on a small cohort (194 training patients).
Options: train PIK3CA as a single-label model, restrict to hotspot mutations, or
increase cohort/tiles.

Per-slide predictions: `inference/predictions_test_best.csv`; all metrics:
`inference/summary.json`.

## Inference pipeline

`tapfm/inference_blca.py` (adapted from the repo's `inference_tapfm.py`, which was
hardcoded for GigaPath and a different manifest format) runs automatically after
training completes, via:

```bash
bash run_inference_blca.sh
```

- Evaluates every periodic checkpoint (epochs 5/10/15/20) on **val and test** slides
- 512 tiles/slide (8× training), no augmentation, same attention aggregation as training
- Selects the checkpoint with best **val macro-AUC** (model selection as in the paper)
- Reports its **test** AUC/FPR/FNR per gene

Outputs in `/home/iit-du/tapfm_results/blca_hopt/inference/`:
- `summary.json` — all checkpoint metrics + best selection + final test metrics
- `predictions_{val,test}_epochNNN.csv` — per-slide probabilities and labels
- `predictions_test_best.csv` — test predictions of the selected checkpoint

The training script itself reports per-epoch metrics on the training slides in
`metrics_epoch_*.json` and `convergence.csv`.