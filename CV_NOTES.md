# 5-fold cross-validation of TAPFM on TCGA-BLCA (FGFR3) — process log

> Baseline TAPFM (standard CLS attention score): these are the numbers to compare the shrinkage-score run against.
> See the note at the top of SETUP_NOTES.md.

## Setup
- Model: TAPFM with H-Optimus-0 (`--pfm hopt`), FGFR3 only (`--target_list FGFR3_Binary`, single label)
- Data: 309 slides / 278 patients, from `BLCA/manifest_withsplits.csv` + `BLCA/tile_coords_20x.csv`
- GPU: RTX A4000 16GB (8-bit AdamW, gradient checkpointing)
- Seed: 1634 (ours; set in `make_cv_folds.py`). Not taken from the paper.

## Steps
1. **Build folds** (`make_cv_folds.py`):
   - Collapse to one row per patient; strata = FGFR3 x PIK3CA label combination (rare strata merged).
   - `StratifiedKFold(n_splits=5, shuffle=True, random_state=1634)` over PATIENTS -> blocks 0..4.
     All slides of a patient stay in one block (no patient leakage; verified: 0 overlap in every fold).
2. **Assign sets per fold i** (writes `BLCA/cv/manifest_fold{i}.csv`):
   - test = block i
   - val  = block (i+1) % 5
   - train = the other 3 blocks  (60 / 20 / 20 split; NOT 80% train)
3. **Train fold i** (`training_tapfm.py`): 20 epochs, lr 1e-6 (aggregator lr x10), k_per_gpu 48,
   drop 0.0, tilesize 224, save every 5 epochs -> `checkpoint_{tile,slide}_{005,010,015,020}.pth`.
   Output dir: `/home/iit-du/tapfm_results/blca_hopt_cv/fold{i}/`.
4. **Inference fold i** (`inference_blca.py`): for each checkpoint, predict val and test
   (512 tiles/slide, no augmentation); save `predictions_{val,test}_epochNNN.csv`.
5. **Select checkpoint**: the one with the best VAL AUC; its TEST metrics are the fold's result
   (`inference/summary.json`, `inference/predictions_test_best.csv`).
6. **Repeat** for folds 0-4 (`run_cv_blca.sh`; finished folds are skipped on re-run).
7. **Aggregate** (`aggregate_cv.py`): per-fold test AUC, mean +/- SD over folds, pooled AUC,
   patient-level bootstrap 95% CI.

Run: `cd /run/media/iit-du/DISK_SSD_1T/TAFPM && nohup bash run_cv_blca.sh --k_per_gpu 48 > cv_run.log 2>&1 &`
(use `bash`, the disk is FAT32 so the exec bit does not stick)

## Results (FGFR3, test AUC at the val-selected epoch)
| Fold | Selected epoch | Val AUC | Test AUC | Test pos/slides |
|---|---|---|---|---|
| 0 | 15 | 0.882 | 0.831 | 8/56 |
| 1 | 5  | 0.590 | 0.938 | 8/62 |
| 2 | 10 | 0.830 | 0.654 | 7/69 |
| 3 | 20 | 0.887 | 0.536 | 10/60 |
| 4 | 10 | 0.831 | 0.775 | 8/62 |

Mean 0.747 +/- 0.156 (SD over folds); pooled AUC 0.704, bootstrap 95% CI 0.596-0.811.
Earlier single split (seed 1634, 70/15/15): test AUC 0.942, 95% CI 0.86-1.00 (6 positives).

## Deviations / caveats
- k_per_gpu 48 (64 ran out of memory); 8-bit AdamW + grad checkpointing (GPU memory).
- Training uses 60% of patients per fold, not 80%.
- Val sets have ~7-8 positives, so checkpoint selection is noisy; val AUC did not predict test AUC.
- Train AUC reaches ~0.999 in every fold (overfitting).
- The paper trains on institutional MSKCC data and tests on TCGA-BLCA externally; this is in-cohort CV,
  so it is not directly comparable to the paper's 0.902.
- Fold 3: 10 positive slides come from only 7 patients; 3 patients with 2 slides each were all missed.
- Not yet checked: FGFR3 label definition (hotspot vs any non-silent mutation).
