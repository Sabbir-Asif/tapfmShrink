"""Inference / evaluation for TAPFM trained on TCGA-BLCA (PIK3CA + FGFR3).

Adapted from inference_tapfm.py for:
  - any supported PFM (default hopt) instead of hardcoded gpath
  - the manifest + tile-coords CSVs produced by ../prepare_blca_data.py
    (no tissue re-detection; same tiles distribution as training)
  - automatic checkpoint discovery and model selection on the validation set

For every periodic checkpoint (checkpoint_tile_NNN.pth / checkpoint_slide_NNN.pth):
  1. predict on val and test slides (K sampled tiles per slide, no augmentation)
  2. compute AUC / FPR / FNR per gene and macro/micro
The checkpoint with the best validation macro-AUC is selected (as in the paper)
and its test metrics are the final reported result.

Outputs (under --outdir):
  predictions_{val,test}_epochNNN.csv : per-slide probabilities + labels
  summary.json                        : metrics for all checkpoints + best selection
  predictions_test_best.csv           : test predictions of the selected checkpoint
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

import utils_tapfm
from training_tapfm import get_cls_attention_weights_features


def build_transform(pfm):
    if pfm == 'hopt':
        mean, std = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def fmt_per_class(metrics, targets):
    return " ".join(f"{t.replace('_Binary', '')}={metrics['per_class'][f'class_{j}']['auc']:.4f}"
                    for j, t in enumerate(targets))


def discover_checkpoints(model_dir):
    pairs = []
    for tile_path in sorted(glob.glob(os.path.join(model_dir, 'checkpoint_tile_*.pth'))):
        m = re.search(r'checkpoint_tile_(\d+)\.pth$', tile_path)
        if not m:
            continue
        epoch = int(m.group(1))
        slide_path = os.path.join(model_dir, f'checkpoint_slide_{epoch:03d}.pth')
        if os.path.isfile(slide_path):
            pairs.append((epoch, tile_path, slide_path))
    return pairs


@torch.no_grad()
def predict_slide(tile_model, slide_model, slide_obj, tile_rows, args, transform, device):
    """Sample K tiles, encode, attention-weight, aggregate -> probabilities."""
    if len(tile_rows) >= args.k:
        tile_rows = tile_rows.sample(n=args.k, random_state=args.seed)
    # else: use all available tiles

    feats, attns = [], []
    rows = list(tile_rows.itertuples(index=False))
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start:start + args.batch_size]
        tiles = []
        for r in batch_rows:
            size = int(np.round(args.tilesize * r.mult))
            img = Image.fromarray(np.array(slide_obj.read_region(
                location=(int(r.x), int(r.y)), size=(size, size), level=0
            ))).convert('RGB')
            if size != args.tilesize:
                img = img.resize((args.tilesize, args.tilesize), Image.LANCZOS)
            tiles.append(transform(img))
        inputs = torch.stack(tiles).to(device)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp):
            f, a = get_cls_attention_weights_features(
                tile_model, inputs, num_heads=args.num_heads, head_dim=args.head_dim)
        feats.append(f.float().cpu())
        attns.append(a.float().cpu())
        del inputs, f, a

    features = torch.cat(feats, dim=0).to(device)
    attention = torch.cat(attns, dim=0).to(device)

    # same slide-level attention normalization as training
    amin, amax = attention.min(), attention.max()
    attention = (attention - amin) / (amax - amin + 1e-8)
    attention = F.softmax(attention / 0.1, dim=0)

    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp):
        _, logits = slide_model(features, attention)
    probs = torch.sigmoid(logits.float()).cpu().numpy()[0]
    return probs


def evaluate_set(tile_model, slide_model, manifest, coords, args, transform, device, set_type):
    df = manifest[manifest.set == set_type].reset_index(drop=True)
    if args.max_slides:
        df = df.head(args.max_slides)
    preds, labels, slide_ids = [], [], []
    t0 = time.time()
    for i, row in df.iterrows():
        slide_path = os.path.join(args.slides_dir_path, row.slide + '.svs')
        slide_obj = openslide.OpenSlide(slide_path)
        tile_rows = coords[coords.slide_id == row.slide_id]
        probs = predict_slide(tile_model, slide_model, slide_obj, tile_rows,
                              args, transform, device)
        slide_obj.close()
        preds.append(probs)
        labels.append([int(row[c]) for c in args.target_list])
        slide_ids.append(row.slide_id)
        torch.cuda.empty_cache()
        print(f"  [{set_type}] {i+1}/{len(df)} {row.slide_id[:23]} "
              f"probs={np.round(probs, 3).tolist()} ({time.time()-t0:.0f}s)", flush=True)

    preds = np.array(preds)
    labels = np.array(labels)
    metrics = utils_tapfm.calculate_multilabel_metrics(preds, labels, threshold=None)

    out = pd.DataFrame({'slide_id': slide_ids})
    for j, c in enumerate(args.target_list):
        out[f'{c}_label'] = labels[:, j]
        out[f'{c}_prob'] = preds[:, j]
    return out, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pfm', default='hopt', choices=['uni', 'gpath', 'hopt'])
    ap.add_argument('--splits_csv_path', default='../BLCA/manifest_withsplits.csv')
    ap.add_argument('--tile_coords_csv_path', default='../BLCA/tile_coords_20x.csv')
    ap.add_argument('--slides_dir_path',
                    default='/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image')
    ap.add_argument('--model_dir', default='/home/iit-du/tapfm_results/blca_hopt_shrink')
    ap.add_argument('--outdir', default='/home/iit-du/tapfm_results/blca_hopt_shrink/inference')
    ap.add_argument('--target_list', nargs='+', default=['PIK3CA_Binary', 'FGFR3_Binary'])
    ap.add_argument('--k', type=int, default=512, help='Tiles sampled per slide at inference')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--tilesize', type=int, default=224)
    ap.add_argument('--seed', type=int, default=1634)
    ap.add_argument('--use_amp', type=int, default=1)
    ap.add_argument('--sets', nargs='+', default=['val', 'test'])
    ap.add_argument('--max_slides', type=int, default=None, help='Debug: limit slides per set')
    args = ap.parse_args()
    args.use_amp = bool(args.use_amp)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.outdir, exist_ok=True)

    manifest = pd.read_csv(args.splits_csv_path)
    coords = pd.read_csv(args.tile_coords_csv_path)
    transform = build_transform(args.pfm)

    pairs = discover_checkpoints(args.model_dir)
    if not pairs:
        raise FileNotFoundError(f'No periodic checkpoints found in {args.model_dir}')
    print(f'Evaluating checkpoints at epochs: {[e for e, _, _ in pairs]}', flush=True)

    summary = {'pfm': args.pfm, 'k': args.k, 'checkpoints': {}}
    best = {'epoch': None, 'val_macro_auc': -1.0}

    for epoch, tile_ckpt, slide_ckpt in pairs:
        print(f'\n=== Checkpoint epoch {epoch} ===', flush=True)
        tile_model = utils_tapfm.get_pfm(args.pfm)
        num_heads, head_dim, hidden_dim = utils_tapfm.get_head_info(tile_model)
        args.num_heads, args.head_dim = num_heads, head_dim
        utils_tapfm.add_score_tau(tile_model, num_heads, head_dim)  # trained value loaded from the checkpoint below
        tile_model = utils_tapfm.load_checkpoint(tile_ckpt, tile_model, device, model_type='tile')
        tile_model = tile_model.to(device).eval()

        slide_model = utils_tapfm.tapfm_aggregator(ndim=hidden_dim, n_classes=len(args.target_list))
        slide_model = utils_tapfm.load_checkpoint(slide_ckpt, slide_model, device, model_type='slide')
        slide_model = slide_model.to(device).eval()

        entry = {}
        for set_type in args.sets:
            pred_df, metrics = evaluate_set(tile_model, slide_model, manifest, coords,
                                            args, transform, device, set_type)
            pred_df.to_csv(os.path.join(args.outdir, f'predictions_{set_type}_epoch{epoch:03d}.csv'),
                           index=False)
            entry[set_type] = metrics
            print(f"  epoch {epoch} [{set_type}] macro_auc={metrics['macro_auc']:.4f} "
                  + fmt_per_class(metrics, args.target_list), flush=True)

        summary['checkpoints'][f'epoch_{epoch}'] = entry
        if 'val' in entry and entry['val']['macro_auc'] > best['val_macro_auc']:
            best = {'epoch': epoch, 'val_macro_auc': entry['val']['macro_auc']}

        del tile_model, slide_model
        torch.cuda.empty_cache()

    summary['best_checkpoint'] = best
    if best['epoch'] is not None and 'test' in summary['checkpoints'][f"epoch_{best['epoch']}"]:
        test_metrics = summary['checkpoints'][f"epoch_{best['epoch']}"]['test']
        summary['final_test_metrics'] = test_metrics
        src = os.path.join(args.outdir, f"predictions_test_epoch{best['epoch']:03d}.csv")
        if os.path.isfile(src):
            pd.read_csv(src).to_csv(os.path.join(args.outdir, 'predictions_test_best.csv'), index=False)
        print(f"\n=== FINAL (best epoch {best['epoch']}, val macro_auc={best['val_macro_auc']:.4f}) ===")
        print(f"TEST macro_auc={test_metrics['macro_auc']:.4f} "
              + fmt_per_class(test_metrics, args.target_list))

    with open(os.path.join(args.outdir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=4, cls=utils_tapfm.NumpyEncoder)
    print(f"\nSaved results to {args.outdir}")


if __name__ == '__main__':
    main()