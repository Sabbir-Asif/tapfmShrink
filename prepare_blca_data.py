"""Prepare TAPFM training inputs from the pathology_image_processing project.

Creates:
  BLCA/manifest_withsplits.csv : slide_id, slide, patient_id, set, PIK3CA_Binary, FGFR3_Binary
  BLCA/tile_coords_20x.csv     : slide_id, x, y, mult  (level-0 top-left + read-size multiplier
                                 for 224 px tiles at ~0.5 mpp / 20x, re-centered on the
                                 tissue tiles already extracted in results/tiles_out)

Sources:
  image/*.svs                                  -> whole slide images
  results/labels.csv                           -> FGFR3 binary labels (established definition)
  results/tiles_out/<slide>.svs/coords.npy     -> level-0 (x0, y0) of 224 px tiles at level_mpp
  results/tiles_out/<slide>.svs/metadata.json  -> native_mpp, level_downsample, slide_size
  data/<slide>/cbioportal_*_mutations.json     -> PIK3CA (and FGFR3 cross-check) mutation calls
"""
import json
import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = "/run/media/iit-du/DISK_SSD_1T/pathology_image_processing"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BLCA")
TARGET_MPP = 0.5  # 20x, the resolution UNI / GigaPath / H-Optimus-0 were pretrained at
TILE = 224
SEED = 1634  # same seed family as TAPFM defaults

NON_SILENT_EXCLUDE = {
    "Silent", "Intron", "IGR", "RNA", "lincRNA",
    "3'UTR", "5'UTR", "3'Flank", "5'Flank",
}


def gene_mutated(mutations, gene):
    """1 if the sample carries any non-silent mutation in `gene`."""
    for m in mutations:
        g = m.get("gene") or {}
        if g.get("hugoGeneSymbol") != gene:
            continue
        if m.get("mutationType") in NON_SILENT_EXCLUDE:
            continue
        return 1
    return 0


def main():
    os.makedirs(OUT, exist_ok=True)

    labels = pd.read_csv(os.path.join(ROOT, "results", "labels.csv"))
    labels["slide"] = labels["slide"].str.replace(r"\.svs$", "", regex=True)

    rows, coord_rows = [], []
    fgfr3_mismatch = []
    skipped = []

    for _, lab in labels.iterrows():
        stem = lab["slide"]
        svs = os.path.join(ROOT, "image", stem + ".svs")
        tdir = os.path.join(ROOT, "results", "tiles_out", stem + ".svs")
        ddir = os.path.join(ROOT, "data", stem)
        if not (os.path.isfile(svs) and os.path.isdir(tdir) and os.path.isdir(ddir)):
            skipped.append((stem, "missing svs/tiles/metadata"))
            continue

        mut_files = glob.glob(os.path.join(ddir, "cbioportal_*_mutations.json"))
        mut_files = [f for f in mut_files if "cohort" not in os.path.basename(f)]
        if not mut_files:
            skipped.append((stem, "no mutations json"))
            continue
        with open(mut_files[0]) as f:
            mutations = json.load(f)

        fgfr3 = int(lab["label"])
        fgfr3_from_json = gene_mutated(mutations, "FGFR3")
        if fgfr3_from_json != fgfr3:
            fgfr3_mismatch.append(stem)
        pik3ca = gene_mutated(mutations, "PIK3CA")

        meta = json.load(open(os.path.join(tdir, "metadata.json")))
        coords = np.load(os.path.join(tdir, "coords.npy")).astype(np.int64)
        if len(coords) == 0:
            skipped.append((stem, "no tiles"))
            continue

        native_mpp = float(meta["native_mpp"])
        d = float(meta["level_downsample"])
        w, h = meta["slide_size"]

        # Existing tiles: 224 px at level `d` -> level-0 footprint 224*d.
        # Re-center a 0.5 mpp window (224*mult px at level 0) on each tile center.
        mult = TARGET_MPP / native_mpp
        size_l0 = TILE * mult
        cx = coords[:, 0] + (TILE * d) / 2.0
        cy = coords[:, 1] + (TILE * d) / 2.0
        x = np.clip(np.round(cx - size_l0 / 2.0), 0, max(w - size_l0, 0)).astype(np.int64)
        y = np.clip(np.round(cy - size_l0 / 2.0), 0, max(h - size_l0, 0)).astype(np.int64)

        patient = stem.split("-01Z")[0].split("-01A")[0]  # TCGA-XX-YYYY
        rows.append({
            "slide_id": stem, "slide": stem, "patient_id": patient,
            "PIK3CA_Binary": pik3ca, "FGFR3_Binary": fgfr3,
        })
        coord_rows.append(pd.DataFrame({
            "slide_id": stem, "x": x, "y": y, "mult": round(mult, 6),
        }))

    manifest = pd.DataFrame(rows)
    print(f"Slides kept: {len(manifest)}  (skipped: {len(skipped)})")
    for s, why in skipped:
        print("  skip", s, why)
    print(f"FGFR3 label vs mutations-JSON mismatches: {len(fgfr3_mismatch)}")
    for s in fgfr3_mismatch[:10]:
        print("  mismatch", s)

    # Patient-level labels for stratified, patient-grouped 70/15/15 split
    pat = manifest.groupby("patient_id")[["PIK3CA_Binary", "FGFR3_Binary"]].max().reset_index()
    pat["strat"] = pat["FGFR3_Binary"].astype(str) + "_" + pat["PIK3CA_Binary"].astype(str)
    # collapse rare strata so every stratum has >= 2 patients
    counts = pat["strat"].value_counts()
    pat["strat"] = pat["strat"].where(pat["strat"].map(counts) >= 2, "rare")

    ptr, pte = train_test_split(pat, test_size=0.30, random_state=SEED, stratify=pat["strat"])
    pva, pte = train_test_split(pte, test_size=0.50, random_state=SEED, stratify=pte["strat"])
    split_map = {p: "train" for p in ptr["patient_id"]}
    split_map.update({p: "val" for p in pva["patient_id"]})
    split_map.update({p: "test" for p in pte["patient_id"]})
    manifest["set"] = manifest["patient_id"].map(split_map)

    manifest = manifest[["slide_id", "slide", "patient_id", "set", "PIK3CA_Binary", "FGFR3_Binary"]]
    manifest.to_csv(os.path.join(OUT, "manifest_withsplits.csv"), index=False)

    coords_all = pd.concat(coord_rows, ignore_index=True)
    coords_all.to_csv(os.path.join(OUT, "tile_coords_20x.csv"), index=False)

    print("\nSplit summary (slides):")
    print(manifest.groupby("set")[["PIK3CA_Binary", "FGFR3_Binary"]].agg(["count", "sum"]))
    print("\nPatients per split:", {k: sum(v == k for v in split_map.values()) for k in ["train", "val", "test"]})
    print(f"\nTile coords: {len(coords_all)} rows, mult range "
          f"{coords_all['mult'].min():.3f}-{coords_all['mult'].max():.3f}")
    print("Wrote:", os.path.join(OUT, "manifest_withsplits.csv"))
    print("Wrote:", os.path.join(OUT, "tile_coords_20x.csv"))


if __name__ == "__main__":
    main()