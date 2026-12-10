"""Build 5-fold patient-grouped, stratified cross-validation manifests for TAPFM.

Reads BLCA/manifest_withsplits.csv (only slide/patient/label columns are used) and writes
  BLCA/cv/manifest_fold{0..4}.csv
For fold i: test = patient fold i, val = patient fold (i+1) % 5, train = the other three.
Every patient is in the test set exactly once; no patient is split across sets.
"""
import os

import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "BLCA", "manifest_withsplits.csv")
OUT = os.path.join(HERE, "BLCA", "cv")
N_FOLDS = 5
SEED = 1634


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(SRC)
    pat = m.groupby("patient_id")[["PIK3CA_Binary", "FGFR3_Binary"]].max().reset_index()
    pat["strat"] = pat["FGFR3_Binary"].astype(str) + "_" + pat["PIK3CA_Binary"].astype(str)
    counts = pat["strat"].value_counts()
    pat["strat"] = pat["strat"].where(pat["strat"].map(counts) >= N_FOLDS, "rare")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    pat["fold"] = -1
    for f, (_, idx) in enumerate(skf.split(pat, pat["strat"])):
        pat.loc[pat.index[idx], "fold"] = f
    fold_of = dict(zip(pat["patient_id"], pat["fold"]))
    m["fold"] = m["patient_id"].map(fold_of)

    for i in range(N_FOLDS):
        val_f = (i + 1) % N_FOLDS
        d = m.drop(columns=["set"]).copy()
        d["set"] = "train"
        d.loc[d["fold"] == val_f, "set"] = "val"
        d.loc[d["fold"] == i, "set"] = "test"
        d = d.drop(columns=["fold"])[["slide_id", "slide", "patient_id", "set",
                                      "PIK3CA_Binary", "FGFR3_Binary"]]
        d.to_csv(os.path.join(OUT, f"manifest_fold{i}.csv"), index=False)
        s = d.groupby("set")[["FGFR3_Binary", "PIK3CA_Binary"]].agg(["count", "sum"])
        print(f"fold {i}:\n{s}\n")


if __name__ == "__main__":
    main()
