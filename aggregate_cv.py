"""Aggregate per-fold CV test predictions: per-fold AUC, mean +/- SD, pooled AUC, bootstrap CI."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--cv_dir", default="/home/iit-du/tapfm_results/blca_hopt_cv")
ap.add_argument("--targets", nargs="+", default=["FGFR3_Binary"])
a = ap.parse_args()

dfs = []
for p in sorted(glob.glob(os.path.join(a.cv_dir, "fold*", "inference", "predictions_test_best.csv"))):
    d = pd.read_csv(p)
    d["fold"] = int(p.split("fold")[-1].split(os.sep)[0])
    d["patient"] = d["slide_id"].str.extract(r"^(TCGA-\w\w-\w{4})")[0]
    dfs.append(d)
if not dfs:
    raise SystemExit("no fold predictions found")
d = pd.concat(dfs, ignore_index=True)
rng = np.random.default_rng(0)
for t in a.targets:
    y, p = f"{t}_label", f"{t}_prob"
    aucs = {f: roc_auc_score(g[y], g[p]) for f, g in d.groupby("fold") if g[y].nunique() == 2}
    print(f"\n{t}: folds={sorted(d.fold.unique())}")
    for f, v in aucs.items():
        print(f"  fold {f}: AUC {v:.3f}  (pos {int(d[d.fold == f][y].sum())}/{(d.fold == f).sum()})")
    v = np.array(list(aucs.values()))
    print(f"  mean AUC {v.mean():.3f} +/- {v.std(ddof=1) if len(v) > 1 else float('nan'):.3f} (SD over folds)")
    print(f"  pooled AUC {roc_auc_score(d[y], d[p]):.3f}")
    by_pat = {k: g for k, g in d.groupby("patient")}
    pats = list(by_pat)
    b = []
    for _ in range(2000):
        s = pd.concat([by_pat[x] for x in rng.choice(pats, len(pats))])
        if s[y].nunique() == 2:
            b.append(roc_auc_score(s[y], s[p]))
    print(f"  pooled bootstrap 95% CI {np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}")
