"""Stage 1c. Dependence of the main comparison on the assignment of lesions to folds.

    python 02b_fold_seeds.py <embedding-key>

The lesion-grouped five-fold cross-validation of the main analysis is repeated with five other
random fold assignments (seeds 0 to 4) for the reference probe (B), marginal erasure (C) and
class-conditional erasure (E).
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

SEEDS = (0, 1, 2, 3, 4)


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    profile = np.array(["".join(map(str, r)) for r in Z.astype(int)])
    name = {v: k for k, v in C.MODELS.items()}[key]
    rows = []
    for seed in SEEDS:
        oof = {a: np.zeros(len(y)) for a in "BCE"}
        for tr, te in C.diag_folds(y, g, seed=seed):
            pca = C.fit_pca(X[tr])
            Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
            sc, clf = C.fit_lr(Ptr, y[tr])
            oof["B"][te] = C.predict(sc, clf, Pte)
            er = C.fit_leace(Ptr, Z[tr])
            sc, clf = C.fit_lr(C.erase(er, Ptr), y[tr])
            oof["C"][te] = C.predict(sc, clf, C.erase(er, Pte))
            ec = C.fit_leace_within_class(Ptr, Z[tr], y[tr])
            sc, clf = C.fit_lr(C.erase(ec, Ptr), y[tr])
            oof["E"][te] = C.predict(sc, clf, C.erase(ec, Pte))
        row = dict(model=name, fold_seed=seed)
        for a in "BCE":
            row[f"auc_{a}"] = C.wauc(y, oof[a])
            row[f"aauc_{a}"] = C.waauc(y, oof[a], profile)[0]
        rows.append(row)
        print(f"[{key}] seed {seed}: B={row['auc_B']:.4f} C={row['auc_C']:.4f} E={row['auc_E']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    parts = C.TABLES / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parts / f"foldseeds_{key}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
