"""Stage 1b. Artefact decodability from the full-dimensional embeddings, one encoder per call.

    python 01b_decodability_raw.py <embedding-key>

For each artefact a logistic probe is trained on the standardised, full-dimensional embedding of
every annotated development image (n = 11,516) under lesion-grouped 5-fold cross-validation
stratified on that artefact.  The same probe refitted on all development images is applied
unchanged to PH2.  A full-dimensional melanoma probe (no PCA) is also saved for reference.
"""
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import common as C


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic")
    Xp = C.load_embeddings(key, "ph2")
    k = len(C.ARTIFACTS)
    raw = np.zeros((k, len(X)))
    ph2 = np.zeros((k, len(Xp)))
    for j in range(k):
        z = isic.Z[:, j].astype(int)
        sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
        for tr, te in sgkf.split(X, z, groups=isic.groups_full):
            sc, clf = C.fit_lr(X[tr], z[tr])
            raw[j, te] = C.predict(sc, clf, X[te])
        sc, clf = C.fit_lr(X, z)
        ph2[j] = C.predict(sc, clf, Xp)
        print(f"[{key}] {C.ARTIFACTS[j]:12s} AUROC={C.wauc(z, raw[j]):.4f} ({time.time() - t0:.0f}s)", flush=True)

    Xd, y, g = X[isic.diag], isic.yd, isic.groups_diag
    diag_raw = np.zeros(len(y))
    for tr, te in C.diag_folds(y, g):
        sc, clf = C.fit_lr(Xd[tr], y[tr])
        diag_raw[te] = C.predict(sc, clf, Xd[te])
    np.savez_compressed(C.SCORES / f"{key}_raw.npz", art_raw=raw, ph2_art_raw=ph2, diag_raw=diag_raw)
    print(f"[{key}] full-dimensional melanoma probe AUROC={C.wauc(y, diag_raw):.4f} | done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
