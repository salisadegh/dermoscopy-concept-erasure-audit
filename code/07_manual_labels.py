"""Stage 1f. Erasure with manually assigned artefact labels, one encoder per call.

    python 07_manual_labels.py <embedding-key>

Restricted to the development images that also carry the manual artefact annotations of
Bissoto et al. (2020).  Within this subset (lesion-grouped 5-fold cross-validation) the reference
arm is compared with marginal and class-conditional erasure fitted either to the DermArtifactDB
labels or to the manual labels.
"""
import sys
import time

import numpy as np

import common as C


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    manual = C.load_manual_annotations().set_index("image")
    meta = isic.meta_d
    sel = meta["image"].isin(manual.index).values
    X = C.load_embeddings(key, "isic")[isic.diag][sel]
    y, g = isic.yd[sel], isic.groups_diag[sel]
    Z_db = isic.Zd[sel]
    Z_man = manual.loc[meta["image"][sel], C.ARTIFACTS].values.astype(float)
    n = len(y)
    oof = {a: np.zeros(n) for a in ("B", "C_db", "E_db", "C_manual", "E_manual")}
    for tr, te in C.diag_folds(y, g):
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        oof["B"][te] = C.predict(sc, clf, Pte)
        for tag, Z in (("db", Z_db), ("manual", Z_man)):
            er = C.fit_leace(Ptr, Z[tr])
            sc, clf = C.fit_lr(C.erase(er, Ptr), y[tr])
            oof[f"C_{tag}"][te] = C.predict(sc, clf, C.erase(er, Pte))
            ec = C.fit_leace_within_class(Ptr, Z[tr], y[tr])
            sc, clf = C.fit_lr(C.erase(ec, Ptr), y[tr])
            oof[f"E_{tag}"][te] = C.predict(sc, clf, C.erase(ec, Pte))
    np.savez_compressed(C.SCORES / f"{key}_manual.npz", selected=sel, **oof)
    print(f"[{key}] n={n} melanoma={int(y.sum())} " + " ".join(f"{a}={C.wauc(y, s):.4f}" for a, s in oof.items())
          + f" | done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
