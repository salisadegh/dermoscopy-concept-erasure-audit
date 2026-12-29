"""Stage 1l. Dependence of the within-class permutation reference on sample size and dimension.

    python 19_permutation_dependence.py

Labels permuted within diagnostic class keep the association between artefacts and diagnosis but
carry no information about the individual image.  In the population their cross-covariance with
the embedding lies along the difference between the class means, so erasing them removes the whole
class separation; with finite data the removed share, and hence the cost, is set by sampling
noise.  For three encoders this script repeats marginal erasure of the true and of permuted labels
under the lesion-grouped protocol on random halves and quarters of the lesion clusters and with
64, 256 and 512 principal components.  Writes results/tables/permutation_by_size.csv.
"""
import numpy as np
import pandas as pd

import common as C

KEYS = ("resnet50", "clip", "panderm")
FRACTIONS = (1.0, 0.5, 0.25)
COMPONENTS = (64, 256, 512)
N_PERM = 5


def cost(X, y, Z, g, d, rs, permute):
    oof_b, oof_c = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in C.diag_folds(y, g):
        pca = C.fit_pca(X[tr], d)
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        oof_b[te] = C.predict(sc, clf, Pte)
        Ztr = Z[tr].copy()
        if permute:
            for cls in (0, 1):
                idx = np.flatnonzero(y[tr] == cls)
                Ztr[idx] = Ztr[idx][rs.permutation(len(idx))]
        er = C.fit_leace(Ptr, Ztr)
        sc, clf = C.fit_lr(C.erase(er, Ptr), y[tr])
        oof_c[te] = C.predict(sc, clf, C.erase(er, Pte))
    return C.wauc(y, oof_b) - C.wauc(y, oof_c)


def main():
    isic = C.load_isic()
    y0, Z0, g0 = isic.yd, isic.Zd, isic.groups_diag
    rows = []
    for key in KEYS:
        name = {v: k for k, v in C.MODELS.items()}[key]
        X0 = C.load_embeddings(key, "isic")[isic.diag]
        for frac in FRACTIONS:
            rs = np.random.RandomState(C.SEED)
            clusters = np.unique(g0)
            keep = np.isin(g0, rs.choice(clusters, int(round(frac * len(clusters))), replace=False)) if frac < 1 else np.ones(len(y0), bool)
            X, y, Z, g = X0[keep], y0[keep], Z0[keep], g0[keep]
            for d in COMPONENTS:
                true = cost(X, y, Z, g, d, rs, False)
                perm = np.array([cost(X, y, Z, g, d, rs, True) for _ in range(N_PERM)])
                rows.append(dict(model=name, fraction=frac, n_images=int(keep.sum()), components=d, cost_true=true,
                                 cost_permuted_within=float(perm.mean()), share_more_costly=float((perm > true).mean())))
                print(name, frac, d, round(true, 4), round(perm.mean(), 4), flush=True)
    pd.DataFrame(rows).to_csv(C.TABLES / "permutation_by_size.csv", index=False)


if __name__ == "__main__":
    main()
