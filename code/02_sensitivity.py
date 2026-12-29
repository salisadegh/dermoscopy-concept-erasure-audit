"""Stage 1c. Sensitivity analyses, one encoder per call.

    python 02_sensitivity.py <embedding-key>

The reference arm (B), marginal erasure (C) and class-conditional erasure (E) are recomputed while varying
  * the number of principal components (64, 128, 512; 256 is the main analysis),
  * the inverse regularisation strength of the logistic probe (0.001 to 100; 1 is the main analysis),
  * the probe family (one-hidden-layer perceptron, three random seeds),
in the development cohort (lesion-grouped cross-validation) and on HAM10000 (fitted once on the
development cohort).
"""
import sys
import time

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import common as C

PCA_DIMS = [64, 128, 512]
C_GRID = [0.001, 0.01, 0.1, 10.0, 100.0]
MLP_SEEDS = [42, 7, 123]


def mlp_scores(X_train, y_train, X_tests, seed):
    scaler = StandardScaler().fit(X_train)
    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300, early_stopping=True,
                        n_iter_no_change=10, random_state=seed).fit(scaler.transform(X_train), y_train)
    return [clf.predict_proba(scaler.transform(X))[:, 1] for X in X_tests]


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic")[isic.diag]
    Xh = C.load_embeddings(key, "ham")
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    n = len(y)
    folds = C.diag_folds(y, g)
    out = {}

    def arms(Ptr, Pte_list, ytr, Ztr, fit):
        """Scores of arms B, C and E on every test set for a given probe-fitting function."""
        b = fit(Ptr, ytr, Pte_list)
        er = C.fit_leace(Ptr, Ztr)
        c = fit(C.erase(er, Ptr), ytr, [C.erase(er, P) for P in Pte_list])
        ec = C.fit_leace_within_class(Ptr, Ztr, ytr)
        e = fit(C.erase(ec, Ptr), ytr, [C.erase(ec, P) for P in Pte_list])
        return b, c, e

    def store(tag, oof, external):
        for i, arm in enumerate("BCE"):
            out[f"{tag}_{arm}"], out[f"ham_{tag}_{arm}"] = oof[i].copy(), external[i][0]
        print(f"[{key}] {tag}: B={C.wauc(y, oof[0]):.4f} C={C.wauc(y, oof[1]):.4f} E={C.wauc(y, oof[2]):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def lr_fit_fn(c_value):
        def fit(Xtr, ytr, Xtes):
            sc, clf = C.fit_lr(Xtr, ytr, C=c_value)
            return [C.predict(sc, clf, Xt) for Xt in Xtes]
        return fit

    # ---- PCA dimensionality
    for d in PCA_DIMS:
        oof = np.zeros((3, n))
        for tr, te in folds:
            pca = C.fit_pca(X[tr], d)
            res = arms(pca.transform(X[tr]), [pca.transform(X[te])], y[tr], Z[tr], lr_fit_fn(1.0))
            oof[:, te] = [r[0] for r in res]
        pca = C.fit_pca(X, d)
        res = arms(pca.transform(X), [pca.transform(Xh)], y, Z, lr_fit_fn(1.0))
        store(f"pca{d}", oof, res)

    # ---- regularisation strength and probe family at 256 components (PCA cached per fold)
    cache = []
    for tr, te in folds:
        pca = C.fit_pca(X[tr])
        cache.append((tr, te, pca.transform(X[tr]), pca.transform(X[te])))
    pca = C.fit_pca(X)
    P_all, Ph = pca.transform(X), pca.transform(Xh)

    for cv in C_GRID:
        oof = np.zeros((3, n))
        for tr, te, Ptr, Pte in cache:
            res = arms(Ptr, [Pte], y[tr], Z[tr], lr_fit_fn(cv))
            oof[:, te] = [r[0] for r in res]
        res = arms(P_all, [Ph], y, Z, lr_fit_fn(cv))
        store(f"reg{cv:g}", oof, res)

    for seed in MLP_SEEDS:
        fit = lambda Xtr, ytr, Xtes, s=seed: mlp_scores(Xtr, ytr, Xtes, s)
        oof = np.zeros((3, n))
        for tr, te, Ptr, Pte in cache:
            res = arms(Ptr, [Pte], y[tr], Z[tr], fit)
            oof[:, te] = [r[0] for r in res]
        res = arms(P_all, [Ph], y, Z, fit)
        store(f"mlp{seed}", oof, res)

    np.savez_compressed(C.SCORES / f"{key}_sensitivity.npz", **out)
    print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
