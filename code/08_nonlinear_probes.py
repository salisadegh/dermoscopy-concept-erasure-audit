"""Stage 1g. Non-linear artefact probes before and after erasure, one encoder per call.

    python 08_nonlinear_probes.py <embedding-key>

LEACE guarantees only that no linear probe can recover the erased labels.  Here a multilayer
perceptron with one hidden layer (256 units, seven sigmoid outputs, early stopping) is trained to
predict the seven artefact labels from the 256-component representation of the training folds
before erasure, after marginal erasure and after class-conditional erasure, and is evaluated on
the held-out fold.
"""
import sys
import time

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import common as C


def mlp_probe(X_train, Z_train, X_test):
    scaler = StandardScaler().fit(X_train)
    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=200, early_stopping=True,
                        n_iter_no_change=10, random_state=C.SEED).fit(scaler.transform(X_train), Z_train)
    return clf.predict_proba(scaler.transform(X_test)).T


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    n, k = len(y), len(C.ARTIFACTS)
    out = {a: np.zeros((k, n)) for a in ("pre", "post", "post_cond")}
    for fi, (tr, te) in enumerate(C.diag_folds(y, g)):
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        er = C.fit_leace(Ptr, Z[tr])
        ec = C.fit_leace_within_class(Ptr, Z[tr], y[tr])
        out["pre"][:, te] = mlp_probe(Ptr, Z[tr], Pte)
        out["post"][:, te] = mlp_probe(C.erase(er, Ptr), Z[tr], C.erase(er, Pte))
        out["post_cond"][:, te] = mlp_probe(C.erase(ec, Ptr), Z[tr], C.erase(ec, Pte))
        print(f"[{key}] fold {fi} done ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(C.SCORES / f"{key}_nonlinear.npz", **{f"mlp_{a}": v for a, v in out.items()})
    for j, art in enumerate(C.ARTIFACTS):
        print(f"[{key}] {art:12s} pre={C.wauc(Z[:, j], out['pre'][j]):.3f} post={C.wauc(Z[:, j], out['post'][j]):.3f} "
              f"post_cond={C.wauc(Z[:, j], out['post_cond'][j]):.3f}", flush=True)
    print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
