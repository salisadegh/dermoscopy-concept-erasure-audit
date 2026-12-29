"""Stage 1d. Null distributions for the erasure effect, one encoder per call.

    python 03_nulls.py <embedding-key>

Three reference distributions for the change in out-of-fold AUROC relative to the reference arm,
all in the development cohort under the same lesion-grouped folds:
  rotation      a random 7-dimensional subspace is removed (200 draws)
  permuted      LEACE is fitted to artefact labels whose rows were permuted across all training
                images, which breaks their link to both the images and the diagnosis (100 draws)
  conditional   LEACE is fitted to artefact labels permuted within diagnosis class, which keeps
                the artefact-diagnosis association of the cohort but breaks the link between the
                artefact labels and the individual images (100 draws)
The same three procedures are applied to HAM10000 with transforms fitted on the whole
development cohort.
"""
import sys
import time

import numpy as np

import common as C

N_ROTATION = 200
N_PERMUTATION = 100


def permute_rows(Z, rs, strata=None):
    if strata is None:
        return Z[rs.permutation(len(Z))]
    out = Z.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[idx] = Z[idx][rs.permutation(len(idx))]
    return out


def main(key):
    t0 = time.time()
    isic, ham = C.load_isic(), C.load_ham()
    X = C.load_embeddings(key, "isic")[isic.diag]
    Xh = C.load_embeddings(key, "ham")[ham.keep]
    yh = ham.y_mel[ham.keep]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    n, k = len(y), len(C.ARTIFACTS)

    cache = []
    oof_b = np.zeros(n)
    for tr, te in C.diag_folds(y, g):
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        oof_b[te] = C.predict(sc, clf, Pte)
        cache.append((tr, te, Ptr, Pte))
    auc_b = C.wauc(y, oof_b)
    pca = C.fit_pca(X)
    P, Ph = pca.transform(X), pca.transform(Xh)
    sc, clf = C.fit_lr(P, y)
    auc_b_ham = C.wauc(yh, C.predict(sc, clf, Ph))

    def run(transform, seed):
        """transform(Ptr, ytr, Ztr, [Pte...], rs) -> (Ptr', [Pte'...]); returns (delta in-distribution, delta HAM10000)."""
        oof = np.zeros(n)
        for fi, (tr, te, Ptr, Pte) in enumerate(cache):
            rs = np.random.RandomState(10_000 * seed + fi)
            Ttr, (Tte,) = transform(Ptr, y[tr], Z[tr], [Pte], rs)
            s, c = C.fit_lr(Ttr, y[tr])
            oof[te] = C.predict(s, c, Tte)
        rs = np.random.RandomState(10_000 * seed + 99)
        Ttr, (Tte,) = transform(P, y, Z, [Ph], rs)
        s, c = C.fit_lr(Ttr, y)
        return C.wauc(y, oof) - auc_b, C.wauc(yh, C.predict(s, c, Tte)) - auc_b_ham

    def t_rotation(Ptr, ytr, Ztr, others, rs):
        res = C.random_subspace_removal(Ptr, others, k, rs.randint(0, 2**31 - 1))
        return res[0], res[1:]

    def t_perm(Ptr, ytr, Ztr, others, rs):
        er = C.fit_leace(Ptr, permute_rows(Ztr, rs))
        return C.erase(er, Ptr), [C.erase(er, o) for o in others]

    def t_cond(Ptr, ytr, Ztr, others, rs):
        er = C.fit_leace(Ptr, permute_rows(Ztr, rs, strata=ytr))
        return C.erase(er, Ptr), [C.erase(er, o) for o in others]

    out = dict(auc_b=auc_b, auc_b_ham=auc_b_ham)
    for name, fn, n_draws in (("conditional", t_cond, N_PERMUTATION), ("permuted", t_perm, N_PERMUTATION),
                              ("rotation", t_rotation, N_ROTATION)):
        res = np.array([run(fn, s) for s in range(n_draws)])
        out[name], out[f"ham_{name}"] = res[:, 0], res[:, 1]
        print(f"[{key}] {name:11s} in-dist mean={res[:, 0].mean():+.4f} range=[{res[:, 0].min():+.4f},{res[:, 0].max():+.4f}] "
              f"| HAM mean={res[:, 1].mean():+.4f} range=[{res[:, 1].min():+.4f},{res[:, 1].max():+.4f}] ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(C.SCORES / f"{key}_nulls.npz", **out)
    print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
