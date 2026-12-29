"""Stage 1a. Out-of-fold and external scores for the main analyses, one encoder per call.

    python 01_scores.py <embedding-key>

In the development cohort (melanoma versus benign, lesion-grouped 5-fold cross-validation)
the script saves out-of-fold probabilities for
  B        logistic probe on the 256-component PCA projection (reference arm)
  C        the same after LEACE erasure of all seven artefact labels (marginal erasure)
  E        the same after LEACE fitted to the pooled within-class covariance (class-conditional erasure)
  F        the same after task-conditional LEACE (within-class covariance removed separately in each class)
  D        the same after removal of a random 7-dimensional subspace (negative control)
  BZ       reference arm with the seven artefact labels appended as features
  single   erasure of one artefact at a time (7 arms)
  loo      erasure of all artefacts but one (7 arms)
and, for artefact decodability in the same 256-component space,
  pre / post / post_cond     artefact probe trained on the training folds, before erasure / after
                             marginal erasure / after class-conditional erasure
  pre_in / post_in           artefact probe cross-validated inside each held-out fold, before / after
                             marginal erasure
For external evaluation every transform and probe is fitted once on the whole development
cohort and applied unchanged to HAM10000 and PH2.
"""
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import common as C


def inner_cv_scores(X, z, groups, seed=C.SEED):
    """Cross-validated artefact probe fitted and evaluated inside one held-out fold."""
    out = np.full(len(z), 0.5)
    n_pos = int(z.sum())
    if n_pos < 10 or n_pos > len(z) - 10:
        return out
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in sgkf.split(X, z, groups=groups):
        if z[tr].sum() < 2 or z[tr].sum() > len(tr) - 2:
            continue
        sc, clf = C.fit_lr(X[tr], z[tr])
        out[te] = C.predict(sc, clf, X[te])
    return out


def main(key):
    t0 = time.time()
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    n, k = len(y), len(C.ARTIFACTS)
    folds = C.diag_folds(y, g)

    fold_id = np.zeros(n, dtype=int)
    oof = {a: np.zeros(n) for a in ("B", "C", "D", "E", "F", "BZ")}
    single, loo = np.zeros((k, n)), np.zeros((k, n))
    dec = {a: np.zeros((k, n)) for a in ("pre", "post", "post_cond", "pre_in", "post_in")}
    ranks = []

    for fi, (tr, te) in enumerate(folds):
        fold_id[te] = fi
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])

        sc, clf = C.fit_lr(Ptr, y[tr])
        oof["B"][te] = C.predict(sc, clf, Pte)

        er = C.fit_leace(Ptr, Z[tr])
        Ctr, Cte = C.erase(er, Ptr), C.erase(er, Pte)
        sc, clf = C.fit_lr(Ctr, y[tr])
        oof["C"][te] = C.predict(sc, clf, Cte)

        ec = C.fit_leace_within_class(Ptr, Z[tr], y[tr])
        Etr, Ete = C.erase(ec, Ptr), C.erase(ec, Pte)
        sc, clf = C.fit_lr(Etr, y[tr])
        oof["E"][te] = C.predict(sc, clf, Ete)
        ef = C.fit_tc_leace(Ptr, Z[tr], y[tr])
        sc, clf = C.fit_lr(C.erase(ef, Ptr), y[tr])
        oof["F"][te] = C.predict(sc, clf, C.erase(ef, Pte))
        ranks.append((C.erased_rank(er), C.erased_rank(ec), C.erased_rank(ef)))

        Dtr, Dte = C.random_subspace_removal(Ptr, [Pte], k, C.SEED)
        sc, clf = C.fit_lr(Dtr, y[tr])
        oof["D"][te] = C.predict(sc, clf, Dte)

        sc, clf = C.fit_lr(np.hstack([Ptr, Z[tr]]), y[tr])
        oof["BZ"][te] = C.predict(sc, clf, np.hstack([Pte, Z[te]]))

        for j in range(k):
            e1 = C.fit_leace(Ptr, Z[tr][:, [j]])
            sc, clf = C.fit_lr(C.erase(e1, Ptr), y[tr])
            single[j, te] = C.predict(sc, clf, C.erase(e1, Pte))

            rest = [m for m in range(k) if m != j]
            e2 = C.fit_leace(Ptr, Z[tr][:, rest])
            sc, clf = C.fit_lr(C.erase(e2, Ptr), y[tr])
            loo[j, te] = C.predict(sc, clf, C.erase(e2, Pte))

            ztr, zte = Z[tr][:, j].astype(int), Z[te][:, j].astype(int)
            sc, clf = C.fit_lr(Ptr, ztr)
            dec["pre"][j, te] = C.predict(sc, clf, Pte)
            sc, clf = C.fit_lr(Ctr, ztr)
            dec["post"][j, te] = C.predict(sc, clf, Cte)
            sc, clf = C.fit_lr(Etr, ztr)
            dec["post_cond"][j, te] = C.predict(sc, clf, Ete)
            dec["pre_in"][j, te] = inner_cv_scores(Pte, zte, g[te])
            dec["post_in"][j, te] = inner_cv_scores(Cte, zte, g[te])
        print(f"[{key}] fold {fi} done ({time.time() - t0:.0f}s)", flush=True)

    # ---- external: fit once on the whole development cohort
    Xh, Xp = C.load_embeddings(key, "ham"), C.load_embeddings(key, "ph2")
    pca = C.fit_pca(X)
    P, Ph, Pp = pca.transform(X), pca.transform(Xh), pca.transform(Xp)
    ext = {}
    sc, clf = C.fit_lr(P, y)
    ext["ham_B"], ext["ph2_B"] = C.predict(sc, clf, Ph), C.predict(sc, clf, Pp)
    er = C.fit_leace(P, Z)
    Pc, Phc, Ppc = C.erase(er, P), C.erase(er, Ph), C.erase(er, Pp)
    sc, clf = C.fit_lr(Pc, y)
    ext["ham_C"], ext["ph2_C"] = C.predict(sc, clf, Phc), C.predict(sc, clf, Ppc)
    ec = C.fit_leace_within_class(P, Z, y)
    sc, clf = C.fit_lr(C.erase(ec, P), y)
    ext["ham_E"], ext["ph2_E"] = C.predict(sc, clf, C.erase(ec, Ph)), C.predict(sc, clf, C.erase(ec, Pp))
    ef = C.fit_tc_leace(P, Z, y)
    sc, clf = C.fit_lr(C.erase(ef, P), y)
    ext["ham_F"], ext["ph2_F"] = C.predict(sc, clf, C.erase(ef, Ph)), C.predict(sc, clf, C.erase(ef, Pp))
    ranks.append((C.erased_rank(er), C.erased_rank(ec), C.erased_rank(ef)))
    Pd, Phd, Ppd = C.random_subspace_removal(P, [Ph, Pp], k, C.SEED)
    sc, clf = C.fit_lr(Pd, y)
    ext["ham_D"], ext["ph2_D"] = C.predict(sc, clf, Phd), C.predict(sc, clf, Ppd)
    ham_single = np.zeros((k, len(Xh)))
    ph2_art_pre, ph2_art_post = np.zeros((k, len(Xp))), np.zeros((k, len(Xp)))
    for j in range(k):
        e1 = C.fit_leace(P, Z[:, [j]])
        sc, clf = C.fit_lr(C.erase(e1, P), y)
        ham_single[j] = C.predict(sc, clf, C.erase(e1, Ph))
        zj = Z[:, j].astype(int)
        sc, clf = C.fit_lr(P, zj)
        ph2_art_pre[j] = C.predict(sc, clf, Pp)
        sc, clf = C.fit_lr(Pc, zj)
        ph2_art_post[j] = C.predict(sc, clf, Ppc)

    np.savez_compressed(
        C.SCORES / f"{key}_core.npz", fold_id=fold_id,
        B=oof["B"], C=oof["C"], D=oof["D"], E=oof["E"], F=oof["F"], BZ=oof["BZ"], single=single, loo=loo,
        dec_pre=dec["pre"], dec_post=dec["post"], dec_post_cond=dec["post_cond"],
        dec_pre_in=dec["pre_in"], dec_post_in=dec["post_in"], erased_rank=np.array(ranks),
        ham_single=ham_single, ph2_art_pre=ph2_art_pre, ph2_art_post=ph2_art_post, **ext,
    )
    print(f"[{key}] AUROC B={C.wauc(y, oof['B']):.4f} C={C.wauc(y, oof['C']):.4f} E={C.wauc(y, oof['E']):.4f} F={C.wauc(y, oof['F']):.4f} D={C.wauc(y, oof['D']):.4f} "
          f"| done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
