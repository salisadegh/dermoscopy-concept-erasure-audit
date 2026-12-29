"""Stage 1e. Erasure in subsamples in which artefacts are independent of the diagnosis.

    python 06_balanced.py <embedding-key>

Within every artefact profile (the 7-bit pattern of artefact labels) melanoma and benign images are
subsampled to the benign-to-melanoma ratio of the whole development cohort, which removes the
label-level association between artefacts and diagnosis while leaving the images themselves
untouched.  Two comparators with the same numbers of melanoma and benign images are drawn at random:
one from the whole cohort ("random") and one from the artefact profiles that are represented in the
balanced subsample ("random_support"), so that the second differs from the balanced subsample only
in the association between artefacts and diagnosis.  All are analysed with the protocol of the main
analysis (lesion-grouped 5-fold cross-validation; reference arm B, marginal erasure C,
class-conditional erasure E), and probes fitted to each whole subsample are applied to HAM10000.
Ten repetitions of each design.
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

N_REPEATS = 10


def balanced_indices(y, profile, rs):
    ratio = (y == 0).sum() / (y == 1).sum()
    keep = []
    for p in np.unique(profile):
        i1 = np.flatnonzero((profile == p) & (y == 1))
        i0 = np.flatnonzero((profile == p) & (y == 0))
        n1 = min(len(i1), int(np.floor(len(i0) / ratio)))
        n0 = min(len(i0), int(round(n1 * ratio)))
        if n1 == 0 or n0 == 0:
            continue
        keep.append(rs.choice(i1, n1, replace=False))
        keep.append(rs.choice(i0, n0, replace=False))
    return np.sort(np.concatenate(keep))


def random_indices(y, n1, n0, rs, eligible=None):
    ok = np.ones(len(y), dtype=bool) if eligible is None else eligible
    i1 = rs.choice(np.flatnonzero((y == 1) & ok), n1, replace=False)
    i0 = rs.choice(np.flatnonzero((y == 0) & ok), n0, replace=False)
    return np.sort(np.concatenate([i1, i0]))


def max_prevalence_difference(Z, y):
    """Largest absolute difference in artefact prevalence between melanoma and benign images."""
    return float(np.abs(Z[y == 1].mean(axis=0) - Z[y == 0].mean(axis=0)).max())


def within_class_coefficients(score, y, Z):
    """Coefficients of the artefact labels in a least-squares regression of the standardised
    logit score on diagnosis and artefacts."""
    t = C.logit(score)
    t = (t - t.mean()) / t.std()
    keep = Z.std(axis=0) > 0
    X = np.column_stack([np.ones(len(y)), y, Z[:, keep]]).astype(float)
    beta = np.linalg.lstsq(X, t, rcond=None)[0][2:]
    out = np.full(Z.shape[1], np.nan)
    out[keep] = beta
    return out


def analyse(X, y, Z, g, Xh, yh):
    n = len(y)
    oof = {a: np.zeros(n) for a in "BCE"}
    for tr, te in C.diag_folds(y, g):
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
    pca = C.fit_pca(X)
    P, Ph = pca.transform(X), pca.transform(Xh)
    ham = {}
    sc, clf = C.fit_lr(P, y)
    ham["B"] = C.predict(sc, clf, Ph)
    er = C.fit_leace(P, Z)
    sc, clf = C.fit_lr(C.erase(er, P), y)
    ham["C"] = C.predict(sc, clf, C.erase(er, Ph))
    ec = C.fit_leace_within_class(P, Z, y)
    sc, clf = C.fit_lr(C.erase(ec, P), y)
    ham["E"] = C.predict(sc, clf, C.erase(ec, Ph))

    profile = np.array(["".join(map(str, r)) for r in Z.astype(int)])
    row = dict(n=n, n_melanoma=int(y.sum()), max_prevalence_difference=max_prevalence_difference(Z, y),
               n_profiles=int(len(np.unique(profile))))
    for j, art in enumerate(C.ARTIFACTS):
        row[f"n_melanoma_{art}"] = int(Z[y == 1, j].sum())
        row[f"n_benign_{art}"] = int(Z[y == 0, j].sum())
    for a in "BCE":
        row[f"auc_{a}"] = C.wauc(y, oof[a])
        row[f"aauc_{a}"] = C.waauc(y, oof[a], profile)[0]
        row[f"ham_auc_{a}"] = C.wauc(yh, ham[a])
        coef = within_class_coefficients(oof[a], y, Z)
        for j, art in enumerate(C.ARTIFACTS):
            row[f"coef_{a}_{art}"] = coef[j]
    return row


def main(key):
    t0 = time.time()
    isic, ham = C.load_isic(), C.load_ham()
    X = C.load_embeddings(key, "isic")[isic.diag]
    Xh = C.load_embeddings(key, "ham")[ham.keep]
    yh = ham.y_mel[ham.keep]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    profile = np.array(["".join(map(str, r)) for r in Z.astype(int)])
    rows = []
    for rep in range(N_REPEATS):
        rs = np.random.RandomState(1000 + rep)
        ib = balanced_indices(y, profile, rs)
        ir = random_indices(y, int(y[ib].sum()), int((1 - y[ib]).sum()), rs)
        support = np.isin(profile, np.unique(profile[ib]))
        isup = random_indices(y, int(y[ib].sum()), int((1 - y[ib]).sum()), rs, eligible=support)
        for design, idx in (("balanced", ib), ("random", ir), ("random_support", isup)):
            row = analyse(X[idx], y[idx], Z[idx], g[idx], Xh, yh)
            rows.append(dict(key=key, design=design, repeat=rep, n_eligible=int(support.sum()) if design != "random" else len(y), **row))
        r1, r2, r3 = rows[-3], rows[-2], rows[-1]
        print(f"[{key}] rep {rep}: balanced n={r1['n']} dC={r1['auc_C'] - r1['auc_B']:+.4f} dE={r1['auc_E'] - r1['auc_B']:+.4f} "
              f"| random dC={r2['auc_C'] - r2['auc_B']:+.4f} dE={r2['auc_E'] - r2['auc_B']:+.4f} "
              f"| random within support dC={r3['auc_C'] - r3['auc_B']:+.4f} dE={r3['auc_E'] - r3['auc_B']:+.4f} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(C.SCORES / f"{key}_balanced.csv", index=False)
    print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
