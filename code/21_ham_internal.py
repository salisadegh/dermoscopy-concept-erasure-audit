"""Stage 2f. Internal replication in HAM10000.

    python 21_ham_internal.py <embedding-key>
    python 21_ham_internal.py --merge

The development analysis is repeated inside HAM10000, with nothing transferred from the development
cohort: the labelled lesions (one image per lesion, ISIC Archive thumbnails), melanoma against
benign lesions, five stratified folds, 256 principal components and standardised logistic
regression fitted within the training folds.  Erasure (marginal LEACE, LEACE fitted within classes,
task-conditional LEACE) is fitted to the artefact labels with at least 20 positive and 20 negative
lesions in the analysed set.  Controls: LEACE fitted to the labels permuted across all lesions
(breaks the association and the link to the image) and permuted within diagnostic class (keeps the
association, breaks the link to the image), 20 draws each.  The profile-adjusted AUROC uses the
combinations of the same labels as strata.  The analysis is run in all labelled lesions and,
separately fitted, outside the MoleMax follow-up series.  Intervals: 2,000 bootstrap resamples of
lesions.  Writes results/tables/_parts/hamint21_<key>.csv; --merge writes ham_internal.csv.
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"
N_PERM = 20


def oof_arms(X, y, Z, folds, rs):
    n = len(y)
    out = {k: np.zeros(n) for k in ("B", "C", "E", "F")}
    perm_w = np.zeros((N_PERM, n))
    perm_a = np.zeros((N_PERM, n))
    for tr, te in folds:
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        out["B"][te] = C.predict(sc, clf, Pte)
        for arm, fit in (("C", lambda: C.fit_leace(Ptr, Z[tr])), ("E", lambda: C.fit_leace_within_class(Ptr, Z[tr], y[tr])),
                         ("F", lambda: C.fit_tc_leace(Ptr, Z[tr], y[tr]))):
            er = fit()
            s_, c_ = C.fit_lr(C.erase(er, Ptr), y[tr])
            out[arm][te] = C.predict(s_, c_, C.erase(er, Pte))
        for b in range(N_PERM):
            Zw = Z[tr].copy()
            for cls in (0, 1):
                idx = np.flatnonzero(y[tr] == cls)
                Zw[idx] = Zw[idx][rs.permutation(len(idx))]
            Za = Z[tr][rs.permutation(len(tr))]
            for Zp, store in ((Zw, perm_w), (Za, perm_a)):
                er = C.fit_leace(Ptr, Zp)
                s_, c_ = C.fit_lr(C.erase(er, Ptr), y[tr])
                store[b, te] = C.predict(s_, c_, C.erase(er, Pte))
    return out, perm_w, perm_a


def put(r, name, pt, bt):
    r[name] = float(pt)
    r[f"{name}_lo"], r[f"{name}_hi"] = (float(v) for v in np.percentile(bt, [2.5, 97.5]))


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    ham = C.load_ham()
    Xall = C.load_embeddings(key, "ham_thumb")
    rows = []
    for subset, extra in (("labelled", np.ones(len(ham.y_mel), bool)), ("labelled outside MoleMax", ham.source != "vidir_molemax")):
        m = ham.keep & ham.has_labels & extra
        X, y, Zfull = Xall[m], ham.y_mel[m], ham.Z[m].astype(float)
        use = [j for j in range(Zfull.shape[1]) if 20 <= Zfull[:, j].sum() <= len(y) - 20]
        Z = Zfull[:, use]
        labels = [C.ARTIFACTS[j] for j in use]
        folds = C.diag_folds(y, np.arange(len(y)))
        rs = np.random.RandomState(C.SEED)
        o, pw, pa = oof_arms(X, y, Z, folds, rs)
        W = C.iid_weights(len(y))
        aB, bB = C.wauc(y, o["B"]), C.wauc(y, o["B"], W)
        r = dict(model=name, subset=subset, n=int(len(y)), n_melanoma=int(y.sum()), labels=" ".join(labels))
        put(r, "auc_B", aB, bB)
        for arm in ("C", "E", "F"):
            put(r, f"cost_{arm}", aB - C.wauc(y, o[arm]), bB - C.wauc(y, o[arm], W))
        for tag, P in (("perm_within", pw), ("perm_across", pa)):
            costs = np.array([aB - C.wauc(y, P[b]) for b in range(N_PERM)])
            r[tag] = float(costs.mean())
            r[f"{tag}_p2.5"], r[f"{tag}_p97.5"] = (float(v) for v in np.percentile(costs, [2.5, 97.5]))
        prof = np.array(["".join(map(str, row)) for row in Z.astype(int)])
        adj, share = C.waauc(y, o["B"], prof)
        adj_b, _ = C.waauc(y, o["B"], prof, W)
        put(r, "adjusted_gap", aB - adj, bB - adj_b)
        r["adjusted_case_share"] = share
        for j, art in zip(range(Z.shape[1]), labels):
            p1, p0 = Z[y == 1, j].mean(), Z[y == 0, j].mean()
            r[f"prev_mel_{art}"], r[f"prev_ben_{art}"] = float(p1), float(p0)
        rows.append(r)
        print(f"[{key}] {subset}: n={len(y)} mel={int(y.sum())} B={aB:.3f} C={r['cost_C']:.4f} E={r['cost_E']:.4f} "
              f"Pw={r['perm_within']:.4f} Pa={r['perm_across']:.4f} gap={r['adjusted_gap']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"hamint21_{key}.csv", index=False)


def merge():
    frames = [pd.read_csv(p) for p in sorted(PARTS.glob("hamint21_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    order = list(C.MODELS)
    df["_o"] = df["model"].map(order.index)
    df.sort_values(["subset", "_o"], kind="stable").drop(columns="_o").to_csv(C.TABLES / "ham_internal.csv", index=False)
    print(f"wrote ham_internal.csv ({len(df)} rows, {df['model'].nunique()} encoders)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
