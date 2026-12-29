"""Stage 1j. Sensitivity analysis: the whole thumbnail as encoder input, one encoder per call.

    python 16_uncropped_input.py <embedding-key>
    python 16_uncropped_input.py --merge

The main analysis follows each encoder's own preprocessing, which resizes the shorter side and
crops the centre, so that the periphery of non-square thumbnails (where dark corners, rulers,
gel borders, ink and patches tend to lie) is not seen.  Here the development images are embedded
with the whole thumbnail resized to the input size (00_extract_embeddings.py --no-crop), and the
reference arm, marginal and class-conditional erasure and the artefact probes are repeated under
the same lesion-grouped folds.  Writes results/tables/uncropped_input.csv (after --merge).
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

ART = C.ARTIFACTS
PARTS = C.TABLES / "_parts"


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic_nocrop")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    n, k = len(y), len(ART)
    oof = {a: np.zeros(n) for a in "BCE"}
    dec = np.zeros((k, n))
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
        for j in range(k):
            sc, clf = C.fit_lr(Ptr, Z[tr][:, j].astype(int))
            dec[j, te] = C.predict(sc, clf, Pte)
    np.savez_compressed(C.SCORES / f"{key}_nocrop.npz", **oof, dec=dec)

    core = dict(np.load(C.SCORES / f"{key}_core.npz"))
    W = C.cluster_weights(g)
    source = isic.meta_d["source"].values
    profile = np.array(["".join(map(str, r)) for r in Z.astype(int)])
    rows = []
    for subset, m in (("all", np.ones(n, bool)), ("Barcelona", source == "BCN"), ("earlier challenges", source != "BCN")):
        r = dict(model=name, subset=subset, n=int(m.sum()), n_melanoma=int(y[m].sum()))
        for tag, sc_ in (("uncropped", oof), ("cropped", {a: core[a] for a in "BCE"})):
            pt = {a: C.wauc(y[m], sc_[a][m]) for a in "BCE"}
            bt = {a: C.wauc(y[m], sc_[a][m], W[:, m]) for a in "BCE"}
            for a in "BCE":
                s = C.summarise(pt[a], bt[a])
                r[f"auc_{a}_{tag}"], r[f"auc_{a}_{tag}_lo"], r[f"auc_{a}_{tag}_hi"] = s["est"], s["lo"], s["hi"]
            for a in "CE":
                s = C.summarise(pt[a] - pt["B"], bt[a] - bt["B"])
                r[f"d_{a}B_{tag}"], r[f"d_{a}B_{tag}_lo"], r[f"d_{a}B_{tag}_hi"] = s["est"], s["lo"], s["hi"]
            pa, _ = C.waauc(y[m], sc_["B"][m], profile[m])
            ba, _ = C.waauc(y[m], sc_["B"][m], profile[m], W[:, m])
            s = C.summarise(pt["B"] - pa, bt["B"] - ba)
            r[f"gap_profile_B_{tag}"], r[f"gap_profile_B_{tag}_lo"], r[f"gap_profile_B_{tag}_hi"] = s["est"], s["lo"], s["hi"]
        for j, art in enumerate(ART):
            z = Z[m, j].astype(int)
            if z.sum() >= 20 and (1 - z).sum() >= 20:
                r[f"dec_{art}_uncropped"] = C.wauc(z, dec[j, m])
                r[f"dec_{art}_cropped"] = C.wauc(z, core["dec_pre"][j, m])
        rows.append(r)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"uncropped_{key}.csv", index=False)
    print(f"[{key}] uncropped input analysis done in {time.time() - t0:.0f}s", flush=True)


def merge():
    order = list(C.MODELS)
    frames = [pd.read_csv(p) for p in sorted(PARTS.glob("uncropped_*.csv"))]
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        df.sort_values(["_o"], kind="stable").drop(columns="_o").to_csv(C.TABLES / "uncropped_input.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
