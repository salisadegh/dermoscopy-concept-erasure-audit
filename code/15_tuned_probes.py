"""Stage 1i. Tuned probes and erasure in the full embedding space, one encoder per call.

    python 15_tuned_probes.py <embedding-key>
    python 15_tuned_probes.py --merge

Two departures from the main analysis, under the same lesion-grouped outer folds:
  tuned       the number of principal components (64, 128, 256, 512) and the inverse
              regularisation strength of the logistic probe (0.01, 0.1, 1) are chosen separately
              for each arm (B, C, E) by an inner three-fold lesion-grouped cross-validation on the
              training folds (largest inner AUROC); erasure is refitted within every inner fold
  full_space  LEACE is fitted to the standardised full embedding before the principal-component
              projection (marginal: C_full; class-conditional: E_full); probe as in the main analysis
Writes results/scores/<key>_tuned.npz and results/tables/tuned_probes.csv (after --merge).
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import common as C

DIMS = [64, 128, 256, 512]
C_GRID = [0.01, 0.1, 1.0]
PARTS = C.TABLES / "_parts"


def eraser_for(arm, P, Z, y):
    if arm == "B":
        return None
    return C.fit_leace(P, Z) if arm == "C" else C.fit_leace_within_class(P, Z, y)


def apply(er, P):
    return P if er is None else C.erase(er, P)


def tune(X, y, Z, g, arm):
    """Inner lesion-grouped cross-validation over (components, C); returns the best pair."""
    inner = C.diag_folds(y, g, n_splits=3)
    score = np.zeros((len(DIMS), len(C_GRID)))
    for tr, va in inner:
        pca = C.fit_pca(X[tr], max(DIMS))
        Ptr_all, Pva_all = pca.transform(X[tr]), pca.transform(X[va])
        for i, d in enumerate(DIMS):
            Ptr, Pva = Ptr_all[:, :d], Pva_all[:, :d]
            er = eraser_for(arm, Ptr, Z[tr], y[tr])
            Etr, Eva = apply(er, Ptr), apply(er, Pva)
            for k, c in enumerate(C_GRID):
                sc, clf = C.fit_lr(Etr, y[tr], C=c)
                score[i, k] += C.wauc(y[va], C.predict(sc, clf, Eva))
    i, k = np.unravel_index(np.argmax(score), score.shape)
    return DIMS[i], C_GRID[k]


def fit_predict(Xtr, ytr, Ztr, Xtes, arm, d, c):
    pca = C.fit_pca(Xtr, d)
    Ptr = pca.transform(Xtr)
    er = eraser_for(arm, Ptr, Ztr, ytr)
    sc, clf = C.fit_lr(apply(er, Ptr), ytr, C=c)
    return [C.predict(sc, clf, apply(er, pca.transform(Xt))) for Xt in Xtes]


def full_space(Xtr, ytr, Ztr, Xtes, arm):
    std = StandardScaler().fit(Xtr)
    Str = std.transform(Xtr)
    er = C.fit_leace(Str, Ztr) if arm == "C" else C.fit_leace_within_class(Str, Ztr, ytr)
    Etr = C.erase(er, Str)
    pca = C.fit_pca(Etr)
    sc, clf = C.fit_lr(pca.transform(Etr), ytr)
    return [C.predict(sc, clf, pca.transform(C.erase(er, std.transform(Xt)))) for Xt in Xtes]


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic, ham = C.load_isic(), C.load_ham()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    thumb = C.embedding_file(key, "ham_thumb")
    Xh = np.load(thumb).astype(np.float64) if thumb.exists() else None
    oof = {a: np.zeros(len(y)) for a in ("tB", "tC", "tE", "C_full", "E_full")}
    chosen = []
    for f, (tr, te) in enumerate(C.diag_folds(y, g)):
        for arm in "BCE":
            d, c = tune(X[tr], y[tr], Z[tr], g[tr], arm)
            chosen.append(dict(model=name, fold=f, arm=arm, components=d, C=c))
            oof["t" + arm][te] = fit_predict(X[tr], y[tr], Z[tr], [X[te]], arm, d, c)[0]
        for arm in "CE":
            oof[f"{arm}_full"][te] = full_space(X[tr], y[tr], Z[tr], [X[te]], arm)[0]
        print(f"[{key}] fold {f} ({time.time() - t0:.0f}s)", flush=True)
    ext = {}
    if Xh is not None:
        for arm in "BCE":
            d, c = tune(X, y, Z, g, arm)
            chosen.append(dict(model=name, fold="all", arm=arm, components=d, C=c))
            ext["ham_t" + arm] = fit_predict(X, y, Z, [Xh], arm, d, c)[0]
    np.savez_compressed(C.SCORES / f"{key}_tuned.npz", **oof, **ext)

    core = dict(np.load(C.SCORES / f"{key}_core.npz"))
    W = C.cluster_weights(g)
    r = dict(model=name)

    def stat(col, point, boot, p=False):
        s = C.summarise(point, boot)
        r[col], r[col + "_lo"], r[col + "_hi"] = s["est"], s["lo"], s["hi"]
        if p:
            r[col + "_p"] = s["p"]

    sc_ = {**{k: v for k, v in oof.items()}, "B": core["B"], "C": core["C"], "E": core["E"]}
    pt = {k: C.wauc(y, v) for k, v in sc_.items()}
    bt = {k: C.wauc(y, v, W) for k, v in sc_.items()}
    for k in sc_:
        stat(f"auc_{k}", pt[k], bt[k])
    stat("d_tC_tB", pt["tC"] - pt["tB"], bt["tC"] - bt["tB"], p=True)
    stat("d_tE_tB", pt["tE"] - pt["tB"], bt["tE"] - bt["tB"], p=True)
    stat("d_Cfull_B", pt["C_full"] - pt["B"], bt["C_full"] - bt["B"], p=True)
    stat("d_Efull_B", pt["E_full"] - pt["B"], bt["E_full"] - bt["B"], p=True)
    stat("d_tB_B", pt["tB"] - pt["B"], bt["tB"] - bt["B"], p=True)
    if ext:
        yh = ham.y_mel[ham.keep]
        Wh = C.iid_weights(len(yh))
        hp = {a: C.wauc(yh, ext["ham_t" + a][ham.keep]) for a in "BCE"}
        hb = {a: C.wauc(yh, ext["ham_t" + a][ham.keep], Wh) for a in "BCE"}
        stat("ham_auc_tB", hp["B"], hb["B"])
        stat("ham_d_tC_tB", hp["C"] - hp["B"], hb["C"] - hb["B"], p=True)
        stat("ham_d_tE_tB", hp["E"] - hp["B"], hb["E"] - hb["B"], p=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r]).to_csv(PARTS / f"tuned_{key}.csv", index=False)
    pd.DataFrame(chosen).to_csv(PARTS / f"tuned_choices_{key}.csv", index=False)
    print(f"[{key}] tuned probes done in {time.time() - t0:.0f}s", flush=True)


def merge():
    order = list(C.MODELS)
    for stem, out in (("tuned_", "tuned_probes.csv"), ("tuned_choices_", "tuned_probe_choices.csv")):
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(f"{stem}*.csv"))
                  if (stem == "tuned_choices_") == p.name.startswith("tuned_choices_")]
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df["_o"] = df["model"].map(order.index)
            df.sort_values("_o", kind="stable").drop(columns="_o").to_csv(C.TABLES / out, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
