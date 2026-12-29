"""Stage 1h. External evaluation at matched image resolution, one encoder per call.

    python 09_resolution_matched.py <embedding-key>

The development images are ISIC Archive 256-pixel thumbnails, whereas the main external analysis
embeds HAM10000 images as distributed (600 x 450 pixels).  Here the probes fitted on the whole
development cohort are applied to embeddings of the ISIC Archive thumbnails of the same HAM10000
images, so that development and external images share one preprocessing path.
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C


def main(key):
    t0 = time.time()
    isic = C.load_isic()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z = isic.yd, isic.Zd
    Xh_full = C.load_embeddings(key, "ham")
    Xh = np.load(C.DATA / "embeddings" / f"ham_thumb_{key}.npy").astype(np.float64)
    cosine = (Xh * Xh_full).sum(axis=1) / (np.linalg.norm(Xh, axis=1) * np.linalg.norm(Xh_full, axis=1))
    k = len(C.ARTIFACTS)
    pca = C.fit_pca(X)
    P, Ph = pca.transform(X), pca.transform(Xh)
    out = {}
    sc, clf = C.fit_lr(P, y)
    out["ham_B"] = C.predict(sc, clf, Ph)
    er = C.fit_leace(P, Z)
    sc, clf = C.fit_lr(C.erase(er, P), y)
    out["ham_C"] = C.predict(sc, clf, C.erase(er, Ph))
    ec = C.fit_leace_within_class(P, Z, y)
    sc, clf = C.fit_lr(C.erase(ec, P), y)
    out["ham_E"] = C.predict(sc, clf, C.erase(ec, Ph))
    Pd, Phd = C.random_subspace_removal(P, [Ph], k, C.SEED)
    sc, clf = C.fit_lr(Pd, y)
    out["ham_D"] = C.predict(sc, clf, Phd)
    np.savez_compressed(C.SCORES / f"{key}_hamthumb.npz", cosine=cosine, **out)

    # statistics (image-level bootstrap, paired with the main external analysis)
    ham = C.load_ham()
    yh = ham.y_mel[ham.keep]
    Wh = C.iid_weights(len(yh))
    full = dict(np.load(C.SCORES / f"{key}_core.npz"))
    name = {v: k_ for k_, v in C.MODELS.items()}[key]
    tp = {a: C.wauc(yh, out[f"ham_{a}"][ham.keep]) for a in "BCED"}
    tb = {a: C.wauc(yh, out[f"ham_{a}"][ham.keep], Wh) for a in "BCED"}
    fp = {a: C.wauc(yh, full[f"ham_{a}"][ham.keep]) for a in "BCED"}
    fb = {a: C.wauc(yh, full[f"ham_{a}"][ham.keep], Wh) for a in "BCED"}
    row = dict(model=name, n=len(yh), n_melanoma=int(yh.sum()), mean_cosine_similarity=float(cosine.mean()))

    def stat(col, point, boot):
        s_ = C.summarise(point, boot)
        row[col], row[col + "_lo"], row[col + "_hi"], row[col + "_p"] = s_["est"], s_["lo"], s_["hi"], s_["p"]

    stat("auc_B_thumbnail", tp["B"], tb["B"])
    stat("auc_B_full", fp["B"], fb["B"])
    stat("d_B_thumbnail_vs_full", tp["B"] - fp["B"], tb["B"] - fb["B"])
    for a in "CED":
        stat(f"d_{a}B_thumbnail", tp[a] - tp["B"], tb[a] - tb["B"])
        stat(f"d_{a}B_full", fp[a] - fp["B"], fb[a] - fb["B"])
    parts = C.TABLES / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(parts / f"resolution_{key}.csv", index=False)
    print(f"[{key}] mean cosine similarity {cosine.mean():.4f} | thumbnail " +
          " ".join(f"{a}={tp[a]:.4f}" for a in "BCED") + " | full " + " ".join(f"{a}={fp[a]:.4f}" for a in "BCED") +
          f" | done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
