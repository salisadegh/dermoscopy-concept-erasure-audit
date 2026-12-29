"""Stage 0. Link near-duplicate images that the lesion identifiers do not connect.

    python 00e_link_near_duplicates.py

Lesion identifiers are missing for part of the development images, and duplicate uploads of one
photograph under different identifiers occur in ISIC collections.  Two annotated images that lie
in different identifier-based clusters are linked when their embeddings are nearly identical
under two encoders: cosine similarity of the mean-centred embeddings >= 0.92 for DINOv2 and
>= 0.84 for PanDerm.  The links are written to data/isic2019/near_duplicate_links.csv and are
merged with the identifier-based clusters by common.load_isic().  The same criterion is applied
between every external image and every development image.
"""
import os

import numpy as np
import pandas as pd
from PIL import Image

import common as C

T_DINO, T_PANDERM = 0.92, 0.84
LINKS = C.DATA / "isic2019" / "near_duplicate_links.csv"


def same_pixels(path_a, path_b):
    a, b = Image.open(path_a).convert("RGB"), Image.open(path_b).convert("RGB")
    return bool(a.size == b.size and np.array_equal(np.asarray(a), np.asarray(b)))


def centred_unit(D, mu):
    D = D - mu
    return D / np.linalg.norm(D, axis=1, keepdims=True)


def main():
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    ids, g = isic.meta["image"].values, isic.groups_identifier_only      # clusters before any linking
    n = len(ids)
    emb = {k: C.load_embeddings(k, "isic") for k in ("dinov2", "panderm")}
    mu = {k: v.mean(axis=0, keepdims=True) for k, v in emb.items()}
    A, B = centred_unit(emb["dinov2"], mu["dinov2"]), centred_unit(emb["panderm"], mu["panderm"])

    rows = []
    for s in range(0, n, 2000):
        S = A[s:s + 2000] @ A.T
        for i, j in zip(*np.nonzero(S >= T_DINO)):
            i += s
            if i < j and g[i] != g[j]:
                pan = float(B[i] @ B[j])
                if pan >= T_PANDERM:
                    rows.append(dict(image_a=ids[i], image_b=ids[j], similarity_dinov2=float(S[i - s, j]), similarity_panderm=pan,
                                     source=isic.meta["source"].values[i],
                                     lesion_id_a=isic.meta["lesion_id"].values[i], lesion_id_b=isic.meta["lesion_id"].values[j]))
    links = pd.DataFrame(rows)
    folder = C.DATA / "isic2019" / "thumbnails"
    links["identical_pixels"] = [same_pixels(folder / f"{a}.jpg", folder / f"{b}.jpg") for a, b in zip(links["image_a"], links["image_b"])]
    tmp = LINKS.with_suffix(".tmp")
    links.to_csv(tmp, index=False)
    os.replace(tmp, LINKS)
    links.to_csv(C.TABLES / "near_duplicate_links.csv", index=False)

    # reference values: images sharing a lesion identifier, and random pairs
    rs = np.random.RandomState(C.SEED)
    order = np.argsort(g, kind="stable")
    gs = g[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ends = np.r_[starts[1:], n]
    same = np.array([float(A[i] @ A[j]) for a, b in zip(starts, ends) if b - a > 1
                     for i, j in [rs.choice(order[a:b], 2, replace=False)]])
    rnd = np.array([float(A[i] @ A[j]) for i, j in rs.randint(0, n, size=(5000, 2)) if i != j])
    summary = [dict(comparison="development: images sharing a lesion identifier (one pair per lesion)", n_pairs=len(same),
                    median=np.median(same), p10=np.percentile(same, 10), p90=np.percentile(same, 90), maximum=same.max(), n_linked=np.nan),
               dict(comparison="development: random pairs", n_pairs=len(rnd), median=np.median(rnd), p10=np.percentile(rnd, 10),
                    p90=np.percentile(rnd, 90), maximum=rnd.max(), n_linked=np.nan),
               dict(comparison="development: pairs in different identifier-based clusters meeting the criterion", n_pairs=len(links),
                    median=links["similarity_dinov2"].median(), p10=links["similarity_dinov2"].quantile(0.1),
                    p90=links["similarity_dinov2"].quantile(0.9), maximum=links["similarity_dinov2"].max(), n_linked=len(links))]
    for cohort, key_cohort, m in (("HAM10000", "ham", len(ham.meta)), ("PH2", "ph2", len(ph2.ids))):
        Ea = centred_unit(C.load_embeddings("dinov2", key_cohort), mu["dinov2"])
        Eb = centred_unit(C.load_embeddings("panderm", key_cohort), mu["panderm"])
        Sa = Ea @ A.T
        nn = Sa.argmax(axis=1)
        best = Sa[np.arange(m), nn]
        hit = (Sa >= T_DINO) & ((Eb @ B.T) >= T_PANDERM)
        summary.append(dict(comparison=f"{cohort} image versus most similar development image", n_pairs=m, median=np.median(best),
                            p10=np.percentile(best, 10), p90=np.percentile(best, 90), maximum=best.max(), n_linked=int(hit.sum())))
    pd.DataFrame(summary).to_csv(C.TABLES / "near_duplicate_summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string())
    print(f"{len(links)} links written; by source: {links['source'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
