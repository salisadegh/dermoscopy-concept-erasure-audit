"""Stage 2i. Score differences with hair within lesions, and what can produce them.

    python 24_within_lesion.py <embedding-key>
    python 24_within_lesion.py --merge

Clusters with at least two images and a single diagnosis (development cohort, reference probe,
standardised held-out logit).  Three estimators of the score difference between images with and
without hair: within clusters (fixed effects, other six labels as covariates); within clusters in
which none of the other six labels varies (hair only as covariate); and between clusters (cluster
means of the score regressed on cluster means of the labels and on the diagnosis, weighted by
cluster size).  Also: the source of the clusters in which hair varies, and the number of such
clusters that label errors alone would produce if the true hair label were constant within each
cluster (error rates of Supplementary Table S10 by diagnosis, true label taken as the majority
label of the cluster, errors independent between images).  Intervals: 2,000 cluster resamples.
Writes _parts/within24_<key>.csv; --merge writes within_lesion.csv.
"""
import sys

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"
ERR = {1: dict(fn=0.076, fp=0.059), 0: dict(fn=0.032, fp=0.112)}


def put(r, name, pt, bt):
    r[name] = float(pt)
    r[f"{name}_lo"], r[f"{name}_hi"] = (float(v) for v in np.percentile(bt, [2.5, 97.5]))


def main(key):
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, Z, g = isic.yd, isic.Zd.astype(float), isic.groups_diag
    W = C.cluster_weights(g)
    s = C.logit(np.load(C.SCORES / f"{key}_core.npz")["B"])
    s = (s - s.mean()) / s.std()
    size = np.bincount(g)[g]
    mixed = pd.Series(y).groupby(g).transform("nunique").values > 1
    multi = (size >= 2) & ~mixed
    j = C.ARTIFACTS.index("hair")
    others = [k for k in range(Z.shape[1]) if k != j]
    gm, sm, Zm, ym = g[multi], s[multi], Z[multi], y[multi]
    src = isic.meta_d["source"].values[multi]
    frame = pd.DataFrame(Zm, columns=C.ARTIFACTS)
    vary = frame.groupby(gm).transform("nunique").values > 1                      # per image: does label k vary in its cluster
    hair_vary_cl = pd.Series(vary[:, j]).groupby(gm).first()
    other_const = ~vary[:, others].any(axis=1)

    def demean(v, groups):
        f = pd.DataFrame(v if v.ndim == 2 else v[:, None])
        return (f - f.groupby(groups).transform("mean")).values

    r = dict(model=name, n_clusters=int(len(np.unique(gm))), n_images=int(multi.sum()),
             n_clusters_hair_varies=int(hair_vary_cl.sum()),
             share_barcelona_hair_varies=float(pd.Series(src == "BCN").groupby(gm).first()[hair_vary_cl].mean()))
    # expected hair-varying clusters from label error alone
    cl = pd.DataFrame(dict(g=gm, z=Zm[:, j], y=ym)).groupby("g").agg(m=("z", "size"), z=("z", "mean"), y=("y", "first"))
    exp_n = 0.0
    for _, c_ in cl.iterrows():
        e = ERR[int(c_.y)]["fn" if c_.z >= 0.5 else "fp"]
        exp_n += 1 - (1 - e) ** c_.m - e ** c_.m
    r["expected_hair_varies_from_errors"] = float(exp_n)
    r["n_clusters_hair_only_varies"] = int(pd.Series(vary[:, j] & other_const).groupby(gm).first().sum())
    ones = np.ones((1, len(sm)), dtype=np.int16)
    Wm = W[:, multi]
    # (a) within clusters, all labels that vary in at least 20 clusters
    varying = [int((frame.iloc[:, k].groupby(gm).nunique() > 1).sum()) for k in range(Z.shape[1])]
    cols = [k for k in range(Z.shape[1]) if varying[k] >= 20]
    Xw, tw = demean(Zm[:, cols], gm), demean(sm, gm)[:, 0]
    i = cols.index(j)
    put(r, "within", C.w_ols(Xw, tw, ones)[0][i], C.w_ols(Xw, tw, Wm)[:, i])
    # (b) within clusters in which no other label varies
    keep = pd.Series(other_const).groupby(gm).transform("all").values
    gk = gm[keep]
    Xk, tk = demean(Zm[keep][:, [j]], gk), demean(sm[keep], gk)[:, 0]
    r["n_clusters_other_constant"] = int(len(np.unique(gk)))
    r["n_clusters_other_constant_hair_varies"] = int(pd.Series(vary[keep, j]).groupby(gk).first().sum())
    put(r, "within_other_constant", C.w_ols(Xk, tk, ones[:, keep])[0][0], C.w_ols(Xk, tk, Wm[:, keep])[:, 0])
    # (c) between clusters: cluster means, weighted by cluster size
    ug, inv = np.unique(gm, return_inverse=True)
    cnt = np.bincount(inv)
    mean = lambda v: np.bincount(inv, weights=v) / cnt
    Xb = np.column_stack([np.ones(len(ug)), mean(ym.astype(float))] + [mean(Zm[:, k]) for k in cols])
    tb = mean(sm)
    # a cluster drawn k times in a resample carries weight k x size, which is the sum of its image weights
    Wc = np.stack([np.bincount(inv, weights=Wm[b].astype(float)) for b in range(Wm.shape[0])])
    put(r, "between", C.w_ols(Xb, tb, cnt[None, :].astype(float))[0][2 + i], C.w_ols(Xb, tb, Wc)[:, 2 + i])
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r]).to_csv(PARTS / f"within24_{key}.csv", index=False)
    print(pd.DataFrame([r]).round(3).T.to_string())


def merge():
    order = list(C.MODELS)
    df = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("within24_*.csv"))], ignore_index=True)
    df["_o"] = df["model"].map(order.index)
    df.sort_values("_o").drop(columns="_o").to_csv(C.TABLES / "within_lesion.csv", index=False)
    print(f"wrote within_lesion.csv ({len(df)} rows)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
