"""Stage 2h. Sensitivity of the results to the artefact labels.

    python 22_label_sensitivity.py <embedding-key>
    python 22_label_sensitivity.py --cohort
    python 22_label_sensitivity.py --merge

Two alternative label sets are used in place of DermArtifactDB:
  inferred   the classifier-inferred labels of Bissoto et al. (probability 0.5 or more), from which
             the DermArtifactDB labels were derived, for every development image;
  manual     the manual labels of Bissoto et al., for the development images that carry them.
Per encoder: the cost of marginal and within-class erasure under the lesion-grouped protocol with
the inferred labels, the hair differences in melanoma sensitivity under the three thresholds of
23_operating_strata.py with each label set (the reference scores are unchanged), and how well the
held-out reference score separates hair labels that disagree with the manual label from those that
agree, within diagnosis.  --cohort writes the odds ratios of each label set (encoder-free).
Outputs: _parts/labels22_<key>.csv; --merge writes label_sensitivity.csv; --cohort writes
label_set_associations.csv.
"""
import importlib.util
import sys

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"


def _op():
    spec = importlib.util.spec_from_file_location("op23", __file__.replace("22_label_sensitivity.py", "23_operating_strata.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def label_sets(isic):
    meta = isic.meta_d
    inferred = pd.read_csv(C.DATA / "external_annotations" / "isic_inferred_wocarcinoma.csv", index_col=0).set_index("image")
    have = meta["image"].isin(inferred.index).values
    Zi = np.full(isic.Zd.shape, np.nan)
    Zi[have] = (inferred.loc[meta.loc[have, "image"], C.ARTIFACTS].values >= 0.5).astype(float)
    manual = C.load_manual_annotations().set_index("image")
    hm = meta["image"].isin(manual.index).values
    Zm = np.full(isic.Zd.shape, np.nan)
    Zm[hm] = manual.loc[meta.loc[hm, "image"], C.ARTIFACTS].values.astype(float)
    return Zi, Zm


def odds_ratio(z, y):
    a, b = ((z == 1) & (y == 1)).sum() + 0.5, ((z == 0) & (y == 1)).sum() + 0.5
    c, d = ((z == 1) & (y == 0)).sum() + 0.5, ((z == 0) & (y == 0)).sum() + 0.5
    return (a * d) / (b * c)


def cohort():
    isic = C.load_isic()
    y, Z = isic.yd, isic.Zd
    Zi, Zm = label_sets(isic)
    rows = []
    for j, art in enumerate(C.ARTIFACTS):
        hi, hm = ~np.isnan(Zi[:, j]), ~np.isnan(Zm[:, j])
        rows.append(dict(artefact=art, n_inferred=int(hi.sum()), n_manual=int(hm.sum()),
                         or_dermartifactdb=odds_ratio(Z[:, j], y), or_inferred=odds_ratio(Zi[hi, j], y[hi]),
                         or_dermartifactdb_manual_subset=odds_ratio(Z[hm, j], y[hm]), or_manual=odds_ratio(Zm[hm, j], y[hm]),
                         prev_mel_dermartifactdb=Z[y == 1, j].mean(), prev_ben_dermartifactdb=Z[y == 0, j].mean(),
                         prev_mel_inferred=np.nanmean(Zi[y == 1, j]), prev_ben_inferred=np.nanmean(Zi[y == 0, j]),
                         disagree_mel=float(np.mean(Zi[hi & (y == 1), j] != Z[hi & (y == 1), j])),
                         disagree_ben=float(np.mean(Zi[hi & (y == 0), j] != Z[hi & (y == 0), j]))))
    pd.DataFrame(rows).to_csv(C.TABLES / "label_set_associations.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


def main(key):
    name = {v: k for k, v in C.MODELS.items()}[key]
    op = _op()
    isic = C.load_isic()
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    Zi, Zm = label_sets(isic)
    X = C.load_embeddings(key, "isic")[isic.diag]
    s = np.load(C.SCORES / f"{key}_core.npz")["B"]
    W = C.cluster_weights(g)
    rows = []
    # --- erasure with the inferred labels (images without an inferred label keep the DermArtifactDB label)
    Zalt = np.where(np.isnan(Zi), Z, Zi)
    oof = {a: np.zeros(len(y)) for a in ("C", "E")}
    for tr, te in C.diag_folds(y, g):
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        for a, er in (("C", C.fit_leace(Ptr, Zalt[tr])), ("E", C.fit_leace_within_class(Ptr, Zalt[tr], y[tr]))):
            sc, clf = C.fit_lr(C.erase(er, Ptr), y[tr])
            oof[a][te] = C.predict(sc, clf, C.erase(er, Pte))
    d = np.load(C.SCORES / f"{key}_core.npz")
    aB, bB = C.wauc(y, s), C.wauc(y, s, W)
    for a in ("C", "E"):
        r = dict(model=name, analysis=f"cost_{a}", labels="inferred", n=int(len(y)))
        op.put(r, "value", aB - C.wauc(y, oof[a]), bB - C.wauc(y, oof[a], W))
        rows.append(r)
        r = dict(model=name, analysis=f"cost_{a}", labels="DermArtifactDB", n=int(len(y)))
        op.put(r, "value", aB - C.wauc(y, d[a]), bB - C.wauc(y, d[a], W))
        rows.append(r)
    # --- hair differences with each label set
    _, _, t90, t95 = C.w_operating_points(y, s)
    _, _, b90, b95 = C.w_operating_points(y, s, W)
    thr = {"pooled90": (t90, b90), "pooled95": (t95, b95)}
    j = C.ARTIFACTS.index("hair")
    hm = ~np.isnan(Zm[:, j])
    for labels, z, within in (("DermArtifactDB", Z[:, j], np.ones(len(y), bool)), ("inferred", Zalt[:, j], np.ones(len(y), bool)),
                              ("DermArtifactDB, manual subset", Z[:, j], hm), ("manual", np.nan_to_num(Zm[:, j]), hm)):
        A, B = within & (z == 1), within & (z == 0)
        r = op.compare(dict(model=name, analysis="hair difference", labels=labels), y, s, W, A, B, thr)
        rows.append(r)
    # --- does the reference score separate hair-label errors from correct labels, within diagnosis?
    zman, zdb = Zm[hm, j], Z[hm, j]
    lg = C.logit(s[hm])
    for cls, cname in ((1, "melanoma"), (0, "benign")):
        for kind, truth, wrong in (("false positive", 0, 1), ("false negative", 1, 0)):
            m = (y[hm] == cls) & (zman == truth)
            err = (zdb[m] == wrong).astype(int)
            r = dict(model=name, analysis="score and label error", labels=f"{cname}: {kind}", n=int(m.sum()), n_errors=int(err.sum()))
            if 5 <= err.sum() <= len(err) - 5:
                r["value"] = C.wauc(err, lg[m])
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = C.wauc(err, lg[m], W[:, np.flatnonzero(hm)[m]])
                r["value_lo"], r["value_hi"] = (float(v) for v in np.nanpercentile(bt, [2.5, 97.5]))
            rows.append(r)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"labels22_{key}.csv", index=False)
    print(pd.DataFrame(rows)[[c for c in ("analysis", "labels", "value", "sens_diff_pooled90", "sens_diff_matched90") if c in pd.DataFrame(rows)]].round(4).to_string())


def merge():
    order = list(C.MODELS)
    df = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("labels22_*.csv"))], ignore_index=True)
    df["_o"] = df["model"].map(order.index)
    df.sort_values(["_o"], kind="stable").drop(columns="_o").to_csv(C.TABLES / "label_sensitivity.csv", index=False)
    print(f"wrote label_sensitivity.csv ({len(df)} rows, {df['model'].nunique()} encoders)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    elif sys.argv[1] == "--cohort":
        cohort()
    else:
        main(sys.argv[1])
