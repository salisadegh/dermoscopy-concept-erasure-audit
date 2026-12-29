"""Stage 2a. Cohort detail that does not depend on an encoder.

    python 12_cohort_detail.py

Outputs (results/tables/):
  external_artefact_prevalence.csv  artefact prevalence by diagnosis in HAM10000 (DermArtifactDB
                                    labels), odds ratios overall and outside the MoleMax series
  external_artefact_by_source.csv   artefact prevalence in each HAM10000 source series
  baseline_predictors.csv           AUROC for melanoma of predictors that see no image: the seven
                                    artefact labels (fitted in development), source, verification
                                    type and age, in each cohort
  verification_by_diagnosis.csv     how the diagnosis was established, by diagnosis and cohort
  verification_by_artefact.csv      share of benign images verified by histopathology, with and without each artefact
  development_case_mix.csv          melanoma subtype, naevus subtype, children, dermoscopy type,
                                    patient identifiers, original image formats
  unannotated_images.csv            the ISIC 2019 training images that DermArtifactDB does not label
  crop_coverage.csv                 share of each thumbnail inside the encoder's centre crop, and
                                    the factor by which the thumbnail is enlarged, by encoder and source
  near_duplicate_diagnoses.csv      recorded diagnoses of the two images of every near-duplicate link
  label_lineage.csv                 agreement of the DermArtifactDB labels with the classifier-inferred
                                    ISIC 2019 labels of Bissoto et al., by source
  label_error_by_diagnosis.csv      DermArtifactDB against manual labels, by diagnosis
  subcollection_odds_ratios.csv     artefact-melanoma odds ratios stratified by sub-collection
                                    (Barcelona and each original image format of the earlier
                                    challenges; Mantel-Haenszel), with a lesion-cluster bootstrap
"""
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import cross_val_predict, StratifiedGroupKFold

import common as C

ART = C.ARTIFACTS
# encoder key -> (shorter side after resizing, centre crop); see 00_extract_embeddings.py
GEOMETRY = {"resnet50": (235, 224), "efficientnet": (329, 288), "convnext": (256, 224), "vit": (248, 224),
            "clip": (224, 224), "dinov2": (256, 224), "monet": (224, 224), "panderm": (256, 224)}


def odds_ratio(z, y, w=None):
    w = np.ones(len(y)) if w is None else w
    a = (w * ((z == 1) & (y == 1))).sum() + 0.5
    b = (w * ((z == 1) & (y == 0))).sum() + 0.5
    c = (w * ((z == 0) & (y == 1))).sum() + 0.5
    d = (w * ((z == 0) & (y == 0))).sum() + 0.5
    return a * d / (b * c)


def mantel_haenszel(z, y, strata, W):
    """Mantel-Haenszel odds ratio across strata, for every row of W (no continuity correction)."""
    num = np.zeros(W.shape[0])
    den = np.zeros(W.shape[0])
    for s in np.unique(strata):
        m = strata == s
        w = W[:, m].astype(np.float64)
        zz, yy = z[m], y[m]
        a = (w * ((zz == 1) & (yy == 1))).sum(axis=1)
        b = (w * ((zz == 1) & (yy == 0))).sum(axis=1)
        c = (w * ((zz == 0) & (yy == 1))).sum(axis=1)
        d = (w * ((zz == 0) & (yy == 0))).sum(axis=1)
        n = w.sum(axis=1)
        num += np.where(n > 0, a * d / np.where(n > 0, n, 1), 0)
        den += np.where(n > 0, b * c / np.where(n > 0, n, 1), 0)
    return num / den


def stat(row, name, point, boot):
    s = C.summarise(point, boot)
    row[name], row[name + "_lo"], row[name + "_hi"] = s["est"], s["lo"], s["hi"]


def auc_of(y, s, W):
    return C.wauc(y, s), C.wauc(y, s, W)


def main():
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    src = pd.read_csv(C.DATA / "isic2019" / "isic2019_source_metadata.csv").set_index("image")
    meta = isic.meta_d.copy()
    for col in ("diagnosis_4", "diagnosis_5", "dermoscopic_type", "patient_id"):
        meta[col] = src.loc[meta["image"], col].values
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    W = C.cluster_weights(g)

    # ------------------------------------------------------------------ HAM10000 artefact prevalence
    m = ham.keep & ham.has_labels
    yh, Zh, sh = ham.y_mel[m], ham.Z[m], ham.source[m]
    Wh = C.iid_weights(int(m.sum()))
    rows = []
    for j, art in enumerate(ART):
        z = Zh[:, j]
        r = dict(artefact=art, n_melanoma=int(yh.sum()), n_benign=int((1 - yh).sum()),
                 melanoma_with=int(z[yh == 1].sum()), benign_with=int(z[yh == 0].sum()),
                 pct_melanoma=100 * z[yh == 1].mean(), pct_benign=100 * z[yh == 0].mean())
        if z.sum() >= 5:
            stat(r, "odds_ratio", odds_ratio(z, yh), np.array([odds_ratio(z, yh, w) for w in Wh.astype(float)]))
            out = sh != "vidir_molemax"
            stat(r, "odds_ratio_outside_molemax", odds_ratio(z[out], yh[out]),
                 np.array([odds_ratio(z[out], yh[out], w) for w in Wh[:, out].astype(float)]))
            stat(r, "odds_ratio_mh_source", mantel_haenszel(z, yh, sh, np.ones((1, len(z)), dtype=np.int16))[0],
                 mantel_haenszel(z, yh, sh, Wh))
        rows.append(r)
    pd.DataFrame(rows).to_csv(C.TABLES / "external_artefact_prevalence.csv", index=False)

    rows = []
    for s in ("vidir_molemax", "vidir_modern", "rosendahl", "vienna_dias"):
        ms = sh == s
        r = dict(source=s, n=int(ms.sum()), n_melanoma=int(yh[ms].sum()))
        for j, art in enumerate(ART):
            r[f"pct_{art}"] = 100 * Zh[ms, j].mean()
        rows.append(r)
    ham_all = ham.meta[ham.keep]
    for s in ("vidir_molemax", "vidir_modern", "rosendahl", "vienna_dias"):     # label coverage per series
        ms = ham_all["dataset"] == s
        rows[[r_["source"] for r_ in rows].index(s)].update(
            n_evaluated=int(ms.sum()), n_labelled=int((ham.has_labels[ham.keep] & ms.values).sum()),
            n_melanoma_evaluated=int(((ham_all["dx"] == "mel") & ms).sum()),
            pct_histopathology=100 * (ham_all.loc[ms, "dx_type"] == "histo").mean())
    pd.DataFrame(rows).to_csv(C.TABLES / "external_artefact_by_source.csv", index=False)

    # ------------------------------------------------------------------ predictors that see no image
    rows = []
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=2000)
    oof = cross_val_predict(lr, Z, y, groups=g, cv=folds, method="predict_proba")[:, 1]
    lr.fit(Z, y)
    rows.append(dict(cohort="development", predictor="seven artefact labels (out of fold)", n=len(y), n_melanoma=int(y.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(y, oof, W)))))
    Wp = C.iid_weights(len(ph2.y))
    rows.append(dict(cohort="HAM10000", predictor="seven artefact labels (fitted in development)", n=len(yh), n_melanoma=int(yh.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(yh, lr.predict_proba(Zh)[:, 1], Wh)))))
    rows.append(dict(cohort="PH2", predictor="seven artefact labels (fitted in development)", n=len(ph2.y), n_melanoma=int(ph2.y.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(ph2.y, lr.predict_proba(ph2.Z)[:, 1], Wp)))))
    histo = (meta["diagnosis_confirm_type"] == "histopathology").values.astype(float)
    age = pd.to_numeric(meta["age_approx"], errors="coerce")
    rows.append(dict(cohort="development", predictor="source (Barcelona)", n=len(y), n_melanoma=int(y.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(y, (meta["source"] == "BCN").values.astype(float), W)))))
    rows.append(dict(cohort="development", predictor="verified by histopathology", n=len(y), n_melanoma=int(y.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(y, histo, W)))))
    ok = age.notna().values
    rows.append(dict(cohort="development", predictor="age", n=int(ok.sum()), n_melanoma=int(y[ok].sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(y[ok], age.values[ok], W[:, ok])))))
    hk = ham.meta[ham.keep]
    yk = ham.y_mel[ham.keep]
    Wk = C.iid_weights(len(yk))
    rows.append(dict(cohort="HAM10000", predictor="source (not the MoleMax series)", n=len(yk), n_melanoma=int(yk.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(yk, (hk["dataset"] != "vidir_molemax").values.astype(float), Wk)))))
    rate = hk.assign(y=yk).groupby("dataset")["y"].transform("mean").values      # in-sample melanoma share of each series
    rows.append(dict(cohort="HAM10000", predictor="source (four series, in-sample melanoma share)", n=len(yk), n_melanoma=int(yk.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(yk, rate, Wk)))))
    rows.append(dict(cohort="HAM10000", predictor="verified by histopathology", n=len(yk), n_melanoma=int(yk.sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(yk, (hk["dx_type"] == "histo").values.astype(float), Wk)))))
    ha = pd.to_numeric(hk["age"], errors="coerce")
    okh = ha.notna().values
    rows.append(dict(cohort="HAM10000", predictor="age", n=int(okh.sum()), n_melanoma=int(yk[okh].sum()),
                     **dict(zip(("auc", "auc_boot"), auc_of(yk[okh], ha.values[okh], Wk[:, okh])))))
    for r in rows:
        s = C.summarise(r["auc"], r.pop("auc_boot"))
        r["auc_lo"], r["auc_hi"] = s["lo"], s["hi"]
    pd.DataFrame(rows).to_csv(C.TABLES / "baseline_predictors.csv", index=False)

    # ------------------------------------------------------------------ verification by diagnosis
    rows = []
    vt = meta["diagnosis_confirm_type"].fillna("not recorded")
    for cls, mm in (("melanoma", y == 1), ("benign", y == 0)):
        for v, n in vt[mm].value_counts().items():
            rows.append(dict(cohort="development", diagnosis=cls, verification=v, n=int(n), pct=100 * n / mm.sum()))
    for cls, mm in (("melanoma", yk == 1), ("benign", yk == 0)):
        for v, n in hk.loc[mm, "dx_type"].value_counts().items():
            rows.append(dict(cohort="HAM10000", diagnosis=cls, verification=v, n=int(n), pct=100 * n / mm.sum()))
    ph2dx = pd.read_csv(C.DATA / "external_annotations" / "ph2_diagnosis.csv").set_index("image").loc[list(ph2.ids)]
    histo_col = [c for c in ph2dx.columns if "histo" in c.lower()]
    for cls, mm in (("melanoma", ph2.y == 1), ("naevus", ph2.y == 0)):
        if histo_col:
            has = ph2dx[histo_col[0]].notna() & (ph2dx[histo_col[0]].astype(str).str.strip() != "")
            n = int(has.values[mm].sum())
            rows.append(dict(cohort="PH2", diagnosis=cls, verification="histopathology", n=n, pct=100 * n / mm.sum()))
            rows.append(dict(cohort="PH2", diagnosis=cls, verification="clinical diagnosis only", n=int(mm.sum()) - n,
                             pct=100 * (mm.sum() - n) / mm.sum()))
    pd.DataFrame(rows).to_csv(C.TABLES / "verification_by_diagnosis.csv", index=False)

    # ------------------------------------------------------------------ development case mix
    rows = []
    age = pd.to_numeric(meta["age_approx"], errors="coerce")
    for cls, mm in (("melanoma", y == 1), ("benign", y == 0)):
        for col in ("diagnosis_3",):
            for v, n in meta.loc[mm, col].fillna("not recorded").value_counts().items():
                rows.append(dict(item="diagnosis", diagnosis=cls, level=v, n=int(n), pct=100 * n / mm.sum()))
        atyp = meta.loc[mm, "diagnosis_4"].fillna("").str.startswith("Nevus, Atypical")
        rows.append(dict(item="atypical naevus (diagnosis level 4)", diagnosis=cls, level="yes", n=int(atyp.sum()),
                         pct=100 * atyp.mean()))
        for lab, sel in (("15 or under", age <= 15), ("not recorded", age.isna())):
            n = int(sel[mm].sum())
            rows.append(dict(item="age", diagnosis=cls, level=lab, n=n, pct=100 * n / mm.sum()))
        for v, n in meta.loc[mm, "dermoscopic_type"].fillna("not recorded").value_counts().items():
            rows.append(dict(item="dermoscopy type", diagnosis=cls, level=v, n=int(n), pct=100 * n / mm.sum()))
        for v, n in meta.loc[mm, "anatom_site"].fillna("not recorded").value_counts().items():
            rows.append(dict(item="anatomical site", diagnosis=cls, level=v, n=int(n), pct=100 * n / mm.sum()))
        n = int(meta.loc[mm, "patient_id"].notna().sum())
        rows.append(dict(item="patient identifier recorded", diagnosis=cls, level="yes", n=n, pct=100 * n / mm.sum()))
    fmt = (meta["pixels_x"].astype("Int64").astype(str) + " x " + meta["pixels_y"].astype("Int64").astype(str))
    other = meta["source"] != "BCN"
    rows.append(dict(item="original image formats", diagnosis="earlier challenges", level="distinct formats",
                     n=int(fmt[other].nunique()), pct=np.nan))
    rows.append(dict(item="patients", diagnosis="all", level="distinct patient identifiers",
                     n=int(meta["patient_id"].nunique()), pct=np.nan))
    pd.DataFrame(rows).to_csv(C.TABLES / "development_case_mix.csv", index=False)

    rows = []                                       # how benign images with and without each artefact were verified
    histo_b = (meta["diagnosis_confirm_type"] == "histopathology").values
    for j, art in enumerate(ART):
        for tag, mm in (("with", (y == 0) & (Z[:, j] == 1)), ("without", (y == 0) & (Z[:, j] == 0))):
            rows.append(dict(artefact=art, benign_images=tag, n=int(mm.sum()),
                             pct_histopathology=100 * histo_b[mm].mean() if mm.sum() else np.nan))
    pd.DataFrame(rows).to_csv(C.TABLES / "verification_by_artefact.csv", index=False)

    # ------------------------------------------------------------------ images without DermArtifactDB labels
    ann = pd.read_csv(C.ANNOTATIONS / "annotations_ISIC2019.csv")
    un = src.loc[~src.index.isin(ann["image"])].copy()
    un["in_ham10000"] = un.index.isin(ham.meta["image_id"]) | un.index.isin(
        pd.read_csv(C.DATA / "ham10000" / "HAM10000_metadata.tab", sep=None, engine="python")["image_id"])
    un["source"] = np.where(un["attribution"] == "Hospital Clínic de Barcelona", "Barcelona",
                            np.where(un["in_ham10000"], "HAM10000", "earlier challenges"))
    rows = [dict(diagnosis_3=k[0], source=k[1], n=int(v)) for k, v in un.groupby(["diagnosis_3", "source"]).size().items()]
    pd.DataFrame(rows).to_csv(C.TABLES / "unannotated_images.csv", index=False)

    # ------------------------------------------------------------------ centre-crop coverage and enlargement
    def sizes(paths):
        out = []
        for p in paths:
            with Image.open(p) as im:
                out.append(im.size)
        return np.array(out, dtype=float)

    groups = {
        "development: Barcelona": [C.THUMBS_ISIC / f"{i}.jpg" for i in meta.loc[~other, "image"]],
        "development: earlier challenges": [C.THUMBS_ISIC / f"{i}.jpg" for i in meta.loc[other, "image"]],
        "HAM10000 thumbnails": [C.THUMBS_HAM / f"{i}.jpg" for i in ham.meta["image_id"]],
        "HAM10000 as distributed": [C.IMAGES_HAM / f"{i}.jpg" for i in ham.meta["image_id"]],
        "PH2": [C.IMAGES_PH2 / f"{i}.bmp" for i in ph2.ids],
    }
    rows = []
    for gname, paths in groups.items():
        paths = [p for p in paths if p.exists()]
        if not paths:
            continue
        wh = sizes(paths)
        short, long_ = wh.min(axis=1), wh.max(axis=1)
        for key, (resize, crop) in GEOMETRY.items():
            kept = (crop / resize) ** 2 * short / long_
            enlarge = resize / short
            rows.append(dict(images=gname, encoder=key, n=len(paths), median_shorter_side=float(np.median(short)),
                             median_area_kept=float(np.median(kept)), min_area_kept=float(kept.min()),
                             median_enlargement=float(np.median(enlarge)), share_enlarged=float((enlarge > 1).mean())))
    pd.DataFrame(rows).to_csv(C.TABLES / "crop_coverage.csv", index=False)

    # ------------------------------------------------------------------ odds ratios by sub-collection
    sub = np.where(~other, "Barcelona", "other format")
    counts = fmt[other].value_counts()
    big = set(counts[counts >= 50].index)
    sub = np.where(other & fmt.isin(big).values, "earlier challenges " + fmt.values, sub)
    sub = np.where(other & ~fmt.isin(big).values, "earlier challenges, other formats", sub)
    two = np.where(~other, "Barcelona", "earlier challenges")
    one = np.ones((1, len(y)), dtype=np.int16)
    rows = []
    for j, art in enumerate(ART):
        z = Z[:, j]
        r = dict(artefact=art, n_strata=int(len(np.unique(sub))))
        if z[y == 1].sum() >= 5:
            for tag, strata in (("crude", np.zeros(len(y))), ("two_sources", two), ("subcollection", sub)):
                stat(r, f"or_{tag}", mantel_haenszel(z, y, strata, one)[0], mantel_haenszel(z, y, strata, W))
            mo = other.values
            stat(r, "or_within_earlier_subcollections", mantel_haenszel(z[mo], y[mo], sub[mo], one[:, mo])[0],
                 mantel_haenszel(z[mo], y[mo], sub[mo], W[:, mo]))
        rows.append(r)
    pd.DataFrame(rows).to_csv(C.TABLES / "subcollection_odds_ratios.csv", index=False)
    comp = []
    for s_ in np.unique(sub):
        ms = sub == s_
        r = dict(subcollection=s_, n=int(ms.sum()), pct_melanoma=100 * y[ms].mean(),
                 pct_histopathology=100 * (meta.loc[ms, "diagnosis_confirm_type"] == "histopathology").mean(),
                 median_age=float(age[ms].median()))
        for j, art in enumerate(ART):
            r[f"pct_{art}"] = 100 * Z[ms, j].mean()
        comp.append(r)
    pd.DataFrame(comp).to_csv(C.TABLES / "subcollection_composition.csv", index=False)
    # ------------------------------------------------------------------ diagnoses of the near-duplicate links
    links = pd.read_csv(C.DATA / "isic2019" / "near_duplicate_links.csv")
    full = isic.meta.set_index("image")
    rows = []
    for r in links.itertuples():
        a, b = full.loc[r.image_a], full.loc[r.image_b]
        rows.append(dict(image_a=r.image_a, image_b=r.image_b, identical_pixels=bool(r.identical_pixels),
                         class_a=a["benign_malignant"], class_b=b["benign_malignant"], diagnosis_a=a["diagnosis_3"], diagnosis_b=b["diagnosis_3"],
                         same_class=a["benign_malignant"] == b["benign_malignant"], same_diagnosis=a["diagnosis_3"] == b["diagnosis_3"]))
    pd.DataFrame(rows).to_csv(C.TABLES / "near_duplicate_diagnoses.csv", index=False)

    # ------------------------------------------------------------------ label lineage and label error by diagnosis
    from sklearn.metrics import cohen_kappa_score
    inferred = pd.read_csv(C.DATA / "external_annotations" / "isic_inferred_wocarcinoma.csv", index_col=0)
    rows = [dict(item="image set", artefact="all", n_dermartifactdb=len(ann), n_inferred=len(inferred),
                 n_common=int(len(set(ann["image"]) & set(inferred["image"]))))]
    both = ann.merge(inferred, on="image", suffixes=("", "_inferred"))
    both["source"] = np.where(src.loc[both["image"], "attribution"].values == "Hospital Clínic de Barcelona", "Barcelona",
                              np.where(both["image"].isin(ham.meta["image_id"]) | both["image"].isin(
                                  pd.read_csv(C.DATA / "ham10000" / "HAM10000_metadata.tab", sep=None, engine="python")["image_id"]),
                                  "HAM10000", "earlier challenges"))
    for art in ART:
        for sname in ("all", "Barcelona", "earlier challenges", "HAM10000"):
            mm = np.ones(len(both), bool) if sname == "all" else (both["source"] == sname).values
            a_, b_ = both.loc[mm, art].astype(int), (both.loc[mm, art + "_inferred"] >= 0.5).astype(int)
            rows.append(dict(item="agreement with inferred labels (probability 0.5)", artefact=art, source=sname, n=int(mm.sum()),
                             agreement=float((a_ == b_).mean()), kappa=float(cohen_kappa_score(a_, b_)) if a_.nunique() > 1 else np.nan,
                             pct_dermartifactdb=100 * a_.mean(), pct_inferred=100 * b_.mean()))
    pd.DataFrame(rows).to_csv(C.TABLES / "label_lineage.csv", index=False)

    manual = C.load_manual_annotations().set_index("image")
    mi = meta["image"].isin(manual.index).values
    rows = []
    for j, art in enumerate(ART):
        man = manual.loc[meta.loc[mi, "image"], art].values.astype(int)
        db = Z[mi, j]
        for cls, mm in (("melanoma", y[mi] == 1), ("benign", y[mi] == 0)):
            pos, neg = man[mm] == 1, man[mm] == 0
            rows.append(dict(artefact=art, diagnosis=cls, n=int(mm.sum()), manual_positive=int(pos.sum()),
                             missed=int((db[mm][pos] == 0).sum()), false_positive=int((db[mm][neg] == 1).sum()),
                             pct_missed=100 * (db[mm][pos] == 0).mean() if pos.sum() else np.nan,
                             pct_false_positive=100 * (db[mm][neg] == 1).mean() if neg.sum() else np.nan))
    pd.DataFrame(rows).to_csv(C.TABLES / "label_error_by_diagnosis.csv", index=False)
    print("cohort detail written")


if __name__ == "__main__":
    main()
