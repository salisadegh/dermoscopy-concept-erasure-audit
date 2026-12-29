"""Cohort description and label-level analyses that do not involve any image encoder.

    python 05_cohort.py

Outputs (results/tables):
  cohort_flow.json                 counts for the cohort flow diagram
  cohort_characteristics.csv       age, sex, site, diagnosis, source for each cohort
  artefact_prevalence.csv          prevalence of each artefact overall, by diagnosis and by source,
                                   with crude and source-stratified odds ratios for melanoma
  artefact_only_models.csv         AUROC for melanoma of models that see only artefact labels / source
  artefact_cooccurrence.csv        phi coefficients between artefact labels
"""
import json

import numpy as np
import pandas as pd

import common as C

ART = C.ARTIFACTS


def odds_ratio(z, y, w=None):
    """Odds ratio for melanoma comparing artefact present with absent (0.5 added to every cell)."""
    w = np.ones(len(z)) if w is None else w
    a = (w * ((z == 1) & (y == 1))).sum() + 0.5
    b = (w * ((z == 1) & (y == 0))).sum() + 0.5
    c = (w * ((z == 0) & (y == 1))).sum() + 0.5
    d = (w * ((z == 0) & (y == 0))).sum() + 0.5
    return (a * d) / (b * c)


def mantel_haenszel(z, y, s, w=None):
    w = np.ones(len(z)) if w is None else w
    num = den = 0.0
    for lev in np.unique(s):
        m = s == lev
        n = w[m].sum()
        a = (w[m] * ((z[m] == 1) & (y[m] == 1))).sum()
        b = (w[m] * ((z[m] == 1) & (y[m] == 0))).sum()
        c = (w[m] * ((z[m] == 0) & (y[m] == 1))).sum()
        d = (w[m] * ((z[m] == 0) & (y[m] == 0))).sum()
        num += a * d / n
        den += b * c / n
    return num / den if den > 0 else np.nan


def main():
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    meta, md = isic.meta, isic.meta_d
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    W = C.cluster_weights(g)
    Wf = W.astype(np.float64)

    # ------------------------------------------------------------------ flow
    ann = pd.read_csv(C.DATA / "dermartifactdb" / "annotations_ISIC2019.csv")
    ham_all = pd.read_csv(C.DATA / "ham10000" / "HAM10000_metadata.tab", sep="\t", quotechar='"')
    in_ham = ann["image"].isin(set(ham_all["image_id"]))
    lesion_sizes = pd.Series(g).value_counts()
    flow = dict(
        isic2019_training_images=25331,
        dermartifactdb_isic2019_images=int(len(ann)),
        removed_ham10000_origin=int(in_ham.sum()),
        development_annotated=int(len(meta)),
        development_indeterminate=int((~isic.diag).sum()),
        development_diagnosis=int(isic.diag.sum()),
        development_melanoma=int(y.sum()),
        development_benign=int((1 - y).sum()),
        development_lesion_clusters_all=int(len(np.unique(isic.groups_full))),
        development_lesion_clusters_identifier_only=int(len(np.unique(isic.groups_identifier_only[isic.diag]))),
        near_duplicate_links=int(isic.n_links),
        development_lesion_clusters=int(len(np.unique(g))),
        development_lesion_id_known=int(md["lesion_id"].notna().sum()),
        development_images_in_multi_image_lesions=int(lesion_sizes[lesion_sizes > 1].sum()),
        development_multi_image_lesions=int((lesion_sizes > 1).sum()),
        development_max_images_per_lesion=int(lesion_sizes.max()),
        development_artefact_free=int((Z.sum(axis=1) == 0).sum()),
        development_artefact_free_melanoma=int(y[Z.sum(axis=1) == 0].sum()),
        development_distinct_artefact_profiles=int(len({tuple(r) for r in Z})),
        development_source_bcn=int((md["source"] == "BCN").sum()),
        development_source_other=int((md["source"] == "Other").sum()),
        ham10000_images=int(len(ham_all)),
        ham10000_lesions=int(ham_all["lesion_id"].nunique()),
        ham10000_one_per_lesion=int(len(ham.meta)),
        ham10000_excluded_bcc=int((ham.meta["dx"] == "bcc").sum()),
        ham10000_excluded_akiec=int((ham.meta["dx"] == "akiec").sum()),
        ham10000_evaluated=int(ham.keep.sum()),
        ham10000_melanoma=int(ham.y_mel[ham.keep].sum()),
        ham10000_benign=int(ham.keep.sum() - ham.y_mel[ham.keep].sum()),
        ph2_images=int(len(ph2.ids)),
    )
    diag3 = md["diagnosis_3"].fillna("Not specified").value_counts()
    flow["development_diagnosis_3"] = {k: int(v) for k, v in diag3.items()}
    flow["development_benign_subtypes"] = {k: int(v) for k, v in md.loc[y == 0, "diagnosis_3"].fillna("Not specified").value_counts().items()}
    flow["development_melanoma_subtypes"] = {k: int(v) for k, v in md.loc[y == 1, "diagnosis_3"].fillna("Not specified").value_counts().items()}
    flow["development_diagnosis_confirmation"] = {str(k): int(v) for k, v in md["diagnosis_confirm_type"].fillna("Not recorded").value_counts().items()}
    flow["ham10000_dx"] = {k: int(v) for k, v in ham.meta.loc[ham.keep, "dx"].value_counts().items()}
    flow["ham10000_sources"] = {k: int(v) for k, v in ham.meta.loc[ham.keep, "dataset"].value_counts().items()}
    flow["ham10000_dx_type"] = {k: int(v) for k, v in ham.meta.loc[ham.keep, "dx_type"].value_counts().items()}
    flow["ph2_artefact_positives"] = {a: int(ph2.Z[:, j].sum()) for j, a in enumerate(ART)}
    json.dump(flow, open(C.TABLES / "cohort_flow.json", "w"), indent=1)

    # ------------------------------------------------------------------ characteristics
    rows = []

    def describe(label, df, age_col, sex_col, site_col, yy):
        for grp, m in (("All", np.ones(len(df), bool)), ("Melanoma", yy == 1), ("Benign", yy == 0)):
            sub = df[m]
            age = pd.to_numeric(sub[age_col], errors="coerce")
            sex = sub[sex_col].astype(str).str.lower()
            r = dict(cohort=label, group=grp, n=int(m.sum()),
                     age_median=float(age.median()), age_q1=float(age.quantile(0.25)), age_q3=float(age.quantile(0.75)),
                     age_missing=int(age.isna().sum()),
                     female=int((sex == "female").sum()), male=int((sex == "male").sum()),
                     sex_missing=int((~sex.isin(["female", "male"])).sum()))
            site = sub[site_col].fillna("Not recorded").astype(str).str.lower()
            for k, v in site.value_counts().items():
                r[f"site::{k}"] = int(v)
            rows.append(r)

    describe("Development (ISIC 2019 subset)", md, "age_approx", "sex", "anatom_site", y)
    hk = ham.meta[ham.keep].reset_index(drop=True)
    describe("External (HAM10000)", hk, "age", "sex", "localization", ham.y_mel[ham.keep])
    pd.DataFrame(rows).to_csv(C.TABLES / "cohort_characteristics.csv", index=False)

    # ------------------------------------------------------------------ artefact prevalence and association with melanoma
    src = md["source"].values
    rows = []
    for j, a in enumerate(ART):
        z = Z[:, j]
        r = dict(artefact=a, n_all=int(isic.Z[:, j].sum()), pct_all=100 * isic.Z[:, j].mean(),
                 n=int(z.sum()), pct=100 * z.mean(),
                 n_melanoma=int(z[y == 1].sum()), pct_melanoma=100 * z[y == 1].mean(),
                 n_benign=int(z[y == 0].sum()), pct_benign=100 * z[y == 0].mean())
        for s in ("BCN", "Other"):
            m = src == s
            r[f"n_{s}"], r[f"pct_{s}"] = int(z[m].sum()), 100 * z[m].mean()
            r[f"pct_melanoma_{s}"], r[f"pct_benign_{s}"] = 100 * z[m & (y == 1)].mean(), 100 * z[m & (y == 0)].mean()
        boot = np.array([odds_ratio(z, y, w) for w in Wf])
        r["or"], (r["or_lo"], r["or_hi"]) = odds_ratio(z, y), np.percentile(boot, [2.5, 97.5])
        boot = np.array([mantel_haenszel(z, y, src, w) for w in Wf])
        r["or_mh_source"], (r["or_mh_source_lo"], r["or_mh_source_hi"]) = mantel_haenszel(z, y, src), np.nanpercentile(boot, [2.5, 97.5])
        rows.append(r)
    pd.DataFrame(rows).to_csv(C.TABLES / "artefact_prevalence.csv", index=False)

    src_rows = []
    for s in ("BCN", "Other"):
        m = src == s
        src_rows.append(dict(source=s, n=int(m.sum()), n_melanoma=int(y[m].sum()), pct_melanoma=100 * y[m].mean(),
                             n_all=int((meta["source"] == s).sum())))
    pd.DataFrame(src_rows).to_csv(C.TABLES / "source_composition.csv", index=False)

    # ------------------------------------------------------------------ models that see only artefact labels and/or source
    folds = C.diag_folds(y, g)
    is_bcn = (src == "BCN").astype(float)[:, None]
    designs = {
        "Seven artefact labels": Z.astype(float),
        "Source only": is_bcn,
        "Seven artefact labels + source": np.hstack([Z.astype(float), is_bcn]),
        "Artefact profile (one-hot)": pd.get_dummies(pd.Series(["".join(map(str, r)) for r in Z])).values.astype(float),
    }
    rows = []
    for label, X in designs.items():
        oof = np.zeros(len(y))
        for tr, te in folds:
            sc, clf = C.fit_lr(X[tr], y[tr])
            oof[te] = C.predict(sc, clf, X[te])
        r = dict(model=label)
        s = C.summarise(C.wauc(y, oof), C.wauc(y, oof, W))
        r["auc"], r["auc_lo"], r["auc_hi"] = s["est"], s["lo"], s["hi"]
        rows.append(r)
    pd.DataFrame(rows).to_csv(C.TABLES / "artefact_only_models.csv", index=False)

    phi = pd.DataFrame(np.corrcoef(Z.T), index=ART, columns=ART)
    phi.to_csv(C.TABLES / "artefact_cooccurrence.csv")

    # ------------------------------------------------------------------ agreement with manually assigned artefact labels
    manual = C.load_manual_annotations().set_index("image")
    sel = meta["image"].isin(manual.index).values
    Zm = manual.loc[meta["image"][sel], ART].values.astype(int)
    Zdb = isic.Z[sel].astype(int)
    Wm = C.cluster_weights(isic.groups_full[sel]).astype(np.float64)

    def kappa(a, b, w):
        n = w.sum()
        po = (w * (a == b)).sum() / n
        pa, pb = (w * a).sum() / n, (w * b).sum() / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        return (po - pe) / (1 - pe) if pe < 1 else np.nan

    rows = []
    one = np.ones(int(sel.sum()))
    for j, a in enumerate(ART):
        m, dbl = Zm[:, j], Zdb[:, j]
        boot = np.array([kappa(m, dbl, w) for w in Wm])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(dict(artefact=a, n=int(sel.sum()), n_manual=int(m.sum()), n_dermartifactdb=int(dbl.sum()),
                         pct_manual=100 * m.mean(), pct_dermartifactdb=100 * dbl.mean(),
                         agreement=100 * (m == dbl).mean(), kappa=kappa(m, dbl, one), kappa_lo=lo, kappa_hi=hi,
                         positive_agreement=100 * dbl[m == 1].mean(), negative_agreement=100 * (1 - dbl[m == 0].mean())))
    pd.DataFrame(rows).to_csv(C.TABLES / "label_agreement_manual.csv", index=False)
    flow["manual_annotation_overlap"] = int(sel.sum())
    flow["manual_annotation_overlap_by_source"] = {k: int(v) for k, v in meta.loc[sel, "source"].value_counts().items()}
    flow["manual_annotation_overlap_diagnosis"] = int((sel & isic.diag).sum())

    # ------------------------------------------------------------------ labels of linked near-duplicate images
    link_path = C.DATA / "isic2019" / "near_duplicate_links.csv"
    if link_path.exists():
        links = pd.read_csv(link_path)
        pos = {im: i for i, im in enumerate(meta["image"].values)}
        a = np.array([pos[x] for x in links["image_a"]])
        b = np.array([pos[x] for x in links["image_b"]])
        flow["near_duplicate_pairs_same_diagnosis"] = int((meta["benign_malignant"].values[a] == meta["benign_malignant"].values[b]).sum())
        same = links["identical_pixels"].values.astype(bool)
        dx_a, dx_b = meta["benign_malignant"].values[a], meta["benign_malignant"].values[b]
        flow["near_duplicate_pairs_identical"] = int(same.sum())
        flow["near_duplicate_identical_pairs_discordant_diagnosis"] = int((dx_a[same] != dx_b[same]).sum())
        flow["near_duplicate_label_decisions"] = int(len(a) * len(ART))
        flow["near_duplicate_label_decisions_agree"] = int((isic.Z[a] == isic.Z[b]).sum())
        flow["near_duplicate_identical_label_decisions"] = int(same.sum() * len(ART))
        flow["near_duplicate_identical_label_decisions_agree"] = int((isic.Z[a[same]] == isic.Z[b[same]]).sum())
        flow["near_duplicate_by_source"] = {k: int(v) for k, v in links["source"].value_counts().items()}

    # ------------------------------------------------------------------ PH2
    rows = []
    for j, a in enumerate(ART):
        z = ph2.Z[:, j]
        rows.append(dict(artefact=a, n=int(z.sum()), pct=100 * z.mean(),
                         n_melanoma=int(z[ph2.y == 1].sum()), pct_melanoma=100 * z[ph2.y == 1].mean(),
                         n_naevus=int(z[ph2.y == 0].sum()), pct_naevus=100 * z[ph2.y == 0].mean()))
    pd.DataFrame(rows).to_csv(C.TABLES / "artefact_prevalence_ph2.csv", index=False)
    flow["ph2_diagnosis"] = {k: int(v) for k, v in pd.Series(ph2.dx).value_counts().items()}
    flow["ph2_melanoma"] = int(ph2.y.sum())
    flow["ph2_artefact_free"] = int((ph2.Z.sum(axis=1) == 0).sum())
    flow["ph2_distinct_artefact_profiles"] = int(len({tuple(r) for r in ph2.Z}))
    json.dump(flow, open(C.TABLES / "cohort_flow.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in flow.items() if not isinstance(v, dict)}, indent=1))
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
