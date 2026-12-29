"""Lists of the images, lesion clusters and fold assignments behind every analysis.

    python 26_lists.py

Writes results/lists/development_images.csv (ISIC image identifier, diagnosis, source, lesion cluster,
fold of the main analysis) and results/lists/ham10000_lesions.csv (HAM10000 image and lesion
identifiers, diagnosis, series, whether the lesion carries artefact labels), and
results/tables/ham_artefact_free.csv (labelled HAM10000 lesions free of all seven artefacts).
"""
import numpy as np
import pandas as pd

import common as C


def m_benign_levels(m, y):
    b = m.loc[y == 0, ["diagnosis_2", "diagnosis_3"]].fillna("not recorded")
    return b.groupby(["diagnosis_2", "diagnosis_3"]).size()


def main():
    out = C.ROOT / "results" / "lists"
    out.mkdir(parents=True, exist_ok=True)
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(C.diag_folds(y, g)):
        fold[te] = k
    m = isic.meta_d
    pd.DataFrame(dict(image=m["image"], melanoma=y, source=np.where(m["source"] == "BCN", "Barcelona", "earlier challenges"),
                      cluster=g, fold=fold)).to_csv(out / "development_images.csv", index=False)
    ham = C.load_ham()
    keep = ham.keep
    folds = {}
    for subset, extra in (("fold_labelled", np.ones(len(ham.y_mel), bool)), ("fold_outside_molemax", ham.source != "vidir_molemax")):
        mh = ham.keep & ham.has_labels & extra                     # as in 21_ham_internal.py
        f = np.full(len(ham.y_mel), -1)
        idx = np.flatnonzero(mh)
        for k, (_, te) in enumerate(C.diag_folds(ham.y_mel[mh], np.arange(mh.sum()))):
            f[idx[te]] = k
        folds[subset] = f[keep]
    pd.DataFrame(dict(image=ham.meta["image_id"][keep], lesion=ham.meta["lesion_id"][keep], melanoma=ham.y_mel[keep],
                      series=ham.source[keep], artefact_labels=ham.has_labels[keep].astype(int), **folds)) \
        .to_csv(out / "ham10000_lesions.csv", index=False)
    # cohort facts for Table 2 (benign diagnoses at the archive's second level; HAM10000 ages and sites)
    rows = []
    for (d2, d3), n in m_benign_levels(m, y).items():
        rows.append(dict(item="development benign diagnosis", level_2=d2, level_3=d3, n=int(n)))
    hm = ham.meta[keep]
    age = pd.to_numeric(hm["age"], errors="coerce")
    rows.append(dict(item="HAM10000 recorded age 15 or less", n=int((age <= 15).sum()), n_melanoma=int(((age <= 15) & (ham.y_mel[keep] == 1)).sum())))
    site_map = {"back": "Trunk", "trunk": "Trunk", "abdomen": "Trunk", "chest": "Trunk", "face": "Head and neck", "neck": "Head and neck",
                "scalp": "Head and neck", "ear": "Head and neck", "upper extremity": "Upper extremity", "hand": "Upper extremity",
                "lower extremity": "Lower extremity", "foot": "Lower extremity", "genital": "Other", "acral": "Other"}
    site = hm["localization"].map(site_map).fillna("Not recorded")
    for v, n in site.value_counts().items():
        rows.append(dict(item="HAM10000 site", level_2=v, n=int(n), n_melanoma=int(((site == v).values & (ham.y_mel[keep] == 1)).sum())))
    dsite = m["anatom_site"].fillna("Not recorded").replace({"Anogenital region": "Other"})
    for v, n in dsite.value_counts().items():
        rows.append(dict(item="development site", level_2=v, n=int(n), n_melanoma=int(((dsite == v).values & (y == 1)).sum())))
    full = isic.meta
    ham_ids = set(ham.meta["image_id"])
    ind = full[(~isic.diag) & ~full["image"].isin(ham_ids) & (full["benign_malignant"] == "Indeterminate")]
    for v, n in ind["diagnosis_3"].fillna("not recorded").value_counts().items():
        rows.append(dict(item="development indeterminate", level_2=v, n=int(n)))
    pd.DataFrame(rows).to_csv(C.TABLES / "cohort_facts.csv", index=False)
    lab = keep & ham.has_labels
    free = lab & (ham.Z.sum(axis=1) == 0)
    pd.DataFrame([dict(n_labelled=int(lab.sum()), n_free=int(free.sum()))]).to_csv(C.TABLES / "ham_artefact_free.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
