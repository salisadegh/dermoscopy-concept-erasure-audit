"""Stage 0 (alternative). HAM10000 one-per-lesion table from the released lesion list and the ISIC
Archive metadata, for use when the Harvard Dataverse release cannot be reached.

    python 00f_ham_list_from_archive.py

00_build_cohorts.py derives data/ham10000/ham10000_one_per_lesion.csv from the Dataverse metadata
(HAM10000_metadata.tab).  This script writes the same file for the 6,915 lesions analysed (melanoma
or benign; one image per lesion, the first by image identifier) from results/lists/ham10000_lesions.csv
and the archive metadata written by 00_build_cohorts.py (isic2019_source_metadata.csv), in which
every HAM10000 image of ISIC 2019 is recorded with its diagnosis, verification, age, sex and site.
Basal cell carcinomas and actinic keratoses are not in the released list, so every row is kept
(column dx is "mel" or "benign"); the analyses use only the kept rows.
"""
import numpy as np
import pandas as pd

import common as C


def main():
    rel = pd.read_csv(C.ROOT / "results" / "lists" / "ham10000_lesions.csv")
    src = pd.read_csv(C.DATA / "isic2019" / "isic2019_source_metadata.csv").drop_duplicates("image").set_index("image").reindex(rel["image"])
    if src["diagnosis_1"].isna().any():
        raise SystemExit(f"{int(src['diagnosis_1'].isna().sum())} HAM10000 images are missing from the archive metadata")
    assert ((src["diagnosis_1"] == "Malignant").values == (rel["melanoma"] == 1).values).all()
    ham = pd.DataFrame(dict(
        image_id=rel["image"].values, lesion_id=rel["lesion"].values,
        dx=np.where(rel["melanoma"].values == 1, "mel", "benign"),
        dx_type=np.where(src["diagnosis_confirm_type"].fillna("").str.lower().str.contains("histopath").values, "histo", "other"),
        age=src["age_approx"].values, sex=src["sex"].values, localization=src["anatom_site"].values,
        dataset=rel["series"].values, malignant=rel["melanoma"].values)).sort_values("image_id").reset_index(drop=True)
    (C.DATA / "ham10000").mkdir(parents=True, exist_ok=True)
    ham.to_csv(C.DATA / "ham10000" / "ham10000_one_per_lesion.csv", index=False)
    print("HAM10000:", len(ham), "lesions,", int(ham["malignant"].sum()), "melanomas")


if __name__ == "__main__":
    main()
