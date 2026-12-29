"""Stage 0. Build the metadata tables of the three cohorts from the public sources.

    python 00_build_cohorts.py

Inputs (see data/README.md for where to obtain them)
  data/dermartifactdb/annotations_ISIC2019.csv, annotations_PH2.csv     DermArtifactDB (data record)
  data/ham10000/HAM10000_metadata.tab                                     HAM10000 (Harvard Dataverse)
  data/ph2/PH2_dataset.txt                                                PH2 annotation file
  data/external_annotations/isic_bias.csv                                 manual artefact annotations (Bissoto et al.)
  data/external_annotations/isic_inferred_wocarcinoma.csv                 inferred artefact labels (Bissoto et al.; read by 12)
  ISIC Archive API (collection "Challenge 2019: Training")                diagnoses, lesion identifiers, source

Outputs
  data/isic2019/isic2019_source_metadata.csv  archive metadata of all ISIC 2019 training images
  data/isic2019/development_metadata.csv      annotated ISIC 2019 images that are not part of HAM10000
  data/ham10000/ham10000_one_per_lesion.csv   one image per HAM10000 lesion
  data/ph2/ph2_metadata.csv                   PH2 diagnoses and artefact labels
  data/external_annotations/manual_artefact_annotations_isic2018_task1_2.csv

The order of rows in each output defines the order of the embedding arrays.
"""
import re
import time

import pandas as pd
import requests

import common as C

API = "https://api.isic-archive.com/api/v2/images/search/?collections=65&limit=500"      # 65 = Challenge 2019: Training
ART = C.ARTIFACTS


def fetch_isic2019():
    rows, url = [], API
    while url:
        for attempt in range(5):
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                break
            except Exception as exc:                                  # transient network errors
                print("retry", attempt, exc, flush=True)
                time.sleep(3)
        else:
            raise SystemExit("the ISIC Archive could not be reached")
        data = resp.json()
        for item in data["results"]:
            clin = item.get("metadata", {}).get("clinical", {})
            acq = item.get("metadata", {}).get("acquisition", {})
            rows.append(dict(
                image=item["isic_id"], diagnosis_1=clin.get("diagnosis_1"), diagnosis_2=clin.get("diagnosis_2"),
                diagnosis_3=clin.get("diagnosis_3"), diagnosis_4=clin.get("diagnosis_4"), diagnosis_5=clin.get("diagnosis_5"),
                age_approx=clin.get("age_approx"), sex=clin.get("sex"), anatom_site=clin.get("anatom_site_1"),
                lesion_id=clin.get("lesion_id"), patient_id=clin.get("patient_id"),
                diagnosis_confirm_type=clin.get("diagnosis_confirm_type"), attribution=item.get("attribution"),
                licence=item.get("copyright_license"), pixels_x=acq.get("pixels_x"), pixels_y=acq.get("pixels_y"),
                dermoscopic_type=acq.get("dermoscopic_type"),
            ))
        url = data.get("next")
    return pd.DataFrame(rows)


def main():
    ham = pd.read_csv(C.DATA / "ham10000" / "HAM10000_metadata.tab", sep="\t", quotechar='"')

    # ---- development cohort: annotated ISIC 2019 images that are not HAM10000 images
    ann = pd.read_csv(C.DATA / "dermartifactdb" / "annotations_ISIC2019.csv")
    ann = ann[~ann["image"].isin(set(ham["image_id"]))].reset_index(drop=True)
    api = fetch_isic2019().drop_duplicates("image").set_index("image")
    (C.DATA / "isic2019").mkdir(parents=True, exist_ok=True)
    api.reset_index().to_csv(C.DATA / "isic2019" / "isic2019_source_metadata.csv", index=False)   # all 25,331 images
    missing = [i for i in ann["image"] if i not in api.index]
    if missing:
        raise SystemExit(f"{len(missing)} annotated images are not in the ISIC 2019 training collection")
    dev = pd.concat([ann, api.loc[ann["image"]].reset_index(drop=True)], axis=1)
    dev["benign_malignant"] = dev["diagnosis_1"]                      # Benign, Malignant or Indeterminate
    dev["source"] = dev["attribution"].eq("Hospital Clínic de Barcelona").map({True: "BCN", False: "Other"})
    (C.DATA / "isic2019").mkdir(parents=True, exist_ok=True)
    dev.to_csv(C.DATA / "isic2019" / "development_metadata.csv", index=False)
    print("development cohort:", len(dev), dev["benign_malignant"].value_counts().to_dict())

    # ---- HAM10000: one image per lesion (the first by image identifier)
    ham = ham.sort_values("image_id").drop_duplicates("lesion_id", keep="first").reset_index(drop=True)
    ham["malignant"] = ham["dx"].isin(["mel", "bcc", "akiec"]).astype(int)
    ham.to_csv(C.DATA / "ham10000" / "ham10000_one_per_lesion.csv", index=False)
    print("HAM10000:", len(ham), ham["dx"].value_counts().to_dict())

    # ---- PH2: diagnoses from the annotation file of the database, artefact labels from DermArtifactDB
    rows = []
    for line in open(C.DATA / "ph2" / "PH2_dataset.txt", encoding="utf-8", errors="replace"):
        m = re.match(r"\|\|\s*(IMD\d+)\s*\|\|([^|]*)\|\|\s*(\d)\s*\|\|", line)
        if m:
            rows.append((m.group(1), {0: "common naevus", 1: "atypical naevus", 2: "melanoma"}[int(m.group(3))]))
    ph2 = pd.DataFrame(rows, columns=["image", "diagnosis"])
    assert ph2["diagnosis"].value_counts().to_dict() == {"common naevus": 80, "atypical naevus": 80, "melanoma": 40}
    ph2 = ph2.merge(pd.read_csv(C.DATA / "dermartifactdb" / "annotations_PH2.csv"), on="image", how="left").sort_values("image")
    assert ph2[ART].notna().all().all()
    (C.DATA / "ph2").mkdir(parents=True, exist_ok=True)
    ph2.to_csv(C.DATA / "ph2" / "ph2_metadata.csv", index=False)
    print("PH2:", len(ph2), ph2["diagnosis"].value_counts().to_dict())

    # ---- manual artefact annotations of the ISIC 2018 task 1-2 images
    man = pd.read_csv(C.DATA / "external_annotations" / "isic_bias.csv", sep=";", index_col=0)
    man["image"] = man["image"].str.replace(".png", "", regex=False)
    man[["image"] + ART].to_csv(C.DATA / "external_annotations" / "manual_artefact_annotations_isic2018_task1_2.csv", index=False)
    print("manual annotations:", len(man), "| in the development cohort:", int(man["image"].isin(set(dev["image"])).sum()))


if __name__ == "__main__":
    main()
