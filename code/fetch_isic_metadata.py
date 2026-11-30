#!/usr/bin/env python3
"""Fetch ISIC-2019 image metadata (diagnosis etc.) via the ISIC Archive API,
restricted to the image IDs present in DermArtifactDB's ISIC-2019 annotation
file, and merge with the artifact labels."""
import json
import time
import pandas as pd
import requests

ANNOT_CSV = "../data/dermartifactdb/DermArtifactDB/annotations/annotations_ISIC2019.csv"
OUT_CSV = "../data/isic2019/isic2019_merged_metadata.csv"
COLLECTION_ID = 65  # "Challenge 2019: Training"
BASE = "https://api.isic-archive.com/api/v2/images/search/"

def main():
    artifacts = pd.read_csv(ANNOT_CSV)
    wanted_ids = set(artifacts["image"])
    print(f"Artifact-labeled images: {len(wanted_ids)}")

    records = []
    url = f"{BASE}?collections={COLLECTION_ID}&limit=500"
    page = 0
    while url:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                break
            except Exception as e:
                print("retry", attempt, e)
                time.sleep(2)
        d = r.json()
        for item in d["results"]:
            isic_id = item["isic_id"]
            if isic_id not in wanted_ids:
                continue
            clin = item.get("metadata", {}).get("clinical", {})
            acq = item.get("metadata", {}).get("acquisition", {})
            records.append({
                "image": isic_id,
                "diagnosis_1": clin.get("diagnosis_1"),
                "diagnosis_2": clin.get("diagnosis_2"),
                "diagnosis_3": clin.get("diagnosis_3"),
                "benign_malignant": clin.get("benign_malignant", clin.get("diagnosis_1")),
                "melanocytic": clin.get("melanocytic"),
                "age_approx": clin.get("age_approx"),
                "sex": clin.get("sex"),
                "thumbnail_url": item["files"].get("thumbnail_256", {}).get("url"),
                "full_url": item["files"].get("full", {}).get("url"),
            })
        page += 1
        if page % 10 == 0:
            print(f"page {page}, matched so far: {len(records)}")
        url = d.get("next")

    meta_df = pd.DataFrame(records)
    print(f"Total matched metadata records: {len(meta_df)}")
    merged = artifacts.merge(meta_df, on="image", how="inner")
    merged.to_csv(OUT_CSV, index=False)
    print(f"Saved merged file: {OUT_CSV} ({len(merged)} rows)")
    print(merged["diagnosis_1"].value_counts())

if __name__ == "__main__":
    main()
