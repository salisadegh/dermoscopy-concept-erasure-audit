"""Fetch per-image source, acquisition and clinical metadata for the ISIC 2019 training collection
from the ISIC Archive API (attribution, licence, image size, dermoscopy type, anatomical site,
diagnosis levels 1 to 5, how the diagnosis was confirmed, lesion and patient identifiers).  Used to
describe the development cohort and the images without artefact labels."""
import time

import pandas as pd
import requests

import common as C

URL = "https://api.isic-archive.com/api/v2/images/search/?collections=65&limit=500"   # 65 = Challenge 2019: Training
OUT = C.DATA / "isic2019" / "isic2019_source_metadata.csv"


def main():
    rows, url, page = [], URL, 0
    while url:
        for attempt in range(5):
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                break
            except Exception as exc:                                  # transient network errors
                print("retry", attempt, exc, flush=True)
                time.sleep(3)
        data = resp.json()
        for item in data["results"]:
            clin = item.get("metadata", {}).get("clinical", {})
            acq = item.get("metadata", {}).get("acquisition", {})
            row = dict(
                image=item["isic_id"], attribution=item.get("attribution"), licence=item.get("copyright_license"),
                pixels_x=acq.get("pixels_x"), pixels_y=acq.get("pixels_y"), image_type=acq.get("image_type"),
                dermoscopic_type=acq.get("dermoscopic_type"), image_manipulation=acq.get("image_manipulation"),
                anatom_site=clin.get("anatom_site_1"), diagnosis_confirm_type=clin.get("diagnosis_confirm_type"),
                concomitant_biopsy=clin.get("concomitant_biopsy"), age_approx=clin.get("age_approx"),
                sex=clin.get("sex"), lesion_id=clin.get("lesion_id"), patient_id=clin.get("patient_id"),
            )
            for level in range(1, 6):
                row[f"diagnosis_{level}"] = clin.get(f"diagnosis_{level}")
            rows.append(row)
        page += 1
        url = data.get("next")
        if page % 10 == 0:
            print(page, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("saved", OUT, len(rows))


if __name__ == "__main__":
    main()
