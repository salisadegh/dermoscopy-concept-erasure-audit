"""Check the lesion identifiers used for grouping against the ISIC Archive lesion endpoint.

A random sample of lesions represented in the development cohort is queried; for each, the set of
cohort images that the archive assigns to the lesion is compared with the set used in this study."""
import time

import numpy as np
import pandas as pd
import requests

import common as C

N_SAMPLE = 400
OUT = C.TABLES / "lesion_id_verification.csv"


def main():
    isic = C.load_isic()
    meta = isic.meta
    cohort = set(meta["image"])
    by_lesion = meta.dropna(subset=["lesion_id"]).groupby("lesion_id")["image"].apply(set)
    rs = np.random.RandomState(C.SEED)
    sample = rs.choice(by_lesion.index.values, size=min(N_SAMPLE, len(by_lesion)), replace=False)
    rows = []
    for i, lid in enumerate(sample):
        ok, n_api = None, None
        for attempt in range(4):
            try:
                resp = requests.get(f"https://api.isic-archive.com/api/v2/lesions/{lid}/", timeout=60)
                if resp.status_code == 200:
                    api_images = {im["isic_id"] for im in resp.json().get("images", [])}
                    ok = (api_images & cohort) == by_lesion[lid]
                    n_api = len(api_images)
                else:
                    ok = False
                break
            except Exception:
                time.sleep(2)
        rows.append(dict(lesion_id=lid, n_images_in_cohort=len(by_lesion[lid]), n_images_in_archive=n_api, concordant=ok))
        if (i + 1) % 100 == 0:
            print(i + 1, sum(bool(r["concordant"]) for r in rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print("lesions checked:", len(df), "| concordant:", int(df["concordant"].fillna(False).sum()),
          "| multi-image lesions in sample:", int((df["n_images_in_cohort"] > 1).sum()))


if __name__ == "__main__":
    main()
