"""Stage 0. Download the 256-pixel thumbnails that the ISIC Archive distributes for each image.

    python 00a_download_thumbnails.py isic        # development images
    python 00a_download_thumbnails.py ham         # HAM10000, one image per lesion

Files already on disk are kept.  Every downloaded file is opened once to confirm that it decodes.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

import common as C

URL = "https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{isic_id}_thumbnail.jpg"


def fetch(job):
    isic_id, dest = job
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(4):
        try:
            r = requests.get(URL.format(isic_id=isic_id), timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            with Image.open(dest) as im:
                im.verify()
            return True
        except Exception:
            dest.unlink(missing_ok=True)
    return False


def main(cohort):
    if cohort == "isic":
        ids, folder = pd.read_csv(C.DATA / "isic2019" / "development_metadata.csv")["image"].values, C.DATA / "isic2019" / "thumbnails"
    elif cohort == "ham":
        ids, folder = pd.read_csv(C.DATA / "ham10000" / "ham10000_one_per_lesion.csv")["image_id"].values, C.DATA / "ham10000" / "thumbnails"
    else:
        raise SystemExit("cohort must be 'isic' or 'ham'")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, folder / f"{i}.jpg") for i in ids]
    with ThreadPoolExecutor(max_workers=16) as ex:
        ok = list(ex.map(fetch, jobs))
    print(f"{sum(ok)} of {len(jobs)} thumbnails present in {folder}")
    if not all(ok):
        raise SystemExit("some downloads failed; run again")


if __name__ == "__main__":
    main(sys.argv[1])
