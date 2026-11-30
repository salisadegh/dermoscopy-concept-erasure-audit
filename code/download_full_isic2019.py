"""
Download thumbnails for the FULL ISIC-2019 set (n=20,599) used by DermArtifactDB,
resumable (skips files already on disk), threaded.
"""
import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

META_CSV = "../data/isic2019/isic2019_merged_metadata.csv"
OUT_DIR = "../data/isic2019/thumbnails_full"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(META_CSV)
print(f"Total images to ensure: {len(df)}")

session = requests.Session()

def download_one(row):
    img_id = row.image
    url = row.thumbnail_url
    dest = os.path.join(OUT_DIR, f"{img_id}.jpg")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return img_id, True
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
        return img_id, True
    except Exception as e:
        return img_id, False

ok, fail = 0, 0
rows = list(df.itertuples(index=False))
with ThreadPoolExecutor(max_workers=24) as ex:
    futs = [ex.submit(download_one, r) for r in rows]
    for i, f in enumerate(as_completed(futs)):
        _, success = f.result()
        if success:
            ok += 1
        else:
            fail += 1
        if (i + 1) % 1000 == 0:
            print(f"progress: {i+1}/{len(rows)}  ok={ok} fail={fail}")

print(f"\nDone. {ok} ok, {fail} failed, out of {len(rows)}")
