"""
Download all images needed for the full one-image-per-lesion HAM10000 OOD cohort
(ham10000_full.csv, n=7,470) via remotezip HTTP range requests, reusing whatever is
already present in images_sample/ from the earlier n=800 pilot sample to avoid
redundant downloads. Resumable (skip-if-exists).
"""
import pandas as pd
import remotezip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_DIR = Path("../data/ham10000")
IMG_DIR = OUT_DIR / "images_full"
IMG_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR = OUT_DIR / "images_sample"

full = pd.read_csv(OUT_DIR / "ham10000_full.csv")
wanted_ids = set(full["image_id"])
wanted = set(iid + ".jpg" for iid in wanted_ids)
print(f"Need {len(wanted)} images total for full OOD cohort.")

# reuse already-downloaded pilot-sample images by symlinking/copying if present
reused = 0
for iid in wanted_ids:
    fn = iid + ".jpg"
    dest = IMG_DIR / fn
    src = SAMPLE_DIR / fn
    if not dest.exists() and src.exists() and src.stat().st_size > 0:
        dest.write_bytes(src.read_bytes())
        reused += 1
print(f"Reused {reused} already-downloaded images from the pilot sample.")

still_needed = {n for n in wanted if not (IMG_DIR / n).exists() or (IMG_DIR / n).stat().st_size == 0}
print(f"Still need to download: {len(still_needed)}")

if still_needed:
    ZIP_URLS = [
        "https://dataverse.harvard.edu/api/access/datafile/3172585",
        "https://dataverse.harvard.edu/api/access/datafile/3172584",
    ]
    print("Indexing zip contents...")
    import time as _time
    name_to_url = {}
    for url in ZIP_URLS:
        rz = None
        for attempt in range(8):
            try:
                rz = remotezip.RemoteZip(url)
                break
            except Exception as e:
                wait = min(60, (2 ** attempt))
                print(f"  index fetch for {url} failed (attempt {attempt+1}): {e}; retrying in {wait}s")
                _time.sleep(wait)
        if rz is None:
            raise RuntimeError(f"Could not index {url} after retries")
        for n in rz.namelist():
            if n in still_needed:
                name_to_url[n] = url
    print(f"Located {len(name_to_url)} / {len(still_needed)} images across the two zip parts.")
    missing = still_needed - set(name_to_url.keys())
    if missing:
        print(f"WARNING: {len(missing)} images not found:", list(missing)[:10])

    by_url = {}
    for n, u in name_to_url.items():
        by_url.setdefault(u, []).append(n)

    import time
    import random

    def extract_one(url, name, max_retries=5):
        dest = IMG_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            return name, True
        for attempt in range(max_retries):
            try:
                rz = remotezip.RemoteZip(url)
                data = rz.read(name)
                dest.write_bytes(data)
                return name, True
            except Exception as e:
                wait = (2 ** attempt) + random.uniform(0, 1)
                if attempt < max_retries - 1:
                    time.sleep(wait)
                else:
                    print(f"FAILED {name} after {max_retries} tries: {e}")
                    return name, False

    ok, fail = 0, 0
    for url, names in by_url.items():
        print(f"Extracting {len(names)} images from {url} (low concurrency, retry+backoff) ...")
        # process in small chunks with low concurrency + pause between chunks, to stay under
        # whatever rate limit caused the earlier 403 storm
        CHUNK = 100
        for ci in range(0, len(names), CHUNK):
            chunk = names[ci:ci + CHUNK]
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(extract_one, url, n) for n in chunk]
                for f in as_completed(futs):
                    _, success = f.result()
                    if success:
                        ok += 1
                    else:
                        fail += 1
            print(f"  progress: {ok} ok, {fail} failed ({ci+len(chunk)}/{len(names)} in this part)")
            time.sleep(5)
    print(f"\nDone downloading. {ok} ok, {fail} failed.")

on_disk = sum(1 for iid in wanted_ids if (IMG_DIR / (iid + ".jpg")).exists() and (IMG_DIR / (iid + ".jpg")).stat().st_size > 0)
print(f"\nTotal on disk now: {on_disk} / {len(wanted_ids)}")
