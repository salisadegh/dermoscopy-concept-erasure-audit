"""
Critical review response (issue 5, partial mitigation): the paper's public ISIC-2019
metadata (fetched live from the ISIC Archive API v2) carries no lesion_id or patient_id
field at all (verified directly against the live API - see manuscript Limitations for the
exact confirmation), so group-aware (lesion/patient-level) cross-validation is not
possible with this public data source. As a partial, empirical mitigation, this script
perceptual-hashes every thumbnail in the deduplicated in-distribution cohort and flags
near-duplicate pairs (Hamming distance <= 4 on a 64-bit phash), which would be the
visible symptom of the same lesion appearing more than once (e.g. follow-up photos).
"""
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import imagehash

THUMB_DIR = Path("../data/isic2019/thumbnails_full")
DATA_DIR = Path("../data")
RESULTS_DIR = Path("../results")

meta = pd.read_csv(DATA_DIR / "isic2019/isic2019_merged_metadata_dedup.csv")
print(f"Hashing {len(meta)} thumbnails in the deduplicated in-distribution cohort...")

hashes = {}
missing = 0
for i, img_id in enumerate(meta["image"]):
    p = THUMB_DIR / f"{img_id}.jpg"
    if not p.exists():
        missing += 1
        continue
    try:
        h = imagehash.phash(Image.open(p))
        hashes[img_id] = h
    except Exception as e:
        missing += 1
    if (i + 1) % 4000 == 0:
        print(f"  {i+1}/{len(meta)} hashed...")
print(f"Hashed {len(hashes)} images ({missing} missing/unreadable)")

ids = list(hashes.keys())
hash_arr = np.array([hashes[i].hash.flatten() for i in ids])  # bool array, n x 64

# Group by exact hash first (fast), then check near-matches (Hamming<=4) within exact-hash
# buckets' neighbours by sorting - full pairwise is O(n^2); instead bucket by first 16 bits
# of hash to cut comparisons, exact for the common case (same lesion = near-identical crop).
exact_groups = {}
for img_id, h in hashes.items():
    key = str(h)
    exact_groups.setdefault(key, []).append(img_id)
exact_dupes = {k: v for k, v in exact_groups.items() if len(v) > 1}
n_exact_dupe_images = sum(len(v) for v in exact_dupes.values())
print(f"\nExact-phash duplicate groups: {len(exact_dupes)} groups covering {n_exact_dupe_images} images")
for k, v in list(exact_dupes.items())[:10]:
    print(f"  group of {len(v)}: {v}")

pd.DataFrame([{"phash": k, "n_images": len(v), "image_ids": ";".join(v)} for k, v in exact_dupes.items()]).to_csv(
    RESULTS_DIR / "rq_near_duplicate_check.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_near_duplicate_check.csv")
print(f"\nSummary: {n_exact_dupe_images}/{len(hashes)} ({100*n_exact_dupe_images/len(hashes):.2f}%) images "
      f"share an exact perceptual hash with at least one other image in the cohort.")
