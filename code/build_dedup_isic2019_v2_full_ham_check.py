#!/usr/bin/env python3
"""
Corrects a deeper version of the HAM10000/ISIC-2019 overlap bug than the one fixed by
build_dedup_isic2019.py. That script removed ISIC-2019 images matching HAM10000's
7,470 *lesion-representative* image IDs only (one chosen image per HAM10000 lesion).
It did not check the other ~2,545 non-representative images that exist per-lesion in
HAM10000's original 10,015-image release (HAM10000 has up to 6 repeat photos of the
same lesion). A systematic re-check against the FULL 10,015-image HAM10000 metadata
(all images, not just the one chosen per lesion) finds that 2,201 of the previously
"deduplicated" n=13,717 in-distribution cohort are themselves HAM10000-origin images
under this fuller check -- i.e. 16.0% of the claimed HAM10000-free training/artifact
cohort was still literally HAM10000 photography (399 of them melanoma cases).

This script re-filters using the full 10,015-image HAM10000 ID set, producing a
corrected cohort (expected n ~= 13,717 - 2,201 = 11,516) and the corresponding
per-model embedding subsets for all 8 models.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data")
MODELS = {
    "resnet50": "resnet50", "dinov2": "dinov2", "monet": "monet",
    "efficientnet": "efficientnet", "convnext": "convnext",
    "vit": "vit", "clip": "clip", "panderm": "panderm",
}

isic = pd.read_csv(DATA_DIR / "isic2019/isic2019_merged_metadata.csv")
ham_full = pd.read_csv(DATA_DIR / "ham10000/HAM10000_metadata.tab", sep="\t", quotechar='"')
ham_dedup_repr = pd.read_csv(DATA_DIR / "ham10000/ham10000_full.csv")

print(f"ISIC-2019 full (pre-artifact-filter) cohort: n={len(isic)}")
print(f"HAM10000 original release: n={len(ham_full)} images, {ham_full['lesion_id'].nunique()} unique lesions")
print(f"HAM10000 lesion-representative subset (previously used for the overlap filter): n={len(ham_dedup_repr)}")

ham_ids_full = set(ham_full["image_id"])
ham_ids_repr = set(ham_dedup_repr["image_id"])
print(f"Extra (non-representative) HAM10000 image IDs not previously checked: {len(ham_ids_full - ham_ids_repr)}")

keep_mask = ~isic["image"].isin(ham_ids_full)
n_removed = (~keep_mask).sum()
n_removed_prev = isic["image"].isin(ham_ids_repr).sum()
print(f"\nHAM10000-origin images found in ISIC-2019 full pool (full 10,015-image check): {n_removed}")
print(f"  (previous, representative-image-only check found only: {n_removed_prev})")
print(f"  additional images caught by the fuller check: {n_removed - n_removed_prev}")
print(f"Corrected deduplicated in-distribution cohort: n={keep_mask.sum()}")

isic_dedup_v2 = isic[keep_mask].reset_index(drop=True)
isic_dedup_v2.to_csv(DATA_DIR / "isic2019/isic2019_merged_metadata_dedup_v2.csv", index=False)

image_ids = np.load(DATA_DIR / "embeddings/full_image_ids.npy", allow_pickle=True)
assert (isic["image"].values == image_ids).all(), "metadata/embeddings row order must match before filtering"
mask = keep_mask.values

np.save(DATA_DIR / "embeddings/dedup_v2_image_ids.npy", image_ids[mask])
for key, fname_key in MODELS.items():
    full_path = DATA_DIR / f"embeddings/full_{fname_key}.npy"
    if not full_path.exists():
        # some models may only have been extracted directly to the "dedup" (v1) set; derive
        # the v2 subset from the v1 dedup array using an index lookup instead.
        v1_ids = np.load(DATA_DIR / "embeddings/dedup_image_ids.npy", allow_pickle=True)
        v1_arr = np.load(DATA_DIR / f"embeddings/dedup_{fname_key}.npy")
        id_to_pos = {iid: i for i, iid in enumerate(v1_ids)}
        new_ids = image_ids[mask]
        idx = np.array([id_to_pos[i] for i in new_ids])
        out = v1_arr[idx]
        np.save(DATA_DIR / f"embeddings/dedup_v2_{fname_key}.npy", out)
        print(f"  {fname_key}: derived from v1 dedup array -> dedup_v2_{fname_key}.npy ({out.shape})")
        continue
    X = np.load(full_path)
    out = X[mask]
    np.save(DATA_DIR / f"embeddings/dedup_v2_{fname_key}.npy", out)
    print(f"  full_{fname_key}.npy ({X.shape}) -> dedup_v2_{fname_key}.npy ({out.shape})")

print("\nSaved -> data/isic2019/isic2019_merged_metadata_dedup_v2.csv")
print("Saved -> data/embeddings/dedup_v2_{image_ids,<model>}.npy for all 8 models")
