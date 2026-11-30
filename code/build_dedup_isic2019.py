#!/usr/bin/env python3
"""Corrects a source-dataset overlap discovered during manuscript preparation:
ISIC-2019's official training pool is assembled from the BCN20000, HAM10000 and
MSK source collections and shares its image-ID namespace with the wider ISIC
Archive, so a nominally "external" HAM10000 validation cohort can in fact already
be present in an ISIC-2019-derived training/in-distribution pool.

Exact image-ID matching found 6,882 of 7,470 (92.1%) HAM10000 images already
present in the full ISIC-2019 cohort (n=20,599) used in earlier drafts of this
study. This script removes all HAM10000-origin images (by exact image-ID match)
from the ISIC-2019 metadata and from each model's embeddings, producing the
deduplicated in-distribution cohort (n=13,717) used for every "_dedup" result
reported in the paper. HAM10000 (data/ham10000/ham10000_full.csv, n=7,470,
already deduplicated to one-image-per-lesion) is left untouched and constitutes
the genuinely held-out external test set once this filter is applied.

Run once, after extract_embeddings_full.py and build_full_ham10000.py, and
before rq1_full_dedup_probe.py / rq2_leace_full_dedup.py / etc."""
import numpy as np
import pandas as pd

DATA_DIR = "../data"

isic = pd.read_csv(f"{DATA_DIR}/isic2019/isic2019_merged_metadata.csv")
ham = pd.read_csv(f"{DATA_DIR}/ham10000/ham10000_full.csv")

ham_ids = set(ham["image_id"])
keep_mask = ~isic["image"].isin(ham_ids)
n_removed = (~keep_mask).sum()
print(f"ISIC-2019 full cohort: n={len(isic)}")
print(f"HAM10000-origin images found in ISIC-2019 pool: {n_removed} "
      f"({n_removed / len(ham_ids):.1%} of HAM10000's {len(ham_ids)} images)")
print(f"Deduplicated in-distribution cohort: n={keep_mask.sum()}")

isic_dedup = isic[keep_mask].reset_index(drop=True)
isic_dedup.to_csv(f"{DATA_DIR}/isic2019/isic2019_merged_metadata_dedup.csv", index=False)

image_ids = np.load(f"{DATA_DIR}/embeddings/full_image_ids.npy", allow_pickle=True)
assert (isic["image"].values == image_ids).all(), "metadata/embeddings row order must match before filtering"
mask = keep_mask.values

np.save(f"{DATA_DIR}/embeddings/dedup_image_ids.npy", image_ids[mask])
for fname in ["full_resnet50.npy", "full_dinov2.npy", "full_monet.npy"]:
    X = np.load(f"{DATA_DIR}/embeddings/{fname}")
    out = fname.replace("full_", "dedup_")
    np.save(f"{DATA_DIR}/embeddings/{out}", X[mask])
    print(f"  {fname} ({X.shape}) -> {out} ({X[mask].shape})")

print("\nSaved -> data/isic2019/isic2019_merged_metadata_dedup.csv")
print("Saved -> data/embeddings/dedup_{image_ids,resnet50,dinov2,monet}.npy")
