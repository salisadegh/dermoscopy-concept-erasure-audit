#!/usr/bin/env python3
"""Extract frozen embeddings for the FULL (one-image-per-lesion, n=7,470) HAM10000
external OOD cohort. Mirrors extract_embeddings_full.py's checkpointed, CLI-selectable
driver pattern so a killed run can resume cleanly.
Usage: python3 extract_embeddings_ham10000_full.py [resnet|dinov2|monet|all]
"""
import os
import sys
import numpy as np
import pandas as pd
from extract_embeddings import extract_resnet, extract_dinov2, extract_monet

IMG_DIR = "../data/ham10000/images_full"
FULL_CSV = "../data/ham10000/ham10000_full.csv"
OUT_DIR = "../data/embeddings"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(FULL_CSV)
image_ids = df["image_id"].tolist()
paths = [os.path.join(IMG_DIR, f"{i}.jpg") for i in image_ids]
valid = [os.path.exists(p) for p in paths]
print(f"{sum(valid)}/{len(valid)} full-cohort HAM10000 images present on disk")
assert all(valid), "missing images -- run download_full_ham10000.py first"

np.save(os.path.join(OUT_DIR, "ham10000_full_image_ids.npy"), np.array(image_ids))

which = sys.argv[1] if len(sys.argv) > 1 else "all"

if which in ("resnet", "all"):
    out_path = os.path.join(OUT_DIR, "ham10000_full_resnet50.npy")
    if os.path.exists(out_path):
        print("ResNet50 already done, skipping.")
    else:
        print("Extracting ResNet50 embeddings (HAM10000 full)...")
        emb = extract_resnet(paths)
        np.save(out_path, emb)
        print("ResNet50 shape:", emb.shape)

if which in ("dinov2", "all"):
    out_path = os.path.join(OUT_DIR, "ham10000_full_dinov2.npy")
    if os.path.exists(out_path):
        print("DINOv2 already done, skipping.")
    else:
        print("Extracting DINOv2 embeddings (HAM10000 full)...")
        emb = extract_dinov2(paths, checkpoint_dir="../data/embeddings/dinov2_chunks_ham10000_full")
        np.save(out_path, emb)
        print("DINOv2 shape:", emb.shape)

if which in ("monet", "all"):
    out_path = os.path.join(OUT_DIR, "ham10000_full_monet.npy")
    if os.path.exists(out_path):
        print("MONET already done, skipping.")
    else:
        print("Extracting MONET embeddings (HAM10000 full)...")
        emb = extract_monet(paths, checkpoint_dir="../data/embeddings/monet_chunks_ham10000_full")
        np.save(out_path, emb)
        print("MONET shape:", emb.shape)

print(f"Done with: {which}")
