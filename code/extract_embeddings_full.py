#!/usr/bin/env python3
"""Extract frozen embeddings for the FULL ISIC-2019 set (n=20,599), reusing the exact same
model-loading functions as extract_embeddings.py."""
import os
import sys
import numpy as np
import pandas as pd
from extract_embeddings import extract_resnet, extract_dinov2, extract_monet

IMG_DIR = "../data/isic2019/thumbnails_full"
META_CSV = "../data/isic2019/isic2019_merged_metadata.csv"
OUT_DIR = "../data/embeddings"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(META_CSV)
image_ids = df["image"].tolist()
paths = [os.path.join(IMG_DIR, f"{i}.jpg") for i in image_ids]
valid = [os.path.exists(p) for p in paths]
print(f"{sum(valid)}/{len(valid)} full-ISIC2019 images present on disk")

np.save(os.path.join(OUT_DIR, "full_image_ids.npy"), np.array(image_ids))

which = sys.argv[1] if len(sys.argv) > 1 else "all"

if which in ("all", "resnet"):
    if not os.path.exists(os.path.join(OUT_DIR, "full_resnet50.npy")):
        print("Extracting ResNet50 embeddings (full ISIC-2019)...")
        emb_resnet = extract_resnet(paths)
        np.save(os.path.join(OUT_DIR, "full_resnet50.npy"), emb_resnet)
        print("ResNet50 shape:", emb_resnet.shape)
    else:
        print("ResNet50 full embeddings already exist, skipping.")

if which in ("all", "dinov2"):
    if not os.path.exists(os.path.join(OUT_DIR, "full_dinov2.npy")):
        print("Extracting DINOv2 embeddings (full ISIC-2019)...")
        emb_dino = extract_dinov2(paths, checkpoint_dir="../data/embeddings/dinov2_chunks_full")
        np.save(os.path.join(OUT_DIR, "full_dinov2.npy"), emb_dino)
        print("DINOv2 shape:", emb_dino.shape)
    else:
        print("DINOv2 full embeddings already exist, skipping.")

if which in ("all", "monet"):
    if not os.path.exists(os.path.join(OUT_DIR, "full_monet.npy")):
        print("Extracting MONET embeddings (full ISIC-2019) -- resumable via checkpoint chunks...")
        emb_monet = extract_monet(paths, checkpoint_dir="../data/embeddings/monet_chunks_full")
        np.save(os.path.join(OUT_DIR, "full_monet.npy"), emb_monet)
        print("MONET shape:", emb_monet.shape)
    else:
        print("MONET full embeddings already exist, skipping.")

print("Done with:", which)
