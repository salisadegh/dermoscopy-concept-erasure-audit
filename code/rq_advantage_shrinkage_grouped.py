#!/usr/bin/env python3
"""Adversarial-review fix: re-report the foundation-model advantage-shrinkage
test (DINOv2 and MONET vs. ResNet50) on true Grouped-CV out-of-fold predictions,
with its own paired lesion-cluster bootstrap CI, rather than only quoting point
estimates carried over from the ungrouped (leaky-split) analysis.

advantage_pre  = AUROC(B, foundation) - AUROC(B, ResNet50)   [PCA(256)-only]
advantage_post = AUROC(C, foundation) - AUROC(C, ResNet50)   [PCA(256)->LEACE]
shrinkage      = advantage_post - advantage_pre   (negative = shrinks, i.e. the
                 paper's original, now-retracted claim; ~0 or positive = flat
                 or grows, the paper's current claim)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, ".")
from rq_true_grouped_cv import (
    MODELS, ARTIFACTS, SEED, EMB_DIR, build_true_group_ids, compute_oof_grouped,
)

RESULTS_DIR = Path("../results")
N_BOOT = 2000
rng = np.random.RandomState(SEED)


def main():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
    meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")

    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    diag_lesion_ids = meta["lesion_id"].values[diag_mask]
    group_id, _ = build_true_group_ids(diag_lesion_ids)

    oofs = {}
    y_diag = None
    for model_name in ["ResNet50", "DINOv2-base", "MONET"]:
        key = MODELS[model_name]
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        oof, y_diag = compute_oof_grouped(X_all, Z_all, y_diag_full, diag_mask, group_id, rank_k=len(ARTIFACTS))
        oofs[model_name] = oof
        print(f"{model_name}: B={roc_auc_score(y_diag, oof['B_pca_only']):.4f} "
              f"C={roc_auc_score(y_diag, oof['C_pca_leace']):.4f}", flush=True)

    unique_groups = np.unique(group_id)
    group_to_positions = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rows = []
    for fm in ["DINOv2-base", "MONET"]:
        adv_pre = roc_auc_score(y_diag, oofs[fm]["B_pca_only"]) - roc_auc_score(y_diag, oofs["ResNet50"]["B_pca_only"])
        adv_post = roc_auc_score(y_diag, oofs[fm]["C_pca_leace"]) - roc_auc_score(y_diag, oofs["ResNet50"]["C_pca_leace"])
        shrink_point = adv_post - adv_pre
        shrinks = []
        for _ in range(N_BOOT):
            sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
            idx = np.concatenate([group_to_positions[g] for g in sampled_groups])
            if len(np.unique(y_diag[idx])) < 2:
                continue
            ap = roc_auc_score(y_diag[idx], oofs[fm]["B_pca_only"][idx]) - roc_auc_score(y_diag[idx], oofs["ResNet50"]["B_pca_only"][idx])
            ao = roc_auc_score(y_diag[idx], oofs[fm]["C_pca_leace"][idx]) - roc_auc_score(y_diag[idx], oofs["ResNet50"]["C_pca_leace"][idx])
            shrinks.append(ao - ap)
        shrinks = np.array(shrinks)
        lo, hi = np.percentile(shrinks, 2.5), np.percentile(shrinks, 97.5)
        sig = bool(lo > 0 or hi < 0)
        print(f"{fm} vs ResNet50: adv_pre={adv_pre:+.4f} adv_post={adv_post:+.4f} "
              f"shrinkage={shrink_point:+.4f} CI=[{lo:+.4f},{hi:+.4f}] sig={sig}", flush=True)
        rows.append({"foundation_model": fm, "advantage_pre": adv_pre, "advantage_post": adv_post,
                      "shrinkage": shrink_point, "shrinkage_lo": lo, "shrinkage_hi": hi, "significant": sig})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_advantage_shrinkage_grouped.csv", index=False)
    print("ADVANTAGE_SHRINKAGE_GROUPED_DONE")


if __name__ == "__main__":
    main()
