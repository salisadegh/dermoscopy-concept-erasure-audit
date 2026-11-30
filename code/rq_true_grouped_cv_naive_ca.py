#!/usr/bin/env python3
"""Adversarial-review fix: the main §4.2 table's legacy 'naive Delta C-A' column
(pre-existing from before the PCA-confound-control correction) was never
recomputed when the table's A/B/C/D AUROC columns were swapped to true
Grouped-CV values -- it still showed stale pre-Grouped-CV numbers, silently
inconsistent with the A and C values in the very same row.

This script reruns the identical Grouped-CV OOF computation (same seed, same
StratifiedGroupKFold-by-lesion_id folds as rq_true_grouped_cv.py) and adds the
one quantity that script didn't save: the naive Delta C-A (raw-embeddings vs.
PCA->LEACE) with its own lesion-cluster bootstrap CI, so the column can either
be corrected or honestly retired.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, ".")
from rq_true_grouped_cv import (
    MODELS, ARTIFACTS, SEED, EMB_DIR, build_true_group_ids, compute_oof_grouped,
    group_bootstrap_ci,
)

RESULTS_DIR = Path("../results")


def main():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    assert (meta["image"].values == image_ids).all()
    archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
    meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")

    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    diag_lesion_ids = meta["lesion_id"].values[diag_mask]
    group_id, _ = build_true_group_ids(diag_lesion_ids)

    rows = []
    for model_name, key in MODELS.items():
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        oof, y_diag = compute_oof_grouped(X_all, Z_all, y_diag_full, diag_mask, group_id, rank_k=len(ARTIFACTS))
        auc_a = roc_auc_score(y_diag, oof["A_raw"])
        auc_c = roc_auc_score(y_diag, oof["C_pca_leace"])
        delta_ca = auc_c - auc_a
        ca_lo, ca_hi = group_bootstrap_ci(oof["A_raw"], oof["C_pca_leace"], y_diag, group_id)
        sig_ca = not (ca_lo <= 0 <= ca_hi)
        print(f"{model_name}: A={auc_a:.4f} C={auc_c:.4f} delta_C-A={delta_ca:+.4f} "
              f"CI=[{ca_lo:+.4f},{ca_hi:+.4f}] sig={sig_ca}", flush=True)
        rows.append({"model": model_name, "A_raw_auroc": auc_a, "C_pca_leace_auroc": auc_c,
                      "delta_C_minus_A": delta_ca, "delta_CA_lo": ca_lo, "delta_CA_hi": ca_hi,
                      "significant_CA": sig_ca})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_true_grouped_cv_naive_ca.csv", index=False)
    print("NAIVE_CA_DONE")


if __name__ == "__main__":
    main()
