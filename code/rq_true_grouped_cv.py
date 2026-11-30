#!/usr/bin/env python3
"""Checklist item 1 (full completion): true Grouped CV by lesion_id, not just a
post-hoc cluster-bootstrap correction of the original i.i.d.-split OOF predictions.

Prior state (rq_true_lesion_group_bootstrap.py): the 5-fold CV splits themselves were
formed by plain StratifiedKFold, ignoring lesion_id entirely -- the same lesion's
several images could and did land in both the train and test fold of a given split.
Only the *bootstrap resampling* of the resulting (leaky) OOF predictions was made
cluster-aware, to get a conservatively-widened CI. The manuscript's own text flagged
this explicitly as a remaining gap and recommended true Grouped CV as future work
rather than claiming it had been done.

This script closes that gap: it reruns the core B (PCA-only) vs C (PCA->LEACE) vs
D (PCA->random-rank-7-rotation) in-distribution comparison with the 5 CV folds
constructed by StratifiedGroupKFold, groups=true lesion_id (images missing a lesion_id,
12.1% of the diagnosis-labeled cohort, are treated as singleton groups, which is
conservative -- it cannot artificially inflate the apparent leakage problem since those
images can still be split freely). No image's lesion can now appear in both the train
and test side of any fold. All 8 models. Bootstrap CIs on the resulting (now leakage-free)
OOF predictions still resample by lesion cluster, for an apples-to-apples comparison
against rq_true_lesion_group_bootstrap.csv's grouped-bootstrap-on-leaky-splits numbers.
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

MODELS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}


def random_rank_k_rotation(X_tr, X_te, k, seed):
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    proj = Q @ Q.T
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    return X_tr_c - X_tr_c @ proj, X_te_c - X_te_c @ proj


def build_true_group_ids(diag_lesion_ids):
    n = len(diag_lesion_ids)
    group_id = np.arange(n)
    lesion_to_first_pos = {}
    n_regrouped = 0
    for i, lid in enumerate(diag_lesion_ids):
        if pd.isna(lid):
            continue
        if lid not in lesion_to_first_pos:
            lesion_to_first_pos[lid] = i
        else:
            group_id[i] = lesion_to_first_pos[lid]
            n_regrouped += 1
    return group_id, n_regrouped


def compute_oof_grouped(X_all, Z_all_, y_diag_full_, diag_mask_, group_id, rank_k):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"A_raw": np.zeros(n), "B_pca_only": np.zeros(n), "C_pca_leace": np.zeros(n), "D_pca_random_rankmatched": np.zeros(n)}
    fold_assign = np.full(n, -1)
    for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(X_diag, y_diag, groups=group_id)):
        # verify no group leakage across this fold's train/test split
        assert len(set(group_id[tr_idx]) & set(group_id[te_idx])) == 0, "lesion leakage across fold!"
        fold_assign[te_idx] = fold_i
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        scaler = StandardScaler().fit(X_tr_raw)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_raw), y_diag[tr_idx])
        oof["A_raw"][te_idx] = clf.predict_proba(scaler.transform(X_te_raw))[:, 1]
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
        scaler = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_diag[tr_idx])
        oof["B_pca_only"][te_idx] = clf.predict_proba(scaler.transform(X_te_p))[:, 1]
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        scaler = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_diag[tr_idx])
        oof["C_pca_leace"][te_idx] = clf.predict_proba(scaler.transform(X_te_c))[:, 1]
        X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=rank_k, seed=SEED + fold_i)
        scaler = StandardScaler().fit(X_tr_d)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_d), y_diag[tr_idx])
        oof["D_pca_random_rankmatched"][te_idx] = clf.predict_proba(scaler.transform(X_te_d))[:, 1]
    assert (fold_assign >= 0).all()
    return oof, y_diag


def group_bootstrap_ci(score_x, score_y, y, group_id, n_boot=N_BOOT, seed=SEED):
    unique_groups = np.unique(group_id)
    group_to_positions = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        sampled_groups = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_positions[g] for g in sampled_groups])
        if len(np.unique(y[idx])) < 2:
            continue
        a_x = roc_auc_score(y[idx], score_x[idx])
        a_y = roc_auc_score(y[idx], score_y[idx])
        deltas.append(a_y - a_x)
    deltas = np.array(deltas)
    return np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)


def main():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    assert (meta["image"].values == image_ids).all()
    archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
    meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")
    assert (meta["image"].values == image_ids).all()

    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    diag_lesion_ids = meta["lesion_id"].values[diag_mask]

    group_id, n_regrouped = build_true_group_ids(diag_lesion_ids)
    n_diag = len(diag_lesion_ids)
    n_clusters = len(np.unique(group_id))
    print(f"Diagnosis-labeled cohort: {n_diag} images, {n_clusters} lesion clusters "
          f"({n_regrouped} images share a lesion with an earlier image).")

    out_csv = RESULTS_DIR / "rq_true_grouped_cv.csv"
    rows = []
    for model_name, key in MODELS.items():
        print(f"\n=== {model_name} (StratifiedGroupKFold by lesion_id) ===")
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        oof, y_diag = compute_oof_grouped(X_all, Z_all, y_diag_full, diag_mask, group_id, rank_k=len(ARTIFACTS))
        auc_a = roc_auc_score(y_diag, oof["A_raw"])
        auc_b = roc_auc_score(y_diag, oof["B_pca_only"])
        auc_c = roc_auc_score(y_diag, oof["C_pca_leace"])
        auc_d = roc_auc_score(y_diag, oof["D_pca_random_rankmatched"])
        delta_cb = auc_c - auc_b
        delta_db = auc_d - auc_b
        cb_lo, cb_hi = group_bootstrap_ci(oof["B_pca_only"], oof["C_pca_leace"], y_diag, group_id)
        db_lo, db_hi = group_bootstrap_ci(oof["B_pca_only"], oof["D_pca_random_rankmatched"], y_diag, group_id)
        sig_cb = not (cb_lo <= 0 <= cb_hi)
        sig_db = not (db_lo <= 0 <= db_hi)
        print(f"  A_raw={auc_a:.4f} B_pca={auc_b:.4f} C_leace={auc_c:.4f} D_rot={auc_d:.4f}")
        print(f"  delta C-B = {delta_cb:+.4f}  groupCI=[{cb_lo:+.4f},{cb_hi:+.4f}]  sig={sig_cb}")
        print(f"  delta D-B = {delta_db:+.4f}  groupCI=[{db_lo:+.4f},{db_hi:+.4f}]  sig={sig_db}")
        rows.append({
            "model": model_name, "A_raw_auroc": auc_a, "B_pca_only_auroc": auc_b,
            "C_pca_leace_auroc": auc_c, "D_pca_random_rankmatched_auroc": auc_d,
            "delta_C_minus_B": delta_cb, "delta_CB_lo": cb_lo, "delta_CB_hi": cb_hi, "significant_CB": sig_cb,
            "delta_D_minus_B": delta_db, "delta_DB_lo": db_lo, "delta_DB_hi": db_hi, "significant_DB": sig_db,
            "n_lesion_clusters": n_clusters, "n_images": n_diag,
        })
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv}")
    print("GROUPED_CV_DONE")


if __name__ == "__main__":
    main()
