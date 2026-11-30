#!/usr/bin/env python3
"""Checklist item 8: PCA Dimensionality Sensitivity sweep.

Re-runs the core B (PCA-only) vs C (PCA->LEACE) erasure-cost comparison --
the paper's central claim -- at PCA dims {64, 128, 256, 512} instead of the
single fixed value (256) used everywhere else in the paper, for all 8 models,
in both regimes (in-distribution 5-fold CV on ISIC-2019 dedup, and OOD
train-ISIC/test-HAM10000). Also includes the D (PCA->random-rank-7-rotation)
negative control at each dimension, to check the negative-control story is
dimension-stable too.

Resumable: skips any (model, dim, regime) combination already present in the
output CSV.
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
PCA_DIMS = [64, 128, 256, 512]
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

MODELS = {
    "ResNet50": "resnet50",
    "DINOv2-base": "dinov2",
    "MONET": "monet",
    "EfficientNet-B3": "efficientnet",
    "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit",
    "CLIP-ViT-B/32": "clip",
    "PanDerm": "panderm",
}

OUT_INDIST = RESULTS_DIR / "rq_pca_dim_sweep_indist.csv"
OUT_OOD = RESULTS_DIR / "rq_pca_dim_sweep_ood.csv"


def random_rank_k_rotation(X_tr, X_te, k, seed):
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    proj = Q @ Q.T
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    return X_tr_c - X_tr_c @ proj, X_te_c - X_te_c @ proj


def bootstrap_bc_bd(y, score_b, score_c, score_d, n_boot):
    n = len(y)
    idx_all = np.arange(n)
    auc_b, auc_c, auc_d = roc_auc_score(y, score_b), roc_auc_score(y, score_c), roc_auc_score(y, score_d)
    deltas_bc, deltas_bd = [], []
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        a_b = roc_auc_score(y[idx], score_b[idx])
        a_c = roc_auc_score(y[idx], score_c[idx])
        a_d = roc_auc_score(y[idx], score_d[idx])
        deltas_bc.append(a_c - a_b)
        deltas_bd.append(a_d - a_b)
    deltas_bc, deltas_bd = np.array(deltas_bc), np.array(deltas_bd)
    bc_lo, bc_hi = np.percentile(deltas_bc, 2.5), np.percentile(deltas_bc, 97.5)
    bd_lo, bd_hi = np.percentile(deltas_bd, 2.5), np.percentile(deltas_bd, 97.5)
    return {
        "B_pca_only_auroc": auc_b, "C_pca_leace_auroc": auc_c, "D_pca_random_rankmatched_auroc": auc_d,
        "delta_C_minus_B": auc_c - auc_b, "delta_CB_lo": bc_lo, "delta_CB_hi": bc_hi,
        "significant_CB": bool(bc_lo > 0 or bc_hi < 0),
        "delta_D_minus_B": auc_d - auc_b, "delta_DB_lo": bd_lo, "delta_DB_hi": bd_hi,
        "significant_DB": bool(bd_lo > 0 or bd_hi < 0),
    }


def run_indist_one(model_name, key, n_pca, X_all, Z_all, y_diag_full, diag_mask, n_boot):
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_b = np.zeros(n); oof_c = np.zeros(n); oof_d = np.zeros(n)
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_diag, y_diag)):
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        n_comp = min(n_pca, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)

        scaler = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_diag[tr_idx])
        oof_b[te_idx] = clf.predict_proba(scaler.transform(X_te_p))[:, 1]

        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        scaler = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_diag[tr_idx])
        oof_c[te_idx] = clf.predict_proba(scaler.transform(X_te_c))[:, 1]

        X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=len(ARTIFACTS), seed=SEED + fold_i)
        scaler = StandardScaler().fit(X_tr_d)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_d), y_diag[tr_idx])
        oof_d[te_idx] = clf.predict_proba(scaler.transform(X_te_d))[:, 1]
    row = {"model": model_name, "n_pca": n_pca, "n_components_actual": n_comp}
    row.update(bootstrap_bc_bd(y_diag, oof_b, oof_c, oof_d, n_boot))
    return row


def run_ood_one(model_name, key, n_pca, X_tr_full, X_te_full, Z_tr, y_tr, y_te, n_boot):
    n_comp = min(n_pca, X_tr_full.shape[0] - 1, X_tr_full.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_full)
    X_tr_p, X_te_p = pca.transform(X_tr_full), pca.transform(X_te_full)

    scaler = StandardScaler().fit(X_tr_p)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_tr)
    score_b = clf.predict_proba(scaler.transform(X_te_p))[:, 1]

    eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr))
    X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy(); X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
    scaler = StandardScaler().fit(X_tr_c)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_tr)
    score_c = clf.predict_proba(scaler.transform(X_te_c))[:, 1]

    X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=len(ARTIFACTS), seed=SEED)
    scaler = StandardScaler().fit(X_tr_d)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_d), y_tr)
    score_d = clf.predict_proba(scaler.transform(X_te_d))[:, 1]

    row = {"model": model_name, "n_pca": n_pca, "n_components_actual": n_comp}
    row.update(bootstrap_bc_bd(y_te, score_b, score_c, score_d, n_boot))
    return row


def load_indist_data():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    return Z_all, diag_mask, y_diag_full


def load_ood_data(diag_mask, y_diag_full, Z_all):
    ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
    ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
    ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
    y_ham = ham_full["malignant"].astype(int).values
    return y_ham


def main():
    Z_all, diag_mask, y_diag_full = load_indist_data()
    y_ham = load_ood_data(diag_mask, y_diag_full, Z_all)

    existing_i = pd.read_csv(OUT_INDIST) if OUT_INDIST.exists() else pd.DataFrame()
    done_i = set(zip(existing_i.get("model", []), existing_i.get("n_pca", [])))
    existing_o = pd.read_csv(OUT_OOD) if OUT_OOD.exists() else pd.DataFrame()
    done_o = set(zip(existing_o.get("model", []), existing_o.get("n_pca", [])))

    new_rows_i, new_rows_o = [], []
    t0 = time.time()
    for model_name, key in MODELS.items():
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        X_ham = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)
        X_tr_full = X_all[diag_mask]
        y_tr = y_diag_full[diag_mask]
        Z_tr = Z_all[diag_mask]
        for n_pca in PCA_DIMS:
            if (model_name, n_pca) not in done_i:
                t1 = time.time()
                row = run_indist_one(model_name, key, n_pca, X_all, Z_all, y_diag_full, diag_mask, N_BOOT)
                new_rows_i.append(row)
                print(f"[indist] {model_name} d={n_pca} done in {time.time()-t1:.1f}s  "
                      f"deltaCB={row['delta_C_minus_B']:+.4f} sig={row['significant_CB']}  "
                      f"elapsed_total={time.time()-t0:.0f}s", flush=True)
                combined = pd.concat([existing_i, pd.DataFrame(new_rows_i)], ignore_index=True) if len(existing_i) else pd.DataFrame(new_rows_i)
                combined.to_csv(OUT_INDIST, index=False)
            if (model_name, n_pca) not in done_o:
                t1 = time.time()
                row = run_ood_one(model_name, key, n_pca, X_tr_full, X_ham, Z_tr, y_tr, y_ham, N_BOOT)
                new_rows_o.append(row)
                print(f"[ood]    {model_name} d={n_pca} done in {time.time()-t1:.1f}s  "
                      f"deltaCB={row['delta_C_minus_B']:+.4f} sig={row['significant_CB']}  "
                      f"elapsed_total={time.time()-t0:.0f}s", flush=True)
                combined = pd.concat([existing_o, pd.DataFrame(new_rows_o)], ignore_index=True) if len(existing_o) else pd.DataFrame(new_rows_o)
                combined.to_csv(OUT_OOD, index=False)
    print("SWEEP_DONE")


if __name__ == "__main__":
    main()
