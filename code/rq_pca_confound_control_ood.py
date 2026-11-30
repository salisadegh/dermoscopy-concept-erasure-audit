"""
Same PCA-confound control as rq_pca_confound_control.py (issue 1), applied to the
external-validation (HAM10000) OOD comparison that is the paper's central claim in §4.3.
Four conditions, trained on the melanoma-only ISIC-2019 dedup cohort, zero-shot evaluated
on HAM10000 (n=7,470):
  A. Raw embeddings -> LR            (paper's original "pre-erasure")
  B. PCA(256) only -> LR              (dimensionality-matched baseline)
  C. PCA(256) -> LEACE -> LR          (paper's "post-erasure")
  D. PCA(256) -> random rank-7 rotation -> LR  (negative control)
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_BOOT = 2000
N_PCA = 256
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}
HAM_MODELS = {"ResNet50": "ham10000_full_resnet50.npy", "DINOv2-base": "ham10000_full_dinov2.npy", "MONET": "ham10000_full_monet.npy"}
ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
assert (ham_full["image_id"].values == ham_ids_order).all()
y_ham = ham_full["malignant"].astype(int).values


def random_rank_k_rotation(X_tr, X_te, k, seed):
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    proj = Q @ Q.T
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    return X_tr_c - X_tr_c @ proj, X_te_c - X_te_c @ proj


rows = []
for model_name, fname in MODELS.items():
    X_tr_full = np.load(EMB_DIR / fname).astype(np.float64)[diag_mask]
    Z_tr_full = Z_all[diag_mask]
    y_tr_full = y_diag_full[diag_mask]
    X_ham = np.load(EMB_DIR / HAM_MODELS[model_name]).astype(np.float64)
    print(f"\n=== {model_name} (train n={X_tr_full.shape[0]}, test n={X_ham.shape[0]}) ===")

    # A: raw
    scaler = StandardScaler().fit(X_tr_full)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_full), y_tr_full)
    pred_A = clf.predict_proba(scaler.transform(X_ham))[:, 1]

    # PCA(256) fit on training data
    n_comp = min(N_PCA, X_tr_full.shape[0] - 1, X_tr_full.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_full)
    X_tr_p, X_te_p = pca.transform(X_tr_full), pca.transform(X_ham)

    # B: PCA only
    scaler = StandardScaler().fit(X_tr_p)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_tr_full)
    pred_B = clf.predict_proba(scaler.transform(X_te_p))[:, 1]

    # C: PCA -> LEACE
    eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr_full))
    X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
    X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
    scaler = StandardScaler().fit(X_tr_c)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_tr_full)
    pred_C = clf.predict_proba(scaler.transform(X_te_c))[:, 1]

    # D: PCA -> random rank-7 rotation
    X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=len(ARTIFACTS), seed=SEED)
    scaler = StandardScaler().fit(X_tr_d)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_d), y_tr_full)
    pred_D = clf.predict_proba(scaler.transform(X_te_d))[:, 1]

    preds = {"A_raw": pred_A, "B_pca_only": pred_B, "C_pca_leace": pred_C, "D_pca_random_rankmatched": pred_D}
    aucs = {k: roc_auc_score(y_ham, v) for k, v in preds.items()}
    for k, v in aucs.items():
        print(f"  {k:28s} AUROC = {v:.3f}")

    n = len(y_ham); idx_all = np.arange(n)
    deltas_bc, deltas_bd = [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ham[idx])) < 2:
            continue
        a_b = roc_auc_score(y_ham[idx], preds["B_pca_only"][idx])
        a_c = roc_auc_score(y_ham[idx], preds["C_pca_leace"][idx])
        a_d = roc_auc_score(y_ham[idx], preds["D_pca_random_rankmatched"][idx])
        deltas_bc.append(a_c - a_b)
        deltas_bd.append(a_d - a_b)
    deltas_bc, deltas_bd = np.array(deltas_bc), np.array(deltas_bd)
    bc_lo, bc_hi = np.percentile(deltas_bc, 2.5), np.percentile(deltas_bc, 97.5)
    bd_lo, bd_hi = np.percentile(deltas_bd, 2.5), np.percentile(deltas_bd, 97.5)
    sig_bc = bc_lo > 0 or bc_hi < 0
    sig_bd = bd_lo > 0 or bd_hi < 0
    print(f"  Delta C-B (LEACE effect, dim matched) = {aucs['C_pca_leace']-aucs['B_pca_only']:+.3f} [{bc_lo:+.3f}, {bc_hi:+.3f}] -> {'SIGNIFICANT' if sig_bc else 'not significant'}")
    print(f"  Delta D-B (random rank-7, neg control) = {aucs['D_pca_random_rankmatched']-aucs['B_pca_only']:+.3f} [{bd_lo:+.3f}, {bd_hi:+.3f}] -> {'SIGNIFICANT' if sig_bd else 'not significant'}")
    rows.append({"model": model_name, **{f"{k}_auroc": v for k, v in aucs.items()},
                 "delta_C_minus_B": aucs["C_pca_leace"] - aucs["B_pca_only"], "delta_CB_lo": bc_lo, "delta_CB_hi": bc_hi, "significant_CB": sig_bc,
                 "delta_D_minus_B": aucs["D_pca_random_rankmatched"] - aucs["B_pca_only"], "delta_DB_lo": bd_lo, "delta_DB_hi": bd_hi, "significant_DB": sig_bd})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_pca_confound_control_ood.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_pca_confound_control_ood.csv")
