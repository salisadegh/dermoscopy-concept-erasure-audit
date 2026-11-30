"""
Critical review response (issue 1): the paper's pre/post comparison conflated two
simultaneous interventions - dimensionality reduction (PCA(256)) and artifact erasure
(LEACE) - so a drop in diagnosis AUROC could not be attributed to LEACE specifically.

This script runs FOUR conditions per model, in-distribution (ISIC-2019 dedup cohort,
same 5-fold CV / PCA(256) / LEACE protocol as rq2e_bootstrap_indistribution_full_dedup.py):
  A. Raw embeddings -> Logistic Regression               (the paper's original "pre-erasure")
  B. PCA(256) only -> Logistic Regression                 (dimensionality-reduction-only baseline)
  C. PCA(256) -> LEACE -> Logistic Regression              (the paper's "post-erasure")
  D. PCA(256) -> random rank-matched rotation -> Logistic Regression (negative control:
     removes a random orthonormal subspace of the SAME rank LEACE removes, unrelated to
     the artifacts, to show that "any generic small-rank removal" does not reproduce the
     AUROC drop)

The paper's real claim should rest on B vs C (isolating LEACE's effect once dimensionality
is already matched), with D as a negative control. A vs C conflates two interventions and
is no longer reported as evidence of an erasure effect.
"""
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
N_PCA = 256
N_BOOT = 2000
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


def random_rank_k_rotation(X_tr, X_te, k, seed):
    """Remove a random orthonormal rank-k subspace from X (fit on train, applied to test),
    matching LEACE's rank but with a random, artifact-unrelated direction."""
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))  # random orthonormal basis, rank k
    proj = Q @ Q.T  # projects onto the random k-dim subspace
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    X_tr_out = X_tr_c - X_tr_c @ proj
    X_te_out = X_te_c - X_te_c @ proj
    return X_tr_out, X_te_out


def compute_oof(X_all, Z_all_, y_diag_full_, diag_mask_, rank_k):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"A_raw": np.zeros(n), "B_pca_only": np.zeros(n), "C_pca_leace": np.zeros(n), "D_pca_random_rankmatched": np.zeros(n)}
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_diag, y_diag)):
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        # A: raw
        scaler = StandardScaler().fit(X_tr_raw)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_raw), y_diag[tr_idx])
        oof["A_raw"][te_idx] = clf.predict_proba(scaler.transform(X_te_raw))[:, 1]
        # PCA(256) fit once per fold, reused for B, C, D
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
        # B: PCA only
        scaler = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_diag[tr_idx])
        oof["B_pca_only"][te_idx] = clf.predict_proba(scaler.transform(X_te_p))[:, 1]
        # C: PCA -> LEACE
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        scaler = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_diag[tr_idx])
        oof["C_pca_leace"][te_idx] = clf.predict_proba(scaler.transform(X_te_c))[:, 1]
        # D: PCA -> random rank-matched rotation (rank = number of artifacts = 7)
        X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=rank_k, seed=SEED + fold_i)
        scaler = StandardScaler().fit(X_tr_d)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_d), y_diag[tr_idx])
        oof["D_pca_random_rankmatched"][te_idx] = clf.predict_proba(scaler.transform(X_te_d))[:, 1]
    return oof, y_diag


rows = []
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} ===")
    oof, y_diag = compute_oof(X_all, Z_all, y_diag_full, diag_mask, rank_k=len(ARTIFACTS))
    n = len(y_diag); idx_all = np.arange(n)
    aucs = {k: roc_auc_score(y_diag, v) for k, v in oof.items()}
    for k, v in aucs.items():
        print(f"  {k:28s} AUROC = {v:.3f}")

    # Bootstrap CIs for the two comparisons that matter: B-vs-C (erasure effect, dimensionality
    # matched) and B-vs-D (does erasing a random rank-7 subspace do the same thing?)
    deltas_bc, deltas_bd = [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_diag[idx])) < 2:
            continue
        a_b = roc_auc_score(y_diag[idx], oof["B_pca_only"][idx])
        a_c = roc_auc_score(y_diag[idx], oof["C_pca_leace"][idx])
        a_d = roc_auc_score(y_diag[idx], oof["D_pca_random_rankmatched"][idx])
        deltas_bc.append(a_c - a_b)
        deltas_bd.append(a_d - a_b)
    deltas_bc, deltas_bd = np.array(deltas_bc), np.array(deltas_bd)
    bc_lo, bc_hi = np.percentile(deltas_bc, 2.5), np.percentile(deltas_bc, 97.5)
    bd_lo, bd_hi = np.percentile(deltas_bd, 2.5), np.percentile(deltas_bd, 97.5)
    sig_bc = bc_lo > 0 or bc_hi < 0
    sig_bd = bd_lo > 0 or bd_hi < 0
    print(f"  Delta C-B (LEACE effect, dimensionality matched)      = {aucs['C_pca_leace']-aucs['B_pca_only']:+.3f} [{bc_lo:+.3f}, {bc_hi:+.3f}] -> {'SIGNIFICANT' if sig_bc else 'not significant'}")
    print(f"  Delta D-B (random rank-7 subspace, negative control)  = {aucs['D_pca_random_rankmatched']-aucs['B_pca_only']:+.3f} [{bd_lo:+.3f}, {bd_hi:+.3f}] -> {'SIGNIFICANT' if sig_bd else 'not significant'}")
    rows.append({"model": model_name,
                 "A_raw_auroc": aucs["A_raw"], "B_pca_only_auroc": aucs["B_pca_only"],
                 "C_pca_leace_auroc": aucs["C_pca_leace"], "D_pca_random_rankmatched_auroc": aucs["D_pca_random_rankmatched"],
                 "delta_C_minus_B": aucs["C_pca_leace"] - aucs["B_pca_only"], "delta_CB_lo": bc_lo, "delta_CB_hi": bc_hi, "significant_CB": sig_bc,
                 "delta_D_minus_B": aucs["D_pca_random_rankmatched"] - aucs["B_pca_only"], "delta_DB_lo": bd_lo, "delta_DB_hi": bd_hi, "significant_DB": sig_bd,
                 "delta_A_minus_C_original_paper_comparison": aucs["A_raw"] - aucs["C_pca_leace"]})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_pca_confound_control.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_pca_confound_control.csv")
