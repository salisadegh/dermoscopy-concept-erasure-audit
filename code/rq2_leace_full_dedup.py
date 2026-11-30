"""
RQ2 FULL SCALE (n=20,599): same protocol as rq2_leace_pilot_v2.py (PCA(256) pre-reduction
before LEACE, fit per-fold on train only) but on the full ISIC-2019 dataset instead of the
n=1798 pilot subset.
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

EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()

Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}
rows = []

def pca_leace_transform(X_tr, X_te, Z_tr, n_pca):
    n_comp = min(n_pca, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr)
    X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te)
    eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr))
    X_tr_e = eraser(torch.from_numpy(X_tr_p)).numpy()
    X_te_e = eraser(torch.from_numpy(X_te_p)).numpy()
    return X_tr_e, X_te_e

for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} (X shape {X_all.shape}) ===")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # artifact decodability post-erasure (sanity check)
    for art in ARTIFACTS:
        y = Z_all[:, ARTIFACTS.index(art)]
        if y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue
        aucs = []
        for tr_idx, te_idx in skf.split(X_all, y):
            X_tr_e, X_te_e = pca_leace_transform(X_all[tr_idx], X_all[te_idx], Z_all[tr_idx], N_PCA)
            scaler = StandardScaler().fit(X_tr_e)
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(scaler.transform(X_tr_e), y[tr_idx])
            p = clf.predict_proba(scaler.transform(X_te_e))[:, 1]
            aucs.append(roc_auc_score(y[te_idx], p))
        mean_auc = float(np.mean(aucs))
        print(f"  [post-erasure artifact] {art:12s} AUROC={mean_auc:.3f}")
        rows.append({"model": model_name, "probe": f"artifact:{art}", "stage": "post_erasure_pca256", "auroc": mean_auc})

    # diagnosis probe pre/post
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    for stage in ["pre_erasure", "post_erasure_pca256"]:
        aucs = []
        for tr_idx, te_idx in skf.split(X_diag, y_diag):
            X_tr, X_te = X_diag[tr_idx], X_diag[te_idx]
            if stage == "post_erasure_pca256":
                X_tr, X_te = pca_leace_transform(X_tr, X_te, Z_diag[tr_idx], N_PCA)
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(scaler.transform(X_tr), y_diag[tr_idx])
            p = clf.predict_proba(scaler.transform(X_te))[:, 1]
            aucs.append(roc_auc_score(y_diag[te_idx], p))
        mean_auc = float(np.mean(aucs))
        print(f"  [diagnosis] {stage:20s} AUROC={mean_auc:.3f}")
        rows.append({"model": model_name, "probe": "diagnosis", "stage": stage, "auroc": mean_auc})

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "rq2_leace_full_dedup_pca256.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq2_leace_full_dedup_pca256.csv")
