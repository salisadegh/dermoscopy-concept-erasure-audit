"""
Control for RQ2: ResNet50 embeddings showed INCOMPLETE LEACE erasure of artifact signal
(post-erasure artifact AUROC still 0.70-0.97), unlike DINOv2/MONET (post-erasure ~0.45-0.53).
Hypothesis: with d=2048 and n_train~1438 per fold, the sample covariance matrix is ill-conditioned
(n < d), so LEACE's covariance estimate is unstable/rank-deficient -> incomplete erasure.
Control: PCA-reduce ResNet50 embeddings to 256 dims (n >> d) before LEACE, re-check erasure completeness.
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
EMB_DIR = Path("../data/embeddings")

image_ids = np.load(EMB_DIR / "pilot_image_ids.npy", allow_pickle=True)
pilot_subset = pd.read_csv("../data/isic2019/pilot_subset.csv").set_index("image").reindex(image_ids).reset_index()
Z_all = pilot_subset[ARTIFACTS].fillna(0).astype(float).values

X_all = np.load(EMB_DIR / "pilot_resnet50.npy").astype(np.float64)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for n_pca in [256, 128]:
    print(f"\n--- ResNet50, PCA to {n_pca} dims, then LEACE ---")
    for art in ["gel_border", "ink", "patches"]:
        y = Z_all[:, ARTIFACTS.index(art)]
        aucs = []
        for tr_idx, te_idx in skf.split(X_all, y):
            X_tr, X_te = X_all[tr_idx], X_all[te_idx]
            pca = PCA(n_components=n_pca, random_state=SEED).fit(X_tr)
            X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te)
            Z_tr = Z_all[tr_idx]
            eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr))
            X_tr_e = eraser(torch.from_numpy(X_tr_p)).numpy()
            X_te_e = eraser(torch.from_numpy(X_te_p)).numpy()
            scaler = StandardScaler().fit(X_tr_e)
            clf = LogisticRegression(max_iter=2000)
            clf.fit(scaler.transform(X_tr_e), y[tr_idx])
            p = clf.predict_proba(scaler.transform(X_te_e))[:, 1]
            aucs.append(roc_auc_score(y[te_idx], p))
        print(f"  {art:12s} post-erasure AUROC={np.mean(aucs):.3f}")
