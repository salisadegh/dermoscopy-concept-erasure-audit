"""
Closes two reviewer gaps for the LINEAR probe (logistic regression) results in §4.2:

1. The abstract/§4.2 say the foundation-model advantage "shrinks by roughly half" after
   erasure, but no test has verified that the SHRINKAGE ITSELF (advantage_pre - advantage_post)
   is statistically different from zero -- only that each endpoint individually is
   significant. This script adds that paired-bootstrap test.

Reuses the exact same OOF-generation protocol as rq2e_bootstrap_indistribution_full.py
(pre-erasure: raw embeddings; post-erasure: PCA(256) -> LEACE, fit on train fold only).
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

def compute_oof(X_all, Z_all_, y_diag_full_, diag_mask_):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"pre_erasure": np.zeros(n), "post_erasure_pca256": np.zeros(n)}
    for tr_idx, te_idx in skf.split(X_diag, y_diag):
        for stage in oof:
            X_tr, X_te = X_diag[tr_idx], X_diag[te_idx]
            if stage == "post_erasure_pca256":
                n_comp = min(N_PCA, X_tr.shape[0] - 1, X_tr.shape[1])
                pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr)
                X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te)
                eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
                X_tr, X_te = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return oof, y_diag

oof_cache = {}
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"=== {model_name} (linear probe, X shape {X_all.shape}) ===")
    oof, y_diag = compute_oof(X_all, Z_all, y_diag_full, diag_mask)
    oof_cache[model_name] = (oof, y_diag)
    pre_point = roc_auc_score(y_diag, oof["pre_erasure"])
    post_point = roc_auc_score(y_diag, oof["post_erasure_pca256"])
    print(f"  pre={pre_point:.3f} post={post_point:.3f} (sanity check vs rq2e_bootstrap_indistribution_full.py)")

print("\n" + "=" * 70)
print("Advantage SHRINKAGE significance (advantage_pre - advantage_post), paired bootstrap")
print("=" * 70)
y_ref = oof_cache["ResNet50"][1]
n = len(y_ref)
idx_all = np.arange(n)
rows = []
for fm in ["DINOv2-base", "MONET"]:
    adv_pre, adv_post, shrink = [], [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ref[idx])) < 2:
            continue
        a_pre_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["pre_erasure"][idx])
        a_pre_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["pre_erasure"][idx])
        a_post_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["post_erasure_pca256"][idx])
        a_post_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["post_erasure_pca256"][idx])
        ap, apo = a_pre_fm - a_pre_rn, a_post_fm - a_post_rn
        adv_pre.append(ap); adv_post.append(apo); shrink.append(ap - apo)
    adv_pre, adv_post, shrink = map(np.array, (adv_pre, adv_post, shrink))
    lo, hi = np.percentile(shrink, 2.5), np.percentile(shrink, 97.5)
    sig = lo > 0 or hi < 0
    print(f"\n{fm} vs ResNet50:")
    print(f"  advantage_pre  = {np.mean(adv_pre):+.3f}")
    print(f"  advantage_post = {np.mean(adv_post):+.3f}")
    print(f"  shrinkage (pre-post) = {np.mean(shrink):+.3f} [95% CI {lo:+.3f} to {hi:+.3f}] -> {'SIGNIFICANT' if sig else 'not significant'}")
    rows.append({"comparison": f"{fm} vs ResNet50", "advantage_pre": np.mean(adv_pre), "advantage_post": np.mean(adv_post),
                 "shrinkage": np.mean(shrink), "shrinkage_lo": lo, "shrinkage_hi": hi, "significant": sig})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq2f_linear_advantage_shrinkage_dedup.csv", index=False)
print("\nSaved -> ../results/rq2f_linear_advantage_shrinkage_dedup.csv")
