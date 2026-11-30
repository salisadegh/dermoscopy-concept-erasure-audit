"""
Bootstrap CI for the IN-DISTRIBUTION (ISIC-2019 FULL, n=20,599) diagnosis-probe AUROC,
pre vs post erasure, per model. Uses 5-fold CV out-of-fold predictions, pools them into
one out-of-fold prediction vector per stage, then bootstraps over patients. Also computes
the FM-vs-ResNet50 "advantage" delta with CI, pre and post erasure.
Mirrors rq2e_bootstrap_indistribution.py but on the full dataset.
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

# Bonferroni correction across the family of M=10 significance tests reported in this
# paper's Results (3 in-distribution deltas + 4 FM-vs-ResNet50 advantage tests [this
# script] + 3 external/OOD deltas [rq2d_bootstrap_ci_full_ood.py]). Two-sided
# family-wise alpha=0.05 -> per-test alpha=0.005 -> 99.5% CI (percentiles 0.25/99.75).
M_TESTS = 10
ALPHA = 0.05
ALPHA_CORR = ALPHA / M_TESTS
LO_PCT, HI_PCT = 100 * (ALPHA_CORR / 2), 100 * (1 - ALPHA_CORR / 2)

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}
rows = []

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
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return oof, y_diag

oof_cache = {}
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} (X shape {X_all.shape}) ===")
    oof, y_diag = compute_oof(X_all, Z_all, y_diag_full, diag_mask)
    oof_cache[model_name] = (oof, y_diag)
    n = len(y_diag)
    idx_all = np.arange(n)

    pre_aucs, post_aucs, deltas = [], [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_diag[idx])) < 2:
            continue
        a_pre = roc_auc_score(y_diag[idx], oof["pre_erasure"][idx])
        a_post = roc_auc_score(y_diag[idx], oof["post_erasure_pca256"][idx])
        pre_aucs.append(a_pre); post_aucs.append(a_post); deltas.append(a_post - a_pre)
    pre_aucs, post_aucs, deltas = map(np.array, (pre_aucs, post_aucs, deltas))

    pre_point = roc_auc_score(y_diag, oof["pre_erasure"])
    post_point = roc_auc_score(y_diag, oof["post_erasure_pca256"])
    d_lo, d_hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    d_lo_b, d_hi_b = np.percentile(deltas, LO_PCT), np.percentile(deltas, HI_PCT)
    sig = d_lo > 0 or d_hi < 0
    sig_b = d_lo_b > 0 or d_hi_b < 0
    print(f"  pre  AUROC={pre_point:.3f} [{np.percentile(pre_aucs,2.5):.3f}-{np.percentile(pre_aucs,97.5):.3f}]")
    print(f"  post AUROC={post_point:.3f} [{np.percentile(post_aucs,2.5):.3f}-{np.percentile(post_aucs,97.5):.3f}]")
    print(f"  delta={post_point-pre_point:+.3f} [95% {d_lo:+.3f} to {d_hi:+.3f}] -> {'SIGNIFICANT' if sig else 'not significant'}")
    print(f"         [Bonferroni 99.5% {d_lo_b:+.3f} to {d_hi_b:+.3f}] -> {'SIGNIFICANT' if sig_b else 'not significant'} (m={M_TESTS})")
    rows.append({"model": model_name, "pre_auroc": pre_point, "pre_lo": np.percentile(pre_aucs,2.5), "pre_hi": np.percentile(pre_aucs,97.5),
                 "post_auroc": post_point, "post_lo": np.percentile(post_aucs,2.5), "post_hi": np.percentile(post_aucs,97.5),
                 "delta": post_point-pre_point, "delta_lo": d_lo, "delta_hi": d_hi, "significant": sig,
                 "delta_lo_bonf": d_lo_b, "delta_hi_bonf": d_hi_b, "significant_bonferroni": sig_b})

print("\n" + "="*60)
print("Foundation-model advantage over ResNet50 (paired bootstrap)")
print("="*60)
y_ref = oof_cache["ResNet50"][1]
n = len(y_ref)
idx_all = np.arange(n)
for fm in ["DINOv2-base", "MONET"]:
    adv_pre, adv_post = [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ref[idx])) < 2:
            continue
        a_pre_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["pre_erasure"][idx])
        a_pre_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["pre_erasure"][idx])
        a_post_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["post_erasure_pca256"][idx])
        a_post_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["post_erasure_pca256"][idx])
        adv_pre.append(a_pre_fm - a_pre_rn)
        adv_post.append(a_post_fm - a_post_rn)
    adv_pre, adv_post = np.array(adv_pre), np.array(adv_post)
    pre_lo_b, pre_hi_b = np.percentile(adv_pre, LO_PCT), np.percentile(adv_pre, HI_PCT)
    post_lo_b, post_hi_b = np.percentile(adv_post, LO_PCT), np.percentile(adv_post, HI_PCT)
    sig_pre_b = pre_lo_b > 0 or pre_hi_b < 0
    sig_post_b = post_lo_b > 0 or post_hi_b < 0
    print(f"\n{fm} vs ResNet50:")
    print(f"  advantage PRE erasure  = {np.mean(adv_pre):+.3f} [95% {np.percentile(adv_pre,2.5):+.3f} to {np.percentile(adv_pre,97.5):+.3f}]"
          f"  [Bonferroni 99.5% {pre_lo_b:+.3f} to {pre_hi_b:+.3f}] -> {'SIGNIFICANT' if sig_pre_b else 'not significant'}")
    print(f"  advantage POST erasure = {np.mean(adv_post):+.3f} [95% {np.percentile(adv_post,2.5):+.3f} to {np.percentile(adv_post,97.5):+.3f}]"
          f"  [Bonferroni 99.5% {post_lo_b:+.3f} to {post_hi_b:+.3f}] -> {'SIGNIFICANT' if sig_post_b else 'not significant'}")
    rows.append({"model": fm, "advantage_pre": np.mean(adv_pre), "advantage_pre_lo": np.percentile(adv_pre,2.5), "advantage_pre_hi": np.percentile(adv_pre,97.5),
                 "advantage_post": np.mean(adv_post), "advantage_post_lo": np.percentile(adv_post,2.5), "advantage_post_hi": np.percentile(adv_post,97.5),
                 "advantage_pre_lo_bonf": pre_lo_b, "advantage_pre_hi_bonf": pre_hi_b, "advantage_pre_sig_bonf": sig_pre_b,
                 "advantage_post_lo_bonf": post_lo_b, "advantage_post_hi_bonf": post_hi_b, "advantage_post_sig_bonf": sig_post_b})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq2_indist_bootstrap_ci_full_dedup.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq2_indist_bootstrap_ci_full_dedup.csv")
