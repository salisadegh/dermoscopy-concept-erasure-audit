"""
Bootstrap CIs for the OOD claim at FULL SCALE ON BOTH SIDES: diagnosis probe trained
on the full ISIC-2019 diagnosis subset (n=19,731), evaluated zero-shot on the FULL,
one-image-per-lesion HAM10000 external cohort (n=7,470 independent lesions; ~9.3x
larger and de-duplicated vs. the earlier n=800 stratified sample). Mirrors
rq2d_bootstrap_ci_full.py but swaps in the expanded external test set.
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

# Bonferroni correction across the family of M=10 significance tests reported in this
# paper (see rq2e_bootstrap_indistribution_full.py for the full enumeration). Two-sided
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
HAM_MODELS = {"ResNet50": "ham10000_full_resnet50.npy", "DINOv2-base": "ham10000_full_dinov2.npy", "MONET": "ham10000_full_monet.npy"}
ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
assert (ham_full["image_id"].values == ham_ids_order).all()
y_ham = ham_full["malignant"].astype(int).values

print("="*70)
print(f"OOD (HAM10000 FULL, n={len(y_ham)} one-image-per-lesion) bootstrap CIs,")
print("trained on FULL ISIC-2019 (n=19,731 diagnosis-labelled)")
print("="*70)
ood_rows = []
for model_name, fname in MODELS.items():
    X_tr_full = np.load(EMB_DIR / fname).astype(np.float64)[diag_mask]
    Z_tr_full = Z_all[diag_mask]
    y_tr_full = y_diag_full[diag_mask]
    X_ham = np.load(EMB_DIR / HAM_MODELS[model_name]).astype(np.float64)
    print(f"\n{model_name}: train n={X_tr_full.shape[0]}, test n={X_ham.shape[0]}")

    preds = {}
    for stage in ["pre_erasure", "post_erasure_pca256"]:
        if stage == "pre_erasure":
            X_tr, X_te = X_tr_full, X_ham
        else:
            n_comp = min(N_PCA, X_tr_full.shape[0] - 1, X_tr_full.shape[1])
            pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_full)
            X_tr_p, X_te_p = pca.transform(X_tr_full), pca.transform(X_ham)
            eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr_full))
            X_tr = eraser(torch.from_numpy(X_tr_p)).numpy()
            X_te = eraser(torch.from_numpy(X_te_p)).numpy()
        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr), y_tr_full)
        preds[stage] = clf.predict_proba(scaler.transform(X_te))[:, 1]

    n = len(y_ham); idx_all = np.arange(n)
    deltas, pre_aucs, post_aucs = [], [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ham[idx])) < 2:
            continue
        a_pre = roc_auc_score(y_ham[idx], preds["pre_erasure"][idx])
        a_post = roc_auc_score(y_ham[idx], preds["post_erasure_pca256"][idx])
        pre_aucs.append(a_pre); post_aucs.append(a_post); deltas.append(a_post - a_pre)
    pre_aucs, post_aucs, deltas = map(np.array, (pre_aucs, post_aucs, deltas))

    pre_point = roc_auc_score(y_ham, preds["pre_erasure"])
    post_point = roc_auc_score(y_ham, preds["post_erasure_pca256"])
    print(f"  pre-erasure  AUROC = {pre_point:.3f}  [95% CI {np.percentile(pre_aucs,2.5):.3f}-{np.percentile(pre_aucs,97.5):.3f}]")
    print(f"  post-erasure AUROC = {post_point:.3f}  [95% CI {np.percentile(post_aucs,2.5):.3f}-{np.percentile(post_aucs,97.5):.3f}]")
    d_lo, d_hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    d_lo_b, d_hi_b = np.percentile(deltas, LO_PCT), np.percentile(deltas, HI_PCT)
    sig = "SIGNIFICANT (CI excludes 0)" if (d_lo > 0 or d_hi < 0) else "not significant (CI includes 0)"
    sig_b = d_lo_b > 0 or d_hi_b < 0
    print(f"  delta (post-pre)   = {post_point-pre_point:+.3f}  [95% CI {d_lo:+.3f} to {d_hi:+.3f}]  -> {sig}")
    print(f"                       [Bonferroni 99.5% CI {d_lo_b:+.3f} to {d_hi_b:+.3f}] -> {'SIGNIFICANT' if sig_b else 'not significant'} (m={M_TESTS})")
    ood_rows.append({"model": model_name, "train_n": int(X_tr_full.shape[0]), "test_n": int(n), "pre_auroc": pre_point, "pre_lo": np.percentile(pre_aucs,2.5), "pre_hi": np.percentile(pre_aucs,97.5),
                      "post_auroc": post_point, "post_lo": np.percentile(post_aucs,2.5), "post_hi": np.percentile(post_aucs,97.5),
                      "delta": post_point-pre_point, "delta_lo": d_lo, "delta_hi": d_hi, "significant": d_lo>0 or d_hi<0,
                      "delta_lo_bonf": d_lo_b, "delta_hi_bonf": d_hi_b, "significant_bonferroni": sig_b})

pd.DataFrame(ood_rows).to_csv(RESULTS_DIR / "rq2_ood_bootstrap_ci_full_dedup_ood.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq2_ood_bootstrap_ci_full_dedup_ood.csv")
