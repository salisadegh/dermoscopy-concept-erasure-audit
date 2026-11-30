"""
Melanoma-granularity robustness check for the OOD (HAM10000) diagnosis probe.

Motivation (clinical co-author review): the paper reports an in-distribution "malignant"
label that is actually melanoma-only in both the full and deduplicated ISIC-2019
metadata (every ISIC-2019 "Malignant" case is diagnosis_2 == "Malignant melanocytic
proliferations (Melanoma)" - no BCC/SCC/AK cases are present in this merged cohort).
HAM10000's "malignant" label, however, is broader: build_full_ham10000.py defines
MALIGNANT_DX = {"mel", "bcc", "akiec"}, i.e. melanoma + basal cell carcinoma +
actinic keratosis/early SCC. So the main OOD analysis (rq2d_bootstrap_ci_full_dedup_ood.py)
zero-shot-evaluates a melanoma-trained probe against a label that mixes three different
malignancy types on the test side.

This script reruns that same OOD analysis with a melanoma-matched HAM10000 label
(dx == "mel" only, dropping bcc/akiec cases entirely) so the train-side and test-side
definitions of "malignant" agree, and reports whether the main finding (erasure helps
ResNet50 / is neutral for DINOv2 / hurts MONET) is robust to this stricter definition.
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
assert (meta.loc[diag_mask & (meta["benign_malignant"] == "Malignant"), "diagnosis_2"]
        == "Malignant melanocytic proliferations (Melanoma)").all(), "ISIC-2019 malignant label is not melanoma-only as assumed"

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}
HAM_MODELS = {"ResNet50": "ham10000_full_resnet50.npy", "DINOv2-base": "ham10000_full_dinov2.npy", "MONET": "ham10000_full_monet.npy"}
ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
assert (ham_full["image_id"].values == ham_ids_order).all()

# Melanoma-matched label: keep only mel (positive) and the non-malignant classes
# (nv, bkl, vasc, df) as negatives; DROP bcc and akiec entirely so neither side of the
# comparison contains a malignancy type absent from the training label.
keep_mask = ham_full["dx"].isin(["mel", "nv", "bkl", "vasc", "df"]).values
y_ham_mel = (ham_full["dx"] == "mel").astype(int).values
n_dropped = (~keep_mask).sum()
print(f"HAM10000: dropping {n_dropped} bcc/akiec cases (not present in the melanoma-only "
      f"ISIC-2019 training label) -> melanoma-matched test n={keep_mask.sum()} "
      f"({y_ham_mel[keep_mask].sum()} melanoma / {keep_mask.sum()-y_ham_mel[keep_mask].sum()} non-melanoma)")

print("="*70)
print("Melanoma-MATCHED OOD check (HAM10000, mel vs {nv,bkl,vasc,df}; bcc/akiec excluded)")
print("="*70)
rows = []
for model_name, fname in MODELS.items():
    X_tr_full = np.load(EMB_DIR / fname).astype(np.float64)[diag_mask]
    Z_tr_full = Z_all[diag_mask]
    y_tr_full = y_diag_full[diag_mask]
    X_ham_all = np.load(EMB_DIR / HAM_MODELS[model_name]).astype(np.float64)
    X_ham = X_ham_all[keep_mask]
    y_ham = y_ham_mel[keep_mask]
    print(f"\n{model_name}: train n={X_tr_full.shape[0]} (melanoma-only), test n={X_ham.shape[0]} (melanoma-matched)")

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
    d_lo, d_hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    sig = d_lo > 0 or d_hi < 0
    print(f"  pre-erasure  AUROC = {pre_point:.3f}  [95% CI {np.percentile(pre_aucs,2.5):.3f}-{np.percentile(pre_aucs,97.5):.3f}]")
    print(f"  post-erasure AUROC = {post_point:.3f}  [95% CI {np.percentile(post_aucs,2.5):.3f}-{np.percentile(post_aucs,97.5):.3f}]")
    print(f"  delta (post-pre)   = {post_point-pre_point:+.3f}  [95% CI {d_lo:+.3f} to {d_hi:+.3f}]  -> {'SIGNIFICANT' if sig else 'not significant'}")
    rows.append({"model": model_name, "train_n": int(X_tr_full.shape[0]), "test_n": int(n),
                 "test_n_dropped_bcc_akiec": int(n_dropped),
                 "pre_auroc": pre_point, "pre_lo": np.percentile(pre_aucs,2.5), "pre_hi": np.percentile(pre_aucs,97.5),
                 "post_auroc": post_point, "post_lo": np.percentile(post_aucs,2.5), "post_hi": np.percentile(post_aucs,97.5),
                 "delta": post_point-pre_point, "delta_lo": d_lo, "delta_hi": d_hi, "significant": sig})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_melanoma_matched_ood.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_melanoma_matched_ood.csv")
