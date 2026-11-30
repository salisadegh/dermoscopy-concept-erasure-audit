"""
Melanoma-matched OOD re-analysis, corrected to the dimension-matched B-vs-C baseline.

Critical-review finding: the original rq_melanoma_matched_ood.py compared RAW embeddings
(arm A) against PCA(256)->LEACE (arm C), i.e. Delta = C - A. This is the same
PCA-dimensionality confound that was identified and corrected for the main §4.2/§4.3
erasure-cost comparisons (where the paper now uses B [PCA(256)-only] vs C [PCA(256)->LEACE]
throughout) but was never applied to this melanoma-matched subgroup check, which still used
the original, confounded A-vs-C framing. This script reruns the melanoma-matched OOD check
on the correct B-vs-C baseline, and extends it from the original 3 models to all 8.

HAM10000 is one image per lesion by construction, so no lesion-clustering correction is
needed for the bootstrap here (consistent with the OOD treatment everywhere else in the paper).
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
N_BOOT = 10000
N_PCA = 256
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

MODEL_FILES = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
assert (meta.loc[diag_mask & (meta["benign_malignant"] == "Malignant"), "diagnosis_2"]
        == "Malignant melanocytic proliferations (Melanoma)").all()

ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
assert (ham_full["image_id"].values == ham_ids_order).all()

keep_mask = ham_full["dx"].isin(["mel", "nv", "bkl", "vasc", "df"]).values
y_ham_mel = (ham_full["dx"] == "mel").astype(int).values
n_dropped = int((~keep_mask).sum())
print(f"HAM10000 melanoma-matched test n={int(keep_mask.sum())} "
      f"({int(y_ham_mel[keep_mask].sum())} mel / {int(keep_mask.sum()) - int(y_ham_mel[keep_mask].sum())} non-mel), "
      f"dropped {n_dropped} bcc/akiec")

out_path = RESULTS_DIR / "rq_melanoma_matched_ood_bvc.csv"
done = set()
if out_path.exists():
    prev = pd.read_csv(out_path)
    done = set(prev["model"])
    rows = prev.to_dict("records")
else:
    rows = []

for model_name, key in MODEL_FILES.items():
    if model_name in done:
        print(f"skip {model_name} (already done)")
        continue
    X_tr_full = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)[diag_mask]
    Z_tr_full = Z_all[diag_mask]
    y_tr_full = y_diag_full[diag_mask]
    X_ham_all = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)
    X_ham = X_ham_all[keep_mask]
    y_ham = y_ham_mel[keep_mask]
    print(f"\n{model_name}: train n={X_tr_full.shape[0]} (melanoma-only), test n={X_ham.shape[0]} (melanoma-matched)")

    n_comp = min(N_PCA, X_tr_full.shape[0] - 1, X_tr_full.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_full)
    Xb_tr, Xb_te = pca.transform(X_tr_full), pca.transform(X_ham)  # arm B: PCA-only

    eraser = LeaceEraser.fit(torch.from_numpy(Xb_tr), torch.from_numpy(Z_tr_full))
    Xc_tr = eraser(torch.from_numpy(Xb_tr)).numpy()
    Xc_te = eraser(torch.from_numpy(Xb_te)).numpy()  # arm C: PCA->LEACE

    preds = {}
    for stage, (Xtr, Xte) in {"B_pca_only": (Xb_tr, Xb_te), "C_pca_leace": (Xc_tr, Xc_te)}.items():
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(Xtr), y_tr_full)
        preds[stage] = clf.predict_proba(scaler.transform(Xte))[:, 1]

    n = len(y_ham); idx_all = np.arange(n)
    deltas, b_aucs, c_aucs = [], [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ham[idx])) < 2:
            continue
        a_b = roc_auc_score(y_ham[idx], preds["B_pca_only"][idx])
        a_c = roc_auc_score(y_ham[idx], preds["C_pca_leace"][idx])
        b_aucs.append(a_b); c_aucs.append(a_c); deltas.append(a_c - a_b)
    b_aucs, c_aucs, deltas = map(np.array, (b_aucs, c_aucs, deltas))

    b_point = roc_auc_score(y_ham, preds["B_pca_only"])
    c_point = roc_auc_score(y_ham, preds["C_pca_leace"])
    d_lo, d_hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    sig = d_lo > 0 or d_hi < 0
    print(f"  B (PCA-only)  AUROC = {b_point:.3f}")
    print(f"  C (PCA->LEACE) AUROC = {c_point:.3f}")
    print(f"  delta (C-B)   = {c_point-b_point:+.4f}  [95% CI {d_lo:+.4f} to {d_hi:+.4f}]  -> {'SIGNIFICANT' if sig else 'not significant'}")
    rows.append({"model": model_name, "train_n": int(X_tr_full.shape[0]), "test_n": int(n),
                 "test_n_dropped_bcc_akiec": n_dropped,
                 "B_auroc": b_point, "B_lo": float(np.percentile(b_aucs, 2.5)), "B_hi": float(np.percentile(b_aucs, 97.5)),
                 "C_auroc": c_point, "C_lo": float(np.percentile(c_aucs, 2.5)), "C_hi": float(np.percentile(c_aucs, 97.5)),
                 "delta_CB": c_point - b_point, "delta_CB_lo": d_lo, "delta_CB_hi": d_hi, "significant_CB": sig})
    pd.DataFrame(rows).to_csv(out_path, index=False)

print("\nSaved ->", out_path)
