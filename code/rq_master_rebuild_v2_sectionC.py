#!/usr/bin/env python3
"""
SECTION C of the corrected-cohort (v2) rebuild: external (HAM10000) validation (Sec 4.3).
Fits PCA/LEACE/probe ONCE on the full corrected in-distribution diagnosis-labelled
cohort (no CV split -- this is zero-shot transfer to a genuinely external cohort),
then evaluates on the unchanged 7,470-image HAM10000 cohort. Naive A-vs-C and
dimension-matched B-vs-C, all 8 models; melanoma-matched version (excludes HAM's
bcc/akiec cases, since the in-distribution label is melanoma-only).
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

SEED = 42
N_PCA = 256
N_BOOT = 2000
ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

MODELS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}

meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup_v2_with_lesion.csv")
image_ids = np.load(EMB_DIR / "dedup_v2_image_ids.npy", allow_pickle=True)
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

ham_ids = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_meta = pd.read_csv("../data/ham10000/ham10000_full.csv")
assert (ham_meta["image_id"].values == ham_ids).all()
y_ham_broad = ham_meta["malignant"].values.astype(int)
y_ham_mel = (ham_meta["dx"] == "mel").astype(int).values
ham_nonmel_malig_mask = ham_meta["dx"].isin(["bcc", "akiec"]).values


def iid_bootstrap_delta(y, a, b, n_boot=N_BOOT, seed=SEED):
    n = len(y)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rs.choice(n, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        d = roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx])
        if np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


rows = []
rows_mel = []
for model_name, key in MODELS.items():
    print(f"\n=== {model_name} ===", flush=True)
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    X_ham = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)

    # A: raw
    sc_a = StandardScaler().fit(X_diag)
    clf_a = LogisticRegression(max_iter=2000, C=1.0).fit(sc_a.transform(X_diag), y_diag)
    score_a_ham = clf_a.predict_proba(sc_a.transform(X_ham))[:, 1]

    # PCA(256)
    n_comp = min(N_PCA, X_diag.shape[0] - 1, X_diag.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_diag)
    X_diag_p = pca.transform(X_diag)
    X_ham_p = pca.transform(X_ham)

    # B: PCA-only
    sc_b = StandardScaler().fit(X_diag_p)
    clf_b = LogisticRegression(max_iter=2000, C=1.0).fit(sc_b.transform(X_diag_p), y_diag)
    score_b_ham = clf_b.predict_proba(sc_b.transform(X_ham_p))[:, 1]

    # C: PCA + LEACE
    eraser = LeaceEraser.fit(torch.from_numpy(X_diag_p), torch.from_numpy(Z_diag))
    X_diag_c = eraser(torch.from_numpy(X_diag_p)).numpy()
    X_ham_c = eraser(torch.from_numpy(X_ham_p)).numpy()
    sc_c = StandardScaler().fit(X_diag_c)
    clf_c = LogisticRegression(max_iter=2000, C=1.0).fit(sc_c.transform(X_diag_c), y_diag)
    score_c_ham = clf_c.predict_proba(sc_c.transform(X_ham_c))[:, 1]

    for label, y_ham, tag in [("broad", y_ham_broad, "naive_broad"), ("melanoma_only", y_ham_mel, "melanoma_matched")]:
        if label == "melanoma_only":
            keep = ~ham_nonmel_malig_mask
            y_use = y_ham[keep]
            a_use, b_use, c_use = score_a_ham[keep], score_b_ham[keep], score_c_ham[keep]
        else:
            y_use, a_use, b_use, c_use = y_ham, score_a_ham, score_b_ham, score_c_ham
        auc_a, auc_b, auc_c = roc_auc_score(y_use, a_use), roc_auc_score(y_use, b_use), roc_auc_score(y_use, c_use)
        ca_lo, ca_hi, ca_sig = iid_bootstrap_delta(y_use, a_use, c_use)
        cb_lo, cb_hi, cb_sig = iid_bootstrap_delta(y_use, b_use, c_use)
        print(f"  [{tag:16s} n={len(y_use):5d}] A={auc_a:.4f} B={auc_b:.4f} C={auc_c:.4f}  "
              f"ΔC-A(naive)={auc_c-auc_a:+.4f} [{ca_lo:+.4f},{ca_hi:+.4f}] sig={ca_sig}  "
              f"ΔC-B(dim-matched)={auc_c-auc_b:+.4f} [{cb_lo:+.4f},{cb_hi:+.4f}] sig={cb_sig}", flush=True)
        row = dict(model=model_name, regime=tag, n=len(y_use), A=auc_a, B=auc_b, C=auc_c,
                   delta_C_minus_A_naive=auc_c - auc_a, ca_lo=ca_lo, ca_hi=ca_hi, ca_sig=ca_sig,
                   delta_C_minus_B=auc_c - auc_b, cb_lo=cb_lo, cb_hi=cb_hi, cb_sig=cb_sig)
        (rows if label == "broad" else rows_mel).append(row)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_external_ood_broad_v2.csv", index=False)
    pd.DataFrame(rows_mel).to_csv(RESULTS_DIR / "rq_external_ood_melanoma_matched_v2.csv", index=False)

print(f"\nSaved -> {RESULTS_DIR / 'rq_external_ood_broad_v2.csv'}", flush=True)
print(f"Saved -> {RESULTS_DIR / 'rq_external_ood_melanoma_matched_v2.csv'}", flush=True)
print("SECTION_C_DONE", flush=True)
