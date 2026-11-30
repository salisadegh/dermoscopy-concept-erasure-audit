#!/usr/bin/env python3
"""
SECTION B of the corrected-cohort (v2) rebuild: artifact decodability (Sec 4.1).
Pre-erasure (raw embeddings) and post-erasure (PCA(256)->LEACE residual) linear
probe AUROC, all 8 models x 7 artifacts, plus a malignancy-diagnosis baseline probe.
All under true lesion-grouped CV (StratifiedGroupKFold), consistent with the rest
of this paper's primary methodology. Run after (or independently of) Section A --
only needs the shared setup, not Section A's Table-2 outputs.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

MODELS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}

print("Loading corrected (v2) cohort...", flush=True)
image_ids = np.load(EMB_DIR / "dedup_v2_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup_v2_with_lesion.csv")
assert (meta["image"].values == image_ids).all()

Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
full_lesion_ids = meta["lesion_id"].values
diag_lesion_ids = full_lesion_ids[diag_mask]


def build_true_group_ids(lesion_ids):
    n = len(lesion_ids)
    group_id = np.arange(n)
    lesion_to_first_pos = {}
    for i, lid in enumerate(lesion_ids):
        if pd.isna(lid):
            continue
        if lid not in lesion_to_first_pos:
            lesion_to_first_pos[lid] = i
        else:
            group_id[i] = lesion_to_first_pos[lid]
    return group_id


group_id_diag = build_true_group_ids(diag_lesion_ids)
group_id_full = build_true_group_ids(full_lesion_ids)
print(f"Diagnosis-labelled: {len(diag_lesion_ids)} images, {len(np.unique(group_id_diag))} clusters", flush=True)
print(f"Full cohort: {len(full_lesion_ids)} images, {len(np.unique(group_id_full))} clusters", flush=True)


def group_bootstrap_point(y, score, group_id, stat_fn, n_boot=N_BOOT, seed=SEED):
    unique_groups = np.unique(group_id)
    g2p = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        sg = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([g2p[g] for g in sg])
        if len(np.unique(y[idx])) < 2:
            continue
        v = stat_fn(y[idx], score[idx])
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    if len(vals) == 0:
        return np.nan, np.nan
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


# ---------------- pre-erasure decodability (full cohort, raw embeddings) ----------------
print("\n" + "=" * 70 + "\nPre-erasure decodability (full cohort)\n" + "=" * 70, flush=True)
pre_rows = []
for model_name, key in MODELS.items():
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    print(f"\n=== {model_name} (X shape {X_all.shape}) ===", flush=True)
    for artifact in ARTIFACTS:
        y = meta[artifact].fillna(0).astype(int).values
        if y.sum() < 10 or y.sum() > len(y) - 10:
            pre_rows.append(dict(model=model_name, target=artifact, n_pos=int(y.sum()), auroc=np.nan, note="skipped"))
            continue
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        oof = np.zeros(len(y))
        for tr_idx, te_idx in sgkf.split(X_all, y, groups=group_id_full):
            sc = StandardScaler().fit(X_all[tr_idx])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_all[tr_idx]), y[tr_idx])
            oof[te_idx] = clf.predict_proba(sc.transform(X_all[te_idx]))[:, 1]
        auc = roc_auc_score(y, oof)
        print(f"  {artifact:12s} n_pos={int(y.sum()):5d}  AUROC={auc:.3f}", flush=True)
        pre_rows.append(dict(model=model_name, target=artifact, n_pos=int(y.sum()), auroc=auc, note=""))
    # diagnosis baseline (on diag-labelled subset)
    y = y_diag_full[diag_mask]
    Xd = X_all[diag_mask]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr_idx, te_idx in sgkf.split(Xd, y, groups=group_id_diag):
        sc = StandardScaler().fit(Xd[tr_idx])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xd[tr_idx]), y[tr_idx])
        oof[te_idx] = clf.predict_proba(sc.transform(Xd[te_idx]))[:, 1]
    auc = roc_auc_score(y, oof)
    print(f"  {'DIAGNOSIS':12s} n_pos={int(y.sum()):5d}  AUROC={auc:.3f}", flush=True)
    pre_rows.append(dict(model=model_name, target="DIAGNOSIS(malignant)", n_pos=int(y.sum()), auroc=auc, note=""))
    pd.DataFrame(pre_rows).to_csv(RESULTS_DIR / "rq1_decodability_pre_erasure_v2.csv", index=False)
print(f"\nSaved -> {RESULTS_DIR / 'rq1_decodability_pre_erasure_v2.csv'}", flush=True)

# ---------------- post-erasure decodability (diagnosis-labelled subset, PCA+LEACE residual) ----------------
print("\n" + "=" * 70 + "\nPost-erasure residual decodability (diagnosis-labelled subset)\n" + "=" * 70, flush=True)
post_rows = []
for model_name, key in MODELS.items():
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    n = len(y_diag)
    print(f"\n=== {model_name} ===", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    # fit PCA+LEACE per fold once, re-probe each artifact on the erased OOF embeddings
    oof_erased = np.zeros((n, X_diag.shape[1] if False else min(N_PCA, X_diag.shape[1])))
    fold_assign = np.zeros(n, dtype=int)
    erased_full = np.zeros((n, min(N_PCA, X_diag.shape[1])))
    for fi, (tr_idx, te_idx) in enumerate(sgkf.split(X_diag, y_diag, groups=group_id_diag)):
        n_comp = min(N_PCA, X_diag[tr_idx].shape[0] - 1, X_diag.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_diag[tr_idx])
        X_tr_p, X_te_p = pca.transform(X_diag[tr_idx]), pca.transform(X_diag[te_idx])
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        erased_full[te_idx, :n_comp] = X_te_c
        fold_assign[te_idx] = fi
    for artifact in ARTIFACTS:
        y = Z_diag[:, ARTIFACTS.index(artifact)].astype(int)
        if y.sum() < 10 or y.sum() > len(y) - 10:
            post_rows.append(dict(model=model_name, target=artifact, n_pos=int(y.sum()), auroc=np.nan, note="skipped"))
            continue
        # re-probe on the erased embeddings using a fresh grouped CV (nested is expensive; use same outer folds)
        oof = np.zeros(len(y))
        for fi in np.unique(fold_assign):
            te_idx = np.where(fold_assign == fi)[0]
            tr_idx = np.where(fold_assign != fi)[0]
            if y[tr_idx].sum() < 2 or (len(y[tr_idx]) - y[tr_idx].sum()) < 2:
                oof[te_idx] = 0.5
                continue
            sc = StandardScaler().fit(erased_full[tr_idx])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(erased_full[tr_idx]), y[tr_idx])
            oof[te_idx] = clf.predict_proba(sc.transform(erased_full[te_idx]))[:, 1]
        auc = roc_auc_score(y, oof)
        print(f"  {artifact:12s} n_pos={int(y.sum()):5d}  post-erasure AUROC={auc:.3f}", flush=True)
        post_rows.append(dict(model=model_name, target=artifact, n_pos=int(y.sum()), auroc=auc, note=""))
    pd.DataFrame(post_rows).to_csv(RESULTS_DIR / "rq1_decodability_post_erasure_v2.csv", index=False)
print(f"\nSaved -> {RESULTS_DIR / 'rq1_decodability_post_erasure_v2.csv'}", flush=True)
print("SECTION_B_DONE", flush=True)
