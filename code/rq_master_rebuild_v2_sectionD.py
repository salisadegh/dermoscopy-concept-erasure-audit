#!/usr/bin/env python3
"""
SECTION D of the corrected-cohort (v2) rebuild: non-linear (MLP) probe control (Sec 4.4).
Dimension-matched, true Grouped CV, ResNet50/DINOv2-base/MONET, 3 seeds.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT_PRIMARY = 2000
N_BOOT_STABILITY = 500
ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

MLP_MODELS = {"ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet"}

meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup_v2_with_lesion.csv")
image_ids = np.load(EMB_DIR / "dedup_v2_image_ids.npy", allow_pickle=True)
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
full_lesion_ids = meta["lesion_id"].values
diag_lesion_ids = full_lesion_ids[diag_mask]


def build_true_group_ids(lesion_ids):
    n = len(lesion_ids)
    group_id = np.arange(n)
    seen = {}
    for i, lid in enumerate(lesion_ids):
        if pd.isna(lid):
            continue
        if lid not in seen:
            seen[lid] = i
        else:
            group_id[i] = seen[lid]
    return group_id


group_id_diag = build_true_group_ids(diag_lesion_ids)


def mlp_clf(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=seed)


def compute_oof_mlp(X_all, mlp_seed):
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    n = len(y_diag)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"pre": np.zeros(n), "post": np.zeros(n)}
    for tr_idx, te_idx in sgkf.split(X_diag, y_diag, groups=group_id_diag):
        n_comp = min(N_PCA, X_diag[tr_idx].shape[0] - 1, X_diag.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_diag[tr_idx])
        X_tr_p, X_te_p = pca.transform(X_diag[tr_idx]), pca.transform(X_diag[te_idx])
        for stage in oof:
            if stage == "post":
                eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
                X_tr, X_te = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
            else:
                X_tr, X_te = X_tr_p, X_te_p
            sc = StandardScaler().fit(X_tr)
            clf = mlp_clf(mlp_seed).fit(sc.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(sc.transform(X_te))[:, 1]
    return oof, y_diag


def group_bootstrap_delta(y, a, b, group_id, n_boot, seed=SEED):
    unique_groups = np.unique(group_id)
    g2p = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        sg = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([g2p[g] for g in sg])
        if len(np.unique(y[idx])) < 2:
            continue
        d = roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx])
        if np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    if len(deltas) == 0:
        return np.nan, np.nan, False
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


rows = []
for seed_label, mlp_seed, n_boot in [("seed42", 42, N_BOOT_PRIMARY), ("seed7", 7, N_BOOT_STABILITY), ("seed123", 123, N_BOOT_STABILITY)]:
    print(f"\n--- MLP seed={mlp_seed} ---", flush=True)
    oof_cache = {}
    for model_name, key in MLP_MODELS.items():
        X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
        oof, y_diag = compute_oof_mlp(X_all, mlp_seed)
        oof_cache[model_name] = (oof, y_diag)

    y_ref = oof_cache["ResNet50"][1]
    for model_name in MLP_MODELS:
        oof = oof_cache[model_name][0]
        pre, post = roc_auc_score(y_ref, oof["pre"]), roc_auc_score(y_ref, oof["post"])
        lo, hi, sig = group_bootstrap_delta(y_ref, oof["pre"], oof["post"], group_id_diag, n_boot)
        print(f"  [{seed_label}] {model_name}: pre={pre:.3f} post={post:.3f} delta={post-pre:+.3f} [{lo:+.3f},{hi:+.3f}] sig={sig}", flush=True)
        rows.append(dict(seed_label=seed_label, model=model_name, pre_auroc=pre, post_auroc=post,
                          delta=post - pre, delta_lo=lo, delta_hi=hi, significant=sig))

    unique_groups = np.unique(group_id_diag)
    g2p = {g: np.where(group_id_diag == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    for fm in ["DINOv2-base", "MONET"]:
        rs = np.random.RandomState(SEED)
        adv_pre_l, adv_post_l, shrink_l = [], [], []
        for _ in range(n_boot):
            sg = rs.choice(unique_groups, size=n_groups, replace=True)
            idx = np.concatenate([g2p[g] for g in sg])
            if len(np.unique(y_ref[idx])) < 2:
                continue
            ap = roc_auc_score(y_ref[idx], oof_cache[fm][0]["pre"][idx]) - roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["pre"][idx])
            apo = roc_auc_score(y_ref[idx], oof_cache[fm][0]["post"][idx]) - roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["post"][idx])
            adv_pre_l.append(ap); adv_post_l.append(apo); shrink_l.append(ap - apo)
        adv_pre_l, adv_post_l, shrink_l = map(np.array, (adv_pre_l, adv_post_l, shrink_l))
        s_lo, s_hi = np.percentile(shrink_l, 2.5), np.percentile(shrink_l, 97.5)
        sig = s_lo > 0 or s_hi < 0
        print(f"  [{seed_label}] {fm} vs ResNet50: adv_pre={np.mean(adv_pre_l):+.3f} adv_post={np.mean(adv_post_l):+.3f} "
              f"shrinkage={np.mean(shrink_l):+.3f} [{s_lo:+.3f},{s_hi:+.3f}] sig={sig}", flush=True)
        rows.append(dict(seed_label=seed_label, model=f"{fm}_advantage",
                          advantage_pre=np.mean(adv_pre_l), advantage_post=np.mean(adv_post_l),
                          shrinkage=np.mean(shrink_l), shrinkage_lo=s_lo, shrinkage_hi=s_hi, shrinkage_sig=sig))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq2g_mlp_control_v2.csv", index=False)

print(f"\nSaved -> {RESULTS_DIR / 'rq2g_mlp_control_v2.csv'}", flush=True)
print("SECTION_D_DONE", flush=True)
