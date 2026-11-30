#!/usr/bin/env python3
"""
SECTION E of the corrected-cohort (v2) rebuild: clinical operating points (Sec 4.5).
sens@90%spec / spec@95%sens, B (PCA-only) vs C (PCA->LEACE), in-distribution
(grouped CV, melanoma-specific label) and OOD (HAM10000, melanoma-matched,
single-fit zero-shot), all 8 models. Also the ink/gel-border false-negative
subgroup check (in-distribution, grouped CV).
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
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
TARGET_SPEC = 0.90
TARGET_SENS = 0.95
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
full_lesion_ids = meta["lesion_id"].values
diag_lesion_ids = full_lesion_ids[diag_mask]
ink_diag = meta.loc[diag_mask, "ink"].fillna(0).astype(int).values
gelborder_diag = meta.loc[diag_mask, "gel_border"].fillna(0).astype(int).values

ham_ids = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_meta = pd.read_csv("../data/ham10000/ham10000_full.csv")
assert (ham_meta["image_id"].values == ham_ids).all()
y_ham_mel = (ham_meta["dx"] == "mel").astype(int).values
ham_nonmel_malig_mask = ham_meta["dx"].isin(["bcc", "akiec"]).values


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


def sens_at_fixed_spec(y, score, target=TARGET_SPEC):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    ok = spec >= target
    return tpr[ok].max() if ok.any() else np.nan


def spec_at_fixed_sens(y, score, target=TARGET_SENS):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    ok = tpr >= target
    return spec[ok].max() if ok.any() else np.nan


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


def iid_bootstrap_point(y, score, stat_fn, n_boot=N_BOOT, seed=SEED):
    n = len(y)
    rs = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        idx = rs.choice(n, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        v = stat_fn(y[idx], score[idx])
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    if len(vals) == 0:
        return np.nan, np.nan
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def compute_oof_bc_grouped(X_all):
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    n = len(y_diag)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"B": np.zeros(n), "C": np.zeros(n)}
    for tr_idx, te_idx in sgkf.split(X_diag, y_diag, groups=group_id_diag):
        n_comp = min(N_PCA, X_diag[tr_idx].shape[0] - 1, X_diag.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_diag[tr_idx])
        X_tr_p, X_te_p = pca.transform(X_diag[tr_idx]), pca.transform(X_diag[te_idx])
        sc = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_p), y_diag[tr_idx])
        oof["B"][te_idx] = clf.predict_proba(sc.transform(X_te_p))[:, 1]
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c, X_te_c = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
        sc = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_c), y_diag[tr_idx])
        oof["C"][te_idx] = clf.predict_proba(sc.transform(X_te_c))[:, 1]
    return oof, y_diag


def fit_once_bc_external(X_all, X_ham):
    X_diag, Z_diag, y_diag = X_all[diag_mask], Z_all[diag_mask], y_diag_full[diag_mask]
    n_comp = min(N_PCA, X_diag.shape[0] - 1, X_diag.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_diag)
    X_diag_p, X_ham_p = pca.transform(X_diag), pca.transform(X_ham)
    sc_b = StandardScaler().fit(X_diag_p)
    clf_b = LogisticRegression(max_iter=2000, C=1.0).fit(sc_b.transform(X_diag_p), y_diag)
    score_b_ham = clf_b.predict_proba(sc_b.transform(X_ham_p))[:, 1]
    eraser = LeaceEraser.fit(torch.from_numpy(X_diag_p), torch.from_numpy(Z_diag))
    X_diag_c, X_ham_c = eraser(torch.from_numpy(X_diag_p)).numpy(), eraser(torch.from_numpy(X_ham_p)).numpy()
    sc_c = StandardScaler().fit(X_diag_c)
    clf_c = LogisticRegression(max_iter=2000, C=1.0).fit(sc_c.transform(X_diag_c), y_diag)
    score_c_ham = clf_c.predict_proba(sc_c.transform(X_ham_c))[:, 1]
    return score_b_ham, score_c_ham


op_rows = []
fn_rows = []
oof_bc_cache = {}
for model_name, key in MODELS.items():
    print(f"\n=== {model_name} ===", flush=True)
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    X_ham = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)

    oof, y_diag = compute_oof_bc_grouped(X_all)
    oof_bc_cache[model_name] = oof
    score_b_ham, score_c_ham = fit_once_bc_external(X_all, X_ham)
    keep = ~ham_nonmel_malig_mask
    y_ham_use, b_ham_use, c_ham_use = y_ham_mel[keep], score_b_ham[keep], score_c_ham[keep]

    for regime, y_, b_, c_, gid in [
        ("in_distribution", y_diag, oof["B"], oof["C"], group_id_diag),
        ("OOD_melanoma_matched", y_ham_use, b_ham_use, c_ham_use, np.arange(len(y_ham_use))),
    ]:
        for stage, score in [("B_pca_only", b_), ("C_pca_leace", c_)]:
            sens = sens_at_fixed_spec(y_, score)
            spec = spec_at_fixed_sens(y_, score)
            boot_fn = group_bootstrap_point if regime == "in_distribution" else iid_bootstrap_point
            s_lo, s_hi = boot_fn(y_, score, gid, sens_at_fixed_spec) if regime == "in_distribution" else boot_fn(y_, score, sens_at_fixed_spec)
            p_lo, p_hi = boot_fn(y_, score, gid, spec_at_fixed_sens) if regime == "in_distribution" else boot_fn(y_, score, spec_at_fixed_sens)
            print(f"  [{regime:20s}] {stage:14s} sens@90spec={sens:.3f} [{s_lo:.3f},{s_hi:.3f}]  spec@95sens={spec:.3f} [{p_lo:.3f},{p_hi:.3f}]", flush=True)
            op_rows.append(dict(model=model_name, regime=regime, stage=stage, n=len(y_),
                                 sens_at_90spec=sens, sens_lo=s_lo, sens_hi=s_hi,
                                 spec_at_95sens=spec, spec_lo=p_lo, spec_hi=p_hi))
    pd.DataFrame(op_rows).to_csv(RESULTS_DIR / "rq_operating_points_v2.csv", index=False)

print(f"\nSaved -> {RESULTS_DIR / 'rq_operating_points_v2.csv'}", flush=True)

# ---------------- false-negative-by-artifact (ink, gel_border), in-distribution, grouped CV ----------------
print("\n--- false-negative rate by artifact subgroup (ink, gel_border) ---", flush=True)
for model_name in MODELS:
    oof = oof_bc_cache[model_name]
    y_diag_local = y_diag_full[diag_mask]
    for artifact_name, artifact_mask in [("ink", ink_diag), ("gel_border", gelborder_diag)]:
        sub = (y_diag_local == 1) & (artifact_mask == 1)
        n_sub = sub.sum()
        if n_sub < 5:
            continue
        for stage in ["B", "C"]:
            score = oof[stage][sub]
            fn_rate = float((score < 0.5).mean())
            fn_rows.append(dict(model=model_name, artifact=artifact_name, n=int(n_sub), stage=stage, false_negative_rate=fn_rate))
        b_rate = fn_rows[-2]["false_negative_rate"]; c_rate = fn_rows[-1]["false_negative_rate"]
        print(f"  {model_name:16s} {artifact_name:12s} n={n_sub:4d}  FN rate B={b_rate:.3f} C={c_rate:.3f}  (narrowing={b_rate-c_rate:+.3f})", flush=True)
pd.DataFrame(fn_rows).to_csv(RESULTS_DIR / "rq_fn_by_artifact_v2.csv", index=False)
print(f"Saved -> {RESULTS_DIR / 'rq_fn_by_artifact_v2.csv'}", flush=True)
print("SECTION_E_DONE", flush=True)
