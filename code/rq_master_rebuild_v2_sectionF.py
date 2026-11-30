#!/usr/bin/env python3
"""
SECTION F of the corrected-cohort (v2) rebuild: calibration + DCA (Sec 4.6).
Brier score, ECE, Cox calibration slope/intercept, DCA net benefit at 5/10/20%,
B (PCA-only) vs C (PCA->LEACE), in-distribution (grouped CV) and OOD
(melanoma-matched HAM10000, single-fit zero-shot), all 8 models.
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
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
N_ECE_BINS = 10
DCA_THRESHOLDS = [0.05, 0.10, 0.20]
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


def ece(y_true, y_prob, n_bins=N_ECE_BINS):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(y_prob, bins[1:-1], right=True)
    total = len(y_true)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += (m.sum() / total) * abs(y_true[m].mean() - y_prob[m].mean())
    return e


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def cox_calibration(y_true, y_prob):
    x = logit(y_prob).reshape(-1, 1)
    clf = LogisticRegression(max_iter=1000, C=1e6, tol=1e-3).fit(x, y_true)
    return float(clf.intercept_[0]), float(clf.coef_[0, 0])


def net_benefit_at(y_true, y_prob, pt):
    n = len(y_true)
    pred_pos = y_prob >= pt
    tp = int(((pred_pos) & (y_true == 1)).sum())
    fp = int(((pred_pos) & (y_true == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1 - pt))


def treat_all_net_benefit(y_true, pt):
    prevalence = y_true.mean()
    return prevalence - (1 - prevalence) * (pt / (1 - pt))


def group_bootstrap_delta(y, a, b, group_id, stat_fn, n_boot=N_BOOT, seed=SEED):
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
        d = stat_fn(y[idx], a[idx], b[idx])
        if d is not None and np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    if len(deltas) == 0:
        return np.nan, np.nan, False
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


def iid_bootstrap_delta(y, a, b, stat_fn, n_boot=N_BOOT, seed=SEED):
    n = len(y)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rs.choice(n, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        d = stat_fn(y[idx], a[idx], b[idx])
        if d is not None and np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    if len(deltas) == 0:
        return np.nan, np.nan, False
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


def brier_delta_fn(y, a, b):
    return brier_score_loss(y, b) - brier_score_loss(y, a)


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
    score_b = clf_b.predict_proba(sc_b.transform(X_ham_p))[:, 1]
    eraser = LeaceEraser.fit(torch.from_numpy(X_diag_p), torch.from_numpy(Z_diag))
    X_diag_c, X_ham_c = eraser(torch.from_numpy(X_diag_p)).numpy(), eraser(torch.from_numpy(X_ham_p)).numpy()
    sc_c = StandardScaler().fit(X_diag_c)
    clf_c = LogisticRegression(max_iter=2000, C=1.0).fit(sc_c.transform(X_diag_c), y_diag)
    score_c = clf_c.predict_proba(sc_c.transform(X_ham_c))[:, 1]
    return score_b, score_c


calib_rows = []
for model_name, key in MODELS.items():
    print(f"\n=== {model_name} ===", flush=True)
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    X_ham = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)

    oof, y_diag = compute_oof_bc_grouped(X_all)
    score_b_ham, score_c_ham = fit_once_bc_external(X_all, X_ham)
    keep = ~ham_nonmel_malig_mask
    y_ham_use, b_ham_use, c_ham_use = y_ham_mel[keep], score_b_ham[keep], score_c_ham[keep]

    for regime, y_, b_, c_, gid, boot_fn in [
        ("in_distribution", y_diag, oof["B"], oof["C"], group_id_diag, group_bootstrap_delta),
        ("OOD_melanoma_matched", y_ham_use, b_ham_use, c_ham_use, None, iid_bootstrap_delta),
    ]:
        brier_b, brier_c = brier_score_loss(y_, b_), brier_score_loss(y_, c_)
        ece_b, ece_c = ece(y_, b_), ece(y_, c_)
        if regime == "in_distribution":
            d_lo, d_hi, sig = boot_fn(y_, b_, c_, gid, brier_delta_fn)
        else:
            d_lo, d_hi, sig = boot_fn(y_, b_, c_, brier_delta_fn)
        a_b, s_b = cox_calibration(y_, b_)
        a_c, s_c = cox_calibration(y_, c_)
        nb_all = {f"treat_all_nb_{int(pt*100)}pct": treat_all_net_benefit(y_, pt) for pt in DCA_THRESHOLDS}
        nb_b = {f"B_nb_{int(pt*100)}pct": net_benefit_at(y_, b_, pt) for pt in DCA_THRESHOLDS}
        nb_c = {f"C_nb_{int(pt*100)}pct": net_benefit_at(y_, c_, pt) for pt in DCA_THRESHOLDS}
        print(f"  [{regime:20s}] Brier B={brier_b:.4f} C={brier_c:.4f} (Δ={brier_c-brier_b:+.4f} [{d_lo:+.4f},{d_hi:+.4f}] sig={sig})  "
              f"slope B={s_b:.3f} C={s_c:.3f}", flush=True)
        calib_rows.append(dict(model=model_name, regime=regime, n=len(y_),
                                brier_B=brier_b, brier_C=brier_c, delta_brier=brier_c - brier_b,
                                delta_brier_lo=d_lo, delta_brier_hi=d_hi, delta_brier_sig=sig,
                                ece_B=ece_b, ece_C=ece_c, alpha_B=a_b, slope_B=s_b, alpha_C=a_c, slope_C=s_c,
                                **nb_all, **nb_b, **nb_c))
    pd.DataFrame(calib_rows).to_csv(RESULTS_DIR / "rq_calibration_dca_v2.csv", index=False)

print(f"\nSaved -> {RESULTS_DIR / 'rq_calibration_dca_v2.csv'}", flush=True)
print("SECTION_F_DONE", flush=True)
