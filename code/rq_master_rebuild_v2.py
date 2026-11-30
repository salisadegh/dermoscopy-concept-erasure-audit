#!/usr/bin/env python3
"""
Full re-computation of this paper's core numeric results on the CORRECTED,
HAM10000-leakage-free deduplicated in-distribution cohort (v2, n=11,516;
diagnosis-labelled subset n=10,778; see build_dedup_isic2019_v2_full_ham_check.py
for why the previous n=13,717 cohort still contained 2,201 HAM10000-origin images).

Covers (all under true lesion-grouped CV, StratifiedGroupKFold on official ISIC
lesion_id, as established as this paper's primary methodology):
  A. Core 4-arm (A/B/C/D) in-distribution erasure-cost comparison, all 8 models
     (Table 2): grouped CV (primary) + ungrouped sensitivity check; naive Delta C-A;
     advantage shrinkage (DINOv2/MONET vs ResNet50).
  B. Artifact decodability (Sec 4.1): pre-erasure (raw embeddings) and post-erasure
     (PCA+LEACE residual), all 8 models x 7 artifacts + diagnosis baseline.
  C. External (HAM10000) validation (Sec 4.3): naive A-vs-C and dimension-matched
     B-vs-C, zero-shot, all 8 models. Melanoma-matched version (excl. bcc/akiec).
  D. Non-linear MLP probe control (Sec 4.4): dimension-matched, grouped CV,
     ResNet50/DINOv2-base/MONET, 3 seeds.
  E. Clinical operating points (Sec 4.5): sens@90%spec / spec@95%sens, B vs C,
     in-distribution (grouped CV, melanoma-matched) and OOD (HAM10000,
     melanoma-matched), all 8 models.
  F. Calibration + DCA (Sec 4.6): Brier, ECE, Cox slope/intercept, net benefit at
     5/10/20%, in-distribution (grouped CV) and OOD halves, all 8 models.
  G. Holm-Bonferroni correction across the 4 inferential test families.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
TARGET_SPEC = 0.90
TARGET_SENS = 0.95
N_ECE_BINS = 10
DCA_THRESHOLDS = [0.05, 0.10, 0.20]
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

MODELS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}
MLP_MODELS = ["ResNet50", "DINOv2-base", "MONET"]

# ---------------- shared data ----------------
print("Loading corrected (v2) in-distribution cohort...", flush=True)
image_ids = np.load(EMB_DIR / "dedup_v2_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup_v2_with_lesion.csv")
assert (meta["image"].values == image_ids).all()

Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
full_lesion_ids = meta["lesion_id"].values
diag_lesion_ids = full_lesion_ids[diag_mask]
ink_mask_full = (meta["ink"].fillna(0).astype(int).values == 1)
gelborder_mask_full = (meta["gel_border"].fillna(0).astype(int).values == 1)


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
print(f"Diagnosis-labelled cohort: {len(diag_lesion_ids)} images, {len(np.unique(group_id_diag))} lesion clusters", flush=True)
print(f"Full cohort: {len(full_lesion_ids)} images, {len(np.unique(group_id_full))} lesion clusters", flush=True)

# ---------------- HAM10000 external (unchanged) ----------------
ham_ids = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
ham_meta = pd.read_csv("../data/ham10000/ham10000_full.csv")
assert (ham_meta["image_id"].values == ham_ids).all()
y_ham_broad = ham_meta["malignant"].values.astype(int)                 # mel+bcc+akiec
y_ham_mel = (ham_meta["dx"] == "mel").astype(int).values               # melanoma-only
ham_nonmel_malig_mask = ham_meta["dx"].isin(["bcc", "akiec"]).values   # excluded for melanoma-matched


# ---------------- helpers ----------------
def random_rank_k_rotation(X_tr, X_te, k, seed):
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    proj = Q @ Q.T
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    return X_tr_c - X_tr_c @ proj, X_te_c - X_te_c @ proj


def group_bootstrap_delta(y, score_a, score_b, group_id, stat_fn, n_boot=N_BOOT, seed=SEED):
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
        d = stat_fn(y[idx], score_a[idx], score_b[idx])
        if d is not None and np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    if len(deltas) == 0:
        return np.nan, np.nan, False
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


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


def iid_bootstrap_delta(y, score_a, score_b, stat_fn, n_boot=N_BOOT, seed=SEED):
    n = len(y)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rs.choice(n, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        d = stat_fn(y[idx], score_a[idx], score_b[idx])
        if d is not None and np.isfinite(d):
            deltas.append(d)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    return lo, hi, not (lo <= 0 <= hi)


def auc_delta(y, a, b):
    return roc_auc_score(y, b) - roc_auc_score(y, a)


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


def mlp_clf(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=seed)


# ============================================================================
# SECTION A: core 4-arm in-distribution comparison (Table 2), grouped + ungrouped
# ============================================================================
def compute_oof_4arm(X_all, Z_all_, y_diag_full_, diag_mask_, group_id, grouped):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splits = splitter.split(X_diag, y_diag, groups=group_id)
    else:
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splits = splitter.split(X_diag, y_diag)
    oof = {k: np.zeros(n) for k in ["A_raw", "B_pca", "C_leace", "D_rotation"]}
    for tr_idx, te_idx in splits:
        if grouped:
            assert len(set(group_id[tr_idx]) & set(group_id[te_idx])) == 0
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        # A: raw
        sc = StandardScaler().fit(X_tr_raw)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_raw), y_diag[tr_idx])
        oof["A_raw"][te_idx] = clf.predict_proba(sc.transform(X_te_raw))[:, 1]
        # PCA(256)
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
        # B: PCA-only
        sc = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_p), y_diag[tr_idx])
        oof["B_pca"][te_idx] = clf.predict_proba(sc.transform(X_te_p))[:, 1]
        # C: PCA + LEACE
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        sc = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_c), y_diag[tr_idx])
        oof["C_leace"][te_idx] = clf.predict_proba(sc.transform(X_te_c))[:, 1]
        # D: PCA + random rank-7 rotation (negative control)
        X_tr_d, X_te_d = random_rank_k_rotation(X_tr_p, X_te_p, k=7, seed=SEED)
        sc = StandardScaler().fit(X_tr_d)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X_tr_d), y_diag[tr_idx])
        oof["D_rotation"][te_idx] = clf.predict_proba(sc.transform(X_te_d))[:, 1]
    return oof, y_diag


print("\n" + "=" * 70 + "\nSECTION A: core 4-arm in-distribution comparison (Table 2)\n" + "=" * 70, flush=True)
table2_rows = []
oof_cache_grouped = {}
for model_name, key in MODELS.items():
    X_all = np.load(EMB_DIR / f"dedup_v2_{key}.npy").astype(np.float64)
    print(f"\n=== {model_name} ===", flush=True)
    for grouped in [True, False]:
        oof, y_diag = compute_oof_4arm(X_all, Z_all, y_diag_full, diag_mask, group_id_diag, grouped=grouped)
        if grouped:
            oof_cache_grouped[model_name] = (oof, y_diag)
            gid = group_id_diag
        else:
            gid = np.arange(len(y_diag))  # i.i.d. bootstrap for ungrouped sensitivity check
        aucs = {k: roc_auc_score(y_diag, v) for k, v in oof.items()}
        d_cb_lo, d_cb_hi, d_cb_sig = group_bootstrap_delta(y_diag, oof["B_pca"], oof["C_leace"], gid, auc_delta)
        d_ca_lo, d_ca_hi, d_ca_sig = group_bootstrap_delta(y_diag, oof["A_raw"], oof["C_leace"], gid, auc_delta)
        d_db_lo, d_db_hi, d_db_sig = group_bootstrap_delta(y_diag, oof["B_pca"], oof["D_rotation"], gid, auc_delta)
        tag = "grouped" if grouped else "ungrouped"
        print(f"  [{tag}] A={aucs['A_raw']:.4f} B={aucs['B_pca']:.4f} C={aucs['C_leace']:.4f} D={aucs['D_rotation']:.4f}  "
              f"ΔC-B={aucs['C_leace']-aucs['B_pca']:+.4f} [{d_cb_lo:+.4f},{d_cb_hi:+.4f}] sig={d_cb_sig}  "
              f"ΔC-A(naive)={aucs['C_leace']-aucs['A_raw']:+.4f} [{d_ca_lo:+.4f},{d_ca_hi:+.4f}] sig={d_ca_sig}  "
              f"ΔD-B(neg.ctrl)={aucs['D_rotation']-aucs['B_pca']:+.4f} [{d_db_lo:+.4f},{d_db_hi:+.4f}] sig={d_db_sig}", flush=True)
        table2_rows.append(dict(model=model_name, cv=tag, n=len(y_diag),
                                 A_raw=aucs["A_raw"], B_pca=aucs["B_pca"], C_leace=aucs["C_leace"], D_rotation=aucs["D_rotation"],
                                 delta_C_minus_B=aucs["C_leace"] - aucs["B_pca"], delta_CB_lo=d_cb_lo, delta_CB_hi=d_cb_hi, delta_CB_sig=d_cb_sig,
                                 delta_C_minus_A_naive=aucs["C_leace"] - aucs["A_raw"], delta_CA_lo=d_ca_lo, delta_CA_hi=d_ca_hi, delta_CA_sig=d_ca_sig,
                                 delta_D_minus_B_negctrl=aucs["D_rotation"] - aucs["B_pca"], delta_DB_lo=d_db_lo, delta_DB_hi=d_db_hi, delta_DB_sig=d_db_sig))
    pd.DataFrame(table2_rows).to_csv(RESULTS_DIR / "table2_core_erasure_cost_v2.csv", index=False)
print(f"\nSaved -> {RESULTS_DIR / 'table2_core_erasure_cost_v2.csv'}", flush=True)

# Advantage shrinkage (DINOv2/MONET vs ResNet50), grouped CV, Delta C-B
print("\n--- Advantage shrinkage (grouped CV) ---", flush=True)
shrink_rows = []
y_ref = oof_cache_grouped["ResNet50"][1]
for fm in ["DINOv2-base", "MONET"]:
    oof_fm, _ = oof_cache_grouped[fm]
    oof_rn, _ = oof_cache_grouped["ResNet50"]
    adv_pre = roc_auc_score(y_ref, oof_fm["B_pca"]) - roc_auc_score(y_ref, oof_rn["B_pca"])
    adv_post = roc_auc_score(y_ref, oof_fm["C_leace"]) - roc_auc_score(y_ref, oof_rn["C_leace"])
    unique_groups = np.unique(group_id_diag)
    g2p = {g: np.where(group_id_diag == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(SEED)
    adv_pre_l, adv_post_l, shrink_l = [], [], []
    for _ in range(N_BOOT):
        sg = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([g2p[g] for g in sg])
        if len(np.unique(y_ref[idx])) < 2:
            continue
        ap = roc_auc_score(y_ref[idx], oof_fm["B_pca"][idx]) - roc_auc_score(y_ref[idx], oof_rn["B_pca"][idx])
        apo = roc_auc_score(y_ref[idx], oof_fm["C_leace"][idx]) - roc_auc_score(y_ref[idx], oof_rn["C_leace"][idx])
        adv_pre_l.append(ap); adv_post_l.append(apo); shrink_l.append(ap - apo)
    adv_pre_l, adv_post_l, shrink_l = map(np.array, (adv_pre_l, adv_post_l, shrink_l))
    s_lo, s_hi = np.percentile(shrink_l, 2.5), np.percentile(shrink_l, 97.5)
    sig = s_lo > 0 or s_hi < 0
    print(f"  {fm}: adv_pre={adv_pre:+.4f} adv_post={adv_post:+.4f} shrinkage={adv_pre-adv_post:+.4f} [{s_lo:+.4f},{s_hi:+.4f}] sig={sig}", flush=True)
    shrink_rows.append(dict(model=fm, advantage_pre=adv_pre, advantage_post=adv_post,
                             shrinkage=adv_pre - adv_post, shrinkage_lo=s_lo, shrinkage_hi=s_hi, shrinkage_sig=sig))
pd.DataFrame(shrink_rows).to_csv(RESULTS_DIR / "advantage_shrinkage_v2.csv", index=False)
print("SECTION_A_DONE", flush=True)
