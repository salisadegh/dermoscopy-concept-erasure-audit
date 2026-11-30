#!/usr/bin/env python3
"""
Extends true lesion-grouped cross-validation (StratifiedGroupKFold on official ISIC
lesion_id, as already used for the primary §4.2 erasure-cost comparison in
rq_true_grouped_cv.py) to the four further in-distribution analyses the manuscript's
Methods §3.1 ("Lesion-grouping scope") and Limitations point 2 flag as still running
on the plain, ungrouped StratifiedKFold split:

  - §4.1  Artifact decodability (7 artifacts x 8 models, linear probe AUROC)
  - §4.4  Non-linear (MLP) probe control, dimension-matched, 3 models x 3 seeds
  - §4.5  Clinical operating points (sens@90%spec, spec@95%sens), in-distribution half
  - §4.6  Calibration (Brier, ECE, Cox slope/intercept) + Decision Curve Analysis,
          in-distribution half

The OOD (HAM10000 zero-shot) halves of §4.3/§4.5/§4.6 are unaffected by this -- there
is no CV fold to leak across in a zero-shot external evaluation -- so they are not
rerun here.

All lesion-cluster bootstrap CIs use the same group-aware resampling as
rq_true_grouped_cv.py (resample lesion clusters with replacement, not images).
"""
import warnings
warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
N_BOOT_MLP_PRIMARY = 2000
N_BOOT_MLP_STABILITY = 500
TARGET_SPEC = 0.90
TARGET_SENS = 0.95
N_ECE_BINS = 10
DCA_THRESHOLDS_REPORT = [0.05, 0.10, 0.20]
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")

MODELS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}
MLP_MODELS = ["ResNet50", "DINOv2-base", "MONET"]

# ---------------- shared data ----------------
image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")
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
print(f"Diagnosis-labeled cohort: {len(diag_lesion_ids)} images, {len(np.unique(group_id_diag))} lesion clusters", flush=True)
print(f"Full cohort (decodability): {len(full_lesion_ids)} images, {len(np.unique(group_id_full))} lesion clusters", flush=True)


def group_bootstrap_delta(y, score_a, score_b, group_id, stat_fn, n_boot, seed=SEED):
    unique_groups = np.unique(group_id)
    group_to_positions = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        sg = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_positions[g] for g in sg])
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


def group_bootstrap_point(y, score, group_id, stat_fn, n_boot, seed=SEED):
    unique_groups = np.unique(group_id)
    group_to_positions = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        sg = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_positions[g] for g in sg])
        if len(np.unique(y[idx])) < 2:
            continue
        v = stat_fn(y[idx], score[idx])
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    if len(vals) == 0:
        return np.nan, np.nan
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def sens_at_fixed_spec(y, score, target_spec=TARGET_SPEC):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    ok = spec >= target_spec
    return tpr[ok].max() if ok.any() else np.nan


def spec_at_fixed_sens(y, score, target_sens=TARGET_SENS):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    ok = tpr >= target_sens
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
        conf = y_prob[m].mean()
        acc = y_true[m].mean()
        e += (m.sum() / total) * abs(acc - conf)
    return e


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def cox_calibration(y_true, y_prob):
    x = logit(y_prob).reshape(-1, 1)
    clf = LogisticRegression(max_iter=1000, C=1e6, tol=1e-3)
    clf.fit(x, y_true)
    return float(clf.intercept_[0]), float(clf.coef_[0, 0])


def net_benefit_at(y_true, y_prob, pt):
    n = len(y_true)
    pred_pos = y_prob >= pt
    tp = int(((pred_pos) & (y_true == 1)).sum())
    fp = int(((pred_pos) & (y_true == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1 - pt))


def treat_all_net_benefit(y_true, pt):
    n = len(y_true)
    prevalence = y_true.mean()
    return prevalence - (1 - prevalence) * (pt / (1 - pt))


def random_rank_k_rotation(X_tr, X_te, k, seed):
    d = X_tr.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    proj = Q @ Q.T
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    return X_tr_c - X_tr_c @ proj, X_te_c - X_te_c @ proj


def compute_oof_grouped_bc(X_all, Z_all_, y_diag_full_, diag_mask_, group_id, seed=SEED):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof = {"B_pca_only": np.zeros(n), "C_pca_leace": np.zeros(n)}
    for tr_idx, te_idx in sgkf.split(X_diag, y_diag, groups=group_id):
        assert len(set(group_id[tr_idx]) & set(group_id[te_idx])) == 0, "lesion leakage!"
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
        scaler = StandardScaler().fit(X_tr_p)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_diag[tr_idx])
        oof["B_pca_only"][te_idx] = clf.predict_proba(scaler.transform(X_te_p))[:, 1]
        eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
        X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
        X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
        scaler = StandardScaler().fit(X_tr_c)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_diag[tr_idx])
        oof["C_pca_leace"][te_idx] = clf.predict_proba(scaler.transform(X_te_c))[:, 1]
    return oof, y_diag


def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=seed)


def compute_oof_mlp_grouped(X_all, Z_all_, y_diag_full_, diag_mask_, group_id, mlp_seed):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"pre_pca256": np.zeros(n), "post_pca256_leace": np.zeros(n)}
    for tr_idx, te_idx in sgkf.split(X_diag, y_diag, groups=group_id):
        assert len(set(group_id[tr_idx]) & set(group_id[te_idx])) == 0, "lesion leakage!"
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
        X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
        for stage in oof:
            if stage == "post_pca256_leace":
                eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
                X_tr, X_te = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
            else:
                X_tr, X_te = X_tr_p, X_te_p
            scaler = StandardScaler().fit(X_tr)
            clf = mlp(mlp_seed).fit(scaler.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return oof, y_diag


RESULTS_DIR.mkdir(exist_ok=True)

# =====================================================================
# PART 1: §4.1 artifact decodability, grouped CV, all 8 models x 7 artifacts
# =====================================================================
print("\n" + "=" * 70, flush=True)
print("PART 1: Artifact decodability (Grouped CV, full cohort)", flush=True)
print("=" * 70, flush=True)
decod_rows = []
for model_name, key in MODELS.items():
    X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
    print(f"\n=== {model_name} (X shape {X_all.shape}) ===", flush=True)
    for artifact in ARTIFACTS:
        y = meta[artifact].fillna(0).astype(int).values
        if y.sum() < 10 or y.sum() > len(y) - 10:
            decod_rows.append({"model": model_name, "target": artifact, "n_pos": int(y.sum()),
                                "auroc_grouped": np.nan, "note": "skipped (too few pos/neg)"})
            continue
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        oof_score = np.zeros(len(y))
        for tr_idx, te_idx in sgkf.split(X_all, y, groups=group_id_full):
            assert len(set(group_id_full[tr_idx]) & set(group_id_full[te_idx])) == 0
            scaler = StandardScaler().fit(X_all[tr_idx])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_all[tr_idx]), y[tr_idx])
            oof_score[te_idx] = clf.predict_proba(scaler.transform(X_all[te_idx]))[:, 1]
        auc = roc_auc_score(y, oof_score)
        print(f"  {artifact:12s} n_pos={int(y.sum()):5d}  AUROC(grouped)={auc:.3f}", flush=True)
        decod_rows.append({"model": model_name, "target": artifact, "n_pos": int(y.sum()),
                            "auroc_grouped": auc, "note": ""})
    pd.DataFrame(decod_rows).to_csv(RESULTS_DIR / "rq1_decodability_grouped.csv", index=False)
print(f"\nSaved -> {RESULTS_DIR / 'rq1_decodability_grouped.csv'}", flush=True)

# =====================================================================
# PART 2: §4.5/§4.6 shared B/C OOF under Grouped CV, all 8 models
# =====================================================================
print("\n" + "=" * 70, flush=True)
print("PART 2: B/C OOF under Grouped CV (feeds §4.5 and §4.6 in-distribution)", flush=True)
print("=" * 70, flush=True)
oof_bc_cache = {}
for model_name, key in MODELS.items():
    X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
    print(f"  computing grouped B/C OOF for {model_name} ...", flush=True)
    oof, y_diag = compute_oof_grouped_bc(X_all, Z_all, y_diag_full, diag_mask, group_id_diag)
    oof_bc_cache[model_name] = (oof, y_diag)
    auc_b = roc_auc_score(y_diag, oof["B_pca_only"]); auc_c = roc_auc_score(y_diag, oof["C_pca_leace"])
    print(f"    B={auc_b:.4f} C={auc_c:.4f}", flush=True)

# ---- §4.5: operating points ----
print("\n--- §4.5 operating points (Grouped CV) ---", flush=True)
opoint_rows = []
for model_name in MODELS:
    oof, y_diag = oof_bc_cache[model_name]
    for stage in ["B_pca_only", "C_pca_leace"]:
        score = oof[stage]
        point_sens = sens_at_fixed_spec(y_diag, score)
        point_spec = spec_at_fixed_sens(y_diag, score)
        sens_lo, sens_hi = group_bootstrap_point(y_diag, score, group_id_diag, sens_at_fixed_spec, N_BOOT)
        spec_lo, spec_hi = group_bootstrap_point(y_diag, score, group_id_diag, spec_at_fixed_sens, N_BOOT)
        print(f"  {model_name:16s} {stage:14s} sens@90spec={point_sens:.3f} [{sens_lo:.3f},{sens_hi:.3f}]  "
              f"spec@95sens={point_spec:.3f} [{spec_lo:.3f},{spec_hi:.3f}]", flush=True)
        opoint_rows.append({"model": model_name, "stage": stage,
                             "sens_at_90spec": point_sens, "sens_at_90spec_lo": sens_lo, "sens_at_90spec_hi": sens_hi,
                             "spec_at_95sens": point_spec, "spec_at_95sens_lo": spec_lo, "spec_at_95sens_hi": spec_hi})
pd.DataFrame(opoint_rows).to_csv(RESULTS_DIR / "rq_sens_spec_operating_points_grouped.csv", index=False)
print(f"Saved -> {RESULTS_DIR / 'rq_sens_spec_operating_points_grouped.csv'}", flush=True)

# ---- §4.6: calibration + DCA (in-distribution half) ----
print("\n--- §4.6 calibration + DCA (Grouped CV, in-distribution) ---", flush=True)
calib_rows = []
for model_name in MODELS:
    oof, y_diag = oof_bc_cache[model_name]
    prob_b, prob_c = oof["B_pca_only"], oof["C_pca_leace"]
    brier_b, brier_c = brier_score_loss(y_diag, prob_b), brier_score_loss(y_diag, prob_c)
    ece_b, ece_c = ece(y_diag, prob_b), ece(y_diag, prob_c)

    def brier_delta_fn(y, a, b):
        return brier_score_loss(y, b) - brier_score_loss(y, a)
    d_lo, d_hi, sig = group_bootstrap_delta(y_diag, prob_b, prob_c, group_id_diag, brier_delta_fn, N_BOOT)

    a_b, s_b = cox_calibration(y_diag, prob_b)
    a_c, s_c = cox_calibration(y_diag, prob_c)

    nb_all = {f"treat_all_nb_{int(pt*100)}pct": treat_all_net_benefit(y_diag, pt) for pt in DCA_THRESHOLDS_REPORT}
    nb_b = {f"B_nb_{int(pt*100)}pct": net_benefit_at(y_diag, prob_b, pt) for pt in DCA_THRESHOLDS_REPORT}
    nb_c = {f"C_nb_{int(pt*100)}pct": net_benefit_at(y_diag, prob_c, pt) for pt in DCA_THRESHOLDS_REPORT}

    print(f"  {model_name:16s} Brier B={brier_b:.4f} C={brier_c:.4f} (Δ={brier_c-brier_b:+.4f} "
          f"[{d_lo:+.4f},{d_hi:+.4f}] sig={sig})  slope B={s_b:.3f} C={s_c:.3f}", flush=True)
    calib_rows.append(dict(model=model_name, regime="in_distribution_grouped", n=len(y_diag),
                            brier_B=brier_b, brier_C=brier_c, delta_brier_C_minus_B=brier_c - brier_b,
                            delta_brier_lo=d_lo, delta_brier_hi=d_hi, significant_calibration_change=sig,
                            ece_B=ece_b, ece_C=ece_c, delta_ece_C_minus_B=ece_c - ece_b,
                            alpha_B=a_b, slope_B=s_b, alpha_C=a_c, slope_C=s_c,
                            **nb_all, **nb_b, **nb_c))
pd.DataFrame(calib_rows).to_csv(RESULTS_DIR / "rq_calibration_dca_grouped.csv", index=False)
print(f"Saved -> {RESULTS_DIR / 'rq_calibration_dca_grouped.csv'}", flush=True)

# =====================================================================
# PART 3: §4.4 MLP control, grouped CV, 3 models, dimension-matched, 3 seeds
# =====================================================================
print("\n" + "=" * 70, flush=True)
print("PART 3: §4.4 non-linear (MLP) probe control (Grouped CV)", flush=True)
print("=" * 70, flush=True)
mlp_rows = []
for seed_label, mlp_seed, n_boot in [("seed42", 42, N_BOOT_MLP_PRIMARY), ("seed7", 7, N_BOOT_MLP_STABILITY), ("seed123", 123, N_BOOT_MLP_STABILITY)]:
    print(f"\n--- MLP seed={mlp_seed} ---", flush=True)
    oof_cache = {}
    for model_name in MLP_MODELS:
        key = MODELS[model_name]
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        print(f"  computing OOF for {model_name} ...", flush=True)
        oof, y_diag = compute_oof_mlp_grouped(X_all, Z_all, y_diag_full, diag_mask, group_id_diag, mlp_seed)
        oof_cache[model_name] = (oof, y_diag)

    y_ref = oof_cache["ResNet50"][1]
    for model_name in MLP_MODELS:
        oof = oof_cache[model_name][0]
        pre_point = roc_auc_score(y_ref, oof["pre_pca256"])
        post_point = roc_auc_score(y_ref, oof["post_pca256_leace"])

        def delta_fn(y, a, b):
            return roc_auc_score(y, b) - roc_auc_score(y, a)
        d_lo, d_hi, sig = group_bootstrap_delta(y_ref, oof["pre_pca256"], oof["post_pca256_leace"], group_id_diag, delta_fn, n_boot)
        print(f"  [{seed_label}] {model_name}: pre={pre_point:.3f} post={post_point:.3f} "
              f"delta={post_point-pre_point:+.3f} [{d_lo:+.3f},{d_hi:+.3f}] sig={sig}", flush=True)
        mlp_rows.append({"seed_label": seed_label, "model": model_name, "pre_auroc": pre_point,
                          "post_auroc": post_point, "delta": post_point - pre_point,
                          "delta_lo": d_lo, "delta_hi": d_hi, "significant": sig})

    for fm in ["DINOv2-base", "MONET"]:
        def adv_pre_fn(y, rn, fmv):
            return np.nan  # placeholder unused
        unique_groups = np.unique(group_id_diag)
        group_to_positions = {g: np.where(group_id_diag == g)[0] for g in unique_groups}
        n_groups = len(unique_groups)
        rs = np.random.RandomState(SEED)
        adv_pre_l, adv_post_l, shrink_l = [], [], []
        for _ in range(n_boot):
            sg = rs.choice(unique_groups, size=n_groups, replace=True)
            idx = np.concatenate([group_to_positions[g] for g in sg])
            if len(np.unique(y_ref[idx])) < 2:
                continue
            a_pre_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["pre_pca256"][idx])
            a_pre_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["pre_pca256"][idx])
            a_post_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["post_pca256_leace"][idx])
            a_post_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["post_pca256_leace"][idx])
            ap, apo = a_pre_fm - a_pre_rn, a_post_fm - a_post_rn
            adv_pre_l.append(ap); adv_post_l.append(apo); shrink_l.append(ap - apo)
        adv_pre_l, adv_post_l, shrink_l = map(np.array, (adv_pre_l, adv_post_l, shrink_l))
        apre_lo, apre_hi = np.percentile(adv_pre_l, 2.5), np.percentile(adv_pre_l, 97.5)
        apost_lo, apost_hi = np.percentile(adv_post_l, 2.5), np.percentile(adv_post_l, 97.5)
        s_lo, s_hi = np.percentile(shrink_l, 2.5), np.percentile(shrink_l, 97.5)
        sig_shrink = (s_lo > 0 or s_hi < 0)
        print(f"  [{seed_label}] {fm} vs ResNet50: adv_pre={np.mean(adv_pre_l):+.3f} [{apre_lo:+.3f},{apre_hi:+.3f}], "
              f"adv_post={np.mean(adv_post_l):+.3f} [{apost_lo:+.3f},{apost_hi:+.3f}], "
              f"shrinkage={np.mean(shrink_l):+.3f} [{s_lo:+.3f},{s_hi:+.3f}] sig={sig_shrink}", flush=True)
        mlp_rows.append({"seed_label": seed_label, "model": f"{fm}_advantage",
                          "advantage_pre": np.mean(adv_pre_l), "advantage_pre_lo": apre_lo, "advantage_pre_hi": apre_hi,
                          "advantage_post": np.mean(adv_post_l), "advantage_post_lo": apost_lo, "advantage_post_hi": apost_hi,
                          "shrinkage": np.mean(shrink_l), "shrinkage_lo": s_lo, "shrinkage_hi": s_hi,
                          "shrinkage_significant": sig_shrink})
    pd.DataFrame(mlp_rows).to_csv(RESULTS_DIR / "rq2g_dimension_matched_mlp_grouped.csv", index=False)

print(f"\nSaved -> {RESULTS_DIR / 'rq2g_dimension_matched_mlp_grouped.csv'}", flush=True)
print("\nALL_GROUPED_CV_EXTENSIONS_DONE", flush=True)
