"""
Operating-point analysis for the melanoma/malignant probe (clinical co-author's request):
AUROC alone doesn't tell a clinician what happens at a usable decision threshold.
Reports, pre- vs post-erasure, per model:
  - sensitivity at a fixed 90% specificity (a typical screening-triage operating point)
  - specificity at a fixed 95% sensitivity (a "don't miss a melanoma" operating point)
Uses the same 5-fold CV out-of-fold predictions as rq2e_bootstrap_indistribution_full_dedup.py
(in-distribution ISIC-2019 dedup cohort; the "malignant" label here is melanoma-only -
see rq_melanoma_matched_ood.py for the verification). Bootstraps over patients (2000
resamples) for CIs on each operating-point metric.
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
TARGET_SPEC = 0.90
TARGET_SENS = 0.95
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}


def compute_oof(X_all, Z_all_, y_diag_full_, diag_mask_):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"pre_erasure": np.zeros(n), "post_erasure_pca256": np.zeros(n)}
    for tr_idx, te_idx in skf.split(X_diag, y_diag):
        for stage in oof:
            X_tr, X_te = X_diag[tr_idx], X_diag[te_idx]
            if stage == "post_erasure_pca256":
                n_comp = min(N_PCA, X_tr.shape[0] - 1, X_tr.shape[1])
                pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr)
                X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te)
                eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
                X_tr, X_te = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return oof, y_diag


def sens_at_fixed_spec(y, score, target_spec):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    # largest sensitivity among thresholds achieving at least target_spec
    ok = spec >= target_spec
    return tpr[ok].max() if ok.any() else np.nan


def spec_at_fixed_sens(y, score, target_sens):
    fpr, tpr, _ = roc_curve(y, score)
    spec = 1 - fpr
    ok = tpr >= target_sens
    return spec[ok].max() if ok.any() else np.nan


rows = []
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} ===")
    oof, y_diag = compute_oof(X_all, Z_all, y_diag_full, diag_mask)
    n = len(y_diag); idx_all = np.arange(n)

    for stage in ["pre_erasure", "post_erasure_pca256"]:
        score = oof[stage]
        point_sens = sens_at_fixed_spec(y_diag, score, TARGET_SPEC)
        point_spec = spec_at_fixed_sens(y_diag, score, TARGET_SENS)
        boot_sens, boot_spec = [], []
        for _ in range(N_BOOT):
            idx = rng.choice(idx_all, size=n, replace=True)
            if len(np.unique(y_diag[idx])) < 2:
                continue
            boot_sens.append(sens_at_fixed_spec(y_diag[idx], score[idx], TARGET_SPEC))
            boot_spec.append(spec_at_fixed_sens(y_diag[idx], score[idx], TARGET_SENS))
        boot_sens = np.array([v for v in boot_sens if not np.isnan(v)])
        boot_spec = np.array([v for v in boot_spec if not np.isnan(v)])
        print(f"  {stage}: sens@{TARGET_SPEC:.0%}spec = {point_sens:.3f} "
              f"[{np.percentile(boot_sens,2.5):.3f}-{np.percentile(boot_sens,97.5):.3f}]  |  "
              f"spec@{TARGET_SENS:.0%}sens = {point_spec:.3f} "
              f"[{np.percentile(boot_spec,2.5):.3f}-{np.percentile(boot_spec,97.5):.3f}]")
        rows.append({"model": model_name, "stage": stage,
                     "sens_at_90spec": point_sens, "sens_at_90spec_lo": np.percentile(boot_sens,2.5), "sens_at_90spec_hi": np.percentile(boot_sens,97.5),
                     "spec_at_95sens": point_spec, "spec_at_95sens_lo": np.percentile(boot_spec,2.5), "spec_at_95sens_hi": np.percentile(boot_spec,97.5)})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_sens_spec_operating_points.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_sens_spec_operating_points.csv")
