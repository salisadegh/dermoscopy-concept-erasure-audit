"""
False-negative analysis stratified by artifact presence (clinical co-author's request):
among melanoma cases, does the pre/post-erasure probe miss melanomas disproportionately
when a given artifact is present? Uses the same 5-fold CV out-of-fold predictions as
rq2e_bootstrap_indistribution_full_dedup.py / rq_sens_spec_operating_points.py, on the
ISIC-2019 dedup in-distribution cohort (melanoma-only "malignant" label).

Operating threshold: set SEPARATELY for the pre- and post-erasure score distribution of
each model, each pinned to ~95% overall sensitivity. Erasure measurably shifts the score
distribution (see rq_sens_spec_operating_points.py), so holding one absolute threshold
across both stages would confound "did the artifact-linked FN gap close" with "did the
whole distribution move" - matching overall sensitivity in both stages isolates the
question of interest: does the RELATIVE disparity between artifact-present and
artifact-absent melanomas narrow after erasure, not just the raw count. Reports the
melanoma-case false-negative rate within each artifact's present/absent subgroup, pre vs
post erasure.

Caveat (stated up front, not glossed over): HAM10000 - the external/OOD cohort - carries
no artifact annotations in DermArtifactDB, so this stratification is only possible
in-distribution; it cannot be repeated on external data with this release of the dataset.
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
TARGET_SENS = 0.95
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
Z_diag_only = Z_all[diag_mask]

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


rows = []
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} ===")
    oof, y_diag = compute_oof(X_all, Z_all, y_diag_full, diag_mask)
    mel_mask = y_diag == 1
    print(f"  melanoma cases in-distribution: n={mel_mask.sum()}")

    def fixed_sens_threshold(y, score, target_sens):
        # sklearn's roc_curve returns thresholds in decreasing order, with tpr
        # non-decreasing as threshold decreases. We want the HIGHEST threshold that
        # still clears target_sens (first index scanning high-to-low where sensitivity
        # reaches the target) - not the lowest, which would flag almost everyone positive.
        fpr, tpr, thr = roc_curve(y, score)
        idxs = np.where(tpr >= target_sens)[0]
        return thr[idxs[0]] if len(idxs) else thr[np.argmax(tpr)]

    for stage in ["pre_erasure", "post_erasure_pca256"]:
        threshold = fixed_sens_threshold(y_diag, oof[stage], TARGET_SENS)
        print(f"  {stage}: threshold fixed at this stage's own 95%-sensitivity point: {threshold:.4f}")
        pred_pos = oof[stage] >= threshold
        fn_mask = mel_mask & (~pred_pos)
        overall_fn_rate = fn_mask.sum() / mel_mask.sum()
        print(f"  {stage}: overall FN rate among melanomas = {overall_fn_rate:.3f} ({fn_mask.sum()}/{mel_mask.sum()})")
        for artifact in ARTIFACTS:
            present = Z_diag_only[:, ARTIFACTS.index(artifact)].astype(bool)
            mel_present = mel_mask & present
            mel_absent = mel_mask & ~present
            n_present, n_absent = mel_present.sum(), mel_absent.sum()
            fn_present = (fn_mask & present).sum()
            fn_absent = (fn_mask & ~present).sum()
            rate_present = fn_present / n_present if n_present > 0 else np.nan
            rate_absent = fn_absent / n_absent if n_absent > 0 else np.nan
            rows.append({"model": model_name, "stage": stage, "artifact": artifact,
                         "n_melanoma_with_artifact": int(n_present), "fn_rate_with_artifact": rate_present,
                         "n_melanoma_without_artifact": int(n_absent), "fn_rate_without_artifact": rate_absent,
                         "overall_fn_rate": overall_fn_rate, "threshold": threshold})
            if n_present >= 10:
                print(f"    {artifact:12s}: FN rate with={rate_present:.3f} (n={n_present})  without={rate_absent:.3f} (n={n_absent})")
            else:
                print(f"    {artifact:12s}: FN rate with={rate_present if n_present else float('nan'):.3f} (n={n_present}, too few for a stable estimate)  without={rate_absent:.3f} (n={n_absent})")

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_fn_by_artifact.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_fn_by_artifact.csv")
