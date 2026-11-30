#!/usr/bin/env python3
"""Sensitivity analysis requested in adversarial review (Issue 7): rerun the
§4.2 true Grouped-CV erasure-cost comparison EXCLUDING the 12.8% of
diagnosis-labelled images that lack a lesion_id entirely (rather than
retaining them as conservative singleton clusters, as the main analysis
in rq_true_grouped_cv.py does). Confirms whether the main finding depends
on how these unlabelled-lesion images are handled.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser
import sys
sys.path.insert(0, ".")
from rq_true_grouped_cv import MODELS, ARTIFACTS, SEED, N_FOLDS, N_PCA, EMB_DIR, group_bootstrap_ci

RESULTS_DIR = Path("../results")
N_BOOT = 2000


def main():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
    meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")

    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    lesion_id_full = meta["lesion_id"].values

    # Restrict to diagnosis-labelled AND has a known lesion_id
    has_lesion = diag_mask & (~pd.isna(lesion_id_full))
    n_diag = diag_mask.sum()
    n_kept = has_lesion.sum()
    print(f"Diagnosis-labelled: {n_diag}; with known lesion_id: {n_kept} "
          f"({100*n_kept/n_diag:.1f}%); excluded: {n_diag-n_kept} ({100*(n_diag-n_kept)/n_diag:.1f}%)", flush=True)

    lesion_ids_kept = lesion_id_full[has_lesion]
    # build group ids among kept samples only
    uniq, group_id = np.unique(lesion_ids_kept, return_inverse=True)
    print(f"{len(uniq)} distinct lesion clusters among kept samples.", flush=True)

    rows = []
    for model_name, key in MODELS.items():
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        X = X_all[has_lesion]
        Z = Z_all[has_lesion]
        y = y_diag_full[has_lesion]
        n = len(y)
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        oof_b = np.zeros(n); oof_c = np.zeros(n)
        for tr_idx, te_idx in sgkf.split(X, y, groups=group_id):
            assert len(set(group_id[tr_idx]) & set(group_id[te_idx])) == 0
            X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
            n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
            pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr_raw)
            X_tr_p, X_te_p = pca.transform(X_tr_raw), pca.transform(X_te_raw)
            scaler = StandardScaler().fit(X_tr_p)
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y[tr_idx])
            oof_b[te_idx] = clf.predict_proba(scaler.transform(X_te_p))[:, 1]
            import torch
            eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z[tr_idx]))
            X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy()
            X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
            scaler = StandardScaler().fit(X_tr_c)
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y[tr_idx])
            oof_c[te_idx] = clf.predict_proba(scaler.transform(X_te_c))[:, 1]
        auc_b, auc_c = roc_auc_score(y, oof_b), roc_auc_score(y, oof_c)
        delta = auc_c - auc_b
        lo, hi = group_bootstrap_ci(oof_b, oof_c, y, group_id, n_boot=N_BOOT)
        sig = not (lo <= 0 <= hi)
        print(f"{model_name}: B={auc_b:.4f} C={auc_c:.4f} delta={delta:+.4f} CI=[{lo:+.4f},{hi:+.4f}] sig={sig}", flush=True)
        rows.append({"model": model_name, "B_auroc": auc_b, "C_auroc": auc_c,
                      "delta_C_minus_B": delta, "lo": lo, "hi": hi, "significant": sig, "n": n})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_excl_missing_lesion_id.csv", index=False)
    print("EXCL_MISSING_LESION_ID_DONE")


if __name__ == "__main__":
    main()
