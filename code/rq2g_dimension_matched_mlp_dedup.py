"""
Closes two more reviewer gaps for the non-linear-probe control (§4.4):

1. DIMENSIONALITY CONFOUND: the original §4.4 MLP check fed PRE-erasure embeddings at
   native dimension (2048 for ResNet50, 768 for DINOv2/MONET) but POST-erasure embeddings
   always at PCA(256) (per the paper's own uniform PCA(256)->LEACE protocol, Methods 3.3).
   So ResNet50's "recovery" under MLP (pre 0.851 -> post 0.849, non-significant) could be an
   artifact of its much larger native dimensionality giving the MLP more capacity pre-erasure,
   rather than a genuine property of what LEACE removed. This script holds dimensionality
   FIXED at 256 for both pre- and post-erasure stages (PCA(256) alone pre-erasure; PCA(256)
   -> LEACE post-erasure), isolating the effect of erasure itself from the effect of entering
   dimensionality.

2. SEED ROBUSTNESS: the original check used a single MLP seed. This script repeats the
   dimension-matched analysis at seed=42 (primary, full bootstrap) and at two further seeds
   (7, 123) as a lighter stability check on the qualitative pattern (ResNet50 non-significant
   vs. foundation-models significant).

Also reports the advantage-shrinkage (pre-post) significance test under this MLP protocol,
mirroring rq2f_linear_advantage_shrinkage.py.
"""
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concept_erasure import LeaceEraser

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
CV_SEED = 42  # CV splits always fixed, so every seed variant is evaluated on the same folds
N_FOLDS = 5
N_PCA = 256
N_BOOT_PRIMARY = 2000
N_BOOT_STABILITY = 500
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")

image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
assert (meta["image"].values == image_ids).all()
Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values

MODELS = {"ResNet50": "dedup_resnet50.npy", "DINOv2-base": "dedup_dinov2.npy", "MONET": "dedup_monet.npy"}

def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=seed)

def compute_oof_dimmatched(X_all, Z_all_, y_diag_full_, diag_mask_, mlp_seed):
    """Both pre- and post-erasure stages go through PCA(256) first (fit on train fold only);
    post-erasure additionally applies LEACE after the PCA. Dimensionality is 256 in both
    stages, for every model, so the MLP never sees a dimensionality difference across models
    or across stages -- only the presence/absence of LEACE erasure differs."""
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    oof = {"pre_pca256": np.zeros(n), "post_pca256_leace": np.zeros(n)}
    for tr_idx, te_idx in skf.split(X_diag, y_diag):
        X_tr_raw, X_te_raw = X_diag[tr_idx], X_diag[te_idx]
        n_comp = min(N_PCA, X_tr_raw.shape[0] - 1, X_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=CV_SEED).fit(X_tr_raw)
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

def bootstrap_report(oof_cache, y_ref, n_boot, seed_label, rows_out):
    rng = np.random.RandomState(0)  # resampling seed fixed across runs for comparability
    idx_all = np.arange(len(y_ref))
    for model_name in MODELS:
        oof = oof_cache[model_name][0]
        pre_point = roc_auc_score(y_ref, oof["pre_pca256"])
        post_point = roc_auc_score(y_ref, oof["post_pca256_leace"])
        pre_l, post_l, delta_l = [], [], []
        for _ in range(n_boot):
            idx = rng.choice(idx_all, size=len(y_ref), replace=True)
            if len(np.unique(y_ref[idx])) < 2:
                continue
            a_pre = roc_auc_score(y_ref[idx], oof["pre_pca256"][idx])
            a_post = roc_auc_score(y_ref[idx], oof["post_pca256_leace"][idx])
            pre_l.append(a_pre); post_l.append(a_post); delta_l.append(a_post - a_pre)
        delta_l = np.array(delta_l)
        d_lo, d_hi = np.percentile(delta_l, 2.5), np.percentile(delta_l, 97.5)
        sig = d_lo > 0 or d_hi < 0
        print(f"  [{seed_label}] {model_name}: pre={pre_point:.3f} post={post_point:.3f} "
              f"delta={post_point-pre_point:+.3f} [{d_lo:+.3f},{d_hi:+.3f}] -> {'SIG' if sig else 'ns'}")
        rows_out.append({"seed_label": seed_label, "model": model_name, "pre_auroc": pre_point,
                          "post_auroc": post_point, "delta": post_point - pre_point,
                          "delta_lo": d_lo, "delta_hi": d_hi, "significant": sig})
    # FM advantage + shrinkage
    for fm in ["DINOv2-base", "MONET"]:
        adv_pre_l, adv_post_l, shrink_l = [], [], []
        for _ in range(n_boot):
            idx = rng.choice(idx_all, size=len(y_ref), replace=True)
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
        print(f"  [{seed_label}] {fm} vs ResNet50: advantage pre={np.mean(adv_pre_l):+.3f} "
              f"[{apre_lo:+.3f},{apre_hi:+.3f}], post={np.mean(adv_post_l):+.3f} [{apost_lo:+.3f},{apost_hi:+.3f}], "
              f"shrinkage={np.mean(shrink_l):+.3f} [{s_lo:+.3f},{s_hi:+.3f}] -> {'SIG' if (s_lo>0 or s_hi<0) else 'ns'}")
        rows_out.append({"seed_label": seed_label, "model": f"{fm}_advantage", "advantage_pre": np.mean(adv_pre_l),
                          "advantage_pre_lo": apre_lo, "advantage_pre_hi": apre_hi,
                          "advantage_post": np.mean(adv_post_l), "advantage_post_lo": apost_lo, "advantage_post_hi": apost_hi,
                          "shrinkage": np.mean(shrink_l), "shrinkage_lo": s_lo, "shrinkage_hi": s_hi,
                          "shrinkage_significant": (s_lo > 0 or s_hi < 0)})

all_rows = []

# Primary seed = 42, full bootstrap
print("=" * 70); print("PRIMARY: dimension-matched (PCA256 pre & post), MLP seed=42"); print("=" * 70)
oof_cache_42 = {}
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"  computing OOF for {model_name} ...")
    oof, y_diag = compute_oof_dimmatched(X_all, Z_all, y_diag_full, diag_mask, mlp_seed=42)
    oof_cache_42[model_name] = (oof, y_diag)
y_ref = oof_cache_42["ResNet50"][1]
bootstrap_report(oof_cache_42, y_ref, N_BOOT_PRIMARY, "dimmatched_seed42", all_rows)
pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "rq2g_dimension_matched_mlp_dedup.csv", index=False)
print("\nSaved (primary) -> ../results/rq2g_dimension_matched_mlp_dedup.csv")

# Stability seeds = 7, 123, lighter bootstrap
for stability_seed in [7, 123]:
    print("\n" + "=" * 70); print(f"STABILITY CHECK: dimension-matched, MLP seed={stability_seed}"); print("=" * 70)
    oof_cache_s = {}
    for model_name, fname in MODELS.items():
        X_all = np.load(EMB_DIR / fname).astype(np.float64)
        print(f"  computing OOF for {model_name} ...")
        oof, y_diag = compute_oof_dimmatched(X_all, Z_all, y_diag_full, diag_mask, mlp_seed=stability_seed)
        oof_cache_s[model_name] = (oof, y_diag)
    y_ref_s = oof_cache_s["ResNet50"][1]
    bootstrap_report(oof_cache_s, y_ref_s, N_BOOT_STABILITY, f"dimmatched_seed{stability_seed}", all_rows)
    pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "rq2g_dimension_matched_mlp_dedup.csv", index=False)
    print(f"\nSaved (incl. seed {stability_seed}) -> ../results/rq2g_dimension_matched_mlp_dedup.csv")

print("\nALL DONE.")
