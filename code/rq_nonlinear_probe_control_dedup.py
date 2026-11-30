"""
Non-linear probe robustness control (addresses the limitation that all reported
evaluation uses a LINEAR probe, so the apparent effect of artifact erasure could in
principle be an artifact of probe choice rather than a property of the embeddings).

LEACE erasure itself stays LINEAR (unchanged) -- only the EVALUATION probe changes,
from LogisticRegression to a small non-linear MLP, within the exact same 5-fold CV
out-of-fold framework as rq2e_bootstrap_indistribution_full.py, on the full
in-distribution ISIC-2019 diagnosis cohort (n=19,731). Question: does the erasure
AUROC drop (and the foundation-model > ResNet50 erasure-cost gradient) replicate when
the evaluator can exploit non-linear structure in the (still linearly-erased)
embeddings?
"""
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
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000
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
rows = []

def mlp():
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=SEED)

def compute_oof_mlp(X_all, Z_all_, y_diag_full_, diag_mask_):
    X_diag, Z_diag, y_diag = X_all[diag_mask_], Z_all_[diag_mask_], y_diag_full_[diag_mask_]
    n = len(y_diag)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {"pre_erasure": np.zeros(n), "post_erasure_pca256": np.zeros(n)}
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_diag, y_diag)):
        for stage in oof:
            X_tr, X_te = X_diag[tr_idx], X_diag[te_idx]
            if stage == "post_erasure_pca256":
                n_comp = min(N_PCA, X_tr.shape[0] - 1, X_tr.shape[1])
                pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr)
                X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te)
                eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_diag[tr_idx]))
                X_tr, X_te = eraser(torch.from_numpy(X_tr_p)).numpy(), eraser(torch.from_numpy(X_te_p)).numpy()
            scaler = StandardScaler().fit(X_tr)
            clf = mlp().fit(scaler.transform(X_tr), y_diag[tr_idx])
            oof[stage][te_idx] = clf.predict_proba(scaler.transform(X_te))[:, 1]
        print(f"    fold {fold_i+1}/{N_FOLDS} done")
    return oof, y_diag

oof_cache = {}
for model_name, fname in MODELS.items():
    X_all = np.load(EMB_DIR / fname).astype(np.float64)
    print(f"\n=== {model_name} (MLP probe, X shape {X_all.shape}) ===")
    oof, y_diag = compute_oof_mlp(X_all, Z_all, y_diag_full, diag_mask)
    oof_cache[model_name] = (oof, y_diag)
    n = len(y_diag)
    idx_all = np.arange(n)

    pre_aucs, post_aucs, deltas = [], [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_diag[idx])) < 2:
            continue
        a_pre = roc_auc_score(y_diag[idx], oof["pre_erasure"][idx])
        a_post = roc_auc_score(y_diag[idx], oof["post_erasure_pca256"][idx])
        pre_aucs.append(a_pre); post_aucs.append(a_post); deltas.append(a_post - a_pre)
    pre_aucs, post_aucs, deltas = map(np.array, (pre_aucs, post_aucs, deltas))

    pre_point = roc_auc_score(y_diag, oof["pre_erasure"])
    post_point = roc_auc_score(y_diag, oof["post_erasure_pca256"])
    d_lo, d_hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    sig = d_lo > 0 or d_hi < 0
    print(f"  pre  AUROC={pre_point:.3f} [{np.percentile(pre_aucs,2.5):.3f}-{np.percentile(pre_aucs,97.5):.3f}]")
    print(f"  post AUROC={post_point:.3f} [{np.percentile(post_aucs,2.5):.3f}-{np.percentile(post_aucs,97.5):.3f}]")
    print(f"  delta={post_point-pre_point:+.3f} [{d_lo:+.3f} to {d_hi:+.3f}] -> {'SIGNIFICANT' if sig else 'not significant'}")
    rows.append({"model": model_name, "probe": "MLP", "pre_auroc": pre_point, "pre_lo": np.percentile(pre_aucs,2.5), "pre_hi": np.percentile(pre_aucs,97.5),
                 "post_auroc": post_point, "post_lo": np.percentile(post_aucs,2.5), "post_hi": np.percentile(post_aucs,97.5),
                 "delta": post_point-pre_point, "delta_lo": d_lo, "delta_hi": d_hi, "significant": sig})

print("\n" + "="*60)
print("Foundation-model advantage over ResNet50 (MLP probe, paired bootstrap)")
print("="*60)
y_ref = oof_cache["ResNet50"][1]
n = len(y_ref)
idx_all = np.arange(n)
for fm in ["DINOv2-base", "MONET"]:
    adv_pre, adv_post = [], []
    for _ in range(N_BOOT):
        idx = rng.choice(idx_all, size=n, replace=True)
        if len(np.unique(y_ref[idx])) < 2:
            continue
        a_pre_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["pre_erasure"][idx])
        a_pre_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["pre_erasure"][idx])
        a_post_fm = roc_auc_score(y_ref[idx], oof_cache[fm][0]["post_erasure_pca256"][idx])
        a_post_rn = roc_auc_score(y_ref[idx], oof_cache["ResNet50"][0]["post_erasure_pca256"][idx])
        adv_pre.append(a_pre_fm - a_pre_rn)
        adv_post.append(a_post_fm - a_post_rn)
    adv_pre, adv_post = np.array(adv_pre), np.array(adv_post)
    print(f"\n{fm} vs ResNet50 (MLP probe):")
    print(f"  advantage PRE erasure  = {np.mean(adv_pre):+.3f} [{np.percentile(adv_pre,2.5):+.3f} to {np.percentile(adv_pre,97.5):+.3f}]")
    print(f"  advantage POST erasure = {np.mean(adv_post):+.3f} [{np.percentile(adv_post,2.5):+.3f} to {np.percentile(adv_post,97.5):+.3f}]")
    rows.append({"model": fm, "probe": "MLP", "advantage_pre": np.mean(adv_pre), "advantage_pre_lo": np.percentile(adv_pre,2.5), "advantage_pre_hi": np.percentile(adv_pre,97.5),
                 "advantage_post": np.mean(adv_post), "advantage_post_lo": np.percentile(adv_post,2.5), "advantage_post_hi": np.percentile(adv_post,97.5)})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_nonlinear_probe_control_dedup.csv", index=False)
print("\nSaved ->", RESULTS_DIR / "rq_nonlinear_probe_control_dedup.csv")
