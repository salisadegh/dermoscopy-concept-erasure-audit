#!/usr/bin/env python3
"""Checklist item 6 (full completion): extends both the Holm-Bonferroni family-wise
correction and the lesion-cluster-aware bootstrap beyond their previous scope.

Previous state: Holm-Bonferroni was applied to exactly two 16-member test families
(erasure-cost AUROC change, Brier-score change), both 8 models x 2 regimes. The
cluster-aware bootstrap (accounting for the fact that 67.6% of the in-distribution
dedup cohort's images share a lesion_id with >=1 other image) had only ever been
applied to the erasure-cost AUROC delta, in-distribution. Two things were therefore
NOT correction-checked and NOT cluster-bootstrapped: (a) the Sec. 4.5 melanoma-matched
operating-point family (3 models), and (b) the Decision Curve Analysis net-benefit
change at the reported 10%-threshold (16 model x regime cells) -- which, in fact, had
no bootstrap CI/significance test of any kind computed for it at all before this script.

This script:
  1. Computes a lesion-cluster-aware bootstrap CI for the Brier-score-change delta
     and the net-benefit-at-10%-threshold delta, IN-DISTRIBUTION ONLY, for all 8
     models (clustering is a dedup-ISIC-2019-specific concern; see note below for
     why the OOD regime and the Sec. 4.5 family do not need it).
  2. Computes an (i.i.d., no clustering needed -- see note) bootstrap CI for the
     same net-benefit-at-10%-threshold delta, OOD, for all 8 models (this metric
     had never been bootstrapped at all before, in either regime).
  3. Builds two NEW Holm-Bonferroni-corrected families: DCA net-benefit-change
     (16 tests) and Sec. 4.5 melanoma-matched pre/post delta (3 tests, reusing the
     already-computed CIs in rq_melanoma_matched_ood.csv).

Why OOD and Sec. 4.5 do not need lesion-cluster-aware resampling: both resample
subsets of the full HAM10000 cohort (n=7,470), which -- unlike the ISIC-2019 dedup
cohort -- is already exactly one image per lesion by construction (verified:
ham10000_full.csv has 7,470 unique lesion_id values for 7,470 images). A plain i.i.d.
bootstrap over an already one-per-lesion population is not an approximation needing
correction; cluster-aware resampling would be a no-op there (every cluster has size 1).
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from concept_erasure import LeaceEraser

from downstream_stats_newmodels import compute_oof_indist, random_rank_k_rotation

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SEED = 42
N_BOOT = 2000
N_PCA = 256
DCA_THRESHOLD = 0.10
EMB_DIR = Path("../data/embeddings")
RESULTS_DIR = Path("../results")
rng = np.random.RandomState(SEED)

MODEL_KEYS = {
    "ResNet50": "resnet50", "DINOv2-base": "dinov2", "MONET": "monet",
    "EfficientNet-B3": "efficientnet", "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit", "CLIP-ViT-B/32": "clip", "PanDerm": "panderm",
}


def net_benefit_at(y_true, y_prob, pt):
    n = len(y_true)
    pred_pos = y_prob >= pt
    tp = int(((pred_pos) & (y_true == 1)).sum())
    fp = int(((pred_pos) & (y_true == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1 - pt))


def build_true_group_ids(diag_lesion_ids):
    n = len(diag_lesion_ids)
    group_id = np.arange(n)
    lesion_to_first_pos = {}
    for i, lid in enumerate(diag_lesion_ids):
        if pd.isna(lid):
            continue
        if lid not in lesion_to_first_pos:
            lesion_to_first_pos[lid] = i
        else:
            group_id[i] = lesion_to_first_pos[lid]
    return group_id


def cluster_bootstrap_ci(y_true, prob_b, prob_c, group_id, metric_fn, n_boot=N_BOOT, seed=SEED):
    unique_groups = np.unique(group_id)
    group_to_positions = {g: np.where(group_id == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        sampled_groups = rs.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_positions[g] for g in sampled_groups])
        if len(np.unique(y_true[idx])) < 2:
            continue
        deltas.append(metric_fn(y_true[idx], prob_c[idx]) - metric_fn(y_true[idx], prob_b[idx]))
    deltas = np.array(deltas)
    return np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)


def iid_bootstrap_ci(y_true, prob_b, prob_c, metric_fn, n_boot=N_BOOT, seed=SEED):
    n = len(y_true)
    rs = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rs.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        deltas.append(metric_fn(y_true[idx], prob_c[idx]) - metric_fn(y_true[idx], prob_b[idx]))
    deltas = np.array(deltas)
    return np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)


def ood_predictions(key, diag_mask, y_diag_full, Z_all):
    X_tr_full = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
    X_te_full = np.load(EMB_DIR / f"ham10000_full_{key}.npy").astype(np.float64)
    X_tr = X_tr_full[diag_mask]
    y_tr = y_diag_full[diag_mask]
    Z_tr = Z_all[diag_mask]
    n_comp = min(N_PCA, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(X_tr)
    X_tr_p, X_te_p = pca.transform(X_tr), pca.transform(X_te_full)
    scaler = StandardScaler().fit(X_tr_p)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_p), y_tr)
    score_b = clf.predict_proba(scaler.transform(X_te_p))[:, 1]
    eraser = LeaceEraser.fit(torch.from_numpy(X_tr_p), torch.from_numpy(Z_tr))
    X_tr_c = eraser(torch.from_numpy(X_tr_p)).numpy(); X_te_c = eraser(torch.from_numpy(X_te_p)).numpy()
    scaler = StandardScaler().fit(X_tr_c)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr_c), y_tr)
    score_c = clf.predict_proba(scaler.transform(X_te_c))[:, 1]
    return score_b, score_c


def ci_to_p_normal(lo, hi):
    """Normal-approximation two-sided p-value from a 95% bootstrap CI (same method
    already used for the paper's existing Holm-Bonferroni families)."""
    se = (hi - lo) / (2 * 1.96)
    point = (hi + lo) / 2
    if se == 0:
        return 0.0
    z = abs(point) / se
    return 2 * (1 - stats.norm.cdf(z))


def holm_bonferroni(pvals, alpha=0.05):
    """Standard Holm step-down: sort ascending; reject hypothesis at rank r (0-indexed)
    iff p_(r) < alpha/(n-r) AND every smaller-p hypothesis was also rejected."""
    order = np.argsort(pvals)
    n = len(pvals)
    reject = np.zeros(n, dtype=bool)
    adj = np.empty(n)
    running_max = 0.0
    still_rejecting = True
    for rank, idx in enumerate(order):
        threshold = alpha / (n - rank)
        adj_p = min(pvals[idx] * (n - rank), 1.0)
        running_max = max(running_max, adj_p)
        adj[idx] = running_max
        if still_rejecting and pvals[idx] < threshold:
            reject[idx] = True
        else:
            still_rejecting = False
    return reject, adj


def main():
    image_ids = np.load(EMB_DIR / "dedup_image_ids.npy", allow_pickle=True)
    meta = pd.read_csv("../data/isic2019/isic2019_merged_metadata_dedup.csv").set_index("image").reindex(image_ids).reset_index()
    archive = pd.read_csv("../data/isic_archive/isic2016-2020.csv", low_memory=False)[["isic_id", "lesion_id"]]
    meta = meta.merge(archive, left_on="image", right_on="isic_id", how="left")
    Z_all = meta[ARTIFACTS].fillna(0).astype(float).values
    diag_mask = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y_diag_full = (meta["benign_malignant"] == "Malignant").astype(int).values
    diag_lesion_ids = meta["lesion_id"].values[diag_mask]
    group_id = build_true_group_ids(diag_lesion_ids)

    rows = []
    for model_name, key in MODEL_KEYS.items():
        print(f"=== {model_name} ===")
        X_all = np.load(EMB_DIR / f"dedup_{key}.npy").astype(np.float64)
        oof, y_diag = compute_oof_indist(X_all, Z_all, y_diag_full, diag_mask, rank_k=len(ARTIFACTS))
        prob_b_id, prob_c_id = oof["B_pca_only"], oof["C_pca_leace"]
        prob_b_ood, prob_c_ood = ood_predictions(key, diag_mask, y_diag_full, Z_all)
        ham_full = pd.read_csv("../data/ham10000/ham10000_full.csv")
        ham_ids_order = np.load(EMB_DIR / "ham10000_full_image_ids.npy", allow_pickle=True)
        ham_full = ham_full.set_index("image_id").reindex(ham_ids_order).reset_index()
        y_ham = ham_full["malignant"].astype(int).values

        for regime, y_true, prob_b, prob_c, use_cluster in [
            ("in_distribution", y_diag, prob_b_id, prob_c_id, True),
            ("OOD_HAM10000", y_ham, prob_b_ood, prob_c_ood, False),
        ]:
            # Brier delta, cluster-aware when in-distribution
            if use_cluster:
                b_lo, b_hi = cluster_bootstrap_ci(y_true, prob_b, prob_c, group_id, brier_score_loss)
            else:
                b_lo, b_hi = iid_bootstrap_ci(y_true, prob_b, prob_c, brier_score_loss)
            brier_b = brier_score_loss(y_true, prob_b); brier_c = brier_score_loss(y_true, prob_c)

            # Net benefit @10% delta
            def nb_metric(yt, p, pt=DCA_THRESHOLD):
                return net_benefit_at(yt, p, pt)
            if use_cluster:
                nb_lo, nb_hi = cluster_bootstrap_ci(y_true, prob_b, prob_c, group_id, nb_metric)
            else:
                nb_lo, nb_hi = iid_bootstrap_ci(y_true, prob_b, prob_c, nb_metric)
            nb_b = net_benefit_at(y_true, prob_b, DCA_THRESHOLD); nb_c = net_benefit_at(y_true, prob_c, DCA_THRESHOLD)

            rows.append({
                "model": model_name, "regime": regime, "method": "lesion_cluster" if use_cluster else "iid",
                "brier_B": brier_b, "brier_C": brier_c, "delta_brier": brier_c - brier_b,
                "delta_brier_lo": b_lo, "delta_brier_hi": b_hi,
                "significant_brier": bool(b_lo > 0 or b_hi < 0),
                "nb10_B": nb_b, "nb10_C": nb_c, "delta_nb10": nb_c - nb_b,
                "delta_nb10_lo": nb_lo, "delta_nb10_hi": nb_hi,
                "significant_nb10": bool(nb_lo > 0 or nb_hi < 0),
            })
            print(f"  [{regime}] ({'cluster' if use_cluster else 'iid'}) "
                  f"Brier delta={brier_c-brier_b:+.4f} CI=[{b_lo:+.4f},{b_hi:+.4f}]  "
                  f"NB@10% delta={nb_c-nb_b:+.4f} CI=[{nb_lo:+.4f},{nb_hi:+.4f}]")
            pd.DataFrame(rows).to_csv(RESULTS_DIR / "rq_multiple_testing_extension.csv", index=False)

    df = pd.DataFrame(rows)

    # ---- Holm-Bonferroni: DCA net-benefit-change family (16 tests) ----
    pvals_nb = np.array([ci_to_p_normal(r.delta_nb10_lo, r.delta_nb10_hi) for r in df.itertuples()])
    reject_nb, adj_nb = holm_bonferroni(pvals_nb)
    df["nb10_pvalue_normal_approx"] = pvals_nb
    df["nb10_significant_after_holm"] = reject_nb
    df.to_csv(RESULTS_DIR / "rq_multiple_testing_extension.csv", index=False)
    print(f"\nDCA net-benefit-change family: {reject_nb.sum()}/{len(reject_nb)} significant after Holm-Bonferroni "
          f"(largest raw p = {pvals_nb.max():.4g})")

    # ---- Holm-Bonferroni: Brier-change family, RECOMPUTED with cluster-aware in-distribution CIs ----
    pvals_brier = np.array([ci_to_p_normal(r.delta_brier_lo, r.delta_brier_hi) for r in df.itertuples()])
    reject_brier, adj_brier = holm_bonferroni(pvals_brier)
    print(f"Brier-change family (in-dist now cluster-aware): {reject_brier.sum()}/{len(reject_brier)} significant "
          f"after Holm-Bonferroni (largest raw p = {pvals_brier.max():.4g})")

    # ---- Holm-Bonferroni: Sec. 4.5 melanoma-matched family (3 tests) ----
    mel = pd.read_csv(RESULTS_DIR / "rq_melanoma_matched_ood.csv")
    pvals_mel = np.array([ci_to_p_normal(r.delta_lo, r.delta_hi) for r in mel.itertuples()])
    reject_mel, adj_mel = holm_bonferroni(pvals_mel)
    mel["pvalue_normal_approx"] = pvals_mel
    mel["significant_after_holm"] = reject_mel
    mel.to_csv(RESULTS_DIR / "rq_melanoma_matched_ood_holm.csv", index=False)
    print(f"Sec 4.5 melanoma-matched family: {reject_mel.sum()}/{len(reject_mel)} significant after Holm-Bonferroni "
          f"(largest raw p = {pvals_mel.max():.4g})")
    print(mel[["model", "delta", "pvalue_normal_approx", "significant_after_holm"]])

    print("\nEXTENSION_DONE")


if __name__ == "__main__":
    main()
