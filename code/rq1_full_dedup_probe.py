#!/usr/bin/env python3
"""RQ1 FULL SCALE (n=20,599): for each model's frozen embeddings, fit a linear probe
(logistic regression) per artifact type to measure linear decodability. 5-fold CV AUROC
is the exposure metric. Also fits a probe for the diagnosis (malignant vs benign) task
as a baseline sanity check. Mirrors rq1_pilot_probe.py but on the full ISIC-2019 set."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

EMB_DIR = "../data/embeddings"
META_CSV = "../data/isic2019/isic2019_merged_metadata_dedup.csv"
ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]

df = pd.read_csv(META_CSV)
ids_order = np.load(f"{EMB_DIR}/dedup_image_ids.npy", allow_pickle=True)
df = df.set_index("image").loc[ids_order].reset_index()
assert (df["image"].values == ids_order).all()

models = {
    "ResNet50 (ImageNet)": np.load(f"{EMB_DIR}/dedup_resnet50.npy"),
    "DINOv2-base": np.load(f"{EMB_DIR}/dedup_dinov2.npy"),
    "MONET (dermatology CLIP)": np.load(f"{EMB_DIR}/dedup_monet.npy"),
}

results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, X in models.items():
    print(f"\n=== {model_name} (X shape {X.shape}) ===")
    for artifact in ARTIFACTS:
        y = df[artifact].fillna(0).astype(int).values
        if y.sum() < 10 or y.sum() > len(y) - 10:
            results.append({"model": model_name, "target": artifact, "n_pos": int(y.sum()),
                             "auroc_mean": np.nan, "auroc_std": np.nan, "note": "skipped (too few pos/neg)"})
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
        print(f"  {artifact:12s} n_pos={int(y.sum()):5d}  AUROC={scores.mean():.3f} +/- {scores.std():.3f}")
        results.append({"model": model_name, "target": artifact, "n_pos": int(y.sum()),
                         "auroc_mean": scores.mean(), "auroc_std": scores.std(), "note": ""})

    # Diagnosis baseline (malignant vs benign, dropping indeterminate)
    mask = df["benign_malignant"].isin(["Benign", "Malignant"])
    y_diag = (df.loc[mask, "benign_malignant"] == "Malignant").astype(int).values
    X_diag = X[mask.values]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    scores = cross_val_score(clf, X_diag, y_diag, cv=cv, scoring="roc_auc", n_jobs=1)
    print(f"  {'DIAGNOSIS':12s} n_pos={int(y_diag.sum()):5d}  AUROC={scores.mean():.3f} +/- {scores.std():.3f}")
    results.append({"model": model_name, "target": "DIAGNOSIS(malignant)", "n_pos": int(y_diag.sum()),
                     "auroc_mean": scores.mean(), "auroc_std": scores.std(), "note": ""})

res_df = pd.DataFrame(results)
res_df.to_csv("../results/rq1_full_decodability_dedup.csv", index=False)

pd.set_option("display.width", 140)
pd.set_option("display.max_rows", 100)
print("\n" + res_df.round(3).to_string(index=False))
print("\nSaved -> ../results/rq1_full_decodability_dedup.csv")
