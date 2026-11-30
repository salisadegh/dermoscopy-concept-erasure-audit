import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

models = ["ResNet50","DINOv2-base","MONET","EfficientNet-B3","ConvNeXt-Tiny","ViT-B/16","CLIP-ViT-B/32","PanDerm"]

# ---------- Figure 1: Cohort flow (CONSORT-style) ----------
fig, ax = plt.subplots(figsize=(7.5, 9))
ax.axis("off")

def box(x, y, w, h, text, fc="#eef3fb", ec="#2c3e60"):
    rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=9, zorder=3, wrap=True)

def arrow(x, y1, y2):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e60", lw=1.3), zorder=1)

W, cx = 5.6, 3.0
y = 16.6
box(cx-W/2, y, W, 1.0, "ISIC-2019 training pool\n(n = 20,599 label rows)\nHTTP range requests, remotezip,\nno full 4.1 GB download")
arrow(cx, y, y-0.9); y -= 1.0
box(cx-W/2, y-0.9, W, 0.9, "Exact image-ID match vs. HAM10000's\nfull 10,015-image release\n9,083 overlapping images removed", fc="#fdecec")
arrow(cx, y-0.9, y-1.9); y -= 2.0
box(cx-W/2, y-0.9, W, 0.9, "Deduplicated, HAM10000-leakage-free\nin-distribution cohort\nn = 11,516 images")
arrow(cx, y-0.9, y-1.9); y -= 2.0
box(cx-W/2, y-0.9, W, 0.9, "Diagnosis-labelled subset used\nfor all AUROC analyses\nn = 10,778  (5,105 lesion clusters;\nmalignant/melanoma = 2,849)")
y -= 2.3
box(cx-W/2, y-1.1, W, 1.1, "Genuinely held-out external cohort\nHAM10000, n = 7,470\n(one image per lesion;\nmelanoma-matched n = 6,915)", fc="#eafaf0")

ax.text(cx, 17.9, "Figure. Cohort construction (corrected, HAM10000-leakage-free)", ha="center", fontsize=11, fontweight="bold")
ax.set_xlim(0, 6.0)
ax.set_ylim(y-1.6, 18.3)
plt.tight_layout()
plt.savefig("fig_cohort_flow_v2.png", bbox_inches="tight")
plt.close()

# ---------- Figure 2: Pipeline diagram (8 models) ----------
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axis("off")

def pbox(x, y, w, h, text, fc="#eef3fb", ec="#2c3e60", fs=9):
    rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, zorder=3)

def harrow(x1, x2, y):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e60", lw=1.3), zorder=1)

pbox(0.2, 3.6, 2.0, 1.4, "Dermoscopy\nimage")
harrow(2.2, 2.9, 4.3)

pbox(2.9, 1.0, 2.4, 6.0,
     "Frozen embeddings,\n8 models:\nResNet50 (2048-d)\nDINOv2-base (768-d)\nMONET (768-d)\nEfficientNet-B3 (1536-d)\nConvNeXt-Tiny (768-d)\nViT-B/16 (768-d)\nCLIP-ViT-B/32 (512-d)\nPanDerm (768-d)",
     fc="#fff6e0", fs=8.5)
harrow(5.4, 5.9, 4.3)

pbox(5.9, 3.6, 1.7, 1.4, "PCA(256)\n(train fold only)")
harrow(7.7, 8.3, 4.3)

pbox(8.3, 3.6, 1.9, 1.4, "LEACE\nconcept erasure\n(7 artifacts,\njoint)", fc="#fdecec")
harrow(10.3, 10.9, 4.3)

pbox(10.9, 3.6, 2.1, 1.4, "Linear probe\n(diagnosis)\nAUROC, bootstrap CI\n4 arms: A/B/C/D")

ax.text(6.6, 8.3, "Figure. Audit pipeline (8-model, dimension-matched A/B/C/D design)",
        ha="center", fontsize=11, fontweight="bold")
ax.set_xlim(0, 13.2)
ax.set_ylim(0.5, 8.8)
plt.tight_layout()
plt.savefig("fig_pipeline_v2.png", bbox_inches="tight")
plt.close()

# ---------- Figure 3: Calibration / DCA (8 models, corrected cohort) ----------
df = pd.read_csv("../results_v2/rq_calibration_dca_v2.csv")
df_id = df[df.regime=="in_distribution"].set_index("model").loc[models]
df_ood = df[df.regime=="OOD_melanoma_matched"].set_index("model").loc[models]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
x = np.arange(len(models))
w = 0.35

for ax, dsub, title in zip(axes, [df_id, df_ood], ["In-distribution (n=10,778)", "External, melanoma-matched (n=6,915)"]):
    ax.bar(x - w/2, dsub["brier_B"], width=w, label="B: PCA-only", color="#6a8fc9")
    ax.bar(x + w/2, dsub["brier_C"], width=w, label="C: PCA→LEACE", color="#d97a6c")
    for i, sig in enumerate(dsub["delta_brier_sig"]):
        if sig:
            ax.text(i, max(dsub["brier_B"].iloc[i], dsub["brier_C"].iloc[i]) + 0.004, "*", ha="center", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Brier score (lower = better)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)

fig.suptitle("Figure. Calibration cost of erasure, all 8 models (corrected n=11,516 cohort); * = significant after Holm-Bonferroni", fontsize=10.5)
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig("fig_calibration_dca_v2.png", bbox_inches="tight")
plt.close()

print("done")
