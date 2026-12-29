"""Figures for the manuscript and the supplement, drawn from the tables in results/tables.

    python 10_figures.py            # all figures
    python 10_figures.py 3 S2       # selected figures

Main figures are written as 300 dpi TIFF (LZW) at 180 mm width, with PNG copies for preview.
Colour follows the analysis arm throughout: reference probe blue (circle), marginal erasure orange
(square), class-conditional erasure green (triangle), control or context series grey (diamond).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patches
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

import common as C

OUT = C.ROOT / "figures"
OUT.mkdir(exist_ok=True)
T = C.TABLES

MM = 1 / 25.4
FULL = 180 * MM
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ARM = {"B": dict(color=BLUE, marker="o", label="Reference probe"),
       "C": dict(color=ORANGE, marker="s", label="Marginal erasure"),
       "E": dict(color=GREEN, marker="^", label="Class-conditional erasure"),
       "D": dict(color=GREY, marker="D", label="Random-subspace control")}
MODELS = list(C.MODELS)
ART = C.ARTIFACTS
ART_LABEL = {"dark_corner": "Dark corner", "hair": "Hair", "gel_border": "Gel border", "gel_bubble": "Gel bubble",
             "ruler": "Ruler", "ink": "Ink marking", "patches": "Patch"}

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
})


SIGNED = matplotlib.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:.2f}".replace("-", "\u2212"))


def read(name):
    return pd.read_csv(T / f"{name}.csv")


def by_model(t):
    return t.set_index("model").reindex(MODELS)


def panel(ax, letter, title=None, x=-0.02, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
    if title:
        ax.text(x + 0.015, y, title, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")


def save(fig, name, tiff=True):
    """300 dpi RGB TIFF (LZW) for submission and a 200 dpi PNG for preview, both without embedded metadata."""
    tmp = OUT / f"{name}.tmp.png"
    fig.savefig(tmp, dpi=300)
    plt.close(fig)
    rgba = Image.open(tmp).convert("RGBA")
    im = Image.new("RGB", rgba.size, "white")
    im.paste(rgba, mask=rgba.split()[3])
    tmp.unlink()
    if tiff:
        im.save(OUT / f"{name}.tiff", compression="tiff_lzw", dpi=(300, 300))
        im.resize((im.width * 2 // 3, im.height * 2 // 3), Image.LANCZOS).save(OUT / f"{name}.png", dpi=(200, 200))
    else:
        im.save(OUT / f"{name}.png", dpi=(300, 300))
    print("wrote", name)


def interval(ax, x, lo, hi, ypos, arm, ms=4.5, **kw):
    st = ARM[arm]
    ax.plot([lo, hi], [ypos, ypos], color=st["color"], lw=1.2, solid_capstyle="round", zorder=2)
    ax.plot([x], [ypos], marker=st["marker"], ms=ms, color=st["color"], mec="white", mew=0.6, zorder=3, ls="none", **kw)


def arm_legend(ax, arms, **kw):
    handles = [Line2D([0], [0], marker=ARM[a]["marker"], color=ARM[a]["color"], lw=1.2, ms=4.5, mec="white", mew=0.6,
                      label=ARM[a]["label"]) for a in arms]
    return ax.legend(handles=handles, **kw)


# ----------------------------------------------------------------------------- Figure 1: design
def box(ax, x, y, w, h, text, fc="white", ec=AXIS, fs=8, weight="normal", align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.8, zorder=2))
    tx = x + w / 2 if align == "center" else x + 2
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, fontweight=weight, zorder=3, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2,
                                 shrinkA=0, shrinkB=0, zorder=1))


def fig1():
    f = json.load(open(T / "cohort_flow.json"))
    n = lambda k: f"{f[k]:,}"
    un = read("unannotated_images")
    n_un = int(un["n"].sum())
    n_bcc = int(un[un.diagnosis_3.str.startswith("Basal")]["n"].sum())
    n_scc = int(un[un.diagnosis_3.str.startswith("Squamous")]["n"].sum())
    n_mel = int(un[un.diagnosis_3.str.startswith("Melanoma")]["n"].sum())
    cl = read("cluster_level")
    cl = cl[cl.subset == "all"].iloc[0]
    src = read("external_artefact_by_source").set_index("source")
    lab = read("external_auroc")
    lab = lab[(lab.variant == "thumbnail") & (lab.subset == "labelled")].iloc[0]
    hl = pd.read_csv(C.ROOT / "results" / "lists" / "ham10000_lesions.csv")
    hl = hl[(hl.series == "vidir_molemax") & (hl.artefact_labels == 1)]
    mm_lab, mm_lab_mel = len(hl), int(hl.melanoma.sum())
    fig = plt.figure(figsize=(FULL, 150 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 150)
    ax.axis("off")
    soft = "#f4f8fe"

    ax.text(2, 146, "(A)", fontsize=10, fontweight="bold", va="center")
    ax.text(9, 146, "Cohorts (images; lesions where they differ)", fontsize=8.5, va="center")
    ax.text(33, 140.5, "Development: ISIC 2019", fontsize=8, fontweight="bold", ha="center")
    rows_y = [128, 110, 92, 70]
    box(ax, 3, rows_y[0], 60, 9, f"ISIC 2019 training images: {n('isic2019_training_images')}")
    box(ax, 3, rows_y[1], 60, 9, f"With DermArtifactDB artefact labels:\n{n('dermartifactdb_isic2019_images')}")
    box(ax, 3, rows_y[2], 60, 9, f"Not from HAM10000: {n('development_annotated')}")
    box(ax, 3, rows_y[3], 60, 14, f"Development cohort: {n('development_diagnosis')} images,\n{n('development_lesion_clusters')} lesion clusters\n"
                                  f"Melanoma {int(cl.n_melanoma_images):,} images ({int(cl.n_melanoma_clusters):,} lesions)\n"
                                  f"Benign {int(cl.n_benign_images):,} images ({int(cl.n_benign_clusters):,} lesions)", fc=soft, ec=BLUE)
    for y0, y1 in zip(rows_y[:-1], rows_y[1:]):
        arrow(ax, 33, y0, 33, y1 + (14.3 if y1 == rows_y[-1] else 9.3))
    ax.text(35, rows_y[0] - 4.6, f"{n_un:,} without labels: {n_bcc:,} basal cell and\n{n_scc:,} squamous cell carcinomas, {n_mel:,} melanomas",
            fontsize=7, color=INK2, va="center")
    ax.text(35, rows_y[1] - 4.5, f"{n('removed_ham10000_origin')} HAM10000 images removed", fontsize=7, color=INK2, va="center")
    facts = read("cohort_facts")
    ind = facts[facts["item"] == "development indeterminate"].set_index("level_2")["n"]
    ax.text(35, rows_y[2] - 4.5, f"{n('development_indeterminate')} indeterminate removed ({int(ind.get('Solar or actinic keratosis', 0)):,} actinic\n"
            f"keratoses, {int(ind.sum() - ind.get('Solar or actinic keratosis', 0))} atypical melanocytic neoplasm)", fontsize=7, color=INK2, va="center")

    ax.text(97, 140.5, "Second cohort: HAM10000", fontsize=8, fontweight="bold", ha="center")
    box(ax, 70, rows_y[0], 54, 9, f"{n('ham10000_images')} images of {n('ham10000_lesions')} lesions")
    box(ax, 70, rows_y[1], 54, 9, f"One image per lesion: {n('ham10000_one_per_lesion')}")
    box(ax, 70, rows_y[3] - 3.5, 54, 17.5, f"Evaluated: {n('ham10000_evaluated')} lesions\n{n('ham10000_melanoma')} melanoma, {n('ham10000_benign')} benign\n"
                                   f"Artefact labels: {int(lab.n):,} ({int(lab.n_melanoma)} melanomas)\n"
                                   f"MoleMax: {int(src.loc['vidir_molemax', 'n_evaluated']):,} ({int(src.loc['vidir_molemax', 'n_melanoma_evaluated'])} melanomas)\n"
                                   f"MoleMax labelled: {mm_lab:,} ({mm_lab_mel} melanomas)",
        fc=soft, ec=BLUE)
    arrow(ax, 97, rows_y[0], 97, rows_y[1] + 9.3)
    arrow(ax, 97, rows_y[1], 97, rows_y[3] + 14.3)
    ax.text(99, rows_y[1] - 6.5, f"{f['ham10000_excluded_bcc']} basal cell carcinomas and\n{f['ham10000_excluded_akiec']} actinic keratoses or intra-\nepithelial carcinomas removed",
            fontsize=7, color=INK2, va="center")

    ax.text(152, 140.5, "PH2 (supplement only)", fontsize=8, fontweight="bold", ha="center")
    box(ax, 130, rows_y[0], 46, 9, f"{n('ph2_images')} images of {n('ph2_images')} lesions")
    box(ax, 130, rows_y[3], 46, 14, f"Evaluated: {n('ph2_images')} lesions\n{f['ph2_melanoma']} melanoma, {f['ph2_images'] - f['ph2_melanoma']} naevi\n"
                                    "Artefact labels: all", fc=soft, ec=BLUE)
    arrow(ax, 153, rows_y[0], 153, rows_y[3] + 14.3)

    ax.text(2, 60, "(B)", fontsize=10, fontweight="bold", va="center")
    ax.text(9, 60, "Analysis of each of eight frozen image encoders", fontsize=8.5, va="center")
    y0, h = 36, 13
    box(ax, 3, y0, 22, h, "Dermoscopy\nthumbnail")
    box(ax, 30, y0, 24, h, "Frozen encoder\n(no fine-tuning)")
    box(ax, 59, y0, 26, h, "Embedding reduced\nto 256 principal\ncomponents")
    arrow(ax, 25, y0 + h / 2, 29.7, y0 + h / 2)
    arrow(ax, 54, y0 + h / 2, 58.7, y0 + h / 2)
    rows = [("B", "Reference probe: representation unchanged"),
            ("C", "Marginal erasure of the artefact labels (LEACE; SPLINCE)"),
            ("E", "Class-conditional erasure; task-conditional LEACE"),
            ("D", "References: labels permuted across images or within diagnosis")]
    for i, (a, text) in enumerate(rows):
        yy = 53 - i * 7.0
        box(ax, 92, yy - 2.8, 84, 5.6, "      " + text, fs=7.6, align="left", ec=ARM[a]["color"])
        ax.plot([95.5], [yy], marker=ARM[a]["marker"], ms=5, color=ARM[a]["color"], mec="white", mew=0.6, zorder=4)
        arrow(ax, 85, y0 + h / 2, 91.7, yy)
    box(ax, 3, 3, 173, 22,
        "A logistic-regression probe for melanoma is refitted to each representation under lesion-grouped five-fold cross-validation, every step\n"
        "fitted on the training folds. Benchmark: synthetic artefacts with a set association are added to the development labels only (reliance\n"
        "zero) or also to the embeddings as a fixed vector (reliance known), with exact labels or label errors, and with occurrence independent of\n"
        "the lesion, following it, or set by age, site and source. Two readouts are compared with the known reliance: the AUROC lost after erasure,\n"
        "and the difference in sensitivity between melanoma images with and without the artefact at one threshold and at thresholds matched\n"
        "within groups. Both readouts are then applied to the real labels and inside HAM10000; two dermatologists read hair blindly.",
        fs=7.3, fc="#fafafa")
    arrow(ax, 134, 29.2, 134, 25.3)
    save(fig, "Figure1")


# ----------------------------------------------------------------------------- shared helpers
def fig_label(fig, x, y, letter, title):
    fig.text(x, y, f"({letter})", fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.text(x + 0.035, y, title, fontsize=8.5, va="bottom", ha="left")


def med_range(t, col):
    v = t[col].astype(float)
    return v.median(), v.min(), v.max()


def rows_axis(ax, labels, xlabel):
    ypos = np.arange(len(labels))[::-1]
    ax.set_yticks(ypos, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    return ypos


def mark(ax, x, lo, hi, y, color, marker, filled=True, ms=4.4, lw=1.1):
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=2)
    ax.plot([x], [y], marker=marker, ms=ms, mfc=color if filled else "white", mec=color if not filled else "white",
            mew=0.9 if not filled else 0.6, ls="none", zorder=3)


def handle(color, marker, label, filled=True, line=True):
    return Line2D([0], [0], marker=marker, color=color, lw=1.1 if line else 0, ms=4.4, mfc=color if filled else "white",
                  mec=color if not filled else "white", mew=0.9 if not filled else 0.6, label=label)


# ----------------------------------------------------------------------------- Figure 2: benchmark, cost of erasure
BLUES = ["#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]


def band_curve(ax, x, med, lo, hi, color, marker, filled=True, ls="-", label=None):
    ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
    ax.plot(x, med, color=color, lw=1.1, ls=ls, zorder=2)
    ax.plot(x, med, ls="none", marker=marker, ms=4.0, mfc=color if filled else "white", mec=color if not filled else "white",
            mew=0.9 if not filled else 0.6, zorder=3, label=label)


def fig2():
    t = read("semisynthetic")
    L = read("semisynthetic_limits")
    fig = plt.figure(figsize=(FULL, 128 * MM))
    # (A) label-only, label information
    ax = fig.add_axes([0.08, 0.60, 0.36, 0.33])
    q = L[L.setting == "draws"].copy()
    q["absd"] = q["delta"].abs()
    for k, color, lab in zip([1.0, 4.0, 16.0, np.inf], BLUES, ["1 label draw", "Mean of 4 draws", "Mean of 16 draws", "Class prevalence (limit)"]):
        g = q[np.isclose(q.draws_per_image.astype(float), k) | (np.isinf(k) & np.isinf(q.draws_per_image.astype(float)))].groupby("absd")["cost_C"]
        x = np.array(sorted(g.groups))
        band_curve(ax, x, g.median().loc[x].values, g.min().loc[x].values, g.max().loc[x].values, color, "s", label=lab)
    ax.set_xlabel("Difference in prevalence (benign minus melanoma)")
    ax.set_xticks([0.05, 0.10, 0.186, 0.30], ["0.05", "0.10", "0.186", "0.30"])
    ax.set_ylabel("AUROC lost, marginal erasure")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 0.42)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.4, bbox_to_anchor=(0.0, 0.77), ncol=2, columnspacing=1.0)
    fig_label(fig, 0.01, 0.95, "A", "Reliance zero: label information used by the eraser")
    # (B) encoded, by delta
    ax = fig.add_axes([0.58, 0.60, 0.39, 0.33])
    q = t[t.scenario == "encoded_k3"].copy()
    q["absd"] = q["delta"].abs()
    x = np.array(sorted(q["absd"].unique()))
    for col, color, marker, filled, ls, lab in (("cost_C", ORANGE, "s", True, "-", "Marginal erasure"),
                                                ("cost_E", GREEN, "^", True, "-", "Class-conditional erasure"),
                                                ("cost_F", GREEN, "^", False, (0, (1, 1.5)), "Task-conditional LEACE"),
                                                ("oracle", INK2, "D", False, (0, (3, 2)), "Refitted reference cost"),
                                                ("reliance", INK, "o", False, (0, (3, 2)), "Known reliance")):
        g = q.groupby("absd")[col]
        band_curve(ax, x, g.median().loc[x].values, g.min().loc[x].values, g.max().loc[x].values, color, marker, filled, ls, lab)
    ax.set_xlabel("Difference in prevalence (benign minus melanoma)")
    ax.set_xticks([0, 0.10, 0.186, 0.30], ["0", "0.10", "0.186", "0.30"])
    ax.set_ylabel("AUROC")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.4)
    fig_label(fig, 0.51, 0.95, "B", "Encoded artefact (3 SD)")
    # (C) ratio to reliance at hair-like association
    ax = fig.add_axes([0.30, 0.14, 0.25, 0.32])
    items = [("encoded_k3", -0.186, "Exact labels, 3 SD"), ("encoded_k1.5", -0.186, "Exact labels, 1.5 SD"),
             ("encoded_k3_noisy", -0.16, "Random label errors"), ("encoded_k3_noisy_observed", -0.16, "Errors, observed dependence"),
             ("encoded_k3_noisy_score", -0.16, "Errors, upper dependence"), ("aligned_k3", -0.186, "Aligned direction"),
             ("joint3_k3", -0.186, "Three artefacts"), ("lesion_encoded_k3", -0.186, "Occurrence follows lesion")]
    ypos = np.arange(len(items))[::-1]
    for (sc, dl, _), yy in zip(items, ypos):
        sub = t[(t.scenario == sc) & np.isclose(t.delta, dl)]
        r = 100 * sub["ratio_E_reliance"]
        mark(ax, r.median(), r.min(), r.max(), yy, GREEN, "^")
    ax.set_yticks(ypos, [i[2] for i in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.axvline(100, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlabel("Class-conditional cost, % of reliance")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    fig_label(fig, 0.01, 0.48, "C", "Hair-like association: class-conditional erasure against reliance")
    # (D) zero reliance
    ax = fig.add_axes([0.80, 0.14, 0.17, 0.32])
    items = [("label_only", "Independent of lesion"), ("subcollection_label_only", "Sub-collection label"),
             ("lesion10_label_only", "Follows lesion, 0.10 SD"), ("lesion_label_only", "Follows lesion, 0.20 SD")]
    ypos = np.arange(len(items))[::-1]
    for (sc, _), yy in zip(items, ypos):
        sub = t[(t.scenario == sc) & np.isclose(t.delta, -0.186)]
        for col, color, marker, dy in (("cost_C", ORANGE, "s", 0.18), ("cost_E", GREEN, "^", -0.18)):
            m_, lo, hi = med_range(sub, col)
            mark(ax, m_, lo, hi, yy + dy, color, marker)
    enc = t[(t.scenario == "encoded_k3") & np.isclose(t.delta, -0.186)]["reliance"]
    ax.axvspan(enc.min(), enc.max(), color="#ececec", zorder=0, lw=0)
    ax.set_yticks(ypos, [i[1] for i in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("AUROC lost")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.8)
    fig.legend(handles=[handle(ORANGE, "s", "Marginal erasure"), handle(GREEN, "^", "Class-conditional erasure"),
                        matplotlib.patches.Patch(fc="#ececec", ec="none", label="Reliance of the encoded artefact (3 SD)")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7, handletextpad=0.4, columnspacing=1.0)
    fig_label(fig, 0.585, 0.48, "D", "Reliance zero, by occurrence")
    save(fig, "Figure2")


# ----------------------------------------------------------------------------- Figure 3: benchmark, missed melanomas
def fig3():
    """Benchmark: missed melanomas against known reliance (both thresholds, lesion sweep, reader-informed errors)."""
    t = read("semisynthetic")
    rb = read("revision_benchmark")
    rx = read("revision_benchmark_original_scenarios")
    H = -0.186
    DARK = "#4d4d4d"

    def sub(tab, sc, d=H):
        q = tab[tab.scenario == sc]
        return q[np.isclose(q.delta, d)] if d is not None else q

    # scenario, source of the one-threshold values, source and column of the matched values
    items = [("Independent of lesion, no reliance", ("orig", "label_only"), ("rb", "label_only")),
             ("Sub-collection label, no reliance", ("orig", "subcollection_label_only"), ("rx", "subcollection_label_only")),
             ("Age, site and source, no reliance", ("rb", "attributes_x1_label_only"), ("rb", "attributes_x1_label_only")),
             ("Follows lesion (0.10 SD), no reliance", ("orig", "lesion10_label_only"), ("rx", "lesion10_label_only")),
             ("Follows lesion (0.20 SD), no reliance", ("orig", "lesion_label_only"), ("rx", "lesion_label_only")),
             ("Encoded 1.5 SD (reliance)", ("orig", "encoded_k1.5"), None),
             ("Encoded 3 SD (reliance)", ("orig", "encoded_k3"), ("rb", "encoded_k3")),
             ("Follows lesion and encoded 3 SD", ("orig", "lesion_encoded_k3"), ("rx", "lesion_encoded_k3"))]
    src = {"orig": t, "rb": rb, "rx": rx}
    fig = plt.figure(figsize=(FULL, 150 * MM))
    for i, (what, title) in enumerate((("sens", "Sensitivity, melanoma images"), ("spec", "Specificity, benign images"))):
        ax = fig.add_axes([0.31 + i * 0.36, 0.60, 0.30, 0.34])
        ypos = rows_axis(ax, [it[0] for it in items] if i == 0 else [""] * len(items), "With minus without the artefact (points)")
        if i:
            ax.set_yticklabels([])
        for (lab, (s_src, sc), msrc), yy in zip(items, ypos):
            q = sub(src[s_src], sc)
            if s_src == "orig":
                cols = (f"{what}gap90_B", f"{what}gap90_B_off")
            else:
                cols = (f"{what}gap_pooled_B_true", f"{what}gap_pooled_Boff_true")
            for col, filled, dy in ((cols[0], True, 0.22), (cols[1], False, 0.0)):
                m_, lo, hi = med_range(q, col)
                mark(ax, 100 * m_, 100 * lo, 100 * hi, yy + dy, BLUE, "o", filled)
            if what == "sens" and msrc is not None:
                qm = sub(src[msrc[0]], msrc[1])
                m_, lo, hi = med_range(qm, "sensgap_matched_B_true")
                mark(ax, 100 * m_, 100 * lo, 100 * hi, yy - 0.22, DARK, "D", True, ms=3.8)
        ax.margins(x=0.05)
        fig_label(fig, 0.31 + i * 0.36 - (0.29 if i == 0 else 0.01), 0.955, "AB"[i], title)
    fig.legend(handles=[handle(BLUE, "o", "One threshold"), handle(BLUE, "o", "One threshold, artefact's effect removed", filled=False),
                       handle(DARK, "D", "Thresholds matched within groups")],
               loc="center", ncol=3, bbox_to_anchor=(0.52, 0.505), columnspacing=1.4, handletextpad=0.4)
    # (C) sweep of lesion dependence
    ax = fig.add_axes([0.075, 0.09, 0.33, 0.30])
    levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    for col, color, marker, lab in (("sensgap_pooled_B_true", BLUE, "o", "One threshold"), ("sensgap_matched_B_true", DARK, "D", "Thresholds matched within groups")):
        med, lo, hi = [], [], []
        for lv in levels:
            q = rb[rb.scenario == f"lesionsweep_{lv:.2f}"]
            a, b_, c_ = med_range(q, col)
            med.append(100 * a); lo.append(100 * b_); hi.append(100 * c_)
        band_curve(ax, levels, med, lo, hi, color, marker, label=lab)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_xticks(levels, ["0", "0.05", "0.10", "0.15", "0.20", "0.30"])
    ax.set_xlabel("Lesion dependence: within-class shift of the reference score (SD)")
    ax.set_ylabel("Sensitivity difference (points)")
    ax.legend(loc="lower left", handletextpad=0.4)
    ax.margins(x=0.04)
    fig_label(fig, 0.005, 0.425, "C", "Occurrence follows the lesion, no reliance")
    # (D) reader-informed label errors
    ax = fig.add_axes([0.715, 0.14, 0.265, 0.25])
    ritems = [("No reliance, random errors", "reader_drop_fp00_random_label_only"),
              ("No reliance, errors follow image", "reader_drop_fp00_score_label_only"),
              ("Encoded, random errors", "reader_drop_fp00_random_k3"),
              ("Encoded, errors follow image", "reader_drop_fp00_score_k3")]
    ypos = rows_axis(ax, [r_[0] for r_ in ritems], "With minus without the artefact (points)")
    for (lab, sc), yy in zip(ritems, ypos):
        q = rb[rb.scenario == sc]
        for col, marker, dy in (("sensgap_pooled_B_true", "o", 0.14), ("sensgap_pooled_B_obs", "s", -0.14)):
            m_, lo, hi = med_range(q, col)
            mark(ax, 100 * m_, 100 * lo, 100 * hi, yy + dy, BLUE, marker, True)
    fig.legend(handles=[handle(BLUE, "o", "Grouped by true label"), handle(BLUE, "s", "Grouped by observed label")],
               loc="lower center", bbox_to_anchor=(0.725, 0.0), ncol=2, handletextpad=0.4, columnspacing=1.2)
    ax.margins(x=0.06)
    fig_label(fig, 0.47, 0.425, "D", "Label errors at the rates of the blinded reading")
    save(fig, "Figure3")


# ----------------------------------------------------------------------------- Figure 4: real labels
def band(ax, lo, hi, yy, h=0.42):
    ax.add_patch(matplotlib.patches.Rectangle((lo, yy - h), hi - lo, 2 * h, fc="#ececec", ec="none", zorder=0))


def fig4():
    dev = by_model(read("auroc_development"))
    nulls = read("reference_distributions")
    est = by_model(read("association_estimates"))
    hi_ = read("ham_internal")
    fig = plt.figure(figsize=(FULL, 170 * MM))
    w, h = 0.33, 0.32
    ax = fig.add_axes([0.155, 0.60, w, h])
    ypos = rows_axis(ax, MODELS, "AUROC lost after erasure")
    for yy, m in zip(ypos, MODELS):
        q = nulls[(nulls.model == m) & (nulls.cohort == "development")]
        pa = q[q.null == "permuted"]
        band(ax, -pa["null_max"].iloc[0], -pa["null_min"].iloc[0], yy)
        r = dev.loc[m]
        mark(ax, -r.d_CB, -r.d_CB_hi, -r.d_CB_lo, yy + 0.27, ORANGE, "s")
        mark(ax, -r.d_EB, -r.d_EB_hi, -r.d_EB_lo, yy + 0.09, GREEN, "^")
        mark(ax, -r.d_FB, -r.d_FB_hi, -r.d_FB_lo, yy - 0.09, GREEN, "^", filled=False)
        pw = q[q.null == "conditional"]
        mark(ax, -pw["null_mean"].iloc[0], -pw["null_max"].iloc[0], -pw["null_min"].iloc[0], yy - 0.27, INK, "D")
    fig_label(fig, 0.005, 0.60 + h + 0.015, "A", "Development: cost of erasure")
    ax = fig.add_axes([0.655, 0.60, w, h])
    ypos = rows_axis(ax, MODELS, "AUROC lost")
    for yy, m in zip(ypos, MODELS):
        r = est.loc[m]
        mark(ax, r.fall_balanced_test, r.fall_balanced_test_lo, r.fall_balanced_test_hi, yy + 0.22, BLUE, "o")
        mark(ax, r.cost_C_same_profile_test, r.cost_C_same_profile_test_lo, r.cost_C_same_profile_test_hi, yy, ORANGE, "s")
        mark(ax, r.cost_C_balanced_test, r.cost_C_balanced_test_lo, r.cost_C_balanced_test_hi, yy - 0.22, ORANGE, "s", filled=False)
    ax.legend(handles=[handle(BLUE, "o", "Reference: fall to balanced"), handle(ORANGE, "s", "Marginal, same-profile"),
                       handle(ORANGE, "s", "Marginal, balanced", filled=False)], loc="upper left", bbox_to_anchor=(-0.42, -0.15),
              ncol=2, fontsize=6.8, handletextpad=0.3, columnspacing=0.8)
    fig_label(fig, 0.505, 0.60 + h + 0.015, "B", "Development: balanced and same-profile subsamples")
    axs = []
    for i, (subset, title) in enumerate((("labelled", "HAM10000: all labelled lesions"), ("labelled outside MoleMax", "HAM10000: outside MoleMax"))):
        ax = fig.add_axes([0.155 + i * 0.5, 0.13, w, h])
        axs.append(ax)
        ypos = rows_axis(ax, MODELS, "AUROC lost after erasure")
        sub = hi_[hi_.subset == subset].set_index("model")
        for yy, m in zip(ypos, MODELS):
            r = sub.loc[m]
            band(ax, r["perm_across_p2.5"], r["perm_across_p97.5"], yy)
            mark(ax, r.cost_C, r.cost_C_lo, r.cost_C_hi, yy + 0.27, ORANGE, "s")
            mark(ax, r.cost_E, r.cost_E_lo, r.cost_E_hi, yy + 0.09, GREEN, "^")
            mark(ax, r.cost_F, r.cost_F_lo, r.cost_F_hi, yy - 0.09, GREEN, "^", filled=False)
            mark(ax, r.perm_within, r["perm_within_p2.5"], r["perm_within_p97.5"], yy - 0.27, INK, "D")
        fig_label(fig, 0.005 + i * 0.5, 0.13 + h + 0.015, "C" if i == 0 else "D", title)
    lo = min(a.get_xlim()[0] for a in axs)
    hi = max(a.get_xlim()[1] for a in axs)
    for a in axs:
        a.set_xlim(lo, hi)
    fig.legend(handles=[handle(ORANGE, "s", "Marginal erasure"), handle(GREEN, "^", "Class-conditional erasure"),
                        handle(GREEN, "^", "Task-conditional LEACE", filled=False), handle(INK, "D", "Labels permuted within diagnosis"),
                        matplotlib.patches.Patch(fc="#ececec", ec="none", label="Labels permuted across images or lesions")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handletextpad=0.4, fontsize=7)
    save(fig, "Figure4")


# ----------------------------------------------------------------------------- Figure 5: missed melanomas with the real labels
def median_encoder_interval(q, col):
    q = q.dropna(subset=[col]).sort_values(col)
    r = q.iloc[(len(q) - 1) // 2]
    return r[col + "_lo"], r[col + "_hi"]


def strip(ax, t, items, regimes, xlabel, show_n=True):
    ypos = rows_axis(ax, [i[2] for i in items], xlabel)
    for (comp, within, _), yy in zip(items, ypos):
        q = t[(t.comparison == comp) & (t.within == within)]
        if q.empty:
            continue
        offs = np.linspace(0.24, -0.24, len(regimes)) if len(regimes) > 1 else [0.0]
        for (col, color, marker, filled, _), dy in zip(regimes, offs):
            if col not in q or q[col].isna().all():
                continue
            m_, lo, hi = med_range(q.dropna(subset=[col]), col)
            ilo, ihi = median_encoder_interval(q, col)
            ax.plot([100 * ilo, 100 * ihi], [yy + dy, yy + dy], color=color, lw=0.6, alpha=0.8, zorder=1)
            mark(ax, 100 * m_, 100 * lo, 100 * hi, yy + dy, color, marker, filled, lw=2.0)
        if show_n:
            r = q.iloc[0]
            ax.text(1.02, yy, f"{int(r.n_mel_A):,}/{int(r.n_mel_B):,}", transform=ax.get_yaxis_transform(), fontsize=6.3, color=INK2, va="center")


def fig5():
    t = read("operating_strata")
    regimes = [("sens_diff_pooled90", BLUE, "o", True, "One threshold, 90% specificity"),
               ("sens_diff_matched90", GREEN, "^", True, "Thresholds within groups, 90% specificity"),
               ("sens_diff_pooled95", INK, "D", False, "One threshold, 95% sensitivity")]
    spec_regimes = [(c.replace("sens_", "spec_"), col, m, f, lab) for c, col, m, f, lab in regimes]
    fig = plt.figure(figsize=(FULL, 165 * MM))
    arts = [(f"{a}: with against without", "all images", ART_LABEL[a]) for a in ("hair", "dark_corner", "gel_bubble", "ruler", "gel_border", "ink")]
    ax = fig.add_axes([0.12, 0.60, 0.29, 0.33])
    strip(ax, t, arts, regimes, "Difference in sensitivity (points)")
    fig_label(fig, 0.005, 0.945, "A", "Artefacts: melanoma images")
    ax = fig.add_axes([0.68, 0.60, 0.29, 0.33])
    strip(ax, t, arts, [spec_regimes[0], spec_regimes[2]], "Difference in specificity (points)", show_n=False)
    fig_label(fig, 0.555, 0.945, "B", "Artefacts: benign images")
    hair = [("hair: with against without", w, lab) for w, lab in
            (("Barcelona", "Barcelona"), ("earlier challenges", "Earlier challenges"), ("stratified by sub-collection", "By sub-collection"),
             ("site: trunk", "Trunk"), ("site: head and neck", "Head and neck"), ("site: upper extremity", "Upper extremity"),
             ("site: lower extremity", "Lower extremity"), ("age under 60", "Age under 60"), ("age 60 or over", "Age 60 or over"),
             ("women", "Women"), ("men", "Men"))]
    ax = fig.add_axes([0.17, 0.09, 0.24, 0.42])
    strip(ax, t, hair, regimes[:1], "Difference in sensitivity (points)")
    fig_label(fig, 0.005, 0.525, "C", "Hair within groups (one threshold)")
    strata = [("head and neck against trunk", "all images", "Head and neck vs trunk"),
              ("upper extremity against trunk", "all images", "Upper extremity vs trunk"),
              ("lower extremity against trunk", "all images", "Lower extremity vs trunk"),
              ("under 40 against 60 or over", "all images", "Age <40 vs ≥60"), ("40 to 59 against 60 or over", "all images", "Age 40–59 vs ≥60"),
              ("women against men", "all images", "Women vs men"), ("earlier challenges against Barcelona", "all images", "Earlier vs Barcelona"),
              ("melanoma in situ against invasive melanoma", "earlier challenges", "In situ vs invasiveᵃ"),
              ("melanoma in situ against invasive melanoma", "earlier challenges, stratified by sub-collection", "In situ vs invasive,\nby sub-collectionᵃ")]
    ax = fig.add_axes([0.73, 0.09, 0.20, 0.42])
    strip(ax, t, strata, regimes[:2], "Difference in sensitivity (points)")
    fig_label(fig, 0.53, 0.525, "D", "Other strata")
    fig.legend(handles=[handle(c, m_, lab, filled=f) for _, c, m_, f, lab in regimes], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handletextpad=0.4, fontsize=7)
    save(fig, "Figure5")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(FIGS)
    for k in wanted:
        FIGS[k]()
