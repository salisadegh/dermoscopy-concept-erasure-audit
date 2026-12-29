"""Blinded dermatologist reading of hair in a stratified sample of development images.

    python 27_blinded_reading.py --sample     # draw the sample (writes data/reader_review/hair_sample.csv)
    python 27_blinded_reading.py              # analyse the returned reading

Sample: one image per lesion cluster, 50 clusters in each cell of diagnosis (melanoma, benign) by
automated hair label (present, absent), excluding the ten images reviewed in Parts A and B of the
reading form. The 200 images were shown in random order under codes C001-C200 without diagnosis or
labels, at up to 1,024 pixels on the longer side. For each image the reader recorded hair anywhere
in the image (yes, no, unsure) and, if hair was present, hair over the lesion (yes, no, unsure).

Estimates for the development cohort weight each cell by its number of development images.
Intervals: 2,000 bootstrap resamples within the four cells (percentile).

The same reader reviewed the photographs of the two pixel-identical pairs with contradictory records
and of the melanomas recorded in patients aged 15 or less (data/reader_review/record_review.csv).

Writes results/tables/blinded_hair_reading.csv.
"""
import sys

import numpy as np
import pandas as pd

import common as C

SEED = 20261202
N_PER_CELL = 50
N_BOOT = 2000
REVIEWED = {"ISIC_0067502", "ISIC_0067980", "ISIC_0069013", "ISIC_0071017", "ISIC_0000159",
            "ISIC_0000165", "ISIC_0010094", "ISIC_0058496", "ISIC_0063362", "ISIC_0064060"}
DIR = C.ROOT / "data" / "reader_review"


def development():
    isic = C.load_isic()
    dev = pd.read_csv(C.ROOT / "results" / "lists" / "development_images.csv")
    return dev.merge(isic.meta[["image", "hair"]], on="image", how="left")


def draw_sample():
    x = development()
    x = x[~x["image"].isin(REVIEWED)]
    rs = np.random.RandomState(SEED)
    x = x.sample(frac=1, random_state=rs).drop_duplicates("cluster")
    s = pd.concat([g.sample(N_PER_CELL, random_state=rs) for _, g in x.groupby(["melanoma", "hair"])])
    s = s.sample(frac=1, random_state=rs).reset_index(drop=True)
    s.insert(0, "code", [f"C{i + 1:03d}" for i in range(len(s))])
    return s[["code", "image", "melanoma", "hair", "source", "cluster"]]


def cell_weights():
    x = development()
    return x.groupby(["melanoma", "hair"]).size()


def estimates(d, w, unsure):
    """Cohort-weighted quantities; unsure readings dropped ('drop') or counted as 'no' or 'yes'."""
    r = d["reader_hair"].copy()
    if unsure == "drop":
        d = d[r != "unsure"]
        r = r[r != "unsure"]
    else:
        r = r.replace({"unsure": unsure})
    d = d.assign(rh=(r == "yes").astype(float))
    p = d.groupby(["melanoma", "hair"])["rh"].mean()           # reader prevalence within each cell
    out = {}
    for m, name in ((0, "benign"), (1, "melanoma")):
        n0, n1 = w[(m, 0)], w[(m, 1)]
        prev = (n1 * p[(m, 1)] + n0 * p[(m, 0)]) / (n0 + n1)
        out[f"reader_prevalence_{name}"] = prev
        out[f"label_sensitivity_{name}"] = n1 * p[(m, 1)] / (n1 * p[(m, 1)] + n0 * p[(m, 0)])
        out[f"label_ppv_{name}"] = p[(m, 1)]
        out[f"hair_in_label_negatives_{name}"] = p[(m, 0)]
    out["label_sensitivity_difference"] = out["label_sensitivity_melanoma"] - out["label_sensitivity_benign"]
    odds = lambda q: q / (1 - q)
    out["reader_odds_ratio"] = odds(out["reader_prevalence_melanoma"]) / odds(out["reader_prevalence_benign"])
    return out


def over_lesion(d, w):
    """Hair over the lesion among all images (unsure about hair or over the lesion dropped)."""
    ok = (d["reader_hair"] != "unsure") & ~((d["reader_hair"] == "yes") & (d["reader_over"] == "unsure"))
    d = d[ok].assign(o=((d["reader_hair"] == "yes") & (d["reader_over"] == "yes")).astype(float))
    p = d.groupby(["melanoma", "hair"])["o"].mean()
    out = {}
    for m, name in ((0, "benign"), (1, "melanoma")):
        n0, n1 = w[(m, 0)], w[(m, 1)]
        out[f"over_lesion_{name}"] = (n1 * p[(m, 1)] + n0 * p[(m, 0)]) / (n0 + n1)
    return out


def analyse():
    d = pd.read_csv(DIR / "hair_reading.csv")
    w = cell_weights()
    rs = np.random.RandomState(SEED)
    cells = [g.index.values for _, g in d.groupby(["melanoma", "hair"])]
    rows = []
    for unsure in ("drop", "no", "yes"):
        est = estimates(d, w, unsure)
        if unsure == "drop":
            est.update(over_lesion(d, w))
        boot = []
        for _ in range(N_BOOT):
            idx = np.concatenate([rs.choice(c, len(c), replace=True) for c in cells])
            b = d.loc[idx].reset_index(drop=True)
            e = estimates(b, w, unsure)
            if unsure == "drop":
                e.update(over_lesion(b, w))
            boot.append(e)
        boot = pd.DataFrame(boot)
        for k, v in est.items():
            rows.append(dict(unsure=unsure, quantity=k, estimate=v,
                             lo=np.nanpercentile(boot[k], 2.5), hi=np.nanpercentile(boot[k], 97.5)))
    counts = d.groupby(["melanoma", "hair", "reader_hair"]).size().rename("n").reset_index()
    for _, r in counts.iterrows():
        rows.append(dict(unsure="counts", quantity=f"n_{'melanoma' if r.melanoma else 'benign'}_label{int(r.hair)}_{r.reader_hair}",
                         estimate=r.n, lo=np.nan, hi=np.nan))
    over = d[d["reader_hair"] == "yes"].groupby(["melanoma", "hair", "reader_over"]).size()      # among images read with hair
    for (m, h, a), n in over.items():
        rows.append(dict(unsure="counts", quantity=f"over_{'melanoma' if m else 'benign'}_label{int(h)}_{a}",
                         estimate=n, lo=np.nan, hi=np.nan))
    rv = pd.read_csv(DIR / "record_review.csv")
    b = rv[rv["part"].str.startswith("B")]
    rows += [dict(unsure="counts", quantity="review_children_lesions", estimate=b["part"].nunique(), lo=np.nan, hi=np.nan),
             dict(unsure="counts", quantity="review_children_compatible",
                  estimate=int(((b["question"] == "Compatible with melanoma") & (b["answer"] == "yes")).sum()), lo=np.nan, hi=np.nan),
             dict(unsure="counts", quantity="review_pairs_exclude",
                  estimate=int(((rv["part"] == "A") & (rv["answer"] == "exclude all four records")).sum()), lo=np.nan, hi=np.nan)]
    for (m, h), n in w.items():
        rows.append(dict(unsure="counts", quantity=f"N_development_{'melanoma' if m else 'benign'}_label{int(h)}",
                         estimate=n, lo=np.nan, hi=np.nan))
    rows.append(dict(unsure="counts", quantity="n_read", estimate=len(d), lo=np.nan, hi=np.nan))
    pd.DataFrame(rows).to_csv(C.TABLES / "blinded_hair_reading.csv", index=False)


if __name__ == "__main__":
    if "--sample" in sys.argv:
        DIR.mkdir(parents=True, exist_ok=True)
        draw_sample().to_csv(DIR / "hair_sample.csv", index=False)
    else:
        analyse()
