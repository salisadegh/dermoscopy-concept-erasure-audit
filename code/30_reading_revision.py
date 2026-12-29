"""Blinded readings of hair: design-based estimates with Jeffreys intervals, the two readers at two
resolutions, and agreement between the readings.

    python 30_reading_revision.py

First reading (data/reader_review/hair_reading.csv): 200 images, 50 per cell of diagnosis by
automated hair label, read at up to 1,024 pixels.  Second reading (second_reading.csv): 100 of
them, 25 per cell, read as the 256-pixel thumbnails by a dermatologist who is not an author.
Third reading (first_reader_256.csv): the first reader again, on the same 100 thumbnails under new
codes and in a new order.  Fourth reading (second_reader_1024.csv): the second reader again, on the
same 100 images at up to 1,024 pixels, under new codes, in another order and on a later day.  With
both readers at both resolutions, a change of resolution (each reader, 1,024 against 256 pixels) and
a change of reader (both readers at the same resolution) can be separated.

Estimates for the development cohort weight each cell by its number of development images
(design "cell"); as a sensitivity analysis each read image is also weighted by the number of
eligible images in its lesion cluster, the inverse of its relative probability of selection
(design "cluster_size").  Intervals: 20,000 draws from a Jeffreys posterior for the proportion in
each cell (with the Kish effective size when images are weighted), propagated to every derived
quantity.  Agreement: percentage agreement and Cohen's kappa on images with a yes or no answer in
both readings, with a percentile interval from 2,000 resamples of images within cells.

Writes results/tables/blinded_reading_design.csv, blinded_reading_counts.csv,
second_reading_summary.csv, reading_agreement.csv and reading_agreement_256.csv.
"""
import importlib

import numpy as np
import pandas as pd

import common as C

br = importlib.import_module("27_blinded_reading")
DIR = C.ROOT / "data" / "reader_review"
NDRAW = 20000
SEED = 20261225


def cell_proportions(d, col, weight=None, rng=None):
    """Point estimate and Jeffreys draws of the share of 'yes' among yes/no answers in each cell."""
    est, draws = {}, {}
    for key, g in d.groupby(["melanoma", "label_hair"]):
        a = g[g[col].isin(["yes", "no"])]
        y = (a[col] == "yes").astype(float).values
        w = np.ones(len(a)) if weight is None else a[weight].values.astype(float)
        p = (w * y).sum() / w.sum()
        n_eff = w.sum() ** 2 / (w ** 2).sum()
        est[key] = p
        draws[key] = rng.beta(p * n_eff + 0.5, (1 - p) * n_eff + 0.5, NDRAW)
    return est, draws


def derived(p, W):
    out = {}
    for m, name in ((0, "benign"), (1, "melanoma")):
        n0, n1 = W[(m, 0)], W[(m, 1)]
        p1, p0 = p[(m, 1)], p[(m, 0)]
        out[("prev", name)] = (n1 * p1 + n0 * p0) / (n0 + n1)
        out[("sens", name)] = n1 * p1 / (n1 * p1 + n0 * p0)
        out[("ppv", name)] = p1
        out[("neg", name)] = p0
    out[("sens", "melanoma minus benign")] = out[("sens", "melanoma")] - out[("sens", "benign")]
    return out


def summarise(d, col, W, weight=None, label=""):
    rng = np.random.default_rng(SEED)
    est, draws = cell_proportions(d, col, weight, rng)
    pt, dr = derived(est, W), derived(draws, W)
    return [dict(reading=label, quantity=q, diagnosis=g, estimate=float(pt[(q, g)]),
                 lo=float(np.percentile(dr[(q, g)], 2.5)), hi=float(np.percentile(dr[(q, g)], 97.5)))
            for (q, g) in pt]


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def agreement_rows(d, col_a, col_b, pair, rs_seed=SEED):
    """Agreement, kappa and discordant counts between two readings of the same images (yes or no in both)."""
    both = d[d[col_a].isin(["yes", "no"]) & d[col_b].isin(["yes", "no"])].reset_index(drop=True)
    a1, a2 = (both[col_a] == "yes").astype(int).values, (both[col_b] == "yes").astype(int).values
    po, k = kappa(a1, a2)
    rs = np.random.RandomState(rs_seed)
    cells = [g.index.values for _, g in both.groupby(["melanoma", "label_hair"])]
    boot = []
    for _ in range(2000):
        idx = np.concatenate([rs.choice(c, len(c), replace=True) for c in cells])
        boot.append(kappa(a1[idx], a2[idx]))
    boot = np.array(boot)
    out = [dict(pair=pair, quantity="n_both_yes_no", estimate=len(both)),
           dict(pair=pair, quantity="agreement", estimate=po, lo=np.percentile(boot[:, 0], 2.5), hi=np.percentile(boot[:, 0], 97.5)),
           dict(pair=pair, quantity="kappa", estimate=k, lo=np.nanpercentile(boot[:, 1], 2.5), hi=np.nanpercentile(boot[:, 1], 97.5)),
           dict(pair=pair, quantity="a_yes_b_no", estimate=int(((a1 == 1) & (a2 == 0)).sum())),
           dict(pair=pair, quantity="a_no_b_yes", estimate=int(((a1 == 0) & (a2 == 1)).sum()))]
    for lab in (1, 0):
        m = both.label_hair.values == lab
        out.append(dict(pair=pair, quantity=f"agreement_label{lab}", estimate=(a1[m] == a2[m]).mean(), n=int(m.sum())))
        m1 = m & (a1 == 1)
        out.append(dict(pair=pair, quantity=f"b_yes_among_a_yes_label{lab}", estimate=int(a2[m1].sum()), n=int(m1.sum())))
    for (mel, lab), g in both.groupby(["melanoma", "label_hair"]):
        i = g.index.values
        cell = f"{'melanoma' if mel else 'benign'}_label{lab}"
        out.append(dict(pair=pair, quantity=f"a_yes_b_no_{cell}", estimate=int(((a1[i] == 1) & (a2[i] == 0)).sum()), n=len(i)))
        out.append(dict(pair=pair, quantity=f"a_no_b_yes_{cell}", estimate=int(((a1[i] == 0) & (a2[i] == 1)).sum()), n=len(i)))
    return out


def main():
    W = br.cell_weights()
    first = pd.read_csv(DIR / "hair_reading.csv").rename(columns={"hair": "label_hair"})
    x = br.development()
    elig = x[~x["image"].isin(br.REVIEWED)]
    first["cluster_images"] = first["cluster"].map(elig.groupby("cluster").size())
    rows = []
    for design, wcol in (("cell", None), ("cluster_size", "cluster_images")):
        for r in summarise(first, "reader_hair", W, wcol, "first reader, 1,024 pixels"):
            rows.append(dict(design=design, **r))
    pd.DataFrame(rows).to_csv(C.TABLES / "blinded_reading_design.csv", index=False)
    first.groupby(["melanoma", "label_hair"])["reader_hair"].value_counts().unstack(fill_value=0).to_csv(C.TABLES / "blinded_reading_counts.csv")

    second = pd.read_csv(DIR / "second_reading.csv")
    second = second.merge(first[["code", "reader_hair"]].rename(columns={"code": "code_first_reading", "reader_hair": "reader1_hair"}),
                          on="code_first_reading", how="left")
    third = pd.read_csv(DIR / "first_reader_256.csv")
    second = second.merge(third[["code_first_reading", "reader1_256_hair", "reader1_256_crossing", "reader1_256_emerging"]],
                          on="code_first_reading", how="left")
    assert second["reader1_256_hair"].notna().all()
    fourth = pd.read_csv(DIR / "second_reader_1024.csv")
    second = second.merge(fourth[["code_first_reading", "reader2_1024_hair", "reader2_1024_crossing", "reader2_1024_emerging"]],
                          on="code_first_reading", how="left")
    assert second["reader2_1024_hair"].notna().all()
    rows = summarise(second, "reader2_hair", W, None, "second reader, 256 pixels")
    rows += summarise(second, "reader1_hair", W, None, "first reader, 1,024 pixels, same 100 images")
    rows += summarise(second, "reader1_256_hair", W, None, "first reader, 256 pixels, same 100 images")
    rows += summarise(second, "reader2_1024_hair", W, None, "second reader, 1,024 pixels")
    s2 = pd.DataFrame(rows)
    counts = []
    for (m, lab), g in second.groupby(["melanoma", "label_hair"]):
        for col in ("reader2_hair", "reader2_crossing", "reader2_emerging"):
            for v, n in g[col].fillna("blank").value_counts().items():
                counts.append(dict(reading="second reader counts", quantity=f"{col}={v}", diagnosis=("melanoma" if m else "benign") + f", label {lab}", estimate=n))
        for col in ("reader1_256_hair", "reader1_256_crossing", "reader1_256_emerging"):
            for v, n in g[col].fillna("blank").value_counts().items():
                counts.append(dict(reading="first reader 256 counts", quantity=f"{col}={v}", diagnosis=("melanoma" if m else "benign") + f", label {lab}", estimate=n))
        for col in ("reader2_1024_hair", "reader2_1024_crossing", "reader2_1024_emerging"):
            for v, n in g[col].fillna("blank").value_counts().items():
                counts.append(dict(reading="second reader 1024 counts", quantity=f"{col}={v}", diagnosis=("melanoma" if m else "benign") + f", label {lab}", estimate=n))
    hy = second[second.reader2_hair == "yes"]
    for lab, g in hy.groupby("label_hair"):
        counts.append(dict(reading="second reader counts", quantity="crossing among images read with hair",
                           diagnosis=f"label {lab}", estimate=int((g.reader2_crossing == "yes").sum()), n=len(g)))
    hy = second[second.reader1_256_hair == "yes"]
    for lab, g in hy.groupby("label_hair"):
        counts.append(dict(reading="first reader 256 counts", quantity="crossing among images read with hair",
                           diagnosis=f"label {lab}", estimate=int((g.reader1_256_crossing == "yes").sum()), n=len(g)))
    hy = second[second.reader2_1024_hair == "yes"]
    for lab, g in hy.groupby("label_hair"):
        counts.append(dict(reading="second reader 1024 counts", quantity="crossing among images read with hair",
                           diagnosis=f"label {lab}", estimate=int((g.reader2_1024_crossing == "yes").sum()), n=len(g)))
    pd.concat([s2, pd.DataFrame(counts)], ignore_index=True).to_csv(C.TABLES / "second_reading_summary.csv", index=False)

    both = second[second.reader1_hair.isin(["yes", "no"]) & second.reader2_hair.isin(["yes", "no"])].reset_index(drop=True)
    a1, a2 = (both.reader1_hair == "yes").astype(int).values, (both.reader2_hair == "yes").astype(int).values
    po, k = kappa(a1, a2)
    rs = np.random.RandomState(SEED)
    cells = [g.index.values for _, g in both.groupby(["melanoma", "label_hair"])]
    boot = []
    for _ in range(2000):
        idx = np.concatenate([rs.choice(c, len(c), replace=True) for c in cells])
        boot.append(kappa(a1[idx], a2[idx]))
    boot = np.array(boot)
    agr = [dict(quantity="n_both_yes_no", estimate=len(both)), dict(quantity="agreement", estimate=po, lo=np.percentile(boot[:, 0], 2.5), hi=np.percentile(boot[:, 0], 97.5)),
           dict(quantity="kappa", estimate=k, lo=np.nanpercentile(boot[:, 1], 2.5), hi=np.nanpercentile(boot[:, 1], 97.5)),
           dict(quantity="first_yes_second_no", estimate=int(((a1 == 1) & (a2 == 0)).sum())),
           dict(quantity="first_no_second_yes", estimate=int(((a1 == 0) & (a2 == 1)).sum()))]
    only_first = (a1 == 1) & (a2 == 0)
    for (mel, lab), g in both.groupby(["melanoma", "label_hair"]):
        agr.append(dict(quantity=f"first_yes_second_no_{'melanoma' if mel else 'benign'}_label{lab}",
                        estimate=int(only_first[g.index.values].sum()), n=len(g)))
    for lab in (1, 0):
        m = both.label_hair.values == lab
        agr.append(dict(quantity=f"agreement_label{lab}", estimate=(a1[m] == a2[m]).mean(), n=int(m.sum())))
        m1 = m & (a1 == 1)
        agr.append(dict(quantity=f"second_yes_among_first_yes_label{lab}", estimate=int(a2[m1].sum()), n=int(m1.sum())))
    pd.DataFrame(agr).to_csv(C.TABLES / "reading_agreement.csv", index=False)

    # resolution against reader: each reader at both resolutions, and both readers at each resolution
    agr2 = agreement_rows(second, "reader1_hair", "reader1_256_hair", "first reader: 1,024 against 256 pixels")
    agr2 += agreement_rows(second, "reader2_1024_hair", "reader2_hair", "second reader: 1,024 against 256 pixels")
    agr2 += agreement_rows(second, "reader1_256_hair", "reader2_hair", "256 pixels: first against second reader")
    agr2 += agreement_rows(second, "reader1_hair", "reader2_1024_hair", "1,024 pixels: first against second reader")
    agr2 += agreement_rows(second, "reader1_hair", "reader2_hair", "first reader 1,024 against second reader 256 pixels")
    # images read with hair at 1,024 pixels by the first reader and without hair at 256 pixels by the second:
    # does the first reader also miss the hair at 256 pixels (resolution) or still see it (reader)?
    disc = second[(second.reader1_hair == "yes") & (second.reader2_hair == "no")]
    for v, n in disc["reader1_256_hair"].value_counts().items():
        agr2.append(dict(pair="first reader 1,024 yes, second reader 256 no", quantity=f"first reader 256 = {v}", estimate=int(n), n=len(disc)))
    for lab, g in disc.groupby("label_hair"):
        agr2.append(dict(pair="first reader 1,024 yes, second reader 256 no", quantity=f"first reader 256 = no, label {lab}",
                         estimate=int((g.reader1_256_hair == "no").sum()), n=len(g)))
    # the same images: does the second reader see the hair at 1,024 pixels (resolution) or not (reader)?
    for v, n in disc["reader2_1024_hair"].value_counts().items():
        agr2.append(dict(pair="first reader 1,024 yes, second reader 256 no", quantity=f"second reader 1024 = {v}", estimate=int(n), n=len(disc)))
    for (v1, v2), n in disc.groupby(["reader1_256_hair", "reader2_1024_hair"]).size().items():
        agr2.append(dict(pair="first reader 1,024 yes, second reader 256 no", quantity=f"first reader 256 = {v1}, second reader 1024 = {v2}",
                         estimate=int(n), n=len(disc)))
    pd.DataFrame(agr2).to_csv(C.TABLES / "reading_agreement_256.csv", index=False)
    print(pd.DataFrame(agr2).round(3).to_string(index=False))
    print(pd.DataFrame(agr).round(3).to_string(index=False))
    print(s2.round(3).to_string(index=False))
    print(pd.read_csv(C.TABLES / "blinded_reading_design.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
