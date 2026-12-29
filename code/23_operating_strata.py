"""Stage 2g. Missed melanomas by artefact and by stratum under three thresholds, and per lesion.

    python 23_operating_strata.py <embedding-key>
    python 23_operating_strata.py --merge

Out-of-fold scores of the reference probe in the development cohort.  Every comparison of two groups
(images with and without an artefact, overall and within source, sub-collection, anatomical site,
age and sex; age under 40 against 60 or over; women against men; earlier challenges against
Barcelona; each anatomical site against the trunk) is made under three thresholds:
  pooled 90% specificity   one threshold for all images;
  matched 90% specificity  a separate threshold in each group (discrimination within the group);
  pooled 95% sensitivity   one threshold for all images at a high-sensitivity point.
All three are estimated in-sample from pooled out-of-fold scores; they are reporting points, not
clinical operating points.  Comparisons stratified by sub-collection (Barcelona; each original
image format of the earlier challenges with at least 50 images; the remaining earlier-challenge
formats) combine the within-stratum differences with Mantel-Haenszel-type weights
n_A n_B / (n_A + n_B) (melanoma images for sensitivity, benign images for specificity); under the
matched regime each group's threshold is estimated on that group across the strata.  Melanoma in
situ is compared with invasive melanoma within the earlier challenges (the only source that records
the subtype), crude and stratified by sub-collection.  Per lesion, melanoma clusters whose images
all carry hair are compared with clusters without any image with hair at the pooled 90%-specificity
threshold (share with at least one image detected, with every image detected, mean share of detected
images), with the difference and its interval, for all clusters, single-image clusters and within
each source.  Intervals: 2,000 resamples of lesion clusters, thresholds re-estimated in every
resample.  Writes _parts/opstrata23_<key>.csv and _parts/lesion23_<key>.csv; --merge writes
operating_strata.csv and lesion_level_artefacts.csv.
"""
import importlib.util
import sys

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"


def _strata(meta, y):
    spec = importlib.util.spec_from_file_location("s14", __file__.replace("23_operating_strata.py", "14_subgroups_and_units.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.strata_columns(meta, y)


def w_rate(hit, mask, W):
    """Weighted share of True in hit[mask] for every row of W (hit may be 1-d or rows x n)."""
    w = W[:, mask].astype(np.float64)
    h = hit[:, mask] if hit.ndim == 2 else hit[mask][None, :]
    return (w * h).sum(axis=1) / w.sum(axis=1)


def put(r, name, pt, bt):
    r[name] = float(pt)
    r[f"{name}_lo"], r[f"{name}_hi"] = (float(v) for v in np.percentile(bt, [2.5, 97.5]))


def compare(base, y, s, W, A, B, thr, melanoma_only=False):
    """Groups A and B (boolean masks).  thr: dict regime -> (point, boot) for the pooled thresholds."""
    r = dict(base, n_mel_A=int((A & (y == 1)).sum()), n_mel_B=int((B & (y == 1)).sum()),
             n_ben_A=int((A & (y == 0)).sum()), n_ben_B=int((B & (y == 0)).sum()))
    one = np.ones((1, len(y)), dtype=np.int16)
    for regime in ("pooled90", "pooled95") + (() if melanoma_only else ("matched90",)):
        vals = {}
        for gname, m in (("A", A), ("B", B)):
            if regime == "matched90":
                tp_ = C.w_operating_points(y[m], s[m])[2]
                tb_ = C.w_operating_points(y[m], s[m], W[:, m])[2]
            else:
                tp_, tb_ = thr[regime]
            hit_p = (s >= tp_)
            hit_b = s[None, :] >= np.asarray(tb_)[:, None]
            sens = (w_rate(hit_p, m & (y == 1), one)[0], w_rate(hit_b, m & (y == 1), W))
            put(r, f"sens_{regime}_{gname}", *sens)
            vals[("sens", gname)] = sens
            if not melanoma_only:
                spec = (1 - w_rate(hit_p, m & (y == 0), one)[0], 1 - w_rate(hit_b, m & (y == 0), W))
                put(r, f"spec_{regime}_{gname}", *spec)
                vals[("spec", gname)] = spec
        put(r, f"sens_diff_{regime}", vals[("sens", "A")][0] - vals[("sens", "B")][0], vals[("sens", "A")][1] - vals[("sens", "B")][1])
        if not melanoma_only:
            put(r, f"spec_diff_{regime}", vals[("spec", "A")][0] - vals[("spec", "B")][0], vals[("spec", "A")][1] - vals[("spec", "B")][1])
        r[f"_sens_diff_{regime}_boot"] = vals[("sens", "A")][1] - vals[("sens", "B")][1]
    if not melanoma_only:
        put(r, "sens_diff_change", r["sens_diff_pooled90"] - r["sens_diff_matched90"],
            r["_sens_diff_pooled90_boot"] - r["_sens_diff_matched90_boot"])
    return {k: v for k, v in r.items() if not k.startswith("_")}


def subcollections(meta):
    other = (meta["source"] != "BCN").values
    fmt = (meta["pixels_x"].astype("Int64").astype(str) + " x " + meta["pixels_y"].astype("Int64").astype(str)).values
    counts = pd.Series(fmt[other]).value_counts()
    big = set(counts[counts >= 50].index)
    sub = np.where(~other, "Barcelona", "earlier challenges, other formats")
    return np.where(other & np.isin(fmt, list(big)), np.char.add("earlier challenges ", fmt.astype(str)), sub)


def compare_stratified(base, y, s, W, A, B, strata, thr, melanoma_only=False):
    """As compare(), with differences combined over strata (Mantel-Haenszel-type weights)."""
    r = dict(base, n_mel_A=int((A & (y == 1)).sum()), n_mel_B=int((B & (y == 1)).sum()),
             n_ben_A=int((A & (y == 0)).sum()), n_ben_B=int((B & (y == 0)).sum()))
    one = np.ones((1, len(y)), dtype=np.int16)
    levels = [v for v in np.unique(strata)]
    r["n_strata_sens"] = sum(int(((A & (y == 1) & (strata == v)).sum() > 0) and ((B & (y == 1) & (strata == v)).sum() > 0)) for v in levels)
    for regime in ("pooled90", "pooled95") + (() if melanoma_only else ("matched90",)):
        thr_g = {}
        for gname, m in (("A", A), ("B", B)):
            if regime == "matched90":
                thr_g[gname] = (C.w_operating_points(y[m], s[m])[2], C.w_operating_points(y[m], s[m], W[:, m])[2])
            else:
                thr_g[gname] = thr[regime]
        for what, cls in (("sens", 1),) + (() if melanoma_only else (("spec", 0),)):
            num_p, num_b, den, den_b = 0.0, 0.0, 0.0, 0.0
            for v in levels:
                mA, mB = A & (y == cls) & (strata == v), B & (y == cls) & (strata == v)
                nA, nB = mA.sum(), mB.sum()
                if nA == 0 or nB == 0:
                    continue
                wk = nA * nB / (nA + nB)
                rates = []
                for gname, mm in (("A", mA), ("B", mB)):
                    tp_, tb_ = thr_g[gname]
                    hp = s >= tp_
                    hb = s[None, :] >= np.asarray(tb_)[:, None]
                    pt_, bt_ = w_rate(hp, mm, one)[0], w_rate(hb, mm, W)
                    rates.append((pt_, bt_) if cls == 1 else (1 - pt_, 1 - bt_))
                num_p += wk * (rates[0][0] - rates[1][0])
                d_b = rates[0][1] - rates[1][1]             # a resample can lose every image of a small stratum
                ok = np.isfinite(d_b)
                num_b = num_b + wk * np.where(ok, d_b, 0.0)
                den_b = den_b + wk * ok
                den += wk
            if den > 0:
                put(r, f"{what}_diff_{regime}", num_p / den, num_b / den_b)
    return r


def main(key):
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    meta = isic.meta_d.copy()
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    st = _strata(meta, y)
    W = C.cluster_weights(g)
    s = np.load(C.SCORES / f"{key}_core.npz")["B"]
    _, _, t90, t95 = C.w_operating_points(y, s)
    _, _, b90, b95 = C.w_operating_points(y, s, W)
    thr = {"pooled90": (t90, b90), "pooled95": (t95, b95)}
    every = np.ones(len(y), bool)
    within = {"all images": every, "Barcelona": st["source"] == "Barcelona", "earlier challenges": st["source"] == "earlier challenges",
              "age under 60": np.isin(st["age"], ["under 40", "40 to 59"]), "age 60 or over": st["age"] == "60 or over",
              "women": st["sex"] == "female", "men": st["sex"] == "male"}
    site = np.asarray(st["site"])
    for v in ("Trunk", "Head and neck", "Upper extremity", "Lower extremity"):
        within[f"site: {v.lower()}"] = site == v
    sub = subcollections(meta)
    rows = []
    for j, art in enumerate(C.ARTIFACTS):
        A, B = Z[:, j] == 1, Z[:, j] == 0
        if min((A & (y == 1)).sum(), (B & (y == 1)).sum(), (A & (y == 0)).sum(), (B & (y == 0)).sum()) >= 20:
            rows.append(compare_stratified(dict(model=name, family="artefact", comparison=f"{art}: with against without",
                                                within="stratified by sub-collection"), y, s, W, A, B, sub, thr))
            early = st["source"] == "earlier challenges"
            if min((A & early & (y == 1)).sum(), (B & early & (y == 1)).sum()) >= 20:
                rows.append(compare_stratified(dict(model=name, family="artefact", comparison=f"{art}: with against without",
                                                    within="earlier challenges, stratified by sub-collection"),
                                               y, s, W, A & early, B & early, sub, thr))
        for wname, wm in within.items():
            A, B = wm & (Z[:, j] == 1), wm & (Z[:, j] == 0)
            if min((A & (y == 1)).sum(), (B & (y == 1)).sum(), (A & (y == 0)).sum(), (B & (y == 0)).sum()) < 20:
                continue
            rows.append(compare(dict(model=name, family="artefact", comparison=f"{art}: with against without", within=wname), y, s, W, A, B, thr))
    pairs = [("age", "under 40 against 60 or over", st["age"] == "under 40", st["age"] == "60 or over"),
             ("age", "40 to 59 against 60 or over", st["age"] == "40 to 59", st["age"] == "60 or over"),
             ("sex", "women against men", st["sex"] == "female", st["sex"] == "male"),
             ("source", "earlier challenges against Barcelona", st["source"] == "earlier challenges", st["source"] == "Barcelona")]
    for v in ("Head and neck", "Upper extremity", "Lower extremity"):
        pairs.append(("site", f"{v.lower()} against trunk", site == v, site == "Trunk"))
    for fam, comp, A, B in pairs:
        if min((A & (y == 1)).sum(), (B & (y == 1)).sum(), (A & (y == 0)).sum(), (B & (y == 0)).sum()) < 20:
            continue
        for wname in ("all images", "Barcelona", "earlier challenges") if fam != "source" else ("all images",):
            wm = within[wname]
            if min((A & wm & (y == 1)).sum(), (B & wm & (y == 1)).sum(), (A & wm & (y == 0)).sum(), (B & wm & (y == 0)).sum()) < 20:
                continue
            rows.append(compare(dict(model=name, family=fam, comparison=comp, within=wname), y, s, W, A & wm, B & wm, thr))
    early = st["source"] == "earlier challenges"
    mt = pd.Series(st["melanoma_type"]).str.lower()
    insitu = early & (y == 1) & mt.str.contains("in situ").values
    invasive = early & (y == 1) & mt.str.contains("invasive").values
    if insitu.sum() >= 20 and invasive.sum() >= 20:
        base = dict(model=name, family="melanoma subtype", comparison="melanoma in situ against invasive melanoma")
        rows.append(compare(dict(base, within="earlier challenges"), y, s, W, insitu, invasive, thr, melanoma_only=True))
        rows.append(compare_stratified(dict(base, within="earlier challenges, stratified by sub-collection"),
                                       y, s, W, insitu, invasive, sub, thr, melanoma_only=True))
    # ------------------------------------------------------------- per lesion, hair
    j = C.ARTIFACTS.index("hair")
    df = pd.DataFrame(dict(g=g, y=y, z=Z[:, j], hit=(s >= t90)))
    les = df.groupby("g").agg(y=("y", "max"), y_min=("y", "min"), z_all=("z", "min"), z_any=("z", "max"),
                              any_hit=("hit", "max"), all_hit=("hit", "min"), mean_hit=("hit", "mean"), n=("z", "size"))
    les = les[les.y == les.y_min]
    first = pd.Series(np.arange(len(g))).groupby(g).first().loc[les.index].values
    Wc = W[:, first]                                                  # the same cluster resamples as the thresholds
    hits_b = pd.DataFrame(s[:, None] >= b90[None, :])                # thresholds of each resample (images x resamples)
    per_cluster = {agg: hits_b.groupby(g).agg(agg).loc[les.index].values.T.astype(float) for agg in ("max", "min", "mean")}
    src = pd.Series(np.asarray(st["source"])).groupby(g).first().loc[les.index].values
    lrows = []
    subsets = {"all clusters": np.ones(len(les), bool), "single-image clusters": (les.n == 1).values,
               "Barcelona": src == "Barcelona", "earlier challenges": src == "earlier challenges"}
    for cls, cname in ((1, "melanoma"), (0, "benign")):
        for sname, sm in subsets.items():
            stats = {}
            for grp, m in (("all images with hair", (les.z_all == 1).values), ("no image with hair", (les.z_any == 0).values),
                           ("mixed", ((les.z_all == 0) & (les.z_any == 1)).values)):
                m = m & (les.y == cls).values & sm
                r = dict(model=name, diagnosis=cname, subset=sname, group=grp, n_clusters=int(m.sum()),
                         n_images=int(les.n.values[m].sum()))
                if m.sum() < 10:
                    lrows.append(r)
                    continue
                for stat_name, col, agg in (("any_detected", "any_hit", "max"), ("all_detected", "all_hit", "min"), ("mean_detected", "mean_hit", "mean")):
                    pt = les[col].values[m].mean()
                    w = Wc[:, m].astype(float)
                    bt = (w * per_cluster[agg][:, m]).sum(axis=1) / w.sum(axis=1)
                    if cls == 0:
                        pt, bt = 1 - pt, 1 - bt
                        stat_name = {"any_detected": "none_flagged", "all_detected": "not_all_flagged", "mean_detected": "mean_not_flagged"}[stat_name]
                    put(r, stat_name, pt, bt)
                    stats[(grp, stat_name)] = (pt, bt)
                lrows.append(r)
            names = ("any_detected", "all_detected", "mean_detected") if cls == 1 else ("none_flagged", "not_all_flagged", "mean_not_flagged")
            if all(("all images with hair", n_) in stats and ("no image with hair", n_) in stats for n_ in names):
                r = dict(model=name, diagnosis=cname, subset=sname, group="difference (all with hair minus none)")
                for n_ in names:
                    (pa, ba), (pb, bb) = stats[("all images with hair", n_)], stats[("no image with hair", n_)]
                    put(r, n_, pa - pb, ba - bb)
                lrows.append(r)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"opstrata23_{key}.csv", index=False)
    pd.DataFrame(lrows).to_csv(PARTS / f"lesion23_{key}.csv", index=False)
    print(f"[{key}] {len(rows)} comparisons, {len(lrows)} lesion rows", flush=True)


def merge():
    order = list(C.MODELS)
    for stem, out in (("opstrata23_", "operating_strata.csv"), ("lesion23_", "lesion_level_artefacts.csv")):
        df = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob(f"{stem}*.csv"))], ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        df.sort_values(["_o"], kind="stable").drop(columns="_o").to_csv(C.TABLES / out, index=False)
        print(f"wrote {out} ({len(df)} rows, {df['model'].nunique()} encoders)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
