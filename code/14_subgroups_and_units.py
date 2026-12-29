"""Stage 2c. Development cohort: results by lesion cluster, by subgroup at matched operating points,
by patient stratum, in restricted subsets, and within lesion clusters.  One encoder per call.

    python 14_subgroups_and_units.py <embedding-key>
    python 14_subgroups_and_units.py --merge

All statistics use the saved out-of-fold scores of 01_scores.py; nothing is refitted.  The 90%
specificity threshold is estimated on the pooled out-of-fold scores of the five fold models and
re-estimated in every bootstrap resample (lesion-cluster bootstrap, 2,000 resamples).

Outputs (results/tables/):
  cluster_level.csv          melanoma detection counted per lesion cluster instead of per image
  operating_by_artefact.csv  sensitivity and specificity with and without each artefact, at the
                             pooled threshold and at 90% specificity within each subgroup
  strata.csv                 discrimination, sensitivity and specificity by age group, sex,
                             anatomical site, source, verification and diagnostic subtype
  restricted_subsets.csv     main analyses restricted to histopathology-verified images, to the
                             Barcelona source, and without the two records that contradict each other
  within_cluster.csv         dependence of the score on artefacts within lesion clusters (fixed
                             effects) against the same regression across clusters
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

ART = C.ARTIFACTS
ARMS = ("B", "C", "E")
PARTS = C.TABLES / "_parts"
TABLES = ("cluster_level", "operating_by_artefact", "strata", "restricted_subsets", "within_cluster")


def stat(row, name, point, boot, p=False):
    s = C.summarise(point, boot)
    row[name], row[name + "_lo"], row[name + "_hi"] = s["est"], s["lo"], s["hi"]
    if p:
        row[name + "_se"], row[name + "_p"] = s["se"], s["p"]


def contradictory_images(meta):
    """Images in pixel-identical pairs whose recorded diagnoses differ."""
    links = pd.read_csv(C.DATA / "isic2019" / "near_duplicate_links.csv")
    links = links[links["identical_pixels"].astype(bool)]
    dx = meta.set_index("image")["benign_malignant"]
    bad = links[[dx.get(a) != dx.get(b) for a, b in zip(links["image_a"], links["image_b"])]]
    return set(bad["image_a"]) | set(bad["image_b"])


def strata_columns(meta, y):
    age = pd.to_numeric(meta["age_approx"], errors="coerce")
    age_group = np.select([age < 40, (age >= 40) & (age < 60), age >= 60], ["under 40", "40 to 59", "60 or over"], "not recorded")
    verification = meta["diagnosis_confirm_type"].fillna("not recorded").replace({
        "confocal microscopy with consensus dermoscopy": "confocal microscopy",
        "single image expert consensus": "expert consensus"})
    out = {
        "age": age_group,
        "paediatric": np.where(age <= 15, "15 or under", np.where(age.isna(), "not recorded", "over 15")),
        "sex": meta["sex"].fillna("not recorded").values,
        "site": meta["anatom_site"].fillna("not recorded").replace({"Anogenital region": "not recorded"}).values,
        "source": np.where(meta["source"] == "BCN", "Barcelona", "earlier challenges"),
        "verification": verification.values,
        "melanoma_type": np.where(y == 1, meta["diagnosis_3"].fillna("not recorded").values, "benign"),
    }
    if "diagnosis_4" in meta:
        naevus = meta["diagnosis_4"].fillna("").str.startswith("Nevus, Atypical")
        out["benign_type"] = np.where(y == 1, "melanoma", np.where(naevus, "atypical naevus", meta["diagnosis_3"].fillna("not recorded")))
    return out


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    meta = isic.meta_d.copy()
    src = pd.read_csv(C.DATA / "isic2019" / "isic2019_source_metadata.csv").set_index("image")
    for col in ("diagnosis_4", "diagnosis_5", "dermoscopic_type", "patient_id"):
        if col in src:
            meta[col] = src.loc[meta["image"], col].values
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    W = C.cluster_weights(g)
    d = dict(np.load(C.SCORES / f"{key}_core.npz"))
    sc = {a: d[a] for a in ("B", "C", "E", "F", "D")}
    base = dict(model=name)
    out = {t: [] for t in TABLES}
    thr = {a: (C.w_operating_points(y, sc[a])[2], C.w_operating_points(y, sc[a], W)[2]) for a in ARMS}
    size = np.bincount(g)[g].astype(np.float64)                     # images in each image's cluster

    # ------------------------------------------------------------------ melanoma detection per lesion cluster
    mel = y == 1
    rep = pd.Series(np.arange(len(g))).groupby(g).first().values       # one image per cluster
    j_hair = ART.index("hair")
    for subset, m in (("all", np.ones(len(y), bool)), ("hair", Z[:, j_hair] == 1), ("no_hair", Z[:, j_hair] == 0)):
        r = dict(base, subset=subset, n_melanoma_images=int((mel & m).sum()),
                 n_melanoma_clusters=int(len(np.unique(g[mel & m]))), n_benign_images=int((~mel & m).sum()),
                 n_benign_clusters=int(len(np.unique(g[~mel & m]))))
        for a in ARMS:
            tp_, tb_ = thr[a]
            det_p = (sc[a] >= tp_).astype(float)
            det_b = (sc[a][None, :] >= tb_[:, None]).astype(float)
            for cls, cm in (("melanoma", mel & m), ("benign", ~mel & m)):
                w_img = (1.0 / size)[cm]                              # every cluster counts once
                pt_ = (w_img * det_p[cm]).sum() / w_img.sum()
                wb = W[:, cm].astype(np.float64) / size[cm]
                bt_ = (wb * det_b[:, cm]).sum(axis=1) / wb.sum(axis=1)
                key_ = "sens" if cls == "melanoma" else "fpr"
                stat(r, f"{key_}_cluster_weighted_{a}", pt_, bt_)
                ip, ib = det_p[cm].mean(), (W[:, cm] * det_b[:, cm]).sum(axis=1) / W[:, cm].sum(axis=1)
                stat(r, f"{key_}_image_{a}", ip, ib)
            if subset == "all":                                        # clusters in which every melanoma image is missed
                cl = np.unique(g[mel])
                frame = pd.DataFrame({"g": g[mel], "det": det_p[mel]})
                all_missed = (frame.groupby("g")["det"].max() == 0).reindex(cl).values.astype(float)
                rep_idx = rep[cl]
                det_b_m = det_b[:, mel]
                fb = pd.DataFrame(det_b_m.T).groupby(g[mel]).max().reindex(cl).values.T      # (B, clusters)
                wcl = W[:, rep_idx].astype(np.float64)
                stat(r, f"clusters_all_missed_{a}", all_missed.mean(), (wcl * (fb == 0)).sum(axis=1) / wcl.sum(axis=1))
        out["cluster_level"].append(r)

    # ------------------------------------------------------------------ sensitivity and specificity with and without each artefact
    out["operating_by_artefact"] += C.operating_rows(base, y, Z, sc, W, None, min_group=20)

    # ------------------------------------------------------------------ patient and lesion strata
    for family, values in strata_columns(meta, y).items():
        for level in pd.unique(values):
            m = values == level
            n1, n0 = int((m & mel).sum()), int((m & ~mel).sum())
            if n1 < 10 and n0 < 10:
                continue
            r = dict(base, stratum=family, level=level, n_melanoma=n1, n_benign=n0,
                     n_melanoma_clusters=int(len(np.unique(g[m & mel]))))
            for a in ARMS:
                tp_, tb_ = thr[a]
                if n1 >= 10:
                    stat(r, f"sens_{a}", (sc[a][m & mel] >= tp_).mean(),
                         (W[:, m & mel] * (sc[a][m & mel][None, :] >= tb_[:, None])).sum(axis=1) / W[:, m & mel].sum(axis=1))
                if n0 >= 10:
                    stat(r, f"spec_{a}", (sc[a][m & ~mel] < tp_).mean(),
                         (W[:, m & ~mel] * (sc[a][m & ~mel][None, :] < tb_[:, None])).sum(axis=1) / W[:, m & ~mel].sum(axis=1))
                if n1 >= 10 and n0 >= 10:
                    stat(r, f"auc_{a}", C.wauc(y[m], sc[a][m]), C.wauc(y[m], sc[a][m], W[:, m]))
            if n1 >= 10 and n0 >= 10:
                for a in ("C", "E"):
                    stat(r, f"d_auc_{a}", r[f"auc_{a}"] - r["auc_B"],
                         C.wauc(y[m], sc[a][m], W[:, m]) - C.wauc(y[m], sc["B"][m], W[:, m]), p=True)
            if n1 >= 10:
                for a in ("C", "E"):
                    stat(r, f"d_sens_{a}", r[f"sens_{a}"] - r["sens_B"],
                         (W[:, m & mel] * (sc[a][m & mel][None, :] >= thr[a][1][:, None])).sum(axis=1) / W[:, m & mel].sum(axis=1)
                         - (W[:, m & mel] * (sc["B"][m & mel][None, :] >= thr["B"][1][:, None])).sum(axis=1) / W[:, m & mel].sum(axis=1),
                         p=True)
            out["strata"].append(r)

    # ------------------------------------------------------------------ restricted subsets
    bad = contradictory_images(meta)
    histo = (meta["diagnosis_confirm_type"] == "histopathology").values
    bcn = (meta["source"] == "BCN").values
    subsets = [("histopathology_verified", histo), ("barcelona", bcn), ("barcelona_histopathology", bcn & histo),
               ("earlier_challenges", ~bcn), ("without_contradictory_records", ~meta["image"].isin(bad).values)]
    profile = np.array(["".join(map(str, r_)) for r_ in Z])
    for sname, m in subsets:
        ym, Wm = y[m], W[:, m]
        pt = {a: C.wauc(ym, sc[a][m]) for a in sc}
        bt = {a: C.wauc(ym, sc[a][m], Wm) for a in sc}
        r = dict(base, subset=sname, n=int(m.sum()), n_melanoma=int(ym.sum()), n_clusters=int(len(np.unique(g[m]))),
                 n_melanoma_clusters=int(len(np.unique(g[m & mel]))), n_excluded=int((~m).sum()))
        for a in sc:
            stat(r, f"auc_{a}", pt[a], bt[a])
        for a in ("C", "E", "F", "D"):
            stat(r, f"d_{a}B", pt[a] - pt["B"], bt[a] - bt["B"], p=True)
        adj = {}
        for a in ARMS:
            pa_, _ = C.waauc(ym, sc[a][m], profile[m])
            ba_, _ = C.waauc(ym, sc[a][m], profile[m], Wm)
            adj[a] = (pa_, ba_)
            stat(r, f"gap_profile_{a}", pt[a] - pa_, bt[a] - ba_, p=True)
        for a in ("C", "E"):
            stat(r, f"d_aauc_{a}", adj[a][0] - adj["B"][0], adj[a][1] - adj["B"][1], p=True)
        out["restricted_subsets"].append(r)

    # ------------------------------------------------------------------ within-cluster dependence of the score on artefacts
    mixed = pd.Series(y).groupby(g).transform("nunique").values > 1     # clusters holding both diagnoses
    multi = (size >= 2) & ~mixed
    gm = g[multi]
    for a in ARMS:
        t = C.logit(sc[a])
        t = (t - t.mean()) / t.std()
        tm, Zm, ym = t[multi], Z[multi].astype(float), y[multi].astype(float)

        def demean(v):
            frame = pd.DataFrame(v if v.ndim == 2 else v[:, None])
            return (frame - frame.groupby(gm).transform("mean")).values

        Xw = demean(Zm)                                                   # diagnosis is constant within these clusters
        tw = demean(tm)[:, 0]
        varying = [int((pd.DataFrame(Zm[:, j]).groupby(gm)[0].nunique() > 1).sum()) for j in range(len(ART))]
        cols = [j for j in range(len(ART)) if varying[j] >= 20]
        Xw = Xw[:, cols]
        Xp = np.column_stack([np.ones(len(tm)), ym, Zm[:, cols]])
        Wm = W[:, multi]
        ones = np.ones((1, len(tm)), dtype=np.int16)
        cw, cwb = C.w_ols(Xw, tw, ones)[0], C.w_ols(Xw, tw, Wm)
        cp, cpb = C.w_ols(Xp, tm, ones)[0], C.w_ols(Xp, tm, Wm)
        for i, j in enumerate(cols):
            r = dict(base, arm=a, artefact=ART[j], n_images=int(multi.sum()), n_clusters=int(len(np.unique(gm))),
                     n_clusters_varying=varying[j])
            stat(r, "coef_within", cw[i], cwb[:, i], p=True)
            stat(r, "coef_pooled", cp[2 + i], cpb[:, 2 + i], p=True)
            out["within_cluster"].append(r)

    PARTS.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        pd.DataFrame(out[t]).to_csv(PARTS / f"dev14_{t}_{key}.csv", index=False)
    print(f"[{key}] subgroup and unit analyses done in {time.time() - t0:.0f}s", flush=True)


def merge():
    order = list(C.MODELS)
    for t in TABLES:
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(f"dev14_{t}_*.csv")) if p.stat().st_size > 1]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        df = df.sort_values(["_o"] + [c for c in ("subset", "stratum", "level", "arm", "artefact", "regime") if c in df],
                            kind="stable").drop(columns="_o")
        df.to_csv(C.TABLES / f"{t}.csv", index=False)
        print("wrote", f"{t}.csv", len(df))


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
