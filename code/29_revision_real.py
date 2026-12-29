"""Stage 2n. Further analyses of the real labels: hair erased alone, thresholds chosen out of fold,
lesion-weighted and standardised hair differences, refitting inside the bootstrap, the whole
thumbnail as input, and the transferred probes in labelled and unlabelled HAM10000 melanomas.

    python 29_revision_real.py <embedding-key>                    analyses with fixed fits
    python 29_revision_real.py <embedding-key> --refit [R]        R resamples refitting every step (default 100)
    python 29_revision_real.py --merge

Development cohort, lesion-grouped five-fold protocol of the main analysis.

  hair_alone        AUROC lost after erasing the hair label alone with marginal, class-conditional
                    and task-conditional LEACE (2,000 cluster resamples, probes fixed).
  hair_thresholds   difference in sensitivity between melanoma images with and without the hair
                    label (and in specificity between benign images) at (a) one 90%-specificity
                    threshold estimated on the pooled out-of-fold scores, (b) thresholds matched
                    within groups on the pooled scores, (c) and (d) the same estimated within each
                    held-out fold (mean over folds), and (e) and (f) thresholds estimated on
                    out-of-fold scores of an inner lesion-grouped five-fold split of the training
                    folds only (one threshold, and one per group), applied to the held-out fold;
                    for (e) the specificity reached on the held-out folds is reported.
  hair_weighted     the pooled-threshold difference with every melanoma lesion weighted equally
                    within each group, all melanoma images kept (images of lesions photographed
                    with and without hair contribute to both groups).
  hair_standardised the pooled-threshold difference standardised over strata of source, site, age
                    group and sex (weights: melanoma images per stratum; strata with melanoma
                    images in both groups).
  uncropped         (ConvNeXt-Tiny) hair differences with the whole thumbnail padded to a square
                    as input, beside the centre crop.
  ham_unlabelled    probes fitted on the whole development cohort and applied to HAM10000
                    thumbnails: score and detection of the melanomas with and without artefact
                    labels, and the mean predicted probability against the prevalence in all and
                    in labelled lesions.
  refit             (--refit) R cluster resamples in which folds, principal components,
                    standardisation, erasure maps, probes and thresholds are all refitted;
                    reference AUROC, cost of erasing the seven labels and hair alone
                    (marginal and class-conditional), and the hair sensitivity differences at the
                    pooled and matched thresholds; percentile intervals.

Writes results/tables/_parts/rev29_<key>.csv (and rev29refit_<key>.csv); --merge writes
revision_real.csv and revision_refit.csv, and two checks of the cohorts: patient_fold_overlap.csv
(patients with an identifier: images, folds and lesion clusters) and
ham10000_crosstab_series_label.csv (HAM10000 lesions by series, diagnosis and label availability).
"""
import sys
import time

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"
HAIR = C.ARTIFACTS.index("hair")


def thr90(y, s):
    return C.w_operating_points(y, s)[2]


def oof_scores(X, y, folds, Z=None, arms=()):
    """Out-of-fold reference scores and scores after erasing Z with each arm; fold index."""
    fit = dict(C=lambda P, z, yy: C.fit_leace(P, z), E=C.fit_leace_within_class, F=C.fit_tc_leace)
    out = {k: np.zeros(len(y)) for k in ("B",) + tuple(arms)}
    fold_id = np.zeros(len(y), dtype=int)
    for k, (tr, te) in enumerate(folds):
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        out["B"][te] = C.predict(sc, clf, Pte)
        fold_id[te] = k
        for a in arms:
            name, cols = a.split(":")
            Zs = Z[:, [HAIR]] if cols == "hair" else Z
            er = fit[name](Ptr, Zs[tr], y[tr])
            sc_a, clf_a = C.fit_lr(C.erase(er, Ptr), y[tr])
            out[a][te] = C.predict(sc_a, clf_a, C.erase(er, Pte))
    return out, fold_id


def gap_pooled(y, s, a, t):
    return (s[(y == 1) & (a == 1)] >= t).mean() - (s[(y == 1) & (a == 0)] >= t).mean()


def gap_matched(y, s, a):
    v = []
    for g in (1, 0):
        m = a == g
        v.append((s[m & (y == 1)] >= thr90(y[m], s[m])).mean())
    return v[0] - v[1]


def boot_gap(y, s, a, W, matched=False):
    """Cluster-bootstrap distribution of a sensitivity difference (thresholds re-estimated)."""
    if matched:
        v = []
        for g in (1, 0):
            m = a == g
            tb = C.w_operating_points(y[m], s[m], W[:, m])[2]
            v.append(C.miss_rows(y, s, 0.0, tb, m & (y == 1), W)[1])
        return v[0] - v[1]
    tb = C.w_operating_points(y, s, W)[2]
    return C.miss_rows(y, s, 0.0, tb, (y == 1) & (a == 1), W)[1] - C.miss_rows(y, s, 0.0, tb, (y == 1) & (a == 0), W)[1]


def row(model, analysis, quantity, est, boot=None, **kw):
    r = dict(model=model, analysis=analysis, quantity=quantity, estimate=float(est), **kw)
    if boot is not None:
        b = np.asarray(boot, dtype=float)
        b = b[np.isfinite(b)]
        r["lo"], r["hi"] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
    return r


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g, Z, meta = isic.yd, isic.groups_diag, isic.Zd, isic.meta_d
    a = Z[:, HAIR].astype(int)
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    W = C.cluster_weights(g)
    rows = []
    sc, fold_id = oof_scores(X, y, folds, Z, arms=("C:hair", "E:hair", "F:hair", "C:all", "E:all"))
    B = sc["B"]
    aucB, aucB_b = C.wauc(y, B), C.wauc(y, B, W)
    rows.append(row(name, "hair_alone", "auc_reference", aucB, aucB_b))
    for arm in ("C:hair", "E:hair", "F:hair", "C:all", "E:all"):
        rows.append(row(name, "hair_alone", f"cost_{arm.replace(':', '_')}", aucB - C.wauc(y, sc[arm]), aucB_b - C.wauc(y, sc[arm], W)))
    print(f"[{key}] erasure done ({time.time() - t0:.0f}s)", flush=True)

    # thresholds: pooled, matched, within folds, and out of fold within the training data
    t = thr90(y, B)
    rows.append(row(name, "hair_thresholds", "sensgap_pooled", gap_pooled(y, B, a, t), boot_gap(y, B, a, W),
                    n_mel_with=int(((y == 1) & (a == 1)).sum()), n_mel_without=int(((y == 1) & (a == 0)).sum())))
    rows.append(row(name, "hair_thresholds", "sensgap_matched", gap_matched(y, B, a), boot_gap(y, B, a, W, matched=True)))
    pf, mf = [], []
    for k in range(len(folds)):
        f = fold_id == k
        pf.append(gap_pooled(y[f], B[f], a[f], thr90(y[f], B[f])))
        mf.append(gap_matched(y[f], B[f], a[f]))
    rows.append(row(name, "hair_thresholds", "sensgap_pooled_infold", np.mean(pf), fold_min=min(pf), fold_max=max(pf)))
    rows.append(row(name, "hair_thresholds", "sensgap_matched_infold", np.mean(mf), fold_min=min(mf), fold_max=max(mf)))
    # inner out-of-fold thresholds
    det_one, det_grp = np.zeros(len(y)), np.zeros(len(y))
    for k, (tr, te) in enumerate(folds):
        inner = C.diag_folds(y[tr], np.unique(g[tr], return_inverse=True)[1], seed=C.SEED + 1 + k)
        s_in = np.zeros(len(tr))
        for itr, ite in inner:
            pca = C.fit_pca(X[tr][itr])
            s_, c_ = C.fit_lr(pca.transform(X[tr][itr]), y[tr][itr])
            s_in[ite] = C.predict(s_, c_, pca.transform(X[tr][ite]))
        t_one = thr90(y[tr], s_in)
        det_one[te] = B[te] >= t_one
        for grp in (1, 0):
            mtr, mte = a[tr] == grp, te[a[te] == grp]
            det_grp[mte] = B[mte] >= thr90(y[tr][mtr], s_in[mtr])
    Wf = W.astype(np.float64)

    def wshare(mask, det):
        return (Wf[:, mask] @ det[mask]) / Wf[:, mask].sum(axis=1)

    for tag, det in (("oof_threshold", det_one), ("oof_threshold_matched", det_grp)):
        m1, m0 = (y == 1) & (a == 1), (y == 1) & (a == 0)
        rows.append(row(name, "hair_thresholds", f"sensgap_{tag}", det[m1].mean() - det[m0].mean(), wshare(m1, det) - wshare(m0, det)))
        rows.append(row(name, "hair_thresholds", f"sensitivity_{tag}", det[y == 1].mean(), wshare(y == 1, det)))
        rows.append(row(name, "hair_thresholds", f"specificity_{tag}", 1 - det[y == 0].mean(), 1 - wshare(y == 0, det)))
    print(f"[{key}] thresholds done ({time.time() - t0:.0f}s)", flush=True)

    # lesion-weighted difference keeping every melanoma image
    mel = y == 1
    det = (B >= t).astype(float)
    tb = C.w_operating_points(y, B, W)[2]
    detb = (B[None, :] >= tb[:, None]).astype(np.float64)
    vals, bvals = [], []
    for grp in (1, 0):
        m = mel & (a == grp)
        cl = g[m]
        u, inv, cnt = np.unique(cl, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]                               # each lesion weighs 1 within the group
        vals.append((w * det[m]).sum() / w.sum())
        wb = Wf[:, m] * w[None, :]
        bvals.append((wb * detb[:, m]).sum(axis=1) / wb.sum(axis=1))
    n_mixed = len(set(g[mel & (a == 1)]) & set(g[mel & (a == 0)]))
    rows.append(row(name, "hair_weighted", "sensgap_pooled_lesion_weighted", vals[0] - vals[1], bvals[0] - bvals[1],
                    n_lesions_with=int(len(np.unique(g[mel & (a == 1)]))), n_lesions_without=int(len(np.unique(g[mel & (a == 0)]))),
                    n_lesions_both=int(n_mixed)))

    # standardised over source x site x age group x sex
    age = pd.to_numeric(meta["age_approx"], errors="coerce")
    strata = (np.where(meta["source"] == "BCN", "B", "E") + "|" + meta["anatom_site"].fillna("nr").astype(str).values + "|"
              + np.select([age < 40, (age >= 40) & (age < 60), age >= 60], ["<40", "40-59", "60+"], "nr") + "|"
              + meta["sex"].fillna("nr").astype(str).values)
    num, den, used = 0.0, 0.0, 0
    for v in np.unique(strata[mel]):
        s1, s0 = mel & (a == 1) & (strata == v), mel & (a == 0) & (strata == v)
        if s1.sum() == 0 or s0.sum() == 0:
            continue
        wv = (mel & (strata == v)).sum()
        num += wv * (det[s1].mean() - det[s0].mean())
        den += wv
        used += 1
    # bootstrap with the same strata and stratum weights
    nb = np.zeros(W.shape[0])
    for v in np.unique(strata[mel]):
        s1, s0 = mel & (a == 1) & (strata == v), mel & (a == 0) & (strata == v)
        if s1.sum() == 0 or s0.sum() == 0:
            continue
        wv = (mel & (strata == v)).sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            d1 = (Wf[:, s1] * detb[:, s1]).sum(axis=1) / Wf[:, s1].sum(axis=1)
            d0 = (Wf[:, s0] * detb[:, s0]).sum(axis=1) / Wf[:, s0].sum(axis=1)
        nb += wv * np.nan_to_num(d1 - d0)
    rows.append(row(name, "hair_standardised", "sensgap_pooled_standardised", num / den, nb / den, n_strata=used,
                    melanoma_images_in_strata=int(den)))
    print(f"[{key}] weighted and standardised done ({time.time() - t0:.0f}s)", flush=True)

    # whole thumbnail as input
    nocrop = C.embedding_file(key, "isic_nocrop")
    if nocrop.exists():
        Xn = C.load_embeddings(key, "isic_nocrop")[isic.diag]
        Bn = oof_scores(Xn, y, folds)[0]["B"]
        tn = thr90(y, Bn)
        rows.append(row(name, "uncropped", "auc_reference_uncropped", C.wauc(y, Bn), C.wauc(y, Bn, W)))
        rows.append(row(name, "uncropped", "sensgap_pooled_uncropped", gap_pooled(y, Bn, a, tn), boot_gap(y, Bn, a, W)))
        rows.append(row(name, "uncropped", "sensgap_matched_uncropped", gap_matched(y, Bn, a), boot_gap(y, Bn, a, W, matched=True)))
        t95 = C.w_operating_points(y, Bn)[3]
        tb95 = C.w_operating_points(y, Bn, W)[3]
        g95 = (Bn[mel & (a == 1)] >= t95).mean() - (Bn[mel & (a == 0)] >= t95).mean()
        b95 = C.miss_rows(y, Bn, 0, tb95, mel & (a == 1), W)[1] - C.miss_rows(y, Bn, 0, tb95, mel & (a == 0), W)[1]
        rows.append(row(name, "uncropped", "sensgap_95sens_uncropped", g95, b95))
        t95c, tb95c = C.w_operating_points(y, B)[3], C.w_operating_points(y, B, W)[3]
        rows.append(row(name, "uncropped", "sensgap_95sens_cropped",
                        (B[mel & (a == 1)] >= t95c).mean() - (B[mel & (a == 0)] >= t95c).mean(),
                        C.miss_rows(y, B, 0, tb95c, mel & (a == 1), W)[1] - C.miss_rows(y, B, 0, tb95c, mel & (a == 0), W)[1]))

    # HAM10000: transferred probe, labelled against unlabelled melanomas
    hamfile = C.embedding_file(key, "ham_thumb")
    if hamfile.exists():
        ham = C.load_ham()
        Xh = C.load_embeddings(key, "ham_thumb")[ham.keep]
        yh, lab = ham.y_mel[ham.keep], ham.has_labels[ham.keep]
        pca = C.fit_pca(X)
        s_, c_ = C.fit_lr(pca.transform(X), y)
        ph = C.predict(s_, c_, pca.transform(Xh))
        t_dev = thr90(y, B)
        t_ham = thr90(yh, ph)
        rows.append(row(name, "ham_unlabelled", "mean_probability_all", ph.mean(), prevalence=float(yh.mean()), n=int(len(yh))))
        rows.append(row(name, "ham_unlabelled", "mean_probability_labelled", ph[lab].mean(), prevalence=float(yh[lab].mean()), n=int(lab.sum())))
        for grp, m in (("labelled", (yh == 1) & lab), ("unlabelled", (yh == 1) & ~lab)):
            rows.append(row(name, "ham_unlabelled", f"melanoma_mean_logit_{grp}", C.logit(ph[m]).mean(), n=int(m.sum())))
            rows.append(row(name, "ham_unlabelled", f"melanoma_sens_devthreshold_{grp}", (ph[m] >= t_dev).mean(), n=int(m.sum())))
            rows.append(row(name, "ham_unlabelled", f"melanoma_sens_hamthreshold_{grp}", (ph[m] >= t_ham).mean(), n=int(m.sum())))
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"rev29_{key}.csv", index=False)
    print(f"[{key}] written ({time.time() - t0:.0f}s)", flush=True)


def refit(key, R=100):
    """Cluster resamples refitting every step of the grouped protocol."""
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g, Z = isic.yd, isic.groups_diag, isic.Zd
    X = C.load_embeddings(key, "isic")[isic.diag]
    ug = np.unique(g)
    rs = np.random.RandomState(C.SEED + 29)
    rows = []
    for b in range(R + 1):
        if b == 0:
            idx = np.arange(len(y))                       # the original data, for reference
        else:
            drawn = rs.choice(ug, len(ug), replace=True)
            members = {c: np.flatnonzero(g == c) for c in np.unique(drawn)}
            idx = np.concatenate([members[c] for c in drawn])
        yb, gb, Zb, Xb = y[idx], g[idx], Z[idx], X[idx]
        folds = C.diag_folds(yb, np.unique(gb, return_inverse=True)[1], seed=C.SEED + b)
        sc, _ = oof_scores(Xb, yb, folds, Zb, arms=("C:all", "E:all", "C:hair", "E:hair"))
        ab = Zb[:, HAIR].astype(int)
        r = dict(model=name, resample=b, auc_B=C.wauc(yb, sc["B"]))
        for arm in ("C:all", "E:all", "C:hair", "E:hair"):
            r[f"cost_{arm.replace(':', '_')}"] = r["auc_B"] - C.wauc(yb, sc[arm])
        r["sensgap_pooled"] = gap_pooled(yb, sc["B"], ab, thr90(yb, sc["B"]))
        r["sensgap_matched"] = gap_matched(yb, sc["B"], ab)
        rows.append(r)
        if b % 10 == 0:
            print(f"[{key}] refit resample {b}/{R} ({time.time() - t0:.0f}s)", flush=True)
            PARTS.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(PARTS / f"rev29refit_{key}.csv", index=False)
    pd.DataFrame(rows).to_csv(PARTS / f"rev29refit_{key}.csv", index=False)


def cohort_checks():
    """Patients represented in more than one fold, and HAM10000 lesions by series, diagnosis and
    availability of artefact labels."""
    meta = pd.read_csv(C.DATA / "isic2019" / "development_metadata.csv")
    lists = pd.read_csv(C.RESULTS / "lists" / "development_images.csv")
    d = lists.merge(meta[["image", "patient_id", "lesion_id"]], on="image", how="left")
    d = d[d["patient_id"].notna()]
    pt = (d.groupby("patient_id")
          .agg(images=("image", "size"), folds=("fold", "nunique"), lesion_clusters=("cluster", "nunique"),
               lesion_identifiers=("lesion_id", "nunique"))
          .reset_index())
    pt.to_csv(C.TABLES / "patient_fold_overlap.csv", index=False)
    print(f"patients: {len(d)} images of {len(pt)} patients; {int((pt.images > 1).sum())} with more than one image; "
          f"{int((pt.folds > 1).sum())} in more than one fold ({int(pt.loc[pt.folds > 1, 'images'].sum())} images)")
    h = pd.read_csv(C.RESULTS / "lists" / "ham10000_lesions.csv")
    h["series"] = np.where(h["series"] == "vidir_molemax", "MoleMax", "other series")
    ct = (h.groupby(["series", "melanoma"])["artefact_labels"]
          .agg(lesions_with_labels=lambda s: int((s == 1).sum()), lesions_without_labels=lambda s: int((s == 0).sum()))
          .reset_index())
    ct.to_csv(C.TABLES / "ham10000_crosstab_series_label.csv", index=False)
    print(ct.to_string(index=False))


def merge():
    cohort_checks()
    order = list(C.MODELS)
    frames = [pd.read_csv(p) for p in sorted(PARTS.glob("rev29_*.csv"))]
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        df.sort_values("_o", kind="stable").drop(columns="_o").to_csv(C.TABLES / "revision_real.csv", index=False)
        print(f"wrote revision_real.csv ({len(df)} rows)")
    frames = [pd.read_csv(p) for p in sorted(PARTS.glob("rev29refit_*.csv"))]
    if frames:
        out = []
        for f in frames:
            orig, res = f[f["resample"] == 0].iloc[0], f[f["resample"] > 0]
            for c in [c for c in f.columns if c not in ("model", "resample")]:
                lo, hi = np.percentile(res[c], [2.5, 97.5])
                out.append(dict(model=orig["model"], quantity=c, estimate=orig[c], lo=lo, hi=hi, n_resamples=len(res)))
        df = pd.DataFrame(out)
        df["_o"] = df["model"].map(order.index)
        df.sort_values("_o", kind="stable").drop(columns="_o").to_csv(C.TABLES / "revision_refit.csv", index=False)
        print(f"wrote revision_refit.csv ({len(df)} rows)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    elif len(sys.argv) > 2 and sys.argv[2] == "--refit":
        refit(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    else:
        main(sys.argv[1])
