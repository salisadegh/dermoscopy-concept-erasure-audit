"""Stage 2. Every reported statistic, computed from the saved scores.

    python 04_metrics.py <embedding-key> core    # main statistics for one encoder
    python 04_metrics.py <embedding-key> extra   # decodability, sensitivity analyses, reference distributions
    python 04_metrics.py --merge                 # merge all encoders into the CSV tables

The two per-encoder calls write to results/tables/_parts/; "core" needs the outputs of 01, 06 and
07, "extra" those of 01, 01b, 02, 03 and 08.

Arms: B reference probe; C marginal erasure; E class-conditional erasure; D random-subspace
control; BZ reference probe with the artefact labels appended; A probe on the full-dimensional
embedding.

Confidence intervals are percentile intervals from 2,000 resamples.  In the development cohort the
resampling unit is the lesion (cluster bootstrap); in HAM10000 and PH2, which contain one image
per lesion, it is the image.  The same resamples are used for every statistic on a cohort, so all
differences are paired.  p values are two-sided Wald tests using the bootstrap standard error.
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd

import common as C

ART = C.ARTIFACTS
K = len(ART)
THRESHOLDS = [0.05, 0.10, 0.20]
PARTS = C.TABLES / "_parts"
ERASED = ("C", "E", "F")
PROBED = "BCEF"


def stat(row, name, point, boot, p=False):
    s = C.summarise(point, boot)
    row[name], row[name + "_lo"], row[name + "_hi"] = s["est"], s["lo"], s["hi"]
    if p:
        row[name + "_se"], row[name + "_p"] = s["se"], s["p"]
    return s


def within_between_covariance(t, y, z):
    """Pooled within-class covariance of t with z and the between-class component; the two sum
    to the total covariance."""
    pi = y.mean()
    within = sum((y == c).mean() * np.cov(t[y == c], z[y == c], bias=True)[0, 1] for c in (0, 1))
    between = pi * (1 - pi) * (t[y == 1].mean() - t[y == 0].mean()) * (z[y == 1].mean() - z[y == 0].mean())
    return within, between


def covariate_design(meta):
    """Indicator columns for diagnostic subtype, source, sex and anatomical site, plus age."""
    cols = []
    for col in ("diagnosis_3", "source", "sex", "anatom_site"):
        d = pd.get_dummies(meta[col].fillna("not recorded").astype(str), drop_first=True)
        d = d.loc[:, d.sum() >= 20]
        cols.append(d.values.astype(float))
    age = pd.to_numeric(meta["age_approx"], errors="coerce")
    cols.append(np.column_stack([age.fillna(age.mean()).values, age.isna().values.astype(float)]))
    return np.hstack(cols)


def one_model(name, key, mode):
    core, extra = mode == "core", mode == "extra"
    t0 = time.time()
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    W = C.cluster_weights(g)
    Wf = W.astype(np.float64)
    Z_full = isic.Z.astype(int)
    yh = ham.y_mel[ham.keep]
    Wh = C.iid_weights(len(yh))
    yh_broad = ham.meta["malignant"].values.astype(int)
    Wh_broad = C.iid_weights(len(yh_broad))
    yp, Zp = ph2.y, ph2.Z
    Wp = C.iid_weights(len(yp))
    profile = np.array(["".join(map(str, r)) for r in Z])
    profile_ph2 = np.array(["".join(map(str, r)) for r in Zp])
    has_lesion_id = isic.meta_d["lesion_id"].notna().values
    artefact_free = Z.sum(axis=1) == 0
    source = isic.meta_d["source"].values
    source_profile = np.array([f"{s}|{p}" for s, p in zip(source, profile)])
    ones = np.ones((1, len(y)), dtype=np.int16)

    d = dict(np.load(C.SCORES / f"{key}_core.npz"))
    raw_path = C.SCORES / f"{key}_raw.npz"
    raw = dict(np.load(raw_path)) if raw_path.exists() else None
    out = {k: [] for k in FILES}
    base = dict(model=name)
    arms = ("B", "C", "E", "F", "D", "BZ")

    # ---------------------------------------------------------------- AUROC in the development cohort
    pt = {a: C.wauc(y, d[a]) for a in arms}
    bt = {a: C.wauc(y, d[a], W) for a in arms}

    if core:
        r = dict(base, n=len(y), n_melanoma=int(y.sum()))
        for a in arms:
            stat(r, f"auc_{a}", pt[a], bt[a])
        for a in ("C", "E", "F", "D", "BZ"):
            stat(r, f"d_{a}B", pt[a] - pt["B"], bt[a] - bt["B"], p=True)
        stat(r, "d_EC", pt["E"] - pt["C"], bt["E"] - bt["C"], p=True)
        stat(r, "d_FE", pt["F"] - pt["E"], bt["F"] - bt["E"], p=True)
        out["main"].append(r)
        rk = d["erased_rank"]
        out["rank"].append(dict(base, marginal_min=int(rk[:, 0].min()), marginal_max=int(rk[:, 0].max()),
                                conditional_min=int(rk[:, 1].min()), conditional_max=int(rk[:, 1].max()),
                                per_class_min=int(rk[:, 2].min()), per_class_max=int(rk[:, 2].max())))

        for f in np.unique(d["fold_id"]):                                  # per-fold AUROC
            m = d["fold_id"] == f
            r = dict(base, fold=int(f), n=int(m.sum()), n_melanoma=int(y[m].sum()))
            for a in ("B", "C", "E", "F", "D"):
                r[f"auc_{a}"] = C.wauc(y[m], d[a][m])
            out["perfold"].append(r)

    if extra and raw is not None:
        pa, ba = C.wauc(y, raw["diag_raw"]), C.wauc(y, raw["diag_raw"], W)
        r = dict(base)
        stat(r, "auc_A", pa, ba)
        stat(r, "auc_B", pt["B"], bt["B"])
        stat(r, "d_BA", pt["B"] - pa, bt["B"] - ba, p=True)
        out["fulldim"].append(r)

    ph_mel = {a: C.wauc(yh, d[f"ham_{a}"][ham.keep]) for a in "BCED"}
    bh_mel = {a: C.wauc(yh, d[f"ham_{a}"][ham.keep], Wh) for a in "BCED"} if core else None

    if core:
        # ---------------------------------------------------------------- external: HAM10000
        for label, yy, WW, sel in (("melanoma_vs_benign", yh, Wh, ham.keep),
                                   ("malignant_vs_benign", yh_broad, Wh_broad, np.ones(len(yh_broad), bool))):
            ph = {a: C.wauc(yy, d[f"ham_{a}"][sel]) for a in "BCEFD"}
            bh = {a: C.wauc(yy, d[f"ham_{a}"][sel], WW) for a in "BCEFD"}
            r = dict(base, cohort="HAM10000", label=label, n=len(yy), n_positive=int(yy.sum()))
            for a in "BCEFD":
                stat(r, f"auc_{a}", ph[a], bh[a])
            for a in "CEFD":
                stat(r, f"d_{a}B", ph[a] - ph["B"], bh[a] - bh["B"], p=True)
            stat(r, "d_EC", ph["E"] - ph["C"], bh["E"] - bh["C"], p=True)
            out["external"].append(r)

        # ---------------------------------------------------------------- external: PH2 (melanoma versus naevus)
        pp = {a: C.wauc(yp, d[f"ph2_{a}"]) for a in "BCEFD"}
        bp = {a: C.wauc(yp, d[f"ph2_{a}"], Wp) for a in "BCEFD"}
        r = dict(base, cohort="PH2", label="melanoma_vs_naevus", n=len(yp), n_positive=int(yp.sum()))
        for a in "BCEFD":
            stat(r, f"auc_{a}", pp[a], bp[a])
        for a in "CEFD":
            stat(r, f"d_{a}B", pp[a] - pp["B"], bp[a] - bp["B"], p=True)
        stat(r, "d_EC", pp["E"] - pp["C"], bp["E"] - bp["C"], p=True)
        out["external"].append(r)
        r = dict(base)
        for a in PROBED:
            pa, share = C.waauc(yp, d[f"ph2_{a}"], profile_ph2)
            ba, _ = C.waauc(yp, d[f"ph2_{a}"], profile_ph2, Wp)
            stat(r, f"auc_{a}", pp[a], bp[a])
            stat(r, f"aauc_{a}", pa, ba)
            stat(r, f"gap_{a}", pp[a] - pa, bp[a] - ba, p=True)
            r["cases_in_shared_strata"] = share
        out["ph2dx"].append(r)

    if core:
        # ---------------------------------------------------------------- covariate-adjusted AUROC
        adj_pt, adj_bt = {}, {}
        for arm in PROBED:
            r = dict(base, arm=arm)
            stat(r, "auc", pt[arm], bt[arm])
            pa, share = C.waauc(y, d[arm], profile)
            ba, _ = C.waauc(y, d[arm], profile, W)
            adj_pt[arm], adj_bt[arm] = pa, ba
            stat(r, "aauc_profile", pa, ba)
            stat(r, "gap_profile", pt[arm] - pa, bt[arm] - ba, p=True)
            r["cases_in_shared_strata"] = share
            if arm != "B":
                stat(r, "d_aauc_vs_B", pa - adj_pt["B"], ba - adj_bt["B"], p=True)
            for tag, strata in (("source", source), ("source_profile", source_profile)):
                pa2, share2 = C.waauc(y, d[arm], strata)
                ba2, _ = C.waauc(y, d[arm], strata, W)
                stat(r, f"aauc_{tag}", pa2, ba2)
                stat(r, f"gap_{tag}", pt[arm] - pa2, bt[arm] - ba2, p=True)
                r[f"cases_in_shared_strata_{tag}"] = share2
            for j, art in enumerate(ART):
                pj, _ = C.waauc(y, d[arm], Z[:, j])
                bj, _ = C.waauc(y, d[arm], Z[:, j], W)
                stat(r, f"gap_{art}", pt[arm] - pj, bt[arm] - bj, p=True)
            out["adjusted"].append(r)

        # ---------------------------------------------------------------- subgroups
        subsets = [("artefact_free", artefact_free), ("any_artefact", ~artefact_free),
                   ("lesion_id_known", has_lesion_id), ("source_BCN", source == "BCN"), ("source_other", source == "Other")]
        for j, art in enumerate(ART):
            subsets += [(f"{art}_present", Z[:, j] == 1), (f"{art}_absent", Z[:, j] == 0)]
        for label, m in subsets:
            if y[m].sum() < 10 or (1 - y[m]).sum() < 10:
                continue
            r = dict(base, subset=label, n=int(m.sum()), n_melanoma=int(y[m].sum()))
            sp = {a: C.wauc(y[m], d[a][m]) for a in PROBED}
            sb = {a: C.wauc(y[m], d[a][m], W[:, m]) for a in PROBED}
            for a in PROBED:
                stat(r, f"auc_{a}", sp[a], sb[a])
            for a in ERASED:
                stat(r, f"d_{a}B", sp[a] - sp["B"], sb[a] - sb["B"], p=True)
            out["subgroup"].append(r)

        # ---------------------------------------------------------------- single-artefact and leave-one-out erasure
        for j, art in enumerate(ART):
            r = dict(base, artefact=art)
            ps, bs = C.wauc(y, d["single"][j]), C.wauc(y, d["single"][j], W)
            pl, bl = C.wauc(y, d["loo"][j]), C.wauc(y, d["loo"][j], W)
            stat(r, "d_single", ps - pt["B"], bs - bt["B"], p=True)
            stat(r, "d_all_but_this", pl - pt["B"], bl - bt["B"], p=True)
            stat(r, "d_added_by_this", pt["C"] - pl, bt["C"] - bl, p=True)
            phs = C.wauc(yh, d["ham_single"][j][ham.keep])
            bhs = C.wauc(yh, d["ham_single"][j][ham.keep], Wh)
            stat(r, "ham_d_single", phs - ph_mel["B"], bhs - bh_mel["B"], p=True)
            out["single"].append(r)

    if extra:
        # ---------------------------------------------------------------- artefact decodability
        nl_path = C.SCORES / f"{key}_nonlinear.npz"
        nl = dict(np.load(nl_path)) if nl_path.exists() else None
        W_full = C.cluster_weights(isic.groups_full) if raw is not None else None
        for j, art in enumerate(ART):
            z = Z[:, j]
            r = dict(base, artefact=art, n_positive=int(z.sum()))
            for tag in ("pre", "post", "post_cond", "pre_in", "post_in"):
                s = d[f"dec_{tag}"][j]
                stat(r, f"auc_{tag}", C.wauc(z, s), C.wauc(z, s, W))
            for tag in ("pre", "post", "post_cond"):                     # averaged within diagnostic class
                s = d[f"dec_{tag}"][j]
                pa, _ = C.waauc(z, s, y)
                ba, _ = C.waauc(z, s, y, W)
                stat(r, f"auc_{tag}_within_class", pa, ba)
            if nl is not None:
                for tag in ("pre", "post", "post_cond"):
                    s = nl[f"mlp_{tag}"][j]
                    stat(r, f"auc_mlp_{tag}", C.wauc(z, s), C.wauc(z, s, W))
            if raw is not None:
                zf = Z_full[:, j]
                r["n_positive_all"] = int(zf.sum())
                stat(r, "auc_raw", C.wauc(zf, raw["art_raw"][j]), C.wauc(zf, raw["art_raw"][j], W_full))
            out["decod"].append(r)
            zp = Zp[:, j]
            if zp.sum() >= 10 and (1 - zp).sum() >= 10:
                r = dict(base, artefact=art, n=len(zp), n_positive=int(zp.sum()))
                stat(r, "auc_pre", C.wauc(zp, d["ph2_art_pre"][j]), C.wauc(zp, d["ph2_art_pre"][j], Wp))
                stat(r, "auc_post", C.wauc(zp, d["ph2_art_post"][j]), C.wauc(zp, d["ph2_art_post"][j], Wp))
                if raw is not None:
                    stat(r, "auc_raw", C.wauc(zp, raw["ph2_art_raw"][j]), C.wauc(zp, raw["ph2_art_raw"][j], Wp))
                out["ph2"].append(r)
        del W_full

    if core:
        # ---------------------------------------------------------------- dependence of the diagnostic score on artefacts
        X_cond = np.column_stack([np.ones(len(y)), y, Z]).astype(float)       # intercept, diagnosis, artefacts
        X_marg = np.column_stack([np.ones(len(y)), Z]).astype(float)          # intercept, artefacts
        X_adj = np.column_stack([np.ones(len(y)), Z, covariate_design(isic.meta_d)]).astype(float)
        for arm in PROBED:
            t = C.logit(d[arm])
            t = (t - t.mean()) / t.std()
            cp, cb = C.w_ols(X_cond, t, ones)[0], C.w_ols(X_cond, t, W)
            ap, ab = C.w_ols(X_adj, t, ones)[0], C.w_ols(X_adj, t, W)
            r = dict(base, arm=arm)
            for j, art in enumerate(ART):
                stat(r, f"coef_{art}", cp[2 + j], cb[:, 2 + j], p=True)
                stat(r, f"coef_adj_{art}", ap[1 + j], ab[:, 1 + j], p=True)
            out["dependence"].append(r)
            for j, art in enumerate(ART):
                within, between = within_between_covariance(t, y, Z[:, j].astype(float))
                out["covariance"].append(dict(base, arm=arm, artefact=art, cov_within=within, cov_between=between,
                                              cov_total=within + between))
            if arm == "B":
                # reference score with its linear association with the artefact labels removed after the fact
                r = dict(base)
                for tag, Xd, first in (("marginal", X_marg, 1), ("conditional", X_cond, 2)):
                    bp_, bb_ = C.w_ols(Xd, t, ones)[0], C.w_ols(Xd, t, W)
                    res_p = t - Z @ bp_[first:first + K]
                    res_b = t[None, :] - bb_[:, first:first + K] @ Z.T
                    pr = C.wauc(y, res_p)
                    br = C.wauc_rows(y, res_b, W)
                    stat(r, f"auc_{tag}", pr, br)
                    stat(r, f"d_{tag}", pr - pt["B"], br - bt["B"], p=True)
                out["decorrelation"].append(r)

        # ---------------------------------------------------------------- operating points and miss rates by artefact
        op = {}
        for regime, yy, WW, sc in (("development", y, W, {a: d[a] for a in PROBED}),
                                   ("HAM10000", yh, Wh, {a: d[f"ham_{a}"][ham.keep] for a in PROBED})):
            r = dict(base, regime=regime)
            for a in PROBED:
                p_ = C.w_operating_points(yy, sc[a])
                b_ = C.w_operating_points(yy, sc[a], WW)
                op[(regime, a)] = (p_, b_)
                stat(r, f"sens90_{a}", p_[0], b_[0])
                stat(r, f"spec95_{a}", p_[1], b_[1])
            for a in ERASED:
                (pB, bB), (pA, bA) = op[(regime, "B")], op[(regime, a)]
                stat(r, f"d_sens90_{a}", pA[0] - pB[0], bA[0] - bB[0], p=True)
                stat(r, f"d_spec95_{a}", pA[1] - pB[1], bA[1] - bB[1], p=True)
            out["operating"].append(r)

        mel = y == 1
        for j, art in enumerate(ART):
            present, absent = mel & (Z[:, j] == 1), mel & (Z[:, j] == 0)
            if present.sum() < 20:
                continue
            r = dict(base, artefact=art, n_melanoma_with=int(present.sum()), n_melanoma_without=int(absent.sum()))
            res = {}
            for a in PROBED:
                (p_, b_) = op[("development", a)]
                thr_p, thr_b = p_[2], b_[2]                                     # threshold giving 90% specificity overall
                s = d[a]

                def miss(mask):
                    point = 1.0 - (s[mask] >= thr_p).mean()
                    hit = (s[mask][None, :] >= thr_b[:, None]).astype(np.float64)
                    w = Wf[:, mask]
                    return point, 1.0 - (w * hit).sum(axis=1) / w.sum(axis=1)

                (mp, mb), (ap_, ab_) = miss(present), miss(absent)
                res[a] = (mp, mb, ap_, ab_)
                stat(r, f"miss_with_{a}", mp, mb)
                stat(r, f"miss_without_{a}", ap_, ab_)
                stat(r, f"miss_gap_{a}", mp - ap_, mb - ab_, p=True)
            for a in ERASED:
                stat(r, f"d_miss_with_{a}", res[a][0] - res["B"][0], res[a][1] - res["B"][1], p=True)
                stat(r, f"d_miss_without_{a}", res[a][2] - res["B"][2], res[a][3] - res["B"][3], p=True)
                stat(r, f"d_miss_gap_{a}", (res[a][0] - res[a][2]) - (res["B"][0] - res["B"][2]),
                     (res[a][1] - res[a][3]) - (res["B"][1] - res["B"][3]), p=True)
            out["miss"].append(r)

        # ---------------------------------------------------------------- missed melanomas with and without hair, within source
        j_hair = ART.index("hair")
        for sname in ("BCN", "Other"):
            in_source = source == sname
            present, absent = mel & in_source & (Z[:, j_hair] == 1), mel & in_source & (Z[:, j_hair] == 0)
            r = dict(base, artefact="hair", source=sname, n_melanoma_with=int(present.sum()), n_melanoma_without=int(absent.sum()))
            res = {}
            for a in PROBED:
                (p_, b_) = op[("development", a)]
                thr_p, thr_b = p_[2], b_[2]                                     # the same overall threshold as above
                s = d[a]

                def miss_in(mask):
                    point = 1.0 - (s[mask] >= thr_p).mean()
                    hit = (s[mask][None, :] >= thr_b[:, None]).astype(np.float64)
                    w = Wf[:, mask]
                    return point, 1.0 - (w * hit).sum(axis=1) / w.sum(axis=1)

                (mp, mb), (ap_, ab_) = miss_in(present), miss_in(absent)
                res[a] = (mp, mb, ap_, ab_)
                stat(r, f"miss_with_{a}", mp, mb)
                stat(r, f"miss_without_{a}", ap_, ab_)
                stat(r, f"miss_gap_{a}", mp - ap_, mb - ab_, p=True)
            for a in ERASED:
                stat(r, f"d_miss_with_{a}", res[a][0] - res["B"][0], res[a][1] - res["B"][1], p=True)
                stat(r, f"d_miss_without_{a}", res[a][2] - res["B"][2], res[a][3] - res["B"][3], p=True)
            out["miss_source"].append(r)

        # ---------------------------------------------------------------- calibration and net benefit
        for regime, yy, WW, sc in (("development", y, W, {a: d[a] for a in PROBED}),
                                   ("HAM10000", yh, Wh, {a: d[f"ham_{a}"][ham.keep] for a in PROBED})):
            one = np.ones((1, len(yy)), dtype=np.int16)
            r = dict(base, regime=regime, prevalence=float(yy.mean()))
            cal = {}
            for a in PROBED:
                cal[a] = dict(
                    brier=(C.w_brier(yy, sc[a], one)[0], C.w_brier(yy, sc[a], WW)),
                    ece=(C.w_ece(yy, sc[a], one)[0], C.w_ece(yy, sc[a], WW)),
                )
                ip, sp_ = C.w_calibration(yy, sc[a], one)
                ib, sb_ = C.w_calibration(yy, sc[a], WW)
                cal[a]["intercept"], cal[a]["slope"] = (ip[0], ib), (sp_[0], sb_)
                for m in ("brier", "ece", "intercept", "slope"):
                    stat(r, f"{m}_{a}", *cal[a][m])
            for a in ERASED:
                for m in ("brier", "ece", "slope"):
                    stat(r, f"d_{m}_{a}", cal[a][m][0] - cal["B"][m][0], cal[a][m][1] - cal["B"][m][1], p=True)
            out["calibration"].append(r)

            for pt_ in THRESHOLDS:
                r = dict(base, regime=regime, threshold=pt_)
                nb = {}
                for a in PROBED:
                    p_nb, p_all = C.w_net_benefit(yy, sc[a], pt_, one)
                    b_nb, b_all = C.w_net_benefit(yy, sc[a], pt_, WW)
                    nb[a] = (p_nb[0], b_nb)
                    stat(r, f"nb_{a}", p_nb[0], b_nb)
                stat(r, "nb_treat_all", p_all[0], b_all)
                for a in ERASED:
                    stat(r, f"d_{a}B", nb[a][0] - nb["B"][0], nb[a][1] - nb["B"][1], p=True)
                for a in PROBED:
                    stat(r, f"d_{a}_all", nb[a][0] - p_all[0], nb[a][1] - b_all, p=True)
                out["netbenefit"].append(r)

    if extra:
        # ---------------------------------------------------------------- sensitivity analyses
        sp_path = C.SCORES / f"{key}_sensitivity.npz"
        if sp_path.exists():
            s = dict(np.load(sp_path))
            settings = sorted({k.replace("ham_", "").rsplit("_", 1)[0] for k in s})
            for st in settings:
                r = dict(base, setting=st)
                sb_ = {a: C.wauc(y, s[f"{st}_{a}"], W) for a in PROBED if f"{st}_{a}" in s}
                sp_ = {a: C.wauc(y, s[f"{st}_{a}"]) for a in sb_}
                hb_ = {a: C.wauc(yh, s[f"ham_{st}_{a}"][ham.keep], Wh) for a in sb_}
                hp_ = {a: C.wauc(yh, s[f"ham_{st}_{a}"][ham.keep]) for a in sb_}
                stat(r, "auc_B", sp_["B"], sb_["B"])
                stat(r, "ham_auc_B", hp_["B"], hb_["B"])
                for a in ERASED:
                    if a in sb_:
                        stat(r, f"d_{a}B", sp_[a] - sp_["B"], sb_[a] - sb_["B"], p=True)
                        stat(r, f"ham_d_{a}B", hp_[a] - hp_["B"], hb_[a] - hb_["B"], p=True)
                out["sensitivity"].append(r)

        # ---------------------------------------------------------------- reference distributions for the erasure effect
        npth = C.SCORES / f"{key}_nulls.npz"
        if npth.exists():
            nl_ = dict(np.load(npth))
            real = {"": pt["C"] - pt["B"], "ham_": ph_mel["C"] - ph_mel["B"]}
            real_e = {"": pt["E"] - pt["B"], "ham_": ph_mel["E"] - ph_mel["B"]}
            for prefix, cohort in (("", "development"), ("ham_", "HAM10000")):
                for kind in ("rotation", "permuted", "conditional"):
                    if prefix + kind not in nl_:
                        continue
                    v = nl_[prefix + kind]
                    out["nulls"].append(dict(
                        base, cohort=cohort, null=kind, draws=len(v), observed=real[prefix], observed_E=real_e[prefix],
                        null_mean=v.mean(), null_sd=v.std(ddof=1), null_min=v.min(), null_max=v.max(),
                        null_p2_5=np.percentile(v, 2.5), null_p97_5=np.percentile(v, 97.5),
                        share_at_least_as_negative=float((v <= real[prefix]).mean()),
                        share_at_least_as_negative_E=float((v <= real_e[prefix]).mean()),
                    ))

    if core:
        # ---------------------------------------------------------------- erasure with manually assigned artefact labels
        man_path = C.SCORES / f"{key}_manual.npz"
        if man_path.exists():
            m = dict(np.load(man_path))
            sel = m["selected"]
            ym, Wm = y[sel], W[:, sel]
            manual = C.load_manual_annotations().set_index("image")
            Zm = manual.loc[isic.meta_d["image"][sel], ART].values.astype(int)
            prof_db = profile[sel]
            prof_man = np.array(["".join(map(str, r_)) for r_ in Zm])
            mp = {a: C.wauc(ym, m[a]) for a in ("B", "C_db", "E_db", "C_manual", "E_manual")}
            mb = {a: C.wauc(ym, m[a], Wm) for a in mp}
            r = dict(base, n=int(sel.sum()), n_melanoma=int(ym.sum()))
            stat(r, "auc_B", mp["B"], mb["B"])
            for a in ("C_db", "E_db", "C_manual", "E_manual"):
                stat(r, f"d_{a}", mp[a] - mp["B"], mb[a] - mb["B"], p=True)
            stat(r, "d_C_manual_vs_db", mp["C_manual"] - mp["C_db"], mb["C_manual"] - mb["C_db"], p=True)
            stat(r, "d_E_manual_vs_db", mp["E_manual"] - mp["E_db"], mb["E_manual"] - mb["E_db"], p=True)
            for tag, prof in (("db", prof_db), ("manual", prof_man)):
                pa, share = C.waauc(ym, m["B"], prof)
                ba, _ = C.waauc(ym, m["B"], prof, Wm)
                stat(r, f"gap_profile_{tag}", mp["B"] - pa, mb["B"] - ba, p=True)
                r[f"cases_in_shared_strata_{tag}"] = share
            out["manual"].append(r)

    print(f"[{name}] {mode} metrics done in {time.time() - t0:.0f}s", flush=True)
    return out


FILES = {"main": "auroc_development", "external": "auroc_external", "ph2dx": "adjusted_auroc_ph2",
         "adjusted": "adjusted_auroc", "subgroup": "subgroup_auroc", "single": "single_artefact_erasure",
         "decod": "artefact_decodability", "ph2": "artefact_decodability_ph2",
         "dependence": "score_dependence_on_artefacts", "covariance": "score_artefact_covariance",
         "decorrelation": "score_decorrelation", "operating": "operating_points", "miss": "miss_rate_by_artefact", "miss_source": "miss_rate_hair_by_source",
         "calibration": "calibration", "netbenefit": "net_benefit", "sensitivity": "sensitivity_analyses",
         "nulls": "reference_distributions", "manual": "manual_label_sensitivity",
         "perfold": "per_fold_auroc", "rank": "erased_rank", "fulldim": "full_dimension_probe"}


def balanced_summary():
    """Mean, SD and range over the repetitions of the subsampling designs (06_balanced.py)."""
    rows = []
    for name, key in C.MODELS.items():
        path = C.SCORES / f"{key}_balanced.csv"
        if not path.exists():
            continue
        b = pd.read_csv(path)
        for design, t in b.groupby("design"):
            r = dict(model=name, key=key, design=design, repeats=len(t), n=float(t["n"].mean()), n_melanoma=float(t["n_melanoma"].mean()),
                     max_prevalence_difference=float(t["max_prevalence_difference"].max()))
            for extra in ("n_eligible", "n_profiles"):
                if extra in t:
                    r[extra] = float(t[extra].mean())
            for art in ART:
                for cls in ("melanoma", "benign"):
                    if f"n_{cls}_{art}" in t:
                        r[f"n_{cls}_{art}"] = float(t[f"n_{cls}_{art}"].mean())
            cols = {"auc_B": t["auc_B"], "aauc_B": t["aauc_B"], "ham_auc_B": t["ham_auc_B"]}
            for a in [a for a in ERASED if f"auc_{a}" in t]:
                cols[f"d_{a}B"] = t[f"auc_{a}"] - t["auc_B"]
                cols[f"d_aauc_{a}B"] = t[f"aauc_{a}"] - t["aauc_B"]
                cols[f"ham_d_{a}B"] = t[f"ham_auc_{a}"] - t["ham_auc_B"]
            for a in [a for a in PROBED if f"coef_{a}_{ART[0]}" in t]:
                coef = t[[f"coef_{a}_{art}" for art in ART]]
                cols[f"mean_abs_coef_{a}"] = coef.abs().mean(axis=1)
                for art in ART:
                    cols[f"coef_{a}_{art}"] = t[f"coef_{a}_{art}"]
            for cname, v in cols.items():
                v = v.dropna()
                r[cname] = v.mean() if len(v) else np.nan
                r[cname + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
                r[cname + "_min"] = v.min() if len(v) else np.nan
                r[cname + "_max"] = v.max() if len(v) else np.nan
            rows.append(r)
    return rows


def merge():
    parts = {}
    for name, key in C.MODELS.items():
        merged = {}
        for mode in ("core", "extra"):
            path = PARTS / f"{key}.{mode}.pkl"
            if path.exists():
                for k, rows in pickle.load(open(path, "rb")).items():
                    merged.setdefault(k, []).extend(rows)
        if merged:
            parts[name] = merged
    for k, fname in FILES.items():
        rows = [r for name in parts for r in parts[name].get(k, [])]
        path = C.TABLES / f"{fname}.csv"
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)
        elif path.exists():
            path.unlink()
    bal = balanced_summary()
    if bal:
        pd.DataFrame(bal).to_csv(C.TABLES / "balanced_subsamples.csv", index=False)
    for stem, fname in (("resolution", "resolution_matched_external"), ("foldseeds", "fold_seed_sensitivity")):
        res = [pd.read_csv(PARTS / f"{stem}_{key}.csv") for key in C.MODELS.values() if (PARTS / f"{stem}_{key}.csv").exists()]
        if res:
            pd.concat(res, ignore_index=True).to_csv(C.TABLES / f"{fname}.csv", index=False)

    print("merged", list(parts), "->", C.TABLES)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--merge":
        merge()
    else:
        key, mode = sys.argv[1], sys.argv[2]
        assert mode in ("core", "extra")
        name = {v: k for k, v in C.MODELS.items()}[key]
        PARTS.mkdir(parents=True, exist_ok=True)
        pickle.dump(one_model(name, key, mode), open(PARTS / f"{key}.{mode}.pkl", "wb"))
