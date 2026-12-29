"""Stage 2d. Estimates of the association-dependent part of discrimination, external uncertainty
that includes refitting, and the cross-cohort duplicate search on matched embeddings.
One encoder per call.

    python 17_estimates_and_refit.py <embedding-key>
    python 17_estimates_and_refit.py --merge
    python 17_estimates_and_refit.py --links      # after the DINOv2 and PanDerm thumbnail embeddings exist

Outputs (results/tables/, after --merge):
  association_estimates.csv  for every encoder, the cost of marginal erasure beside every available
                             estimate of how much discrimination depends on comparisons between
                             artefact profiles: the artefact-adjusted AUROC gap; the cost of
                             class-conditional erasure; the fall in reference AUROC when probes are
                             trained and tested on artefact-balanced instead of same-profile
                             subsamples; the fall when the probes of the main analysis are tested on
                             balanced instead of same-profile subsamples (no refitting); and the
                             AUROC lost when the score's linear association with the labels is
                             removed after the fact, within class and marginally
  refit_external.csv         external AUROC and its change after erasure with 95% intervals from
                             subsampling (python 17_estimates_and_refit.py --refit <key>; see
                             refit_subsampling)
  decodability_by_source.csv held-out artefact decodability within each development source
  cross_cohort_duplicates.csv  HAM10000 images that meet the near-duplicate criterion of
                             00e_link_near_duplicates.py (both encoders above their thresholds) with
                             a development image, both cohorts embedded from ISIC Archive thumbnails;
                             with the similarity under each encoder alone for reference
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd

import common as C

PARTS = C.TABLES / "_parts"
N_REFIT = 200
THRESHOLDS = {"dinov2": 0.92, "panderm": 0.84}          # as in 00e_link_near_duplicates.py


def balanced_module():
    spec = importlib.util.spec_from_file_location("balanced", C.ROOT / "code" / "06_balanced.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summ(point, boot):
    s = C.summarise(point, np.asarray(boot))
    return s["est"], s["lo"], s["hi"]


def put(row, name, triple):
    row[name], row[name + "_lo"], row[name + "_hi"] = triple


def estimates(key, name, isic, W):
    y, Z, g = isic.yd, isic.Zd.astype(int), isic.groups_diag
    d = dict(np.load(C.SCORES / f"{key}_core.npz"))
    profile = np.array(["".join(map(str, r)) for r in Z])
    row = dict(model=name)
    pB, bB = C.wauc(y, d["B"]), C.wauc(y, d["B"], W)
    for a in "CE":
        put(row, f"cost_{a}", summ(pB - C.wauc(y, d[a]), bB - C.wauc(y, d[a], W)))
    pa, _ = C.waauc(y, d["B"], profile)
    ba, _ = C.waauc(y, d["B"], profile, W)
    put(row, "adjusted_gap", summ(pB - pa, bB - ba))

    # probes of the main analysis tested on balanced and same-profile subsamples (ten repetitions)
    bm = balanced_module()
    falls, costs_sp, costs_bal, b_bal, b_sp = [], [], [], [], []
    fp, cp, cb = [], [], []
    ep, eb, costs_sp_e, costs_bal_e = [], [], [], []
    for rep in range(bm.N_REPEATS):
        rs = np.random.RandomState(1000 + rep)
        ib = bm.balanced_indices(y, profile, rs)
        bm.random_indices(y, int(y[ib].sum()), int((1 - y[ib]).sum()), rs)             # keeps the random stream aligned
        support = np.isin(profile, np.unique(profile[ib]))
        isup = bm.random_indices(y, int(y[ib].sum()), int((1 - y[ib]).sum()), rs, eligible=support)
        auc = {}
        for tag, idx in (("bal", ib), ("sp", isup)):
            for a in "BCE":
                auc[(tag, a)] = (C.wauc(y[idx], d[a][idx]), C.wauc(y[idx], d[a][idx], W[:, idx]))
        ep.append(auc[("sp", "B")][0] - auc[("sp", "E")][0])
        costs_sp_e.append(auc[("sp", "B")][1] - auc[("sp", "E")][1])
        eb.append(auc[("bal", "B")][0] - auc[("bal", "E")][0])
        costs_bal_e.append(auc[("bal", "B")][1] - auc[("bal", "E")][1])
        fp.append(auc[("sp", "B")][0] - auc[("bal", "B")][0])
        falls.append(auc[("sp", "B")][1] - auc[("bal", "B")][1])
        cp.append(auc[("sp", "B")][0] - auc[("sp", "C")][0])
        costs_sp.append(auc[("sp", "B")][1] - auc[("sp", "C")][1])
        cb.append(auc[("bal", "B")][0] - auc[("bal", "C")][0])
        costs_bal.append(auc[("bal", "B")][1] - auc[("bal", "C")][1])
    put(row, "fall_balanced_test", summ(np.mean(fp), np.mean(falls, axis=0)))
    put(row, "cost_C_same_profile_test", summ(np.mean(cp), np.mean(costs_sp, axis=0)))
    put(row, "cost_C_balanced_test", summ(np.mean(cb), np.mean(costs_bal, axis=0)))
    put(row, "cost_E_same_profile_test", summ(np.mean(ep), np.mean(costs_sp_e, axis=0)))
    put(row, "cost_E_balanced_test", summ(np.mean(eb), np.mean(costs_bal_e, axis=0)))
    # like for like: cost of marginal erasure on the same-profile subsamples against the fall from
    # same-profile to balanced subsamples, paired within repetitions and resamples
    put(row, "excess_cost_over_fall", summ(np.mean(cp) - np.mean(fp), np.mean(costs_sp, axis=0) - np.mean(falls, axis=0)))
    row["fall_over_cost"] = float(np.mean(fp) / np.mean(cp))

    # probes trained and tested on the subsamples (06_balanced.py)
    bal = pd.read_csv(C.SCORES / f"{key}_balanced.csv")
    mb = bal[bal.design == "balanced"]["auc_B"].values
    ms = bal[bal.design == "random_support"]["auc_B"].values
    row["fall_balanced_train_test"] = float(np.mean(ms - mb))
    row["fall_balanced_train_test_min"], row["fall_balanced_train_test_max"] = float((ms - mb).min()), float((ms - mb).max())
    rs_ = bal[bal.design == "random_support"]
    row["cost_C_same_profile_train_test"] = float((rs_["auc_B"] - rs_["auc_C"]).mean())

    # the reference score with its linear association with the labels removed after the fact
    dec = pd.read_csv(C.TABLES / "score_decorrelation.csv").set_index("model").loc[name]
    for tag in ("conditional", "marginal"):
        row[f"decorrelation_{tag}"] = -float(dec[f"d_{tag}"])
        row[f"decorrelation_{tag}_lo"] = -float(dec[f"d_{tag}_hi"])
        row[f"decorrelation_{tag}_hi"] = -float(dec[f"d_{tag}_lo"])
    return row


def refit(key, name, isic, ham, ph2):
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    thumb = C.embedding_file(key, "ham_thumb")
    Xh = np.load(thumb).astype(np.float64)[ham.keep]
    yh = ham.y_mel[ham.keep]
    src = ham.source[ham.keep]
    histo = ham.histopathology[ham.keep]
    Xp, yp = C.load_embeddings(key, "ph2"), ph2.y
    subsets = {"HAM10000": np.ones(len(yh), bool), "HAM10000 outside MoleMax": src != "vidir_molemax",
               "HAM10000 histopathology": histo}
    ug, inv = np.unique(g, return_inverse=True)
    rs = np.random.RandomState(C.SEED + 7)
    rec = {(s, m): [] for s in list(subsets) + ["PH2"] for m in ("B", "dC", "dE", "dPerm")}

    def scores(idx):
        pca = C.fit_pca(X[idx])
        P = pca.transform(X[idx])
        out = {}
        Ph, Pp = pca.transform(Xh), pca.transform(Xp)
        sc, clf = C.fit_lr(P, y[idx])
        out["B"] = (C.predict(sc, clf, Ph), C.predict(sc, clf, Pp))
        for a, er in (("C", C.fit_leace(P, Z[idx])), ("E", C.fit_leace_within_class(P, Z[idx], y[idx])),
                      ("Perm", C.fit_leace(P, Z[idx][rs.permutation(len(idx))]))):
            sc, clf = C.fit_lr(C.erase(er, P), y[idx])
            out[a] = (C.predict(sc, clf, C.erase(er, Ph)), C.predict(sc, clf, C.erase(er, Pp)))
        return out

    point = scores(np.arange(len(y)))
    for b in range(N_REFIT):
        drawn = rs.choice(len(ug), size=len(ug), replace=True)
        counts = np.bincount(drawn, minlength=len(ug))[inv]
        idx = np.repeat(np.arange(len(y)), counts)
        sc_ = scores(idx)
        wh = np.bincount(rs.choice(len(yh), len(yh), replace=True), minlength=len(yh))[None, :].astype(np.int16)
        wp = np.bincount(rs.choice(len(yp), len(yp), replace=True), minlength=len(yp))[None, :].astype(np.int16)
        for sname, m in subsets.items():
            auc = {a: C.wauc(yh[m], sc_[a][0][m], wh[:, m])[0] for a in sc_}
            rec[(sname, "B")].append(auc["B"])
            for a in ("C", "E", "Perm"):
                rec[(sname, "d" + a)].append(auc[a] - auc["B"])
        auc = {a: C.wauc(yp, sc_[a][1], wp)[0] for a in sc_}
        rec[("PH2", "B")].append(auc["B"])
        for a in ("C", "E", "Perm"):
            rec[("PH2", "d" + a)].append(auc[a] - auc["B"])
    rows = []
    for sname in list(subsets) + ["PH2"]:
        if sname == "PH2":
            yy, m_, k_ = yp, np.ones(len(yp), bool), 1
        else:
            yy, m_, k_ = yh, subsets[sname], 0
        pt = {a: C.wauc(yy[m_], point[a][k_][m_]) for a in point}
        r = dict(model=name, cohort=sname, n=int(m_.sum()), n_melanoma=int(yy[m_].sum()), replicates=N_REFIT)
        for metric, val in (("B", pt["B"]), ("dC", pt["C"] - pt["B"]), ("dE", pt["E"] - pt["B"]), ("dPerm", pt["Perm"] - pt["B"])):
            v = np.array(rec[(sname, metric)])
            sd = v.std(ddof=1)
            r[metric], r[metric + "_lo"], r[metric + "_hi"] = val, val - 1.96 * sd, val + 1.96 * sd
            r[metric + "_sd"], r[metric + "_bias"] = sd, v.mean() - val
            r[metric + "_plo"], r[metric + "_phi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
        rows.append(r)
    return rows


def cross_cohort_links():
    """Joint criterion of 00e_link_near_duplicates.py, thumbnails of both cohorts."""
    isic, ham = C.load_isic(), C.load_ham()
    unit = {}
    for key in ("dinov2", "panderm"):
        X, Xh = C.load_embeddings(key, "isic"), C.load_embeddings(key, "ham_thumb")
        mu = X.mean(axis=0)
        A, B = X - mu, Xh - mu
        unit[key] = (A / np.linalg.norm(A, axis=1, keepdims=True), B / np.linalg.norm(B, axis=1, keepdims=True))
    (Ad, Bd), (Ap, Bp) = unit["dinov2"], unit["panderm"]
    best = {"dinov2": np.empty(len(Bd)), "panderm": np.empty(len(Bd))}
    pairs = []
    for lo in range(0, len(Bd), 500):
        Sd, Sp = Bd[lo:lo + 500] @ Ad.T, Bp[lo:lo + 500] @ Ap.T
        best["dinov2"][lo:lo + 500], best["panderm"][lo:lo + 500] = Sd.max(axis=1), Sp.max(axis=1)
        for i, j in zip(*np.nonzero((Sd >= THRESHOLDS["dinov2"]) & (Sp >= THRESHOLDS["panderm"]))):
            pairs.append((lo + i, j, Sd[i, j], Sp[i, j]))
    rows = [dict(encoder=k, threshold=THRESHOLDS[k], n_external=len(Bd), n_images_at_threshold=int((best[k] >= THRESHOLDS[k]).sum()),
                 max_similarity=float(best[k].max()), p99_similarity=float(np.percentile(best[k], 99))) for k in ("dinov2", "panderm")]
    rows.append(dict(encoder="both (criterion)", threshold=np.nan, n_external=len(Bd),
                     n_images_at_threshold=len({p[0] for p in pairs}), max_similarity=np.nan, p99_similarity=np.nan))
    pd.DataFrame(rows).to_csv(C.TABLES / "cross_cohort_duplicates.csv", index=False)
    if pairs:
        ids_h, ids_d = ham.meta["image_id"].values, isic.meta["image"].values
        pd.DataFrame([dict(ham_image=ids_h[i], development_image=ids_d[j], similarity_dinov2=a, similarity_panderm=b) for i, j, a, b in pairs]) \
            .to_csv(C.TABLES / "cross_cohort_links.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def duplicates(key, name, isic, ham):
    if key not in THRESHOLDS:
        return []
    X = C.load_embeddings(key, "isic")
    Xh = C.load_embeddings(key, "ham_thumb")
    mu = X.mean(axis=0)
    A = X - mu
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    Bm = Xh - mu
    Bm /= np.linalg.norm(Bm, axis=1, keepdims=True)
    best = np.full(len(Bm), -1.0)
    for lo in range(0, len(Bm), 1000):
        best[lo:lo + 1000] = (Bm[lo:lo + 1000] @ A.T).max(axis=1)
    return [dict(model=name, threshold=THRESHOLDS[key], n_external=len(Bm), n_pairs_at_threshold=int((best >= THRESHOLDS[key]).sum()),
                 max_similarity=float(best.max()), p99_similarity=float(np.percentile(best, 99)))]


def decodability_by_source(key, name, isic, W):
    """Held-out artefact decodability (main-analysis probes) within each development source."""
    d = dict(np.load(C.SCORES / f"{key}_core.npz"))
    Z = isic.Zd.astype(int)
    source = isic.meta_d["source"].values
    rows = []
    for j, art in enumerate(C.ARTIFACTS):
        for sname, m in (("all", np.ones(len(Z), bool)), ("Barcelona", source == "BCN"), ("earlier challenges", source != "BCN")):
            z = Z[m, j]
            if z.sum() < 20 or (1 - z).sum() < 20:
                continue
            r = dict(model=name, artefact=art, source=sname, n=int(m.sum()), n_positive=int(z.sum()))
            put(r, "auc_pre", summ(C.wauc(z, d["dec_pre"][j, m]), C.wauc(z, d["dec_pre"][j, m], W[:, m])))
            rows.append(r)
    return rows


N_SUB = 50


def refit_subsampling(key, name, isic, ham, ph2):
    """Intervals for the transferred probes by subsampling (Politis and Romano): in each of N_SUB
    replicates half of the development lesion clusters are drawn without replacement and every step
    (principal components, erasure, probe) is refitted, and half of the external lesions are drawn
    without replacement for evaluation.  The spread of the replicate estimates around their mean is
    rescaled by sqrt(1/2) to the full sample; intervals are estimate +/- 1.96 rescaled standard
    deviations, on the logit scale for the AUROC and on the raw scale for differences.  The
    permuted-label control is LEACE fitted to labels permuted across images, one permutation per
    replicate and the mean of five for the estimate."""
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z, g = isic.yd, isic.Zd, isic.groups_diag
    Xh = np.load(C.embedding_file(key, "ham_thumb")).astype(np.float64)[ham.keep]
    yh = ham.y_mel[ham.keep]
    src = ham.source[ham.keep]
    histo = ham.histopathology[ham.keep]
    lesh = np.unique(ham.meta["lesion_id"].values[ham.keep], return_inverse=True)[1]
    Xp, yp = C.load_embeddings(key, "ph2"), ph2.y
    subsets = {"HAM10000": np.ones(len(yh), bool), "HAM10000 outside MoleMax": src != "vidir_molemax",
               "HAM10000 histopathology": histo}
    ug, inv = np.unique(g, return_inverse=True)
    rs = np.random.RandomState(C.SEED + 11)

    def scores(idx, n_perm=1):
        pca = C.fit_pca(X[idx])
        P = pca.transform(X[idx])
        Ph, Pp = pca.transform(Xh), pca.transform(Xp)
        sc, clf = C.fit_lr(P, y[idx])
        out = {"B": (C.predict(sc, clf, Ph), C.predict(sc, clf, Pp))}
        for a, er in (("C", C.fit_leace(P, Z[idx])), ("E", C.fit_leace_within_class(P, Z[idx], y[idx]))):
            sc, clf = C.fit_lr(C.erase(er, P), y[idx])
            out[a] = (C.predict(sc, clf, C.erase(er, Ph)), C.predict(sc, clf, C.erase(er, Pp)))
        perm = []
        for _ in range(n_perm):
            er = C.fit_leace(P, Z[idx][rs.permutation(len(idx))])
            sc, clf = C.fit_lr(C.erase(er, P), y[idx])
            perm.append((C.predict(sc, clf, C.erase(er, Ph)), C.predict(sc, clf, C.erase(er, Pp))))
        out["Perm"] = perm
        return out

    def aucs(sc_, sel_h, sel_p):
        res = {}
        for sname, m in list(subsets.items()) + [("PH2", None)]:
            if sname == "PH2":
                yy, k_, mm = yp, 1, sel_p
            else:
                yy, k_, mm = yh, 0, m & sel_h
            a = {k: C.wauc(yy[mm], sc_[k][k_][mm]) for k in ("B", "C", "E")}
            a["Perm"] = float(np.mean([C.wauc(yy[mm], q[k_][mm]) for q in sc_["Perm"]]))
            res[sname] = dict(B=a["B"], dC=a["C"] - a["B"], dE=a["E"] - a["B"], dPerm=a["Perm"] - a["B"])
        return res

    point = aucs(scores(np.arange(len(y)), n_perm=5), np.ones(len(yh), bool), np.ones(len(yp), bool))
    rec = {k: {m: [] for m in ("B", "dC", "dE", "dPerm")} for k in point}
    uh = np.unique(lesh)
    for b in range(N_SUB):
        keep = np.isin(inv, rs.choice(len(ug), len(ug) // 2, replace=False))
        sc_ = scores(np.flatnonzero(keep))
        sel_h = np.isin(lesh, rs.choice(uh, len(uh) // 2, replace=False))
        sel_p = np.zeros(len(yp), bool)
        sel_p[rs.choice(len(yp), len(yp) // 2, replace=False)] = True
        for k, v in aucs(sc_, sel_h, sel_p).items():
            for m, x in v.items():
                rec[k][m].append(x)
    rows = []
    for sname, v in point.items():
        if sname == "PH2":
            n_, nm = len(yp), int(yp.sum())
        else:
            n_, nm = int(subsets[sname].sum()), int(yh[subsets[sname]].sum())
        r = dict(model=name, cohort=sname, n=n_, n_melanoma=nm, replicates=N_SUB)
        for metric, val in v.items():
            reps = np.array(rec[sname][metric])
            if metric == "B":
                lv, lr = np.log(val / (1 - val)), np.log(reps / (1 - reps))
                sd = np.sqrt(0.5) * lr.std(ddof=1)
                lo, hi = (1 / (1 + np.exp(-(lv + z * sd))) for z in (-1.96, 1.96))
            else:
                sd = np.sqrt(0.5) * reps.std(ddof=1)
                lo, hi = val - 1.96 * sd, val + 1.96 * sd
            r[metric], r[metric + "_lo"], r[metric + "_hi"], r[metric + "_sd"] = val, lo, hi, sd
        rows.append(r)
    return rows


def main_refit(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(refit_subsampling(key, name, isic, ham, ph2)).to_csv(PARTS / f"refit17_{key}.csv", index=False)
    print(f"[{key}] subsampling refit done in {time.time() - t0:.0f}s", flush=True)


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    W = C.cluster_weights(isic.groups_diag)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([estimates(key, name, isic, W)]).to_csv(PARTS / f"est17_{key}.csv", index=False)
    pd.DataFrame(decodability_by_source(key, name, isic, W)).to_csv(PARTS / f"decsrc17_{key}.csv", index=False)
    print(f"[{key}] estimates ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(refit(key, name, isic, ham, ph2)).to_csv(PARTS / f"refit17_{key}.csv", index=False)
    print(f"[{key}] refit bootstrap done in {time.time() - t0:.0f}s", flush=True)


def merge():
    order = list(C.MODELS)
    for stem, out in (("est17_", "association_estimates.csv"), ("refit17_", "refit_external.csv"),
                      ("decsrc17_", "decodability_by_source.csv")):
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(f"{stem}*.csv")) if p.stat().st_size > 1]
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df["_o"] = df["model"].map(order.index)
            df.sort_values(["_o"], kind="stable").drop(columns="_o").to_csv(C.TABLES / out, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    elif sys.argv[1] == "--links":
        cross_cohort_links()
    elif sys.argv[1] == "--refit":
        main_refit(sys.argv[2])
    else:
        main(sys.argv[1])
