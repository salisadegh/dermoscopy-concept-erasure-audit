"""Stage 2b. External analyses that use the DermArtifactDB labels of HAM10000, one encoder per call.

    python 13_external_artefacts.py <embedding-key>
    python 13_external_artefacts.py --merge

DermArtifactDB labels most HAM10000 images, because HAM10000 is part of the ISIC 2019 training set.
Every artefact-dependent analysis of the development cohort is repeated here with transforms and
probes fitted on the whole development cohort.  Two versions of the HAM10000 embeddings are used:
  thumbnail  the ISIC Archive 256-pixel thumbnails of the HAM10000 images, which share the
             preprocessing path of the development images (primary analysis)
  full       the images as distributed by the HAM10000 authors (600 x 450 pixels; secondary)

Outputs (results/tables/):
  external_auroc.csv            AUROC of every arm and its change, overall and in subsets
                                (labelled, outside the MoleMax series, histopathology-verified)
  external_adjusted.csv         AUROC adjusted for artefact profile, source, and both
  external_operating.csv        sensitivity and specificity with and without each artefact at a
                                threshold fixed in development, at the external 90%-specificity
                                threshold, and at 90% specificity within each subgroup
  external_decodability.csv     artefact probes in HAM10000 before and after erasure, both
                                transferred from development and refitted within HAM10000
  external_dependence.csv       regression of the standardised score on diagnosis and artefacts
  external_permuted_control.csv change in AUROC after LEACE fitted to permuted artefact labels
                                (100 draws; HAM10000 thumbnails and PH2)
Confidence intervals: image bootstrap (HAM10000 and PH2 hold one image per lesion), 2,000
resamples shared by all statistics on the same subset.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import common as C

ART = C.ARTIFACTS
ARMS = ("B", "C", "E", "D")
ERASED = ("C", "E", "D")
PARTS = C.TABLES / "_parts"
N_PERMUTED = 100
MIN_GROUP = 20
TABLES = ("auroc", "adjusted", "operating", "decodability", "dependence", "permuted_control")


def stat(row, name, point, boot, p=False):
    s = C.summarise(point, boot)
    row[name], row[name + "_lo"], row[name + "_hi"] = s["est"], s["lo"], s["hi"]
    if p:
        row[name + "_se"], row[name + "_p"] = s["se"], s["p"]


def profiles(Z):
    return np.array(["".join(map(str, r)) for r in Z.astype(int)])


def cv_probe(P, z, seed=C.SEED):
    """Out-of-fold scores of an artefact probe refitted within the external cohort."""
    out = np.zeros(len(z))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(P, z):
        sc, clf = C.fit_lr(P[tr], z[tr])
        out[te] = C.predict(sc, clf, P[te])
    return out


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic, ham, ph2 = C.load_isic(), C.load_ham(), C.load_ph2()
    X = C.load_embeddings(key, "isic")[isic.diag]
    y, Z = isic.yd, isic.Zd
    d = dict(np.load(C.SCORES / f"{key}_core.npz"))
    thr_dev = {a: C.w_operating_points(y, d[a])[2] for a in ("B", "C", "E")}    # 90% specificity, out of fold

    pca = C.fit_pca(X)
    P = pca.transform(X)
    er = C.fit_leace(P, Z)
    ec = C.fit_leace_within_class(P, Z, y)
    Pc, Pe = C.erase(er, P), C.erase(ec, P)
    models = {}
    for a, Pa in (("B", P), ("C", Pc), ("E", Pe)):
        models[a] = C.fit_lr(Pa, y)
    Pd_list = C.random_subspace_removal(P, [], len(ART), C.SEED)
    models["D"] = C.fit_lr(Pd_list[0], y)
    art_models = {}
    for j, art in enumerate(ART):
        art_models[(art, "pre")] = C.fit_lr(P, Z[:, j].astype(int))
        art_models[(art, "post")] = C.fit_lr(Pc, Z[:, j].astype(int))
        art_models[(art, "post_cond")] = C.fit_lr(Pe, Z[:, j].astype(int))

    Pp = pca.transform(C.load_embeddings(key, "ph2"))
    out = {t: [] for t in TABLES}
    keep, lab = ham.keep, ham.has_labels
    variants = {"thumbnail": C.embedding_file(key, "ham_thumb"), "full": C.embedding_file(key, "ham")}
    for variant, path in variants.items():
        if not path.exists():
            print(f"[{key}] no {variant} embeddings; skipped", flush=True)
            continue
        Ph = pca.transform(np.load(path).astype(np.float64))
        Phe = {"B": Ph, "C": C.erase(er, Ph), "E": C.erase(ec, Ph)}
        Phe["D"] = C.random_subspace_removal(P, [Ph], len(ART), C.SEED)[1]
        s_all = {a: C.predict(*models[a], Phe[a]) for a in ARMS}
        if variant == "full":                                         # identical to the saved external scores
            for a in "BCE":
                assert np.allclose(s_all[a], d[f"ham_{a}"], atol=1e-6), (key, a)
        base = dict(model=name, variant=variant)

        # ------------------------------------------------------------ AUROC overall and in subsets
        src = ham.source
        subsets = [("all", keep), ("labelled", keep & lab), ("outside_molemax", keep & (src != "vidir_molemax")),
                   ("histopathology", keep & ham.histopathology),
                   ("labelled_outside_molemax", keep & lab & (src != "vidir_molemax"))]
        for sname in ("rosendahl", "vidir_modern", "vienna_dias", "vidir_molemax"):
            subsets.append((f"source_{sname}", keep & (src == sname)))
        for sname, m in subsets:
            yy = ham.y_mel[m]
            if yy.sum() < 10:
                continue
            Wb = C.iid_weights(int(m.sum()))
            pt = {a: C.wauc(yy, s_all[a][m]) for a in ARMS}
            bt = {a: C.wauc(yy, s_all[a][m], Wb) for a in ARMS}
            r = dict(base, subset=sname, n=int(m.sum()), n_melanoma=int(yy.sum()))
            for a in ARMS:
                stat(r, f"auc_{a}", pt[a], bt[a])
            for a in ERASED:
                stat(r, f"d_{a}B", pt[a] - pt["B"], bt[a] - bt["B"], p=True)
            stat(r, "d_EC", pt["E"] - pt["C"], bt["E"] - bt["C"], p=True)
            out["auroc"].append(r)

        # ------------------------------------------------------------ labelled subset
        m = keep & lab
        yl, Zl = ham.y_mel[m], ham.Z[m]
        sl = {a: s_all[a][m] for a in ARMS}
        Wl = C.iid_weights(int(m.sum()))
        prof = profiles(Zl)
        source_l = src[m]
        strata = {"profile": prof, "source": source_l, "source_profile": np.array([f"{a}|{b}" for a, b in zip(source_l, prof)])}
        adj_p, adj_b = {}, {}
        for a in ("B", "C", "E"):
            r = dict(base, arm=a, n=int(m.sum()), n_melanoma=int(yl.sum()))
            pa_, ba_ = C.wauc(yl, sl[a]), C.wauc(yl, sl[a], Wl)
            stat(r, "auc", pa_, ba_)
            for tag, st in strata.items():
                pp_, share = C.waauc(yl, sl[a], st)
                bp_, _ = C.waauc(yl, sl[a], st, Wl)
                stat(r, f"aauc_{tag}", pp_, bp_)
                stat(r, f"gap_{tag}", pa_ - pp_, ba_ - bp_, p=True)
                r[f"cases_in_shared_strata_{tag}"] = share
                adj_p[(a, tag)], adj_b[(a, tag)] = pp_, bp_
                if a != "B":
                    stat(r, f"d_aauc_{tag}_vs_B", pp_ - adj_p[("B", tag)], bp_ - adj_b[("B", tag)], p=True)
            out["adjusted"].append(r)

        # ------------------------------------------------------------ operating points with and without each artefact
        out["operating"] += C.operating_rows(base, yl, Zl, sl, Wl, thr_dev, min_group=MIN_GROUP)

        # ------------------------------------------------------------ dependence of the score on the artefacts
        cols = [j for j in range(len(ART)) if Zl[:, j].sum() >= MIN_GROUP]     # artefacts present in HAM10000
        X_cond = np.column_stack([np.ones(len(yl)), yl, Zl[:, cols]]).astype(float)
        ones = np.ones((1, len(yl)), dtype=np.int16)
        for a in ("B", "C", "E"):
            t = C.logit(sl[a])
            t = (t - t.mean()) / t.std()
            cp, cb = C.w_ols(X_cond, t, ones)[0], C.w_ols(X_cond, t, Wl)
            r = dict(base, arm=a)
            for i, j in enumerate(cols):
                stat(r, f"coef_{ART[j]}", cp[2 + i], cb[:, 2 + i], p=True)
            out["dependence"].append(r)

        # ------------------------------------------------------------ artefact decodability in HAM10000
        Phl = {a: Phe[a][m] for a in ("B", "C", "E")}
        for j, art in enumerate(ART):
            z = Zl[:, j].astype(int)
            if z.sum() < MIN_GROUP or (1 - z).sum() < MIN_GROUP:
                continue
            r = dict(base, artefact=art, n=len(z), n_positive=int(z.sum()))
            for tag, arm in (("pre", "B"), ("post", "C"), ("post_cond", "E")):
                transfer = C.predict(*art_models[(art, tag)], Phl[arm])
                refit = cv_probe(Phl[arm], z)
                stat(r, f"auc_transfer_{tag}", C.wauc(z, transfer), C.wauc(z, transfer, Wl))
                stat(r, f"auc_refit_{tag}", C.wauc(z, refit), C.wauc(z, refit, Wl))
                pw, _ = C.waauc(z, refit, yl)
                bw, _ = C.waauc(z, refit, yl, Wl)
                stat(r, f"auc_refit_{tag}_within_class", pw, bw)
            out["decodability"].append(r)

        # ------------------------------------------------------------ LEACE fitted to permuted labels (whitened random control)
        if variant == "thumbnail":
            yk = ham.y_mel[keep]
            ref_h, ref_p = C.wauc(yk, s_all["B"][keep]), C.wauc(ph2.y, C.predict(*models["B"], Pp))
            rs = np.random.RandomState(C.SEED)
            for draw in range(N_PERMUTED):
                Zperm = Z[rs.permutation(len(Z))]
                ep = C.fit_leace(P, Zperm)
                sc, clf = C.fit_lr(C.erase(ep, P), y)
                out["permuted_control"].append(dict(
                    model=name, draw=draw,
                    d_ham_thumbnail=C.wauc(yk, C.predict(sc, clf, C.erase(ep, Ph[keep]))) - ref_h,
                    d_ph2=C.wauc(ph2.y, C.predict(sc, clf, C.erase(ep, Pp))) - ref_p,
                ))
        print(f"[{key}] {variant} done ({time.time() - t0:.0f}s)", flush=True)

    PARTS.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        pd.DataFrame(out[t]).to_csv(PARTS / f"ext13_{t}_{key}.csv", index=False)
    print(f"[{key}] external artefact analyses done in {time.time() - t0:.0f}s", flush=True)


def merge():
    order = list(C.MODELS)
    for t in TABLES:
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(f"ext13_{t}_*.csv")) if p.stat().st_size > 1]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        if "regime" in df:                                   # names used by an earlier version of this script
            df["regime"] = df["regime"].replace({"development_threshold": "fixed_threshold",
                                                 "external_threshold": "pooled_threshold"})
        df["_o"] = df["model"].map(order.index)
        df = df.sort_values(["_o"] + [c for c in ("variant", "subset", "arm", "artefact", "regime", "draw") if c in df]).drop(columns="_o")
        df.to_csv(C.TABLES / f"external_{t}.csv", index=False)
        print("wrote", f"external_{t}.csv", len(df))


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    else:
        main(sys.argv[1])
