"""Stage 1n. Further semi-synthetic scenarios: reader-informed label errors, a sweep of lesion
dependence, occurrence driven by recorded attributes, paired decision changes and thresholds
matched within groups.

    python 28_revision_benchmark.py <embedding-key>
    python 28_revision_benchmark.py <embedding-key> --reader256 [r1_256 r2_256 r2_1024]
    python 28_revision_benchmark.py --merge

Uses the protocol, label generator and random streams of 20_semisynthetic.py (same folds,
principal components, probes and seeds), so that the draws of the exact-label scenarios are the
draws reported there.

Scenarios
  label_only, encoded_k3   (difference in prevalence D = -0.186) re-run with every draw kept: 20
                           draws of the label-only artefact (the ten of 20_semisynthetic.py and
                           ten more) and the ten draws of the encoded artefact, for Monte Carlo
                           standard errors of means and of paired differences.
  encoded_k3 at D = 0, -0.10, -0.30
                           the reference probe only, for paired decision changes.
  reader_*                 occurrence and label errors set to the blinded reading: true prevalence
                           of the artefact 0.818 in melanoma and 0.905 in benign images, false
                           negatives 47.9% and 32.4% of images with the artefact, no false
                           positives (none was found); variants with false positives in 5% and 10%
                           of images without the artefact, and with the prevalences and error
                           rates obtained when unsure readings are counted as absent or present.
                           Errors are placed at random within each class and true status, or
                           with weights exp(t z) (t = +0.5 for false negatives, -0.5 for false
                           positives; z the external HAM10000-probe score).  True occurrence is
                           independent of the lesion within class.  Label-only and encoded (k = 3).
  reader_r1_256_*, reader_r2_256_*, reader_r2_1024_*
                           as reader_*, with the prevalence of visible hair and the label errors
                           (false negatives and false positives, by diagnosis) implied by the
                           first and by the second reader's reading of the same 100 images at 256
                           pixels, the resolution of the model input, and by the second reader's
                           reading of them at up to 1,024 pixels (reader256_params).
  lesionsweep_<s>          occurrence following the lesion within class (as lesion_* in
                           20_semisynthetic.py) with within-class shifts s of 0, 0.05, 0.10, 0.15,
                           0.20 and 0.30 standard deviations of the reference score; label-only.
  attributes_x<m>          occurrence driven by recorded attributes and no model score:
                           p = expit(c_y + m eta), eta the within-class centred linear predictor of
                           a logistic model of the real hair label on age group, anatomical site
                           and sub-collection, c_y keeping the class prevalences of D = -0.186;
                           m = 1 and 2.  Label-only and encoded (k = 3).

Readouts per draw: AUROC reliance and erasure costs as in 20_semisynthetic.py; the difference in
sensitivity between melanoma images with and without the artefact (and in specificity between
benign images) at one threshold giving 90% specificity (pooled) and at 90%-specificity thresholds
chosen separately in each group (matched), computed on the pooled out-of-fold scores and within
each held-out fold (mean over folds), grouped by the true and by the observed label; for encoded
artefacts, with the probe and the pooled threshold held fixed, the number of exposed melanoma (and
benign) images whose decision changed in each direction when the vector was removed, the net
change in sensitivity among exposed melanoma images, the residual difference between groups, the
overall change in sensitivity and the specificity reached at the fixed threshold, and the change in
logit and in probability of exposed images (constant within a fold, reported per fold).
Also written: the within-class correlation of the external score with the out-of-fold reference
score.  The original label-error, lesion-dependent and sub-collection scenarios of
20_semisynthetic.py are also re-run with the same draws for thresholds matched within groups and
grouping by the observed label (rev28x_<key>.csv; alone with --extra).  Writes
results/tables/_parts/rev28_<key>.csv (summary over draws), rev28draws_<key>.csv (every draw) and
rev28corr_<key>.csv; --merge writes revision_benchmark.csv, revision_benchmark_draws.csv,
revision_assignment_correlation.csv and revision_benchmark_original_scenarios.csv.
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

import common as C

_spec = importlib.util.spec_from_file_location("s20", __file__.replace("28_revision_benchmark.py", "20_semisynthetic.py"))
S20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S20)

PARTS = C.TABLES / "_parts"
ARMS = ("C", "E", "F")
FITTERS = dict(C=lambda P, s, yy: C.fit_leace(P, s), E=C.fit_leace_within_class, F=C.fit_tc_leace)
READER = {   # unsure readings excluded / counted as absent / counted as present (blinded_hair_reading.csv)
    "drop": dict(prev={1: 0.8180, 0: 0.9051}, fn={1: 1 - 0.5209, 0: 1 - 0.6759}),
    "no": dict(prev={1: 0.7475, 0: 0.8758}, fn={1: 1 - 0.5701, 0: 1 - 0.6986}),
    "yes": dict(prev={1: 0.8508, 0: 0.9146}, fn={1: 1 - 0.5008, 0: 1 - 0.6689}),
}
TILT = 0.5
SWEEP = (0.0, -0.05, -0.10, -0.15, -0.20, -0.30)
HAIR_D = -0.186


# ----------------------------------------------------------------------------- fold-level fits
class Fits:
    """Fold-wise principal components, standardisation and reference probe for one embedding
    matrix; erasure arms are fitted on demand."""

    def __init__(self, X, y, folds):
        self.y, self.folds, self.parts = y, folds, []
        self.B = np.zeros(len(y))
        self.fold_id = np.zeros(len(y), dtype=int)
        for k, (tr, te) in enumerate(folds):
            pca = C.fit_pca(X[tr])
            Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
            sc, clf = C.fit_lr(Ptr, y[tr])
            self.B[te] = C.predict(sc, clf, Pte)
            self.fold_id[te] = k
            self.parts.append(dict(tr=tr, te=te, pca=pca, Ptr=Ptr, Pte=Pte, sc=sc, clf=clf))

    def off(self, X_off):
        """Reference scores of modified test embeddings with every fitted step held fixed."""
        out = np.zeros(len(self.y))
        for p in self.parts:
            out[p["te"]] = C.predict(p["sc"], p["clf"], p["pca"].transform(X_off[p["te"]]))
        return out

    def arm(self, name, S):
        S = S[:, None] if S.ndim == 1 else S
        out = np.zeros(len(self.y))
        for p in self.parts:
            tr, te = p["tr"], p["te"]
            er = FITTERS[name](p["Ptr"], S[tr], self.y[tr])
            sc, clf = C.fit_lr(C.erase(er, p["Ptr"]), self.y[tr])
            out[te] = C.predict(sc, clf, C.erase(er, p["Pte"]))
        return out


# ----------------------------------------------------------------------------- clinical readouts
def thr90(y, s):
    return C.w_operating_points(y, s)[2]


def detected(s, t):
    return (s >= t).astype(float)


def gap_readouts(y, s, a, fold_id, tag):
    """Sensitivity (melanoma) and specificity (benign) differences, with minus without a, at the
    pooled and at the matched 90%-specificity thresholds, on pooled scores and within folds."""
    out = {}
    t = thr90(y, s)
    for what, cls in (("sens", 1), ("spec", 0)):
        v = [detected(s[(y == cls) & (a == g)], t).mean() for g in (1, 0)]
        if cls == 0:
            v = [1 - x for x in v]
        out[f"{what}gap_pooled_{tag}"] = v[0] - v[1]
    vals = []
    for g in (1, 0):
        m = a == g
        tg = thr90(y[m], s[m])
        vals.append(detected(s[m & (y == 1)], tg).mean())
    out[f"sensgap_matched_{tag}"] = vals[0] - vals[1]
    pf, mf = [], []
    for k in np.unique(fold_id):
        f = fold_id == k
        yf, sf, af = y[f], s[f], a[f]
        tf = thr90(yf, sf)
        pf.append(detected(sf[(yf == 1) & (af == 1)], tf).mean() - detected(sf[(yf == 1) & (af == 0)], tf).mean())
        vv = []
        for g in (1, 0):
            m = af == g
            vv.append(detected(sf[m & (yf == 1)], thr90(yf[m], sf[m])).mean())
        mf.append(vv[0] - vv[1])
    out[f"sensgap_pooled_infold_{tag}"] = float(np.mean(pf))
    out[f"sensgap_matched_infold_{tag}"] = float(np.mean(mf))
    return out


def paired_changes(y, B, B_off, s, fold_id):
    """Decisions with the probe and the pooled 90%-specificity threshold of B held fixed."""
    t = thr90(y, B)
    dw, do = detected(B, t), detected(B_off, t)
    res = {}
    for name, cls in (("mel", 1), ("ben", 0)):
        m = (y == cls) & (s == 1)
        res[f"n_exposed_{name}"] = int(m.sum())
        res[f"flip_to_detected_{name}"] = int(((dw == 0) & (do == 1) & m).sum())
        res[f"flip_to_missed_{name}"] = int(((dw == 1) & (do == 0) & m).sum())
    me, mu = (y == 1) & (s == 1), (y == 1) & (s == 0)
    res["net_sens_change_exposed"] = do[me].mean() - dw[me].mean()
    res["gap_fixed_with"] = dw[me].mean() - dw[mu].mean()
    res["gap_fixed_removed"] = do[me].mean() - do[mu].mean()
    res["overall_sens_change_fixed"] = do[y == 1].mean() - dw[y == 1].mean()
    res["spec_fixed_with"] = 1 - dw[y == 0].mean()
    res["spec_fixed_removed"] = 1 - do[y == 0].mean()
    res["overall_sens_change_reset"] = C.w_operating_points(y, B_off)[0] - C.w_operating_points(y, B)[0]
    dl = C.logit(B_off) - C.logit(B)
    ex = s == 1
    res["dlogit_exposed_mean"] = float(dl[ex].mean())
    res["dprob_exposed_mean"] = float((B_off - B)[ex].mean())
    res["dprob_exposed_mel_mean"] = float((B_off - B)[me].mean())
    per_fold = [float(np.median(dl[ex & (fold_id == k)])) for k in np.unique(fold_id)]
    res["dlogit_fold_min"], res["dlogit_fold_max"] = min(per_fold), max(per_fold)
    res["dlogit_within_fold_sd"] = float(np.mean([dl[ex & (fold_id == k)].std() for k in np.unique(fold_id)]))
    return res


# ----------------------------------------------------------------------------- label generators
def reader_labels(y, rs, prev):
    p = np.where(y == 1, prev[1], prev[0])
    return (rs.random_sample(len(y)) < p).astype(float)


def reader_errors(s, y, z, rs, fn, fp, tilt):
    obs = s.copy()
    for cls in (0, 1):
        for kind, rate in (("fn", fn[cls]), ("fp", fp[cls] if isinstance(fp, dict) else fp)):
            pool = np.flatnonzero((y == cls) & (s == (1 if kind == "fn" else 0)))
            n_err = int(round(rate * len(pool)))
            if n_err == 0:
                continue
            w = np.exp((TILT if kind == "fn" else -TILT) * z[pool]) if tilt else np.ones(len(pool))
            pick = rs.choice(pool, n_err, replace=False, p=w / w.sum())
            obs[pick] = 1 - obs[pick]
    return obs


def attribute_predictor(isic, y):
    """Within-class centred linear predictor of a logistic model of the real hair label on age
    group, anatomical site and sub-collection (no image information)."""
    meta = isic.meta_d
    age = pd.cut(meta["age_approx"], [-1, 29, 44, 59, 200], labels=["<30", "30-44", "45-59", "60+"]).astype(str)
    site = meta["anatom_site"].fillna("not recorded").astype(str)
    spec = importlib.util.spec_from_file_location("s23", __file__.replace("28_revision_benchmark.py", "23_operating_strata.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sub = pd.Series(mod.subcollections(meta), index=meta.index)
    D = pd.get_dummies(pd.DataFrame(dict(age=age, site=site, sub=sub)), drop_first=True).astype(float).values
    hair = isic.Zd[:, C.ARTIFACTS.index("hair")]
    eta = LogisticRegression(max_iter=5000, C=1e4).fit(D, hair).decision_function(D)
    for cls in (0, 1):
        eta[y == cls] -= eta[y == cls].mean()
    return eta


# ----------------------------------------------------------------------------- main
def summarise_draws(rows, keys):
    df = pd.DataFrame(rows)
    out = []
    for key_vals, g in df.groupby(keys, dropna=False, sort=False):
        r = dict(zip(keys, key_vals if isinstance(key_vals, tuple) else (key_vals,)))
        r["n_draws"] = len(g)
        for c in g.columns:
            if c in keys or c == "draw" or not pd.api.types.is_numeric_dtype(g[c]):
                continue
            v = g[c].dropna().values
            if len(v) == 0:
                continue
            r[c] = float(v.mean())
            r[c + "_min"], r[c + "_max"] = float(v.min()), float(v.max())
            r[c + "_mcse"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    full = C.fit_pca(X, 128)
    enc = 100000 * list(C.MODELS.values()).index(key)
    base = Fits(X, y, folds)
    zref = C.logit(base.B)
    zref = (zref - zref.mean()) / zref.std()
    zext = S20.external_score(key, X)
    auc0 = C.wauc(y, base.B)
    rows = []

    def log(msg):
        print(f"[{key}] {msg} ({time.time() - t0:.0f}s)", flush=True)

    # within-class correlation of the assignment score with the audited score
    corr = []
    for cls, lab in ((1, "melanoma"), (0, "benign")):
        m = y == cls
        corr.append(dict(model=name, diagnosis=lab, pearson=pearsonr(zext[m], zref[m])[0],
                         spearman=spearmanr(zext[m], zref[m])[0], n=int(m.sum())))
    eta = attribute_predictor(isic, y)
    for cls, lab in ((1, "melanoma"), (0, "benign")):
        m = y == cls
        corr.append(dict(model=name, diagnosis=lab + " (attribute predictor)", pearson=pearsonr(eta[m], zref[m])[0],
                         spearman=spearmanr(eta[m], zref[m])[0], n=int(m.sum())))

    def vector(rs, k=3.0):
        u = full.components_.T @ rs.normal(size=full.components_.shape[0])
        u /= np.linalg.norm(u)
        return k * float(np.std(X @ u)) * u

    def record(scenario, delta, draw, s, s_obs, fits, B_off, shift_vec, arms_for=None, extra=None):
        r = dict(model=name, scenario=scenario, delta=delta, draw=draw, auc_ref=auc0,
                 prev_mel=s[y == 1].mean(), prev_ben=s[y == 0].mean(),
                 prev_obs_mel=s_obs[y == 1].mean(), prev_obs_ben=s_obs[y == 0].mean())
        r["auc_B"] = C.wauc(y, fits.B)
        r["reliance"] = r["auc_B"] - C.wauc(y, B_off)
        within = [(y == c).sum() * (zref[(y == c) & (s == 1)].mean() - zref[(y == c) & (s == 0)].mean()) for c in (0, 1)]
        r["within_shift_ref"] = sum(within) / len(y)
        for probe, sc in (("B", fits.B), ("Boff", B_off)):
            r.update(gap_readouts(y, sc, s, fits.fold_id, f"{probe}_true"))
            if s_obs is not s:
                r.update(gap_readouts(y, sc, s_obs, fits.fold_id, f"{probe}_obs"))
        if shift_vec is not None:
            r.update(paired_changes(y, fits.B, B_off, s, fits.fold_id))
        if arms_for is not None:
            for arm in ARMS:
                r[f"cost_{arm}"] = r["auc_B"] - C.wauc(y, arms_for.arm(arm, s_obs))
            if shift_vec is not None:
                for arm in ARMS:
                    r[f"excess_{arm}"] = r[f"cost_{arm}"] - r["reliance"]
        if extra:
            r.update(extra)
        rows.append(r)
        return r

    # 1. exact labels, hair-like association: every draw kept (label-only 20, encoded 10)
    for draw in range(20):
        rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * HAIR_D)))
        s = S20.draw_labels(y, HAIR_D, rs)
        record("label_only", HAIR_D, draw, s, s, base, base.B, None, arms_for=base)
        if draw < 10:
            v = vector(rs)
            Xs = X + np.outer(s, v)
            fs = Fits(Xs, y, folds)
            r = record("encoded_k3", HAIR_D, draw, s, s, fs, fs.off(X), v, arms_for=fs)
            log(f"exact D=-0.186 draw {draw}: reliance {r['reliance']:.4f} C {r['cost_C']:.4f} E {r['cost_E']:.4f}")
    # 2. encoded artefact at other associations: reference probe only (paired decision changes)
    for delta in (0.0, -0.10, -0.30):
        for draw in range(3):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * delta)))
            s = S20.draw_labels(y, delta, rs)
            v = vector(rs)
            fs = Fits(X + np.outer(s, v), y, folds)
            record("encoded_k3", delta, draw, s, s, fs, fs.off(X), v)
        log(f"encoded D={delta:+.2f} done")
    # 3. reader-informed occurrence and label errors
    for variant in ("drop", "no", "yes"):
        par = READER[variant]
        for fp in ((0.0, 0.05, 0.10) if variant == "drop" else (0.0,)):
            main_cfg = variant == "drop" and fp == 0.0
            for draw in range(10 if main_cfg else 3):
                rs = np.random.RandomState(C.SEED + enc + 1000 * draw + 777)
                s = reader_labels(y, rs, par["prev"])
                v = vector(rs)
                fs = Fits(X + np.outer(s, v), y, folds)
                B_off = fs.off(X)
                for tilt in (False, True):
                    rs_e = np.random.RandomState(C.SEED + enc + 1000 * draw + (991 if tilt else 992))
                    s_obs = reader_errors(s, y, zext, rs_e, par["fn"], fp, tilt)
                    tag = f"reader_{variant}_fp{int(round(100 * fp)):02d}_{'score' if tilt else 'random'}"
                    record(tag + "_label_only", np.nan, draw, s, s_obs, base, base.B, None, arms_for=base if main_cfg else None)
                    record(tag + "_k3", np.nan, draw, s, s_obs, fs, B_off, v, arms_for=fs if main_cfg else None)
            log(f"reader {variant} fp={fp:.2f} done")
    # 4. lesion dependence, swept
    for shift in SWEEP:
        zw, slope = S20.calibrate_lesion(y, zref, zext, HAIR_D, shift) if shift != 0 else (None, 0.0)
        for draw in range(5):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * HAIR_D)) + 5)
            s = S20.draw_labels(y, HAIR_D, rs, None if shift == 0 else (zw, slope))
            rr = record(f"lesionsweep_{abs(shift):.2f}", HAIR_D, draw, s, s, base, base.B, None, extra=dict(lesion_slope=slope))
            for arm in ("C", "E"):
                rr[f"cost_{arm}"] = rr["auc_B"] - C.wauc(y, base.arm(arm, s))
        log(f"lesion sweep {shift:.2f} done")
    # 5. occurrence driven by recorded attributes
    p_class = np.where(y == 1, S20.BASE_PREVALENCE + HAIR_D / 2, S20.BASE_PREVALENCE - HAIR_D / 2)
    for mult in (1.0, 2.0):
        p = expit(S20._intercepts(y, p_class, mult * eta, 1.0) + mult * eta)
        for draw in range(10 if mult == 1.0 else 3):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + 4242)
            s = (rs.random_sample(len(y)) < p).astype(float)
            rr = record(f"attributes_x{mult:.0f}_label_only", HAIR_D, draw, s, s, base, base.B, None)
            for arm in ("C", "E"):
                rr[f"cost_{arm}"] = rr["auc_B"] - C.wauc(y, base.arm(arm, s))
            v = vector(rs)
            fs = Fits(X + np.outer(s, v), y, folds)
            B_off = fs.off(X)
            rr = record(f"attributes_x{mult:.0f}_k3", HAIR_D, draw, s, s, fs, B_off, v)
            rr["cost_E"] = rr["auc_B"] - C.wauc(y, fs.arm("E", s))
            rr["excess_E"] = rr["cost_E"] - rr["reliance"]
        log(f"attributes x{mult:.0f} done")

    PARTS.mkdir(parents=True, exist_ok=True)
    draws = pd.DataFrame(rows)
    draws.to_csv(PARTS / f"rev28draws_{key}.csv", index=False)
    summ = summarise_draws(rows, ["model", "scenario", "delta"])
    # paired differences across shared draws (label-only minus encoded, exact labels, D = -0.186)
    lo = draws[(draws.scenario == "label_only")].set_index("draw")
    en = draws[(draws.scenario == "encoded_k3") & np.isclose(draws.delta, HAIR_D)].set_index("draw")
    common_draws = en.index.intersection(lo.index)
    d = lo.loc[common_draws, "cost_C"] - en.loc[common_draws, "cost_C"]
    summ.loc[(summ.scenario == "encoded_k3") & np.isclose(summ.delta, HAIR_D), "paired_C_labelonly_minus_encoded"] = d.mean()
    summ.loc[(summ.scenario == "encoded_k3") & np.isclose(summ.delta, HAIR_D), "paired_C_labelonly_minus_encoded_mcse"] = d.std(ddof=1) / np.sqrt(len(d))
    summ.to_csv(PARTS / f"rev28_{key}.csv", index=False)
    pd.DataFrame(corr).to_csv(PARTS / f"rev28corr_{key}.csv", index=False)
    log("written")


def extra(key):
    """Matched thresholds and observed-label grouping for the original label-error scenarios and the
    lesion-dependent encoded scenario of 20_semisynthetic.py, with the same draws."""
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    full = C.fit_pca(X, 128)
    enc = 100000 * list(C.MODELS.values()).index(key)
    base = Fits(X, y, folds)
    zref = C.logit(base.B)
    zref = (zref - zref.mean()) / zref.std()
    zext = S20.external_score(key, X)
    tilts = S20.calibrate_tilts(key, y, zref, zext, np.random.RandomState(C.SEED + enc))
    upper = {(c, k): (-S20.UPPER_TILT if k == "fp" else S20.UPPER_TILT) for c in (0, 1) for k in ("fp", "fn")}
    rows = []

    def vec(rs):
        u = full.components_.T @ rs.normal(size=full.components_.shape[0])
        u /= np.linalg.norm(u)
        return 3.0 * float(np.std(X @ u)) * u

    for draw in range(10):
        fs = None
        for variant, tl in (("noisy", None), ("noisy_observed", tilts), ("noisy_score", upper)):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * -0.16)))
            s = S20.draw_labels(y, -0.16, rs)
            v = vec(rs)
            s_obs = S20.add_errors(s, y, zext, rs, tl)
            if fs is None:
                fs = Fits(X + np.outer(s, v), y, folds)
                B_off = fs.off(X)
            r = dict(model=name, scenario=f"encoded_k3_{variant}", delta=-0.16, draw=draw, reliance=C.wauc(y, fs.B) - C.wauc(y, B_off))
            for probe, sc in (("B", fs.B), ("Boff", B_off)):
                r.update(gap_readouts(y, sc, s, fs.fold_id, f"{probe}_true"))
                r.update(gap_readouts(y, sc, s_obs, fs.fold_id, f"{probe}_obs"))
            rows.append(r)
    zw, slope = S20.calibrate_lesion(y, zref, zext, HAIR_D, S20.LESION_SHIFT)
    for draw in range(10):
        rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * HAIR_D)))
        s = S20.draw_labels(y, HAIR_D, rs, (zw, slope))
        v = vec(rs)
        fs = Fits(X + np.outer(s, v), y, folds)
        B_off = fs.off(X)
        r = dict(model=name, scenario="lesion_encoded_k3", delta=HAIR_D, draw=draw, reliance=C.wauc(y, fs.B) - C.wauc(y, B_off))
        for probe, sc in (("B", fs.B), ("Boff", B_off)):
            r.update(gap_readouts(y, sc, s, fs.fold_id, f"{probe}_true"))
        rows.append(r)
    for scen, deltas in (("label_only", (-0.10, -0.30)), ("lesion_label_only", (HAIR_D,)), ("lesion10_label_only", (HAIR_D,)), ("subcollection_label_only", (HAIR_D,))):
        for delta in deltas:
            lesion = None
            if scen.startswith("lesion"):
                lesion = S20.calibrate_lesion(y, zref, zext, delta, -0.10 if scen.startswith("lesion10") else S20.LESION_SHIFT)
            for draw in range(S20.n_draws(delta)):
                rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * delta)))
                if scen.startswith("subcollection"):
                    s = S20.draw_labels(y, delta, rs, p=S20.subcollection_probabilities(isic, y))
                else:
                    s = S20.draw_labels(y, delta, rs, lesion)
                r = dict(model=name, scenario=scen, delta=delta, draw=draw, reliance=0.0)
                r.update(gap_readouts(y, base.B, s, base.fold_id, "B_true"))
                rows.append(r)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"rev28xdraws_{key}.csv", index=False)
    summarise_draws(rows, ["model", "scenario", "delta"]).to_csv(PARTS / f"rev28x_{key}.csv", index=False)
    print(f"[{key}] extra written ({time.time() - t0:.0f}s)", flush=True)


def reader256_params():
    """Prevalence of visible hair and label error rates implied by each reading of the same 100 images at 256
    pixels (unsure answers excluded, cells weighted by their numbers of development images): false negatives
    among images with visible hair, false positives among images without."""
    br = importlib.import_module("27_blinded_reading")
    W = br.cell_weights()
    s = pd.read_csv(C.TABLES / "second_reading_summary.csv")
    out = {}
    for tag, reading in (("r1_256", "first reader, 256 pixels, same 100 images"), ("r2_256", "second reader, 256 pixels"),
                         ("r2_1024", "second reader, 1,024 pixels")):
        q = s[s.reading == reading].set_index(["quantity", "diagnosis"])["estimate"]
        par = dict(prev={}, fn={}, fp={})
        for m, name in ((1, "melanoma"), (0, "benign")):
            p1, p0 = q[("ppv", name)], q[("neg", name)]
            n1, n0 = W[(m, 1)], W[(m, 0)]
            par["prev"][m] = (n1 * p1 + n0 * p0) / (n0 + n1)
            par["fn"][m] = 1 - q[("sens", name)]
            par["fp"][m] = n1 * (1 - p1) / (n1 * (1 - p1) + n0 * (1 - p0))
        out[tag] = par
    return out


READER_SEED = {"r1_256": 555, "r2_256": 556, "r2_1024": 557}


def reader256(key, tags=None):
    """Reader-informed scenarios with the occurrence and label errors of the two readings at 256 pixels, the
    resolution of the model input, and of the second reader at 1,024 pixels (10 draws each; random errors and
    errors that follow the image).  One part file per reading."""
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    full = C.fit_pca(X, 128)
    enc = 100000 * list(C.MODELS.values()).index(key)
    base = Fits(X, y, folds)
    zext = S20.external_score(key, X)
    auc0 = C.wauc(y, base.B)

    def vector(rs, k=3.0):
        u = full.components_.T @ rs.normal(size=full.components_.shape[0])
        u /= np.linalg.norm(u)
        return k * float(np.std(X @ u)) * u

    def record(scenario, draw, s, s_obs, fits, B_off, arms_for):
        r = dict(model=name, scenario=scenario, delta=np.nan, draw=draw, auc_ref=auc0,
                 prev_mel=s[y == 1].mean(), prev_ben=s[y == 0].mean(),
                 prev_obs_mel=s_obs[y == 1].mean(), prev_obs_ben=s_obs[y == 0].mean())
        r["auc_B"] = C.wauc(y, fits.B)
        r["reliance"] = r["auc_B"] - C.wauc(y, B_off)
        for probe, sc in (("B", fits.B), ("Boff", B_off)):
            r.update(gap_readouts(y, sc, s, fits.fold_id, f"{probe}_true"))
            r.update(gap_readouts(y, sc, s_obs, fits.fold_id, f"{probe}_obs"))
        for arm in ARMS:
            r[f"cost_{arm}"] = r["auc_B"] - C.wauc(y, arms_for.arm(arm, s_obs))
        rows.append(r)

    PARTS.mkdir(parents=True, exist_ok=True)
    for tag, par in reader256_params().items():
        if tags and tag not in tags:
            continue
        rows = []
        for draw in range(10):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + READER_SEED[tag])
            s = reader_labels(y, rs, par["prev"])
            v = vector(rs)
            fs = Fits(X + np.outer(s, v), y, folds)
            B_off = fs.off(X)
            for tilt in (False, True):
                rs_e = np.random.RandomState(C.SEED + enc + 1000 * draw + (993 if tilt else 994))
                s_obs = reader_errors(s, y, zext, rs_e, par["fn"], par["fp"], tilt)
                sc = f"reader_{tag}_{'score' if tilt else 'random'}"
                record(sc + "_label_only", draw, s, s_obs, base, base.B, base)
                record(sc + "_k3", draw, s, s_obs, fs, B_off, fs)
        pd.DataFrame(rows).to_csv(PARTS / f"rev28rdraws_{key}_{tag}.csv", index=False)
        summarise_draws(rows, ["model", "scenario", "delta"]).to_csv(PARTS / f"rev28r_{key}_{tag}.csv", index=False)
        print(f"[{key}] {tag} written ({time.time() - t0:.0f}s)", flush=True)


def merge():
    order = list(C.MODELS)
    pr = [dict(reading=tag, diagnosis=("melanoma" if m else "benign"), prevalence=par["prev"][m], false_negative=par["fn"][m], false_positive=par["fp"][m])
          for tag, par in reader256_params().items() for m in (1, 0)]
    pd.DataFrame(pr).to_csv(C.TABLES / "revision_reader256_parameters.csv", index=False)
    for pattern, out in (("rev28_*.csv", "revision_benchmark.csv"), ("rev28draws_*.csv", "revision_benchmark_draws.csv"),
                         ("rev28r_*.csv", "revision_benchmark_reader256.csv"), ("rev28rdraws_*.csv", "revision_benchmark_reader256_draws.csv"),
                         ("rev28corr_*.csv", "revision_assignment_correlation.csv"), ("rev28x_*.csv", "revision_benchmark_original_scenarios.csv"),
                         ("rev28xdraws_*.csv", "revision_benchmark_original_scenarios_draws.csv")):
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(pattern))]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        if "scenario" in df and out.startswith("revision_benchmark_reader256"):
            tag_order = ["_r1_256_", "_r2_256_", "_r2_1024_"]
            df["_t"] = df["scenario"].map(lambda s: next(i for i, t in enumerate(tag_order) if t in s))
            df = df.sort_values(["_o", "_t"], kind="stable").drop(columns="_t")
        df.sort_values("_o", kind="stable").drop(columns="_o").to_csv(C.TABLES / out, index=False)
        print(f"wrote {out} ({len(df)} rows, {df['model'].nunique()} encoders)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    elif len(sys.argv) > 2 and sys.argv[2] == "--extra":
        extra(sys.argv[1])
    elif len(sys.argv) > 2 and sys.argv[2] == "--reader256":
        reader256(sys.argv[1], sys.argv[3:] or None)
    else:
        main(sys.argv[1])
        extra(sys.argv[1])
        reader256(sys.argv[1])
