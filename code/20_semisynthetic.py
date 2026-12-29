"""Stage 1m. Semi-synthetic artefacts with known reliance.

    python 20_semisynthetic.py <embedding-key>            scenarios with known reliance
    python 20_semisynthetic.py --limits <embedding-key>   label-only cost against sample size and dimension
    python 20_semisynthetic.py --merge

A binary synthetic artefact s is assigned to every development image with prevalence 0.45 + D/2 in
melanoma and 0.45 - D/2 in benign images, so that D (the difference in prevalence) sets its
association with the diagnosis.  The lesion-grouped protocol of the main analysis is used (256
principal components, standardised logistic regression).  Scenarios:

  label_only         embeddings unchanged; no probe can use s, so reliance is zero.
  encoded_k1.5/k3    s written into the embedding, x' = x + a s u, u a random unit vector in the span
                     of the leading 128 principal components, a = k standard deviations of the
                     embeddings along u.
  encoded_k3_noisy*  the encoded artefact (k = 3), with the eraser fitted to observed labels that
                     contain errors at the rates measured against the manual labels for hair (false
                     negatives 7.6% of melanoma and 3.2% of benign images with the artefact, false
                     positives 5.9% and 11.2% of those without; these rates come from the
                     labeller's own training images and are probably lower bounds).  The true
                     difference in prevalence is -0.16, so that the observed labels have the
                     odds ratio of the automated hair label (0.47).  The errors are placed
                       _noisy           at random within each class and error type;
                       _noisy_observed  with weights exp(t z), z the image's standardised score
                                        under a probe fitted to HAM10000 (a fixed function of the
                                        image that uses no development label), t chosen separately
                                        for each class and error type so that the development
                                        reference score separates erroneous from correct labels
                                        with the AUROC observed for the automated hair label in that
                                        cell (label_sensitivity.csv, same encoder);
                       _noisy_score     with t = -0.5 for false positives and +0.5 for false
                                        negatives in both classes (an upper scenario: stronger
                                        than observed in three of the four cells).
  lesion_*           occurrence within each class depends on the lesion: p = expit(c_y + g z_w),
                     z_w the external (HAM10000-probe) score centred within class, g set so that,
                     without any encoding, images with the artefact have a development reference
                     score 0.20 standard deviations lower than images without it within class
                     (about the within-class shift observed for hair after adjustment); c_y keeps
                     the prevalence of each class.
                       lesion_label_only  not encoded (reliance zero);
                       lesion10_label_only  the same with a shift of 0.10 standard deviations;
                       lesion_encoded_k3  also encoded with k = 3.
  subcollection_label_only  not encoded; prevalence in each (diagnosis, sub-collection) cell equal
                     to that of the real hair label, so that the label carries the diagnosis and
                     sub-collection membership and nothing else (reliance zero).
  aligned_k3         encoded with k = 3 along a direction whose cosine with the direction separating
                     the class means (benign minus melanoma, within the 128-component span) is 0.3.
  joint3_k3          three artefacts (D = -0.186, -0.10, +0.10), each encoded with k = 3 along its
                     own random direction, erased jointly.

Reliance is the AUROC lost when the artefact is set to the same value in every test image (the
probe and the lesion content unchanged).  The refitted reference cost ("oracle" in the tables) is the AUROC gained by a
probe trained on the embeddings with the artefact over one trained on the same embeddings without
it.  For each scenario the cost of erasing the observed labels with marginal LEACE (C), with LEACE
fitted within classes (E), with task-conditional LEACE (F) and with SPLINCE (S) is the AUROC lost
by a probe refitted after erasure.  Clinical units: sensitivity at the pooled threshold giving
90% specificity, for every arm; and, for the reference probe with and without the artefact
switched off, the difference in sensitivity between melanoma images with and without the
artefact (and the difference in specificity between benign images with and without it) at the
pooled 90%-specificity and 95%-sensitivity thresholds.

Ten draws of s (and of u) at the hair-like association (D = -0.186 and -0.16) and three at the
others, independent between encoders and shared between scenarios within an encoder (so that
scenarios are compared on the same labels).  Reported: the mean over draws, the smallest and
largest draw, and the percentiles of a lesion-cluster bootstrap (500 resamples, thresholds
re-estimated in each) pooled over the draws, which describe sampling of images for given draws.
Writes results/tables/_parts/semi20_<key>.csv and semi20lim_<key>.csv; --merge writes
results/tables/semisynthetic.csv and semisynthetic_limits.csv.
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

import common as C

PARTS = C.TABLES / "_parts"
DELTAS = (0.0, -0.10, -0.186, -0.30)          # -0.186: the difference in hair prevalence in the development cohort
NOISY_DELTAS = (-0.16, -0.30)                 # -0.16: true difference whose observed odds ratio, after the errors, is that of the hair label (0.47)
ERROR_RATES = {1: dict(fn=0.076, fp=0.059), 0: dict(fn=0.032, fp=0.112)}   # melanoma, benign
CELL_NAMES = {(1, "fp"): "melanoma: false positive", (1, "fn"): "melanoma: false negative",
              (0, "fp"): "benign: false positive", (0, "fn"): "benign: false negative"}
UPPER_TILT = 0.5
LESION_SHIFT = -0.20
ALIGN_COS = 0.3
JOINT_DELTAS = (-0.186, -0.10, 0.10)
N_DRAW_MAIN = 10                              # draws at the hair-like association
N_DRAW = 3                                    # draws elsewhere
MAIN_DELTAS = (-0.186, -0.16)
N_BOOT = 500
BASE_PREVALENCE = 0.45
ARMS = ("C", "E", "F", "S")


def scenarios():
    out = [("label_only", DELTAS), ("encoded_k1.5", DELTAS), ("encoded_k3", DELTAS)]
    out += [(f"encoded_k3_{v}", NOISY_DELTAS) for v in ("noisy", "noisy_observed", "noisy_score")]
    out += [("lesion_label_only", (0.0, -0.186)), ("lesion10_label_only", (-0.186,)), ("lesion_encoded_k3", (-0.186,)),
            ("subcollection_label_only", (-0.186,)), ("aligned_k3", (-0.186,)), ("joint3_k3", (-0.186,))]
    return out


def n_draws(delta):
    return N_DRAW_MAIN if any(abs(delta - d) < 1e-9 for d in MAIN_DELTAS) else N_DRAW


def external_score(key, X):
    """Score of each development image under a probe fitted to HAM10000 (melanoma against benign,
    thumbnails): a fixed function of the image that uses no development label, standardised."""
    ham = C.load_ham()
    Xh = C.load_embeddings(key, "ham_thumb")[ham.keep]
    yh = ham.y_mel[ham.keep]
    pca = C.fit_pca(Xh)
    sc, clf = C.fit_lr(pca.transform(Xh), yh)
    z = C.logit(C.predict(sc, clf, pca.transform(X)))
    return (z - z.mean()) / z.std()


def subcollection_probabilities(isic, y):
    """Prevalence of the real hair label in each (diagnosis, sub-collection) cell of the development
    cohort: a label that carries sub-collection membership and the diagnosis, and nothing else."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("s23", __file__.replace("20_semisynthetic.py", "23_operating_strata.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sub = mod.subcollections(isic.meta_d)
    hair = isic.Zd[:, C.ARTIFACTS.index("hair")]
    p = np.zeros(len(y))
    for v in np.unique(sub):
        for cls in (0, 1):
            m = (sub == v) & (y == cls)
            if m.any():
                p[m] = hair[m].mean()
    return p


# ----------------------------------------------------------------------------- label generation
def draw_labels(y, delta, rs, lesion=None, p=None):
    if p is None:
        p = np.where(y == 1, BASE_PREVALENCE + delta / 2, BASE_PREVALENCE - delta / 2)
    if lesion is not None:
        p = lesion_probabilities(y, p, *lesion)
    return (rs.random_sample(len(y)) < p).astype(float)


def _intercepts(y, p_class, zw, g):
    """Per-class intercepts c_y such that mean(expit(c_y + g zw)) equals the class prevalence."""
    c = np.zeros(len(y))
    for cls in (0, 1):
        m = y == cls
        target = p_class[m][0]
        lo, hi = -10.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if expit(mid + g * zw[m]).mean() < target:
                lo = mid
            else:
                hi = mid
        c[m] = (lo + hi) / 2
    return c


def lesion_probabilities(y, p_class, zw, g):
    return expit(_intercepts(y, p_class, zw, g) + g * zw)


def calibrate_lesion(y, zref, zext, delta, target=LESION_SHIFT):
    """Slope g on the external score (centred within class) such that the expected within-class
    difference in the standardised reference score between images with and without the label is
    target."""
    zw = zext.copy()
    for cls in (0, 1):
        zw[y == cls] -= zw[y == cls].mean()
    p_class = np.where(y == 1, BASE_PREVALENCE + delta / 2, BASE_PREVALENCE - delta / 2)

    def shift(g):
        p = lesion_probabilities(y, p_class, zw, g)
        d = []
        for cls in (0, 1):
            m = y == cls
            d.append(m.sum() * ((p[m] * zref[m]).sum() / p[m].sum() - ((1 - p[m]) * zref[m]).sum() / (1 - p[m]).sum()))
        return sum(d) / len(y)

    lo, hi = -5.0, 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if shift(mid) < target:
            lo = mid
        else:
            hi = mid
    return zw, (lo + hi) / 2


def calibrate_tilts(key, y, zref, zext, rs):
    """Tilt t per (class, error type) reproducing the observed separation of erroneous from correct
    automated hair labels by the reference score (AUROC, label_sensitivity.csv)."""
    obs = pd.read_csv(C.TABLES / "label_sensitivity.csv")
    name = {v: k for k, v in C.MODELS.items()}[key]
    obs = obs[(obs["model"] == name) & (obs["analysis"] == "score and label error")].set_index("labels")["value"]
    tilts = {}
    s = draw_labels(y, -0.186, rs)
    for (cls, kind), label in CELL_NAMES.items():
        pool = np.flatnonzero((y == cls) & (s == (0 if kind == "fp" else 1)))
        n_err = int(round(ERROR_RATES[cls][kind] * len(pool)))
        target = float(obs[label])
        z, zt = zref[pool], zext[pool]

        def auc_at(t, reps=40):
            vals = []
            r = np.random.RandomState(7)
            w = np.exp(t * zt)
            for _ in range(reps):
                pick = r.choice(len(pool), n_err, replace=False, p=w / w.sum())
                lab = np.zeros(len(pool), dtype=int)
                lab[pick] = 1
                vals.append(C.wauc(lab, z))
            return float(np.mean(vals))

        lo, hi = -3.0, 3.0
        for _ in range(16):
            mid = (lo + hi) / 2
            if auc_at(mid) < target:
                lo = mid
            else:
                hi = mid
        tilts[(cls, kind)] = (lo + hi) / 2
    return tilts


def add_errors(s, y, z, rs, tilts=None):
    """Observed labels with class-specific error rates; tilts maps (class, error type) to t, the
    weights being exp(t z) with z the standardised reference logit (None: errors at random)."""
    obs = s.copy()
    for cls, rates in ERROR_RATES.items():
        for kind in ("fp", "fn"):
            pool = np.flatnonzero((y == cls) & (s == (0 if kind == "fp" else 1)))
            n_err = int(round(rates[kind] * len(pool)))
            if n_err == 0:
                continue
            w = np.exp(tilts[(cls, kind)] * z[pool]) if tilts else np.ones(len(pool))
            pick = rs.choice(pool, n_err, replace=False, p=w / w.sum())
            obs[pick] = 1 - obs[pick]
    return obs


# ----------------------------------------------------------------------------- probes
def oof(X, y, S, folds, shifts=None, S_true=None):
    """Out-of-fold scores of the reference probe (B) and of probes refitted after erasing the
    observed labels S (n x m) with each arm; for encoded artefacts also the reference scores with
    the true artefacts switched off in every test image (B_off)."""
    n = len(y)
    S = S[:, None] if S.ndim == 1 else S
    S_true = S if S_true is None else (S_true[:, None] if S_true.ndim == 1 else S_true)
    out = {k: np.zeros(n) for k in ("B",) + ARMS + ("dec",)}
    if shifts is not None:
        out["B_off"] = np.zeros(n)
    fitters = dict(C=lambda P, s, yy: C.fit_leace(P, s), E=C.fit_leace_within_class, F=C.fit_tc_leace,
                   S=C.fit_splince)
    for tr, te in folds:
        pca = C.fit_pca(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        sc, clf = C.fit_lr(Ptr, y[tr])
        out["B"][te] = C.predict(sc, clf, Pte)
        if shifts is not None:
            off = pca.transform(X[te] - S_true[te] @ shifts)
            out["B_off"][te] = C.predict(sc, clf, off)
        for arm in ARMS:
            er = fitters[arm](Ptr, S[tr], y[tr])
            sc_a, clf_a = C.fit_lr(C.erase(er, Ptr), y[tr])
            out[arm][te] = C.predict(sc_a, clf_a, C.erase(er, Pte))
        sc_d, clf_d = C.fit_lr(Ptr, S[tr, 0].astype(int))
        out["dec"][te] = C.predict(sc_d, clf_d, Pte)
    return out


def ref_scores(X, y, folds):
    out = np.zeros(len(y))
    for tr, te in folds:
        pca = C.fit_pca(X[tr])
        sc, clf = C.fit_lr(pca.transform(X[tr]), y[tr])
        out[te] = C.predict(sc, clf, pca.transform(X[te]))
    return out


# ----------------------------------------------------------------------------- clinical units
def sens90(y, s, W):
    p = C.w_operating_points(y, s)[0]
    b = C.w_operating_points(y, s, W)[0]
    return p, b


def gaps(y, s, a, W):
    """Differences (with minus without the artefact a) in sensitivity among melanoma images and in
    specificity among benign images, at the pooled 90%-specificity and 95%-sensitivity thresholds."""
    _, _, t90, t95 = C.w_operating_points(y, s)
    _, _, b90, b95 = C.w_operating_points(y, s, W)
    res = {}
    for tag, tp, tb in (("90", t90, b90), ("95", t95, b95)):
        for what, cls in (("sens", 1), ("spec", 0)):
            vals = []
            for grp in (1, 0):
                m = (y == cls) & (a == grp)
                pt, bt = C.miss_rows(y, s, tp, tb, m, W)
                vals.append((pt, bt) if cls == 1 else (1 - pt, 1 - bt))
            res[f"{what}gap{tag}"] = (vals[0][0] - vals[1][0], vals[0][1] - vals[1][1])
    return res


# ----------------------------------------------------------------------------- main scenarios
def main(key):
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    W = C.cluster_weights(g, n_boot=N_BOOT)
    full = C.fit_pca(X, 128)
    zref = C.logit(np.load(C.SCORES / f"{key}_core.npz")["B"])
    zref = (zref - zref.mean()) / zref.std()
    zext = external_score(key, X)
    psub = subcollection_probabilities(isic, y)
    enc = 100000 * list(C.MODELS.values()).index(key)       # independent draws for every encoder
    B0 = ref_scores(X, y, folds)
    auc0, auc0_b = C.wauc(y, B0), C.wauc(y, B0, W)
    tilts = calibrate_tilts(key, y, zref, zext, np.random.RandomState(C.SEED + enc))
    print(f"[{key}] tilts " + ", ".join(f"{CELL_NAMES[k]} {v:+.2f}" for k, v in tilts.items()), flush=True)
    upper = {(c, k): (-UPPER_TILT if k == "fp" else UPPER_TILT) for c in (0, 1) for k in ("fp", "fn")}
    # direction separating the class means (benign minus melanoma) within the 128-component span
    dmean = X[y == 0].mean(axis=0) - X[y == 1].mean(axis=0)
    dproj = full.components_.T @ (full.components_ @ dmean)
    dproj /= np.linalg.norm(dproj)
    rows = []
    for scenario, deltas in scenarios():
        for delta in deltas:
            lesion = (calibrate_lesion(y, zref, zext, delta, -0.10 if scenario.startswith("lesion10") else LESION_SHIFT)
                      if scenario.startswith("lesion") else None)
            acc, boot = {}, {}

            def put(k, point, b=None):
                acc.setdefault(k, []).append(point)
                if b is not None:
                    boot.setdefault(k, []).append(b)

            for draw in range(n_draws(delta)):
                rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * delta)))
                if scenario.startswith("joint3"):
                    S = np.column_stack([draw_labels(y, d, rs) for d in JOINT_DELTAS])
                elif scenario.startswith("subcollection"):
                    S = draw_labels(y, delta, rs, p=psub)[:, None]
                else:
                    S = draw_labels(y, delta, rs, lesion)[:, None]
                s = S[:, 0]
                a1, a0 = s[y == 1].mean(), s[y == 0].mean()
                put("or", a1 / (1 - a1) / (a0 / (1 - a0)))
                within = []
                for cls in (0, 1):
                    m = y == cls
                    within.append(m.sum() * (zref[m & (s == 1)].mean() - zref[m & (s == 0)].mean()))
                put("within_shift_ref", sum(within) / len(y))
                encoded = "_k" in scenario
                if not encoded:
                    o = oof(X, y, S, folds)
                    S_obs = S
                    o["B_off"] = o["B"]
                    shift = 0.0
                    auc_with = auc0
                else:
                    k = float(scenario.split("_k")[1].split("_")[0])
                    vecs = []
                    for j in range(S.shape[1]):
                        u = full.components_.T @ rs.normal(size=full.components_.shape[0])
                        if scenario.startswith("aligned"):
                            u -= dproj * (u @ dproj)
                            u /= np.linalg.norm(u)
                            u = ALIGN_COS * dproj + np.sqrt(1 - ALIGN_COS ** 2) * u
                        u /= np.linalg.norm(u)
                        vecs.append(k * float(np.std(X @ u)) * u)
                    shifts = np.vstack(vecs)
                    Xs = X + S @ shifts
                    if "noisy" in scenario:
                        tl = None if scenario.endswith("noisy") else (tilts if scenario.endswith("observed") else upper)
                        S_obs = add_errors(s, y, zext, rs, tl)[:, None]
                    else:
                        S_obs = S
                    o = oof(Xs, y, S_obs, folds, shifts=shifts, S_true=S)
                    lg = C.logit(o["B"])
                    shift = float(np.mean(lg[s == 1] - C.logit(o["B_off"])[s == 1]) / np.std(lg))
                    auc_with = C.wauc(y, o["B"])
                bB = C.wauc(y, o["B"], W)
                put("auc_B", C.wauc(y, o["B"]))
                put("reliance", C.wauc(y, o["B"]) - C.wauc(y, o["B_off"]), bB - C.wauc(y, o["B_off"], W))
                put("oracle", auc_with - auc0, bB - auc0_b)
                put("shift_sd", shift)
                put("dec", C.wauc(S_obs[:, 0].astype(int), o["dec"]))
                b1, b0 = S_obs[y == 1, 0].mean(), S_obs[y == 0, 0].mean()
                put("or_obs", b1 / (1 - b1) / (b0 / (1 - b0)))
                for arm in ARMS:
                    put(f"cost_{arm}", C.wauc(y, o["B"]) - C.wauc(y, o[arm]), bB - C.wauc(y, o[arm], W))
                sB = sens90(y, o["B"], W)
                put("sens90_B", sB[0], sB[1])
                for arm in ("B_off",) + ARMS:
                    sa = sens90(y, o[arm], W)
                    put(f"sens90_{arm}", sa[0], sa[1])
                    put(f"sens90_cost_{arm}", sB[0] - sa[0], sB[1] - sa[1])
                for probe in ("B", "B_off"):
                    for kname, (pt, bt) in gaps(y, o[probe], s, W).items():
                        put(f"{kname}_{probe}", pt, bt)
                if encoded:
                    for arm in ("C", "E", "F"):
                        put(f"ratio_{arm}_reliance", acc[f"cost_{arm}"][-1] / acc["reliance"][-1])
                        put(f"ratio_{arm}_oracle", acc[f"cost_{arm}"][-1] / acc["oracle"][-1])
            r = dict(model=name, scenario=scenario, delta=delta, auc_ref=auc0, n_draws=n_draws(delta))
            for k_, v in acc.items():
                r[k_] = float(np.mean(v))
                r[f"{k_}_min"], r[f"{k_}_max"] = float(np.min(v)), float(np.max(v))
                if k_ in boot:
                    b = np.concatenate(boot[k_])
                    r[f"{k_}_lo"], r[f"{k_}_hi"] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
            for a_, b_ in (("or", "odds_ratio"), ("or_obs", "odds_ratio_observed"), ("dec", "decodability")):
                for suf in ("", "_min", "_max"):
                    r[b_ + suf] = r.pop(a_ + suf)
            for arm in ARMS:
                diff = np.concatenate(boot[f"cost_{arm}"]) - np.concatenate(boot["reliance"])
                r[f"excess_{arm}"] = r[f"cost_{arm}"] - r["reliance"]
                r[f"excess_{arm}_lo"], r[f"excess_{arm}_hi"] = (float(x) for x in np.percentile(diff, [2.5, 97.5]))
            if lesion is not None:
                r["lesion_slope"] = lesion[1]
            if scenario.endswith("observed"):
                for kk, v in tilts.items():
                    r[f"tilt_{kk[0]}_{kk[1]}"] = v
            rows.append(r)
            print(f"[{key}] {scenario} D={delta:+.3f} OR={r['odds_ratio']:.2f} rel={r['reliance']:.4f} "
                  f"oracle={r['oracle']:.4f} C={r['cost_C']:.4f} E={r['cost_E']:.4f} F={r['cost_F']:.4f} "
                  f"S={r['cost_S']:.4f} gap90={r['sensgap90_B']:+.3f}/{r['sensgap90_B_off']:+.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"semi20_{key}.csv", index=False)


# ----------------------------------------------------------------------------- label-only limits
LIM_DELTAS = (-0.05, -0.10, -0.186, -0.30)
LIM_K = (1, 4, 16, np.inf)
LIM_COMPONENTS = (64, 128, 512)
LIM_FRACTIONS = (0.25, 0.5)


class Folds:
    """Fold-wise principal-component projections and reference scores, cached for repeated erasure."""

    def __init__(self, X, y, folds, n_comp=C.N_PCA):
        self.y, self.parts = y, []
        sB = np.zeros(len(y))
        for tr, te in folds:
            pca = C.fit_pca(X[tr], n_comp)
            Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
            sc, clf = C.fit_lr(Ptr, y[tr])
            sB[te] = C.predict(sc, clf, Pte)
            self.parts.append((tr, te, Ptr, Pte))
        self.auc_B = C.wauc(y, sB)

    def cost_C(self, Zfit):
        sC = np.zeros(len(self.y))
        for tr, te, Ptr, Pte in self.parts:
            er = C.fit_leace(Ptr, Zfit[tr])
            sc_c, clf_c = C.fit_lr(C.erase(er, Ptr), self.y[tr])
            sC[te] = C.predict(sc_c, clf_c, C.erase(er, Pte))
        return self.auc_B - C.wauc(self.y, sC)


def limits(key):
    """Cost of marginal erasure of a label that depends only on the diagnosis, against the amount
    of label information used to fit the eraser (the mean of K independent draws per image; K
    infinite: the class prevalence itself, the population limit), the number of principal
    components and the number of lesion clusters."""
    t0 = time.time()
    name = {v: k for k, v in C.MODELS.items()}[key]
    isic = C.load_isic()
    y, g = isic.yd, isic.groups_diag
    X = C.load_embeddings(key, "isic")[isic.diag]
    folds = C.diag_folds(y, g)
    enc = 100000 * list(C.MODELS.values()).index(key)
    rows = []

    def record(setting, delta, K, n_comp, frac, vals, auc_ref, n):
        rows.append(dict(model=name, setting=setting, delta=delta, draws_per_image=K, components=n_comp,
                         cluster_fraction=frac, n_images=n, auc_B=auc_ref, cost_C=float(np.mean(vals)),
                         cost_C_min=float(np.min(vals)), cost_C_max=float(np.max(vals))))
        print(f"[{key}] {setting} D={delta:+.3f} K={K} comp={n_comp} frac={frac} cost={np.mean(vals):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    base = Folds(X, y, folds)
    for delta in LIM_DELTAS:
        p = np.where(y == 1, BASE_PREVALENCE + delta / 2, BASE_PREVALENCE - delta / 2)
        for K in LIM_K:
            if np.isinf(K):
                record("draws", delta, "inf", C.N_PCA, 1.0, [base.cost_C(p)], base.auc_B, len(y))
                continue
            vals = []
            for draw in range(N_DRAW):
                rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * delta)))
                Zf = np.mean([(rs.random_sample(len(y)) < p).astype(float) for _ in range(K)], axis=0)
                vals.append(base.cost_C(Zf))
            record("draws", delta, K, C.N_PCA, 1.0, vals, base.auc_B, len(y))
    delta = -0.186
    p = np.where(y == 1, BASE_PREVALENCE + delta / 2, BASE_PREVALENCE - delta / 2)
    for n_comp in LIM_COMPONENTS:
        fc = Folds(X, y, folds, n_comp)
        for K in (1, np.inf):
            vals = []
            for draw in range(1 if np.isinf(K) else N_DRAW):
                rs = np.random.RandomState(C.SEED + enc + 1000 * draw + int(round(-1000 * delta)))
                Zf = p if np.isinf(K) else (rs.random_sample(len(y)) < p).astype(float)
                vals.append(fc.cost_C(Zf))
            record("components", delta, "inf" if np.isinf(K) else K, n_comp, 1.0, vals, fc.auc_B, len(y))
    ug = np.unique(g)
    for frac in LIM_FRACTIONS:
        res = {1: [], np.inf: []}
        refs, ns = [], []
        for draw in range(N_DRAW):
            rs = np.random.RandomState(C.SEED + enc + 1000 * draw + 7)
            keep = np.isin(g, rs.choice(ug, int(round(frac * len(ug))), replace=False))
            ys, gs, ps = y[keep], g[keep], p[keep]
            fc = Folds(X[keep], ys, C.diag_folds(ys, np.unique(gs, return_inverse=True)[1]))
            res[1].append(fc.cost_C((rs.random_sample(len(ys)) < ps).astype(float)))
            res[np.inf].append(fc.cost_C(ps))
            refs.append(fc.auc_B)
            ns.append(int(keep.sum()))
        for K in (1, np.inf):
            record("clusters", delta, "inf" if np.isinf(K) else K, C.N_PCA, frac, res[K], float(np.mean(refs)),
                   int(np.mean(ns)))
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"semi20lim_{key}.csv", index=False)


def merge():
    order = list(C.MODELS)
    for pattern, out, sort in (("semi20_*.csv", "semisynthetic.csv", ["_o"]),
                               ("semi20lim_*.csv", "semisynthetic_limits.csv", ["_o"])):
        frames = [pd.read_csv(p) for p in sorted(PARTS.glob(pattern))]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df["_o"] = df["model"].map(order.index)
        df.sort_values(sort, kind="stable").drop(columns="_o").to_csv(C.TABLES / out, index=False)
        print(f"wrote {out} ({len(df)} rows, {df['model'].nunique()} encoders)")


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge()
    elif sys.argv[1] == "--limits":
        limits(sys.argv[2])
    else:
        main(sys.argv[1])
