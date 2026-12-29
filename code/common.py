"""Shared configuration, data loading, model-fitting helpers and a fast weighted
bootstrap used by every analysis script in this repository.

Design
------
Stage 1 scripts (01-03) fit models and save out-of-fold / external scores.
Stage 2 scripts (04-06) compute every reported table and figure from those saved
scores.  All confidence intervals come from a lesion-cluster bootstrap implemented
with integer resampling weights, so that one set of resamples is shared by every
statistic computed on the same cohort.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from concept_erasure import LeaceEraser
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DERM_DATA_DIR", ROOT / "data"))
RESULTS = ROOT / "results"
SCORES = RESULTS / "scores"
TABLES = RESULTS / "tables"
for _d in (SCORES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)

# Image and annotation folders (the public repository uses the names written by 00_build_cohorts.py)
THUMBS_ISIC = DATA / "isic2019" / "thumbnails"
THUMBS_HAM = DATA / "ham10000" / "thumbnails"
IMAGES_HAM = DATA / "ham10000" / "images_full"
IMAGES_PH2 = DATA / "ph2" / "images"
ANNOTATIONS = DATA / "dermartifactdb"
EMBEDDINGS = {
    "isic": DATA / "embeddings" / "isic_{key}.npy",
    "isic_nocrop": DATA / "embeddings" / "isic_{key}_nocrop.npy",
    "ham": DATA / "embeddings" / "ham_{key}.npy",
    "ham_thumb": DATA / "embeddings" / "ham_thumb_{key}.npy",
    "ph2": DATA / "embeddings" / "ph2_{key}.npy",
}


def embedding_file(key, cohort):
    return Path(str(EMBEDDINGS[cohort]).format(key=key))

ARTIFACTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
ARTIFACT_LABELS = {
    "dark_corner": "Dark corner", "hair": "Hair", "gel_border": "Gel border",
    "gel_bubble": "Gel bubble", "ruler": "Ruler", "ink": "Ink", "patches": "Patch",
}
# display name -> embedding file key
MODELS = {
    "ResNet50": "resnet50",
    "EfficientNet-B3": "efficientnet",
    "ConvNeXt-Tiny": "convnext",
    "ViT-B/16": "vit",
    "CLIP ViT-B/32": "clip",
    "DINOv2 ViT-B/14": "dinov2",
    "MONET": "monet",
    "PanDerm": "panderm",
}
SEED = 42
N_FOLDS = 5
N_PCA = 256
N_BOOT = 2000


# --------------------------------------------------------------------------- data
def lesion_groups(lesion_ids, links=()):
    """Cluster label for every image.  Images sharing a lesion identifier form one cluster, images
    without an identifier are clusters of their own, and clusters joined by a near-duplicate link
    (a pair of row positions) are merged."""
    n = len(lesion_ids)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, lid in enumerate(lesion_ids):
        if pd.isna(lid):
            continue
        if lid in first:
            parent[find(i)] = find(first[lid])
        else:
            first[lid] = i
    for i, j in links:
        parent[find(int(i))] = find(int(j))
    return np.array([find(i) for i in range(n)])


def load_isic():
    meta = pd.read_csv(DATA / "isic2019" / "development_metadata.csv")      # written by 00_build_cohorts.py
    ids = meta["image"].values
    Z = meta[ARTIFACTS].fillna(0).astype(float).values
    diag = meta["benign_malignant"].isin(["Benign", "Malignant"]).values
    y = (meta["benign_malignant"] == "Malignant").astype(int).values
    lesion = meta["lesion_id"].values
    links, link_path = [], DATA / "isic2019" / "near_duplicate_links.csv"
    if link_path.exists():                                # written by 00e_link_near_duplicates.py
        position = {image: i for i, image in enumerate(ids)}
        pairs = pd.read_csv(link_path)
        links = [(position[a], position[b]) for a, b in zip(pairs["image_a"], pairs["image_b"])]
    groups_full = lesion_groups(lesion, links)
    return SimpleNamespace(
        meta=meta, Z=Z, diag=diag, y=y,
        groups_full=groups_full, groups_diag=np.unique(groups_full[diag], return_inverse=True)[1],
        groups_identifier_only=lesion_groups(lesion), n_links=len(links),
        Zd=Z[diag], yd=y[diag], meta_d=meta[diag].reset_index(drop=True),
    )


def load_ham():
    meta = pd.read_csv(DATA / "ham10000" / "ham10000_one_per_lesion.csv")   # written by 00_build_cohorts.py
    y_mel = (meta["dx"] == "mel").astype(int).values
    keep = ~meta["dx"].isin(["bcc", "akiec"]).values      # melanoma versus benign, as in the development cohort
    # DermArtifactDB labels the HAM10000 images that are part of ISIC 2019 (most of them)
    ann = pd.read_csv(ANNOTATIONS / "annotations_ISIC2019.csv")
    ann = ann.set_index("image").reindex(meta["image_id"])
    has_labels = ann[ARTIFACTS].notna().all(axis=1).values
    Z = ann[ARTIFACTS].fillna(0).astype(int).values
    return SimpleNamespace(meta=meta, y_mel=y_mel, keep=keep, Z=Z, has_labels=has_labels,
                           source=meta["dataset"].values, histopathology=(meta["dx_type"] == "histo").values)


def load_ph2():
    meta = pd.read_csv(DATA / "ph2" / "ph2_metadata.csv")                    # written by 00_build_cohorts.py
    return SimpleNamespace(ids=meta["image"].values, Z=meta[ARTIFACTS].fillna(0).astype(int).values,
                           y=(meta["diagnosis"] == "melanoma").astype(int).values, dx=meta["diagnosis"].values)


def load_manual_annotations():
    """Artefact labels assigned manually by Bissoto et al. (2020) to the ISIC 2018 task 1-2 images."""
    return pd.read_csv(DATA / "external_annotations" / "manual_artefact_annotations_isic2018_task1_2.csv")


def load_embeddings(key, cohort):
    return np.load(embedding_file(key, cohort)).astype(np.float64)


def diag_folds(y, groups, seed=SEED, n_splits=N_FOLDS):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros((len(y), 1)), y, groups=groups))
    for tr, te in folds:
        assert not (set(groups[tr]) & set(groups[te]))
    return folds


# --------------------------------------------------------------------------- model fitting
def fit_pca(X_train, n_components=N_PCA):
    k = min(n_components, X_train.shape[0] - 1, X_train.shape[1])
    return PCA(n_components=k, random_state=SEED).fit(X_train)


def fit_lr(X_train, y_train, C=1.0):
    """Standardise, then L2-regularised logistic regression."""
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, C=C)
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def predict(scaler, clf, X):
    return clf.predict_proba(scaler.transform(X))[:, 1]


def fit_leace(X_train, Z_train):
    Z_train = np.asarray(Z_train, dtype=np.float64)
    if Z_train.ndim == 1:
        Z_train = Z_train[:, None]
    return LeaceEraser.fit(torch.from_numpy(X_train), torch.from_numpy(Z_train))


def fit_leace_within_class(X_train, Z_train, y_train):
    """LEACE fitted to the pooled within-class covariance.  Embeddings and artefact labels are
    centred on their class means before fitting, so the eraser removes the directions that carry
    artefact information within diagnostic classes and does not constrain the between-class
    difference in artefact prevalence."""
    Xc = np.array(X_train, dtype=np.float64, copy=True)
    Zc = np.array(Z_train, dtype=np.float64, copy=True)
    if Zc.ndim == 1:
        Zc = Zc[:, None]
    for c in np.unique(y_train):
        m = y_train == c
        Xc[m] -= Xc[m].mean(axis=0, keepdims=True)
        Zc[m] -= Zc[m].mean(axis=0, keepdims=True)
    return LeaceEraser.fit(torch.from_numpy(Xc), torch.from_numpy(Zc))


def fit_tc_leace(X_train, Z_train, y_train):
    """Task-conditional LEACE (He et al., arXiv:2611.25640): ordinary LEACE applied to the labels
    centred within each diagnostic class and split into one block of columns per class (zero
    outside that class).  A single map removes the covariance between embeddings and artefact
    labels separately in each class, that is, up to (classes x artefacts) directions."""
    Z = np.array(Z_train, dtype=np.float64, copy=True)
    if Z.ndim == 1:
        Z = Z[:, None]
    classes = np.unique(y_train)
    blocks = np.zeros((len(Z), Z.shape[1] * len(classes)))
    for i, c in enumerate(classes):
        m = y_train == c
        blocks[m, i * Z.shape[1]:(i + 1) * Z.shape[1]] = Z[m] - Z[m].mean(axis=0, keepdims=True)
    blocks = blocks[:, blocks.std(axis=0) > 0]
    return LeaceEraser.fit(torch.from_numpy(np.asarray(X_train, dtype=np.float64)), torch.from_numpy(blocks))


class SplinceEraser:
    """SPLINCE (Holstege, Ravfogel and Wouters, NeurIPS 2025): the oblique projection that makes
    every linear function of the embedding uncorrelated with the labels Z in the fitting data while
    keeping the covariance of the embedding with the task label y unchanged.  In whitened
    coordinates the kernel is the span of the whitened cross-covariance A = W Cov(X, Z) and the
    range is the span of b = W Cov(X, y) together with the orthogonal complement of span(A, b)."""

    def __init__(self, X, Z, y):
        X = np.asarray(X, dtype=np.float64)
        Z = np.asarray(Z, dtype=np.float64)
        Z = Z[:, None] if Z.ndim == 1 else Z
        n = len(X)
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        lam, V = np.linalg.eigh(Xc.T @ Xc / (n - 1))
        keep = lam > lam.max() * 1e-10
        Wm = (V[:, keep] / np.sqrt(lam[keep])) @ V[:, keep].T
        Wi = (V[:, keep] * np.sqrt(lam[keep])) @ V[:, keep].T
        A = Wm @ (Xc.T @ (Z - Z.mean(axis=0)) / (n - 1))
        A = A[:, np.linalg.norm(A, axis=0) > 0]
        yc = np.asarray(y, dtype=np.float64) - np.mean(y)
        b = Wm @ (Xc.T @ yc / (n - 1))
        Cm = A - np.outer(b, b @ A) / (b @ b)
        Q, R = np.linalg.qr(Cm)
        Q = Q[:, np.abs(np.diag(R)) > 1e-12 * np.abs(np.diag(R)).max()]
        Pt = np.eye(len(b)) - A @ np.linalg.pinv(Q.T @ A) @ Q.T
        self.P = Wi @ Pt @ Wm

    def __call__(self, X):
        Xn = X.numpy() if hasattr(X, "numpy") else np.asarray(X)
        out = (Xn - self.mu) @ self.P.T + self.mu
        return torch.from_numpy(out)


def fit_splince(X_train, Z_train, y_train):
    return SplinceEraser(X_train, Z_train, y_train)


def erase(eraser, X):
    return eraser(torch.from_numpy(X)).numpy()


def erased_rank(eraser):
    """Number of directions removed by a fitted eraser."""
    return int(eraser.proj_left.shape[-1])


def random_subspace_removal(X_train, X_others, k, seed):
    """Negative control: project out a random k-dimensional subspace."""
    d = X_train.shape[1]
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(d, k))
    P = Q @ Q.T
    mu = X_train.mean(axis=0, keepdims=True)
    out = []
    for X in [X_train] + list(X_others):
        Xc = X - mu
        out.append(Xc - Xc @ P)
    return out


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- bootstrap weights
def cluster_weights(groups, n_boot=N_BOOT, seed=SEED):
    """Resample lesion clusters with replacement; return an (n_boot, n) matrix giving
    the number of times each image appears in each resample."""
    ug, inv = np.unique(groups, return_inverse=True)
    rs = np.random.RandomState(seed)
    W = np.empty((n_boot, len(groups)), dtype=np.int16)
    for b in range(n_boot):
        drawn = rs.choice(ug, size=len(ug), replace=True)
        W[b] = np.bincount(np.searchsorted(ug, drawn), minlength=len(ug))[inv]
    return W


def iid_weights(n, n_boot=N_BOOT, seed=SEED):
    rs = np.random.RandomState(seed)
    W = np.empty((n_boot, n), dtype=np.int16)
    for b in range(n_boot):
        W[b] = np.bincount(rs.choice(n, size=n, replace=True), minlength=n)
    return W


def summarise(point, boot):
    """Point estimate, percentile 95% CI, bootstrap SE and a Wald-type two-sided p value."""
    boot = np.asarray(boot, dtype=float)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = boot.std(ddof=1)
    from scipy.stats import norm
    p = float(2 * norm.sf(abs(point) / se)) if se > 0 else np.nan
    return dict(est=float(point), lo=float(lo), hi=float(hi), se=float(se), p=p)


# --------------------------------------------------------------------------- weighted statistics
_CHUNK = 250


def _sorted(y, s):
    order = np.argsort(s, kind="mergesort")
    ys = y[order].astype(bool)
    ss = s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    return order, ys, starts


def wauc(y, s, W=None):
    """AUROC for every row of the weight matrix W (ties receive weight 0.5).
    With W=None returns the ordinary AUROC as a float."""
    order, ys, starts = _sorted(np.asarray(y), np.asarray(s))
    single = W is None
    if single:
        W = np.ones((1, len(y)), dtype=np.int16)
    out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], _CHUNK):
        w = W[a:a + _CHUNK][:, order].astype(np.float64)
        wp = np.add.reduceat(w * ys, starts, axis=1)
        wn = np.add.reduceat(w * ~ys, starts, axis=1)
        below = np.cumsum(wn, axis=1) - wn
        num = (wp * (below + 0.5 * wn)).sum(axis=1)
        out[a:a + _CHUNK] = num / (wp.sum(axis=1) * wn.sum(axis=1))
    return float(out[0]) if single else out


def wauc_rows(y, S, W):
    """AUROC when the score vector itself differs between resamples (S is n_boot x n)."""
    y = np.asarray(y).astype(bool)
    out = np.empty(S.shape[0])
    for b in range(S.shape[0]):
        order = np.argsort(S[b], kind="mergesort")
        w = W[b][order].astype(np.float64)
        ys = y[order]
        wn = w * ~ys
        below = np.cumsum(wn) - wn
        out[b] = (w * ys * (below + 0.5 * wn)).sum() / ((w * ys).sum() * wn.sum())
    return out


def waauc(y, s, strata, W=None):
    """Covariate-adjusted AUROC (Janes & Pepe): the probability that a case scores higher
    than a control from the same stratum, averaged over the case distribution of strata.
    Strata lacking a case or a control in a resample do not contribute to that resample.
    Returns (value(s), share of cases in strata that contain at least one control)."""
    y = np.asarray(y)
    s = np.asarray(s)
    codes = pd.factorize(pd.Series(strata).astype(str))[0]
    single = W is None
    if single:
        W = np.ones((1, len(y)), dtype=np.int16)
    num = np.zeros(W.shape[0])
    den = np.zeros(W.shape[0])
    covered = 0
    for k in np.unique(codes):
        idx = np.flatnonzero(codes == k)
        yk = y[idx]
        if yk.sum() == 0 or yk.sum() == len(yk):
            continue
        covered += int(yk.sum())
        order, ys, starts = _sorted(yk, s[idx])
        cols = idx[order]
        for a in range(0, W.shape[0], _CHUNK):
            w = W[a:a + _CHUNK][:, cols].astype(np.float64)
            wp = np.add.reduceat(w * ys, starts, axis=1)
            wn = np.add.reduceat(w * ~ys, starts, axis=1)
            below = np.cumsum(wn, axis=1) - wn
            conc = (wp * (below + 0.5 * wn)).sum(axis=1)
            P, N = wp.sum(axis=1), wn.sum(axis=1)
            ok = (P > 0) & (N > 0)
            num[a:a + _CHUNK] += np.where(ok, conc / np.where(N > 0, N, 1.0), 0.0)
            den[a:a + _CHUNK] += np.where(ok, P, 0.0)
    val = num / den
    share = covered / max(int(y.sum()), 1)
    return (float(val[0]) if single else val), share


def _descending(y, s):
    order = np.argsort(-np.asarray(s), kind="mergesort")
    ys = np.asarray(y)[order].astype(bool)
    ss = np.asarray(s)[order]
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    return order, ys, ss, ends


def w_operating_points(y, s, W=None, spec_target=0.90, sens_target=0.95):
    """Sensitivity at fixed specificity, specificity at fixed sensitivity, and the score
    thresholds that achieve them, for every row of W."""
    order, ys, ss, ends = _descending(y, s)
    single = W is None
    if single:
        W = np.ones((1, len(y)), dtype=np.int16)
    B = W.shape[0]
    sens, spec, thr_spec, thr_sens = (np.empty(B) for _ in range(4))
    thr_values = ss[ends]
    for a in range(0, B, _CHUNK):
        w = W[a:a + _CHUNK][:, order].astype(np.float64)
        ctp = np.cumsum(w * ys, axis=1)[:, ends]
        cfp = np.cumsum(w * ~ys, axis=1)[:, ends]
        tpr = ctp / ctp[:, -1:]
        spc = 1.0 - cfp / cfp[:, -1:]
        ok = spc >= spec_target
        sens[a:a + _CHUNK] = np.where(ok, tpr, 0.0).max(axis=1)
        last_ok = ok.sum(axis=1) - 1                      # ok is a prefix (specificity falls as the threshold drops)
        thr_spec[a:a + _CHUNK] = np.where(last_ok >= 0, thr_values[np.clip(last_ok, 0, None)], np.inf)
        ok2 = tpr >= sens_target
        spec[a:a + _CHUNK] = np.where(ok2, spc, -np.inf).max(axis=1)
        first_ok = ok2.argmax(axis=1)
        thr_sens[a:a + _CHUNK] = thr_values[first_ok]
    if single:
        return float(sens[0]), float(spec[0]), float(thr_spec[0]), float(thr_sens[0])
    return sens, spec, thr_spec, thr_sens


def w_mean(v, W):
    Wf = W.astype(np.float64)
    return (Wf @ np.asarray(v, dtype=np.float64)) / Wf.sum(axis=1)


def w_brier(y, p, W):
    return w_mean((np.asarray(p) - np.asarray(y)) ** 2, W)


def w_net_benefit(y, p, pt, W):
    y = np.asarray(y).astype(bool)
    pos = np.asarray(p) >= pt
    Wf = W.astype(np.float64)
    n = Wf.sum(axis=1)
    tp = Wf @ (pos & y).astype(np.float64)
    fp = Wf @ (pos & ~y).astype(np.float64)
    prev = (Wf @ y.astype(np.float64)) / n
    odds = pt / (1 - pt)
    return tp / n - fp / n * odds, prev - (1 - prev) * odds


def w_ece(y, p, W, n_bins=10):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.digitize(p, edges[1:-1], right=True)
    Wf = W.astype(np.float64)
    n = Wf.sum(axis=1)
    out = np.zeros(W.shape[0])
    for b in range(n_bins):
        m = (which == b).astype(np.float64)
        cnt = Wf @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.abs((Wf @ (m * y)) / cnt - (Wf @ (m * p)) / cnt)
        out += np.where(cnt > 0, cnt / n * gap, 0.0)
    return out


def w_calibration(y, p, W, n_iter=25):
    """Logistic recalibration (intercept, slope) of the outcome on logit(p), for every row of W."""
    x = logit(np.asarray(p, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64)
    B = W.shape[0]
    a, b = np.zeros(B), np.ones(B)
    for lo in range(0, B, _CHUNK):
        w = W[lo:lo + _CHUNK].astype(np.float64)
        ai, bi = np.zeros(w.shape[0]), np.ones(w.shape[0])
        for _ in range(n_iter):
            eta = ai[:, None] + bi[:, None] * x[None, :]
            mu = 1.0 / (1.0 + np.exp(-eta))
            v = w * mu * (1 - mu)
            r = w * (y[None, :] - mu)
            g0, g1 = r.sum(axis=1), (r * x).sum(axis=1)
            h00, h01, h11 = v.sum(axis=1), (v * x).sum(axis=1), (v * x * x).sum(axis=1)
            det = h00 * h11 - h01 ** 2
            da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
            ai, bi = ai + da, bi + db
            if max(np.abs(da).max(), np.abs(db).max()) < 1e-10:
                break
        a[lo:lo + _CHUNK], b[lo:lo + _CHUNK] = ai, bi
    return a, b


def w_ols(X, t, W):
    """Weighted least-squares coefficients of t on the columns of X for every row of W."""
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    out = np.empty((W.shape[0], X.shape[1]))
    for lo in range(0, W.shape[0], _CHUNK):
        w = W[lo:lo + _CHUNK].astype(np.float64)
        xtwx = np.einsum("bn,ni,nj->bij", w, X, X, optimize=True)
        xtwt = np.einsum("bn,ni,n->bi", w, X, t, optimize=True)
        out[lo:lo + _CHUNK] = np.linalg.solve(xtwx, xtwt[..., None])[..., 0]
    return out


# --------------------------------------------------------------------------- operating points by subgroup
def _stat(row, name, point, boot, p=False):
    s = summarise(point, boot)
    row[name], row[name + "_lo"], row[name + "_hi"] = s["est"], s["lo"], s["hi"]
    if p:
        row[name + "_se"], row[name + "_p"] = s["se"], s["p"]


def miss_rows(y, s, thr_p, thr_b, mask, W):
    """Share of cases in mask detected (score >= threshold), point and bootstrap."""
    point = (s[mask] >= thr_p).mean()
    hit = (s[mask][None, :] >= np.asarray(thr_b)[:, None]).astype(np.float64)
    w = W[:, mask].astype(np.float64)
    return point, (w * hit).sum(axis=1) / w.sum(axis=1)


def operating_rows(base, y, Z, sc, W, thr_dev=None, min_group=20, arms=("B", "C", "E"), names=None):
    """Sensitivity and specificity with and without each artefact (columns of Z), under a
    threshold fixed elsewhere (thr_dev, one per arm; skipped if None), the 90%-specificity
    threshold of the data given, and the 90%-specificity threshold of each subgroup.  Rows of W
    are bootstrap weights; thresholds estimated from the data are re-estimated in every resample."""
    names = names or ARTIFACTS
    rows = []
    for j, art in enumerate(names):
        z = Z[:, j]
        groups = {"with": z == 1, "without": z == 0}
        n = {g: (int((m & (y == 1)).sum()), int((m & (y == 0)).sum())) for g, m in groups.items()}
        if min(n["with"][0], n["without"][0], n["with"][1], n["without"][1]) < min_group:
            continue
        regimes = (("fixed_threshold",) if thr_dev is not None else ()) + ("pooled_threshold", "subgroup_threshold")
        for regime in regimes:
            r = dict(base, artefact=art, regime=regime, n_melanoma_with=n["with"][0], n_melanoma_without=n["without"][0],
                     n_benign_with=n["with"][1], n_benign_without=n["without"][1])
            res = {}
            for a in arms:
                s = sc[a]
                res[a] = {}
                if regime == "fixed_threshold":
                    thr = {g: (thr_dev[a], np.full(W.shape[0], thr_dev[a])) for g in groups}
                elif regime == "pooled_threshold":
                    tp_ = w_operating_points(y, s)[2]
                    tb_ = w_operating_points(y, s, W)[2]
                    thr = {g: (tp_, tb_) for g in groups}
                else:
                    thr = {}
                    for g, m in groups.items():
                        tp_ = w_operating_points(y[m], s[m])[2]
                        tb_ = w_operating_points(y[m], s[m], W[:, m])[2]
                        thr[g] = (tp_, tb_)
                for g, m in groups.items():
                    sens = miss_rows(y, s, *thr[g], m & (y == 1), W)
                    det_b = miss_rows(y, s, *thr[g], m & (y == 0), W)
                    spec = (1 - det_b[0], 1 - det_b[1])
                    res[a][g] = (sens, spec)
                    _stat(r, f"sens_{g}_{a}", *sens)
                    _stat(r, f"spec_{g}_{a}", *spec)
                (sw, _), (so, _) = res[a]["with"], res[a]["without"]
                _stat(r, f"sens_gap_{a}", sw[0] - so[0], sw[1] - so[1], p=True)
            for a in arms[1:]:
                for g in groups:
                    (sa, pa), (sb, pb) = res[a][g], res["B"][g]
                    _stat(r, f"d_sens_{g}_{a}", sa[0] - sb[0], sa[1] - sb[1], p=True)
                    _stat(r, f"d_spec_{g}_{a}", pa[0] - pb[0], pa[1] - pb[1], p=True)
            rows.append(r)
    return rows
