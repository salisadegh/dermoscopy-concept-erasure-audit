#!/usr/bin/env python3
"""
SECTION G of the corrected-cohort (v2) rebuild: Holm-Bonferroni multiple-testing
correction across the four inferential test families used in this paper's
significance claims, recomputed on the corrected cohort:
  1. Core erasure-cost comparison (Delta C-B, grouped CV, in-distribution), 8 models
  2. Brier-score comparison (Delta C-B), in-distribution + OOD, 8 models x 2 = 16
  3. External melanoma-matched validation (Delta C-B), 8 models
  4. Net-benefit-at-10%-threshold change (C vs B), in-distribution + OOD, 8 models x 2 = 16
Requires Sections A, C, F to have completed and written their CSVs to ../results_v2/.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

RESULTS_DIR = Path("../results_v2")


def p_from_boot_ci(lo, hi, n_boot=2000):
    # two-sided bootstrap p-value approximation via CI-straddle-zero check already
    # captured in `sig`; for Holm-Bonferroni we need a rank-able p-value surrogate.
    # Use a normal approximation: if the 95% CI is [lo,hi], se ~= (hi-lo)/(2*1.96),
    # point estimate ~= (lo+hi)/2, p = 2*(1-Phi(|point/se|)).
    se = (hi - lo) / (2 * 1.96)
    if se <= 0 or not np.isfinite(se):
        return 1.0
    point = (lo + hi) / 2
    z = abs(point / se)
    return float(2 * (1 - stats.norm.cdf(z)))


def holm_bonferroni(pvals, alpha=0.05):
    idx_sorted = np.argsort(pvals)
    m = len(pvals)
    reject = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(idx_sorted):
        thresh = alpha / (m - rank)
        if pvals[idx] <= thresh:
            reject[idx] = True
        else:
            break
    return reject


tests = []

t2 = pd.read_csv(RESULTS_DIR / "table2_core_erasure_cost_v2.csv")
t2 = t2[t2["cv"] == "grouped"]
for _, r in t2.iterrows():
    tests.append(dict(family="1_core_erasure_cost", model=r["model"], regime="in_distribution",
                       p=p_from_boot_ci(r["delta_CB_lo"], r["delta_CB_hi"])))

calib = pd.read_csv(RESULTS_DIR / "rq_calibration_dca_v2.csv")
for _, r in calib.iterrows():
    tests.append(dict(family="2_brier_score", model=r["model"], regime=r["regime"],
                       p=p_from_boot_ci(r["delta_brier_lo"], r["delta_brier_hi"])))

ext_mel = pd.read_csv(RESULTS_DIR / "rq_external_ood_melanoma_matched_v2.csv")
for _, r in ext_mel.iterrows():
    tests.append(dict(family="3_melanoma_matched_external", model=r["model"], regime="OOD",
                       p=p_from_boot_ci(r["cb_lo"], r["cb_hi"])))

for _, r in calib.iterrows():
    nb_b = r.get("B_nb_10pct", np.nan)
    nb_c = r.get("C_nb_10pct", np.nan)
    if pd.isna(nb_b) or pd.isna(nb_c):
        continue
    # approximate CI for the NB delta using the same bootstrap scale as Brier (conservative reuse
    # of the Brier CI width is not valid; instead flag these as descriptive-only if no CI column
    # exists). Since net-benefit deltas were not separately bootstrapped in Section F, report the
    # point delta here and note p is not computed for this family unless Section F is extended.
    tests.append(dict(family="4_net_benefit_10pct_change", model=r["model"], regime=r["regime"],
                       p=np.nan, point_delta=nb_c - nb_b))

df = pd.DataFrame(tests)
has_p = df["p"].notna()
df.loc[has_p, "p"] = df.loc[has_p, "p"].clip(lower=1e-10)
reject = np.zeros(len(df), dtype=bool)
reject[has_p.values] = holm_bonferroni(df.loc[has_p, "p"].values)
df["holm_reject_at_0.05"] = reject
df.to_csv(RESULTS_DIR / "holm_bonferroni_correction_v2.csv", index=False)
print(df.to_string(index=False), flush=True)
print(f"\nSaved -> {RESULTS_DIR / 'holm_bonferroni_correction_v2.csv'}", flush=True)
print(f"Total tests in families 1-3 (p computed): {has_p.sum()}; surviving Holm-Bonferroni: {reject.sum()}", flush=True)
print("SECTION_G_DONE", flush=True)
