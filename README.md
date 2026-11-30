# Dermoscopy Artifact Encoding in CNN and Foundation-Model Classifiers — Reproducibility Package

This package is published as a public GitHub repository, with the link included in the
manuscript's Code availability statement and in the submission cover letter, so editors and
reviewers can reproduce every reported result from the time of submission onward (not only
on request).

## Latest addition (figures rebuild + terminology/statistics fixes, most recent adversarial-review round)

- `figures_v2/make_figures.py` — regenerates all three of the manuscript's figures from the
  corrected n=11,516 / n=10,778 cohort (the previous versions still showed 3-model,
  20,599-image, pre-correction data):
  - `figures_v2/fig_pipeline_v2.png` — the 8-model pipeline diagram (frozen embeddings →
    PCA(256) → LEACE → linear probe, 4-arm A/B/C/D design), replacing the page-2 figure.
  - `figures_v2/fig_cohort_flow_v2.png` — CONSORT-style cohort-flow diagram (20,599 ISIC-2019
    rows → 9,083 HAM10000-overlap removed → n=11,516 deduplicated → n=10,778
    diagnosis-labelled → n=7,470 held-out HAM10000 external), replacing the page-8 figure.
  - `figures_v2/fig_calibration_dca_v2.png` — 8-model Brier-score bar chart (in-distribution
    and external, melanoma-matched), with significance asterisks from the Holm-Bonferroni
    correction in `results_v2/holm_bonferroni_correction_v2.csv`.
- Manuscript text fixes from the same review round (no new experiments required for these):
  Multiple-testing section corrected to the canonical 8-member/32-test/31-significant
  accounting; the Cox calibration-regression formula corrected to `logit(P(Y=1))`, not
  `logit(y)`; calibration-slope interpretation corrected (slope<1 = overconfident, slope>1 =
  underconfident) and the ViT-B/16 "crosses 1" claim removed (neither 1.015 nor 1.078 crosses
  1; ResNet50 is the model that actually does); the Brier-score/"calibration quality" overclaim
  in Results and Limitations softened to "predictive quality", since Brier conflates
  calibration with discrimination; the Abstract's negative-control ceiling reconciled (0.0012,
  Table 2 Δ D−B, vs. the separate, not-yet-rerun 0.004 ceiling from the 20-seed/permutation
  controls on the pre-correction cohort); the Introduction's "statistical contribution of each
  artifact" claim corrected to make clear LEACE erases all 7 artifacts' subspace jointly, not
  per-artifact; a new, named three-way distinction added to Limitations point 7 (Artifact
  Decodability / Artifact-associated Diagnostic Information / Causal Shortcut Reliance), stating
  explicitly that this paper establishes only the first two; and the PanDerm citation (Yan et
  al., Nat Med, 2025, doi:10.1038/s41591-025-03747-y) added to the reference list.

## Earlier addition (Grouped-CV extension to all remaining in-distribution analyses)

- `code/rq_grouped_cv_extended.py` — extends true lesion-grouped cross-validation
  (StratifiedGroupKFold on official ISIC lesion_id) from the primary §4.2
  erasure-cost comparison to the four analyses that previously still used plain
  (ungrouped) StratifiedKFold: artifact decodability (§4.1), the non-linear MLP
  robustness control (§4.4), the melanoma-matched clinical operating-point
  analysis (§4.5, in-distribution half), and the calibration/DCA analysis (§4.6,
  in-distribution half). Produces:
  - `results/rq1_decodability_grouped.csv` — all 8 models × 7 artifacts,
    Grouped-CV AUROC (full 13,717-image cohort, 7,047 lesion clusters). Closely
    replicates the original ungrouped figures (within ~0.01 AUROC per cell);
    the overall floor shifts from AUROC 0.82 to 0.81 (ResNet50/gel_bubble).
  - `results/rq2g_dimension_matched_mlp_grouped.csv` — the dimension-matched MLP
    control (ResNet50/DINOv2-base/MONET), 3 seeds, on Grouped-CV folds. Same
    qualitative pattern as the ungrouped version (significant erasure cost for
    all 3 models in most seed/model cells; foundation-model-advantage shrinkage
    remains non-robust — 1 of 6 seed×model cells significant under Grouped CV,
    versus 2 of 6 under the ungrouped split).
  - `results/rq_sens_spec_operating_points_grouped.csv` — sens@90%spec and
    spec@95%sens for the B (PCA-only) and C (PCA→LEACE) arms, all 8 models,
    Grouped CV. Same erasure-driven cost pattern as the ungrouped version,
    with absolute operating points 0.02–0.05 lower throughout.
  - `results/rq_calibration_dca_grouped.csv` — Brier score, ECE, Cox
    calibration slope/intercept, and DCA net-benefit at 5/10/20% thresholds,
    all 8 models (including PanDerm, previously handled by a separate
    7-model + PanDerm-only pair of scripts), Grouped CV, in-distribution half.
    Same significant calibration-cost pattern as the ungrouped version
    (e.g. ResNet50 Brier Δ=+0.0119 [+0.0091,+0.0146] grouped vs. +0.0122
    ungrouped).

  All four extensions were run on the same true lesion_id-derived group
  assignment used by `rq_true_grouped_cv.py` for §4.2 (diagnosis-labelled
  cohort: 12,937 images, 6,777 lesion clusters; full cohort for decodability:
  13,717 images, 7,047 lesion clusters), closing the gap flagged in the
  manuscript's own Methods §3.1 ("Lesion-grouping scope") and Limitations
  point 2 as unverified in the prior round.

## Earlier additions (prior adversarial-review round)

- `code/rq_true_grouped_cv_naive_ca.py` / `results/rq_true_grouped_cv_naive_ca.csv` —
  fixes a real bug an adversarial review caught: Table 2's legacy "naive Δ C−A"
  column had been left showing stale, pre-Grouped-CV values after the table's
  other columns were updated. This recomputes it correctly on true Grouped-CV
  predictions (ResNet50 flips sign to +0.022, significant — explained in the
  manuscript as the PCA-improvement/erasure-cost confound this column mixes
  together).
- `code/rq_advantage_shrinkage_grouped.py` / `results/rq_advantage_shrinkage_grouped.csv` —
  re-tests the foundation-model (DINOv2/MONET) vs. ResNet50 advantage-shrinkage
  claim directly on true Grouped-CV predictions, with its own paired
  lesion-cluster bootstrap: DINOv2's advantage is flat (not significant),
  MONET's significantly grows (does not shrink) after erasure.
- `code/rq_excl_missing_lesion_id.py` / `results/rq_excl_missing_lesion_id.csv` —
  sensitivity analysis excluding the 12.8% of images lacking a lesion_id
  entirely (rather than treating them as singleton clusters); erasure-cost
  effect remains significant for all 8 models, point estimates shift modestly
  toward zero (largest shift: 0.0074 AUROC, DINOv2-base).
- `code/reg_c_sweep.py` / `results/rq_reg_c_sweep_indist.csv` /
  `results/rq_reg_c_sweep_ood.csv` — logistic-regression regularization
  sensitivity sweep (C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, PCA fixed at 256) for
  the core erasure-cost comparison, all 8 models, both regimes (96 cells
  total). All 96 cells remain significant; the largest in-distribution range
  across C for any model is 0.0014 AUROC, the largest OOD range is 0.018
  AUROC (EfficientNet-B3) — an order of magnitude smaller than that model's
  own erasure-cost effect size.
- `code/rq_melanoma_matched_ood_bvc.py` / `results/rq_melanoma_matched_ood_bvc.csv` —
  corrected melanoma-matched external re-analysis on the dimension-matched B
  (PCA-only) vs. C (PCA→LEACE) baseline, for all 8 models (supersedes an earlier,
  confounded raw-vs-erased, 3-model version of this table).
- `results/rq_true_grouped_cv.csv` — true lesion-grouped cross-validation
  (StratifiedGroupKFold on official ISIC lesion_id) for the main in-distribution
  erasure-cost comparison, now the paper's primary §4.2 analysis.
- `results/qc_reannotation/` — the independent, blinded dermatologist
  re-annotation data: per-image ground truth (`isic_qc_sample_groundtruth.csv`,
  `ph2_qc_groundtruth_shuffled.csv`) and the resulting per-artifact / pooled
  Cohen's κ (`artifact_label_qc_kappa_results.csv`,
  `artifact_label_qc_kappa_pooled.csv`).
- `CHECKPOINT_PROVENANCE.md` — source, identifier and license for every one of
  the 8 model checkpoints, plus the SHA-256 of the PanDerm checkpoint file used
  in this paper (no official checksum is published to compare it against) and
  a note on the open, unanswered GitHub issue regarding that checkpoint's
  pretraining-data overlap with HAM10000.

Known gap: per-seed out-of-fold (OOF) prediction arrays and a single
canonical `sample_id`-to-fold assignment table (beyond what `rq_true_grouped_cv.py`
computes internally) are not separately exported as standalone files in this
package version; the fold/group assignment logic itself is fully reproducible
from `rq_true_grouped_cv.py` and the cited external lesion_id source
(ISIC's own publicly downloadable Challenge Training Metadata CSV), given
API access to re-extract embeddings.

## Critical correction (adversarial-review response, most recent)

An external methodological review correctly identified that this paper's original
pre/post-erasure comparison (raw embeddings vs. PCA(256)→LEACE) conflated
dimensionality reduction with artifact erasure. Three new scripts isolate these:

- `rq_pca_confound_control.py` — adds a PCA(256)-only baseline and a random
  rank-7-rotation negative control to the in-distribution comparison →
  `rq_pca_confound_control.csv`. **Finding: once dimensionality is matched, all
  three models (ResNet50 included) show a significant, comparable erasure-induced
  AUROC drop, and the foundation-model advantage over ResNet50 does not shrink
  after erasure — it is flat to slightly larger.** This overturns this paper's
  original central in-distribution claim.
- `rq_pca_confound_control_ood.py` — same control applied to the external HAM10000
  comparison → `rq_pca_confound_control_ood.csv`. **Finding: once dimensionality
  is matched, erasure significantly *reduces* external AUROC for all three
  models (DINOv2 most of all), not "helps ResNet50, neutral for DINOv2, hurts
  MONET" as originally reported** — that original finding was driven almost
  entirely by PCA(256) alone (+0.104 AUROC for ResNet50, independent of LEACE).
- `rq_near_duplicate_check.py` — perceptual-hash (phash) near-duplicate check on
  the in-distribution cohort, run because ISIC-2019's public API metadata
  carries no lesion_id/patient_id field (confirmed live against the API), so
  lesion-grouped cross-validation is not possible from this data source →
  `rq_near_duplicate_check.csv` (129/13,717 images, 0.94%, share an exact phash
  with another image).

See the manuscript's corrected §4.2, §4.3, Interpretation and Limitations for
the full, reworked narrative. Not yet addressed from the same review: additional
CNN/transformer/foundation-model baselines, PH2/Derm7pt external artifact-label
validation, independent clinician re-annotation of artifact labels, a
dimensionality-matched rebuild of §4.5's operating-point analysis, and formal
multiplicity correction across the expanded test family.

Code to reproduce every quantitative result reported in the paper
*"Foundation Models Inherit Dermoscopy Artifact Shortcuts: A Linear-Erasure Audit
Across the CNN-to-Foundation-Model Transition."*

All data used are public. No data are redistributed in this repository; scripts
download them directly from their original public sources (see below).

## Data sources (all public)

| Source | Used for | Access |
|---|---|---|
| DermArtifactDB (Zenodo record 18324962) | 7 binary artifact labels for ISIC-2019 | https://zenodo.org/records/18324962 |
| ISIC Archive (Challenge 2019 training collection) | Images + diagnosis metadata | https://api.isic-archive.com |
| HAM10000 (Harvard Dataverse) | External out-of-distribution (OOD) validation | https://doi.org/10.7910/DVN/DBW86T |

## Pipeline (run in this order)

1. `fetch_isic_metadata.py` — fetch ISIC-2019 diagnosis metadata via the ISIC
   Archive API, restricted to images with DermArtifactDB artifact labels; merge
   into `isic2019_merged_metadata.csv`.
2. `download_full_isic2019.py` — download the full ISIC-2019 thumbnail set
   (n=20,599), resumable.
3. `extract_embeddings_full.py` — extract frozen ResNet50 / DINOv2-base / MONET
   embeddings for the full ISIC-2019 cohort (checkpointed, per-model selectable).
4. `build_full_ham10000.py` — build the deduplicated (one-image-per-lesion),
   natural-prevalence full HAM10000 cohort (n=7,470) used for external validation.
5. `download_full_ham10000.py` — download the HAM10000 images via HTTP range
   requests (`remotezip`) from the two Harvard Dataverse zip archives; includes
   retry/backoff for the host's rate limiting.
6. `extract_embeddings_ham10000_full.py` — extract the same three models'
   embeddings for the full HAM10000 cohort.
7. `rq1_full_probe.py` — RQ1: 5-fold CV linear-probe AUROC for all 7 artifact
   types, all 3 models → `rq1_full_decodability.csv` (Results §4.1 / Fig. 1).
8. `rq2b_resnet_pca_control.py` — the covariance-stability control that
   motivates the PCA(256)→LEACE protocol (Methods §3.3): without PCA
   pre-reduction, LEACE erasure on ResNet50 (d=2048) is incomplete when the
   per-fold training size is smaller than the embedding dimension.
9. `rq2_leace_full.py` — RQ2a: PCA(256)→LEACE erasure of the 7 artifacts,
   in-distribution, all 3 models → `rq2_leace_full_pca256.csv`.
10. `rq2e_bootstrap_indistribution_full.py` — in-distribution diagnosis-probe
    bootstrap CIs (pre/post erasure) + foundation-model-vs-ResNet50 advantage,
    with Bonferroni correction (M=10 family) → `rq2_indist_bootstrap_ci_full.csv`
    (Results §4.2, Methods §3.6).
11. `rq2d_bootstrap_ci_full_ood.py` — RQ2b: external validation on the full
    HAM10000 cohort (n=7,470, natural prevalence), with Bonferroni correction →
    `rq2_ood_bootstrap_ci_full_ood.csv` (Results §4.3).
12. `rq_nonlinear_probe_control.py` — initial non-linear-probe check: repeats
    the in-distribution diagnosis-probe analysis with a non-linear MLP
    evaluator in place of logistic regression, pre-erasure embeddings at each
    model's *native* dimensionality → `rq_nonlinear_probe_control.csv`. Kept
    for transparency; superseded as the paper's primary §4.4 result by step 14
    below after a dimensionality confound was identified (ResNet50's native
    2048-d vs. the other models' 768-d gives a non-linear evaluator more
    capacity regardless of what LEACE removed).
13. `rq2f_linear_advantage_shrinkage.py` — formal significance test of the
    foundation-model-advantage *shrinkage* (advantage_pre − advantage_post)
    under the linear probe, closing the gap between two separately-significant
    endpoints and an actual test of the "shrinks by roughly half" claim →
    `rq2f_linear_advantage_shrinkage.csv` (Results §4.2).
14. `rq2g_dimension_matched_mlp.py` — corrected, dimension-matched non-linear
    probe control: PCA(256) alone pre-erasure and PCA(256)→LEACE post-erasure
    (same dimensionality, 256, in both stages, for every model), repeated
    across 3 MLP seeds (42 primary with full bootstrap; 7, 123 as stability
    checks) → `rq2g_dimension_matched_mlp.csv`. This is the paper's primary
    §4.4 result; it finds the erasure-cost asymmetry between foundation
    models and ResNet50 considerably muted and not robustly significant once
    dimensionality is controlled, in contrast to step 12's uncontrolled check.

`results/` contains the exact CSV outputs of steps 7, 9, 10, 11, 12, 13 and 14
as used in the manuscript's tables.

## Correction: ISIC-2019 / HAM10000 source-dataset overlap

During manuscript preparation (after clinical co-author review) we discovered
that steps 1–14 above, as originally run, had a data-leakage problem: the
official ISIC-2019 training pool is itself assembled in part from the
BCN20000, HAM10000 and MSK source collections and shares its image-ID
namespace with the wider ISIC Archive, so the "external" HAM10000 cohort used
for OOD validation (steps 4–6, 11) was not actually independent of the
in-distribution training pool (steps 1–3, 7, 9, 10). Exact image-ID matching
found 6,882 of 7,470 (92.1%) HAM10000 images already present in the
20,599-image ISIC-2019 pool.

15. `build_dedup_isic2019.py` — removes all HAM10000-origin images (by exact
    `image`/`image_id` match) from the ISIC-2019 metadata and from each
    model's embeddings, producing the corrected, deduplicated in-distribution
    cohort (n=13,717) → `isic2019_merged_metadata_dedup.csv` +
    `dedup_{image_ids,resnet50,dinov2,monet}.npy`. Run this once, after steps
    1–6, and before steps 16–22 below. HAM10000 (step 4's output, n=7,470) is
    left untouched and is the genuinely held-out external test set once this
    filter is applied on the training side.
16. `rq1_full_dedup_probe.py` — step 7 rerun on the deduplicated cohort →
    `rq1_full_decodability_dedup.csv`.
17. `rq2_leace_full_dedup.py` — step 9 rerun → `rq2_leace_full_dedup_pca256.csv`.
18. `rq2e_bootstrap_indistribution_full_dedup.py` — step 10 rerun →
    `rq2_indist_bootstrap_ci_full_dedup.csv`.
19. `rq2d_bootstrap_ci_full_dedup_ood.py` — step 11 rerun; only the
    training/in-distribution side is deduplicated, HAM10000 is unchanged →
    `rq2_ood_bootstrap_ci_full_dedup_ood.csv`. **This is the corrected version
    of the paper's central external-validation result (§4.3)** — the original
    (step 11) result is kept in `results/` for transparency but is no longer
    reported as a finding in the manuscript, since 92.1% of its "external"
    test cases were not actually held out.
20. `rq_nonlinear_probe_control_dedup.py` — step 12 rerun →
    `rq_nonlinear_probe_control_dedup.csv`.
21. `rq2f_linear_advantage_shrinkage_dedup.py` — step 13 rerun →
    `rq2f_linear_advantage_shrinkage_dedup.csv`.
22. `rq2g_dimension_matched_mlp_dedup.py` — step 14 rerun →
    `rq2g_dimension_matched_mlp_dedup.csv`.

The corrected results change the paper's narrative in Results §4.2–§4.3: under
the dedup cohort, the legacy CNN (ResNet50) shows **no significant**
in-distribution erasure cost (previously significant), and on the genuinely
independent HAM10000 cohort, erasure **significantly improves** ResNet50's
external AUROC, has **no significant effect** on DINOv2's, and **significantly
worsens** MONET's — a markedly different and more heterogeneous picture than
the original, overlap-contaminated analysis, which had found erasure uniformly
harmful cross-site for all three models. We report this discovery and
correction explicitly in the manuscript's Limitations section as a
methodological safeguard we recommend as standard practice for any study
pairing ISIC-2019/2020 with a nominally independent dermoscopy test set.

## Melanoma-specific and operating-point robustness checks (§4.5)

Clinical co-author review raised two further questions
after the overlap correction above: is the "malignant" label melanoma-specific,
and does AUROC alone capture erasure's clinical cost? Both are addressed by
three additional scripts, run after step 22:

23. `rq_melanoma_matched_ood.py` — verifies that the in-distribution ISIC-2019
    "malignant" label is melanoma-only (every malignant case is
    `diagnosis_2 == "Malignant melanocytic proliferations (Melanoma)"`), then
    re-runs the OOD comparison (step 19) on a melanoma-matched HAM10000 subset
    that excludes the 555 basal-cell-carcinoma/actinic-keratosis cases HAM10000's
    broader "malignant" label includes but the training-side label does not →
    `rq_melanoma_matched_ood.csv`. Confirms the direction of step 19's finding
    but revises DINOv2's external erasure effect from not-significant
    (broad label) to significant (melanoma-matched, −0.019 [−0.036, −0.001]).
24. `rq_sens_spec_operating_points.py` — computes sensitivity at a fixed 90%
    specificity and specificity at a fixed 95% sensitivity, pre/post erasure,
    per model, from the same in-distribution out-of-fold CV predictions as
    step 18 → `rq_sens_spec_operating_points.csv`. Shows that at these fixed
    clinical operating points, erasure costs the foundation models materially
    more (7-8 points of sensitivity) than the AUROC delta alone suggests,
    while ResNet50 is essentially unaffected.
25. `rq_fn_by_artifact.py` — stratifies the in-distribution melanoma
    false-negative rate by presence/absence of each of the 7 artifacts, with
    each stage's own threshold fixed to 95% overall sensitivity (so the
    comparison isolates the relative disparity rather than an overall
    score-distribution shift) → `rq_fn_by_artifact.csv`. Finds that gel-border
    markings and surgical ink are linked to a substantially elevated pre-erasure
    melanoma miss rate across all 3 models, and that this gap narrows
    substantially, or disappears, after erasure. The other 5 artifacts show no
    consistent pattern. This stratification could not be repeated on HAM10000,
    which carries no artifact annotations in DermArtifactDB.

These three analyses and their numbers are reported in the manuscript's new
§4.5, with the Abstract, Clinical Implications and Limitations sections
updated accordingly.

## Environment

```
pip install -r requirements.txt
```

Models used (frozen, no fine-tuning): `timm` `resnet50.a1_in1k`; HuggingFace
`facebook/dinov2-base`; HuggingFace `suinleelab/monet`.

## Notes on reproducibility

- All cross-validation splits and bootstrap resamples use `seed=42`.
- LEACE erasure (`concept-erasure` package, `LeaceEraser`) is fit on the
  training fold only in every CV split; no test-fold information leaks into
  the eraser.
- Embedding extraction and the HAM10000 download are checkpointed
  (per-batch `.npy` chunks / skip-if-downloaded) to tolerate interruption on
  long-running jobs.
- Raw images and extracted embeddings (`.npy`) are not included here (several
  GB); they are fully regenerable from steps 1–6 above against the public
  sources listed.

## Corrected-cohort rebuild (HAM10000 leakage fix, n=11,516)

A reviewer asked us to confirm the ISIC-2019/HAM10000 overlap removal used ALL of
HAM10000's images and lesions, not just the 7,470 lesion-representative images used
for external evaluation. It had not: `build_dedup_isic2019_v2_full_ham_check.py`
re-checks against the full 10,015-image HAM10000 release and finds 2,201 additional
overlapping images (16.0% of the previous n=13,717 cohort) that the original check
had missed. The corrected in-distribution cohort is n=11,516 (n=10,778 diagnosis-labelled).

`rq_master_rebuild_v2.py` (Section A) and `rq_master_rebuild_v2_section{B,C,D,E,F,G}.py`
recompute, on this corrected cohort: the core 4-arm erasure-cost comparison (Table 2),
artifact decodability (pre/post-erasure), external HAM10000 validation (naive + melanoma-
matched), the non-linear MLP control, clinical operating points + false-negative-by-
artifact, calibration/DCA, and a Holm-Bonferroni correction across the first three test
families. Run in that order (B-G depend on Section A's cohort-rebuild but are otherwise
independent of each other's outputs except via the shared data files). Results are in
`results_v2/`. See the manuscript's Limitations (point 2) for the full discovery narrative.

Not yet rebuilt on the corrected cohort (flagged as pending in the manuscript): the
net-benefit-at-10%-threshold bootstrap CIs (point deltas only, in `rq_calibration_dca_v2.csv`),
the PCA-dimensionality and logistic-regression-C sensitivity sweeps, the 20-seed negative-
control and label-permutation robustness checks, and the Δ-value internal-consistency
re-check across all delta-bearing tables.
