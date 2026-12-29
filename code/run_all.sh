#!/bin/bash
# Runs every stage of the analysis in order.  Stages that have already produced their output can be
# commented out.  Set DERM_DATA_DIR if the data are not under ../data, HF_HOME for the model cache,
# and PANDERM_REPO / PANDERM_CKPT for PanDerm (see README.md).
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
ENCODERS="resnet50 efficientnet convnext vit clip dinov2 monet panderm"

# ---- stage 0: cohorts, images, embeddings
python 00_build_cohorts.py
python 00b_fetch_isic_source_metadata.py
python 00a_download_thumbnails.py isic
python 00a_download_thumbnails.py ham
for enc in $ENCODERS; do
  for cohort in isic ham ham_thumb ph2; do
    python 00_extract_embeddings.py "$enc" "$cohort"
  done
done
python 00_extract_embeddings.py convnext isic --no-crop
python 00b_check_extraction.py
python 00c_verify_lesion_ids.py
python 00e_link_near_duplicates.py

# ---- stage 1: model fitting and scores
for enc in $ENCODERS; do
  python 01_scores.py "$enc"
  python 01b_decodability_raw.py "$enc"
  python 02_sensitivity.py "$enc"
  python 02b_fold_seeds.py "$enc"
  python 03_nulls.py "$enc"
  python 06_balanced.py "$enc"
  python 07_manual_labels.py "$enc"
  python 08_nonlinear_probes.py "$enc"
  python 09_resolution_matched.py "$enc"
  python 15_tuned_probes.py "$enc"
  python 20_semisynthetic.py "$enc"
done
python 16_uncropped_input.py convnext
python 19_permutation_dependence.py

# ---- stage 2: tables
python 05_cohort.py
for enc in $ENCODERS; do
  python 04_metrics.py "$enc" core
  python 04_metrics.py "$enc" extra
done
python 04_metrics.py --merge
python 12_cohort_detail.py
python 22_label_sensitivity.py --cohort
for enc in $ENCODERS; do
  python 13_external_artefacts.py "$enc"
  python 14_subgroups_and_units.py "$enc"
  python 17_estimates_and_refit.py "$enc"
  python 21_ham_internal.py "$enc"
  python 22_label_sensitivity.py "$enc"
  python 23_operating_strata.py "$enc"
  python 24_within_lesion.py "$enc"
done
python 17_estimates_and_refit.py --links
for s in 13_external_artefacts 14_subgroups_and_units 15_tuned_probes 16_uncropped_input 17_estimates_and_refit 20_semisynthetic          21_ham_internal 22_label_sensitivity 23_operating_strata 24_within_lesion; do
  python $s.py --merge
done
python 25_external_calibration.py
python 26_lists.py
python 27_blinded_reading.py       # the sample itself: python 27_blinded_reading.py --sample

# ---- analyses added in revision
python 30_reading_revision.py      # the readings first: the 256-pixel reader scenarios of 28 use its estimates
python 00_extract_embeddings.py convnext isic --no-crop 2>/dev/null || true   # whole thumbnail (if not already extracted)
for enc in $ENCODERS; do
  python 28_revision_benchmark.py "$enc"
  python 29_revision_real.py "$enc"
  python 29_revision_real.py "$enc" --refit 50
done
python 28_revision_benchmark.py --merge
python 29_revision_real.py --merge

# ---- stage 3: figures
python 10_figures.py
