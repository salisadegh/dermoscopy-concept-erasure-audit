# Auditing artefact reliance in dermoscopy embeddings

Code, result tables and lists for the study

> Sadegh-Zadeh S-A, Saadat S, Sadeghzadeh-Bazargan A, Sharvia S, Jarchi D, Hartono N.
> When do erasure costs and sensitivity gaps identify artefact reliance in dermoscopy? A
> semi-synthetic study of linear probes.

(First submitted as "Erasure costs and missed-melanoma differences do not measure reliance on
artefacts: a semi-synthetic benchmark with dermoscopy image embeddings".)

The study asks when two readouts used to audit artefacts in dermoscopy classifiers identify a
classifier's reliance on an artefact: the accuracy lost after linear concept erasure of artefact
labels from frozen image embeddings, and the difference in missed melanomas between images with
and without an artefact. In a semi-synthetic benchmark, synthetic artefacts with a set association
are added to real dermoscopy embeddings (or only to the labels), so that the reliance of linear
probes on them is known exactly, with exact labels or label errors (including errors at the rates
measured by blinded reading) and with occurrence independent of the lesion, following it, or set by
recorded attributes. Both readouts are then applied to seven real artefact labels (dark
corners, hair, gel border, gel bubbles, ruler marks, ink markings, patches; DermArtifactDB) in the
embeddings of eight frozen encoders (ResNet50, EfficientNet-B3, ConvNeXt-Tiny, ViT-B/16,
CLIP ViT-B/32, DINOv2 ViT-B/14, MONET, PanDerm) in a subset of ISIC 2019 and inside HAM10000.

## Versions

* `v1.0-submission` reproduces the article as first submitted: the code, result tables, lists of
  images, lesion clusters and folds, the benchmark generator, the reader data and the five figures
  behind every number in it.
* `v1.1` reproduces the revised article. It adds the scenarios and analyses of the revision
  (`28_revision_benchmark.py`, `29_revision_real.py`, `30_reading_revision.py`), the anonymised
  second blinded reading of hair (`data/reader_review/second_reading.csv`), the first reader's
  repeat reading of the same 100 images at 256 pixels (`data/reader_review/first_reader_256.csv`), the
  second reader's reading of them at up to 1,024 pixels (`data/reader_review/second_reader_1024.csv`),
  their result tables, and the revised Figures 1, 2 and 3.

## Contents

| Path | Content |
| --- | --- |
| `code/` | Analysis scripts (Python); `common.py` holds the shared functions |
| `results/tables/` | Every result table behind the numbers in the article (CSV) and `cohort_flow.json` |
| `results/lists/` | `development_images.csv`: each development image with its diagnosis, source, lesion cluster and cross-validation fold; `ham10000_lesions.csv`: HAM10000 lesions with series, label availability and the folds of the analyses inside HAM10000 |
| `figures/` | Figures 1 to 5 of the article |
| `data/README.md` | Where to obtain the data and how to lay them out |
| `data/reader_review/` | Blinded readings of hair: the first reader's answers for 200 development images (sample and answers), the second reader's answers for 100 of them at 256 and at 1,024 pixels (anonymised), the first reader's repeat reading of those 100 images at 256 pixels, and the review of two contradictory pairs and of melanomas recorded in children |
| `requirements.txt` | Package versions used for the analysis |
| `LICENSE` | MIT licence for the code; CC BY 4.0 for the result tables and lists |

No images, embeddings or model weights are distributed here. The annotations and images remain with
their providers under their own licences (see `data/README.md`).

## Reproducing the analysis

Python 3.13 was used. Install the packages in `requirements.txt`, obtain the data as described in
`data/README.md`, and run from the `code/` directory:

```bash
./run_all.sh            # every stage, in order
```

or stage by stage:

| Step | Script | Purpose |
| --- | --- | --- |
| 0 | `00_build_cohorts.py` | Cohort tables from DermArtifactDB, HAM10000, PH2 and the ISIC Archive |
| 0 | `00b_fetch_isic_source_metadata.py` | Archive metadata of the ISIC 2019 images (source, licence, verification, identifiers) |
| 0 | `00a_download_thumbnails.py` | ISIC Archive thumbnails of the development and HAM10000 images |
| 0 | `00_extract_embeddings.py <encoder> <cohort>` | Frozen embeddings (cohorts: `isic`, `ham`, `ham_thumb`, `ph2`; `--no-crop` for the whole image padded to a square) |
| 0 | `00b_check_extraction.py` | Check that stored embeddings are reproduced |
| 0 | `00c_verify_lesion_ids.py` | Lesion identifiers checked against the archive |
| 0 | `00e_link_near_duplicates.py` | Near-duplicate images linked into lesion clusters |
| 0 | `00f_ham_list_from_archive.py` | Alternative to the HAM10000 part of `00_build_cohorts.py` when the Dataverse release cannot be reached: the lesion table from `results/lists` and the archive metadata |
| 1 | `01_scores.py <encoder>` | Cross-validated and external scores for every representation |
| 1 | `01b_decodability_raw.py`, `08_nonlinear_probes.py` | Artefact decodability from full embeddings and with non-linear probes |
| 1 | `02_sensitivity.py`, `02b_fold_seeds.py` | Number of components, regularisation, evaluator, fold assignment |
| 1 | `03_nulls.py` | Labels permuted across images and within diagnosis |
| 1 | `06_balanced.py` | Artefact-balanced and same-profile subsamples |
| 1 | `07_manual_labels.py` | Erasure with manual artefact labels |
| 1 | `09_resolution_matched.py` | HAM10000 embedded from archive thumbnails and as distributed |
| 1 | `15_tuned_probes.py` | Probes tuned in inner cross-validation; erasure in the full embedding |
| 1 | `16_uncropped_input.py` | Whole thumbnail as input (ConvNeXt-Tiny) |
| 1 | `19_permutation_dependence.py` | Permutation reference by sample size and number of components |
| 1 | `20_semisynthetic.py <encoder>`, `--limits <encoder>`, `--merge` | Semi-synthetic benchmark with known reliance; cost of a label-only artefact against label information, components and sample size |
| 2 | `05_cohort.py` | Cohort description, artefact prevalence, label agreement |
| 2 | `04_metrics.py <encoder> core|extra`, then `04_metrics.py --merge` | Metrics with bootstrap intervals; merged tables |
| 2 | `12_cohort_detail.py` | Case mix, verification, unlabelled images, crop coverage, label lineage, sub-collections, HAM10000 artefacts |
| 2 | `13_external_artefacts.py` | Development probes and maps applied to HAM10000 and PH2; decodability after the map |
| 2 | `14_subgroups_and_units.py` | Lesion-level detection, strata, restricted subsets |
| 2 | `17_estimates_and_refit.py` | Between-profile discrimination; subsampling intervals for the transferred probes (`--refit <encoder>`); cross-cohort near-duplicates (`--links`) |
| 2 | `21_ham_internal.py` | Erasure inside HAM10000 |
| 2 | `22_label_sensitivity.py` | Alternative label sets and label errors (`--cohort` for the odds ratios) |
| 2 | `23_operating_strata.py` | Groups compared under three thresholds (artefacts, source, sub-collection, site, age, sex, subtype); lesions by hair |
| 2 | `24_within_lesion.py` | Score differences with hair within and between lesions |
| 2 | `25_external_calibration.py` | Calibration in HAM10000 (thumbnails) |
| 2 | `26_lists.py` | Lists of images, clusters and folds; cohort facts for Table 1 |
| 2 | `27_blinded_reading.py` | Blinded reading of hair: the sample (`--sample`) and agreement with the automated label, weighted to the development cohort |
| 1 | `28_revision_benchmark.py <encoder>`, `28_revision_benchmark.py <encoder> --reader256`, `--merge` | Benchmark scenarios added in revision: every draw kept with Monte Carlo errors, paired decision changes with probe and threshold fixed, thresholds matched within groups, reader-informed label errors (at the rates of the first 1,024-pixel reading and, with `--reader256`, of the two readings at 256 pixels and the second reader's at 1,024 pixels; needs `30_reading_revision.py` first), a sweep of lesion dependence, occurrence set by age, site and source, and the original scenarios re-run for these readouts |
| 2 | `29_revision_real.py <encoder>`, `29_revision_real.py <encoder> --refit [R]`, `--merge` | Real labels, added in revision: hair erased alone, thresholds within folds and out of fold, lesion-weighted and standardised hair differences, the whole thumbnail, HAM10000 melanomas without labels, and resamples that refit every step; `--merge` also writes two cohort checks (patients across folds, HAM10000 label availability by series) |
| 2 | `30_reading_revision.py` | The blinded readings: design-based estimates with Jeffreys intervals, cluster-size weighting, both readers at both resolutions on the same 100 images, and agreement between readings (resolution and reader separated) |
| 3 | `10_figures.py` | Figures |

Per-encoder scripts write their results to `results/tables/_parts/`; run each with `--merge` to
assemble the tables. Stage 1 fits models and saves scores to `results/scores/`; stage 2 computes
every table from the saved scores. All random seeds are fixed in the scripts. On two CPU cores the
full analysis takes about a day, most of it for the embeddings; no GPU is needed.

For release v1.1 the development cohort was rebuilt in a fresh environment from the ISIC Archive and
DermArtifactDB, and every embedding of the development images and of the HAM10000 thumbnails was
extracted again. The rebuilt cohort contained the same 10,778 images as `results/lists`, the lesion
clusters and folds were identical, and for all eight encoders the reference AUROCs (0.823045 for
ConvNeXt-Tiny), the hair sensitivity differences at both thresholds and the encoded benchmark scenario
at the hair-like association reproduced the released tables; the whole-thumbnail ConvNeXt-Tiny AUROC
(0.823261) was reproduced too. With clusters formed by lesion identifiers alone the same probe gives 0.819048, the
value that an earlier version of this README quoted. The HAM10000 lesion table was built with
`00f_ham_list_from_archive.py`, because the Dataverse release could not be reached at the time.
Result tables of analyses from earlier versions of the study that the article does not report are not
included; some tables still carry p-value columns computed by the scripts, and the article reports
none of them.

## Design in brief

* Probes: 256 principal components, standardisation, L2-regularised logistic regression (C = 1).
* Erasure: marginal LEACE of the labels; LEACE fitted within diagnostic classes; task-conditional
  LEACE; SPLINCE. References: labels permuted across images; labels permuted within diagnosis.
* Development cohort: lesion-grouped five-fold cross-validation; principal components, erasure maps,
  scaling and probes are fitted on the training folds only. Lesion clusters combine ISIC lesion
  identifiers with links between near-duplicate images.
* Benchmark: a binary label with a set difference in prevalence between melanoma and benign images,
  either not in the embeddings (no reliance possible) or written into them along a random direction
  (reliance computed exactly by removing the artefact from the test images); label errors; occurrence
  that follows the lesion within class; a sub-collection label; an aligned direction; three
  artefacts erased together; sensitivity differences at fixed thresholds.
* HAM10000: the analysis repeated inside the cohort (stratified folds), and the development probes
  and maps applied unchanged.
* Label check: one dermatologist read hair, without diagnosis or label, in 200 development images
  (50 lesion clusters in each cell of diagnosis by automated label), weighted to the cohort; a second
  dermatologist, not an author, read 100 of them as the 256-pixel thumbnails the encoders received.
* Thresholds: one threshold for all images, thresholds matched within groups, thresholds estimated
  within folds and out of fold; paired decision changes with the probe and threshold fixed.
* Intervals: 2,000 bootstrap resamples (lesion clusters in the development cohort, lesions in
  HAM10000), conditional on the fitted probes; 50 cluster resamples refitting every step for the key
  development contrasts; for the transferred probes, subsampling of half the data with refitting (50
  replicates); Jeffreys posteriors for the readings; Monte Carlo standard errors over benchmark draws.
  No hypothesis tests are used.

## Encoder weights

Model identifiers and revisions are listed in the Supplementary Material of the article. The PanDerm
checkpoint (`panderm_bb_data6_checkpoint-499.pth`) and model code are those of
https://github.com/SiyuanYan1/PanDerm (code at commit fd7a807); set `PANDERM_REPO` and `PANDERM_CKPT`
before extracting PanDerm embeddings (the model code imports `open_clip`). No official digest of the
checkpoint is published; SHA-256 of the checkpoint used:
`be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1`.

## Contact

Seyed-Ali Sadegh-Zadeh, University of Staffordshire, ali.sadegh-zadeh@staffs.ac.uk
