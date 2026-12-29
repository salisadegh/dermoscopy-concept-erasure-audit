# Auditing artefact reliance in dermoscopy embeddings

Code, result tables and lists for the study

> Sadegh-Zadeh S-A, Saadat S, Sadeghzadeh-Bazargan A, Sharvia S, Jarchi D, Hartono N.
> Erasure costs and missed-melanoma differences do not measure reliance on artefacts: a
> semi-synthetic benchmark with dermoscopy image embeddings.

The study tests whether two readouts used to audit artefacts in dermoscopy classifiers recover a
classifier's reliance on an artefact: the accuracy lost after linear concept erasure of artefact
labels from frozen image embeddings, and the difference in missed melanomas between images with
and without an artefact. In a semi-synthetic benchmark, synthetic artefacts with a set association
are added to real dermoscopy embeddings (or only to the labels), so that the reliance of linear
probes on them is known exactly, with exact or erroneous labels and with occurrence independent of
or dependent on the lesion. Both readouts are then applied to seven real artefact labels (dark
corners, hair, gel border, gel bubbles, ruler marks, ink markings, patches; DermArtifactDB) in the
embeddings of eight frozen encoders (ResNet50, EfficientNet-B3, ConvNeXt-Tiny, ViT-B/16,
CLIP ViT-B/32, DINOv2 ViT-B/14, MONET, PanDerm) in a subset of ISIC 2019 and inside HAM10000.

## Versions

* `v1.0-submission` reproduces the article as first submitted: the code, result tables, lists of
  images, lesion clusters and folds, the benchmark generator, the reader data and the five figures
  behind every number in it.
* A further release will accompany the revised article.

## Contents

| Path | Content |
| --- | --- |
| `code/` | Analysis scripts (Python); `common.py` holds the shared functions |
| `results/tables/` | Every result table behind the numbers in the article (CSV) and `cohort_flow.json` |
| `results/lists/` | `development_images.csv`: each development image with its diagnosis, source, lesion cluster and cross-validation fold; `ham10000_lesions.csv`: HAM10000 lesions with series, label availability and the folds of the analyses inside HAM10000 |
| `figures/` | Figures 1 to 5 of the article |
| `data/README.md` | Where to obtain the data and how to lay them out |
| `data/reader_review/` | Blinded dermatologist reading of hair in 200 development images (sample and answers), and the review of two contradictory pairs and of melanomas recorded in children |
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
| 3 | `10_figures.py` | Figures |

Per-encoder scripts write their results to `results/tables/_parts/`; run each with `--merge` to
assemble the tables. Stage 1 fits models and saves scores to `results/scores/`; stage 2 computes
every table from the saved scores. All random seeds are fixed in the scripts. On two CPU cores the
full analysis takes about a day, most of it for the embeddings; no GPU is needed.

The released `common.py` reads the cohort files written by `00_build_cohorts.py`; the analysis
itself was run with equivalent files under earlier names, and the release has not yet been run end
to end from the public sources in a fresh environment. Result tables of analyses from earlier
versions of the study that the article does not report are not included; some tables still carry
p-value columns computed by the scripts, and the article reports none of them.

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
  (50 lesion clusters in each cell of diagnosis by automated label), weighted to the cohort.
* Intervals: 2,000 bootstrap resamples (lesion clusters in the development cohort, lesions in
  HAM10000); for the transferred probes, subsampling of half the data with refitting (50
  replicates). No hypothesis tests are used.

## Encoder weights

Model identifiers and revisions are listed in the Supplementary Material of the article. The PanDerm
checkpoint (`panderm_bb_data6_checkpoint-499.pth`) and model code are those of
https://github.com/SiyuanYan1/PanDerm (code at commit fd7a807); set `PANDERM_REPO` and `PANDERM_CKPT`
before extracting PanDerm embeddings. SHA-256 of the checkpoint used:
`be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1`.

## Contact

Seyed-Ali Sadegh-Zadeh, University of Staffordshire, ali.sadegh-zadeh@staffs.ac.uk
