# Data

All data are public. Nothing is redistributed in this repository; download each source from its
provider and place the files as shown. Set the environment variable `DERM_DATA_DIR` if the data
live outside `data/`.

| Source | Where | Licence | Place at |
| --- | --- | --- | --- |
| DermArtifactDB annotations | https://doi.org/10.5281/zenodo.18324962 (version 0) | CC BY 4.0 | `dermartifactdb/annotations_ISIC2019.csv`, `dermartifactdb/annotations_PH2.csv` |
| HAM10000 metadata and images | https://doi.org/10.7910/DVN/DBW86T | non-commercial; see the record | `ham10000/HAM10000_metadata.tab`, `ham10000/images_full/<image_id>.jpg` |
| PH2 images and annotation file | https://www.fc.up.pt/addi/ph2%20database.html | research use; see the provider's terms | `ph2/images/<IMDxxx>.bmp`, `ph2/PH2_dataset.txt` |
| Manual artefact annotations (Bissoto et al.) | https://github.com/alceubissoto/debiasing-skin (`artefacts-annotation/isic_bias.csv`) | see the repository | `external_annotations/isic_bias.csv` |
| Inferred ISIC 2019 artefact labels (Bissoto et al.) | https://github.com/alceubissoto/artifact-generalization-skin (`isic_inferred_wocarcinoma.csv`, commit 54b20fb) | see the repository | `external_annotations/isic_inferred_wocarcinoma.csv` |
| ISIC 2019 metadata and thumbnails | ISIC Archive, https://www.isic-archive.com (fetched by the scripts) | CC BY-NC (Hospital Clínic de Barcelona), CC0 (others) | written to `isic2019/` |

`code/00_build_cohorts.py` reads these files and the public interface of the ISIC Archive and writes

* `isic2019/isic2019_source_metadata.csv` (archive metadata of all 25,331 ISIC 2019 training images),
* `isic2019/development_metadata.csv` (11,516 annotated ISIC 2019 images that are not part of HAM10000),
* `ham10000/ham10000_one_per_lesion.csv` (7,470 lesions),
* `ph2/ph2_metadata.csv` (200 images),
* `external_annotations/manual_artefact_annotations_isic2018_task1_2.csv`.

The order of rows in these files is the order of the embedding arrays written by
`code/00_extract_embeddings.py` to `embeddings/`.

## Reader data (`reader_review/`, tracked)

These files hold new annotations of released images made for this study; they contain no patient
data and no images.

* `hair_sample.csv`: the 200 development images of the first blinded reading, drawn by
  `code/27_blinded_reading.py` (50 per cell of diagnosis and DermArtifactDB hair label); `code` is the
  reading code shown to the reader, `hair` the DermArtifactDB label, `cluster` the lesion cluster.
* `hair_reading.csv`: the same rows with the first reader's answers at up to 1,024 pixels
  (`reader_hair`: hair anywhere in the frame; `reader_over`: hair over the lesion, empty where no hair
  was seen; yes, no or unsure).
* `second_reading.csv`: the second reader's answers for 100 of these images at 256 pixels, read
  without the first reader's answers and without the study hypothesis. `code` is the second reading's
  code, `code_first_reading` the code of the same image in `hair_sample.csv`, `label_hair` the
  DermArtifactDB label; `reader2_hair` (hair anywhere), `reader2_crossing` (hair crossing the lesion)
  and `reader2_emerging` (hair emerging from within the lesion) are yes, no or unsure, with `blank`
  where no box was ticked and `multiple` where more than one was; these answers are treated as
  missing. The reader is identified only by institution in the article. After the reading she reported
  that she had answered no where she took fine lines for skin markings (for example the ridges of acral
  skin); none of these images carries an acral diagnosis.
* `first_reader_256.csv`: the first reader's repeat reading of the same 100 images as the 256-pixel
  thumbnails, under new codes (`code`) and in a new order, with the second reader's three questions
  (`reader1_256_hair`, `reader1_256_crossing`, `reader1_256_emerging`: yes, no or unsure; `blank`
  where no hair was seen). `code_first_reading` links each row to `hair_sample.csv`.
* `second_reader_1024.csv`: the second reader's reading of the same 100 images at up to 1,024 pixels, in
  the second part of her form, under other codes (`code`) and in another order, with the same three questions
  (`reader2_1024_hair`, `reader2_1024_crossing`, `reader2_1024_emerging`: yes, no or unsure; `blank` where
  nothing was ticked, `multiple` where two answers were ticked; both treated as missing).
* `record_review.csv`: a dermatologist's review of two pairs of images with contradictory records and
  of melanomas recorded in children.

`code/30_reading_revision.py` computes the estimates, intervals and agreement reported in the
article from these files, including the comparison of each reader at 1,024 and 256 pixels and of the
two readers at each resolution.
