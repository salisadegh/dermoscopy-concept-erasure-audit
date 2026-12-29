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
