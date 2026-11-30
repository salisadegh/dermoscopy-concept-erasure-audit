"""
Expand the external OOD validation set from the n=800 stratified sample to the FULL
HAM10000 cohort, deduplicated to ONE IMAGE PER LESION (lesion_id) to preserve the
bootstrap CI's i.i.d. assumption -- HAM10000 has repeat images of the same lesion
(up to 6), which would otherwise inflate apparent sample size with correlated cases.
Keeps the first image_id per lesion_id (deterministic, no randomness needed since we
are not sub-sampling -- using the full deduplicated cohort).
"""
import pandas as pd
from pathlib import Path

OUT_DIR = Path("../data/ham10000")
MALIGNANT_DX = {"mel", "bcc", "akiec"}

meta = pd.read_csv(OUT_DIR / "HAM10000_metadata.tab", sep="\t", quotechar='"')
meta["malignant"] = meta["dx"].isin(MALIGNANT_DX).astype(int)

# one image per lesion: keep first occurrence (metadata order), sorted by image_id for determinism
meta_sorted = meta.sort_values("image_id").reset_index(drop=True)
full = meta_sorted.drop_duplicates(subset="lesion_id", keep="first").reset_index(drop=True)

print(f"Full HAM10000: {len(meta)} images, {meta['lesion_id'].nunique()} unique lesions")
print(f"One-image-per-lesion cohort: {len(full)} images")
print(full["dx"].value_counts())
print("malignant:", int(full["malignant"].sum()), "/ benign:", int((full["malignant"] == 0).sum()))
print(full["dataset"].value_counts())

full.to_csv(OUT_DIR / "ham10000_full.csv", index=False)
print("\nSaved ->", OUT_DIR / "ham10000_full.csv")
