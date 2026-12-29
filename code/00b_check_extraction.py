"""Stage 0. Check that 00_extract_embeddings.py reproduces the stored embeddings.

    python 00b_check_extraction.py [encoder ...]

The first 16 images of each cohort are embedded again and compared with the stored arrays.
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common as C

N = 16
ext = importlib.import_module("00_extract_embeddings")


@torch.no_grad()
def main(keys):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    rows = []
    for name, key in C.MODELS.items():
        if keys and key not in keys:
            continue
        run = ext.build(key)
        for cohort in ("isic", "ham", "ph2"):
            _, paths, out_tpl = ext.cohort_paths(cohort)
            stored = np.load(str(out_tpl).format(key=key))[:N].astype(np.float64)
            new = run([Image.open(p).convert("RGB") for p in paths[:N]]).cpu().numpy().astype(np.float64)
            cos = (stored * new).sum(axis=1) / (np.linalg.norm(stored, axis=1) * np.linalg.norm(new, axis=1))
            rows.append(dict(model=name, cohort=cohort, n_images=N, dimension=stored.shape[1],
                             max_abs_difference=float(np.abs(stored - new).max()),
                             max_abs_value=float(np.abs(stored).max()), min_cosine_similarity=float(cos.min())))
            print(rows[-1], flush=True)
        save(rows)                                        # after every encoder, so that a later failure loses nothing


def save(rows):
    path = C.TABLES / "extraction_check.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    order = {m: i for i, m in enumerate(C.MODELS)}
    new = new.sort_values("model", key=lambda s_: s_.map(order), kind="stable")
    new.to_csv(path, index=False)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
