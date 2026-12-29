"""Stage 2j. Calibration in HAM10000 with thumbnail embeddings (the main external analysis).

    python 25_external_calibration.py

Reads the HAM10000 thumbnail scores written by 13_external_artefacts.py (results/scores/<key>_hamthumb.npz;
probes and erasure fitted once on the whole development cohort) and writes
results/tables/calibration_external_thumbnails.csv: Brier score, expected calibration error, and the
intercept and slope of logistic recalibration, overall and outside the MoleMax series, with 95%
intervals from 2,000 lesion resamples.
"""
import numpy as np
import pandas as pd

import common as C


def stat(r, name, pt, bt):
    r[name] = float(pt)
    r[f"{name}_lo"], r[f"{name}_hi"] = (float(v) for v in np.percentile(bt, [2.5, 97.5]))


def main():
    ham = C.load_ham()
    rows = []
    for name, key in C.MODELS.items():
        d = np.load(C.SCORES / f"{key}_hamthumb.npz")
        for subset, m in (("all", ham.keep), ("outside MoleMax", ham.keep & (ham.source != "vidir_molemax"))):
            y = ham.y_mel[m]
            W = C.iid_weights(int(m.sum()))
            one = np.ones((1, len(y)), dtype=np.int16)
            r = dict(model=name, subset=subset, n=int(m.sum()), prevalence=float(y.mean()))
            for a in ("B", "C"):
                p = d[f"ham_{a}"][m]
                stat(r, f"brier_{a}", C.w_brier(y, p, one)[0], C.w_brier(y, p, W))
                stat(r, f"ece_{a}", C.w_ece(y, p, one)[0], C.w_ece(y, p, W))
                ip, sp = C.w_calibration(y, p, one)
                ib, sb = C.w_calibration(y, p, W)
                stat(r, f"intercept_{a}", ip[0], ib)
                stat(r, f"slope_{a}", sp[0], sb)
                r[f"mean_predicted_{a}"] = float(p.mean())
            rows.append(r)
    pd.DataFrame(rows).to_csv(C.TABLES / "calibration_external_thumbnails.csv", index=False)
    print(pd.DataFrame(rows)[["model", "subset", "prevalence", "mean_predicted_B", "intercept_B", "slope_B", "ece_B"]].round(3).to_string())


if __name__ == "__main__":
    main()
