"""Tahap 1 rencana v2: bandingkan himpunan fitur di VALIDASI 2024 (data uji tidak disentuh).
    python -m src.tahap1_fitur
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from src import metrics
from src.features_v2 import DROUGHT_NEW, HIST_NEW
from src.train import FULL, fit_lgbm, split

SETS = {"F0_v1": FULL, "F1_riwayat": FULL + HIST_NEW, "F2_kekeringan": FULL + DROUGHT_NEW,
        "F3_keduanya": FULL + HIST_NEW + DROUGHT_NEW}


def main():
    panel = pd.read_parquet(C.PROC / "panel_v2.parquet")
    train, val = split(panel, "latih"), split(panel, "validasi")
    assert "uji" not in str(val.date.max()) and val.date.max() < pd.Timestamp("2025-01-01")
    print(f"latih {len(train):,} | validasi {len(val):,}", flush=True)
    res = {}
    for name, cols in SETS.items():
        t0 = time.time()
        m = fit_lgbm(train, val, cols)
        p = m.predict_proba(val[cols])[:, 1]
        val["p"] = p
        res[name] = dict(n_fitur=len(cols), pr_auc=float(average_precision_score(val.y, p)),
                         roc_auc=float(roc_auc_score(val.y, p)), capture10=float(metrics.capture_at_k(val, "p", 10)),
                         pohon=int(m.best_iteration_ or m.n_estimators), detik=round(time.time() - t0))
        print(name, res[name], flush=True)
    (C.OUT / "tahap1_fitur_validasi.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
