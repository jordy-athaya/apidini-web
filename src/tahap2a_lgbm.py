"""Tambahan A rencana v2: pengaturan LightGBM yang lebih luas + bobot data baru. VALIDASI saja.
    python -m src.tahap2a_lgbm
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import config as C
from src.train import FULL, _eval_kwargs, split

BASE_V1 = 0.6626          # PR-AUC validasi LightGBM v1 (tahap2_ensemble_validasi.json, "S_lgbm_saja")
MIN_GAIN = 0.005


def fit(train, val, params, weight=None):
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, subsample=0.8, subsample_freq=1,
                           random_state=C.SEED, verbosity=-1, **params)
    m.fit(train[FULL], train.y, sample_weight=weight, eval_metric="average_precision",
          **_eval_kwargs(val[FULL], val.y), callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return m, float(average_precision_score(val.y, m.predict_proba(val[FULL])[:, 1]))


def main():
    panel = pd.read_parquet(C.PROC / "panel.parquet")
    train, val = split(panel, "latih"), split(panel, "validasi")
    rng = np.random.default_rng(C.SEED)
    grid = [dict(num_leaves=int(rng.choice([7, 15, 31])), min_child_samples=int(rng.choice([300, 1000, 3000])),
                 reg_lambda=float(rng.choice([0, 10, 50])), colsample_bytree=float(rng.choice([0.5, 0.8])))
            for _ in range(16)]
    res = []
    for p in grid:
        t0 = time.time()
        m, s = fit(train, val, p)
        res.append(dict(params=p, pr_auc=s, pohon=int(m.best_iteration_), detik=round(time.time() - t0)))
        print(res[-1], flush=True)
    best = max(res, key=lambda r: r["pr_auc"])
    print("terbaik tanpa bobot:", best, flush=True)
    age = (train.date.max() - train.date).dt.days.values / 365.25
    out = dict(tanpa_bobot=res, terbaik=best, bobot={})
    for half in (3.0, 1.5):
        m, s = fit(train, val, best["params"], weight=0.5 ** (age / half))
        out["bobot"][f"paruh_waktu_{half}_tahun"] = dict(pr_auc=s, pohon=int(m.best_iteration_))
        print("bobot", half, s, flush=True)
    top = max([best["pr_auc"]] + [v["pr_auc"] for v in out["bobot"].values()])
    out["pr_auc_terbaik"], out["selisih_dari_v1"] = top, top - BASE_V1
    out["dipakai"] = bool(top - BASE_V1 >= MIN_GAIN)
    print(f"PR-AUC terbaik {top:.4f}, selisih dari v1 {top - BASE_V1:+.4f}, dipakai: {out['dipakai']}")
    (C.DATA / "outputs_v2" / "tahap2a_lgbm_validasi.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
