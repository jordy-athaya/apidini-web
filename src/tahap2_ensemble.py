"""Tahap 2 rencana v2: latih enam model, susun ensemble, pilih di VALIDASI 2024 (data uji tidak disentuh).
    python -m src.tahap2_ensemble
Menyimpan model + susunan terpilih + threshold ke data/outputs_v2/ untuk tahap 3.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from src import metrics
from src.train import (FULL, BayesLogOdds, best_accuracy_threshold, fit_knn, fit_lgbm, fit_logistic,
                       fit_tree, split, thresholds)

OUT2 = C.DATA / "outputs_v2"
KELAS = {"knn", "bayes", "tree", "logreg"}     # model dari kelas (cek ke silabus)
ENSEMBLES = {
    "E1_semua_enam": ["ai", "rf", "logreg", "knn", "tree", "bayes"],
    "E2_tanpa_bayes": ["ai", "rf", "logreg", "knn", "tree"],
    "E3_lgbm_rf_knn": ["ai", "rf", "knn"],
    "E4_lgbm_knn": ["ai", "knn"],
    "E5_lgbm_rf_logreg": ["ai", "rf", "logreg"],
    "S_lgbm_saja": ["ai"],
}


def ensemble_score(df, members):
    return np.mean([df[f"p_{m}"].values for m in members], axis=0)


def silang_bulan(y, p, months):
    """Akurasi yang tidak optimistis: threshold dipilih di bulan ganjil, dinilai di bulan genap, dan sebaliknya."""
    correct = 0
    for odd in (True, False):
        pick = (months % 2 == 1) == odd
        thr = best_accuracy_threshold(y[pick], p[pick])
        correct += (((p[~pick] >= thr).astype(int)) == y[~pick]).sum()
    return correct / len(y)


def main():
    OUT2.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(C.PROC / "panel.parquet")      # fitur v1 (aturan tahap 1: F0 tetap dipakai)
    train, val = split(panel, "latih"), split(panel, "validasi")
    print(f"latih {len(train):,} | validasi {len(val):,}", flush=True)
    models = {
        "logreg": fit_logistic(train, FULL),
        "rf": RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1,
                                     random_state=C.SEED).fit(train[FULL], train.y),
        "knn": fit_knn(train, val, FULL),
        "tree": fit_tree(train, val, FULL),
        "bayes": BayesLogOdds().fit(train[FULL], train.y),
        "ai": fit_lgbm(train, val, FULL),
    }
    for n, m in models.items():
        val[f"p_{n}"] = m.predict_proba(val[FULL])[:, 1]
        print(n, "PR-AUC validasi", round(average_precision_score(val.y, val[f"p_{n}"]), 4), flush=True)
    y, months = val.y.values.astype(int), val.date.dt.month.values
    res = {}
    for name, members in ENSEMBLES.items():
        p = ensemble_score(val, members)
        val["p_tmp"] = p
        thr = best_accuracy_threshold(y, p)
        res[name] = dict(anggota=members, ada_model_kelas=bool(KELAS & set(members)),
                         pr_auc=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                         capture10=float(metrics.capture_at_k(val, "p_tmp", 10)),
                         ambang_akurasi=thr, akurasi_dalam_sampel=float(((p >= thr) == y).mean()),
                         akurasi_silang_bulan=float(silang_bulan(y, p, months)))
    res["_tebak_mayoritas_validasi"] = float(max(y.mean(), 1 - y.mean()))
    print(pd.DataFrame({k: v for k, v in res.items() if not k.startswith("_")}).T
          [["ada_model_kelas", "pr_auc", "roc_auc", "capture10", "akurasi_dalam_sampel", "akurasi_silang_bulan"]].round(4))
    print("tebak mayoritas validasi:", round(res["_tebak_mayoritas_validasi"], 4))
    # aturan pilih (rencana_v2.md): PR-AUC validasi tertinggi di antara E1-E5 (harus ada model kelas)
    cand = {k: v for k, v in res.items() if k.startswith("E") and v["ada_model_kelas"]}
    best = max(cand, key=lambda k: cand[k]["pr_auc"])
    print("TERPILIH:", best)
    res["_terpilih"] = best
    (OUT2 / "tahap2_ensemble_validasi.json").write_text(json.dumps(res, indent=2))
    joblib.dump(dict(models=models, terpilih=best, anggota=ENSEMBLES[best],
                     ambang_akurasi=res[best]["ambang_akurasi"]), OUT2 / "model_v2.pkl")
    val[[c for c in val.columns if c.startswith("p_")] + ["date", "cell_id", "y"]].to_parquet(
        OUT2 / "skor_validasi.parquet", index=False)


if __name__ == "__main__":
    main()
