"""Tahap 3 rencana v2: UJI AKHIR (data uji 2025 dan 2026 dibuka untuk kedua kalinya, dan ini yang terakhir).

    python -m src.tahap3_uji

Hanya memakai model dan susunan yang sudah dikunci di tahap 2 (docs/rencana_v2.md, Tambahan B):
model utama "ai" = rata-rata peluang LightGBM + KNN. Tidak ada yang dilatih ulang selain pembanding sederhana
(persistence, FWI) dan model ablasi LightGBM, yang hasilnya sama persis dengan versi 1 karena seed tetap.
"""
import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.tree import export_text

import config as C
from src import metrics
from src.ensemble import MeanEnsemble
from src.train import (FEATURE_SETS, FULL, add_level, add_scores, best_accuracy_threshold, fit_lgbm,
                       fit_logistic, split, thresholds)

OUT2 = C.DATA / "outputs_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paksa", action="store_true")
    ap.add_argument("--coba", action="store_true", help="hanya data validasi, hasil ke outputs_v2/coba (uji TIDAK dibuka)")
    args = ap.parse_args()
    out = OUT2 / "coba" if args.coba else OUT2
    out.mkdir(parents=True, exist_ok=True)
    log = OUT2 / "log_buka_data_uji_v2.txt"
    if log.exists() and not args.paksa and not args.coba:
        raise SystemExit("Data uji sudah dibuka untuk versi 2 (log_buka_data_uji_v2.txt). Tidak diulang.")
    # model_v2.pkl mencatat "terpilih" = E5 (aturan lama di tahap 2). Aturan yang berlaku sekarang adalah
    # Tambahan B di docs/rencana_v2.md: E4 (LightGBM + KNN). Hanya modelnya yang dipakai dari berkas itu.
    m = joblib.load(OUT2 / "model_v2.pkl")["models"]
    panel = pd.read_parquet(C.PROC / "panel.parquet")
    panel["persist_score"] = np.log1p(panel.hs_7 + panel.hs_30 / 10000)
    train, val = split(panel, "latih"), split(panel, "validasi")
    ens = MeanEnsemble([m["ai"], m["knn"]], names=["lightgbm", "knn"])
    models = {
        "persistence": (fit_logistic(train, ["persist_score"]), ["persist_score"]),
        "fwi": (fit_logistic(train, ["fwi"]), ["fwi"]),
        "logreg": (m["logreg"], FULL), "rf": (m["rf"], FULL), "knn": (m["knn"], FULL),
        "tree": (m["tree"], FULL), "bayes": (m["bayes"], FULL),
        "lgbm": (m["ai"], FULL),
        "ai": (ens, FULL),                  # model utama versi 2
    }
    ablation = {n: (fit_lgbm(train, val, cols), cols) for n, cols in FEATURE_SETS.items()
                if n != "C_plus_hidrologi_gambut"}
    ablation["C_plus_hidrologi_gambut"] = models["lgbm"]
    lag5 = pd.read_parquet(C.PROC / "panel_lag5.parquet")
    lag_model = fit_lgbm(split(lag5, "latih"), split(lag5, "validasi"), FULL)

    val = add_scores(val, models)
    thr = {n: thresholds(val.y, val[f"p_{n}"]) for n in models}
    thr_acc = {n: best_accuracy_threshold(val.y.values, val[f"p_{n}"].values) for n in models}
    report, preds = {}, []
    for s in (["validasi"] if args.coba else ["validasi", "uji_2025", "uji_2026"]):
        df = split(panel, s)
        df = add_level(add_scores(df, models), *thr["ai"])
        rep = {"model": {n: metrics.summary(df, f"p_{n}", thr[n][1], thr_acc[n]) for n in models}}
        rep["ablasi"] = {}
        for n, (mod, cols) in ablation.items():
            df["p_tmp"] = mod.predict_proba(df[cols])[:, 1]
            rep["ablasi"][n] = dict(pr_auc=float(average_precision_score(df.y, df.p_tmp)),
                                    capture10=metrics.capture_at_k(df, "p_tmp", 10))
        d5 = split(lag5, s)
        d5["p_tmp"] = lag_model.predict_proba(d5[FULL])[:, 1]
        rep["ablasi"]["C_cuaca_telat_5_hari"] = dict(pr_auc=float(average_precision_score(d5.y, d5.p_tmp)),
                                                    capture10=metrics.capture_at_k(d5, "p_tmp", 10))
        rep["selisih_ai_vs_persistence_95"] = metrics.bootstrap_diff(df, "p_ai", "p_persistence")
        rep["selisih_ai_vs_fwi_95"] = metrics.bootstrap_diff(df, "p_ai", "p_fwi")
        rep["selisih_ai_vs_lgbm_95"] = metrics.bootstrap_diff(df, "p_ai", "p_lgbm")
        rep["lead_time"] = metrics.lead_time(df)
        rep["ambang_ai"] = dict(rendah_sedang=thr["ai"][0], tinggi_f1=thr["ai"][1], akurasi=thr_acc["ai"])
        report[s] = rep
        preds.append(df.drop(columns="p_tmp").assign(split=s))
        print(f"\n=== {s} ===")
        print(pd.DataFrame(rep["model"]).T[["pr_auc", "accuracy", "accuracy_ambang_akurasi",
                                            "accuracy_tebak_mayoritas", "capture@10"]].round(3), flush=True)

    pd.concat(preds).to_parquet(out / "predictions.parquet", index=False)
    report["_meta"] = dict(model_utama="rata-rata peluang LightGBM + KNN (E4)", dibuka=f"{datetime.now():%Y-%m-%d %H:%M}",
                           catatan="ablasi memakai LightGBM saja")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "aturan_decision_tree.txt").write_text(export_text(m["tree"], feature_names=FULL, max_depth=3))
    joblib.dump(dict(model=ens, explainer=m["ai"], features=FULL, low=thr["ai"][0], high=thr["ai"][1]),
                out / "model.pkl", compress=3)
    if not args.coba:
        with open(log, "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} data uji dibuka (versi 2, kedua kalinya; ensemble LightGBM+KNN)\n")
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
