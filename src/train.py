"""Langkah 6: latih dan evaluasi.

    python -m src.train          # latih + lihat hasil VALIDASI (boleh diulang-ulang)
    python -m src.train --uji    # buka data UJI 2025 & 2026 (lakukan SEKALI, setelah desain final)
"""
import argparse
import inspect
import json
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import config as C
from src import metrics

HISTORY = ["hs_today", "hs_7", "hs_30", "hs_nb_7", "doy_sin", "doy_cos"]
WEATHER = ["tmax", "rh_min", "wind_max", "rain", "vpd_max", "rain_7", "rain_14", "rain_30", "dry_days"]
HYDRO = ["rain_60", "sm_top", "sm_deep", "sm_deep_chg30", "peat1", "peat2",
         "ffmc", "dmc", "dc", "isi", "bui", "fwi"]
FEATURE_SETS = {"A_riwayat_api": HISTORY, "B_plus_cuaca": HISTORY + WEATHER,
                "C_plus_hidrologi_gambut": HISTORY + WEATHER + HYDRO}
FULL = FEATURE_SETS["C_plus_hidrologi_gambut"]


def split(panel, name):
    start, end = map(pd.Timestamp, C.SPLITS[name])
    if name != "uji_2026":
        end -= pd.Timedelta(days=C.PURGE_DAYS)
    return panel[panel.date.between(start, end) & panel.y.notna()].copy()


# LightGBM >= 4.7 mengganti eval_set dengan eval_X/eval_y (eval_set masih jalan tetapi memberi peringatan).
# Hasilnya sama; versi lama (4.3-4.6) tetap memakai eval_set.
_NEW_EVAL_API = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters


def _eval_kwargs(X, y):
    return dict(eval_X=X, eval_y=y) if _NEW_EVAL_API else dict(eval_set=[(X, y)])


def fit_lgbm(train, val, cols):
    best = None
    # tanpa class_weight="balanced": itu menggelembungkan angka yang di dashboard disebut "peluang"
    for leaves in (15, 31, 63):
        for child in (100, 500):
            m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=leaves,
                                   min_child_samples=child, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, random_state=C.SEED, verbosity=-1)
            m.fit(train[cols], train.y, eval_metric="average_precision", **_eval_kwargs(val[cols], val.y),
                  callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
            score = average_precision_score(val.y, m.predict_proba(val[cols])[:, 1])
            if best is None or score > best[0]:
                best = (score, m)
    return best[1]


def log_hotspot(X):
    """Jumlah hotspot sangat miring (0 sampai ratusan/ribuan). Tanpa log, peluang logistic bisa
    mentok di 1.0 untuk banyak sel, sehingga peringkatnya seri dan pembanding jadi dirugikan."""
    X = X.copy()
    cols = [c for c in X.columns if c.startswith("hs_")]
    X[cols] = np.log1p(X[cols])
    return X


def fit_logistic(train, cols):
    model = make_pipeline(FunctionTransformer(log_hotspot), StandardScaler(), LogisticRegression(max_iter=3000))
    return model.fit(train[cols], train.y)


class BayesLogOdds:
    """Naive Bayes (aturan Bayes, sesi 9-10) yang peluangnya tidak mentok di 0 atau 1.

    GaussianNB sering memberi peluang 0.0000 atau 1.0000 sehingga banyak kotak seri peringkatnya.
    Di sini peringkat memakai log-odds yang sama persis urutannya dengan peluang Bayes, lalu
    dipadatkan dengan sigmoid supaya tetap berupa angka 0 sampai 1. Angkanya BUKAN peluang
    yang terkalibrasi; hanya dipakai untuk mengurutkan dan memilih ambang.
    """

    def __init__(self):
        self.model = make_pipeline(FunctionTransformer(log_hotspot), StandardScaler(), GaussianNB())

    def fit(self, X, y):
        self.model.fit(X, y)
        self.scale_ = float(np.std(self._odds(X))) or 1.0
        return self

    def _odds(self, X):
        log_p = self.model.predict_log_proba(X)
        return log_p[:, 1] - log_p[:, 0]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.clip(self._odds(X) / self.scale_, -30, 30)))
        return np.column_stack([1 - p, p])


KNN_TRAIN_ROWS = 150_000   # KNN menghitung jarak ke semua data latih; contoh acak menjaga waktu wajar


def fit_knn(train, val, cols):
    """K-Nearest Neighbor (sesi 22): jarak Euclidean, tetangga lebih dekat lebih berpengaruh.
    k dipilih di data validasi. Data diskalakan dulu supaya satuan (mm hujan vs jumlah titik) adil."""
    sample = train.sample(min(len(train), KNN_TRAIN_ROWS), random_state=C.SEED)
    check = val.sample(min(len(val), 20_000), random_state=C.SEED)
    best = None
    for k in (15, 51, 151):   # ganjil, seperti di materi
        m = make_pipeline(FunctionTransformer(log_hotspot), StandardScaler(),
                          KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1))
        m.fit(sample[cols], sample.y)
        score = average_precision_score(check.y, m.predict_proba(check[cols])[:, 1])
        if best is None or score > best[0]:
            best = (score, m)
    return best[1]


def fit_tree(train, val, cols):
    """Decision Tree (sesi 21): aturan JIKA-MAKA, dipilih dengan information gain (entropy).
    Kedalaman pohon dipilih di data validasi."""
    best = None
    for depth in (3, 5, 8, 12):
        m = DecisionTreeClassifier(criterion="entropy", max_depth=depth, min_samples_leaf=200,
                                   random_state=C.SEED).fit(train[cols], train.y)
        score = average_precision_score(val.y, m.predict_proba(val[cols])[:, 1])
        if best is None or score > best[0]:
            best = (score, m)
    return best[1]


def thresholds(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    high = float(thr[f1.argmax()])
    low = float(thr[rec[:-1] >= C.LOW_LEVEL_RECALL].max())
    return min(low, high), high


def best_accuracy_threshold(y, p):
    """Ambang dengan akurasi tertinggi di validasi (pembanding ambang F1-optimal)."""
    cand = np.unique(np.quantile(p, np.linspace(0.01, 0.999, 400)))
    acc = [((p >= t).astype(int) == y).mean() for t in cand]
    return float(cand[int(np.argmax(acc))])


def add_scores(df, models):
    for name, (m, cols) in models.items():
        df[f"p_{name}"] = m.predict_proba(df[cols])[:, 1]
    return df


def add_level(df, low, high):
    df["level"] = np.where(df.p_ai >= high, "Tinggi", np.where(df.p_ai >= low, "Sedang", "Rendah"))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uji", action="store_true")
    ap.add_argument("--paksa", action="store_true",
                    help="izinkan menimpa hasil sesudah data uji pernah dibuka (dicatat di log)")
    args = ap.parse_args()
    log_uji = C.OUT / "log_buka_data_uji.txt"
    if log_uji.exists() and not args.paksa:
        raise SystemExit(
            "Data uji SUDAH pernah dibuka (lihat log_buka_data_uji.txt). Menjalankan ulang akan menimpa "
            "hasil ujian akhir dan memberi kesempatan mengubah model sambil melihat hasil uji. "
            "Kalau memang perlu (misalnya program berhenti di tengah), tambahkan --paksa dan catat alasannya.")
    C.OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(C.PROC / "panel.parquet")
    panel["persist_score"] = np.log1p(panel.hs_7 + panel.hs_30 / 10000)   # hs_30 hanya pemecah seri
    train, val = split(panel, "latih"), split(panel, "validasi")
    assert train.date.max() + pd.Timedelta(days=C.HORIZON) < val.date.min(), "kebocoran latih->validasi"
    print(f"latih {len(train):,} | validasi {len(val):,} | positif latih {train.y.mean():.1%}")

    # Semua pembanding diperlakukan SAMA: skor -> probabilitas (dipelajari di latih) -> ambang di validasi
    models = {
        "persistence": (fit_logistic(train, ["persist_score"]), ["persist_score"]),
        "fwi": (fit_logistic(train, ["fwi"]), ["fwi"]),
        "logreg": (fit_logistic(train, FULL), FULL),
        # Random Forest dijanjikan di proposal; ikut diadu dengan bahan yang sama
        "rf": (RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1,
                                      random_state=C.SEED).fit(train[FULL], train.y), FULL),
        # KNN (sesi 22) dan Decision Tree (sesi 21) cocok dengan materi; Naive Bayes bertumpu pada sesi 9-10;
        # diadu dengan bahan yang sama
        "knn": (fit_knn(train, val, FULL), FULL),
        "tree": (fit_tree(train, val, FULL), FULL),
        "bayes": (BayesLogOdds().fit(train[FULL], train.y), FULL),
        "ai": (fit_lgbm(train, val, FULL), FULL),
    }
    ablation_models = {n: (fit_lgbm(train, val, cols), cols) for n, cols in FEATURE_SETS.items()
                       if n != "C_plus_hidrologi_gambut"}
    ablation_models["C_plus_hidrologi_gambut"] = models["ai"]
    lag_path = C.PROC / "panel_lag5.parquet"
    lag5 = pd.read_parquet(lag_path) if lag_path.exists() else None
    lag_model = fit_lgbm(split(lag5, "latih"), split(lag5, "validasi"), FULL) if lag5 is not None else None

    val = add_scores(val, models)
    thr = {n: thresholds(val.y, val[f"p_{n}"]) for n in models}
    thr_acc = {n: best_accuracy_threshold(val.y.values, val[f"p_{n}"].values) for n in models}
    names = ["validasi"] + (["uji_2025", "uji_2026"] if args.uji else [])
    report, preds = {}, []
    for s in names:
        df = split(panel, s)
        if df.empty:
            print(f"{s}: tidak ada data, dilewati")
            continue
        df = add_level(add_scores(df, models), *thr["ai"])
        rep = {"model": {n: metrics.summary(df, f"p_{n}", thr[n][1], thr_acc[n]) for n in models}}
        rep["ablasi"] = {}
        for n, (m, cols) in ablation_models.items():
            df["p_tmp"] = m.predict_proba(df[cols])[:, 1]
            rep["ablasi"][n] = dict(pr_auc=float(average_precision_score(df.y, df.p_tmp)),
                                    capture10=metrics.capture_at_k(df, "p_tmp", 10))
        if lag_model is not None:
            d5 = split(lag5, s)
            d5["p_tmp"] = lag_model.predict_proba(d5[FULL])[:, 1]
            rep["ablasi"]["C_cuaca_telat_5_hari"] = dict(pr_auc=float(average_precision_score(d5.y, d5.p_tmp)),
                                                        capture10=metrics.capture_at_k(d5, "p_tmp", 10))
        rep["selisih_ai_vs_persistence_95"] = metrics.bootstrap_diff(df, "p_ai", "p_persistence")
        rep["selisih_ai_vs_fwi_95"] = metrics.bootstrap_diff(df, "p_ai", "p_fwi")
        rep["lead_time"] = metrics.lead_time(df)
        report[s] = rep
        preds.append(df.drop(columns="p_tmp").assign(split=s))
        print(f"\n=== {s} ===")
        print(pd.DataFrame(rep["model"]).T[["pr_auc", "recall", "precision", "accuracy",
                                            "accuracy_tebak_mayoritas", "capture@10"]].round(3))

    pd.concat(preds).to_parquet(C.OUT / "predictions.parquet", index=False)
    (C.OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    (C.OUT / "aturan_decision_tree.txt").write_text(
        export_text(models["tree"][0], feature_names=FULL, max_depth=3))
    joblib.dump(dict(model=models["ai"][0], features=FULL, low=thr["ai"][0], high=thr["ai"][1]),
                C.OUT / "model.pkl")
    if args.paksa and not args.uji and log_uji.exists():
        print("PERINGATAN: hasil ujian akhir tertimpa versi hanya-validasi karena --paksa. "
              "Jalankan `python -m src.train --uji --paksa` lagi untuk memulihkannya.")
        with open(log_uji, "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} --paksa tanpa --uji: hasil ujian akhir tertimpa\n")
    if args.uji:
        with open(log_uji, "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} data uji dibuka" + (" (--paksa)" if args.paksa else "") + "\n")
    print(f"\nTersimpan di {C.OUT}")


if __name__ == "__main__":
    main()
