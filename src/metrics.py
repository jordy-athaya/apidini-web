"""Metrik: yang paling penting untuk presentasi adalah Capture@k."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config as C


def capture_at_k(df, score, k, by=("date",)):
    """Dari semua hotspot yang akan muncul, berapa bagian ada di k sel pilihan tiap hari?"""
    by = list(by)
    ordered = df.sort_values(by + [score, "cell_id"], ascending=[True] * len(by) + [False, True])
    top = ordered.groupby(by).head(k)
    total = df.y_count.sum()
    return float(top.y_count.sum() / total) if total else float("nan")


def summary(df, score, threshold, acc_threshold=None):
    y, pred = df.y.astype(int), (df[score] >= threshold).astype(int)
    out = dict(prevalensi=y.mean(), pr_auc=average_precision_score(y, df[score]),
               roc_auc=roc_auc_score(y, df[score]) if y.nunique() > 1 else float("nan"),
               recall=recall_score(y, pred, zero_division=0),
               precision=precision_score(y, pred, zero_division=0),
               macro_f1=f1_score(y, pred, average="macro", zero_division=0),
               accuracy=accuracy_score(y, pred),
               balanced_accuracy=balanced_accuracy_score(y, pred),
               accuracy_tebak_mayoritas=max(y.mean(), 1 - y.mean()))
    if acc_threshold is not None:   # ambang yang dipilih di validasi demi akurasi tertinggi
        out["accuracy_ambang_akurasi"] = accuracy_score(y, (df[score] >= acc_threshold).astype(int))
    n_cells = df.cell_id.nunique()
    for k in C.K_LIST:
        out[f"capture@{k}"] = capture_at_k(df, score, k)
        out[f"acak@{k}"] = min(1.0, k / n_cells)
    return {k: float(v) for k, v in out.items()}


def bootstrap_diff(df, score_a, score_b, k=10, n=300):
    """Selang 95% selisih (A - B), diacak per BLOK MINGGU karena hari berdekatan tidak independen."""
    rng = np.random.default_rng(C.SEED)
    week = df.date.dt.to_period("W")
    blocks = [g for _, g in df.groupby(week)]
    diffs = {"pr_auc": [], f"capture@{k}": []}
    for _ in range(n):
        picked = rng.integers(0, len(blocks), len(blocks))
        # "draw" membuat minggu yang terpilih dua kali tetap dihitung sebagai hari terpisah
        s = pd.concat([blocks[i].assign(draw=j) for j, i in enumerate(picked)], ignore_index=True)
        if s.y.nunique() < 2:
            continue
        diffs["pr_auc"].append(average_precision_score(s.y, s[score_a]) - average_precision_score(s.y, s[score_b]))
        diffs[f"capture@{k}"].append(capture_at_k(s, score_a, k, by=["draw", "date"])
                                     - capture_at_k(s, score_b, k, by=["draw", "date"]))
    return {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in diffs.items() if v}


def lead_time(df, level_col="level", quiet_days=14):
    """Untuk api 'baru' (14 hari sebelumnya sepi): berapa hari sebelumnya sudah diberi status Tinggi?"""
    leads = []
    for _, g in df.sort_values("date").groupby("cell_id"):
        g = g.set_index("date")
        hs, level = g.hs_today, g[level_col]
        prior = hs.rolling(quiet_days, min_periods=quiet_days).sum().shift(1)
        for day in g.index[(hs > 0) & (prior == 0)]:
            lead = 0
            for back in range(C.HORIZON, 0, -1):
                if level.get(day - pd.Timedelta(days=back)) == "Tinggi":
                    lead = back
                    break
            leads.append(lead)
    s = pd.Series(leads, dtype=float)
    return dict(kejadian_baru=int(len(s)),
                diperingatkan=float((s > 0).mean()) if len(s) else None,
                median_hari=float(s[s > 0].median()) if (s > 0).any() else None)
