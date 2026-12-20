"""Atur ulang tingkat Rendah/Sedang/Tinggi untuk tampilan website (versi 2).   python -m src.tingkat_v2

Aturan (dipilih di data VALIDASI saja):
  Rendah/Sedang : batas lama, 90% kejadian validasi ada di Sedang atau Tinggi (config.LOW_LEVEL_RECALL).
  Sedang/Tinggi : peluang terendah yang membuat paling sedikit 70% tanda "Tinggi" di validasi terbukti
                  ada titik panas (config.HIGH_LEVEL_PRECISION). Dulu memakai titik F1-terbaik (peluang 0,28),
                  yang membuat sampai 94% kotak berwarna merah pada hari puncak kebakaran.
Ini hanya mengubah warna di peta dan hitungan "peringatan dini". PR-AUC, akurasi, dan Capture@k tidak berubah.
"""
import json

import joblib
import numpy as np
import pandas as pd

import config as C
from src import metrics

OUT2 = C.DATA / "outputs_v2"


def pilih_ambang_tinggi(y, p, precision):
    cand = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 1000)))
    ok = [t for t in cand if y[p >= t].mean() >= precision]
    return float(min(ok))


def main():
    pred = pd.read_parquet(OUT2 / "predictions.parquet")
    report = json.loads((OUT2 / "metrics.json").read_text())
    val = pred[pred.split == "validasi"]
    low = report["validasi"]["ambang_ai"]["rendah_sedang"]
    high = pilih_ambang_tinggi(val.y.values, val.p_ai.values, C.HIGH_LEVEL_PRECISION)
    pred["level"] = np.where(pred.p_ai >= high, "Tinggi", np.where(pred.p_ai >= low, "Sedang", "Rendah"))
    for s in ("validasi", "uji_2025", "uji_2026"):
        d = pred[pred.split == s]
        report[s]["lead_time"] = metrics.lead_time(d)
        # batas longgar = titik F1-terbaik di validasi (dipakai di versi 1): lebih banyak kejadian terperingatkan, presisi lebih rendah
        f1 = report[s]["ambang_ai"]["tinggi_f1"]
        longgar = d.assign(level=np.where(d.p_ai >= f1, "Tinggi", "Sedang"))
        report[s]["lead_time"]["longgar"] = dict(metrics.lead_time(longgar), ambang=f1)
        report[s]["ambang_ai"]["tinggi_tampilan"] = high
        hi = d.level == "Tinggi"
        report[s]["tingkat_tinggi"] = dict(porsi_kotak=float(hi.mean()), terbukti=float(d.y[hi].mean()),
                                           kejadian_tertangkap=float(hi[d.y == 1].mean()))
        print(s, report[s]["tingkat_tinggi"], report[s]["lead_time"])
    pred.to_parquet(OUT2 / "predictions.parquet", index=False)
    (OUT2 / "metrics.json").write_text(json.dumps(report, indent=2))
    bundle = joblib.load(OUT2 / "model.pkl")
    bundle["low"], bundle["high"] = low, high
    joblib.dump(bundle, OUT2 / "model.pkl", compress=3)
    print(f"Rendah < {low:.3f} <= Sedang < {high:.3f} <= Tinggi")


if __name__ == "__main__":
    main()
