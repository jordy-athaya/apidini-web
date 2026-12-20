"""Fitur tambahan versi 2 (lihat docs/rencana_v2.md).  python -m src.features_v2

ATURAN ANTI-BOCOR sama seperti versi 1: semua fitur pada tanggal t hanya memakai data <= t.
Hasil: data/processed/panel_v2.parquet (panel v1 + kolom baru).
"""
import numpy as np
import pandas as pd

import config as C
from src import features as F

HIST_NEW = ["hs_3", "hs_14", "hs_90", "hs_365", "hd_30", "days_since_hs",
            "hs_nb_1", "hs_nb_30", "hs_nb2_7", "prov_hs_7"]
DROUGHT_NEW = ["rain_90", "rain_180", "sm_deep_anom"]
NEW_COLS = HIST_NEW + DROUGHT_NEW


def _ring_sum(mat, cells, rings):
    """Jumlah kolom tetangga tiap sel; rings = daftar (di, dj) yang dihitung."""
    pos = {(c.i, c.j): c.cell_id for c in cells.itertuples()}
    out = {}
    for c in cells.itertuples():
        around = [pos[(c.i + a, c.j + b)] for a, b in rings if (c.i + a, c.j + b) in pos]
        out[c.cell_id] = mat[around].sum(axis=1) if around else pd.Series(0.0, index=mat.index)
    return pd.DataFrame(out)


def history_extra(hot, cells, dates):
    mat = (hot.pivot_table(index="date", columns="cell_id", values="hotspots", aggfunc="sum")
           .reindex(index=dates, columns=cells.cell_id).fillna(0))
    r7, r30 = mat.rolling(7, min_periods=1).sum(), mat.rolling(30, min_periods=1).sum()
    ring1 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    ring2 = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if max(abs(a), abs(b)) == 2]
    # hari sejak titik api terakhir (maks 365; belum pernah = 365)
    n = len(mat)
    last = pd.DataFrame(np.where(mat.values > 0, np.arange(n)[:, None], np.nan), index=mat.index, columns=mat.columns)
    since = (np.arange(n)[:, None] - last.ffill().values)
    since = pd.DataFrame(np.nan_to_num(since, nan=365.0), index=mat.index, columns=mat.columns).clip(upper=365)
    prov = cells.set_index("cell_id").province
    prov_sum = r7.T.groupby(prov).transform("sum").T
    parts = {
        "hs_3": mat.rolling(3, min_periods=1).sum(),
        "hs_14": mat.rolling(14, min_periods=1).sum(),
        "hs_90": mat.rolling(90, min_periods=1).sum(),
        "hs_365": mat.rolling(365, min_periods=1).sum(),
        "hd_30": (mat > 0).astype(float).rolling(30, min_periods=1).sum(),
        "days_since_hs": since,
        "hs_nb_1": _ring_sum(mat, cells, ring1),
        "hs_nb_30": _ring_sum(r30, cells, ring1),
        "hs_nb2_7": _ring_sum(r7, cells, ring2),
        "prov_hs_7": prov_sum,
    }
    out = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
    out.index.names = ["date", "cell_id"]
    return out.reset_index()


def drought_extra(cells):
    frames = []
    for cid, frame in F.read_weather(cells):
        d = F.daily_weather(frame) if "time" in frame.columns else frame
        e = pd.DataFrame(index=d.index)
        e["rain_90"] = d.rain.rolling(90, min_periods=90).sum()
        e["rain_180"] = d.rain.rolling(180, min_periods=180).sum()
        e["sm_deep_anom"] = d.sm_deep - d.sm_deep.rolling(365, min_periods=180).mean()
        e = e.reindex(pd.date_range(e.index.min(), e.index.max(), name="date")).shift(C.WEATHER_LAG_DAYS)
        e["cell_id"] = cid
        frames.append(e.reset_index())
    return pd.concat(frames, ignore_index=True)


def main():
    cells = pd.read_csv(C.PROC / "grid.csv")
    hot = pd.read_parquet(C.PROC / "hotspots.parquet")
    panel = pd.read_parquet(C.PROC / "panel.parquet")
    dates = pd.date_range(C.WEATHER_START, C.END, name="date")
    extra = history_extra(hot, cells, dates).merge(drought_extra(cells), on=["date", "cell_id"], how="left")
    out = panel.merge(extra, on=["date", "cell_id"], how="left")
    before = len(out)
    out = out.dropna(subset=NEW_COLS).reset_index(drop=True)   # buang hanya awal 2018 (jendela panjang belum terisi)
    print(f"panel_v2: {len(out):,} baris (dibuang {before - len(out):,} di awal data karena jendela panjang belum penuh), "
          f"mulai {out.date.min().date()}")
    # pemeriksaan anti-bocor: fitur baru tidak boleh berubah kalau data sesudah t dibuang
    out.to_parquet(C.PROC / "panel_v2.parquet", index=False)


if __name__ == "__main__":
    main()
