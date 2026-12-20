"""Langkah 5: gabungkan semua jadi tabel sel x hari.  python -m src.features

ATURAN ANTI-BOCOR: semua fitur pada baris tanggal t hanya memakai data <= t.
Target y = ada hotspot pada t+1 .. t+HORIZON.
"""
import numpy as np
import pandas as pd

import config as C
from src import fwi

WEATHER_COLS = ["tmax", "rh_min", "wind_max", "rain", "vpd_max", "rain_7", "rain_14", "rain_30",
                "dry_days", "rain_60", "sm_top", "sm_deep", "sm_deep_chg30",
                "ffmc", "dmc", "dc", "isi", "bui", "fwi"]


def daily_weather(h):
    """Data per jam satu sel -> ringkasan harian + nilai jam 12 untuk FWI."""
    h = h.sort_values("time").dropna()
    day = h.time.dt.normalize()
    d = h.groupby(day).agg(tmax=("temperature_2m", "max"), rh_min=("relative_humidity_2m", "min"),
                           wind_max=("wind_speed_10m", "max"), rain=("precipitation", "sum"),
                           vpd_max=("vapour_pressure_deficit", "max"),
                           sm_top=("soil_moisture_0_to_7cm", "mean"),
                           sm_deep=("soil_moisture_28_to_100cm", "mean"))
    noon = h[h.time.dt.hour == 12].set_index(day[h.time.dt.hour == 12])
    # hujan 24 jam sampai jam 12: jam 13..23 kemarin ikut hari ini
    rain24 = h.groupby((h.time + pd.Timedelta(hours=11)).dt.normalize())["precipitation"].sum()
    d = d.join(noon[["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]], how="inner")
    d["rain24"] = rain24.reindex(d.index).fillna(0)
    d.index.name = "date"
    return d


def weather_features(d):
    d = d.copy()
    idx = pd.DataFrame(fwi.series(d.temperature_2m, d.relative_humidity_2m, d.wind_speed_10m, d.rain24),
                       index=d.index)
    for n in (7, 14, 30, 60):
        d[f"rain_{n}"] = d.rain.rolling(n, min_periods=n).sum()
    wet = (d.rain >= 1).cumsum()
    d["dry_days"] = (d.rain < 1).astype(int).groupby(wet).cumsum()
    d["sm_deep_chg30"] = d.sm_deep - d.sm_deep.shift(30)
    return d.join(idx)[WEATHER_COLS]


def gap_touched(dates, gap_days, horizon):
    """True untuk tanggal t yang jendela t+1..t+horizon-nya memuat hari bolong data."""
    gap = pd.DatetimeIndex(pd.to_datetime(list(gap_days)))
    dates = pd.DatetimeIndex(dates)
    touched = np.zeros(len(dates), dtype=bool)
    for k in range(1, horizon + 1):
        touched |= (dates + pd.Timedelta(days=k)).isin(gap)
    return touched


def hotspot_features(hot, cells, dates, gap_days=None):
    mat = (hot.pivot_table(index="date", columns="cell_id", values="hotspots", aggfunc="sum")
           .reindex(index=dates, columns=cells.cell_id).fillna(0))
    r7 = mat.rolling(7, min_periods=1).sum()
    pos = {(c.i, c.j): c.cell_id for c in cells.itertuples()}
    nb = {}
    for c in cells.itertuples():
        around = [pos[(c.i + a, c.j + b)] for a in (-1, 0, 1) for b in (-1, 0, 1)
                  if (a, b) != (0, 0) and (c.i + a, c.j + b) in pos]
        nb[c.cell_id] = r7[around].sum(axis=1)
    future = sum(mat.shift(-k) for k in range(1, C.HORIZON + 1))
    # label hanya sah kalau data hotspot sudah mencakup sampai t+HORIZON
    last = hot.date.max()
    future[future.index > last - pd.Timedelta(days=C.HORIZON)] = np.nan
    # hari bolong yang diketahui dari NASA (config.KNOWN_GAP_DAYS): "nol hotspot" di sana bukan "tidak ada api",
    # jadi label yang jendelanya menyentuh hari itu tidak dinilai. (Fitur hs_* pada dan sesudah hari bolong
    # ikut terlalu rendah; itu hanya memengaruhi beberapa hari di data uji 2026 dan tidak diubah.)
    gap_days = C.KNOWN_GAP_DAYS if gap_days is None else gap_days
    future[gap_touched(future.index, gap_days, C.HORIZON)] = np.nan
    parts = {"hs_today": mat, "hs_7": r7, "hs_30": mat.rolling(30, min_periods=1).sum(),
             "hs_nb_7": pd.DataFrame(nb), "y_count": future}
    out = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
    out.index.names = ["date", "cell_id"]
    return out.reset_index()


def build(cells, weather_by_cell, hot, peat, lag=None):
    lag = C.WEATHER_LAG_DAYS if lag is None else lag
    frames = []
    for cid, frame in weather_by_cell:
        # frame = data per jam (kolom "time") atau ringkasan harian hasil src.compact (indeks "date")
        daily = daily_weather(frame) if "time" in frame.columns else frame
        w = weather_features(daily)
        w = w.reindex(pd.date_range(w.index.min(), w.index.max(), name="date")).shift(lag)
        w["cell_id"] = cid
        frames.append(w.reset_index())
    weather = pd.concat(frames, ignore_index=True)
    dates = pd.date_range(C.WEATHER_START, C.END, name="date")
    panel = weather.merge(hotspot_features(hot, cells, dates), on=["cell_id", "date"])
    panel = panel.merge(peat, on="cell_id", how="left")
    angle = 2 * np.pi * panel.date.dt.dayofyear / 365.25
    panel["doy_sin"], panel["doy_cos"] = np.sin(angle), np.cos(angle)
    panel["y"] = (panel.y_count > 0).astype(float).where(panel.y_count.notna())
    return panel.dropna(subset=["rain_60", "sm_deep_chg30"]).reset_index(drop=True)


def read_weather(cells):
    """Per sel: data per jam kalau ada (diringkas di sini), kalau tidak ringkasan harian hasil src.compact."""
    need = pd.date_range(C.WEATHER_START, C.END)
    for cid in cells.cell_id:
        files = sorted((C.RAW / "weather").glob(f"{cid}_*.parquet"))
        compact = C.PROC / "weather_daily" / f"{cid}.parquet"
        if files:
            hourly = pd.concat(map(pd.read_parquet, files)).drop_duplicates("time", keep="last")
            missing = need.difference(hourly.time.dt.normalize())   # mis. unduhan baru setengah jalan
            frame = hourly
        elif compact.exists():
            frame = pd.read_parquet(compact).astype("float64")
            missing = need.difference(frame.index)
        else:
            raise SystemExit(f"Cuaca sel {cid} belum ada. Jalankan src.fetch_weather sampai selesai.")
        if len(missing):
            raise SystemExit(f"Cuaca sel {cid} kurang {len(missing)} hari (mulai {missing[0].date()}). "
                             "Jalankan src.fetch_weather sampai selesai.")
        yield cid, frame


def main():
    cells = pd.read_csv(C.PROC / "grid.csv")
    hot = pd.read_parquet(C.PROC / "hotspots.parquet")
    peat = pd.read_csv(C.PROC / "peat.csv")
    for lag, name in ((C.WEATHER_LAG_DAYS, "panel"), (5, "panel_lag5")):
        panel = build(cells, read_weather(cells), hot, peat, lag)
        panel.to_parquet(C.PROC / f"{name}.parquet", index=False)
        print(f"{name}: {len(panel):,} baris, {panel.cell_id.nunique()} sel, "
              f"{panel.date.min().date()} s/d {panel.date.max().date()}, positif {panel.y.mean():.1%}")


if __name__ == "__main__":
    main()
