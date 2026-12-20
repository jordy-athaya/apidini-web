"""Ringkas cuaca per jam jadi harian supaya file kecil (muat dikirim lewat chat).

    python -m src.compact                              # semua sel
    python -m src.compact --provinsi "Kalimantan Selatan"

Hasilnya data/processed/weather_daily/<sel>.parquet. src.features membaca file ini kalau data per jam
tidak ada, dan angkanya sama persis dengan yang dihitung dari data per jam (ada tesnya).
"""
import argparse

import pandas as pd

import config as C
from src import features


def compact_cell(cid):
    files = sorted((C.RAW / "weather").glob(f"{cid}_*.parquet"))
    if not files:
        raise SystemExit(f"Cuaca sel {cid} belum ada.")
    hourly = pd.concat(map(pd.read_parquet, files)).drop_duplicates("time", keep="last")
    need = pd.date_range(C.WEATHER_START, C.END)
    missing = need.difference(hourly.time.dt.normalize())
    if len(missing):
        raise SystemExit(f"Cuaca sel {cid} kurang {len(missing)} hari (mulai {missing[0].date()}).")
    daily = features.daily_weather(hourly)
    out = C.PROC / "weather_daily"
    out.mkdir(parents=True, exist_ok=True)
    daily.astype("float32").to_parquet(out / f"{cid}.parquet")
    return out / f"{cid}.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provinsi")
    args = ap.parse_args()
    cells = pd.read_csv(C.PROC / "grid.csv")
    if args.provinsi:
        cells = cells[cells.province == args.provinsi]
    paths = [compact_cell(c) for c in cells.cell_id]
    mb = sum(p.stat().st_size for p in paths) / 1e6
    print(f"{len(paths)} sel diringkas, total {mb:.1f} MB")


if __name__ == "__main__":
    main()
