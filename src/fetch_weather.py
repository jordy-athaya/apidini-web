"""Langkah 2: tarik cuaca per sel dari Open-Meteo (ERA5-Seamless).

Bisa dihentikan dan dilanjutkan kapan saja; file yang sudah ada dilewati.
Tes dulu 1 sel:   python -m src.fetch_weather --maks-sel 1
Semua sel:        python -m src.fetch_weather
Batas gratis Open-Meteo: 5.000 "panggilan"/jam dan 10.000/hari. Kalau habis, lanjut besok.
Penghitung panggilan disimpan per TANGGAL (UTC) di data/kuota_harian.json, jadi menjalankan ulang di hari yang
sama (mis. Run all dua kali di Colab) tidak melewati DAILY_BUDGET.
Kode keluar: 0 = selesai atau berhenti karena budget harian; 3 = kuota Open-Meteo habis (HTTP 429, normal, ulangi
nanti); 1 = kesalahan lain (pesannya dicetak, bukan karena kuota).
Atribusi wajib: data cuaca dari Open-Meteo.com (CC BY 4.0).
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

import config as C

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
          "vapour_pressure_deficit", "soil_moisture_0_to_7cm", "soil_moisture_28_to_100cm"]
DAILY_BUDGET = 9500
PERTAMA = "Kalimantan Selatan"


def weight(start, end):
    """Perkiraan bobot panggilan (<=10 variabel): jumlah hari / 14."""
    return max(1.0, ((pd.Timestamp(end) - pd.Timestamp(start)).days + 1) / 14)


def chunks():
    for year in range(pd.Timestamp(C.WEATHER_START).year, pd.Timestamp(C.END).year + 1):
        yield max(f"{year}-01-01", C.WEATHER_START), min(f"{year}-12-31", C.END)


class KuotaHabis(Exception):
    pass


def today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def quota_path():
    return C.DATA / "kuota_harian.json"


def load_used(day=None):
    """Panggilan yang sudah dipakai pada tanggal `day` (UTC). Berkas rusak dianggap kosong tetapi diperingatkan."""
    path = quota_path()
    if not path.exists():
        return 0.0
    try:
        return float(json.loads(path.read_text()).get(day or today(), 0.0))
    except (ValueError, OSError):
        print(f"PERINGATAN: {path.name} tidak terbaca; penghitung dianggap 0 untuk hari ini.")
        return 0.0


def save_used(used, day=None):
    """Simpan penghitung per tanggal (tanggal lama dipertahankan sebagai catatan)."""
    path = quota_path()
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (ValueError, OSError):
        data = {}
    data[day or today()] = round(float(used), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def fetch(cell, start, end):
    params = dict(latitude=cell.lat, longitude=cell.lon, start_date=start, end_date=end,
                  hourly=",".join(HOURLY), models="era5_seamless",
                  timezone=C.PROVINCES[cell.province][1], wind_speed_unit="kmh")
    try:
        r = requests.get(URL, params=params, timeout=120)
    except requests.RequestException as e:   # jaringan putus, diblokir, dsb. (bukan kuota)
        raise SystemExit(f"Gagal menghubungi Open-Meteo ({type(e).__name__}): {str(e)[:250]}")
    if r.status_code == 429:
        raise KuotaHabis("Kuota Open-Meteo habis (HTTP 429). Jalankan lagi nanti/besok; progres tersimpan.")
    if not r.ok:
        raise SystemExit(f"Open-Meteo menjawab HTTP {r.status_code} (bukan 429): {r.text[:250]}")
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    empty = [v for v in HOURLY if df[v].isna().all()]
    if empty:
        raise SystemExit(f"Variabel kosong dari API: {empty}. Cek dokumentasi Open-Meteo sebelum lanjut.")
    if df[HOURLY].tail(24).isna().any().any():   # jangan simpan file yang ujungnya belum terbit
        raise SystemExit(f"Cuaca sampai {end} belum lengkap (ERA5 terbit dengan jeda). "
                         "Coba lagi nanti atau mundurkan END di config.py.")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maks-sel", type=int, default=None)
    args = ap.parse_args()
    cells = pd.read_csv(C.PROC / "grid.csv")
    # Kalimantan Selatan diunduh duluan supaya bisa dicoba dulu sambil menunggu provinsi lain
    cells = cells.sort_values("province", key=lambda p: p != PERTAMA, kind="stable").head(args.maks_sel)
    out = C.RAW / "weather"
    out.mkdir(parents=True, exist_ok=True)
    todo = [(c, s, e) for c in cells.itertuples() for s, e in chunks()
            if not (out / f"{c.cell_id}_{s}_{e}.parquet").exists()]
    total = sum(weight(s, e) for _, s, e in todo)
    print(f"{len(todo)} file belum ada, perkiraan {total:,.0f} panggilan = {total / DAILY_BUDGET:.1f} hari kuota")
    day = today()
    used = load_used(day)
    print(f"Panggilan terpakai hari ini ({day} UTC): {used:,.0f} dari anggaran {DAILY_BUDGET:,}")
    for n, (cell, start, end) in enumerate(todo, 1):
        w = weight(start, end)
        if used + w > DAILY_BUDGET:
            print("Budget harian tercapai. Lanjutkan besok dengan perintah yang sama.")
            break
        try:
            df = fetch(cell, start, end)
        except KuotaHabis as e:
            print(e)
            sys.exit(3)
        tmp = out / f"{cell.cell_id}_{start}_{end}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(out / f"{cell.cell_id}_{start}_{end}.parquet")   # file setengah jadi tidak dianggap selesai
        used += w
        save_used(used, day)
        print(f"[{n}/{len(todo)}] {cell.cell_id} {start[:4]} ok")
        time.sleep(w * 3600 / 5000)   # jaga di bawah batas per jam


if __name__ == "__main__":
    main()
