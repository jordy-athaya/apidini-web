"""Semua KEPUTUSAN DESAIN ada di sini. Tim yang memutuskan; kalau diubah, catat alasannya."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("APIDINI_DATA", ROOT / "data"))
RAW, PROC, OUT = DATA / "raw", DATA / "processed", DATA / "outputs"

# --- Wilayah & grid ---
GRID_DEG = 0.5          # ukuran sel (derajat), kira-kira 55 km
MIN_LAND_FRAC = 0.10    # sel dipakai kalau >= 10% luasnya ada di provinsi target
PROVINCES = {           # nama: (kode, zona waktu, offset UTC, nama alternatif di data batas)
    "Riau": ("RI", "Asia/Jakarta", 7, ["Riau"]),
    "Jambi": ("JA", "Asia/Jakarta", 7, ["Jambi"]),
    "Sumatera Selatan": ("SS", "Asia/Jakarta", 7, ["Sumatera Selatan", "South Sumatra", "South Sumatera"]),
    "Kalimantan Barat": ("KB", "Asia/Jakarta", 7, ["Kalimantan Barat", "West Kalimantan"]),
    "Kalimantan Tengah": ("KT", "Asia/Jakarta", 7, ["Kalimantan Tengah", "Central Kalimantan"]),
    "Kalimantan Selatan": ("KS", "Asia/Makassar", 8, ["Kalimantan Selatan", "South Kalimantan"]),
}

# --- Waktu ---
WEATHER_START = "2018-01-01"   # lebih awal dari label, untuk "pemanasan" indeks FWI
END = "2026-11-30"             # tanggal data terakhir yang dipakai
HORIZON = 3                    # target: ada hotspot pada t+1 .. t+3 ?
SPLITS = {                     # arsip VIIRS NOAA-20 mulai 1 April 2018
    "latih": ("2018-05-01", "2023-12-31"),
    "validasi": ("2024-01-01", "2024-12-31"),
    "uji_2025": ("2025-01-01", "2025-12-31"),
    "uji_2026": ("2026-01-01", END),
}
# Hari yang diketahui bolong di sumber data (bukan "tidak ada api"). Label y yang jendela
# t+1..t+HORIZON-nya menyentuh hari ini dibuat NaN (tidak dinilai). Catatan NASA: NOAA-20 bolong
# 5-7 November 2026; backfill tidak dijamin. Tambahkan tanggal lain di sini bila ditemukan.
KNOWN_GAP_DAYS = ["2026-11-05", "2026-11-06", "2026-11-07"]
PURGE_DAYS = 7                 # jeda di ujung tiap split supaya jendela target tidak bocor
WEATHER_LAG_DAYS = 0           # 0 = hindcast; 5 = meniru jeda terbit ERA5 (diuji juga di ablasi)

# --- Evaluasi ---
K_LIST = [5, 10, 20]           # anggaran patroli: berapa sel bisa didatangi per hari
LOW_LEVEL_RECALL = 0.90        # batas Rendah/Sedang: 90% kejadian validasi ada di Sedang+Tinggi
HIGH_LEVEL_PRECISION = 0.70    # batas Sedang/Tinggi (v2): minimal 70% tanda Tinggi di validasi terbukti ada titik panas
SEED = 42
