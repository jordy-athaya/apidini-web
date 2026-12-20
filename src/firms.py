"""Langkah 3: bersihkan hotspot FIRMS VIIRS NOAA-20.

Taruh SEMUA CSV hasil unduhan FIRMS (arsip dan NRT) di data/raw/firms/ lalu:
    python -m src.firms

CATATAN KEJUJURAN tentang arsip (standard processing) vs NRT (near-real-time):
- Arsip punya kolom `type` (0 = vegetasi/kebakaran, 1 = gunung api, 2 = sumber panas statis, 3 = lepas pantai);
  kami hanya memakai type 0.
- NRT TIDAK punya kolom `type`, jadi penyaringan yang sama persis tidak mungkin. Pengganti yang kami pakai:
  titik NRT dibuang bila kotak koordinat (dibulatkan 2 desimal) pernah tercatat sebagai type 1-3 di arsip
  periode latih. Sumber panas baru yang tidak ada di arsip latih tidak bisa dibuang. Jadi pembersihan
  NRT (kebanyakan data uji 2026) tidak sama dengan arsip; `source_report` mencetak seberapa besar bagian NRT
  supaya pengaruhnya bisa dinilai dan ditulis di laporan.
- NRT hanya dipakai SESUDAH tanggal terakhir arsip (lihat `combine`).
- Hari bolong yang diketahui dari catatan NASA ada di config.KNOWN_GAP_DAYS (label di sekitarnya tidak dinilai).
"""
import numpy as np
import pandas as pd

import config as C

MAX_GAP_DAYS = 10   # 6 provinsi hampir mustahil tanpa satu pun hotspot selama ini


def load_raw():
    files = sorted((C.RAW / "firms").glob("*.csv"))
    if not files:
        raise SystemExit(f"Tidak ada CSV di {C.RAW / 'firms'}")
    return combine([pd.read_csv(f) for f in files])


def combine(frames):
    """Gabungkan CSV arsip (punya kolom type) dan NRT (tidak punya)."""
    for d in frames:
        d.columns = [c.lower() for c in d.columns]
        d["acq_date"] = pd.to_datetime(d["acq_date"])
        if "type" not in d:
            d["type"] = np.nan
    df = pd.concat(frames, ignore_index=True)
    # Pada tanggal yang sama, titik NRT dan arsip bisa beda sedikit koordinatnya (tidak terdeteksi
    # sebagai duplikat), jadi NRT hanya dipakai SESUDAH tanggal terakhir arsip.
    arsip = df["type"].notna()
    if arsip.any():
        df = df[arsip | (df.acq_date > df.acq_date[arsip].max())]
    else:
        print("PERINGATAN: tidak ada file arsip (kolom type), sumber panas statis tidak bisa dibuang.")
    return df.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"])


def check_coverage(df):
    """Tanggal yang tidak terunduh akan terbaca sebagai "tidak ada api", jadi harus dihentikan."""
    days = pd.Series(df.acq_date.unique()).sort_values().reset_index(drop=True)
    if days.iloc[0] > pd.Timestamp(C.SPLITS["latih"][0]):
        raise SystemExit(f"Data FIRMS baru mulai {days.iloc[0].date()}; unduh arsip sejak 2018-04-01.")
    gap = days.diff()
    if gap.max() > pd.Timedelta(days=MAX_GAP_DAYS):
        i = gap.idxmax()
        raise SystemExit(f"Data FIRMS bolong antara {days[i - 1].date()} dan {days[i].date()}. "
                         "Unduh rentang itu (arsip/NRT), lalu jalankan lagi.")


def clean(df, cells):
    last_utc = pd.to_datetime(df["acq_date"]).max()
    df = df[df["confidence"].astype(str).str.lower().isin(["n", "h", "nominal", "high"])].copy()
    # Sumber panas statis (industri/gunung api): dipelajari HANYA dari periode latih
    key = list(zip(df.latitude.round(2), df.longitude.round(2)))
    train_end = C.SPLITS["latih"][1]
    static = {k for k, t, d in zip(key, df["type"], df["acq_date"].astype(str))
              if t in (1, 2, 3) and d <= train_end}
    keep = (df["type"] == 0) | (df["type"].isna() & ~pd.Series(key, index=df.index).isin(static))
    df = df[keep].copy()
    df["i"] = np.floor(df.latitude / C.GRID_DEG).astype(int)
    df["j"] = np.floor(df.longitude / C.GRID_DEG).astype(int)
    df = df.merge(cells[["i", "j", "cell_id", "province"]], on=["i", "j"])
    # acq_time = jam UTC (HHMM). Ubah ke tanggal LOKAL supaya sejajar dengan data cuaca
    hhmm = df["acq_time"].astype(int)
    utc = pd.to_datetime(df["acq_date"]) + pd.to_timedelta(hhmm // 100 * 60 + hhmm % 100, unit="min")
    offset = df["province"].map({p: v[2] for p, v in C.PROVINCES.items()})
    df["date"] = (utc + pd.to_timedelta(offset, unit="h")).dt.normalize()
    df["nrt"] = df["type"].isna()
    # tanggal lokal sesudah tanggal UTC terakhir baru terisi sebagian (hanya lintasan malam): buang
    return df[df["date"] <= last_utc]


def source_report(raw, cleaned):
    """Cetak porsi arsip vs NRT sebelum dan sesudah pembersihan, dan pembeda penyaringannya."""
    nrt_raw = raw["type"].isna()
    print(f"Baris mentah (sesudah gabung): {len(raw):,}; arsip {(~nrt_raw).sum():,}; "
          f"NRT {nrt_raw.sum():,} ({nrt_raw.mean():.1%})")
    if nrt_raw.any():
        d = raw.loc[nrt_raw, "acq_date"]
        print(f"  NRT mencakup {d.min().date()} s/d {d.max().date()}; arsip sampai "
              f"{raw.loc[~nrt_raw, 'acq_date'].max().date() if (~nrt_raw).any() else '-'}")
    n_after = int(cleaned["nrt"].sum())
    print(f"Sesudah pembersihan: {len(cleaned):,} baris; NRT {n_after:,} ({n_after / max(len(cleaned), 1):.1%})")
    for name, (a, b) in C.SPLITS.items():
        m = cleaned["date"].between(pd.Timestamp(a), pd.Timestamp(b))
        if m.any():
            print(f"  {name}: {cleaned.loc[m, 'nrt'].mean():.1%} baris NRT")
    print("Penyaringan: arsip memakai kolom type == 0; NRT tidak punya kolom type, hanya dibuang kalau kotaknya "
          "dikenal sebagai sumber panas statis dari arsip latih (tidak sama persis; catat di laporan 3.1/5.2).")
    gap = pd.to_datetime(C.KNOWN_GAP_DAYS)
    got = [str(d.date()) for d in gap if (raw.acq_date == d).any()]
    print(f"Hari bolong yang diketahui {[str(d.date()) for d in gap]}; di data tetap ada titik pada: {got or 'tidak ada'}")


def daily_counts(df):
    return df.groupby(["cell_id", "date"], as_index=False).agg(hotspots=("latitude", "size"), nrt=("nrt", "max"))


def main():
    cells = pd.read_csv(C.PROC / "grid.csv")
    raw = load_raw()
    check_coverage(raw)
    if "satellite" in raw:
        print("Satelit di data (harus NOAA-20 saja):", sorted(raw.satellite.astype(str).unique()))
    df = clean(raw, cells)
    source_report(raw, df)
    out = daily_counts(df)
    C.PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.PROC / "hotspots.parquet", index=False)
    days = pd.date_range("2018-04-01", out.date.max())
    zero = days.difference(pd.DatetimeIndex(out.date.unique()))
    pd.Series(zero, name="date").to_csv(C.PROC / "qc_hari_nol.csv", index=False)
    print(f"{len(df):,} hotspot; tanggal terakhir {out.date.max().date()}; baris NRT {df.nrt.mean():.1%}")
    print(f"Hari tanpa hotspot di seluruh wilayah: {len(zero)} (cek qc_hari_nol.csv: hujan atau data hilang?)")


if __name__ == "__main__":
    main()
