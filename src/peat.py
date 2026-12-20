"""Langkah 4: fraksi gambut per sel dari Global Peatland Map 2.0.

Taruh GeoTIFF di data/raw/peat.tif lalu:  python -m src.peat
Nilai piksel: 1 = dominan gambut, 2 = gambut campuran.
"""
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

import config as C


def main():
    cells = pd.read_csv(C.PROC / "grid.csv")
    path = C.RAW / "peat.tif"
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Unduh Global Peatland Map 2.0 dulu.")
    rows, d = [], C.GRID_DEG
    with rasterio.open(path) as src:
        if src.crs and src.crs.to_epsg() != 4326:
            raise SystemExit(f"Proyeksi raster {src.crs}, harus WGS84 (EPSG:4326).")
        for c in cells.itertuples():
            win = from_bounds(c.j * d, c.i * d, (c.j + 1) * d, (c.i + 1) * d, src.transform)
            a = src.read(1, window=win, boundless=True, fill_value=0)
            rows.append(dict(cell_id=c.cell_id, peat1=float((a == 1).mean()), peat2=float((a == 2).mean())))
    out = pd.DataFrame(rows)
    if (out.peat1 + out.peat2).max() == 0:
        raise SystemExit("Semua sel 0% gambut: cek file raster dan nilai pikselnya (harusnya 1 dan 2).")
    out.to_csv(C.PROC / "peat.csv", index=False)
    print(out.describe().round(3))


if __name__ == "__main__":
    main()
