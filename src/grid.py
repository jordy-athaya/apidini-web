"""Langkah 1: buat grid sel di 6 provinsi.  Jalankan:  python -m src.grid"""
import json

import numpy as np
import pandas as pd
import requests
from shapely.geometry import box, mapping, shape

import config as C

API = "https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM1/"


def load_boundaries():
    path = C.RAW / "idn_adm1.geojson"
    if not path.exists():
        info = requests.get(API, timeout=60)
        info.raise_for_status()
        geo = requests.get(info.json()["gjDownloadURL"], timeout=300)
        geo.raise_for_status()                  # jangan sampai halaman error tersimpan sebagai data
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(geo.content)
    return json.loads(path.read_text(encoding="utf-8"))


def pick_provinces(geo):
    names = {f["properties"]["shapeName"].lower(): shape(f["geometry"]) for f in geo["features"]}
    out = {}
    for prov, (_, _, _, aliases) in C.PROVINCES.items():
        hit = next((names[a.lower()] for a in aliases if a.lower() in names), None)
        if hit is None:
            raise SystemExit(f"Provinsi '{prov}' tidak ketemu. Nama yang tersedia: {sorted(names)}")
        out[prov] = hit.buffer(0)
    return out


def make_cells(provinces):
    d, rows = C.GRID_DEG, []
    bounds = np.array([g.bounds for g in provinces.values()])
    minx, miny = bounds[:, 0].min(), bounds[:, 1].min()
    maxx, maxy = bounds[:, 2].max(), bounds[:, 3].max()
    for i in range(int(np.floor(miny / d)), int(np.floor(maxy / d)) + 1):
        for j in range(int(np.floor(minx / d)), int(np.floor(maxx / d)) + 1):
            cell = box(j * d, i * d, (j + 1) * d, (i + 1) * d)
            parts = {p: cell.intersection(g) for p, g in provinces.items() if cell.intersects(g)}
            if not parts or sum(a.area for a in parts.values()) / cell.area < C.MIN_LAND_FRAC:
                continue
            prov = max(parts, key=lambda p: parts[p].area)
            pt = parts[prov].representative_point()   # titik cuaca dijamin di daratan
            rows.append(dict(i=i, j=j, province=prov, lat=round(pt.y, 4), lon=round(pt.x, 4)))
    df = pd.DataFrame(rows).sort_values(["province", "i", "j"]).reset_index(drop=True)
    df["cell_id"] = [f"{C.PROVINCES[p][0]}-{n:02d}" for p, n in
                     zip(df["province"], df.groupby("province").cumcount() + 1)]
    return df


def main():
    provinces = pick_provinces(load_boundaries())
    cells = make_cells(provinces)
    C.PROC.mkdir(parents=True, exist_ok=True)
    cells.to_csv(C.PROC / "grid.csv", index=False)
    outline = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": p}, "geometry": mapping(g.simplify(0.02))}
        for p, g in provinces.items()]}
    (C.PROC / "provinces.geojson").write_text(json.dumps(outline))
    print(cells.groupby("province").size())
    print(f"Total sel: {len(cells)} -> {C.PROC / 'grid.csv'}")
    print(f"Bounding box untuk FIRMS (W,S,E,N): {cells.j.min()*C.GRID_DEG}, {cells.i.min()*C.GRID_DEG}, "
          f"{(cells.j.max()+1)*C.GRID_DEG}, {(cells.i.max()+1)*C.GRID_DEG}")


if __name__ == "__main__":
    main()
