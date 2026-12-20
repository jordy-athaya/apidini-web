"""Bungkus paket hasil untuk dikumpulkan: kode + buku panduan + hasil model, supaya dosen bisa
membuka website tanpa mengunduh apa pun.

    python -m src.paket                    # tulis apidini_hasil.zip di folder apidini
    python -m src.paket --keluar D:\\apidini_hasil.zip

Yang MASUK : kode (config.py, src/, app/, tests/, notebooks/, docs/ termasuk Buku Panduan PDF, README,
             requirements), data/outputs/ (model, prediksi, metrik) dan dua berkas kecil
             data/processed/grid.csv + provinces.geojson.
Yang TIDAK : data mentah (data/raw), cuaca harian/per jam, panel, hotspots.parquet, zip lain, folder
             .venv/__pycache__, hasil percobaan, dan tangkapan layar contoh (mis. contoh_tampilan_*.png).

Jalankan HANYA setelah python -m src.train --uji selesai pada data ASLI. Isi data/outputs dari data tiruan
tidak boleh dikumpulkan.
"""
import argparse
import zipfile
from pathlib import Path

import config as C

# data/outputs: hanya berkas yang dibaca aplikasi (+ catatan kecil)
OUTPUT_FILES = ["predictions.parquet", "metrics.json", "model.pkl", "aturan_decision_tree.txt",
                "log_buka_data_uji.txt", "metrics_v1.json", "tahap1_fitur_validasi.json",
                "tahap2_ensemble_validasi.json", "tahap2a_lgbm_validasi.json"]
OUTPUT_WAJIB = ["predictions.parquet", "metrics.json", "model.pkl"]
PROCESSED_FILES = ["grid.csv", "provinces.geojson"]
CODE_DIRS = ["src", "app", "tests", "notebooks", "docs"]
CODE_FILES = ["config.py", "conftest.py", "requirements.txt", "README.md", ".streamlit/config.toml"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".git"}
SKIP_SUFFIX = {".pyc", ".zip"}
SKIP_PREFIX = ("contoh_tampilan",)   # tangkapan layar contoh (data tiruan) tidak ikut


def _skip(path):
    return (set(path.parts) & SKIP_PARTS or path.suffix in SKIP_SUFFIX
            or path.name.startswith(SKIP_PREFIX))


def collect(root=None, outputs=None, processed=None):
    """Daftar (jalur di disk, nama di dalam zip). Memakai C.ROOT/C.OUT/C.PROC kalau tidak diberi."""
    root = Path(root or C.ROOT)
    outputs, processed = Path(outputs or C.OUT), Path(processed or C.PROC)
    items = []
    for name in CODE_FILES:
        if (root / name).exists():
            items.append((root / name, f"apidini/{name}"))
    for d in CODE_DIRS:
        for f in sorted((root / d).rglob("*")) if (root / d).exists() else []:
            rel = f.relative_to(root)
            if f.is_file() and not _skip(rel):
                items.append((f, f"apidini/{rel.as_posix()}"))
    hilang = [n for n in OUTPUT_WAJIB if not (outputs / n).exists()] + \
             [n for n in PROCESSED_FILES if not (processed / n).exists()]
    if hilang:
        raise SystemExit("Berkas hasil belum lengkap, jalankan dulu src.train (v1) lalu src.tahap2_ensemble, src.tahap3_uji, src.tingkat_v2: " + ", ".join(hilang))
    for n in OUTPUT_FILES:
        if (outputs / n).exists():
            items.append((outputs / n, f"apidini/data/outputs/{n}"))
    for n in PROCESSED_FILES:
        items.append((processed / n, f"apidini/data/processed/{n}"))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keluar", default=str(C.ROOT / "apidini_hasil.zip"))
    args = ap.parse_args()
    out = Path(args.keluar)
    items = collect()
    if not (C.OUT / "log_buka_data_uji.txt").exists():
        print("PERINGATAN: log_buka_data_uji.txt tidak ada: python -m src.train --uji belum dijalankan, "
              "jadi tab ujian akhir kosong.")
    if not (C.ROOT / "docs" / "Buku Panduan ApiDini.pdf").exists():
        print("PERINGATAN: docs/Buku Panduan ApiDini.pdf tidak ada.")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in items:
            z.write(src, arc)
    mb = out.stat().st_size / 1e6
    print(f"{out}: {len(items)} berkas, {mb:.1f} MB (tanpa data mentah dan cuaca)")
    print("Cek sebelum dikumpulkan: pastikan data/outputs berasal dari DATA ASLI, bukan data tiruan.")
    if mb > 100:
        print("PERINGATAN: lebih dari 100 MB; periksa batas ukuran unggahan dosen/LMS.")


if __name__ == "__main__":
    main()
