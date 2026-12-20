"""Dashboard ApiDini.   Jalankan dari folder utama proyek:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import ui  # noqa: E402
from ui import ACCENT, GREY, INK, LINE, MUTED, PLOT_CONFIG, RISK  # noqa: E402

MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
          "Agustus", "September", "Oktober", "November", "Desember"]
PERIODS = {"validasi": "2024 (validasi)", "uji_2025": "2025 (ujian akhir)", "uji_2026": "2026 (ujian akhir)"}
def num(n):
    """Angka bulat dengan titik pemisah ribuan, sesuai kebiasaan Indonesia."""
    return f"{int(n):,}".replace(",", ".")


NAMES = {"ai": "ApiDini", "lgbm": "LightGBM saja", "persistence": "Riwayat titik panas",
         "fwi": "Indeks cuaca api (FWI)", "logreg": "Regresi logistik", "rf": "Random Forest",
         "knn": "K-Nearest Neighbor", "tree": "Decision Tree", "bayes": "Naive Bayes"}
# Kamus fitur -> bahasa awam. Tim: baca, perbaiki, tambah.
TEXT = {
    "hs_today": "{:.0f} titik panas hari ini", "hs_7": "{:.0f} titik panas dalam 7 hari terakhir",
    "hs_30": "{:.0f} titik panas dalam 30 hari terakhir",
    "hs_nb_7": "{:.0f} titik panas di kotak sebelah (7 hari terakhir)",
    "tmax": "suhu tertinggi hari ini {:.1f} °C", "rh_min": "kelembapan udara paling rendah {:.0f}%",
    "wind_max": "angin paling kencang {:.0f} km/jam", "rain": "hujan hari ini {:.1f} mm",
    "vpd_max": "daya udara mengeringkan tanaman: {:.2f} (makin besar, makin kering)",
    "rain_7": "total hujan 7 hari {:.0f} mm", "rain_14": "total hujan 14 hari {:.0f} mm",
    "rain_30": "total hujan 30 hari {:.0f} mm", "rain_60": "total hujan 60 hari {:.0f} mm",
    "dry_days": "{:.0f} hari berturut-turut tanpa hujan",
    "sm_top": "kadar air tanah bagian atas {:.0%}", "sm_deep": "kadar air tanah bagian dalam {:.0%}",
    "sm_deep_chg30": "air di tanah dalam berubah {:+.1%} dalam 30 hari",
    "peat1": "{:.0%} wilayah kotak ini didominasi gambut",
    "peat2": "{:.0%} wilayah kotak ini bercampur gambut",
    "dc": "angka kekeringan tanah bagian dalam: {:.0f}",
    "dmc": "angka kekeringan lapisan daun busuk di tanah: {:.0f}",
    "ffmc": "angka kekeringan daun dan ranting di permukaan: {:.0f}",
    "isi": "perkiraan cepatnya api menjalar: {:.1f}", "bui": "angka banyaknya bahan kering: {:.0f}",
    "fwi": "angka bahaya api dari cuaca: {:.1f}",
}
# Nama pendek untuk label grafik: (nama, format nilai)
SHORT = {
    "hs_today": ("Titik panas hari ini", "{:.0f}"), "hs_7": ("Titik panas 7 hari", "{:.0f}"),
    "hs_30": ("Titik panas 30 hari", "{:.0f}"), "hs_nb_7": ("Titik panas kotak sebelah", "{:.0f}"),
    "tmax": ("Suhu tertinggi", "{:.1f} °C"), "rh_min": ("Kelembapan terendah", "{:.0f}%"),
    "wind_max": ("Angin terkencang", "{:.0f} km/jam"), "rain": ("Hujan hari ini", "{:.1f} mm"),
    "vpd_max": ("Daya kering udara", "{:.2f} kPa"), "rain_7": ("Hujan 7 hari", "{:.0f} mm"),
    "rain_14": ("Hujan 14 hari", "{:.0f} mm"), "rain_30": ("Hujan 30 hari", "{:.0f} mm"),
    "rain_60": ("Hujan 60 hari", "{:.0f} mm"), "dry_days": ("Hari tanpa hujan", "{:.0f}"),
    "sm_top": ("Air tanah atas", "{:.0%}"), "sm_deep": ("Air tanah dalam", "{:.0%}"),
    "sm_deep_chg30": ("Air tanah dalam, 30 hari", "{:+.1%}"), "peat1": ("Gambut dominan", "{:.0%}"),
    "peat2": ("Gambut campuran", "{:.0%}"), "dc": ("Kekeringan tanah dalam", "{:.0f}"),
    "dmc": ("Kekeringan daun busuk", "{:.0f}"), "ffmc": ("Kekeringan daun ranting", "{:.0f}"),
    "isi": ("Kecepatan api menjalar", "{:.1f}"), "bui": ("Bahan kering", "{:.0f}"), "fwi": ("Bahaya api cuaca", "{:.1f}"),
}

st.set_page_config(page_title="ApiDini", page_icon=str(HERE / "static" / "favicon.png"), layout="wide")
ui.inject_css()


@st.cache_data
def load():
    grid = pd.read_csv(C.PROC / "grid.csv")
    pred = pd.read_parquet(C.OUT / "predictions.parquet")
    report = json.loads((C.OUT / "metrics.json").read_text())
    outline = json.loads((C.PROC / "provinces.geojson").read_text())
    return grid, pred, report, outline


@st.cache_resource
def load_model():
    return joblib.load(C.OUT / "model.pkl")


@st.cache_resource
def load_tiles(_grid, _outline):
    return ui.TileMap(_grid, _outline, C.GRID_DEG)


_PERLU = [C.OUT / "predictions.parquet", C.OUT / "model.pkl", C.OUT / "metrics.json",
          C.PROC / "grid.csv", C.PROC / "provinces.geojson"]
_hilang = [f.name for f in _PERLU if not f.exists()]
if _hilang:
    st.error("Belum ada hasil untuk ditampilkan. Berkas yang belum ada: " + ", ".join(_hilang)
             + ". Ikuti langkah di README sampai `python -m src.train`.")
    st.stop()

grid, pred, report, outline = load()
bundle = load_model()
tm = load_tiles(grid, outline)
cells = grid.set_index("cell_id")
LOW, HIGH = bundle["low"], bundle["high"]
LEVELS = list(RISK)


def tanggal(d):
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def contributions(row):
    """Sumbangan tiap bahan pada skor, menurut TreeSHAP bawaan LightGBM (salah satu dari dua anggota ApiDini)."""
    x = pd.DataFrame([row[bundle["features"]]]).astype(float)
    explainer = bundle.get("explainer", bundle["model"])
    contrib = explainer.booster_.predict(x, pred_contrib=True)[0][:-1]
    return pd.Series(contrib, index=bundle["features"]).drop(["doy_sin", "doy_cos"])


def reasons(row, n=4):
    up = contributions(row)
    up = up[up > 0].nlargest(n)
    return [TEXT[f].format(row[f]) for f in up.index]


def probability(row):
    x = pd.DataFrame([row[bundle["features"]]]).astype(float)
    return float(bundle["model"].predict_proba(x)[0, 1])


def verdict(interval):
    """Aturan jujur: kalau selang 95% selisih masih mencakup 0, jangan klaim lebih baik."""
    low, high = interval
    if low > 0:
        return "up", "ApiDini lebih baik"
    if high < 0:
        return "down", "ApiDini lebih buruk"
    return "flat", "belum terbukti berbeda (bisa saja cuma kebetulan)"


def verdict_rows(items):
    html = "".join(f'<div class="vd"><b class="{c}">{head}: {w}</b><span>{note}</span></div>'
                   for head, (c, w), note in items)
    st.html(html)


def pick_from_chart(ev):
    """Kotak yang diklik pada peta (dicari dari koordinat titik)."""
    pts = ev.selection.points if ev is not None and ev.selection else []
    out = []
    for p in pts:
        if p.get("x") is not None and p.get("y") is not None:
            cid = tm.cell_at(p["x"], p["y"])
            if cid:
                out.append(cid)
    return out


# ---------- Kepala halaman & menu samping ----------
ui.header()
st.html('<p class="adn-note">Peringatan dini titik panas untuk 221 kotak di 6 provinsi. Data yang tampil adalah '
        'masa lalu yang diputar ulang, bukan kondisi hari ini.</p>')

ORDER = [k for k in ("uji_2025", "uji_2026", "validasi") if k in set(pred.split)]
split_name = st.sidebar.selectbox("Tahun yang dilihat", ORDER + sorted(set(pred.split) - set(ORDER)),
                                  format_func=lambda s: PERIODS.get(s, s))
with st.sidebar.expander("Kamus kecil", expanded=True):
    st.markdown(f"""
**Titik panas**: tempat yang terlihat sangat panas dari satelit. Tanda *kemungkinan* ada api.

**Kotak**: wilayah di peta, kira-kira 55 × 55 km.

**Peluang**: perkiraan kemungkinan muncul titik panas dalam {C.HORIZON} hari ke depan.
""")
st.sidebar.caption("Alat bantu belajar, bukan pengganti peringatan resmi BMKG atau Kementerian Kehutanan.")

data = pred[pred.split == split_name]
dates = sorted(data.date.dt.date.unique())

tab_map, tab_time, tab_game, tab_score, tab_about = st.tabs(
    ["Peta rawan", "Mesin waktu", "Adu tebak patroli", "Rapor ApiDini", "Cara kerja dan batasan"])

# ---------- Tab 1: peta ----------
with tab_map:
    dkey, ckey, lkey = f"day-{split_name}", f"cell-{split_name}", f"last-{split_name}"
    busiest = data.groupby("date").hs_7.sum().idxmax().date()
    st.session_state.setdefault(dkey, busiest)

    def step(k):
        i = dates.index(st.session_state[dkey])
        st.session_state[dkey] = dates[min(max(i + k, 0), len(dates) - 1)]

    b1, b2, b3 = st.columns([1.1, 1.1, 5], vertical_alignment="bottom")
    b1.button("Sebelumnya", icon=":material/chevron_left:", on_click=step, args=(-1,), width="stretch")
    b2.button("Berikutnya", icon=":material/chevron_right:", on_click=step, args=(1,), width="stretch",
              icon_position="right")
    day = b3.select_slider("Anggap \"hari ini\" adalah tanggal", dates, key=dkey, format_func=tanggal)

    now = data[data.date.dt.date == day].sort_values("p_ai", ascending=False)
    first = now.iloc[0]
    st.session_state.setdefault(ckey, first.cell_id)
    n_high = int((now.level == "Tinggi").sum())
    st.markdown(f"## {tanggal(day)}: {n_high} dari {len(now)} kotak berstatus Tinggi" if n_high
                else f"## {tanggal(day)}: tidak ada kotak berstatus Tinggi")
    st.html(f'<p style="margin:-.4rem 0 .8rem">Paling rawan: {ui.swatch(first.level)}<b>Kotak {first.cell_id}</b>, '
            f'{cells.province[first.cell_id]}, peluang titik panas dalam {C.HORIZON} hari {first.p_ai:.0%}.</p>')

    mcol, lcol = st.container(), st.container()
    with mcol:
        info = now.set_index("cell_id")
        levels = {c: LEVELS.index(v) for c, v in info.level.items()}
        hover = [f"<b>Kotak {c}</b>, {cells.province[c]}<br>Risiko {info.level[c].lower()}, peluang {info.p_ai[c]:.0%}"
                 for c in info.index]
        fig = go.Figure([tm.heat(levels), tm.outline_trace(), tm.hover_trace(list(info.index), hover),
                         tm.ring([st.session_state[ckey]])])
        ev = st.plotly_chart(tm.frame(fig, 470, labels=True), on_select="rerun", selection_mode="points", key=f"map1-{split_name}",
                             config=PLOT_CONFIG, width="stretch")
        st.html(ui.key_row(LOW, HIGH))
        st.caption(f"Klik sebuah kotak untuk melihat rinciannya di bawah. Pada data validasi (2024), "
                   f"{report['validasi']['tingkat_tinggi']['terbukti']:.0%} dari kotak berstatus Tinggi benar-benar "
                   f"diikuti titik panas. Warna pucat bukan berarti pasti aman.")
    clicked = pick_from_chart(ev)
    if clicked and tuple(clicked) != st.session_state.get(lkey):
        st.session_state[lkey] = tuple(clicked)
        st.session_state[ckey] = clicked[-1]
        st.rerun()
    if not clicked:
        st.session_state[lkey] = ()

    with lcol:
        st.markdown("### Lembar patroli")
        prov = st.selectbox("Provinsi", ["Semua provinsi"] + sorted(grid.province.unique()), key=f"prov-{split_name}")
        pool = now if prov == "Semua provinsi" else now[now.cell_id.map(cells.province) == prov]
        top5 = pool.head(5)
        ui.patrol_list([dict(
            rank=n, cell=r.cell_id, province=cells.province[r.cell_id], p=r.p_ai, level=r.level,
            why="Pendorong: " + "; ".join(reasons(r, 2)) + ".",
            url=f"https://www.google.com/maps?q={cells.lat[r.cell_id]},{cells.lon[r.cell_id]}")
            for n, (_, r) in enumerate(top5.iterrows(), 1)])
        sheet = [f"LEMBAR PATROLI (SIMULASI) - dibuat dari data sampai {tanggal(day)}", ""]
        for n, (_, r) in enumerate(top5.iterrows(), 1):
            g = cells.loc[r.cell_id]
            sheet.append(f"{n}. Kotak {r.cell_id}, {g.province} (titik tengah {g.lat:.2f}, {g.lon:.2f}). "
                         f"Peluang {r.p_ai:.0%}. Alasan: " + "; ".join(reasons(r, 3)))
        st.download_button("Unduh lembar patroli", "\n".join(sheet), f"patroli_{day}.txt",
                           icon=":material/download:")

    st.markdown("### Rincian satu kotak")
    cid = st.selectbox("Kotak yang dilihat (bisa juga dengan mengklik peta)", sorted(now.cell_id), key=ckey,
                       format_func=lambda i: f"Kotak {i}, {cells.province[i]}")
    row = now[now.cell_id == cid].iloc[0]
    left, right = st.columns(2, gap="large")
    with left:
        st.html(f'<p style="font-size:2.4rem;font-weight:600;line-height:1.1;margin:0">{row.p_ai:.0%}</p>'
                f'<p style="margin:.1rem 0 .8rem;color:var(--muted)">peluang ada titik panas dalam {C.HORIZON} hari. '
                f'{ui.swatch(row.level)}Risiko {row.level.lower()}</p>')
        con = contributions(row)
        show = pd.concat([con[con > 0].nlargest(4), con[con < 0].nsmallest(3)]).sort_values()
        labels = [f"{SHORT[f][0]}: {SHORT[f][1].format(row[f])}" for f in show.index]
        bars = go.Figure(go.Bar(x=show.values, y=labels, orientation="h",
                                marker_color=[ACCENT if v > 0 else GREY for v in show.values],
                                hovertemplate="%{y}<extra></extra>"))
        bars.update_yaxes(tickfont=dict(size=12, color=INK), ticks="", showline=False)
        bars.update_xaxes(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor=MUTED, zerolinewidth=1,
                          title=dict(text="kiri menurunkan peluang, kanan menaikkan", font=dict(size=12, color=MUTED)))
        st.plotly_chart(ui.style(bars, 270, margin=dict(l=8, r=8, t=4, b=36)), config=PLOT_CONFIG, width="stretch")
        st.caption("Dihitung dengan TreeSHAP pada LightGBM, salah satu dari dua anggota ApiDini. Ini cara komputer "
                   "menimbang data, bukan bukti penyebab kebakaran. Angka kekeringan dan bahaya api berasal dari "
                   "Fire Weather Index (FFMC, DMC, DC, ISI, BUI, FWI).")
    with right:
        hist = data[(data.cell_id == cid) & (data.date.dt.date <= day)].tail(60)
        line = go.Figure(go.Scatter(x=hist.date, y=hist.p_ai, mode="lines", line=dict(color=ACCENT, width=2),
                                    hovertemplate="%{x|%d %b}: %{y:.0%}<extra></extra>"))
        hit = hist[hist.y == 1]
        line.add_trace(go.Scatter(x=hit.date, y=[-0.05] * len(hit), mode="markers", marker=dict(size=6, color=INK),
                                  hovertemplate="%{x|%d %b}: titik panas muncul dalam 3 hari<extra></extra>"))
        for level, y in (("Sedang", LOW), ("Tinggi", HIGH)):
            line.add_hline(y=y, line=dict(color=RISK[level], width=1.5, dash="dot"))
            line.add_annotation(xref="paper", x=1, y=y, text=level, showarrow=False, xanchor="left", xshift=6,
                                font=dict(size=11, color=MUTED))
        line.add_annotation(xref="paper", x=1, y=-0.05, text="titik panas<br>muncul", showarrow=False, xanchor="left",
                            xshift=6, align="left", font=dict(size=11, color=MUTED))
        ui.quiet_axes(line)
        line.update_yaxes(range=[-0.1, 1.02], tickformat=".0%", tickvals=[0, 0.5, 1])
        st.markdown("**Peluang di kotak ini, 60 hari terakhir**")
        st.plotly_chart(ui.style(line, 270, margin=dict(l=8, r=68, t=4, b=24)), config=PLOT_CONFIG, width="stretch")

    st.markdown("### Kalau cuacanya beda")
    sim = row.copy()
    cols = st.columns(4, gap="medium")
    for column, (col, label, top) in zip(cols, (("rain_30", "Hujan 30 hari (mm)", 800.0),
                                                 ("dry_days", "Hari tanpa hujan", 90.0),
                                                 ("rh_min", "Kelembapan terendah (%)", 100.0),
                                                 ("tmax", "Suhu tertinggi (°C)", 42.0))):
        sim[col] = column.slider(label, 0.0, max(top, float(row[col])), float(row[col]), format="%.0f",
                                 key=f"{col}-{cid}-{day}")
    new = probability(sim)
    change = round((new - row.p_ai) * 100)
    st.markdown(f"Peluang versi coba-coba: **{new:.0%}**, "
                + (f"{change:+d} poin dari aslinya." if change else "sama dengan aslinya."))
    st.caption("Ini simulasi, bukan ramalan. Hanya angka yang kamu geser yang berubah; data lain (misalnya air "
               "tanah) dibiarkan, padahal di dunia nyata ikut berubah.")

# ---------- Tab 2: mesin waktu ----------
with tab_time:
    month_of = data.date.dt.to_period("M")
    months = sorted(month_of.unique())
    month = st.selectbox("Bulan", months, index=months.index(data.groupby(month_of).y_count.sum().idxmax()),
                         format_func=lambda m: f"{MONTHS[m.month - 1]} {m.year}")
    part = data[month_of == month]
    days = list(part.groupby("date"))

    def dynamic(g):
        hit = g[g.y_count > 0]
        halo, dot = tm.dots(hit.cell_id, hit.y_count)
        return [tm.heat({c: LEVELS.index(v) for c, v in zip(g.cell_id, g.level)}), halo, dot]

    frames = [go.Frame(name=str(d.date()), data=dynamic(g), traces=[0, 1, 2]) for d, g in days]
    fig = go.Figure(data=dynamic(days[0][1]) + [tm.outline_trace()], frames=frames)
    play = dict(frame=dict(duration=600, redraw=True), fromcurrent=True, transition=dict(duration=0))
    stop = dict(frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))
    tm.frame(fig, 500)
    fig.update_layout(
        margin=dict(l=28, r=4, t=4, b=96),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0, y=-0.02, xanchor="left", yanchor="top",
                          pad=dict(t=34, r=4), font=dict(size=13, color=INK, family=ui.FONT), bgcolor="#FFFFFF",
                          bordercolor=LINE, buttons=[dict(label="Putar", method="animate", args=[None, play]),
                                                     dict(label="Jeda", method="animate", args=[[None], stop])])],
        sliders=[dict(x=0.2, len=0.8, pad=dict(t=34), currentvalue=dict(prefix="Tanggal ", font=dict(size=13, color=INK)),
                      bgcolor=LINE, activebgcolor=ACCENT, bordercolor=LINE, tickcolor=LINE, font=dict(size=11, color=MUTED),
                      steps=[dict(label=str(d.day), method="animate", args=[[str(d.date())], stop]) for d, _ in days])])
    st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch")
    st.html(ui.key_row(LOW, HIGH) + f'<div class="key"><span><span class="sw" style="--c:{INK};border-radius:50%"></span>'
            f'titik panas yang benar-benar muncul dalam {C.HORIZON} hari sesudahnya; makin besar, makin banyak</span></div>')

    st.markdown("#### Kotak berstatus Tinggi dan kotak yang kemudian terbukti ada titik panas")
    daily = part.groupby("date").agg(tinggi=("level", lambda s: (s == "Tinggi").sum()), terbukti=("y", "sum"))
    trend = go.Figure()
    for col, color, name, width in (("terbukti", INK, "Terbukti ada titik panas", 2), ("tinggi", ACCENT, "Status Tinggi", 3)):
        trend.add_trace(go.Scatter(x=daily.index, y=daily[col], mode="lines", line=dict(color=color, width=width),
                                   hovertemplate=name + ": %{y} kotak<extra></extra>", name=name))
        trend.add_annotation(x=daily.index[-1], y=daily[col].iloc[-1], text=name, showarrow=False, xanchor="left",
                             xshift=6, font=dict(size=12, color=color))
    ui.quiet_axes(trend)
    trend.update_yaxes(rangemode="tozero")
    st.plotly_chart(ui.style(trend, 250, margin=dict(l=8, r=150, t=8, b=24)), config=PLOT_CONFIG, width="stretch")

    later = part[part.y == 1]
    tinggi = part[part.level == "Tinggi"]
    text = (f"Di {MONTHS[month.month - 1]} {month.year}, {num(len(later))} kotak-hari kemudian terbukti ada titik panas "
            f"(satu kotak pada satu hari dihitung satu). Dari jumlah itu, {(later.level != 'Rendah').mean():.0%} sudah "
            f"berstatus Sedang atau Tinggi. ") if len(later) else (
        f"Di {MONTHS[month.month - 1]} {month.year} tidak ada kotak yang kemudian terbukti ada titik panas. ")
    if len(tinggi):
        text += (f"Sebaliknya, dari {num(len(tinggi))} kotak-hari berstatus Tinggi, {tinggi.y.mean():.0%} terbukti diikuti "
                 "titik panas; sisanya peringatan yang tidak terbukti.")
    st.markdown(text)

# ---------- Tab 3: permainan ----------
with tab_game:
    busy = data.groupby("date").y_count.sum()
    options = [d.date() for d in busy[busy >= busy.quantile(0.7)].index]
    st.markdown(f"Kamu komandan dengan **5 tim**. Lihat petunjuk di peta, pilih 5 kotak, lalu buka skor. "
                f"Skor = jumlah titik panas yang muncul di kotakmu dalam {C.HORIZON} hari sesudahnya.")
    tally = st.session_state.setdefault("tally", dict(menang=0, seri=0, kalah=0))
    st.html(f'<div class="tally"><div><b>{tally["menang"]}</b><small>menang dari ApiDini</small></div>'
            f'<div><b>{tally["seri"]}</b><small>seri</small></div><div><b>{tally["kalah"]}</b><small>kalah</small></div></div>')
    c_day, c_clue = st.columns(2, gap="large")
    gday = c_day.selectbox("Hari", options, index=len(options) // 2, format_func=tanggal, key=f"gday-{split_name}",
                           help="Hanya hari yang sesudahnya ramai titik panas, supaya permainannya seru.")
    today = data[data.date.dt.date == gday]
    info = today.set_index("cell_id")
    clue = c_clue.radio("Petunjuk di peta", ["Titik panas 7 hari terakhir", "Hari tanpa hujan"], horizontal=True)
    left, right = st.container(), st.container()
    pkey, gl = f"picks-{gday}-{split_name}", f"gl-{gday}-{split_name}"
    st.session_state.setdefault(pkey, [])
    col = "hs_7" if clue.startswith("Titik") else "dry_days"
    with left:
        vals = info[col].to_dict()
        positive = [v for v in vals.values() if v > 0]
        cmax = float(np.quantile(positive, 0.98)) if positive else 1.0
        res = st.session_state.get(f"res-{pkey}")
        shown = res if res and res["picks"] == tuple(st.session_state[pkey]) else None
        traces = [tm.heat(vals, scale="seq", cmax=cmax, title="titik" if col == "hs_7" else "hari"), tm.outline_trace(),
                  tm.hover_trace(list(info.index), [f"<b>Kotak {c}</b>, {cells.province[c]}<br>{clue}: {vals[c]:.0f}"
                                                    for c in info.index]),
                  tm.ring(st.session_state[pkey], "Pilihanmu", INK, "square-open", 22, 3)]
        if shown:
            hit = today[today.y_count > 0]
            traces += tm.dots(hit.cell_id, hit.y_count)
            traces.append(tm.ring(shown["ai_picks"], "Pilihan ApiDini", ACCENT, "diamond-open", 26, 2.5))
        gfig = tm.frame(go.Figure(traces), 470)
        if shown:
            gfig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.06, x=0, font=dict(size=12)))
        gev = st.plotly_chart(gfig, on_select="rerun", selection_mode="points", key=f"map3-{gday}-{split_name}",
                              config=PLOT_CONFIG, width="stretch")
        st.html(ui.gradient_key("titik panas" if col == "hs_7" else "hari tanpa hujan", cmax))
        st.caption(f"Warna = {clue.lower()}. Klik kotak untuk mengirim tim ke sana; kotak yang sudah dipilih "
                   "ditandai kotak bergaris tebal.")
    clicked = tuple(pick_from_chart(gev))
    if clicked and clicked != st.session_state.get(gl):
        st.session_state[gl] = clicked
        fresh = [c for c in clicked if c not in st.session_state[pkey]]
        st.session_state[pkey] = (st.session_state[pkey] + fresh)[:5]
        st.rerun()
    if not clicked:
        st.session_state[gl] = ()

    def clear():
        st.session_state[pkey] = []

    with right:
        picks = st.multiselect("Kirim 5 timmu ke kotak", sorted(today.cell_id), max_selections=5, key=pkey,
                               placeholder="Pilih kotak",
                               format_func=lambda i: f"{i}, {info.hs_7[i]:.0f} titik, {info.dry_days[i]:.0f} hari kering")
        b1, b2, _ = st.columns([1, 1, 2])
        reveal = b1.button("Buka skor" if len(picks) == 5 else f"Pilih {5 - len(picks)} kotak lagi",
                           disabled=len(picks) != 5, type="primary", width="stretch")
        b2.button("Hapus pilihan", on_click=clear, disabled=not picks, width="stretch")
    if reveal:
        players = {"Kamu": picks, "ApiDini": today.nlargest(5, "p_ai").cell_id.tolist(),
                   NAMES["fwi"]: today.nlargest(5, "p_fwi").cell_id.tolist(),
                   NAMES["persistence"]: today.nlargest(5, "p_persistence").cell_id.tolist()}
        scores = {who: float(today[today.cell_id.isin(ids)].y_count.sum()) for who, ids in players.items()}
        you, ai = scores["Kamu"], scores["ApiDini"]
        tally["menang" if you > ai else "seri" if you == ai else "kalah"] += 1
        st.session_state[f"res-{pkey}"] = dict(picks=tuple(picks), scores=scores, total=float(today.y_count.sum()),
                                               ai_picks=players["ApiDini"], players=players)
        st.rerun()
    if shown:
        scores, total = shown["scores"], shown["total"]
        you, ai = scores["Kamu"], scores["ApiDini"]
        st.markdown("#### " + ("Kamu mengalahkan ApiDini hari ini" if you > ai else "Seri dengan ApiDini" if you == ai
                               else f"ApiDini unggul {ai - you:.0f} titik panas hari ini"))
        order = sorted(scores, key=scores.get)
        bars = go.Figure(go.Bar(
            x=[scores[w] for w in order], y=order, orientation="h", cliponaxis=False, textposition="outside",
            text=[f"{scores[w]:.0f} titik ({scores[w] / max(total, 1):.0%} dari semua)" for w in order],
            marker_color=[ACCENT if w == "ApiDini" else INK if w == "Kamu" else GREY for w in order], hoverinfo="skip"))
        bars.update_xaxes(visible=False, range=[0, max(scores.values()) * 1.6 + 1])
        bars.update_yaxes(ticks="", showline=False, tickfont=dict(size=13, color=INK))
        st.plotly_chart(ui.style(bars, 190, margin=dict(l=8, r=8, t=4, b=4)), config=PLOT_CONFIG, width="stretch")
        st.caption("Menang atau kalah di satu hari belum membuktikan apa-apa. Penilaian yang adil ada di tab Rapor ApiDini.")

# ---------- Tab 4: rapor ----------
with tab_score:
    if split_name == "validasi":
        st.warning("Ini nilai latihan (data validasi), dipakai untuk memilih model, jadi bisa terlihat terlalu bagus. "
                   "Nilai resmi adalah ujian akhir (data uji).", icon=":material/info:")
    rep = report[split_name]
    scored = rep["model"]
    cap = {NAMES["ai"]: scored["ai"]["capture@10"], NAMES["persistence"]: scored["persistence"]["capture@10"],
           NAMES["fwi"]: scored["fwi"]["capture@10"], "Pilih acak": scored["ai"]["acak@10"]}
    st.markdown(f"## Dengan 10 patroli per hari, ApiDini menangkap {cap[NAMES['ai']] * 100:.0f} dari 100 titik panas")
    st.markdown(f"{NAMES['persistence']}: {cap[NAMES['persistence']] * 100:.0f}. {NAMES['fwi']}: "
                f"{cap[NAMES['fwi']] * 100:.0f}. Pilih acak: {cap['Pilih acak'] * 100:.0f}. "
                "Makin besar makin bagus.")
    order = sorted(cap, key=cap.get)
    rank = go.Figure(go.Bar(x=[cap[k] * 100 for k in order], y=order, orientation="h", cliponaxis=False,
                            textposition="outside", text=[f"{cap[k] * 100:.0f}" for k in order], hoverinfo="skip",
                            marker_color=[ACCENT if k == NAMES["ai"] else GREY for k in order]))
    rank.update_xaxes(visible=False, range=[0, max(cap.values()) * 100 * 1.15])
    rank.update_yaxes(ticks="", showline=False, tickfont=dict(size=13, color=INK))
    st.plotly_chart(ui.style(rank, 190, margin=dict(l=8, r=8, t=4, b=4)), config=PLOT_CONFIG, width="stretch")

    st.markdown("### Apakah ApiDini benar-benar lebih baik?")
    fl, fr = st.columns([3, 2], gap="large")
    comps = (("persistence", "selisih_ai_vs_persistence_95"), ("fwi", "selisih_ai_vs_fwi_95"))
    with fl:
        forest = go.Figure()
        for key, dk in comps:
            lo, hi = rep[dk]["capture@10"]
            est = (scored["ai"]["capture@10"] - scored[key]["capture@10"]) * 100
            forest.add_trace(go.Scatter(x=[est], y=[NAMES[key]], mode="markers", marker=dict(size=10, color=ACCENT),
                                        error_x=dict(type="data", symmetric=False, array=[hi * 100 - est],
                                                     arrayminus=[est - lo * 100], color=ACCENT, thickness=2, width=6),
                                        hovertemplate=f"{NAMES[key]}<br>selisih {est:+.1f}, rentang {lo * 100:+.1f} "
                                                      f"sampai {hi * 100:+.1f}<extra></extra>"))
        forest.add_vline(x=0, line=dict(color=MUTED, width=1))
        forest.add_annotation(x=0, y=1.0, yref="paper", yshift=14, text="tanpa selisih", showarrow=False,
                              font=dict(size=11, color=MUTED))
        ui.quiet_axes(forest)
        forest.update_yaxes(ticks="", showgrid=False, tickfont=dict(size=13, color=INK))
        forest.update_xaxes(title=dict(text="selisih titik panas tertangkap per 100 (ApiDini dikurangi pembanding)",
                                       font=dict(size=12, color=MUTED)))
        st.plotly_chart(ui.style(forest, 200, margin=dict(l=8, r=16, t=24, b=44)), config=PLOT_CONFIG, width="stretch")
    with fr:
        verdict_rows([(f"Dibanding \"{NAMES[k]}\"", verdict(rep[dk]["capture@10"]),
                       f"Selisih tangkapan 10 patroli antara {rep[dk]['capture@10'][0] * 100:+.1f} sampai "
                       f"{rep[dk]['capture@10'][1] * 100:+.1f} dari 100. Urutan (PR-AUC): "
                       f"{verdict(rep[dk]['pr_auc'])[1]}, selisih {rep[dk]['pr_auc'][0]:+.3f} sampai "
                       f"{rep[dk]['pr_auc'][1]:+.3f}.") for k, dk in comps])
    st.caption("Rentang adalah selang kepercayaan 95% (bootstrap per minggu). Kalau rentangnya melewati 0, kami tidak "
               "mengaku lebih baik. Titik = selisih nilai yang diukur; rentang dihitung dari pengacakan ulang minggu.")

    lead = rep["lead_time"]
    if lead["kejadian_baru"]:
        sentence = (f"Ada **{num(lead['kejadian_baru'])} kejadian api baru** (kotak yang sebelumnya sepi 14 hari). "
                    f"Dengan batas Tinggi di peta, ApiDini sudah memberi tanda lebih dulu pada "
                    f"**{lead['diperingatkan']:.0%}** di antaranya")
        if lead["median_hari"] is not None:
            sentence += f", biasanya **{lead['median_hari']:.0f} hari sebelumnya**"
        sentence += "."
        loose = lead.get("longgar")
        if loose:
            sentence += (f" Kalau batasnya dilonggarkan (peluang {loose['ambang']:.0%} atau lebih) angkanya naik menjadi "
                         f"**{loose['diperingatkan']:.0%}**, tetapi lebih banyak peringatan yang tidak terbukti.")
        st.markdown("### Seberapa cepat peringatannya?")
        st.markdown(sentence + " Sebagian besar kejadian api baru **belum** bisa diperingatkan lebih dulu.")

    st.markdown("### Kalau jumlah patrolinya diubah")
    ks = [f"{k}" for k in C.K_LIST]
    curve = go.Figure()
    series = (("ai", NAMES["ai"], ACCENT, 3, "solid"), ("persistence", NAMES["persistence"], GREY, 2, "solid"),
              ("fwi", NAMES["fwi"], GREY, 2, "dash"), ("acak", "Pilih acak", "#B7C2BD", 2, "dot"))
    for key, name, color, width, dash in series:
        ys = [(scored["ai"][f"acak@{k}"] if key == "acak" else scored[key][f"capture@{k}"]) * 100 for k in C.K_LIST]
        curve.add_trace(go.Scatter(x=ks, y=ys, mode="lines+markers", line=dict(color=color, width=width, dash=dash),
                                   marker=dict(size=7, color=color), name=name,
                                   hovertemplate="%{x} kotak per hari: %{y:.0f} dari 100<extra>" + name + "</extra>"))
        curve.add_annotation(x=ks[-1], y=ys[-1], text=name, showarrow=False, xanchor="left", xshift=10,
                             yshift={"ai": 9, "persistence": -9}.get(key, 0),
                             font=dict(size=12, color=ACCENT if key == "ai" else MUTED))
    ui.quiet_axes(curve)
    curve.update_xaxes(title=dict(text="kotak yang didatangi per hari", font=dict(size=12, color=MUTED)))
    curve.update_yaxes(rangemode="tozero", title=dict(text="titik panas tertangkap per 100", font=dict(size=12, color=MUTED)))
    st.plotly_chart(ui.style(curve, 280, margin=dict(l=8, r=150, t=8, b=44)), config=PLOT_CONFIG, width="stretch")

    st.markdown("### Informasi apa yang benar-benar membantu?")
    steps = {"A_riwayat_api": "1. Hanya riwayat titik panas", "B_plus_cuaca": "2. Ditambah cuaca",
             "C_plus_hidrologi_gambut": "3. Ditambah air tanah dan gambut (ApiDini)",
             "C_cuaca_telat_5_hari": "4. Seperti no. 3, tapi data cuaca telat 5 hari"}
    abl = rep["ablasi"]
    names = [steps.get(k, k) for k in abl]
    vals = [v["capture10"] * 100 for v in abl.values()]
    ab = go.Figure(go.Bar(x=vals[::-1], y=names[::-1], orientation="h", cliponaxis=False, textposition="outside",
                          text=[f"{v:.1f}" for v in vals[::-1]], hoverinfo="skip",
                          marker_color=[ACCENT if "ApiDini" in n else GREY for n in names[::-1]]))
    ab.update_xaxes(visible=False, range=[0, max(vals) * 1.15])
    ab.update_yaxes(ticks="", showline=False, tickfont=dict(size=13, color=INK))
    st.plotly_chart(ui.style(ab, 210, margin=dict(l=8, r=8, t=4, b=4)), config=PLOT_CONFIG, width="stretch")
    st.caption("Titik panas tertangkap dari 100 dengan 10 patroli per hari. Disebut uji ablasi (memakai LightGBM saja). "
               "Beda yang kecil bisa saja kebetulan; di sini belum dihitung rentangnya.")

    st.markdown("### Apakah angka peluangnya jujur?")
    bins = np.linspace(0, 1, 11)
    cal = data.assign(b=pd.cut(data.p_ai, bins, include_lowest=True)).groupby("b", observed=True).agg(
        tebakan=("p_ai", "mean"), terjadi=("y", "mean"), n=("y", "size"))
    calfig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=LINE, width=1.5, dash="dash"),
                                  hoverinfo="skip"))
    calfig.add_trace(go.Scatter(x=cal.tebakan, y=cal.terjadi, mode="lines+markers", line=dict(color=ACCENT, width=2),
                                marker=dict(size=(cal.n ** 0.5 / 4).clip(6, 24), color=ACCENT),
                                customdata=cal.n, hovertemplate="Tebakan %{x:.0%}, kenyataan %{y:.0%}<br>%{customdata:,} kotak-hari<extra></extra>"))
    calfig.add_annotation(x=0.55, y=0.42, text="tebakan pas", showarrow=False, textangle=-35, font=dict(size=11, color=MUTED))
    ui.quiet_axes(calfig)
    calfig.update_xaxes(range=[0, 1], tickvals=[0, .25, .5, .75, 1], tickformat=".0%", constrain="domain", title=dict(text="peluang yang ditebak ApiDini", font=dict(size=12, color=MUTED)))
    calfig.update_yaxes(range=[0, 1], tickvals=[0, .25, .5, .75, 1], tickformat=".0%", scaleanchor="x", constrain="domain", title=dict(text="yang benar-benar terjadi", font=dict(size=12, color=MUTED)))
    cl, cr = st.columns([1, 1], gap="large")
    with cl:
        st.plotly_chart(ui.style(calfig, 360, margin=dict(l=8, r=8, t=8, b=44)), config=PLOT_CONFIG, width="stretch")
    with cr:
        st.markdown(f"Dari {num(len(data))} kotak-hari di tahun ini, {data.y.mean():.0%} benar-benar diikuti titik panas. "
                    "Kotak-kotak dikelompokkan menurut peluang yang ditebak. Kalau titik jatuh di garis putus-putus, "
                    "tebakan 30% memang terbukti sekitar 30% dari waktu. Titik yang lebih besar = lebih banyak kotak-hari.")
        st.caption("Tebakan yang jujur membuat peluang bisa dipakai apa adanya, bukan hanya untuk mengurutkan.")

    with st.expander("Angka lengkap (untuk dosen)"):
        columns = {
            "capture@10": ("Tertangkap", "Capture@10: bagian titik panas yang ada di 10 kotak pilihan"),
            "recall": ("Kejadian diperingatkan", "Recall: dari semua kejadian, berapa yang diberi tanda Tinggi"),
            "precision": ("Peringatan terbukti", "Precision: dari semua tanda Tinggi, berapa yang terbukti"),
            "pr_auc": ("Nilai urutan", "PR-AUC, 0 sampai 1"),
            "accuracy": ("Jawaban benar", "Accuracy. Bisa menipu, bandingkan dengan kolom sebelahnya"),
            "accuracy_ambang_akurasi": ("Jawaban benar (ambang akurasi)", "Accuracy bila batasnya dipilih di data "
                                                                          "validasi demi akurasi tertinggi"),
            "balanced_accuracy": ("Akurasi seimbang", "Balanced accuracy: rata-rata ketepatan pada kejadian "
                                                      "dan bukan kejadian"),
            "accuracy_tebak_mayoritas": ("Jika asal jawab", "Akurasi kalau selalu menebak jawaban "
                                                            "yang paling sering")}
        table = pd.DataFrame([{"Cara": NAMES.get(m, m), **{label: v.get(k, float("nan")) if k == "pr_auc" else v.get(k, float("nan")) * 100
                                                          for k, (label, _) in columns.items()}}
                              for m, v in scored.items()])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            label: st.column_config.NumberColumn(help=text, format="%.3f" if k == "pr_auc" else "%.0f%%")
            for k, (label, text) in columns.items()})
        st.caption("Arahkan kursor ke judul kolom untuk melihat istilah teknisnya. "
                   "ApiDini = rata-rata peluang LightGBM dan K-Nearest Neighbor (KNN dari materi kuliah sesi 22). "
                   "LightGBM sendirian, Regresi logistik, Random Forest, K-Nearest Neighbor, Decision Tree, "
                   "dan Naive Bayes dilatih dengan bahan yang sama sebagai pembanding. "
                   "Perhatikan kolom \"Jika asal jawab\": akurasi saja bisa menipu karena hari tanpa api sangat banyak.")

# ---------- Tab 5: cara kerja ----------
with tab_about:
    learn = f"{C.SPLITS['latih'][0][:4]} sampai {C.SPLITS['latih'][1][:4]}"
    st.markdown("### Tiga langkah")
    for column, (title, text) in zip(st.columns(3), (
            ("1. Kumpulkan data", "Titik panas dari satelit, cuaca harian, dan peta lahan gambut."),
            ("2. Komputer belajar", f"Dari kejadian {learn}, komputer mencari pola: keadaan seperti apa yang biasanya "
                                    f"diikuti titik panas. Tiap kotak tiap hari dibekali {len(bundle['features'])} angka."),
            ("3. Beri peringatan", f"Tiap kotak diberi peluang untuk {C.HORIZON} hari ke depan, lalu diurutkan "
                                   "supaya patroli tahu harus ke mana dulu."))):
        column.markdown(f"**{title}**\n\n{text}")

    st.markdown("### Data dibagi menurut waktu")
    spans = pd.DataFrame([dict(tahap=n, mulai=a, selesai=b) for n, (a, b) in (
        ("Latihan", C.SPLITS["latih"]), ("Validasi (2024)", C.SPLITS["validasi"]), ("Ujian akhir 2025", C.SPLITS["uji_2025"]),
        ("Ujian akhir 2026", C.SPLITS["uji_2026"]))])
    tl = px.timeline(spans, x_start="mulai", x_end="selesai", y="tahap", color="tahap", color_discrete_map={
        "Latihan": GREY, "Validasi (2024)": "#6E9AA1", "Ujian akhir 2025": ACCENT, "Ujian akhir 2026": ACCENT})
    tl.update_yaxes(autorange="reversed", title=None, ticks="", showgrid=False, tickfont=dict(size=13, color=INK))
    tl.update_xaxes(title=None, showgrid=False, tickfont=dict(size=12, color=MUTED))
    st.plotly_chart(ui.style(tl, 190, margin=dict(l=8, r=8, t=4, b=24)), config=PLOT_CONFIG, width="stretch")
    st.caption(f"Komputer hanya belajar dari bagian paling atas. Di ujung tiap tahap ada jeda {C.PURGE_DAYS} hari supaya "
               "jawaban tidak bocor ke tahap berikutnya. Data ujian dibuka setelah semua pilihan model dikunci.")
    log = C.OUT / "log_buka_data_uji.txt"
    if log.exists():
        with st.expander("Catatan kapan data ujian dibuka"):
            st.code(log.read_text().strip(), language=None)
            st.caption("Dibuka dua kali. Pembukaan kedua setelah model diganti menjadi rata-rata LightGBM dan KNN; "
                       "kedua catatan tetap kami tampilkan apa adanya.")

    st.markdown("### Yang perlu kamu tahu")
    st.markdown("""
- **Titik panas bukan luas lahan terbakar.** Awan, asap tebal, atau api di dalam gambut bisa tidak terlihat satelit.
- **Data cuacanya hasil hitungan ulang komputer**, bukan alat ukur di lapangan, dan datangnya terlambat beberapa hari.
- **Data titik panas yang paling baru masih sementara** dan bisa berubah.
- **Ulah manusia** (membuka lahan, membuat parit/kanal) belum ikut dihitung.
- **"Indeks cuaca api (FWI)"** kami hitung sendiri; itu bukan sistem peringatan milik BMKG.
""")
    st.caption(f"Sumber: NASA FIRMS (VIIRS NOAA-20; data baru berstatus NRT), cuaca reanalisis ERA5 lewat "
               f"[Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), Global Peatland Map 2.0 (Greifswald Mire "
               f"Centre). Batas wilayah: [geoBoundaries](https://www.geoboundaries.org/), "
               f"© OpenStreetMap contributors (ODbL 1.0). Indeks cuaca api = Fire Weather Index (FWI). "
               f"Cakupan {len(C.PROVINCES)} provinsi, ukuran kotak {C.GRID_DEG}°. Huruf: Archivo (SIL Open Font License 1.1).")
    st.caption("We acknowledge the use of data and/or imagery from NASA's Fire Information for Resource "
               "Management System (FIRMS), part of NASA's Earth Science Data and Information System (ESDIS).")
