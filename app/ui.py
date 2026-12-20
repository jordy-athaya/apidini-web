"""Tampilan ApiDini: warna, gaya, dan pembuat peta kotak.  Dipakai oleh streamlit_app.py."""
import html
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

INK = "#1E2D2B"
MUTED = "#566662"
ACCENT = "#0F5B66"
LINE = "#CBD5CF"
GRID = "#DCE4DF"
PAGE = "#F4F6F4"
GREY = "#8D9C97"
RISK = {"Rendah": "#C9D3CD", "Sedang": "#E39A2D", "Tinggi": "#A5231C"}
FONT = "Archivo, system-ui, sans-serif"

CSS = """
:root{--ink:#1E2D2B;--muted:#566662;--accent:#0F5B66;--line:#CBD5CF;--soft:#DCE4DF;
--rendah:#C9D3CD;--sedang:#E39A2D;--tinggi:#A5231C;--out:cubic-bezier(.23,1,.32,1)}
.adn-head{display:flex;align-items:center;gap:.7rem;margin:0 0 .15rem}
.adn-head img{width:34px;height:34px;display:block}
.adn-head b{font-size:1.45rem;font-weight:600;letter-spacing:-.01em;color:var(--ink)}
.adn-note{color:var(--muted);font-size:.9rem;margin:0 0 .75rem;max-width:62ch}
.sw{display:inline-block;width:.78em;height:.78em;border-radius:2px;margin-right:.4em;
vertical-align:-.02em;background:var(--c);box-shadow:inset 0 0 0 1px rgba(30,45,43,.28)}
.key{display:flex;flex-wrap:wrap;gap:.4rem 1.4rem;font-size:.875rem;color:var(--muted);margin:.2rem 0 .6rem}
.pl{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(21rem,1fr));column-gap:2.5rem}
.pl li{display:grid;grid-template-columns:1.5rem 1fr auto;column-gap:.7rem;row-gap:.2rem;
padding:.7rem .3rem;border-top:1px solid var(--line);transition:background-color 120ms ease-out}
@media (hover:hover) and (pointer:fine){.pl li:hover{background:rgba(15,91,102,.07)}}
.pl .rk{color:var(--muted);font-variant-numeric:tabular-nums}
.pl .nm{font-weight:600}
.pl .nm small{font-weight:400;color:var(--muted);margin-left:.4rem}
.pl .pv{font-weight:600;font-variant-numeric:tabular-nums;text-align:right}
.pl .meter{grid-column:2/4;height:4px;background:var(--soft);border-radius:2px;overflow:hidden}
.pl .meter i{display:block;height:100%;background:var(--accent);transform-origin:left center;
animation:fill 380ms var(--out) both;animation-delay:var(--d,0ms)}
.pl .why{grid-column:2/4;color:var(--muted);font-size:.85rem;line-height:1.4}
.pl .sub{grid-column:2/4;display:flex;justify-content:space-between;gap:1rem;font-size:.85rem;color:var(--muted)}
.pl a,.adn-link{color:var(--accent);text-underline-offset:3px;border-radius:2px}
.pl a:focus-visible,.adn-link:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@keyframes fill{from{transform:scaleX(0)}}
.vd{display:grid;grid-template-columns:1fr;gap:.15rem;padding:.65rem 0;border-top:1px solid var(--line)}
.vd b{font-weight:600}
.vd .up{color:var(--accent)} .vd .down{color:var(--tinggi)} .vd .flat{color:var(--muted)}
.vd span{color:var(--muted);font-size:.875rem}
.tally{display:flex;gap:1.6rem;font-variant-numeric:tabular-nums;margin:.2rem 0 .6rem}
.tally div{display:flex;flex-direction:column}
.tally b{font-size:1.5rem;font-weight:600;line-height:1.1}
.tally small{color:var(--muted)}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stDownloadButton"] button{
transition:transform 120ms var(--out),background-color 120ms ease-out,border-color 120ms ease-out}
[data-testid="stBaseButton-secondary"]:active,[data-testid="stBaseButton-primary"]:active,
[data-testid="stDownloadButton"] button:active{transform:scale(.97)}
@media (prefers-reduced-motion:reduce){
.pl .meter i{animation:none}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-primary"],
[data-testid="stDownloadButton"] button{transition:none}
[data-testid="stBaseButton-secondary"]:active,[data-testid="stBaseButton-primary"]:active{transform:none}}
"""


def inject_css():
    st.html(f"<style>{CSS}</style>")


def swatch(level):
    return f'<span class="sw" style="--c:{RISK[level]}"></span>'


def gradient_key(unit, top):
    """Legenda untuk skala berurutan: batang landai dari pucat ke gelap, angka di kedua ujung."""
    return (f'<div class="key"><span>0 {html.escape(unit)}</span>'
            '<span style="display:inline-block;width:9rem;height:.6rem;border-radius:2px;align-self:center;'
            'background:linear-gradient(90deg,#E9EEEB,#6E9AA1,#0B3F47)"></span>'
            f'<span>{top:.0f} {html.escape(unit)} atau lebih</span></div>')


def key_row(low, high):
    items = (("Rendah", f"di bawah {low:.0%}"), ("Sedang", f"{low:.0%} sampai {high:.0%}"),
             ("Tinggi", f"{high:.0%} atau lebih"))
    return '<div class="key">' + "".join(f"<span>{swatch(k)}{k}, {t}</span>" for k, t in items) + "</div>"


def header():
    st.html('<div class="adn-head"><img src="app/static/logo.png" alt=""><b>ApiDini</b></div>')


def patrol_list(rows):
    """rows: daftar dict(rank, cell, province, p, level, why, url). Dibuat sebagai daftar HTML biasa."""
    delays = (0, 40, 90, 130, 190, 230, 280)
    items = []
    for n, r in enumerate(rows):
        items.append(
            f'<li><span class="rk">{r["rank"]}</span>'
            f'<span class="nm">{swatch(r["level"])}Kotak {r["cell"]}</span>'
            f'<span class="pv">{r["p"]:.0%}</span>'
            f'<span class="meter" role="img" aria-label="Peluang {r["p"]:.0%}">'
            f'<i style="width:{r["p"] * 100:.0f}%;--d:{delays[n % len(delays)]}ms"></i></span>'
            f'<span class="sub"><span>{html.escape(r["province"])}, risiko {r["level"].lower()}</span>'
            f'<a href="{r["url"]}" target="_blank" rel="noopener">Google Maps</a></span>'
            f'<span class="why">{html.escape(r["why"])}</span></li>')
    st.html('<ol class="pl" style="list-style:none">' + "".join(items) + "</ol>")


# ---------- grafik ----------
def style(fig, height=320, **extra):
    base = dict(
        margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK), showlegend=False,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)))
    base.update(extra)
    fig.update_layout(height=height, **base)
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def quiet_axes(fig, **kw):
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, tickcolor=LINE, tickfont=dict(color=MUTED, size=12), **kw)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=MUTED, size=12))
    return fig


class TileMap:
    """Peta kotak 0,5 derajat. Tiap kotak sebuah petak persegi; tanpa peta dasar, jadi tidak butuh internet."""

    def __init__(self, grid, outline, deg):
        self.d = deg
        self.grid = grid
        self.i0, self.j0 = int(grid.i.min()), int(grid.j.min())
        self.ny, self.nx = int(grid.i.max()) - self.i0 + 1, int(grid.j.max()) - self.j0 + 1
        self.xs = [(self.j0 + k + 0.5) * deg for k in range(self.nx)]
        self.ys = [(self.i0 + k + 0.5) * deg for k in range(self.ny)]
        self.ix = {c.cell_id: (c.i - self.i0, c.j - self.j0) for c in grid.itertuples()}
        self.at = {(c.i, c.j): c.cell_id for c in grid.itertuples()}
        self.cx = {c.cell_id: (c.j + 0.5) * deg for c in grid.itertuples()}
        self.cy = {c.cell_id: (c.i + 0.5) * deg for c in grid.itertuples()}
        self.lines = self._outline(outline)
        pr = grid.assign(x=grid.cell_id.map(self.cx), y=grid.cell_id.map(self.cy)).groupby("province")[["x", "y"]].mean()
        self.names = pr

    @staticmethod
    def _outline(outline):
        from shapely.geometry import shape
        xs, ys = [], []
        for f in outline["features"]:
            geom = shape(f["geometry"]).simplify(0.02)
            for poly in getattr(geom, "geoms", [geom]):
                x, y = poly.exterior.xy
                xs += list(x) + [None]
                ys += list(y) + [None]
        return xs, ys

    def cell_at(self, x, y):
        return self.at.get((math.floor(y / self.d), math.floor(x / self.d)))

    def matrix(self, values):
        z = np.full((self.ny, self.nx), np.nan)
        for cid, v in values.items():
            if cid in self.ix:
                z[self.ix[cid]] = v
        return z

    def heat(self, values, scale="risk", cmax=None, title=""):
        z = self.matrix(values)
        common = dict(x=self.xs, y=self.ys, z=z, xgap=2, ygap=2, hoverinfo="skip", showscale=False, connectgaps=False)
        if scale == "risk":
            col = [[0, RISK["Rendah"]], [1 / 3, RISK["Rendah"]], [1 / 3, RISK["Sedang"]], [2 / 3, RISK["Sedang"]],
                   [2 / 3, RISK["Tinggi"]], [1, RISK["Tinggi"]]]
            return go.Heatmap(colorscale=col, zmin=-0.5, zmax=2.5, **common)
        col = [[0, "#E9EEEB"], [0.5, "#6E9AA1"], [1, "#0B3F47"]]
        return go.Heatmap(colorscale=col, zmin=0, zmax=cmax, **common)

    def outline_trace(self):
        x, y = self.lines
        return go.Scatter(x=x, y=y, mode="lines", line=dict(color="#5F716C", width=1), hoverinfo="skip", showlegend=False)

    def hover_trace(self, cells, text):
        return go.Scatter(x=[self.cx[c] for c in cells], y=[self.cy[c] for c in cells], mode="markers",
                          marker=dict(size=18, opacity=0), selected=dict(marker=dict(opacity=0)),
                          unselected=dict(marker=dict(opacity=0)), text=text, hovertemplate="%{text}<extra></extra>",
                          showlegend=False)

    def ring(self, cells, name="", color=INK, symbol="square-open", size=20, width=2.5):
        cells = [c for c in cells if c in self.cx]
        return go.Scatter(x=[self.cx[c] for c in cells], y=[self.cy[c] for c in cells], mode="markers", name=name,
                          marker=dict(symbol=symbol, size=size, color=color, line=dict(color=color, width=width)),
                          hoverinfo="skip")

    def dots(self, cells, counts, name="Titik panas yang muncul"):
        cells = list(cells)
        size = [6 + min(c, 60) ** 0.5 * 1.6 for c in counts]
        return [go.Scatter(x=[self.cx[c] for c in cells], y=[self.cy[c] for c in cells], mode="markers", hoverinfo="skip",
                           marker=dict(size=[s + 4 for s in size], color="#FFFFFF"), showlegend=False),
                go.Scatter(x=[self.cx[c] for c in cells], y=[self.cy[c] for c in cells], mode="markers", name=name,
                           text=[f"Kotak {c}: {n:.0f} titik panas muncul" for c, n in zip(cells, counts)],
                           hovertemplate="%{text}<extra></extra>", marker=dict(size=size, color=INK))]

    def label_notes(self):
        """Nama provinsi sebagai catatan kecil berlatar tipis, supaya terbaca di atas kotak berwarna."""
        return [dict(x=x, y=y, text=n, showarrow=False, font=dict(size=11, color=INK), align="center",
                     bgcolor="rgba(244,246,244,.82)", borderpad=2)
                for n, x, y in zip([n.replace(" ", "<br>", 1) for n in self.names.index], self.names.x, self.names.y)]

    def frame(self, fig, height=None, labels=False):
        x0, x1 = self.xs[0] - self.d, self.xs[-1] + self.d
        y0, y1 = self.ys[0] - self.d, self.ys[-1] + self.d
        xt = [t for t in range(int(math.ceil(x0)), int(x1) + 1) if t % 4 == 0]
        yt = [t for t in range(int(math.ceil(y0)), int(y1) + 1) if t % 2 == 0]
        fig.update_xaxes(range=[x0, x1], tickvals=xt, ticktext=[f"{t}°T" for t in xt], showgrid=False, zeroline=False,
                         showline=False, ticks="", tickfont=dict(size=11, color=MUTED), fixedrange=True,
                         autorange=False, constrain="domain")
        fig.update_yaxes(range=[y0, y1], tickvals=yt, ticktext=[f"{abs(t)}°{'S' if t < 0 else 'U' if t > 0 else ''}" for t in yt],
                         showgrid=False, zeroline=False, showline=False, ticks="", scaleanchor="x", scaleratio=1,
                         tickfont=dict(size=11, color=MUTED), fixedrange=True, autorange=False, constrain="domain")
        if labels:
            fig.update_layout(annotations=self.label_notes())
        return style(fig, height or 420, dragmode=False, hovermode="closest", margin=dict(l=28, r=4, t=4, b=22))
