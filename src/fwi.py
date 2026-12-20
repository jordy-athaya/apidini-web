"""Canadian Forest Fire Weather Index (Van Wagner 1987). Pembanding "ala Spartan BMKG".

Input harian: suhu (C), RH (%), angin (km/jam) pukul 12:00 lokal, hujan 24 jam (mm).
Untuk daerah khatulistiwa (10 LS - 10 LU) faktor panjang hari dibuat tetap.
Catatan jujur: ini BUKAN sistem Spartan asli (BMKG punya input dan kalibrasi sendiri).
"""
from math import exp, log, sqrt

LE_EQUATOR, LF_EQUATOR = 9.0, 1.4


def ffmc(t, h, w, r, f0):
    mo = 147.2 * (101 - f0) / (59.5 + f0)
    if r > 0.5:
        rf = r - 0.5
        mr = mo + 42.5 * rf * exp(-100 / (251 - mo)) * (1 - exp(-6.93 / rf))
        if mo > 150:
            mr += 0.0015 * (mo - 150) ** 2 * sqrt(rf)
        mo = min(mr, 250)
    base = 11 * exp((h - 100) / 10) + 0.18 * (21.1 - t) * (1 - exp(-0.115 * h))
    ed = 0.942 * h ** 0.679 + base
    ew = 0.618 * h ** 0.753 + 10 * exp((h - 100) / 10) + 0.18 * (21.1 - t) * (1 - exp(-0.115 * h))
    if mo > ed:
        k = 0.424 * (1 - (h / 100) ** 1.7) + 0.0694 * sqrt(w) * (1 - (h / 100) ** 8)
        m = ed + (mo - ed) * 10 ** (-k * 0.581 * exp(0.0365 * t))
    elif mo < ew:
        dry = (100 - h) / 100
        k = 0.424 * (1 - dry ** 1.7) + 0.0694 * sqrt(w) * (1 - dry ** 8)
        m = ew - (ew - mo) * 10 ** (-k * 0.581 * exp(0.0365 * t))
    else:
        m = mo
    return min(59.5 * (250 - m) / (147.2 + m), 101)


def dmc(t, h, r, p0, le=LE_EQUATOR):
    t = max(t, -1.1)
    if r > 1.5:
        re = 0.92 * r - 1.27
        mo = 20 + exp(5.6348 - p0 / 43.43)
        if p0 <= 33:
            b = 100 / (0.5 + 0.3 * p0)
        elif p0 <= 65:
            b = 14 - 1.3 * log(p0)
        else:
            b = 6.2 * log(p0) - 17.2
        mr = mo + 1000 * re / (48.77 + b * re)
        p0 = max(244.72 - 43.43 * log(mr - 20), 0)
    return p0 + 100 * 1.894 * (t + 1.1) * (100 - h) * le * 1e-6


def dc(t, r, d0, lf=LF_EQUATOR):
    t = max(t, -2.8)
    if r > 2.8:
        qr = 800 * exp(-d0 / 400) + 3.937 * (0.83 * r - 1.27)
        d0 = max(400 * log(800 / qr), 0)
    return d0 + 0.5 * max(0.36 * (t + 2.8) + lf, 0)


def isi(w, f):
    m = 147.2 * (101 - f) / (59.5 + f)
    return 0.208 * exp(0.05039 * w) * 91.9 * exp(-0.1386 * m) * (1 + m ** 5.31 / 4.93e7)


def bui(p, d):
    if p + 0.4 * d == 0:
        return 0.0
    if p <= 0.4 * d:
        u = 0.8 * p * d / (p + 0.4 * d)
    else:
        u = p - (1 - 0.8 * d / (p + 0.4 * d)) * (0.92 + (0.0114 * p) ** 1.7)
    return max(u, 0.0)


def fwi(r_isi, u):
    fd = 0.626 * u ** 0.809 + 2 if u <= 80 else 1000 / (25 + 108.64 * exp(-0.023 * u))
    b = 0.1 * r_isi * fd
    return exp(2.72 * (0.434 * log(b)) ** 0.647) if b > 1 else b


def series(temp, rh, wind, rain, le=LE_EQUATOR, lf=LF_EQUATOR):
    """Hitung berurutan untuk satu sel. Mengembalikan list dict per hari."""
    f, p, d, out = 85.0, 6.0, 15.0, []      # nilai awal standar
    for t, h, w, r in zip(temp, rh, wind, rain):
        h = min(max(h, 0.0), 100.0)
        f, p, d = ffmc(t, h, w, r, f), dmc(t, h, r, p, le), dc(t, r, d, lf)
        i, u = isi(w, f), bui(p, d)
        out.append(dict(ffmc=f, dmc=p, dc=d, isi=i, bui=u, fwi=fwi(i, u)))
    return out
