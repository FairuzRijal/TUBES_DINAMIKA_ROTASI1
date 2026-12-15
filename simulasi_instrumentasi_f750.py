#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulasi Instrumentasi Pengereman Roda Ford F-750 pada Jalan Menurun
--------------------------------------------------------------------
Plant   : model translasi-rotasi (Eq. 1-17 paper), Model A (analitik) & Model B (ODE LSODA)
Sensor  : wheel speed (tone ring / encoder), akselerometer, bias + noise + kuantisasi + filter
Estimasi: torsi pengereman (dari akselerometer dan dari turunan wheel speed)
Monitor : slip ratio, utilisasi adhesi, status Normal/Warning/Critical
Keluaran: output/figures/*.png dan output/results.json
Semua hasil = prediksi simulasi, bukan data eksperimen kendaraan nyata.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Circle
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans", "axes.titlesize": 9,
                     "legend.fontsize": 7.5, "legend.framealpha": 0.9})
COL = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#0072b2", "#333333"]
rng = np.random.default_rng(2026)
R = {}  # kumpulan hasil

# ----------------------------------------------------------------- parameter
g = 9.81
m = 12000.0          # kg  (asumsi rekayasa)
v0 = 60 / 3.6        # m/s (prescribed)
ad = 1.0             # m/s^2 (prescribed)
rw = 0.5154          # m
Iw = 83.0            # kg m^2 total semua roda (model/asumsi)
mu = 0.8
h, L, phif = 1.2, 4.013, 0.40
GR = [6, 8, 10, 12]
w0 = v0 / rw
th = lambda G: np.arctan(G / 100.0)


def plant(G, m=m, ad=ad, rw=rw, Iw=Iw, v0=v0, mu=mu):
    t = th(G)
    Fb = m * g * np.sin(t) + m * ad
    T = Fb * rw + Iw / rw * ad
    eta = Fb / (mu * m * g * np.cos(t))
    Nf = phif * m * g * np.cos(t) + Fb * h / L
    Nr = m * g * np.cos(t) - Nf
    return dict(theta=np.degrees(t), Fb=Fb, T=T, Tin=Iw / rw * ad, eta=eta, Nf=Nf, Nr=Nr,
                tstop=v0 / ad, sstop=v0 ** 2 / (2 * ad))


# ============================================================ 0. Diagram gambar
def fig_fbd():
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    a = np.radians(14)
    d = np.array([np.cos(a), -np.sin(a)]); n = np.array([np.sin(a), np.cos(a)])
    p0 = np.array([0.0, 4.2]); p1 = p0 + 9.0 * d
    ax.add_patch(Polygon([p0, p1, [p1[0], p0[1] + 9 * -np.sin(a) * 1], [p0[0], p1[1]]],
                         closed=True, fc="#f2f2f2", ec="k", lw=1))
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "k", lw=1.5)
    c = p0 + 4.6 * d + 0.75 * n
    box = [c + 1.7 * d + 0.55 * n, c + 1.7 * d - 0.55 * n, c - 1.7 * d - 0.55 * n, c - 1.7 * d + 0.55 * n]
    ax.add_patch(Polygon(box, closed=True, fc="#cfe8f3", ec="k", lw=1.2))
    for k in (-1.1, 1.1):
        ax.add_patch(Circle(c + k * d - 0.55 * n, 0.32, fc="#555", ec="k"))
    ax.text(*(c + 0.1 * n), "Ford F-750", ha="center", va="center", rotation=-14, fontsize=8)

    def arr(vec, col, lab, off=(0, 0)):
        ax.add_patch(FancyArrowPatch(c, c + vec, arrowstyle="-|>", mutation_scale=11, color=col, lw=1.6))
        e = c + vec + np.array(off)
        ax.text(e[0], e[1], lab, color=col, fontsize=8, ha="center", va="center")
    arr(np.array([0, -2.6]), "#d95f02", "mg", (0.0, -0.3))
    arr(2.2 * n, "#1b9e77", "N = mg cos θ", (0.0, 0.3))
    arr(1.9 * d, "#7570b3", "mg sin θ", (0.7, -0.1))
    arr(-2.3 * d, "#e7298a", "F_b (rem)", (-0.7, 0.15))
    # sudut
    q = p0 + 1.4 * d
    t = np.linspace(0, a, 20)
    ax.plot(p0[0] + 2.2 * np.cos(-t) * 0 + 2.2 * np.cos(t) * 0 + 2.0 * np.cos(np.linspace(0, -a, 20)),
            p0[1] + 2.0 * np.sin(np.linspace(0, -a, 20)), "k", lw=0.8)
    ax.text(p0[0] + 2.3, p0[1] - 0.25, "θ", fontsize=9)
    ax.annotate("", xy=c + 3.3 * d + 0.0 * n, xytext=c + 2.2 * d, arrowprops=dict(arrowstyle="->", color="k"))
    ax.text(*(c + 3.5 * d + 0.5 * n), "arah gerak", fontsize=7.5)
    ax.set_xlim(-0.5, 10); ax.set_ylim(0.8, 6)
    fig.savefig(f"{FIG}/fig01_fbd.png"); plt.close(fig)


def fig_block():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set_xlim(0, 14); ax.set_ylim(-0.5, 5.2); ax.axis("off"); ax.grid(False)

    def box(x, y, w, hh, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc=fc, ec="k", lw=1))
        ax.text(x + w / 2, y + hh / 2, txt, ha="center", va="center", fontsize=6.6)

    def ar(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.2))
    box(0.1, 1.9, 2.6, 1.5, "PLANT\nKendaraan + roda\n(ω, a, v, Tb, Fx)", "#fde0c5")
    box(3.4, 3.35, 3.0, 1.5, "Sensor wheel speed\ntone ring / encoder\n(+bias, noise,\nkuantisasi)", "#cfe8f3")
    box(3.4, 1.95, 3.0, 1.0, "Akselerometer longitudinal\n(+bias, noise)", "#cfe8f3")
    box(3.4, 0.4, 3.0, 1.1, "Referensi kecepatan\n(radar/GNSS, asumsi)", "#cfe8f3")
    box(7.1, 1.9, 2.6, 1.5, "Signal conditioning\n+ ADC + DAQ\n(fs = 50 Hz)", "#d9f0d3")
    box(10.2, 1.9, 1.9, 1.5, "Estimasi\nfilter τf\nTb, Fx, s, η", "#e6dff0")
    box(12.4, 1.9, 1.5, 1.5, "Monitoring\nNormal /\nWarning /\nCritical", "#f9d5e5")
    ar(2.8, 3.0, 3.4, 4.0); ar(2.8, 2.65, 3.4, 2.45); ar(2.8, 2.2, 3.4, 1.0)
    ar(6.4, 4.0, 7.1, 3.1); ar(6.4, 2.45, 7.1, 2.65); ar(6.4, 1.0, 7.1, 2.2)
    ar(9.7, 2.65, 10.2, 2.65); ar(12.1, 2.65, 12.4, 2.65)
    ax.text(7.0, -0.2, "Tidak ada kontrol tertutup: sistem hanya mengukur, mengestimasi, dan memantau.",
            ha="center", fontsize=7.2, style="italic")
    fig.savefig(f"{FIG}/fig02_blok.png"); plt.close(fig)


fig_fbd(); fig_block()

# ======================================================= 1. Hasil statis (Tabel)
tab = {G: plant(G) for G in GR}
R["static"] = {str(G): {k: float(v) for k, v in tab[G].items()} for G in GR}
for G in GR:
    t = tab[G]
    t["inertia_pct"] = 100 * t["Tin"] / t["T"]
R["inertia_pct"] = {str(G): float(tab[G]["inertia_pct"]) for G in GR}

# eta aksel (mu=0.3, 70:30) dan lainnya
kf = 0.7
etaf = {}
for mu_s in (0.8, 0.3):
    etaf[mu_s] = [kf * tab[G]["Fb"] / (mu_s * tab[G]["Nf"]) for G in GR]
etar = {mu_s: [(1 - kf) * tab[G]["Fb"] / (mu_s * tab[G]["Nr"]) for G in GR] for mu_s in (0.8, 0.3)}
R["etaf"] = {str(k): [float(x) for x in v] for k, v in etaf.items()}
R["etar"] = {str(k): [float(x) for x in v] for k, v in etar.items()}
R["eta_total_mu03"] = [float(tab[G]["Fb"] / (0.3 * m * g * np.cos(th(G)))) for G in GR]

gg = np.linspace(4, 14, 60)
pp = [plant(G) for G in gg]
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
ax[0, 0].plot(gg, [p["Fb"] / 1e3 for p in pp], color=COL[0]); ax[0, 0].plot(GR, [tab[G]["Fb"] / 1e3 for G in GR], "o", color=COL[1])
ax[0, 0].set(title="(a) Gaya pengereman F_b", xlabel="Gradien (%)", ylabel="F_b (kN)")
Tg = np.array([p["T"] for p in pp]) / 1e3; Ti = np.array([p["Tin"] for p in pp]) / 1e3
ax[0, 1].fill_between(gg, 0, Tg - Ti, color=COL[4], alpha=.6, label="F_b·r_w")
ax[0, 1].fill_between(gg, Tg - Ti, Tg, color=COL[1], alpha=.9, label="(ΣI_w/r_w)·a_d")
ax[0, 1].set(title="(b) Torsi total & kontribusi inersia", xlabel="Gradien (%)", ylabel="T_tot (kN·m)"); ax[0, 1].legend(loc="upper left")
ax[1, 0].plot(gg, [p["eta"] for p in pp], color=COL[0], label="η total, μ=0.8")
ax[1, 0].plot(gg, [kf * p["Fb"] / (0.8 * p["Nf"]) for p in pp], "--", color=COL[4], label="η_f, μ=0.8, 70:30")
ax[1, 0].plot(gg, [kf * p["Fb"] / (0.3 * p["Nf"]) for p in pp], color=COL[3], label="η_f, μ=0.3, 70:30")
ax[1, 0].axhline(1, color="k", ls=":", lw=1); ax[1, 0].text(4.1, 1.03, "batas adhesi η=1", fontsize=7)
ax[1, 0].set(title="(c) Utilisasi adhesi", xlabel="Gradien (%)", ylabel="η"); ax[1, 0].legend(loc="center left")
ax[1, 1].plot(gg, [p["Nf"] / 1e3 for p in pp], color=COL[2], label="N_f (depan)")
ax[1, 1].plot(gg, [p["Nr"] / 1e3 for p in pp], color=COL[1], label="N_r (belakang)")
ax[1, 1].set(title="(d) Load transfer kuasi-statik", xlabel="Gradien (%)", ylabel="Gaya normal (kN)"); ax[1, 1].legend()
fig.tight_layout(); fig.savefig(f"{FIG}/fig03_statik.png"); plt.close(fig)

# ======================================================= 2. Rotasi: Model A vs B
tA = np.arange(0, v0 / ad + 1.0, 0.02)
def omegaA(t, a_d=ad): return np.clip(w0 - a_d / rw * t, 0, None)

modelB = {}
for G in GR:
    t_ = th(G); Tb = tab[G]["T"]
    meff = m + Iw / rw ** 2
    f = lambda t, y: [(m * g * np.sin(t_) - Tb / rw) / meff, y[0], y[0] / rw]
    ev = lambda t, y: y[0]; ev.terminal = True; ev.direction = -1
    sol = solve_ivp(f, [0, 20], [v0, 0, 0], method="LSODA", rtol=1e-9, atol=1e-10, max_step=0.02,
                    events=ev, t_eval=np.arange(0, 20, 0.02))
    tB = sol.t; vB = sol.y[0]; sB = sol.y[1]; phB = sol.y[2]
    ts_ = sol.t_events[0][0]
    modelB[G] = dict(t=tB, v=vB, s=sB, ph=phB, tstop=ts_, sstop=sol.y_events[0][0][1], phstop=sol.y_events[0][0][2])
rpmA = lambda t: omegaA(t) * 60 / (2 * np.pi)
ver = {}
for G in GR:
    b = modelB[G]; k = b["t"] <= b["tstop"]
    rm = np.sqrt(np.mean((b["v"][k] / rw * 60 / (2 * np.pi) - rpmA(b["t"][k])) ** 2))
    ver[str(G)] = dict(tA=v0 / ad, tB=float(b["tstop"]), sA=v0 ** 2 / (2 * ad), sB=float(b["sstop"]),
                       NA=float(v0 ** 2 / (2 * ad) / rw / (2 * np.pi)), NB=float(b["phstop"] / (2 * np.pi)),
                       rmse_rpm=float(rm), consist=float(abs(b["sstop"] - rw * b["phstop"])))
R["verifikasi"] = ver
R["w0_rad"] = float(w0); R["rpm0"] = float(w0 * 60 / (2 * np.pi)); R["alpha"] = float(ad / rw)

# torsi tetap (dari 6%)
T6 = tab[6]["T"]; fixed = {}
for G in GR:
    t_ = th(G); meff = m + Iw / rw ** 2
    a_net = (m * g * np.sin(t_) - T6 / rw) / meff       # >0 = percepatan
    adec = -a_net
    ts_ = v0 / adec if adec > 0 else np.inf
    fixed[G] = dict(adec=float(adec), tstop=float(ts_), sstop=float(v0 ** 2 / (2 * adec)) if adec > 0 else np.inf)
R["torsi_tetap"] = {str(k): v for k, v in fixed.items()}

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
b = modelB[10]
ax[0, 0].plot(tA, rpmA(tA), color=COL[0], lw=2, label="Model A (analitik)")
ax[0, 0].plot(b["t"][::40], b["v"][::40] / rw * 60 / (2 * np.pi), "o", ms=3.5, color=COL[1], label="Model B (ODE LSODA)")
ax[0, 0].set(title="(a) Kecepatan roda ω (rpm)", xlabel="Waktu (s)", ylabel="rpm"); ax[0, 0].legend(); ax[0, 0].set_xlim(0, 17.5)
ax[0, 1].plot(tA, np.where(tA <= v0 / ad, ad / rw, 0), color="k", lw=2, label="Target a_d = 1.0 m/s² (semua gradien)")
tt = np.linspace(0, 40, 400)
for i, G in enumerate(GR):
    ad_ = fixed[G]["adec"]
    ax[0, 1].plot([0, fixed[G]["tstop"]], [ad_ / rw] * 2, color=COL[i % 4], ls="--", lw=1.3, label=f"torsi tetap 9.98 kN·m, {G}%")
ax[0, 1].set(title="(b) Perlambatan sudut |α|", xlabel="Waktu (s)", ylabel="|α| (rad/s²)"); ax[0, 1].legend(fontsize=6.0, loc="upper right"); ax[0, 1].set_xlim(0, 40); ax[0, 1].set_ylim(0, 2.6)
for i, G in enumerate(GR):
    ad_ = fixed[G]["adec"]; tt = np.linspace(0, fixed[G]["tstop"], 300)
    ax[1, 0].plot(tt, np.clip(w0 - ad_ / rw * tt, 0, None) * 60 / (2 * np.pi), color=COL[i], label=f"{G}%  (t_stop={fixed[G]['tstop']:.1f} s)")
ax[1, 0].plot(tA, rpmA(tA), color="k", ls=":", label="target 1.0 m/s²")
ax[1, 0].set(title="(c) Wheel speed bila torsi tetap = T_tot(6%)", xlabel="Waktu (s)", ylabel="rpm"); ax[1, 0].legend(fontsize=6.5)
for i, G in enumerate(GR):
    Pk = tab[G]["T"] * omegaA(tA) / 1e3
    ax[1, 1].plot(tA, Pk, color=COL[i], label=f"{G}%")
    tab[G]["Ebrake"] = float(np.trapezoid(tab[G]["T"] * omegaA(tA), tA) / 1e6)
ax[1, 1].set(title="(d) Daya pengereman P = T_tot·ω", xlabel="Waktu (s)", ylabel="P (kW)"); ax[1, 1].legend(title="gradien", ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig04_rotasi.png"); plt.close(fig)
R["Ebrake_MJ"] = {str(G): tab[G]["Ebrake"] for G in GR}
R["Ppeak_kW"] = {str(G): float(tab[G]["T"] * w0 / 1e3) for G in GR}

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for i, G in enumerate(GR):
    ad_ = fixed[G]["adec"]; tt = np.linspace(0, fixed[G]["tstop"], 300)
    vv = np.clip(v0 - ad_ * tt, 0, None)
    ax[0].plot(tt, vv * 3.6, color=COL[i], label=f"{G}%")
    ax[1].plot(tt, (v0 * tt - 0.5 * ad_ * tt ** 2), color=COL[i], label=f"{G}%")
    ax[2].plot(tt, (v0 * tt - 0.5 * ad_ * tt ** 2) / rw / (2 * np.pi), color=COL[i])
ax[0].set(title="(a) Kecepatan kendaraan", xlabel="t (s)", ylabel="km/h"); ax[0].legend()
ax[1].set(title="(b) Jarak tempuh", xlabel="t (s)", ylabel="s (m)")
ax[2].set(title="(c) Jumlah putaran roda", xlabel="t (s)", ylabel="N_rev")
fig.tight_layout(); fig.savefig(f"{FIG}/fig05_torsi_tetap.png"); plt.close(fig)

# ======================================================= 3. Sensor
G0 = 10
fs = 50.0; dts = 1 / fs
tf_ = np.arange(-2, 18, 0.001)
tsa = np.arange(-2, 18, dts)
w_true_f = np.where(tf_ < 0, w0, np.clip(w0 - ad / rw * tf_, 0, None))
phi_f = np.concatenate([[0], np.cumsum(0.5 * (w_true_f[1:] + w_true_f[:-1]) * 0.001)])
phi_s = np.interp(tsa, tf_, phi_f)
w_true = np.interp(tsa, tf_, w_true_f)
a_true = np.where((tsa >= 0) & (tsa < v0 / ad), -ad, 0.0)
rpm_true = w_true * 60 / (2 * np.pi)
win = (tsa >= 0) & (tsa <= v0 / ad - 0.5)


def wheel_sensor(phi_s, N, win_t, b_rpm, s_rpm, rg):
    k = max(int(round(win_t / dts)), 1)
    cnt = np.floor((phi_s + rg.uniform(0, 2 * np.pi / N)) * N / (2 * np.pi))
    om = np.zeros_like(phi_s)
    for i in range(1, len(phi_s)):
        j = max(i - k, 0)
        om[i] = (cnt[i] - cnt[j]) * 2 * np.pi / (N * (i - j) * dts)
    om[0] = om[1]
    return om * 60 / (2 * np.pi) + b_rpm + rg.normal(0, s_rpm, om.shape)


def acc_sensor(a_true, ba, sa, tau, rg):
    am = a_true + ba + rg.normal(0, sa, a_true.shape)
    af = np.zeros_like(am); k = dts / (tau + dts)
    for i in range(1, len(am)):
        af[i] = af[i - 1] + k * (am[i] - af[i - 1])
    return am, af


SENS = dict(bias_rpm=0.5, sig_rpm=0.5, ba=0.05, sa=0.10, tau=0.2)
CFG = {"Tone ring 100 gigi, jendela 0.10 s": (100, 0.10), "Encoder 4096 CPR, jendela 0.02 s": (4096, 0.02)}
sens_stats = {}
for name, (N, wt) in CFG.items():
    errs = []; rm = []; mn = []; sd = []
    for _ in range(100):
        e = wheel_sensor(phi_s, N, wt, SENS["bias_rpm"], SENS["sig_rpm"], rng) - rpm_true
        errs.append(e[win]); rm.append(np.sqrt(np.mean(e[win] ** 2))); mn.append(np.mean(e[win])); sd.append(np.std(e[win]))
    sens_stats[name] = dict(rmse=float(np.mean(rm)), rmse_sd=float(np.std(rm)), mean=float(np.mean(mn)), std=float(np.mean(sd)),
                            dq_rpm=float(60 / (N * wt)))
R["sensor_wheel"] = sens_stats
# contoh satu realisasi
rg1 = np.random.default_rng(7)
rpm_ring = wheel_sensor(phi_s, 100, 0.10, SENS["bias_rpm"], SENS["sig_rpm"], rg1)
rpm_enc = wheel_sensor(phi_s, 4096, 0.02, SENS["bias_rpm"], SENS["sig_rpm"], rg1)
am, af = acc_sensor(a_true, SENS["ba"], SENS["sa"], SENS["tau"], rg1)

# statistik akselerometer
am_mc = []; af_mc = []
for _ in range(100):
    am_, af_ = acc_sensor(a_true, SENS["ba"], SENS["sa"], SENS["tau"], rng)
    am_mc.append(np.sqrt(np.mean((am_[win] - a_true[win]) ** 2)))
    af_mc.append(np.sqrt(np.mean((af_[win] - a_true[win]) ** 2)))
ss = (tsa > 4) & (tsa < 15)
R["sensor_acc"] = dict(rmse_raw=float(np.mean(am_mc)), rmse_filt=float(np.mean(af_mc)),
                       mean_ss=float(np.mean(af[ss])), std_ss_raw=float(np.std(am[ss])), std_ss_filt=float(np.std(af[ss])),
                       t63=float(SENS["tau"]))
# sapuan tau
taus = np.logspace(-2, 0.6, 22); rm_t = []; rm_lag = []
for tau in taus:
    r = [np.sqrt(np.mean((acc_sensor(a_true, SENS["ba"], SENS["sa"], tau, rng)[1][win] - a_true[win]) ** 2)) for _ in range(40)]
    rm_t.append(np.mean(r))
    r0 = [np.sqrt(np.mean((acc_sensor(a_true, 0.0, 0.0, tau, rng)[1][win] - a_true[win]) ** 2)) for _ in range(1)]
    rm_lag.append(r0[0])
rm_t = np.array(rm_t); rm_lag = np.array(rm_lag)
iopt = int(np.argmin(rm_t)); R["tau_opt"] = float(taus[iopt]); R["tau_opt_rmse"] = float(rm_t[iopt])

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.4))
ax[0, 0].plot(tsa, rpm_true, "k", lw=1.6, label="true (plant)")
ax[0, 0].plot(tsa, rpm_ring, color=COL[1], lw=0.8, label="terukur: tone ring 100 gigi")
ax[0, 0].plot(tsa, rpm_enc, color=COL[4], lw=0.8, label="terukur: encoder 4096 CPR")
ax[0, 0].set(title="(a) Wheel speed: true vs terukur", xlabel="t (s)", ylabel="rpm"); ax[0, 0].legend(fontsize=6.5, loc="lower left")
ins = ax[0, 0].inset_axes([0.56, 0.55, 0.40, 0.38]); ins.plot(tsa, rpm_true, "k"); ins.plot(tsa, rpm_ring, color=COL[1], lw=.8); ins.plot(tsa, rpm_enc, color=COL[4], lw=.8)
ins.set_xlim(6, 8); ins.set_ylim(rpm_true[np.argmin(abs(tsa - 7))] - 15, rpm_true[np.argmin(abs(tsa - 7))] + 15); ins.tick_params(labelsize=6); ins.grid(False)
ax[0, 1].plot(tsa, rpm_ring - rpm_true, color=COL[1], lw=.8, label="error tone ring")
ax[0, 1].plot(tsa, rpm_enc - rpm_true, color=COL[4], lw=.8, label="error encoder")
ax[0, 1].axhline(0, color="k", lw=.6); ax[0, 1].set(title="(b) Error pengukuran e_y = y_m − y_true", xlabel="t (s)", ylabel="Δrpm"); ax[0, 1].legend(fontsize=6.5)
ax[1, 0].plot(tsa, am, color="#aaaaaa", lw=.7, label="a_m (mentah)")
ax[1, 0].plot(tsa, af, color=COL[2], lw=1.5, label=f"a_f (filter τ_f={SENS['tau']} s)")
ax[1, 0].plot(tsa, a_true, "k", lw=1.3, label="a true")
ax[1, 0].set(title="(c) Akselerometer longitudinal", xlabel="t (s)", ylabel="a (m/s²)"); ax[1, 0].legend(fontsize=6.5, loc="lower right")
ax[1, 1].loglog(taus, rm_t, "o-", ms=3, color=COL[0], label="RMSE total (bias+noise+lag)")
ax[1, 1].loglog(taus, rm_lag, "s--", ms=3, color=COL[1], label="komponen lag saja")
ax[1, 1].axvline(taus[iopt], color="k", ls=":"); ax[1, 1].text(taus[iopt] * 1.1, rm_t.max() * .6, f"τ_f opt≈{taus[iopt]:.2f} s", fontsize=7)
ax[1, 1].set(title="(d) Trade-off filter: noise vs lag", xlabel="τ_f (s)", ylabel="RMSE a (m/s²)"); ax[1, 1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig06_sensor.png"); plt.close(fig)

# ======================================================= 4. Estimasi torsi
def estimator_run(rg, dm=0.0, dr=0.0, dth_deg=0.0, dba=0.0, dI=0.0, tau=0.5, sens_noise=True):
    sa_ = SENS["sa"] if sens_noise else 0.0
    am_, af_ = acc_sensor(a_true, SENS["ba"] + dba, sa_, tau, rg)
    rpm_ = wheel_sensor(phi_s, 4096, 0.02, SENS["bias_rpm"] if sens_noise else 0, SENS["sig_rpm"] if sens_noise else 0, rg)
    # estimator A: akselerometer
    mh, rh, Ih = m * (1 + dm), rw * (1 + dr), Iw * (1 + dI)
    thh = th(G0) + np.radians(dth_deg)
    adA = -af_
    TA = (mh * g * np.sin(thh) + mh * adA) * rh + Ih / rh * adA
    # estimator B: slope LS wheel speed (1 s)
    vm = rpm_ * 2 * np.pi / 60 * rh
    n = 50; x = np.arange(n) * dts; xc = x - x.mean(); kern = xc / np.sum(xc ** 2)
    slope = np.zeros_like(vm)
    slope[n - 1:] = np.convolve(vm, kern[::-1], mode="valid")
    adB = -slope
    TB = (mh * g * np.sin(thh) + mh * adB) * rh + Ih / rh * adB
    return TA, TB


def T_true_ts():
    Fb = np.where((tsa >= 0) & (tsa < v0 / ad), m * g * np.sin(th(G0)) + m * ad, m * g * np.sin(th(G0)))
    adt = np.where((tsa >= 0) & (tsa < v0 / ad), ad, 0.0)
    return Fb * rw + Iw / rw * adt


Tt = T_true_ts()
rg1 = np.random.default_rng(11)
TA, TB = estimator_run(rg1, dm=0.03, dr=0.01, dth_deg=0.1)
R["T_true"] = float(Tt[ss].mean())
ssw = (tsa > 4) & (tsa < 15)
rel = lambda T: 100 * (T[ssw] - Tt[ssw]) / Tt[ssw]

# OAT
oat = {}
for name, kw in [("Massa +5%", dict(dm=0.05, dba=-SENS["ba"])), ("Radius gulir +1%", dict(dr=0.01, dba=-SENS["ba"])),
                 ("Inklinasi +0.1°", dict(dth_deg=0.1, dba=-SENS["ba"])),
                 ("Bias akselerometer +0.05 m/s²", dict(dba=0.0)), ("Inersia roda +10%", dict(dI=0.10, dba=-SENS["ba"]))]:
    TA_, TB_ = estimator_run(np.random.default_rng(3), sens_noise=False, **kw)
    oat[name] = (float(np.mean(100 * (TA_[ssw] - Tt[ssw]) / Tt[ssw])), float(np.mean(100 * (TB_[ssw] - Tt[ssw]) / Tt[ssw])))
R["oat"] = oat
# Monte Carlo
mcA = []; mcB = []
for _ in range(300):
    TA_, TB_ = estimator_run(rng, dm=rng.normal(0, 0.03), dr=rng.normal(0, 0.005), dth_deg=rng.normal(0, 0.1),
                             dba=rng.normal(0, 0.05) - SENS["ba"], dI=rng.normal(0, 0.10))
    mcA.append(np.mean(100 * (TA_[ssw] - Tt[ssw]) / Tt[ssw])); mcB.append(np.mean(100 * (TB_[ssw] - Tt[ssw]) / Tt[ssw]))
mcA = np.array(mcA); mcB = np.array(mcB)
R["mc_torque"] = dict(A_mean=float(mcA.mean()), A_std=float(mcA.std()), A_p2_5=float(np.percentile(mcA, 2.5)), A_p97_5=float(np.percentile(mcA, 97.5)),
                      B_mean=float(mcB.mean()), B_std=float(mcB.std()), B_p2_5=float(np.percentile(mcB, 2.5)), B_p97_5=float(np.percentile(mcB, 97.5)))
R["torque_single"] = dict(A_mean_rel=float(rel(TA).mean()), A_rmse_kNm=float(np.sqrt(np.mean((TA[ssw] - Tt[ssw]) ** 2)) / 1e3),
                          B_mean_rel=float(rel(TB).mean()), B_rmse_kNm=float(np.sqrt(np.mean((TB[ssw] - Tt[ssw]) ** 2)) / 1e3))
# transien: waktu mencapai 90% langkah
def t90(T):
    T0 = Tt[tsa < -0.1].mean(); T1 = Tt[ssw].mean(); lvl = T0 + 0.9 * (T1 - T0)
    idx = np.where((tsa > 0) & (T >= lvl))[0]
    return float(tsa[idx[0]]) if len(idx) else np.nan
R["t90"] = dict(A=t90(TA), B=t90(TB))

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
ax[0, 0].plot(tsa, Tt / 1e3, "k", lw=1.6, label="T_tot true")
ax[0, 0].plot(tsa, TA / 1e3, color=COL[2], lw=.9, label="estimator A (akselerometer)")
ax[0, 0].plot(tsa, TB / 1e3, color=COL[0], lw=.9, label="estimator B (turunan wheel speed)")
ax[0, 0].set(title="(a) Estimasi torsi pengereman (gradien 10%)", xlabel="t (s)", ylabel="T_b,tot (kN·m)"); ax[0, 0].legend(fontsize=6.5, loc="lower right")
ax[0, 1].plot(tsa, (TA - Tt) / 1e3, color=COL[2], lw=.8, label="e_T estimator A")
ax[0, 1].plot(tsa, (TB - Tt) / 1e3, color=COL[0], lw=.8, label="e_T estimator B")
ax[0, 1].axhline(0, color="k", lw=.6); ax[0, 1].set(title="(b) Error estimasi e_T = T̂ − T_true", xlabel="t (s)", ylabel="e_T (kN·m)"); ax[0, 1].legend(fontsize=6.5)
ax[1, 0].hist(mcA, bins=25, color=COL[2], alpha=.7, label=f"A: μ={mcA.mean():.2f}%, σ={mcA.std():.2f}%")
ax[1, 0].hist(mcB, bins=25, color=COL[0], alpha=.6, label=f"B: μ={mcB.mean():.2f}%, σ={mcB.std():.2f}%")
ax[1, 0].set(title="(c) Monte Carlo 300 run: galat relatif keadaan tunak", xlabel="Galat relatif T̂ (%)", ylabel="Jumlah"); ax[1, 0].legend(fontsize=6.5)
names = list(oat.keys()); vals = [oat[k][0] for k in names]
ypos = np.arange(len(names))
ax[1, 1].barh(ypos, vals, color=COL[2]); ax[1, 1].set_yticks(ypos); ax[1, 1].set_yticklabels(names, fontsize=6.3)
ax[1, 1].set(title="(d) Dampak satu sumber galat (estimator A)", xlabel="Galat torsi tunak (%)"); ax[1, 1].invert_yaxis()
fig.tight_layout(); fig.savefig(f"{FIG}/fig07_estimasi_torsi.png"); plt.close(fig)

# ======================================================= 5. Dinamika dua poros & slip
def burck(lam, D, B=10.0, Cc=1.9):
    return D * np.sin(Cc * np.arctan(B * np.clip(lam, 0, 1)))


def two_axle(G, D, kf=0.7, t_ramp=0.3, tmax=45.0, vstop=1.0):
    t_ = th(G); W = m * g * np.cos(t_); Ws = m * g * np.sin(t_)
    Ttot_ = plant(G)["T"]; Thold = Ws * rw; Iax = Iw / 2
    Tc = lambda t: Thold + (Ttot_ - Thold) * np.clip(t / t_ramp, 0, 1)
    Nf0 = phif * W + Ws * h / L; Nr0 = W - Nf0
    lam0f = brentq(lambda l: burck(l, D) - min(kf * Ws / Nf0, 0.99 * D), 0, 0.1089)
    lam0r = brentq(lambda l: burck(l, D) - min((1 - kf) * Ws / Nr0, 0.99 * D), 0, 0.1089)

    def rhs(t, y):
        v, wf, wr, Fl, s = y; vv = max(v, 1e-3)
        lf = (vv - max(wf, 0) * rw) / vv; lr = (vv - max(wr, 0) * rw) / vv
        Nf = phif * W + Fl * h / L; Nr = W - Nf
        Fxf = burck(lf, D) * Nf; Fxr = burck(lr, D) * Nr
        T = Tc(t)
        dwf = (Fxf * rw - kf * T) / Iax; dwr = (Fxr * rw - (1 - kf) * T) / Iax
        if wf <= 0 and dwf < 0: dwf = 0.0
        if wr <= 0 and dwr < 0: dwr = 0.0
        return [(Ws - Fxf - Fxr) / m, dwf, dwr, (Fxf + Fxr - Fl) / 0.02, v]
    ev = lambda t, y: y[0] - vstop; ev.terminal = True; ev.direction = -1
    y0 = [v0, v0 * (1 - lam0f) / rw, v0 * (1 - lam0r) / rw, Ws, 0.0]
    tg = np.arange(0, tmax, 0.001)
    sol = solve_ivp(rhs, [0, tmax], y0, method="LSODA", rtol=1e-6, atol=1e-8, max_step=0.01, events=ev, t_eval=tg)
    t = sol.t; v, wf, wr, Fl, s = sol.y
    vv = np.maximum(v, 1e-3)
    lamf = np.clip((vv - np.maximum(wf, 0) * rw) / vv, 0, 1); lamr = np.clip((vv - np.maximum(wr, 0) * rw) / vv, 0, 1)
    Nf = phif * W + Fl * h / L
    return dict(t=t, v=v, wf=wf, wr=wr, lamf=lamf, lamr=lamr, s=s, Tcmd=np.array([Tc(x) for x in t]), Nf=Nf, W=W, Ws=Ws,
                stopped=bool(len(sol.t_events[0])), t_end=float(t[-1]), kf=kf, G=G, D=D)


S1 = two_axle(10, 0.8); S2 = two_axle(10, 0.3)
def summ(S):
    a_mean = (v0 - S["v"][-1]) / S["t"][-1]
    return dict(stopped=S["stopped"], t_end=S["t_end"], s_end=float(S["s"][-1]), v_end_kmh=float(S["v"][-1] * 3.6),
                lamf_max=float(S["lamf"].max()), lamr_max=float(S["lamr"].max()), a_mean=float(a_mean),
                lamf_ss=float(np.median(S["lamf"][len(S["t"]) // 4:])), Nf_kN=float(np.mean(S["Nf"]) / 1e3),
                t_lock=float(S["t"][np.argmax(S["wf"] < 0.5)]) if np.any(S["wf"] < 0.5) else None)
R["S1"] = summ(S1); R["S2"] = summ(S2)

# ---- instrumentasi pada S1 & S2
S_WARN, S_CRIT, V_MIN, NDEB = 0.10, 0.20, 4.0, 3
ETA_WARN = 0.8


def monitor(S, N, win_t, rg, mu_ref, s_warn=S_WARN, s_crit=S_CRIT):
    T_end = S["t"][-1]; ts = np.arange(0, T_end, dts)
    wf_f = np.interp(S["t"], S["t"], np.maximum(S["wf"], 0)); phf = np.concatenate([[0], np.cumsum(0.5 * (wf_f[1:] + wf_f[:-1]) * 0.001)])
    phs = np.interp(ts, S["t"], phf)
    rpm_m = wheel_sensor(phs, N, win_t, SENS["bias_rpm"], SENS["sig_rpm"], rg)
    vref = np.interp(ts, S["t"], S["v"]) + rg.normal(0, 0.10, ts.shape)
    s_m = np.where(vref > V_MIN, (vref - rpm_m * 2 * np.pi / 60 * rw) / vref, np.nan)
    # eta (kebutuhan gaya dari perintah torsi), poros depan
    Tc = np.interp(ts, S["t"], S["Tcmd"]); Fcmd = Tc / rw
    Nf_e = phif * S["W"] + Fcmd * h / L
    etaf = S["kf"] * Fcmd / (mu_ref * Nf_e)
    def persist(c):
        out = np.zeros_like(c, dtype=bool); cnt = 0
        for i, x in enumerate(c):
            cnt = cnt + 1 if x else 0
            out[i] = cnt >= NDEB
        return out
    sm = np.nan_to_num(s_m, nan=-1)
    crit = persist(sm >= s_crit) | persist(etaf >= 1.0)
    warn = persist(sm >= s_warn) | persist(etaf >= ETA_WARN)
    status = np.where(crit, 2, np.where(warn, 1, 0))
    return dict(ts=ts, s_m=s_m, vref=vref, etaf=etaf, status=status, rpm_m=rpm_m)


rgm = np.random.default_rng(5)
M1 = monitor(S1, 100, 0.10, rgm, 0.8)
M2a = monitor(S2, 100, 0.10, rgm, 0.8)
M2b = monitor(S2, 100, 0.10, rgm, 0.3)
first = lambda M, k: float(M["ts"][np.argmax(M["status"] >= k)]) if np.any(M["status"] >= k) else None
R["monitor"] = dict(S1_first_warn=first(M1, 1), S1_first_crit=first(M1, 2),
                    S2a_first_warn=first(M2a, 1), S2a_first_crit=first(M2a, 2),
                    S2b_first_warn=first(M2b, 1), S2b_first_crit=first(M2b, 2),
                    S2_true_cross_010=float(S2["t"][np.argmax(S2["lamf"] >= 0.10)]),
                    S2_true_cross_020=float(S2["t"][np.argmax(S2["lamf"] >= 0.20)]),
                    eta_f_mu08=float(M1["etaf"].max()), eta_f_mu03=float(M2b["etaf"].max()))

fig, ax = plt.subplots(3, 2, figsize=(7.2, 7.4))
ax[0, 0].plot(S1["t"], S1["v"] * 3.6, color=COL[0], label="μ = 0.8 (kering)")
ax[0, 0].plot(S2["t"], S2["v"] * 3.6, color=COL[3], label="μ = 0.3")
ax[0, 0].set(title="(a) Kecepatan kendaraan (10%, 70:30)", xlabel="t (s)", ylabel="v (km/h)"); ax[0, 0].legend()
ax[0, 1].plot(S2["t"], S2["v"] * 3.6, "k", lw=1.3, label="v kendaraan")
ax[0, 1].plot(S2["t"], S2["wf"] * rw * 3.6, color=COL[3], label="ω_f·r_w (roda depan)")
ax[0, 1].plot(S2["t"], S2["wr"] * rw * 3.6, color=COL[4], label="ω_r·r_w (roda belakang)")
ax[0, 1].set(title="(b) Kecepatan periferal roda, μ = 0.3", xlabel="t (s)", ylabel="km/h"); ax[0, 1].legend(fontsize=6.5); ax[0, 1].set_xlim(0, 12)
ax[1, 0].plot(S1["t"], S1["lamf"], color=COL[0], label="slip depan μ=0.8 (true)")
ax[1, 0].plot(S2["t"], S2["lamf"], color=COL[3], label="slip depan μ=0.3 (true)")
ax[1, 0].plot(M2a["ts"], M2a["s_m"], ".", ms=1.5, color="#333", label="slip terukur (μ=0.3)")
ax[1, 0].axhline(S_WARN, color="orange", ls="--", lw=1); ax[1, 0].axhline(S_CRIT, color="red", ls="--", lw=1)
ax[1, 0].set(title="(c) Slip ratio depan", xlabel="t (s)", ylabel="s"); ax[1, 0].set_xlim(0, 12); ax[1, 0].legend(fontsize=6.3)
ax[1, 1].plot(M2a["ts"], M2a["etaf"], color=COL[4], label="η_f, μ_ref = 0.8")
ax[1, 1].plot(M2b["ts"], M2b["etaf"], color=COL[3], label="η_f, μ_ref = 0.3")
ax[1, 1].axhline(1, color="k", ls=":"); ax[1, 1].axhline(ETA_WARN, color="orange", ls="--", lw=1)
ax[1, 1].set(title="(d) Utilisasi adhesi poros depan (dari torsi perintah)", xlabel="t (s)", ylabel="η_f"); ax[1, 1].set_xlim(0, 5); ax[1, 1].legend(fontsize=6.5)
# strip status
cm = matplotlib.colors.ListedColormap(["#a6d96a", "#fdae61", "#d7191c"])
rows = [("S1: μ=0.8, μ_ref=0.8", M1), ("S2: μ=0.3, μ_ref=0.8", M2a), ("S2: μ=0.3, μ_ref=0.3", M2b)]
Tmax = 12
for i, (lab, M) in enumerate(rows):
    k = M["ts"] <= Tmax
    ax[2, 0].imshow(M["status"][k][None, :], aspect="auto", cmap=cm, vmin=0, vmax=2, extent=[0, Tmax if M["ts"][-1] > Tmax else M["ts"][-1], i, i + 0.85])
ax[2, 0].set_ylim(3, 0); ax[2, 0].set_xlim(0, Tmax); ax[2, 0].set_yticks([0.42, 1.42, 2.42]); ax[2, 0].set_yticklabels([r[0] for r in rows], fontsize=6.5)
ax[2, 0].set(title="(e) Status monitoring", xlabel="t (s)"); ax[2, 0].grid(False)
ax[2, 1].plot(S2["t"], S2["Tcmd"] / 1e3, color=COL[2], label="T perintah (total)")
ax[2, 1].plot(S2["t"], (S2["Tcmd"] * 0.7) / 1e3, color=COL[3], ls="--", label="T perintah poros depan")
ax[2, 1].axhline(0.3 * S2["Nf"].mean() * rw / 1e3, color="k", ls=":", label="kapasitas adhesi depan μ=0.3")
ax[2, 1].set(title="(f) Torsi perintah vs batas adhesi", xlabel="t (s)", ylabel="kN·m"); ax[2, 1].set_xlim(0, 5); ax[2, 1].legend(fontsize=6.3)
fig.tight_layout(); fig.savefig(f"{FIG}/fig08_monitoring.png"); plt.close(fig)

# ---- sapuan ambang slip: false alarm vs delay
thr = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40])
def sweep(N, wt):
    pfa = []; dly = []; miss = []
    for s_thr in thr:
        fa = 0; dd = []; ms = 0
        for r in range(60):
            rg = np.random.default_rng(1000 + r)
            M = monitor(S1, N, wt, rg, 0.8, s_warn=s_thr, s_crit=s_thr)
            if np.any(M["status"] >= 1): fa += 1
            M = monitor(S2, N, wt, rg, 0.8, s_warn=s_thr, s_crit=s_thr)
            if np.any(M["status"] >= 1):
                tcross = S2["t"][np.argmax(S2["lamf"] >= s_thr)]
                dd.append(M["ts"][np.argmax(M["status"] >= 1)] - tcross)
            else: ms += 1
        pfa.append(fa / 60); dly.append(np.mean(dd) if dd else np.nan); miss.append(ms / 60)
    return np.array(pfa), np.array(dly), np.array(miss)
sw = {"Tone ring 100 gigi": sweep(100, 0.10), "Encoder 4096 CPR": sweep(4096, 0.02)}
R["sweep"] = {k: dict(thr=thr.tolist(), pfa=v[0].tolist(), delay=[None if np.isnan(x) else float(x) for x in v[1]], miss=v[2].tolist()) for k, v in sw.items()}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for (k, v), c in zip(sw.items(), (COL[1], COL[4])):
    ax[0].plot(thr, 100 * v[0], "o-", ms=3, color=c, label=k)
    ax[1].plot(thr, v[1] * 1e3, "o-", ms=3, color=c, label=k)
ax[0].axvline(S_WARN, color="orange", ls="--", lw=1)
ax[0].set(title="(a) Probabilitas false alarm (S1, μ=0.8)", xlabel="Ambang slip s_alarm", ylabel="P_FA (%)"); ax[0].legend()
ax[1].axvline(S_WARN, color="orange", ls="--", lw=1)
ax[1].set(title="(b) Tunda deteksi (S2, μ=0.3)", xlabel="Ambang slip s_alarm", ylabel="Delay (ms)"); ax[1].legend()
fig.tight_layout(); fig.savefig(f"{FIG}/fig09_ambang.png"); plt.close(fig)

# ======================================================= 6. Sensitivitas
base_T = plant(10)["T"]
sens = {}
for nm, kw in [("Massa m", "m"), ("Radius gulir r_w", "rw"), ("Inersia roda I_w", "Iw"), ("Kecepatan awal v0", "v0"), ("Perlambatan a_d", "ad")]:
    row = {}
    for d in (-0.2, 0.2):
        p = plant(10, **{kw: dict(m=m, rw=rw, Iw=Iw, v0=v0, ad=ad)[kw] * (1 + d)})
        row[d] = (100 * (p["T"] / base_T - 1), 100 * (p["sstop"] / plant(10)["sstop"] - 1))
    sens[nm] = row
R["sens"] = {k: {str(d): list(map(float, v)) for d, v in row.items()} for k, row in sens.items()}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
nms = list(sens.keys()); y = np.arange(len(nms))
for j, (ttl, idx) in enumerate([("Δ torsi T_tot (%)", 0), ("Δ jarak berhenti s_stop (%)", 1)]):
    lo = [sens[n][-0.2][idx] for n in nms]; hi = [sens[n][0.2][idx] for n in nms]
    ax[j].barh(y - .18, lo, .36, color=COL[4], label="−20%"); ax[j].barh(y + .18, hi, .36, color=COL[1], label="+20%")
    ax[j].set_yticks(y); ax[j].set_yticklabels(nms if j == 0 else [""] * len(nms), fontsize=7); ax[j].invert_yaxis(); ax[j].set_xlabel(ttl); ax[j].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig10_sensitivitas.png"); plt.close(fig)

# ======================================================= simpan & ringkas
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, float) and not np.isfinite(o): return None
    return o
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(clean(R), f, indent=1)

print("=== TABEL STATIS ===")
for G in GR:
    p = tab[G]
    print(f"G={G:2d}%  th={p['theta']:.2f}  Fb={p['Fb']/1e3:.2f} kN  T={p['T']/1e3:.2f} kNm  eta={p['eta']:.3f}  Nf={p['Nf']/1e3:.1f}  inersia={p['inertia_pct']:.2f}%  E={p['Ebrake']:.2f} MJ")
print("eta_f mu0.3:", [round(float(x), 3) for x in etaf[0.3]], " mu0.8:", [round(float(x), 3) for x in etaf[0.8]])
print("eta total mu0.3:", [round(x, 3) for x in R['eta_total_mu03']])
print("=== VERIFIKASI ===");  [print(k, {a: round(b, 4) for a, b in v.items()}) for k, v in ver.items()]
print("=== TORSI TETAP ===", {k: {a: round(b, 3) for a, b in v.items()} for k, v in fixed.items()})
print("=== SENSOR WHEEL ===", json.dumps(clean(sens_stats), indent=0))
print("=== SENSOR ACC ===", R["sensor_acc"], " tau_opt", R["tau_opt"], R["tau_opt_rmse"])
print("=== TORQUE EST ===", R["torque_single"], R["mc_torque"], R["t90"]); print("OAT", oat)
print("=== S1 ===", R["S1"]); print("=== S2 ===", R["S2"]); print("=== MONITOR ===", R["monitor"])
print("=== SWEEP ring PFA ===", np.round(sw["Tone ring 100 gigi"][0], 2)); print("delay ring", np.round(sw["Tone ring 100 gigi"][1], 3))
print("PFA enc", np.round(sw["Encoder 4096 CPR"][0], 2)); print("delay enc", np.round(sw["Encoder 4096 CPR"][1], 3))
print("miss ring", sw["Tone ring 100 gigi"][2], "miss enc", sw["Encoder 4096 CPR"][2])
print("=== SENS ===", R["sens"])
