# -*- coding: utf-8 -*-
"""06_问题四_二维浅水Voellmy与动图.py —— 问题四：修正版二维浅水仿真，输出关键帧、动画(GIF)与前锋距离—时间曲线"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from 公共模块_路径与数据读写 import ROOT, FIGS, RES, Q4 as Q4_DIR

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 8

Q4 = Q4_DIR                  # 【修改】绝对路径 → common 解析（本包内为 ../q4）
G, HMIN, CFL, DTMAX, UMAX = 9.81, 1e-3, 0.30, 1.0, 250.0
MU0, MUS, VC, XI = 0.12, 0.003, 2.0, 14000.0

c = np.load(os.path.join(Q4, "corridor.npz"), allow_pickle=True)
Z0 = c["Z"].astype(np.float64); SRC0 = c["src"].astype(bool)
dx0, dy0 = float(c["dx"]), float(c["dy"])
path, cum = c["path"], c["cum"]
i0, j0 = int(c["i0"]), int(c["j0"])
d = np.load(os.path.join(Q4, "domain.npz"))
V0 = float(d["V0"]) * float(d["BULK"])

K = 2
DEM_NX = int(d["dem"].shape[1])   # 【修改】由 domain.npz 实际列数取，不再硬编码 1816
ny0, nx0 = Z0.shape
hh, ww = (ny0 // K) * K, (nx0 // K) * K
Z = np.nanmean(Z0[:hh, :ww].reshape(hh // K, K, ww // K, K), axis=(1, 3))
ACT = ~np.isnan(Z)
SRC = SRC0[:hh, :ww].reshape(hh // K, K, ww // K, K).any(axis=(1, 3)) & ACT
DX, DY = dx0 * K, dy0 * K
ny, nx = Z.shape

def node_cell(km):
    k = min(int(np.searchsorted(cum, km * 1000)), len(path) - 1)
    return (int(np.clip(int(path[k] // DEM_NX) - i0, 0, ny * K - 1)) // K,
            int(np.clip(int(path[k] % DEM_NX) - j0, 0, nx * K - 1)) // K)

NODES = [("6km", 6.0), ("吉隆镇", 13.4), ("16km", 16.0), ("吉隆口岸", 20.39)]
nodes = [(nm, km, node_cell(km)) for nm, km in NODES]
allnodes = [(f"{int(km)}km", km, node_cell(km)) for km in (4, 6, 8, 10, 12, 14, 16, 18, 20.39)]

INIT_KM = 2.5
rel = np.zeros((ny, nx), bool)
for k in range(len(path)):
    if cum[k] > INIT_KM * 1000:
        break
    gi = int(path[k] // DEM_NX) - i0; gj = int(path[k] % DEM_NX) - j0
    ii, jj = gi // K, gj // K
    if 0 <= ii < ny and 0 <= jj < nx and ACT[ii, jj]:
        rel[max(0, ii - K):ii + K + 1, max(0, jj - K):jj + K + 1] = True
rel &= ACT
h0 = V0 / (rel.sum() * DX * DY)

def fill_nan(a, it=8):
    b = np.where(np.isnan(a), 0.0, a); m = (~np.isnan(a)).astype(float)
    for _ in range(it):
        bp = np.pad(b, 1, mode="edge"); mp = np.pad(m, 1, mode="edge")
        sb = sum(bp[i:i + a.shape[0], j:j + a.shape[1]] for i in (0, 1, 2) for j in (0, 1, 2))
        sm = sum(mp[i:i + a.shape[0], j:j + a.shape[1]] for i in (0, 1, 2) for j in (0, 1, 2))
        b = np.where(sm > 0, sb / np.maximum(sm, 1e-9), b); m = np.where(sm > 0, 1.0, m)
    return b

Zf = fill_nan(np.where(ACT, Z, np.nan))
Zx = np.zeros_like(Zf); Zy = np.zeros_like(Zf)
Zx[:, 1:-1] = (Zf[:, 2:] - Zf[:, :-2]) / (2 * DX)
Zy[1:-1, :] = (Zf[2:, :] - Zf[:-2, :]) / (2 * DY)
COS = np.minimum(1.0 / np.sqrt(1 + Zx ** 2 + Zy ** 2), 1.0)
fE = ACT[:, :-1] & ACT[:, 1:]
fN = ACT[:-1, :] & ACT[1:, :]

_gi = int(path[-1] // DEM_NX) - i0; _gj = int(path[-1] % DEM_NX) - j0
_ii, _jj = _gi // K, _gj // K
_yy, _xx = np.mgrid[0:ny, 0:nx]
OUTM = (np.hypot((_yy - _ii) * DY, (_xx - _jj) * DX) < 150.0) & ACT

h = np.where(rel, h0, 0.0); hu = np.zeros_like(h); hv = np.zeros_like(h)

def flux(hL, hR, qL, qR, uL, uR):
    cL = np.sqrt(G * np.maximum(hL, 0)); cR = np.sqrt(G * np.maximum(hR, 0))
    a = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
    return (0.5 * (qL + qR) - 0.5 * a * (hR - hL),
            0.5 * (qL * uL + 0.5 * G * hL ** 2 + qR * uR + 0.5 * G * hR ** 2) - 0.5 * a * (qR - qL))

t = 0.0
arr = {}
frames, ftimes = [], []
series = []
t0 = time.time()
NSTEP = 30000
SNP_DT = 15.0
next_snp = 0.0
mass0 = h.sum() * DX * DY

while t < 720 and NSTEP > 0:
    NSTEP -= 1
    u = np.where(h > HMIN, hu / np.maximum(h, HMIN), 0.0)
    v = np.where(h > HMIN, hv / np.maximum(h, HMIN), 0.0)
    sp = np.hypot(u, v)
    cc = np.sqrt(G * np.maximum(h, 0))
    dt = min(CFL * min(DX, DY) / max(np.max(sp + cc), 0.5), DTMAX)

    F1, F2 = flux(h[:, :-1], h[:, 1:], hu[:, :-1], hu[:, 1:], u[:, :-1], u[:, 1:])
    G1, G2 = flux(h[:-1, :], h[1:, :], hv[:-1, :], hv[1:, :], v[:-1, :], v[1:, :])
    F1 = np.where(fE, F1, 0.0); F2 = np.where(fE, F2, 0.0)
    G1 = np.where(fN, G1, 0.0); G2 = np.where(fN, G2, 0.0)
    h2, hu2, hv2 = h.copy(), hu.copy(), hv.copy()
    h2[:, :-1] -= F1 * dt / DX; h2[:, 1:] += F1 * dt / DX
    hu2[:, :-1] -= F2 * dt / DX; hu2[:, 1:] += F2 * dt / DX
    h2[:-1, :] -= G1 * dt / DY; h2[1:, :] += G1 * dt / DY
    hv2[:-1, :] -= G2 * dt / DY; hv2[1:, :] += G2 * dt / DY
    h2 = np.maximum(h2, 0.0)
    hu2 -= G * h2 * Zx * dt; hv2 -= G * h2 * Zy * dt
    hh_ = np.maximum(h2, HMIN)
    sp2 = np.hypot(hu2, hv2) / hh_
    mu = MUS + (MU0 - MUS) * np.exp(-(sp2 / VC) ** 2)
    den = 1.0 + dt * (mu * G * COS / np.maximum(sp2, 1e-3) + G * sp2 / (XI * hh_))
    hu2 /= den; hv2 /= den
    sp3 = np.hypot(hu2, hv2) / hh_
    lim = sp3 > UMAX
    if lim.any():
        sc = np.where(lim, UMAX / np.maximum(sp3, 1e-9), 1.0)
        hu2 *= sc; hv2 *= sc
    h2[OUTM] = 0.0; hu2[OUTM] = 0.0; hv2[OUTM] = 0.0
    dry = (h2 < HMIN) | ~ACT
    h2[dry] = 0.0; hu2[dry] = 0.0; hv2[dry] = 0.0
    h, hu, hv = h2, hu2, hv2
    t += dt

    for nm, km, (ii, jj) in allnodes:
        if nm not in arr:
            r0, r1 = max(0, ii - 2), min(ny, ii + 3); c0, c1 = max(0, jj - 2), min(nx, jj + 3)
            if h[r0:r1, c0:c1].max() > 0.3:
                arr[nm] = round(t / 60, 2)
    if t >= next_snp:
        frames.append(np.clip(h, 0, 40).astype(np.float32).copy())
        ftimes.append(round(t / 60, 2))
        wet = h > 0.05
        um = float(np.max(np.hypot(hu, hv)[wet] / h[wet])) if wet.any() else 0.0
        series.append((round(t / 60, 2), round(float(h.sum() * DX * DY / 1e6), 2), round(float(h.max()), 1), round(um, 1)))
        next_snp += SNP_DT

print(f"仿真 {t/60:.1f} min，帧 {len(frames)}，耗时 {time.time()-t0:.0f}s")
print("到达：", arr)

# ---------- 关键帧拼图 ----------
U = np.where(ACT, Z, np.nan)
fig, axs = plt.subplots(2, 3, figsize=(5.7, 3.4))
sel = [0, len(frames) // 5, 2 * len(frames) // 5, 3 * len(frames) // 5, 4 * len(frames) // 5, len(frames) - 1]
for a, k in zip(axs.ravel(), sel):
    cmap5 = matplotlib.colormaps["YlOrRd"].copy(); cmap5.set_bad("white")
    im = a.imshow(np.where(frames[k] > 0.3, frames[k], np.nan), cmap=cmap5, vmin=1, vmax=40, origin="upper")
    a.contour(U, levels=np.arange(1800, 6400, 400), colors="k", linewidths=0.25, alpha=0.35)
    a.set_title(f"t = {ftimes[k]:.0f} min", fontsize=7)
    a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="水深 / m")
fig.suptitle("图 8  泥石流演进过程（二维浅水—Voellmy，修正流变）", fontsize=9)
fig.savefig(os.path.join(FIGS, "fig_q4_frames.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- 前锋距离—时间 ----------

kmarr = sorted([(km, arr[nm]) for nm, km, cell in allnodes if nm in arr])
fig, ax = plt.subplots(figsize=(3.6, 2.4))
ax.plot([p[0] for p in kmarr], [p[1] for p in kmarr], "-o", color="#b3382c", ms=3.2, lw=1.3, label="修正模型")
ax.plot([20.39], [7.0], "*", ms=13, color="#e0a800", mec="k", mew=0.4, label="实测 7 min")
ax.set_xlabel("沿沟链距 / km"); ax.set_ylabel("到达时刻 / min")
ax.set_title("图 9  前锋到达时刻与实测对比", fontsize=9)
ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_q4_front.png"), dpi=300); plt.close(fig)

# ---------- GIF ----------
def frame_img(hh_, k):
    up = 4
    img = Image.fromarray((np.clip(hh_ / 40.0, 0, 1) * 255).astype(np.uint8), mode="L")
    wet_mask = hh_ > 0.3
    img = img.resize((nx * up, ny * up), Image.BILINEAR).convert("RGB")
    pal = Image.new("RGB", img.size)
    pal.putpalette  # noqa
    arr_ = np.array(img)[:, :, 0] / 255.0
    import matplotlib.cm as cm
    rgb = (matplotlib.colormaps["YlOrRd"](arr_)[:, :, :3] * 255).astype(np.uint8)
    rgb[~np.repeat(np.repeat(ACT, up, 0), up, 1)] = 255
    out = Image.fromarray(rgb)
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 118, 16], fill=(255, 255, 255))
    d.text((4, 3), f"t = {ftimes[k]:5.1f} min", fill=(0, 0, 0))
    return out

imgs = [frame_img(frames[k], k) for k in range(len(frames))]
imgs[0].save(os.path.join(FIGS, "q4_animation.gif"), save_all=True, append_images=imgs[1:],
             duration=120, loop=0, optimize=True)

ARR = dict(arr)
ARR.setdefault("吉隆口岸(20.39km)", ARR.get("20km"))   # 【修改】供 run_q3 直接取用
ARR.setdefault("吉隆镇(13.4km)", ARR.get("14km"))
json.dump(dict(arrival=ARR, frames=len(frames), duration_min=round(t / 60, 1),
               hmax=round(float(h.max()), 1), mass=round(float(h.sum() * DX * DY / 1e6), 2),
               mass0=round(mass0 / 1e6, 2), params=dict(mu0=MU0, mus=MUS, vc=VC, xi=XI, umax=UMAX)),
          open(os.path.join(RES, "q4_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("完成 q4，动图：", os.path.join(FIGS, "q4_animation.gif"))


