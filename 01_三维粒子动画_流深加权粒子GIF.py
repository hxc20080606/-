# -*- coding: utf-8 -*-
"""01_三维粒子动画_流深加权粒子GIF.py —— 掩膜地形面 + 按水深加权采样的泥流粒子（流速着色），相机环绕输出 GIF"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】把 00_common/01_q1/... 加入 sys.path
import sys, os, glob, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import Normalize
from matplotlib import cm
from PIL import Image
from 读取SHP文件_最简矢量读取器 import read_shp

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 100
rcParams["font.size"] = 8

STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 3
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 1

D = np.load("q4_out/sim_q4final.npz", allow_pickle=True)
Z = D["Z"].astype(float); hs = D["hs"]; vs = D["vs"].astype(np.float32)
diag = D["diag"]; act = D["act"]; K = int(D["K"])
vill = list(D["vill"]); path = D["path"]; cum = np.array(D["cum"])
c = np.load("q4_out/corridor.npz", allow_pickle=True)
dxo, dyo = float(c["dx"]), float(c["dy"])
i0, j0 = int(c["i0"]), int(c["j0"])
lon0, lat0 = float(c["lon0"]), float(c["lat0"])
nyo = int(np.load("domain.npz")["dem"].shape[1])

res = None
for enc in ("utf-8", "gbk"):
    try:
        res = json.load(open("q4_out/sim_q4final.json", encoding=enc)); break
    except UnicodeDecodeError:
        continue
arr = res["arrival"]

fstep = max(1, diag.shape[0] // hs.shape[0])
tf = np.array([diag[min(k * fstep, len(diag) - 1)][0] / 60 for k in range(len(hs))])

sl = (slice(None, None, STEP), slice(None, None, STEP))
Z3 = Z[sl]; h3 = hs[:, sl[0], sl[1]]; v3 = vs[:, sl[0], sl[1]]
A3 = act[sl]
ny, nx = Z3.shape
xs = np.arange(nx) * dxo * K * STEP / 1000.0
ys = np.arange(ny) * dyo * K * STEP / 1000.0
X, Y = np.meshgrid(xs, ys)
EXAG = 3.0

Zs = Z3.copy()
Zs[~A3] = np.nanmin(Z3)
Zplot = Zs * EXAG

# 只保留四角都在域内的面，避免 NaN 拉出“帘子”
IN = A3.copy()
IN[1:, :] &= A3[:-1, :]; IN[:-1, :] &= A3[1:, :]
IN[:, 1:] &= A3[:, :-1]; IN[:, :-1] &= A3[:, 1:]
Zmask = np.ma.masked_where(~IN, Zplot)

vi = np.array([v["i"] for v in vill]); vj = np.array([v["j"] for v in vill])
vxp = (vj / K / STEP) * dxo * K * STEP / 1000.0
vyp = (vi / K / STEP) * dyo * K * STEP / 1000.0
vzp = Zs[np.clip((vi / K / STEP).astype(int), 0, ny - 1),
         np.clip((vj / K / STEP).astype(int), 0, nx - 1)] * EXAG
names = [v["name"] for v in vill]; pops = np.array([v["pop"] for v in vill])

st, fpt = read_shp(glob.glob("newdata/point/*/点位.shp")[0])
ev_lon, ev_lat = fpt[0][0]
ev_i = ((lat0 - ev_lat) * 110574.0 / dyo - i0) / K
ev_j = ((ev_lon - lon0) * 111320.0 * np.cos(np.radians(ev_lat)) / dxo - j0) / K
ev_x = (ev_j / STEP) * dxo * K * STEP / 1000.0
ev_y = (ev_i / STEP) * dyo * K * STEP / 1000.0
ev_z = Zs[int(np.clip(ev_i / STEP, 0, ny - 1)),
          int(np.clip(ev_j / STEP, 0, nx - 1))] * EXAG

fig = plt.figure(figsize=(7.8, 6.2))
ax = fig.add_subplot(111, projection="3d")
fig.subplots_adjust(left=.0, right=.84, bottom=.0, top=1.0)

ax.plot_surface(X, Y, Zmask, cmap="gist_yarg", rstride=1, cstride=1,
                linewidth=0, antialiased=False, shade=True,
                norm=Normalize(np.nanmin(Zs) * EXAG, np.nanmax(Zs) * EXAG))
ax.scatter(vxp, vyp, vzp + 90, s=np.clip(12 + pops ** .5, 16, 60), c="white",
           edgecolor="k", linewidth=.7, depthshade=False)
ax.scatter([ev_x], [ev_y], [ev_z + 150], marker="*", s=190, c="#f6e05e",
           edgecolor="k", linewidth=.6, depthshade=False)
for x, y, z, nm in zip(vxp, vyp, vzp, names):
    ax.text(x, y, z + 300, nm, fontsize=6.2, ha="center")

ax.set_box_aspect((nx * dxo * K * STEP, ny * dyo * K * STEP, 3000 * EXAG))
ax.set_xlim3d(xs[0] - 1, xs[-1] + 1)
ax.set_ylim3d(ys[0] - 1, ys[-1] + 1)
ax.set_axis_off()
ax.view_init(elev=22, azim=-104)

cax = fig.add_axes([.865, .26, .017, .44])
norm = Normalize(0, 20)
cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="turbo"), cax=cax)
cb.set_label("流速 / m·s$^{-1}$", fontsize=7.6)
cb.ax.tick_params(labelsize=6.5)

clock = fig.text(.02, .94, "", fontsize=12, fontweight="bold",
                 bbox=dict(fc="white", ec=".4", alpha=.9, pad=4))

gi = (path // nyo - i0) // K
gj = (path % nyo - j0) // K
ok = (gi >= 0) & (gi < hs.shape[1]) & (gj >= 0) & (gj < hs.shape[2])
gi, gj, cumk = gi[ok], gj[ok], cum[ok]
front = []
for k in range(len(hs)):
    h = hs[k]
    wet = np.array([h[max(0, a - 1):a + 2, max(0, b - 1):b + 2].max() > 0.3
                    for a, b in zip(gi, gj)])
    front.append(float(cumk[wet].max() / 1000) if wet.any() else 0.0)
front = np.array(front)
fxy = []
for k in range(len(hs)):
    h = hs[k]
    wet = np.array([h[max(0, a - 1):a + 2, max(0, b - 1):b + 2].max() > 0.3
                    for a, b in zip(gi, gj)])
    if wet.any():
        kk = np.where(wet)[0].max()
        fxy.append(((gj[kk] / STEP) * dxo * K * STEP / 1000.0,
                    (gi[kk] / STEP) * dyo * K * STEP / 1000.0))
    else:
        fxy.append((xs[0], ys[-1]))
fxy = np.array(fxy)

ax2 = fig.add_axes([.60, .03, .29, .19])
ax2.plot(tf, front, "-", color="#1a365d", lw=1.1)
ax2.set_xlim(0, tf[-1]); ax2.set_ylim(0, max(front.max(), 1) * 1.12)
ax2.tick_params(labelsize=6)
ax2.set_xlabel("t / min", fontsize=6.5); ax2.set_ylabel("前沿 / km", fontsize=6.5)
ax2.grid(alpha=.3, ls=":"); ax2.set_facecolor("white")
mk, = ax2.plot([], [], "o", color="#c53030", ms=4)

yy, xx = np.mgrid[0:ny, 0:nx]
Xf, Yf = X.ravel(), Y.ravel()
frames = []
idxs = list(range(0, len(h3), EVERY))
if LIMIT:
    idxs = idxs[:LIMIT]
for n, k in enumerate(idxs):
    wet = (h3[k] > 0.15).ravel()
    if wet.sum():
        spd = np.clip(v3[k].ravel()[wet], 0, 20)
        dep = h3[k].ravel()[wet]
        zz = (Zs.ravel()[wet] + dep * 0.9) * EXAG
        try:
            scat.remove()
        except NameError:
            pass
        scat = ax.scatter(Xf[wet], Yf[wet], zz, c=spd, cmap="turbo", norm=norm,
                          s=np.clip(11 + dep * 3.0, 11, 70), marker="s",
                          linewidth=0, depthshade=False, alpha=.92)
    ax.view_init(elev=22 + 6 * np.sin(np.pi * n / max(len(idxs) - 1, 1)),
                 azim=-104 + 12 * np.sin(np.pi * n / max(len(idxs) - 1, 1)))
    t = tf[k]
    clock.set_text(f"t = {t:5.1f} min   前沿 {front[k]:4.1f} km")
    mk.set_data([t], [np.interp(t, tf, front)])
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
                  .convert("P", palette=Image.ADAPTIVE, colors=128))
    if n == 0:
        fig.savefig("q4_out/fig_q4_3d_frame1.png", dpi=170, bbox_inches="tight")
    if n % 10 == 0:
        print(f"  {n}/{len(idxs)} t={t:.1f}", flush=True)

if not LIMIT:
    out = "q4_out/fig_q4_3d.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0,
                   optimize=True)
    print("saved", out, round(os.path.getsize(out) / 1e6, 2), "MB", len(frames), "帧")
else:
    print("测试完成", len(frames))
