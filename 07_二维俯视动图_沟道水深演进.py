# -*- coding: utf-8 -*-
"""07_二维俯视动图_沟道水深演进.py —— 走廊内地形阴影 + 水深演化 + 编号村庄与到达时刻表"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】把 00_common/01_q1/... 加入 sys.path
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap, LightSource
from PIL import Image

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 110
rcParams["font.size"] = 8.5

TAG = sys.argv[1] if len(sys.argv) > 1 else "q4final"
D = np.load(f"q4_out/sim_{TAG}.npz", allow_pickle=True)
Z = D["Z"].astype(float); hs = D["hs"]; diag = D["diag"]
vill = list(D["vill"]); path = D["path"]; cum = np.array(D["cum"]); K = int(D["K"])
act = D["act"]
c = np.load("q4_out/corridor.npz", allow_pickle=True)
dxo, dyo = float(c["dx"]), float(c["dy"])
dx, dy = dxo * K, dyo * K
i0, j0 = int(c["i0"]), int(c["j0"])
lon0, lat0 = float(c["lon0"]), float(c["lat0"])
nyo = int(np.load("domain.npz")["dem"].shape[1])

step = max(1, diag.shape[0] // hs.shape[0])
tf = np.array([diag[min(k * step, len(diag) - 1)][0] / 60 for k in range(len(hs))])

res = None
for enc in ("utf-8", "gbk"):
    try:
        res = json.load(open(f"q4_out/sim_{TAG}.json", encoding=enc)); break
    except UnicodeDecodeError:
        continue
arr = res["arrival"]

rows = np.where(act.any(axis=1))[0]; cols = np.where(act.any(axis=0))[0]
r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
Zc = Z[r0:r1, c0:c1]
ACT = act[r0:r1, c0:c1]
hs = hs[:, r0:r1, c0:c1]

x0, x1 = j0 + c0 * K, j0 + c1 * K
y0, y1 = i0 + r0 * K, i0 + r1 * K
lat_top = lat0 - y0 * dyo / 110574.0
lat_bot = lat0 - y1 * dyo / 110574.0
lon_l = lon0 + x0 * dxo / (111320.0 * np.cos(np.radians(28.3)))
lon_r = lon0 + x1 * dxo / (111320.0 * np.cos(np.radians(28.3)))
extent = [lon_l, lon_r, lat_bot, lat_top]

ls = LightSource(azdeg=315, altdeg=45)
Zs = np.where(ACT, Zc, np.nanmin(Zc))
hill = ls.hillshade(Zs, vert_exag=2.0, dx=dx, dy=dy)
hill = np.ma.masked_where(~ACT, hill)

gi = (path // nyo - i0 - r0) // K
gj = (path % nyo - j0 - c0) // K
ok = (gi >= 0) & (gi < Zc.shape[0]) & (gj >= 0) & (gj < Zc.shape[1])
gi, gj, cumk = gi[ok], gj[ok], cum[ok]

front = []
for k in range(len(hs)):
    h = hs[k]
    wet = np.array([h[max(0, a - 1):a + 2, max(0, b - 1):b + 2].max() > 0.3
                    for a, b in zip(gi, gj)])
    front.append(float(cumk[wet].max() / 1000) if wet.any() else 0.0)
front = np.array(front)
print("前沿 %.1f → %.1f km" % (front[0], front[-1]))

def to_ll(i, j):
    la = lat0 - (i + .5) * dyo / 110574.0
    lo = lon0 + (j + .5) * dxo / (111320.0 * np.cos(np.radians(la)))
    return lo, la

vxy = [to_ll(v["i"] + i0 + r0, v["j"] + j0 + c0) for v in vill]
vx = np.array([p[0] for p in vxy]); vy = np.array([p[1] for p in vxy])

cmap = LinearSegmentedColormap.from_list("df", [
    (0.00, "#dbeafe"), (0.15, "#7fb3e8"), (0.35, "#2b6cb0"),
    (0.58, "#f6ad55"), (0.80, "#e53e3e"), (1.00, "#7b1113")])
cmap.set_bad(alpha=0)

fig = plt.figure(figsize=(7.4, 7.8))
gs = fig.add_gridspec(2, 1, height_ratios=[3.1, 1], hspace=.2)
ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
ax.set_facecolor("white")
ax.imshow(hill, cmap="gray", extent=extent, origin="upper", aspect="auto",
          vmin=0, vmax=1, alpha=.55, interpolation="nearest")
im = ax.imshow(np.ma.masked_less(hs[0], 0.05), cmap=cmap, extent=extent,
               origin="upper", aspect="auto", vmin=0, vmax=8, alpha=.95,
               interpolation="nearest")
cb = fig.colorbar(im, ax=ax, fraction=.030, pad=.012)
cb.set_label("水深 / m（>8 饱和）", fontsize=7.6)
cb.ax.tick_params(labelsize=7)
ax.set_xlabel("经度 / °E"); ax.set_ylabel("纬度 / °N")
ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
ax.tick_params(labelsize=7)

import glob
from 读取SHP文件_最简矢量读取器 import read_shp
roads = read_shp(glob.glob('newdata/road/*/道路.shp')[0])[1]
st_pt, fpt = read_shp(glob.glob('newdata/point/*/点位.shp')[0])
ev_lon, ev_lat = fpt[0][0]
for rings in roads:
    for ring in rings:
        P = np.array(ring, float)
        if len(P) < 2:
            continue
        ax.plot(P[:, 0], P[:, 1], '-', color='#1a202c', lw=1.0, alpha=.9, zorder=6)
ax.plot([], [], '-', color='#4a5568', lw=.9, label='道路')
ax.scatter([ev_lon], [ev_lat], marker='*', s=170, c='#f6e05e', edgecolor='k',
           linewidth=.7, zorder=10)
ax.annotate('08-26 事件点', (ev_lon, ev_lat), xytext=(7, -9),
            textcoords='offset points', fontsize=6.8, zorder=11,
            bbox=dict(fc='white', ec='.5', lw=.4, alpha=.85, pad=1.4))
sizes = 26 + 3.2 * np.array([v["pop"] for v in vill]) ** .5
pts = ax.scatter(vx, vy, s=np.clip(sizes, 26, 90), c="white", edgecolor="k",
                 linewidth=.9, zorder=8)
nums = [ax.annotate(str(i + 1), (x, y), ha="center", va="center", fontsize=6.4,
                    zorder=9, color="k") for i, (x, y) in enumerate(vxy)]

clock = ax.text(.015, .975, "", transform=ax.transAxes, va="top", fontsize=10.5,
                fontweight="bold", zorder=11,
                bbox=dict(fc="white", ec=".4", alpha=.92, pad=3.2))

# 村庄到达表（画在右上方空白处）
lines = ["村 庄　人口　到达/min"]
tbl = ax.text(.612, .978, "", transform=ax.transAxes, va="top", fontsize=6.2,
              zorder=11, 
              bbox=dict(fc="white", ec=".6", alpha=.93, pad=4))


ax2.plot(tf, front, "-", color="#2b6cb0", lw=1.3)
ax2.set_xlabel("时间 / min"); ax2.set_ylabel("前沿沿沟距离 / km")
ax2.grid(alpha=.3, ls=":")
ax2.set_xlim(tf[0], tf[-1]); ax2.set_ylim(0, max(front.max(), 1) * 1.15)
ax2.tick_params(labelsize=7)
for v, x in zip(vill, vx):
    if arr.get(v["name"]) is not None:
        ax2.axvline(arr[v["name"]], color="#c53030", lw=.5, ls=":", alpha=.75)
mk, = ax2.plot([], [], "o", color="#c53030", ms=5, zorder=6)
tlab = ax2.text(.985, .07, "", transform=ax2.transAxes, ha="right", fontsize=7.6,
                color="#9b2c2c")

fig.canvas.draw()
frames = []
for k in range(len(hs)):
    t = tf[k]
    im.set_data(np.ma.masked_less(hs[k], 0.05))
    clock.set_text(f"t = {t:5.1f} min\n前沿 {front[k]:4.1f} km")
    mk.set_data([t], [np.interp(t, tf, front)])
    tlab.set_text(f"t = {t:.1f} min ｜ 前沿 {front[k]:.1f} km")
    reached, body = [], []
    for i, v in enumerate(vill):
        a = arr.get(v["name"])
        hit = (a is not None) and t >= a
        reached.append(hit)
        nm = v["name"]
        pad = "　" * max(0, 5 - len(nm))
        body.append(f"{i+1} {nm}{pad}{v['pop']:>5}  "
                    + ("%5.1f" % a if a is not None else "  —"))
    tbl.set_text("村　　庄　人口　到达/min\n" + "\n".join(body))
    pts.set_facecolor(["#e53e3e" if r else "white" for r in reached])
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
                  .convert("P", palette=Image.ADAPTIVE, colors=150))
    if k == 0:
        fig.savefig("q4_out/fig_q4_anim_frame1.png", dpi=170, bbox_inches="tight")

out = "q4_out/fig_q4_anim.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0,
               optimize=True)
print("saved", out, round(os.path.getsize(out) / 1e6, 2), "MB", len(frames), "帧")
fig.savefig("q4_out/fig_q4_front.png", dpi=190, bbox_inches="tight")
np.save("q4_out/front.npy", np.c_[tf, front])
print("ok")
