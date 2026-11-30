# -*- coding: utf-8 -*-
"""问题四：仿真域与源区图"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】补齐 sys.path 与输出目录
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LightSource
from pathlib import Path

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 130
rcParams["savefig.dpi"] = 300
rcParams["savefig.bbox"] = "tight"

D = np.load("q4_out/domain.npz")
dem, src = D["dem"], D["mask_src"]
dx, dy = float(D["dx"]), float(D["dy"])
lon0, lat0 = float(D["lon0"]), float(D["lat0"])
H, W = dem.shape
ext = [lon0, lon0 + W * dx / 111320 / np.cos(np.deg2rad(28.3)), lat0 - H * dy / 110574, lat0]

ls = LightSource(azdeg=315, altdeg=45)
rgb = ls.shade(np.nan_to_num(dem, nan=np.nanmean(dem)), cmap=plt.cm.gist_earth,
               vmin=1500, vmax=7200, vert_exag=0.02, blend_mode="soft")

fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.imshow(rgb, extent=ext, origin="upper", aspect="auto")
ax.contour(np.linspace(ext[0], ext[1], W), np.linspace(ext[3], ext[2], H),
           np.nan_to_num(src, nan=0), levels=[0.5], colors="#c53030", linewidths=1.4)
ax.scatter([], [], s=0)
pts = pd.read_csv("q2_out/q2_samples.csv")
p = pts[pts.y == 1]
ax.scatter(p.lon, p.lat, s=8, c="#1a202c", alpha=.65, label="历史灾点（84）")
ax.plot([85.5275], [28.288], marker="*", ms=16, c="#c53030", mec="white", label="冰崩源区")
ax.set_xlim(85.18, 85.58); ax.set_ylim(28.21, 28.45)
ax.set_xlabel("经度 / °E"); ax.set_ylabel("纬度 / °N")
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
ax.set_title("问题四仿真域：地形、冰崩源区与历史灾点（网格 54 m）", loc="left", fontsize=10.5)
Path("fig_q4").mkdir(exist_ok=True)
fig.savefig("fig_q4/fig_q4_domain.png")
print("saved fig_q4/fig_q4_domain.png")
print("源区像元 %d，面积 %.1f km2" % (src.sum(), src.sum() * dx * dy / 1e6))
