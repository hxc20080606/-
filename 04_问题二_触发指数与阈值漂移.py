# -*- coding: utf-8 -*-
"""04_问题二_触发指数与阈值漂移.py —— 问题二：触发关键参数临界条件 + 三条件耦合触发指数 + 时空可靠性"""
import os, sys, json, struct, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from 公共模块_路径与数据读写 import *

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 8

F = pd.read_csv(os.path.join(DATA, "master.csv.gz"), index_col=0, parse_dates=True)
NAME = dict(FEATURES)

bg = F.loc[F.index.month.isin([7, 8, 9]) & F.index.hour.isin([9, 10, 11]) & (F.index != EVENT)]

# ============ A. 单参数临界条件（Youden 最优） ============
PARAM = [("Rsd_cum3", "正"), ("PDD4", "正"), ("soilT_grad", "正"), ("G_10", "正"),
         ("VPD", "正"), ("dT24", "正"), ("VWC_10", "正"), ("P3", "正"), ("P24", "正"), ("dT_inv", "负")]

def youden(f, sign):
    ev = F.loc[EVENT, f]
    x0 = bg[f].dropna().values
    if not np.isfinite(ev) or len(x0) < 30:
        return None
    qs = np.unique(np.percentile(x0, np.arange(2, 99, 1)))
    best = None
    for th in qs:
        if sign == "正":
            tpr = 1.0 if ev >= th else 0.0
            fpr = float((x0 >= th).mean())
        else:
            tpr = 1.0 if ev <= th else 0.0
            fpr = float((x0 <= th).mean())
        j = tpr - fpr
        if best is None or j > best[2]:
            best = (th, fpr, j)
    th, fpr, j = best
    pct = float((x0 <= ev).mean() * 100) if sign == "正" else float((x0 >= ev).mean() * 100)
    return dict(feature=f, name=NAME.get(f, f), sign=sign, threshold=float(th), event=float(ev),
                event_pct=pct, fpr=float(fpr), J=float(j),
                p90=float(np.percentile(x0, 90)), p95=float(np.percentile(x0, 95)),
                p05=float(np.percentile(x0, 5)), p10=float(np.percentile(x0, 10)))

TH = pd.DataFrame([r for r in (youden(f, s) for f, s in PARAM) if r])
TH.to_csv(os.path.join(RES, "q2_thresholds.csv"), index=False, encoding="utf-8-sig")
print("临界条件：\n", TH[["name", "sign", "threshold", "event", "event_pct", "fpr", "J"]].to_string(index=False))

# ============ B. 三条件隶属度耦合（触发指数 TI） ============
def cdf_mu(x, base, sign):
    """经验隶属度：μ = 该值在背景分布中的超越水平（0~1）"""
    b = np.sort(base[~np.isnan(base)])
    if len(b) < 30:
        return np.full_like(np.asarray(x, float), 0.5)
    p = np.searchsorted(b, x, side="right") / len(b)
    return p if sign == "正" else 1.0 - p

COND = {
    "E": [("Rsd_cum3", "正"), ("PDD4", "正")],          # 能量输入
    "M": [("soilT_grad", "正"), ("G_10", "正")],        # 物源热状态
    "W": [("VPD", "正"), ("dT24", "正")],               # 天气过程
}
th_map = {r.feature: (r.threshold, r.sign) for _, r in TH.iterrows()}
MUs = {}
for c, items in COND.items():
    parts = []
    for f, sg in items:
        parts.append(cdf_mu(F[f].values, bg[f].values, sg))
    MUs[c] = np.clip(np.nanmean(np.vstack(parts), axis=0), 1e-6, 1.0)

TI = MUs["E"] ** 0.4 * MUs["M"] ** 0.3 * MUs["W"] ** 0.3
F["muE"], F["muM"], F["muW"], F["TI"] = MUs["E"], MUs["M"], MUs["W"], TI

ti_ev = float(F.loc[EVENT, "TI"])
ti_bg = F.loc[bg.index, "TI"].dropna().values
auc_ti = float((ti_bg < ti_ev).mean() + 0.5 * (ti_bg == ti_ev).mean())
print(f"\n事件小时 μE={F.loc[EVENT,'muE']:.3f} μM={F.loc[EVENT,'muM']:.3f} μW={F.loc[EVENT,'muW']:.3f} "
      f"TI={ti_ev:.3f}  背景中位={np.median(ti_bg):.3f}  AUC={auc_ti:.3f}")
F[["muE", "muM", "muW", "TI"]].to_csv(os.path.join(DATA, "ti_hourly.csv.gz"), compression="gzip")

# 分级
grades = dict(极高=0.80, 高=0.60, 中=0.40, 低=0.20)
ev_grade = "极高" if ti_ev >= 0.8 else "高" if ti_ev >= 0.6 else "中" if ti_ev >= 0.4 else "低"
bg_above = {k: float((ti_bg >= v).mean() * 100) for k, v in grades.items()}

# ============ C. 空间易发性（DEM 静态因子，84 处历史灾点 vs 随机背景） ============
dem, _dm = load_dem()       # 【修改】附件7 DEM.tif 优先，缺失回退 q4/domain.npz
print(f"[DEM] 来源 {_dm['source']}  {dem.shape[0]}×{dem.shape[1]}")
ny, nx = dem.shape
PX, PY, LON0, LAT0 = 0.0002777467, 0.0002777420, 85.1898946480, 28.5642434136
dx = PX * 111320.0 * np.cos(np.deg2rad(28.3)); dy = PY * 110574.0
gy, gx = np.gradient(dem, dy, dx)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
k = 9
pad = np.pad(dem, k // 2, mode="edge")
relief = np.zeros_like(dem)
for i in range(k):
    for j in range(k):
        relief = np.maximum(relief, np.abs(dem - pad[i:i + ny, j:j + nx]))

c = load_corridor()          # 【修改】绝对路径 → common.Q4
path = c["path"]
ch = np.zeros((ny, nx), bool)
ch[(path // nx).astype(int), (path % nx).astype(int)] = True
dist_ch = distance_transform_edt(~ch) * dx
print("到主沟道距离 最大 %.1f km" % (dist_ch.max() / 1000))

# 84 灾点【修改】附件6 DBF 优先，缺失回退 04_数据/events84.csv
E, _src = load_events()
print("灾点库:", os.path.basename(_src))
E.to_csv(os.path.join(DATA, "events84.csv"), index=False, encoding="utf-8-sig")
print(f"历史灾点 {len(E)} 处，有日期 {E['time'].notna().sum()} 处")

def ij(lon, lat):
    return ((LAT0 - lat) / PY).astype(int), ((lon - LON0) / PX).astype(int)

ei, ej = ij(E.lon.values, E.lat.values)
ok = (ei >= 0) & (ei < ny) & (ej >= 0) & (ej < nx)
E = E[ok].reset_index(drop=True); ei, ej = ei[ok], ej[ok]
rng = np.random.default_rng(11)
bi = rng.integers(0, ny, 4000); bj = rng.integers(0, nx, 4000)
m = dem[bi, bj] > 1600
bi, bj = bi[m], bj[m]

def feats(i, j):
    return dict(z=dem[i, j], slope=slope[i, j], relief=relief[i, j], dch=dist_ch[i, j])

FE = pd.DataFrame(feats(ei, ej)); FB = pd.DataFrame(feats(bi, bj))
FE.to_csv(os.path.join(DATA, "event_static.csv"), index=False, encoding="utf-8-sig")

def auc1(x1, x0):
    x1 = np.asarray(x1, float); x0 = np.asarray(x0, float)
    allv = np.r_[x1, x0]; r = pd.Series(allv).rank().values
    return float((r[:len(x1)].sum() - len(x1) * (len(x1) + 1) / 2) / (len(x1) * len(x0)))

STATICS = [("z", "高程", "负"), ("slope", "坡度", "正"), ("relief", "起伏度", "正"), ("dch", "距主沟道", "负")]
stat_rows = []
for f, cn, sg in STATICS:
    a = auc1(FE[f], FB[f])
    a = a if sg == "正" else 1.0 - a          # 统一为“越大越易发”方向的 AUC
    stat_rows.append(dict(feature=f, name=cn, sign=sg, auc=a, strength=abs(a - 0.5)))
ST = pd.DataFrame(stat_rows).sort_values("strength", ascending=False).reset_index(drop=True)
print("\n空间因子 AUC：\n", ST.to_string(index=False))

# 空间耦合易发性 S
def mu_arr(x, th, sg, sc):
    z = (x - th) / sc if sg == "正" else (th - x) / sc
    return 1 / (1 + np.exp(-z))

sc = {}
for f, cn, sg in STATICS:
    th = float(np.median(np.r_[FE[f], FB[f]])); scale = float(FB[f].quantile(0.75) - FB[f].quantile(0.25) + 1e-9) * 0.8
    sc[f] = (th, sg, scale)
W = {r.feature: max(r.strength, 0.05) for _, r in ST.iterrows()}
S_ev = np.average([mu_arr(FE[f].values, *sc[f]) for f, _, _ in STATICS], axis=0,
                  weights=[W[f] for f, _, _ in STATICS])
S_bg = np.average([mu_arr(FB[f].values, *sc[f]) for f, _, _ in STATICS], axis=0,
                  weights=[W[f] for f, _, _ in STATICS])
auc_S = auc1(S_ev, S_bg)
hi_share = float((S_bg >= 0.6).mean() * 100)
recall_hi = float((S_ev >= 0.6).mean() * 100)
print(f"\n空间耦合易发性 AUC={auc_S:.3f}；S≥0.6 覆盖 {recall_hi:.1f}% 灾点、{hi_share:.1f}% 随机背景")

# 空间分块可靠性（纬度带留一）
lat_band = pd.cut(E.lat, bins=5, labels=False)
band_rows = []
for b in sorted(lat_band.dropna().unique()):
    m2 = (lat_band == b).values
    if m2.sum() >= 5:
        band_rows.append(dict(band=int(b), n=int(m2.sum()), lon=f"{E.lon[m2].mean():.2f}",
                              auc=auc1(S_ev[m2], S_bg)))
BD = pd.DataFrame(band_rows)
print("\n纬度带 AUC：\n", BD.to_string(index=False))

# ============ D. 时间尺度可靠性：率定期 / 检验期 阈值漂移 ============
cal = F.loc["2021":"2024"]; val = F.loc["2025":"2026"]
drift = []
for f, cn in [("P3", "3 h 降水"), ("P7", "7 h 降水"), ("P24", "24 h 降水"), ("PDD4", "4℃积温"),
              ("VWC_10", "土壤含水量"), ("Rsd_cum3", "3 日辐射")]:
    a, b = cal[f].dropna(), val[f].dropna()
    if len(a) < 100 or len(b) < 100:
        continue
    q90a, q90b = float(a.quantile(0.9)), float(b.quantile(0.9))
    drift.append(dict(feature=f, name=cn, p90_cal=q90a, p90_val=q90b,
                      drift_pct=(q90b - q90a) / abs(q90a) * 100 if q90a else np.nan,
                      stable=bool(q90a >= 5) if f.startswith("P") else True,
                      exceed=float((a > q90a).mean() * 100)))
DR = pd.DataFrame(drift)
DR.to_csv(os.path.join(RES, "q2_drift.csv"), index=False, encoding="utf-8-sig")
print("\n阈值漂移：\n", DR[["name", "p90_cal", "p90_val", "drift_pct"]].to_string(index=False))

# ============ 图 ============
fig = plt.figure(figsize=(5.7, 2.5))
ax = fig.add_subplot(1, 3, 1)
idx = rng.choice(bg.index, 700, replace=False)
s1 = ax.scatter(F.loc[idx, "muE"], F.loc[idx, "muM"], c=F.loc[idx, "TI"], s=6, cmap="YlOrRd",
                vmin=0, vmax=1, alpha=0.8, lw=0)
ax.scatter([F.loc[EVENT, "muE"]], [F.loc[EVENT, "muM"]], marker="*", s=170, color="#b3382c",
           edgecolor="k", lw=0.4, zorder=5)
ax.set_xlabel("能量条件 μ$_E$"); ax.set_ylabel("物源条件 μ$_M$")
ax.set_title("(a) 触发相图（★为事件）", fontsize=8); ax.grid(alpha=0.3, lw=0.4)
fig.colorbar(s1, ax=ax, fraction=0.05, pad=0.02)

ax2 = fig.add_subplot(1, 3, 2)
b = DR.reset_index(drop=True)
ax2.barh(range(len(b)), b.drift_pct, color=["#b3382c" if abs(v) > 15 else "#7b8fa1" for v in b.drift_pct], height=0.6)
ax2.set_yticks(range(len(b)), b.name, fontsize=6.5); ax2.axvline(0, color="k", lw=0.6)
ax2.set_xlabel("P90 阈值漂移 / %"); ax2.set_title("(b) 率定期→检验期", fontsize=8); ax2.grid(axis="x", alpha=0.3, lw=0.4)

ax3 = fig.add_subplot(1, 3, 3)
ax3.barh(range(len(ST)), ST.strength, color="#3a6ea5", height=0.6)
ax3.set_yticks(range(len(ST)), ST.name, fontsize=6.5)
ax3.axvline(auc_S - 0.5, color="#b3382c", ls="--", lw=0.9)
ax3.set_xlabel("|AUC−0.5|"); ax3.set_title(f"(c) 空间因子（耦合 AUC={auc_S:.3f}）", fontsize=8)
ax3.grid(axis="x", alpha=0.3, lw=0.4)
fig.suptitle("图 5  触发条件相图、阈值漂移与空间判别力", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_q2.png"), dpi=300); plt.close(fig)

# 空间易发性栅格图（粗网格）
step = 12
zi = np.arange(0, ny, step); zj = np.arange(0, nx, step)
GI, GJ = np.meshgrid(zi, zj, indexing="ij")
grid_S = np.average([mu_arr(dem[GI, GJ], *sc[f]) for f, _, _ in STATICS], axis=0,
                    weights=[W[f] for f, _, _ in STATICS])
grid_dch = dist_ch[GI, GJ]
grid_S = np.where((grid_dch < 3000) | (dem[GI, GJ] > 4200), grid_S, np.nan)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(np.clip(grid_S, 0, 1), cmap="YlOrRd", vmin=0, vmax=1, origin="upper")
ax.contour(np.arange(0, nx, step), np.arange(0, ny, step), dem[GI, GJ], levels=np.arange(2000, 7000, 1000),
           colors="k", linewidths=0.3, alpha=0.5)
ax.axhline(EVENT and 0, alpha=0)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("图 6  空间易发性格局（S）", fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="S")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_q3_space.png"), dpi=300); plt.close(fig)

json.dump(dict(thresholds=TH.to_dict("records"), mu_event=dict(E=float(F.loc[EVENT, "muE"]),
                                                                 M=float(F.loc[EVENT, "muM"]),
                                                                 W=float(F.loc[EVENT, "muW"])),
               TI_event=ti_ev, TI_median_bg=float(np.median(ti_bg)), AUC_TI=auc_ti,
               grade=ev_grade, bg_above=bg_above, auc_S=auc_S, recall_hi=recall_hi,
               hi_share=hi_share, band=BD.to_dict("records"), drift=DR.to_dict("records")),
          open(os.path.join(RES, "q2_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("完成 q2")
