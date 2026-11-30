# -*- coding: utf-8 -*-
"""02_数据预处理与质控.py —— 数据预处理与质控（问题一~四共用的主表）"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from 公共模块_路径与数据读写 import *

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 8

if RAW_DATA_AVAILABLE:
    print("[1] 读取四族观测 …")
    raw = load_all()
    print("   原始矩阵", raw.shape)
    src = raw
else:
    # 【修改】附件 1 原始 CSV 未随包提供时的回退：直接复用已生成的逐小时主表
    print("[1] 未找到附件 1 的四族原始 CSV（大体量原始数据未随包提供）")
    if not MASTER:
        raise FileNotFoundError(
            "既没有附件 1 原始 CSV，也没有 04_数据/master.csv.gz。请把附件 1 解压到 "
            f"{DIR1}（或设置 ATT_DIR），或提供已生成的主表。")
    print(f"    回退：复用已生成的 {MASTER}")
    src = pd.read_csv(MASTER, index_col=0, parse_dates=True)
    print("   主表", src.shape)

# ---------- 质控报告 ----------
rep = {}
fam_cols = {
    "MET": [c for c in src.columns if c.startswith(("WS_", "WD_", "Ta_", "RH_", "Pressure", "Precip"))],
    "RADM": [c for c in src.columns if c.startswith(("Rsd", "Rsu", "Rld", "Rlu"))],
    "SOIL": [c for c in src.columns if c.startswith(("soilT_", "VWC_", "G_"))],
    "FLUX": [c for c in src.columns if c in ("Ux(m/s)", "Uy(m/s)", "Uz(m/s)", "LE(W/m2)", "H(W/m2)",
                                            "USTAR(m/s)", "TKE(m2/s2)", "VPD(hPa)", "TAU(kg/m*s2)")],
}
if not RAW_DATA_AVAILABLE:
    # 【修改】回退模式：主表只有 32 个派生列，按族分组统计缺失率
    fam_cols = {
        "MET": ["Ta_2m", "Ta_20m", "dT_inv", "dT24", "RH_2m", "RH_grad", "WS_10m", "WS_shear",
                "Pres", "Precip", "dP24"],
        "RADM": ["Rsd", "Rnet", "albedo", "Rld", "Rsd_sd24", "Rsd_cum3", "Rnet_cum3"],
        "SOIL": ["VWC_10", "VWC_40", "VWC_grad", "soilT_10", "soilT_grad", "G_10"],
        "FLUX": ["H", "LE", "USTAR", "TKE", "VPD", "Bowen"],
    }
yr = src.index.year
tab = []
for fam, cols in fam_cols.items():
    for y in sorted(set(yr)):
        sub = src.loc[yr == y, cols]
        tab.append(dict(family=fam, year=int(y), miss=float(sub.isna().mean().mean()),
                        n=int(len(sub))))
tab = pd.DataFrame(tab)
tab.to_csv(os.path.join(DATA, "qc_by_year.csv"), index=False, encoding="utf-8-sig")
rep["总体缺失率"] = {f: round(float(src[[c for c in cols if c in src.columns]].isna().mean().mean()), 4)
                  for f, cols in fam_cols.items()}
rep["覆盖时段"] = [str(src.index.min()), str(src.index.max())]
rep["小时总数"] = int(len(src))
rep["数据来源"] = "附件1 原始四族 CSV" if RAW_DATA_AVAILABLE else f"回退复用 {os.path.basename(MASTER)}"

if RAW_DATA_AVAILABLE:
    print("[2] 派生特征 …")
    F = build_features(raw)

    # 短缺口插补（连续量 <=3 h），降水缺失记 0
    cont = [c for c in F.columns if c != "Precip"]
    F[cont] = F[cont].apply(lambda s: s.interpolate(limit=3, limit_area="inside"))
    F["Precip"] = F["Precip"].fillna(0.0)
    for k in (3, 7, 24, 30):
        F[f"P{k}"] = F["Precip"].rolling(k, min_periods=1).sum()
else:
    print("[2] 复用主表中的派生特征，跳过重建")
    F = src

rep["事件小时特征完整性"] = {k: int(v) for k, v in F.loc[EVENT].notna().items() if v}
rep["主表"] = [int(F.shape[0]), int(F.shape[1])]
print("   主表", F.shape)
if RAW_DATA_AVAILABLE:      # 回退模式下不覆盖已有主表
    F.to_csv(os.path.join(DATA, "master.csv.gz"), compression="gzip", encoding="utf-8")

# ---------- 图 1：完整率热力图 ----------
piv = tab.pivot(index="family", columns="year", values="miss") * 100
fig, ax = plt.subplots(figsize=(5.4, 2.4))
im = ax.imshow(piv.values, cmap="RdYlGn_r", vmin=0, vmax=60, aspect="auto")
ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=8)
ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
ax.set_title("图 1  四族观测逐小时数据缺失率（%）", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_p1_missing.png"), dpi=300); plt.close(fig)

# ---------- 图 2：事件窗口时序 ----------
w = F.loc["2026-08-18":"2026-08-28"]
fig, ax = plt.subplots(4, 1, figsize=(5.6, 5.4), sharex=True)
ax[0].plot(w.index, w["Rsd"], color="#d08000", lw=0.9, label="短波辐射")
ax[0].plot(w.index, w["Rnet"], color="#b3382c", lw=0.8, alpha=0.7, label="净辐射")
ax[0].set_ylabel("W·m$^{-2}$"); ax[0].legend(fontsize=6, loc="upper right")
ax[1].plot(w.index, w["Ta_2m"], color="#b3382c", lw=0.9, label="2 m 气温")
ax[1].plot(w.index, w["Ta_20m"], color="#2e7d4f", lw=0.8, alpha=0.8, label="20 m 气温")
ax[1].set_ylabel("℃"); ax[1].legend(fontsize=6, loc="upper right")
ax[2].plot(w.index, w["VWC_10"], color="#1f6fb4", lw=0.9, label="0.1 m 含水量")
ax[2].plot(w.index, w["VWC_40"], color="#7b8fa1", lw=0.8, label="0.4 m 含水量")
ax[2].set_ylabel("m³·m$^{-3}$"); ax[2].legend(fontsize=6, loc="upper right")
ax[3].bar(w.index, w["Precip"], width=0.03, color="#3a6ea5", label="小时降水")
ax[3].set_ylabel("mm"); ax[3].legend(fontsize=6, loc="upper right")
for a in ax:
    a.axvline(EVENT, color="k", ls="--", lw=0.8)
    a.grid(alpha=0.3, lw=0.4)
ax[3].annotate("2026-08-26 10:30 冰崩—泥石流", xy=(EVENT, ax[3].get_ylim()[1] * 0.7),
               xytext=(10, 0), textcoords="offset points", fontsize=7)
fig.suptitle("图 2  事件窗口逐小时观测（北京时）", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_p2_window.png"), dpi=300); plt.close(fig)

# ---------- 图 3：事件日降水为 0 的证据 ----------
bg = F.loc[(F.index.month.isin([7, 8, 9])) & (F.index.hour.isin([9, 10, 11]))]
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
v = bg["P3"].dropna()
ax[0].hist(v, bins=np.arange(0, 12, 0.5), color="#7b8fa1", edgecolor="w", lw=0.3)
ax[0].axvline(F.loc[EVENT, "P3"], color="#b3382c", lw=1.4)
ax[0].set_xlabel("3 h 降水 / mm"); ax[0].set_ylabel("小时数")
ax[0].set_title("(a) 暖季背景 vs 事件时刻", fontsize=8)
ax[0].text(0.5, v.value_counts().max() * 0.8, f"事件时刻 = {F.loc[EVENT,'P3']:.1f} mm", color="#b3382c", fontsize=7)
v2 = bg["Rsd_cum3"].dropna()
ax[1].hist(v2, bins=24, color="#d08000", edgecolor="w", lw=0.3)
ax[1].axvline(F.loc[EVENT, "Rsd_cum3"], color="#b3382c", lw=1.4)
ax[1].set_xlabel("3 日累积短波辐射 / MJ·m$^{-2}$"); ax[1].set_title("(b) 同口径辐射", fontsize=8)
ax[1].text(0.35, ax[1].get_ylim()[1] * 0.8, f"事件 {F.loc[EVENT,'Rsd_cum3']/1e3:.2f} MJ·m⁻²", color="#b3382c", fontsize=7)
fig.suptitle("图 3  “单日无降水”证据：事件时刻落在降水分布左端", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_p3_norain.png"), dpi=300); plt.close(fig)

json.dump(rep, open(os.path.join(DATA, "prep_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1)[:1200])
print("完成")
