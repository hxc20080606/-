# -*- coding: utf-8 -*-
"""03_问题一_气象驱动与判别力.py —— 问题一：大气边界层/天气过程/极端事件 与冰崩型泥石流的关联性，输出 Top5"""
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

F = pd.read_csv(os.path.join(DATA, "master.csv.gz"), index_col=0, parse_dates=True)
NAME = dict(FEATURES)


def background(months=(7, 8, 9), hours=(9, 10, 11), years=None):
    m = F.index.month.isin(months) & F.index.hour.isin(hours)
    if years is not None:
        m &= F.index.year.isin(years)
    m &= (F.index != EVENT)
    return F.loc[m]


def auc(x1, x0):
    """有向 AUC = P(x_event > x_bg) + 0.5P(=)，等价 Mann-Whitney U / (n1 n0)"""
    x1 = np.asarray(x1, float); x0 = np.asarray(x0, float)
    x1 = x1[~np.isnan(x1)]; x0 = x0[~np.isnan(x0)]
    if len(x1) < 1 or len(x0) < 1:
        return np.nan, np.nan
    allv = np.concatenate([x1, x0])
    r = pd.Series(allv).rank().values
    R1 = r[:len(x1)].sum()
    A = (R1 - len(x1) * (len(x1) + 1) / 2) / (len(x1) * len(x0))
    # 正态近似 p 值（含结校正）
    n1, n0 = len(x1), len(x0)
    _, cnt = np.unique(allv, return_counts=True)
    tie = (cnt ** 3 - cnt).sum() / (12.0 * (n1 + n0) * (n1 + n0 - 1)) * (n1 + n0)
    var = n1 * n0 / 12.0 * ((n1 + n0 + 1) - tie / (n1 * n0)) if n1 * n0 > 0 else np.nan
    z = (abs(A - 0.5) - 0.5 / min(n1, n0)) / np.sqrt(max(var, 1e-12))
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2))
    return float(A), float(p)


bg = background()
print(f"背景小时 {len(bg)}；事件小时 {EVENT}")

rows = []
for f, cn in FEATURES:
    if f not in F.columns:
        continue
    ev = F.loc[EVENT, f]
    A, p = auc([ev], bg[f].values)
    if not np.isfinite(A):
        continue
    # bootstrap CI
    rng = np.random.default_rng(7)
    boots = []
    x0 = bg[f].dropna().values
    for _ in range(400):
        s = rng.choice(x0, size=len(x0), replace=True)
        a2, _ = auc([ev], s)
        boots.append(a2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # 零膨胀判定：背景里该变量的众数占比（降水类）
    zc = float((bg[f] == bg[f].mode().iloc[0]).mean()) if bg[f].notna().any() else np.nan
    rows.append(dict(feature=f, name=cn, value=float(ev), auc=A, strength=abs(A - 0.5),
                     lo=lo, hi=hi, p=p, zero_share=zc,
                     direction="正相关" if A > 0.5 else "负相关",
                     median_bg=float(bg[f].median()), pct=float((bg[f] < ev).mean() * 100)))
R = pd.DataFrame(rows)

# BH-FDR
order = R.p.assign_o = R.p.rank().astype(int)
R = R.sort_values("p").reset_index(drop=True)
m = len(R)
R["q"] = (R["p"] * m / (R.index + 1)).cummin().clip(upper=1.0)
R = R.sort_values("strength", ascending=False).reset_index(drop=True)

# 零膨胀剔除：|AUC-0.5| 与 zero_share 高度一致的降水类指标判为伪信号
R["pseudo"] = (R["zero_share"] > 0.7) & (R["strength"] < 0.45)
R.to_csv(os.path.join(RES, "q1_features.csv"), index=False, encoding="utf-8-sig")

top = R[~R.pseudo].head(5)
print("\nTop5 关键因子：")
for i, r in top.iterrows():
    print(f"  {i+1}. {r['name']:16s} AUC={r['auc']:.3f} [{r['lo']:.3f},{r['hi']:.3f}] "
          f"强度={r['strength']:.3f} 事件值={r['value']:.2f} 背景中位={r['median_bg']:.2f} 分位={r['pct']:.1f}%")

# ---------- 稳定性：换背景窗口 / 换关联算法 ----------
def top5_of(sub, algo="auc"):
    out = []
    for f, cn in FEATURES:
        if f not in sub.columns:
            continue
        ev = F.loc[EVENT, f]
        if algo == "auc":
            a, _ = auc([ev], sub[f].values)
        else:  # Cohen d 折算 AUC（换一个效应量口径）
            x = sub[f].dropna().values
            if len(x) > 5 and np.nanstd(x) > 0:
                d = (ev - np.nanmean(x)) / (np.nanstd(x) + 1e-12)
                from math import erf
                a = 0.5 * (1 + erf(d / 2.0))
            else:
                a = np.nan
        if np.isfinite(a):
            out.append((f, abs(a - 0.5)))
    out.sort(key=lambda t: -t[1])
    return [f for f, _ in out[:5]]

base5 = list(top.feature)
stab = {}
for tag, bgx, algo in [("原始窗口", bg, "auc"),
                       ("±45d 窗口", background(months=(7, 8, 9), hours=(8, 9, 10, 11, 12)), "auc"),
                       ("去掉当年", background(years=[2021, 2022, 2023, 2024, 2025]), "auc"),
                       ("效应量法", bg, "rank")]:
    t5 = top5_of(bgx, algo)
    stab[tag] = dict(top5=[NAME.get(f, f) for f in t5], overlap=len(set(t5) & set(base5)) / 5)

print("\n稳定性：", json.dumps(stab, ensure_ascii=False))

# ---------- 图 Q1 ----------
fig, ax = plt.subplots(1, 2, figsize=(5.7, 3.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
t12 = R[~R.pseudo].head(12).iloc[::-1]
col = ["#b3382c" if r.p < 0.05 else "#9aa5b1" for _, r in t12.iterrows()]
ax[0].barh(range(len(t12)), t12.strength, color=col, height=0.7)
s_lo = np.minimum(np.abs(t12.lo - 0.5), np.abs(t12.hi - 0.5)).values
s_hi = np.maximum(np.abs(t12.lo - 0.5), np.abs(t12.hi - 0.5)).values
ax[0].errorbar(t12.strength, range(len(t12)),
               xerr=[np.maximum(0, t12.strength - s_lo), np.maximum(0, s_hi - t12.strength)],
               fmt="none", ecolor="k", lw=0.6, capsize=2)
ax[0].set_yticks(range(len(t12)), [n for n in t12.name], fontsize=6.5)
ax[0].set_xlabel("关联强度 |AUC−0.5|")
ax[0].set_title("(a) 前 12 位因子及 95% 自助区间", fontsize=8)
ax[0].grid(axis="x", alpha=0.3, lw=0.4)

pr = R[R.feature.isin(["P3", "P7", "P24", "P30"])].copy()
ax[1].scatter(pr.zero_share * 100, pr.strength, s=26, color="#3a6ea5", zorder=3)
for _, r in pr.iterrows():
    # 【修改】原为 r.name —— Series.name 是该行的“索引标签”（整数行号），图上标出的是 11/15/23/26，
    # 而不是 P3/P7/P24/P30。改为取 name 列（中文指标名）。
    ax[1].annotate(r["name"], (r.zero_share * 100, r.strength), textcoords="offset points",
                   xytext=(4, 3), fontsize=6.5)
ax[1].set_xlim(right=float(pr.zero_share.max() * 100) + 9)   # 【修改】留出标注空间，避免"3 h降水"被裁掉
ax[1].axhline(0.45, color="#b3382c", ls="--", lw=0.7)
ax[1].axvline(70, color="#b3382c", ls="--", lw=0.7)
ax[1].set_xlabel("背景中零值占比 / %"); ax[1].set_ylabel("|AUC−0.5|")
ax[1].set_title("(b) 降水类指标的零膨胀伪值判定", fontsize=8)
ax[1].grid(alpha=0.3, lw=0.4)
fig.suptitle("图 4  极端事件与冰崩的关联性排序及伪信号剔除", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_q1.png"), dpi=300)
plt.close(fig)

json.dump(dict(top5=[dict(name=r["name"], auc=round(r["auc"], 3), strength=round(r["strength"], 3),
                          value=round(r["value"], 3), pct=round(r["pct"], 1)) for _, r in top.iterrows()],
               stability=stab, n_bg=int(len(bg))),
          open(os.path.join(RES, "q1_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("完成 q1")
