# -*- coding: utf-8 -*-
"""05_问题三_到达时间与预警区间.py —— 问题三：小时级触发风险（Cox 部分似然）→ 触发时间 95% 区间 / 预警提前量 / 区间覆盖率 / 空间距离范围"""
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
# 特征取问题一的判别力头部（能量输入 + 地气热交换 + 干热条件）
FEAT = ["soilT_grad", "PDD4", "G_10", "Rsd_sd24", "VPD", "VWC_10"]
NAME = dict(FEATURES)
WARM = F.loc[F.index.month.isin([5, 6, 7, 8, 9])].copy()
TAU = 1.0 / len(WARM)
print(f"暖季小时 {len(WARM)}，基准事件率 τ = {TAU:.2e}")

SC = F[FEAT].copy()
SC["VWC_10"] *= 100
SC["PDD4"] /= 100
SC["Rsd_sd24"] /= 100
MU_, SD_ = SC.mean(), SC.std().replace(0, 1.0)

def design(df):
    X = df[FEAT].copy()
    X["VWC_10"] *= 100
    X["PDD4"] /= 100
    X["Rsd_sd24"] /= 100
    return ((X - MU_) / SD_).values

def pool_before(cutoff):
    return WARM.loc[WARM.index < cutoff].dropna(subset=FEAT)

def cox_beta(Xe, Xpool, ridge=0.5, iters=80):
    """单事件 Cox 部分似然：L = x_e·β − log Σ exp(x_j·β)"""
    X = np.vstack([Xe[None, :], Xpool])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        e = np.exp(np.clip(X @ b, -50, 50))
        s = e.sum()
        p = e / s
        g = X[0] - p @ X - ridge * b
        H = (X.T * p) @ X - np.outer(p @ X, p @ X) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b

def lam_curve(b, cutoff):
    """λ(t) = exp(β·(x−x̄)) / Σ_warm exp(β·(x−x̄)) ，保证暖季期望事件数 = 1"""
    Xw = design(WARM.dropna(subset=FEAT))
    z = Xw @ b
    denom = np.exp(z - z.max()).sum() * np.exp(z.max())
    sub = F.loc[cutoff[0]:cutoff[1], FEAT].ffill().fillna(0)
    zz = design(sub) @ b
    lam = np.exp(zz) / denom
    return pd.Series(lam, index=sub.index)

def trigger_dist(lam):
    p = 1 - np.exp(-lam.values)
    S = np.cumprod(1 - p)
    dens = np.r_[p[0], S[:-1] * p[1:]]
    dens = dens / max(dens.sum(), 1e-15)
    return p, dens

def ci_from_dens(dens, idx, q=(0.025, 0.975)):
    c = np.cumsum(dens)
    out = []
    for qq in q:
        k = int(np.searchsorted(c, qq))
        out.append(idx[min(k, len(idx) - 1)])
    return out

T0, T1 = pd.Timestamp("2026-08-16"), pd.Timestamp("2026-08-29")
Xe = design(F.loc[[EVENT], FEAT].fillna(F[FEAT].median()))[0]
pool = pool_before(pd.Timestamp("2026-08-20"))
b = cox_beta(Xe, design(pool))
coef = pd.DataFrame(dict(feature=FEAT, beta=b.round(3)))
print("\nCox 部分似然系数（标准化尺度）：\n", coef.to_string(index=False))

lam = lam_curve(b, (T0, T1))
p, dens = trigger_dist(lam)
lo, hi = ci_from_dens(dens, lam.index)
That = lam.index[int(np.argmax(dens))]
p_ev = float(1 - np.exp(-lam[EVENT]))
print(f"\n事件小时风险 p = {p_ev:.3e}；密度峰值 T̂ = {That}")
print(f"触发时间 95% 区间 = [{lo} , {hi}]，宽度 {(hi-lo).total_seconds()/3600:.1f} h")

# ---------- 区间覆盖率：滚动原点回测 ----------
cuts = ["2021-08-20", "2022-08-20", "2023-08-20", "2024-08-20", "2025-08-20"]
rows, cov = [], 0
for i, cdt in enumerate(cuts):
    cd = pd.Timestamp(cdt)
    pl = pool_before(cd)
    if len(pl) < 500:
        continue
    bi = cox_beta(Xe, design(pl))
    li = lam_curve(bi, (T0, T1))
    dpi, di = trigger_dist(li)
    l_, h_ = ci_from_dens(di, li.index)
    hit = bool(l_ <= EVENT <= h_)
    cov += int(hit)
    rows.append(dict(train_end=cdt, T_hat=str(li.index[int(np.argmax(di))]), lo=str(l_), hi=str(h_),
                     width_h=round((h_ - l_).total_seconds() / 3600, 1), hit=hit))
C = pd.DataFrame(rows)
PICP = cov / len(C) if len(C) else float("nan")
print("\n滚动原点回测：\n", C.to_string(index=False))
print(f"区间覆盖率 PICP = {cov}/{len(C)} = {PICP*100:.0f}%（名义 95%）")

# ---------- 预警提前量 ----------
alerts = []
for budget in (5, 10, 20, 40, 80):
    th = float(np.sort(p)[-min(budget, len(p))])
    hit = lam[p >= th]
    first = hit.index[0] if len(hit) else None
    lead = (EVENT - first).total_seconds() / 3600 if first is not None else np.nan
    alerts.append(dict(budget=budget, thr=th, first_alert=str(first), lead_h=lead,
                       hit=bool(np.isfinite(lead) and lead >= 0)))
A = pd.DataFrame(alerts)
print("\n预警提前量：\n", A.to_string(index=False))

stages = [
    dict(stage="三级（蓝）", basis="μE ≥ 0.7（3 日辐射/积温）", lead_h=72, action="冰崩与融水趋势加密监测"),
    dict(stage="二级（橙）", basis="TI ≥ 0.6 且 PDD4 超临界", lead_h=24, action="沟道巡查、封控准备"),
    dict(stage="一级（红）", basis="TI ≥ 0.8 且风险进入前 1%", lead_h=6, action="撤离与口岸封闭"),
]

c = load_corridor()          # 【修改】绝对路径 → common.Q4
L_port = float(c["L_port"]) / 1000
# 【修改】原稿读取 q4/res_FINAL_m0.003_x14000_c250_open.json（该文件未随包提供）。
# 现改为：优先读 run_q4_anim.py 产出的 02_结果/q4_metrics.json，缺失时用论文 9.3 表 9 的值。
q4f = os.path.join(RES, "q4_metrics.json")
PAPER = {"吉隆口岸": 6.93, "吉隆镇": 3.09}       # 论文 9.2/9.3 标定结果
if os.path.exists(q4f):
    q4 = json.load(open(q4f, encoding="utf-8"))
    ARR = q4.get("arrival", {})
    t_port = next((ARR[k] for k in ("吉隆口岸(20.39km)", "20.39km", "20km", "吉隆口岸")
                   if ARR.get(k) is not None), PAPER["吉隆口岸"])
    t_town = next((ARR[k] for k in ("吉隆镇(13.4km)", "13.4km", "14km", "吉隆镇")
                   if ARR.get(k) is not None), PAPER["吉隆镇"])
    print(f"[q3] 到达时刻取自 {q4f}：口岸 {t_port} min、吉隆镇 {t_town} min")
else:
    t_port, t_town = PAPER["吉隆口岸"], PAPER["吉隆镇"]
    print(f"[q3] 未找到 q4_metrics.json，采用论文表 9 值：口岸 {t_port} min、吉隆镇 {t_town} min")
spatial = dict(L_port_km=round(L_port, 2), t_port_min=t_port, t_town_min=t_town,
               v_mean=round(L_port * 1000 / (t_port * 60), 1), band_halfwidth_m=700,
               impact_corridor_km=round(L_port, 2))

fig = plt.figure(figsize=(5.7, 2.4))
ax = fig.add_subplot(1, 3, (1, 2))
ax.plot(lam.index, p * 1e4, color="#b3382c", lw=0.9, label="小时触发风险 ×10$^{-4}$")
ax.axvspan(lo, hi, color="#d08000", alpha=0.20, label="触发时刻 95% 区间")
ax.axvline(EVENT, color="k", ls="--", lw=0.8)
ax.annotate("实际 08-26 10:30", xy=(EVENT, np.max(p) * 1e4 * 0.7), fontsize=6.5, rotation=90)
ax.set_ylabel("p(t) × 10$^{-4}$")
ax.set_title(f"(a) 触发风险与 95% 区间（PICP={PICP*100:.0f}%）", fontsize=8)
ax.legend(fontsize=6, loc="upper left"); ax.grid(alpha=0.3, lw=0.4)
ax.tick_params(axis="x", labelsize=6, rotation=30)

ax2 = fig.add_subplot(1, 3, 3)
ax2.plot([0, L_port], [0, t_port], "-o", color="#2e7d4f", ms=3, lw=1.2, label="口岸")
ax2.plot([0, 13.4], [0, t_town], "--s", color="#b3382c", ms=3, lw=1.0, label="吉隆镇")
ax2.set_xlabel("沿沟距离 / km"); ax2.set_ylabel("到达时刻 / min")
ax2.set_title("(b) 空间距离—时间关系", fontsize=8)
ax2.legend(fontsize=6); ax2.grid(alpha=0.3, lw=0.4)
fig.suptitle("图 7  触发时间概率预报、95% 区间与空间距离范围", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_q3.png"), dpi=300); plt.close(fig)

json.dump(dict(coef=coef.set_index("feature")["beta"].to_dict(), tau=TAU, p_event=p_ev,
               T_hat=str(That), ci95=[str(lo), str(hi)],
               ci_width_h=round((hi - lo).total_seconds() / 3600, 1), picp=PICP,
               backtest=C.to_dict("records"), alerts=A.to_dict("records"),
               stages=stages, spatial=spatial),
          open(os.path.join(RES, "q3_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
C.to_csv(os.path.join(RES, "q3_backtest.csv"), index=False, encoding="utf-8-sig")
print("\n空间距离范围：", spatial)
print("完成 q3")
