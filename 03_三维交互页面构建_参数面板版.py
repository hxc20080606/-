# -*- coding: utf-8 -*-
"""03_三维交互页面构建_参数面板版.py —— 四情景 + 强化视觉的三维动图数据包

输出 吉隆三维_推演_参数面板.html（含参数影响面板）
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】补齐 sys.path 与输出目录
import sys, json, base64, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

# ---------------- 地形与坐标 ----------------
dm = np.load("domain.npz")
Zfull = dm["dem"].astype(float)
DX0, DY0 = float(dm["dx"]), float(dm["dy"])
LON0, LAT0 = float(dm["lon0"]), float(dm["lat0"])
nyf, nxf = Zfull.shape
MX = 111320.0 * np.cos(np.radians(28.3))
MY = 110540.0
L0, B1 = LON0, LAT0
L1 = LON0 + nxf * DX0 / MX
B0 = LAT0 - nyf * DY0 / MY

BS = 6
ny6, nx6 = nyf // BS, nxf // BS
Z = np.nanmean(Zfull[:ny6 * BS, :nx6 * BS].reshape(ny6, BS, nx6, BS), axis=(1, 3))
zmin = float(np.nanmin(Z))
zi = np.clip(np.nan_to_num(Z - zmin), 0, 6000).astype(np.int16)
terr_b64 = base64.b64encode(zi.tobytes()).decode()
print("地形 %d×%d  三角形 %d" % (zi.shape[0], zi.shape[1], 2 * (zi.shape[0] - 1) * (zi.shape[1] - 1)))

# ---------------- 情景 ----------------
SCEN = [
    ("A", "升温型", "sc_v04", 0.4, 25.5, "#ff9f45"),
    ("B", "冰崩型", "q4final", 1.0, 63.8, "#ff5a36"),
    ("C", "降雨型", "sc_v15", 1.5, 95.7, "#4aa3ff"),
    ("D", "复合型", "sc_v25", 2.5, 159.5, "#b06bff"),
]
S = 6          # 空间步长
EVERY = 2      # 时间抽帧

c = np.load("q4_out/corridor.npz", allow_pickle=True)
dxo, dyo = float(c["dx"]), float(c["dy"])
i0, j0 = int(c["i0"]), int(c["j0"])
lon0, lat0 = float(c["lon0"]), float(c["lat0"])
path = c["path"]; cum = np.array(c["cum"])
nyo = int(dm["dem"].shape[1])

D0 = np.load("q4_out/sim_q4final.npz", allow_pickle=True)
hs0 = D0["hs"]; K = int(D0["K"])
ny2, nx2 = hs0.shape[1], hs0.shape[2]

rows = np.arange(0, ny2, S) * K + i0 + K / 2.0
cols = np.arange(0, nx2, S) * K + j0 + K / 2.0
PX = (lon0 - L0) * MX + cols * dxo
PY = (B1 - lat0) * MY + rows * dyo * MY / 110574.0
PXg, PYg = np.meshgrid(PX, PY)
Zc = D0["Z"].astype(float)[::S, ::S]
NC = Zc.size
print("点云 %d 个/帧，x %.1f—%.1f km，y %.1f—%.1f km"
      % (NC, PX.min() / 1e3, PX.max() / 1e3, PY.min() / 1e3, PY.max() / 1e3))

px_b64 = base64.b64encode(PXg.astype(np.float32).tobytes()).decode()
py_b64 = base64.b64encode(PYg.astype(np.float32).tobytes()).decode()
pz_b64 = base64.b64encode(Zc.astype(np.float32).tobytes()).decode()

# 前端位置（沿沟）
gi = (path // nyo - i0) // K
gj = (path % nyo - j0) // K
ok = (gi >= 0) & (gi < ny2) & (gj >= 0) & (gj < nx2)
gi, gj, cumk = gi[ok], gj[ok], cum[ok]


def q8(a, vmax):
    return np.clip(a / vmax * 255, 0, 255).astype(np.uint8)


scen_out = []
for code, name, tag, mul, vol, color in SCEN:
    D = np.load(f"q4_out/sim_{tag}.npz", allow_pickle=True)
    hs = D["hs"]; vs = D["vs"].astype(np.float32); diag = D["diag"]
    fstep = max(1, diag.shape[0] // hs.shape[0])
    tf = [float(diag[min(k * fstep, len(diag) - 1)][0] / 60) for k in range(len(hs))]
    res = None
    for enc in ("utf-8", "gbk"):
        try:
            res = json.load(open(f"q4_out/sim_{tag}.json", encoding=enc)); break
        except UnicodeDecodeError:
            continue
    arr = res["arrival"]

    idx = list(range(0, len(hs), EVERY))
    buf = bytearray()
    fronts, fpos = [], []
    for k in idx:
        buf += q8(hs[k][::S, ::S], 40.0).tobytes()
        buf += q8(vs[k][::S, ::S], 30.0).tobytes()
        h = hs[k]
        wet = np.array([h[max(0, a - 1):a + 2, max(0, b - 1):b + 2].max() > 0.3
                        for a, b in zip(gi, gj)])
        if wet.any():
            kk = np.where(wet)[0].max()
            fronts.append(round(float(cumk[kk] / 1000), 2))
            fpos.append([round(float(PXg.ravel()[0] + (gj[kk] / S) * (PX[1] - PX[0])), 1),
                         round(float(PY[0] + (gi[kk] / S) * (PY[1] - PY[0])), 1)])
        else:
            fronts.append(0.0)
            fpos.append([round(float(PX[0]), 1), round(float(PY[0]), 1)])
    b64 = base64.b64encode(bytes(buf)).decode()
    print("情景 %s %-6s 帧 %3d  %.0f KB" % (code, name, len(idx), len(b64) / 1024))
    scen_out.append(dict(code=code, name=name, mul=mul, vol=vol, color=color,
                         tf=[round(x, 2) for x in tf[::EVERY]],
                         front=fronts, fpos=fpos,
                         arr={k: (None if v is None else round(float(v), 1)) for k, v in arr.items()},
                         fn=len(idx), frames=b64,
                         peak=round(float(res["hmax"]), 1),
                         mass_err=float(res["mass_err"])))

# ---------------- 村庄 ----------------
V = []
for v in list(D0["vill"]):
    la = lat0 - (v["i"] + i0 + .5) * dyo / 110574.0
    lo = lon0 + (v["j"] + j0 + .5) * dxo / MX
    V.append([v["name"], int(v["pop"]), round(lo, 6), round(la, 6), round(float(v["km"]), 1)])
print("村庄", len(V))

# 冰崩源区中心（首个释放块位置）
pi_o = int(path[0] // nyo)
pj_o = int(path[0] % nyo)
src_xy = [round(float(pj_o * dxo), 1), round(float(pi_o * dyo * MY / 110574.0), 1)]

TOWN = [round(float((v[2] - L0) * MX), 1), round(float((B1 - v[3]) * MY), 1)] \
    if (v := next((x for x in V if x[0] == "吉隆镇"), V[-1])) else [0, 0]
print("吉隆镇场景坐标", TOWN)


# ---------------- 各情景的天气型（取历史相似时段） ----------------
import pandas as _pd
_o = _pd.read_csv("clean/obs_hourly_clean.csv")
_o["Timestamp"] = _pd.to_datetime(_o["Timestamp"], errors="coerce")
_o = _o.dropna(subset=["Timestamp"]).set_index("Timestamp").sort_index()
_T1s = _pd.to_numeric(_o["T1"], errors="coerce")
_P1s = _pd.to_numeric(_o["P1h"], errors="coerce").fillna(0.0)
_su = _o.index.month.isin([6, 7, 8])

# 升温型：夏季无雨时 4 h 内增温最大
_dT = (_T1s.shift(-2) - _T1s.shift(2))
_cl = _pd.to_numeric(_o["cloud_idx"], errors="coerce")
_mw = _su & (_P1s < 0.1) & (_T1s > 14) & (_cl < 0.35)
if not _mw.any():
    _mw = _su & (_P1s < 0.1) & (_cl < 0.6)
i_warm = _dT[_mw].idxmax()
# 降雨型：小时雨强最大
i_rain = _P1s.idxmax()
# 冰崩型：2026-08-26 10:00（实际事件）
i_ice = _pd.Timestamp("2026-08-26 10:00")
# 复合型：有降雨且气温最高
_c = _P1s[_P1s > 2.0].index
i_comp = _T1s.loc[_c].idxmax() if len(_c) else i_rain


def _win(ref, name):
    hs = [-1, 0, 1, 2]
    idx = [ref + _pd.Timedelta(hours=h) for h in hs]
    def g(col, k=1.0, nd=2):
        v = _pd.to_numeric(_o[col].reindex(idx), errors="coerce").ffill().bfill()
        return [round(float(x) * k, nd) for x in v]
    return dict(name=name, ref=str(ref)[:16], t=[h * 60 for h in hs],
                T=g("T1"), RH=g("RH1", 1, 1), WS=g("WS1"),
                CL=g("cloud_idx", 100, 0), P=g("P1h"))


WX = {
    "A": _win(i_warm, "升温主导：高辐射、干热、无降水"),
    "B": _win(i_ice,  "冰崩主导：高云蔽空、低云缺失、无降水"),
    "C": _win(i_rain, "降雨主导：短时强降水、高湿"),
    "D": _win(i_comp, "复合型：前期降雨叠加高温"),
}
print("天气型参考期：", {k: (v["ref"], v["name"]) for k, v in WX.items()})

# ---------------- 情景风险表 ----------------
RISK = []
for _code, _name, _tag, _mul, _vol, _col in SCEN:
    _r = None
    for _enc in ("utf-8", "gbk"):
        try:
            _r = json.load(open(f"q4_out/sim_{_tag}.json", encoding=_enc)); break
        except UnicodeDecodeError:
            continue
    _a = _r["arrival"]
    _hit = [v for v in V if v[0] != "吉隆口岸" and _a.get(v[0]) is not None]
    _first = min((_a[v[0]] for v in _hit), default=None)
    _town = _a.get("吉隆镇"); _port = _a.get("吉隆口岸")
    _win = None if (_port is None or _first is None) else round(_port - _first, 1)
    RISK.append(dict(code=_code, name=_name, vol=_vol,
                     first=None if _first is None else round(_first, 1),
                     town=None if _town is None else round(_town, 1),
                     port=None if _port is None else round(_port, 1),
                     win=_win, vill=len(_hit), pop=int(sum(v[1] for v in _hit))))
print("风险表：", [(r["code"], r["vill"], r["pop"], r["port"]) for r in RISK])


payload = dict(
    bbox=[L0, L1, B0, B1], zmin=zmin, tz_n=int(zi.shape[0]), tz_m=int(zi.shape[1]),
    fx=int(PXg.shape[1]), fy=int(PXg.shape[0]), nc=int(NC), pt=float(dxo * K * S * 1.35),
    town=TOWN,
    exag=2.0, vill=V, src=src_xy, ev=[85.37751, 28.27855], wx=WX, risk=RISK,
)

SEV = json.load(open("q2_out/severity.json", encoding="utf-8"))
PROXY = json.load(open("q4_out/proxy.json", encoding="utf-8"))
print("代理系数 R2：", PROXY["r2"])
HTML = open("模板_三维页面_参数面板版.html", encoding="utf-8").read()
blobs = []
for s_ in scen_out:
    fr = s_.pop("frames", None)
    if fr:
        blobs.append(f'const FR_{s_["code"]} = "{fr}";')
HTML = (HTML.replace("__META__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            .replace("__SCEN__", json.dumps(scen_out, ensure_ascii=False, separators=(",", ":")))
            .replace("__TERR__", terr_b64)
            .replace("__PX__", px_b64)
            .replace("__PY__", py_b64)
            .replace("__PZ__", pz_b64)
            .replace("/*__FRAMES__*/", "\n".join(blobs))
            .replace("__SEV__", json.dumps(SEV, ensure_ascii=False, separators=(",", ":")))
            .replace("__PROXY__", json.dumps(PROXY, ensure_ascii=False, separators=(",", ":"))))
open("吉隆三维_推演_参数面板.html", "w", encoding="utf-8").write(HTML)
print("saved 吉隆三维_推演_参数面板.html %.2f MB" % (os.path.getsize("吉隆三维_推演_参数面板.html") / 1e6))
