# -*- coding: utf-8 -*-
"""公共模块_路径与数据读写.py —— 公共路径、数据读取、质控、特征工程

【修改说明 · 路径层】
原稿把作者本机绝对路径写死在源码里（E:\\Chatbox下载\\...、C:\\Users\\huang\\Desktop\\...），
换机器必然 FileNotFoundError。现改为“脚本相对 + 环境变量覆盖 + 多候选自动探测”：

    ROOT = 本文件所在目录的上一级（= 论文附录包根目录，含 01_代码/02_结果/03_图表/04_数据）
    DATA = ROOT/04_数据  → 不存在则 ROOT/data
    FIGS = ROOT/03_图表  → 不存在则 ROOT/figs
    RES  = ROOT/02_结果  → 不存在则 ROOT/results
    Q4   = 环境变量 Q4_DIR → 否则依次找 ROOT/q4、ROOT/../q4（corridor.npz、domain.npz）
    ATT  = 环境变量 ATT_DIR → 否则依次找 ROOT/附件、ROOT/../附件（原始附件 1–8，可选）

原始大体量数据（附件 1 四族 CSV、附件 6 DBF、附件 7 DEM.tif）未随包提供时：
    - 观测面板回退到 04_数据/master.csv.gz（RW_DATA_AVAILABLE=False）；
    - DEM 回退到 Q4/domain.npz 的 dem 数组（同一套 27.2×30.7 m DEM 的 npz 转存）；
    - 84 处灾点回退到 04_数据/events84.csv（含 lon/lat/x_coord/y_coord）。
"""
import os, glob, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _first_dir(*cands):
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return cands[-1]


def _first_file(*cands):
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


DATA = _first_dir(os.path.join(ROOT, "04_数据"), os.path.join(ROOT, "data"))
FIGS = _first_dir(os.path.join(ROOT, "03_图表"), os.path.join(ROOT, "figs"))
RES = _first_dir(os.path.join(ROOT, "02_结果"), os.path.join(ROOT, "results"))

ATT = _first_dir(os.environ.get("ATT_DIR", ""),
                 os.path.join(ROOT, "附件"),
                 os.path.join(os.path.dirname(ROOT), "附件"),
                 os.path.join(os.path.dirname(ROOT), "att"))
DIR1 = os.path.join(ATT, "（1）西藏吉隆高寒山区地气相互作用逐小时综合观测数据集（2021–2026）")
DIR7 = os.path.join(ATT, "（7）2026年8月26日日喀则市吉隆县泥石流灾害区DEM数据")

Q4 = _first_dir(os.environ.get("Q4_DIR", ""),
                os.path.join(ROOT, "q4"),
                os.path.join(os.path.dirname(ROOT), "q4"))

CORRIDOR = _first_file(os.path.join(Q4, "corridor.npz"))
DOMAIN = _first_file(os.path.join(Q4, "domain.npz"))
MASTER = _first_file(os.path.join(DATA, "master.csv.gz"))

# 原始附件 1 是否存在（决定 run_prep 是从原始 CSV 重建还是复用 master）
RAW_DATA_AVAILABLE = bool(glob.glob(os.path.join(DIR1, "MET_Gyirong_*.csv")))

for d in (DATA, FIGS, RES):
    os.makedirs(d, exist_ok=True)


def load_dem():
    """DEM 数组：优先附件 7 的 DEM.tif，缺失则回退 q4/domain.npz 的 dem。返回 (dem, meta)。"""
    tif = _first_file(os.path.join(DIR7, "DEM.tif"))
    if tif:
        from PIL import Image
        dem = np.array(Image.open(tif), dtype=np.float64)
        return dem, dict(source=tif)
    if DOMAIN:
        d = np.load(DOMAIN, allow_pickle=True)
        dem = np.asarray(d["dem"], dtype=np.float64)
        return dem, dict(source=DOMAIN, dx=float(d["dx"]), dy=float(d["dy"]),
                         lon0=float(d["lon0"]), lat0=float(d["lat0"]))
    raise FileNotFoundError(
        "既没有附件 7 的 DEM.tif，也没有 q4/domain.npz；请把 DEM 放入 附件（7）目录，"
        "或设置 Q4_DIR 指向含 domain.npz 的目录。")


def load_corridor():
    if not CORRIDOR:
        raise FileNotFoundError("缺少 q4/corridor.npz（由 04_q4_legacy/build2.py 生成），"
                                "可用环境变量 Q4_DIR 指定其所在目录。")
    return np.load(CORRIDOR, allow_pickle=True)


def load_events():
    """84 处历史灾点：优先附件 6 DBF，缺失则回退 04_数据/events84.csv。"""
    import struct
    cand = glob.glob(os.path.join(ATT, "（6）*", "*.dbf")) + \
        glob.glob(os.path.join(ATT, "（6）*", "*", "*.dbf"))
    if cand:
        raw = open(cand[0], "rb").read()
        nrec = struct.unpack("<I", raw[4:8])[0]
        hlen = struct.unpack("<H", raw[8:10])[0]
        rlen = struct.unpack("<H", raw[10:12])[0]
        fields, pos = [], 32
        while raw[pos] != 0x0D:
            nm = raw[pos:pos + 11].split(b"\x00")[0].decode("gbk", "ignore")
            fields.append((nm, chr(raw[pos + 11]), raw[pos + 16]))
            pos += 32
        rows = []
        for i in range(nrec):
            rec = raw[hlen + i * rlen: hlen + (i + 1) * rlen]
            o, d = 1, {}
            for nm, t, l in fields:
                d[nm] = rec[o:o + l].decode("gbk", "ignore").strip()
                o += l
            rows.append(d)
        E = pd.DataFrame(rows)
        E["lon"] = pd.to_numeric(E["x_coord"], errors="coerce")
        E["lat"] = pd.to_numeric(E["y_coord"], errors="coerce")
        src = cand[0]
    else:
        csv = _first_file(os.path.join(DATA, "events84.csv"))
        if not csv:
            raise FileNotFoundError("既没有附件 6 的 DBF，也没有 04_数据/events84.csv")
        E = pd.read_csv(csv)
        src = csv
    E = E.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    if "time" in E.columns:
        E["time"] = pd.to_datetime(E["time"], errors="coerce")
    else:
        E["time"] = pd.to_datetime(E.get("发生Time", pd.Series([""] * len(E))).astype(str),
                                   format="%Y%m%d", errors="coerce")
    return E, src

EVENT_UTC = pd.Timestamp("2026-08-26 02:30")     # 北京时 10:30
EVENT = pd.Timestamp("2026-08-26 10:00")         # 所在小时（北京时）
SENT = 9998.0


def _read_family(fam):
    fs = sorted(glob.glob(os.path.join(DIR1, f"{fam}_Gyirong_*.csv")))
    out = []
    for f in fs:
        df = pd.read_csv(f, low_memory=False)
        t = df["Timestamp"].astype(str)
        df["time"] = pd.to_datetime(t, format="mixed", errors="coerce")
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df = df.drop(columns=["Timestamp"]).sort_values("time")
    qc = [c for c in df.columns if str(c).startswith("QC_")]
    num = [c for c in df.columns if c not in qc and c != "time"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c].abs() > SENT, c] = np.nan
    # QC：标记为 8/9（缺测/可疑）的置 NaN
    for c in qc:
        v = pd.to_numeric(df[c], errors="coerce")
        base = c[3:]
        if base in df.columns:
            bad = v.isin([8, 9]) | (v >= 3)
            df.loc[bad, base] = np.nan
    df = df.set_index("time")
    df = df[~df.index.duplicated(keep="first")]
    return df


def load_all():
    """读取四族观测，统一到逐小时（北京时），返回 DataFrame"""
    frames = {}
    for fam in ("MET", "RADM", "SOIL", "FLUX"):
        frames[fam] = _read_family(fam)
    idx = pd.date_range("2021-01-01 00:00", "2026-08-31 23:00", freq="h")
    data = pd.DataFrame(index=idx)
    for fam, df in frames.items():
        df = df.reindex(idx)
        data = data.join(df, how="left")
    return data


def gap_fill(s, max_hours=6):
    """短缺口线性插值（<=max_hours），长缺口保持 NaN"""
    s = s.copy()
    miss = s.isna()
    if not miss.any():
        return s
    grp = (miss != miss.shift()).cumsum()
    run = miss.groupby(grp).transform("sum")
    fillable = miss & (run <= max_hours)
    return s.interpolate(limit_direction="both").where(~miss | fillable, np.nan).where(~miss | fillable, s)


def build_features(df):
    """派生特征（全部为北京时小时尺度）"""
    F = pd.DataFrame(index=df.index)
    g = lambda c: df[c] if c in df.columns else pd.Series(np.nan, index=df.index)

    # ---- 气象 ----
    F["Ta_2m"] = g("Ta_2m(degree C)")
    F["Ta_20m"] = g("Ta_20m(degree C)")
    F["dT_inv"] = F["Ta_20m"] - F["Ta_2m"]                  # 逆温强度
    F["dT24"] = F["Ta_2m"] - F["Ta_2m"].shift(24)           # 24 h 变温
    F["RH_2m"] = g("RH_2m(%)")
    F["RH_grad"] = g("RH_20m(%)") - g("RH_2m(%)")
    F["WS_10m"] = g("WS_10m(m/s)")
    F["WS_shear"] = g("WS_20m(m/s)") / g("WS_2m(m/s)").replace(0, np.nan)
    F["Pres"] = g("Pressure(hPa)")
    F["Precip"] = g("Precip(mm)").fillna(0.0)

    # ---- 辐射 ----
    Rsd, Rsu = g("Rsd(W/m2)"), g("Rsu(W/m2)")
    Rld, Rlu = g("Rld(W/m2)"), g("Rlu(W/m2)")
    F["Rsd"] = Rsd
    F["Rnet"] = Rsd - Rsu + Rld - Rlu
    F["albedo"] = (Rsu / Rsd.replace(0, np.nan)).clip(0, 1)
    F["Rld"] = Rld

    # ---- 土壤 ----
    F["VWC_10"] = g("VWC_0.1m(m3/m3)")
    F["VWC_40"] = g("VWC_0.4m(m3/m3)")
    F["VWC_grad"] = F["VWC_10"] - F["VWC_40"]
    F["soilT_10"] = g("soilT_0.1m(degree C)")
    F["soilT_grad"] = g("soilT_0.1m(degree C)") - g("soilT_0.4m(degree C)")
    F["G_10"] = g("G_0.1m(W/m2)")

    # ---- 湍流 ----
    F["H"] = g("H(W/m2)")
    F["LE"] = g("LE(W/m2)")
    F["USTAR"] = g("USTAR(m/s)")
    F["TKE"] = g("TKE(m2/s2)")
    F["VPD"] = g("VPD(hPa)")
    F["Bowen"] = F["H"] / F["LE"].replace(0, np.nan)

    # ---- 累积/变率 ----
    for k in (3, 7, 24, 30):
        F[f"P{k}"] = F["Precip"].rolling(k, min_periods=int(k * 0.6)).sum()
    F["Rsd_sd24"] = F["Rsd"].rolling(24, min_periods=18).std()
    F["Rsd_cum3"] = F["Rsd"].rolling(3, min_periods=2).sum()
    F["Rnet_cum3"] = F["Rnet"].rolling(3, min_periods=2).sum()
    F["PDD4"] = (F["Ta_2m"] - 4.0).clip(lower=0).rolling(24, min_periods=18).sum()
    F["PDD0"] = (F["Ta_2m"]).clip(lower=0).rolling(24, min_periods=18).sum()
    F["dP24"] = F["Pres"] - F["Pres"].shift(24)
    return F


FEATURES = [
    ("Ta_2m", "2 m 气温"), ("dT_inv", "逆温强度(20m−2m)"), ("dT24", "24 h 变温"),
    ("RH_2m", "2 m 相对湿度"), ("RH_grad", "湿度梯度(20m−2m)"),
    ("WS_10m", "10 m 风速"), ("WS_shear", "风速切变"), ("Pres", "气压"), ("dP24", "24 h 变压"),
    ("Rsd", "短波辐射"), ("Rsd_sd24", "短波辐射24h变率"), ("Rsd_cum3", "3日累积短波辐射"),
    ("Rnet", "净辐射"), ("Rnet_cum3", "3日累积净辐射"), ("albedo", "地表反照率"), ("Rld", "长波辐射"),
    ("VWC_10", "0.1 m土壤含水量"), ("VWC_grad", "土壤水分梯度"), ("soilT_10", "0.1 m土壤温度"),
    ("soilT_grad", "土壤温度梯度"), ("G_10", "土壤热通量"),
    ("H", "感热通量"), ("LE", "潜热通量"), ("USTAR", "摩擦速度"), ("TKE", "湍动能"),
    ("VPD", "饱和水汽压差"), ("Bowen", "波文比"),
    ("PDD4", "4℃积温(24h)"), ("P3", "3 h降水"), ("P7", "7 h降水"),
    ("P24", "24 h降水"), ("P30", "30 h降水"),
]
