# -*- coding: utf-8 -*-
"""读取SHP文件_最简矢量读取器.py —— 最小 SHP/DBF 读取器（只处理 Point / PolyLine / Polygon）"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】补齐 sys.path 与输出目录
import struct, sys


def read_shp(path):
    data = open(path, "rb").read()
    stype = struct.unpack("<i", data[32:36])[0]
    feats = []
    off = 100
    n = len(data)
    while off + 8 <= n:
        rn, clen = struct.unpack(">ii", data[off:off + 8])
        off += 8
        rec = data[off:off + clen * 2]
        off += clen * 2
        st = struct.unpack("<i", rec[0:4])[0]
        if st == 0:
            feats.append(None)
            continue
        if st == 1:                       # Point
            x, y = struct.unpack("<dd", rec[4:20])
            feats.append([(x, y)])
        elif st in (3, 5, 13, 15):        # PolyLine / Polygon(Z/M)
            nparts, npts = struct.unpack("<ii", rec[36:44])
            base = 44
            parts = struct.unpack("<%di" % nparts, rec[base:base + 4 * nparts])
            base += 4 * nparts
            pts = struct.unpack("<%dd" % (2 * npts), rec[base:base + 16 * npts])
            coords = [(pts[2 * i], pts[2 * i + 1]) for i in range(npts)]
            rings = []
            for k, p0 in enumerate(parts):
                p1 = parts[k + 1] if k + 1 < nparts else npts
                rings.append(coords[p0:p1])
            feats.append(rings)
        else:
            feats.append(None)
    return stype, feats


def read_dbf(path):
    data = open(path, "rb").read()
    nrec, hlen, rlen = struct.unpack("<IHH", data[4:12])
    fields = []
    off = 32
    while data[off] != 0x0D:
        name = data[off:off + 11].split(b"\x00")[0].decode("gbk", "ignore")
        flen = data[off + 16]
        fields.append((name, flen))
        off += 32
    rows = []
    for r in range(nrec):
        base = hlen + r * rlen
        rec = data[base:base + rlen]
        p = 1
        row = {}
        for name, flen in fields:
            row[name] = rec[p:p + flen].decode("gbk", "ignore").strip()
            p += flen
        rows.append(row)
    return [f[0] for f in fields], rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for p in sys.argv[1:]:
        st, feats = read_shp(p)
        print(f"=== {p}  类型码 {st}  要素 {len(feats)}")
        for i, f in enumerate(feats[:6]):
            if f is None:
                continue
            if st == 1:
                print("   ", i, f)
            else:
                print("   ", i, "环数", len(f), "点数", [len(r) for r in f],
                      "首点", f[0][0])
        if feats and st != 1:
            allp = [p for f in feats if f for r in f for p in r]
            xs = [p[0] for p in allp]; ys = [p[1] for p in allp]
            print(f"    范围 {min(xs):.5f}—{max(xs):.5f} E, {min(ys):.5f}—{max(ys):.5f} N")
