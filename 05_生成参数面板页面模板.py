# -*- coding: utf-8 -*-
"""05_生成参数面板页面模板.py —— 在 模板_三维页面_基础版.html 基础上生成 模板_三维页面_参数面板版.html（加参数影响面板）"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】补齐 sys.path 与输出目录
import io, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

src = io.open("模板_三维页面_基础版.html", encoding="utf-8", newline="").read()
NL = "\r\n" if "\r\n" in src else "\n"
s = src

CSS = """/* ================= 参数影响面板 ================= */
#pmod{position:static;padding:9px 11px;border-radius:9px;
  background:rgba(6,11,20,.82);border:1px solid rgba(150,190,240,.22);
  box-shadow:0 10px 30px rgba(0,0,0,.42);backdrop-filter:blur(8px)}
#pmod .hd{font-size:11px;color:#93a6bf;margin-bottom:6px;letter-spacing:.2px;line-height:1.4}
#pmod .pr{display:grid;grid-template-columns:74px 1fr 44px;align-items:center;gap:6px;margin:3px 0}
#pmod .pr span{font-size:11px;color:#b0c0d6;white-space:nowrap}
#pmod .pr b{font-size:11px;color:#ffd97a;text-align:right;font-variant-numeric:tabular-nums}
#pmod input[type=range]{-webkit-appearance:none;appearance:none;height:3px;border-radius:2px;
  background:linear-gradient(90deg,rgba(63,140,230,.85),rgba(124,196,255,.80));outline:none}
#pmod input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:11px;height:11px;
  border-radius:50%;background:#eaf4ff;border:2px solid #3f8ce6;cursor:pointer}
#pt{width:100%;table-layout:fixed;border-collapse:collapse;margin-top:4px}
#pt td{font-size:11px;padding:1px 2px;color:#c3d2e6;
  border-bottom:1px solid rgba(255,255,255,.07);white-space:normal;overflow-wrap:anywhere}
#pt td:not(:first-child){text-align:right;font-variant-numeric:tabular-nums;color:#e8eef8}
#pt tr.hd2 td{color:#93a6bf;font-size:11px;border-bottom:1px solid rgba(150,190,240,.22)}
#pnote{font-size:11px;color:#93a6bf;line-height:1.5;margin-top:5px}
#preset{width:100%;margin-top:6px;padding:5px 8px;font-size:11.4px;cursor:pointer;
  color:#bccbdf;background:rgba(18,30,50,.55);border:1px solid rgba(140,180,235,.20);
  border-radius:6px}
#preset:hover{border-color:rgba(124,196,255,.55);color:#eaf4ff}

/* 右侧小表：数字不折行（原来 38.6 会被拆成 38. / 6） */
#wx{width:196px}
#rt{table-layout:auto;width:100%}
#rt td{white-space:nowrap;overflow-wrap:normal;font-size:11px;padding:1px 2px}
#rt th{white-space:nowrap;font-size:10.6px}
#rt td:first-child,#rt th:first-child{width:26px}
#rt tr.on td{color:#ffd97a}
/* 压缩两张小表，保证 8 个村庄全部可见 */
#vt td{padding:1px 3px;font-size:11.4px}
#side{padding:8px 10px}
#pmod{padding:8px 10px}
#pmod .pr{margin:2px 0}
/* 关键：右侧列是 flex 容器，子面板默认会被压缩导致文字溢出重叠 */
#rightcol>*{flex-shrink:0}
/* 村庄表列宽：名字不折行、人口与时刻右对齐 */
#vt{table-layout:fixed}
#vt td:first-child{width:14px}
#vt td:nth-child(2){width:52%}
#vt td:nth-child(3){width:24%;text-align:right;white-space:nowrap}
#vt td:nth-child(4){width:24%;text-align:right;white-space:nowrap}
"""

# 1) CSS 追加到最后一个 </style> 之前
k = s.rfind("</style>")
assert k > 0
s = s[:k] + CSS + s[k:]

# 2) 面板 HTML 插到 #side 之前
PANEL = """<div id="pmod">
  <div class="hd">参数影响：式(36) 代理，11 次二维解标定；三维形态取离线 FVM 解</div>
  <div class="pr"><span>床底摩擦 μ</span><input id="s_mu" type="range" min="0.06" max="0.20" step="0.005" value="0.12"><b id="v_mu">0.120</b></div>
  <div class="pr"><span>湍流阻力 ξ</span><input id="s_xi" type="range" min="120" max="1200" step="10" value="300"><b id="v_xi">300</b></div>
  <div class="pr"><span>释放体积 V&#8320;</span><input id="s_v0" type="range" min="15" max="180" step="0.5" value="63.8"><b id="v_v0">63.8</b></div>
  <div class="pr"><span>密度 ρ</span><input id="s_rho" type="range" min="1800" max="2600" step="20" value="2100"><b id="v_rho">2100</b></div>
  <table id="pt"></table>
  <div id="pnote">—</div>
  <button id="preset">恢复基准（μ=0.12 · ξ=300 · V&#8320;=情景值）</button>
</div>
"""
anchor = '<div id="side" class="panel">'
assert anchor in s
s = s.replace(anchor, PANEL + anchor, 1)

# 3) 播放推进按 1/k 缩放
old = "    playPos += dt*3.2;"
assert old in s
s = s.replace(old, "    const _pk0 = (window.PK && window.PK > 0.25 && window.PK < 6) ? window.PK : 1;\n"
                   "    playPos += dt*3.2/_pk0;", 1)

# 4) 时钟按 k 缩放
old = "  clockEl.textContent = 't = ' + t.toFixed(1) + ' min';"
assert old in s
s = s.replace(old, "  const _pk1 = (window.PK && window.PK > 0.25 && window.PK < 6) ? window.PK : 1;\n"
                   "  clockEl.textContent = 't = ' + (t*_pk1).toFixed(1) + ' min';", 1)

# 5) 追加模块脚本
MOD = io.open("06_参数影响面板_前端模块.js", encoding="utf-8").read()
s = s.replace("</body>", "<script>\n" + MOD + "\n</script>\n</body>", 1)

io.open("模板_三维页面_参数面板版.html", "w", encoding="utf-8", newline="").write(s)
print("模板_三维页面_参数面板版.html 生成完成 %.1f KB" % (len(s.encode("utf-8")) / 1024))
