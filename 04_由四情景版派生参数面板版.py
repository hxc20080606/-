# -*- coding: utf-8 -*-
"""04_由四情景版派生参数面板版.py —— 由 02_三维交互页面构建_四情景版.py 生成 03_..._参数面板版.py：改用 tpl_3d38（含参数影响面板）并注入式(36)代理系数

输入：模板_三维页面_参数面板版.html + q4_out/*.npz + q4_out/proxy.json
输出：吉隆三维_推演_参数面板.html
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from importlib import import_module; import_module('09_路径引导_导入目录补齐')  # noqa: F401  【修改】补齐 sys.path 与输出目录
import io, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

v4 = io.open("02_三维交互页面构建_四情景版.py", encoding="utf-8", newline="").read()
s = v4
s = s.replace('"""02_三维交互页面构建_四情景版.py', '"""03_三维交互页面构建_参数面板版.py', 1)
s = s.replace("输出 吉隆三维_推演_四情景.html", "输出 吉隆三维_推演_参数面板.html（含参数影响面板）", 1)
s = s.replace('open("模板_三维页面_基础版.html", encoding="utf-8").read()',
              'open("模板_三维页面_参数面板版.html", encoding="utf-8").read()', 1)
s = s.replace('open("吉隆三维_推演_四情景.html", "w", encoding="utf-8").write(HTML)',
              'open("吉隆三维_推演_参数面板.html", "w", encoding="utf-8").write(HTML)', 1)
s = s.replace('print("saved 吉隆三维_推演_四情景.html %.2f MB" % (os.path.getsize("吉隆三维_推演_四情景.html") / 1e6))',
              'print("saved 吉隆三维_推演_参数面板.html %.2f MB" % (os.path.getsize("吉隆三维_推演_参数面板.html") / 1e6))', 1)

# 注入代理系数
old = 'SEV = json.load(open("q2_out/severity.json", encoding="utf-8"))'
new = ('SEV = json.load(open("q2_out/severity.json", encoding="utf-8"))\n'
       'PROXY = json.load(open("q4_out/proxy.json", encoding="utf-8"))\n'
       'print("代理系数 R2：", PROXY["r2"])')
assert old in s
s = s.replace(old, new, 1)

old2 = '            .replace("__SEV__", json.dumps(SEV, ensure_ascii=False, separators=(",", ":"))))'
new2 = ('            .replace("__SEV__", json.dumps(SEV, ensure_ascii=False, separators=(",", ":")))\n'
        '            .replace("__PROXY__", json.dumps(PROXY, ensure_ascii=False, separators=(",", ":"))))')
assert old2 in s
s = s.replace(old2, new2, 1)

io.open("03_三维交互页面构建_参数面板版.py", "w", encoding="utf-8", newline="").write(s)
print("03_三维交互页面构建_参数面板版.py 生成完成")
