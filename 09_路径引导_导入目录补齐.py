# -*- coding: utf-8 -*-
"""09_路径引导_导入目录补齐.py —— 把 code/ 下各子目录加入 sys.path

【新增】README 的运行命令是“在项目根执行 py 01_q1/q1_features.py”，但脚本里写的是
`from q2_model import auc`、`import q2_config` 这类跨目录导入：Python 只把“脚本所在目录”
放进 sys.path[0]，因此 01_q1/ 里的脚本找不到 02_q2/q2_model.py，按 README 运行必然
ModuleNotFoundError。各脚本头部加两行引导后即可按 README 的原始命令直接运行。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in ("00_common", "01_q1", "02_q2", "03_q3", "04_q4", "05_viz", "06_paper", "07_results"):
    _p = os.path.join(_HERE, _d)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

# 【修改】README 声称“输出目录脚本会自动创建”，但各脚本实际直接
# df.to_csv("q2_out/...") / fig.savefig("fig_q2/...")，目录不存在即 OSError。
# 这里在导入时统一补齐（相对当前工作目录，与脚本里的相对输出路径一致）。
for _d in ("q2_out", "fig_q2", "fig_q3", "figs_paper", "q4_out", "clean"):
    try:
        os.makedirs(_d, exist_ok=True)
    except OSError:
        pass
