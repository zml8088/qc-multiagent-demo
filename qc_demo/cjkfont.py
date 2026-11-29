# -*- coding: utf-8 -*-
"""中文字体统一配置。

优先使用系统已安装的中文字体（Windows 的微软雅黑 / macOS 的苹方 /
Linux 的 Noto CJK、文泉驿）；如果系统一个中文字体都没有（例如精简
容器），则注册随项目分发的文泉驿微米黑 qc_demo/fonts/wqy-microhei.ttc
（GPL-2.0 + 字体嵌入例外许可，允许随项目自由分发），保证任何设备上
图表里的中文都能正常显示，不会渲染成方框。

用法（所有画 matplotlib 图的脚本统一调用）：

    from qc_demo.cjkfont import setup_cjk_font
    setup_cjk_font()
"""
import os

import matplotlib
from matplotlib import font_manager

_BUNDLED = os.path.join(os.path.dirname(__file__), "fonts", "wqy-microhei.ttc")

# 常见系统自带/易装的中文字体，按优先级排列
_SYSTEM_CJK = [
    "Microsoft YaHei",      # Windows
    "SimHei",               # Windows
    "PingFang SC",          # macOS
    "Hiragino Sans GB",     # macOS
    "Noto Sans CJK SC",     # Linux
    "WenQuanYi Micro Hei",  # Linux
    "WenQuanYi Zen Hei",    # Linux
]


def setup_cjk_font():
    """设置 matplotlib 中文字体，返回最终生效的字体名（失败返回 None）。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _SYSTEM_CJK:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    if os.path.exists(_BUNDLED):
        font_manager.fontManager.addfont(_BUNDLED)
        matplotlib.rcParams["font.family"] = "WenQuanYi Micro Hei"
        matplotlib.rcParams["axes.unicode_minus"] = False
        return "WenQuanYi Micro Hei (bundled)"
    # 系统无任何中文字体且字体文件缺失（不应发生）：交给默认字体
    matplotlib.rcParams["axes.unicode_minus"] = False
    return None
