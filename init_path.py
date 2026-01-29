# ============================
# 路径初始化代码说明：
# 本段代码用于将项目的根目录加入 sys.path。
# 这样所有模块（无论在什么目录下直接运行）都能正确地 import config 包的配置文件，
# 避免因相对路径或工作目录问题导致的 ModuleNotFoundError。
# ============================
import sys
from pathlib import Path

current_file = Path(__file__).resolve()  # 获取当前文件的绝对路径
project_root = current_file.parent       # 假定本文件位于项目根目录下（或 config/test 目录中）
sys.path.insert(0, str(project_root))    # 将项目根目录插入到 sys.path 的第一个位置