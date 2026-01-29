from pathlib import Path

# --- 1. 确定路径 ---
# Path(__file__) 获取当前文件 (logger_config.py) 的绝对路径
# .parent 是 config 文件夹
# .parent.parent 就是项目根目录 (MAS)
PROJECT_ROOT = Path(__file__).resolve().parent.parent