"""
项目配置包：项目根路径、日志等。

使用示例:
    from config import PROJECT_ROOT, logger, LOG_DIR, LOG_FILE_PATH
"""

from .root_path_init import PROJECT_ROOT
from .logger_init import LOG_DIR, LOG_FILE_PATH, logger

__all__ = [
    "PROJECT_ROOT",
    "logger",
    "LOG_DIR",
    "LOG_FILE_PATH",
]
