"""
项目配置包：项目根路径、日志等。

使用示例:
    from config import PROJECT_ROOT, logger, LOG_DIR, LOG_FILE_PATH
    from config import execution_logger, EXECUTION_LOG_PATH
"""

from .root_path import PROJECT_ROOT
from .logger import LOG_DIR, LOG_FILE_PATH, logger
from .execution_logger import execution_logger, EXECUTION_LOG_PATH
from .env import MODEL, OPENAI_BASE_URL, OPENAI_API_KEY, NO_PROXY
from .evaluate import EVAL_RESULT_DIR, EVAL_SCORE_DIR, EVAL_UPDATE_MODE, EVAL_UPDATE_MODE_NEW, EVAL_UPDATE_MODE_OVERWRITE, EVAL_FILENAME_TIMESTAMP_FORMAT, EVAL_PAIRS_FILENAME_PREFIX, EVAL_SCORES_FILENAME_PREFIX

import os
# 只针对内网不走代理
os.environ['NO_PROXY'] = NO_PROXY

__all__ = [
    "PROJECT_ROOT",
    "logger",
    "LOG_DIR",
    "LOG_FILE_PATH",
    "execution_logger",
    "EXECUTION_LOG_PATH",
    "MODEL",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "EVAL_RESULT_DIR",
    "EVAL_SCORE_DIR",
    "EVAL_UPDATE_MODE",
    "EVAL_UPDATE_MODE_NEW",
    "EVAL_UPDATE_MODE_OVERWRITE",
    "EVAL_FILENAME_TIMESTAMP_FORMAT",
    "EVAL_PAIRS_FILENAME_PREFIX",
    "EVAL_SCORES_FILENAME_PREFIX",
]
