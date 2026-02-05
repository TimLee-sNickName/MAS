"""
评测输出配置：结果与分数文件的输出路径、写入模式、文件名等。
evaluate/src/eval.py 从此模块读取配置，与具体路径和 mode 解耦。
"""
from pathlib import Path

from .root_path import PROJECT_ROOT

# ---------------------------------------------------------------------------
# 输出目录
# ---------------------------------------------------------------------------
# 评测对照表（pairs）输出目录
EVAL_RESULT_DIR: Path = PROJECT_ROOT / "evaluate" / "result"
# 评测分数（scores）输出目录
EVAL_SCORE_DIR: Path = PROJECT_ROOT / "evaluate" / "score"

# ---------------------------------------------------------------------------
# 输出文件命名格式
# ---------------------------------------------------------------------------
# 时间戳格式，用于生成文件名中的日期时间部分，得到形如 20260206_024239
# 输出文件命名：pairs_20260206_024239.json / .csv，scores_20260206_024239.json / .csv
EVAL_FILENAME_TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"

# pairs 文件名 stem（无扩展名），实际文件名为 pairs_{timestamp}.json / .csv
EVAL_PAIRS_FILENAME_PREFIX: str = "pairs"

# scores 文件名前缀，实际文件名为 scores_{timestamp}.json / .csv
EVAL_SCORES_FILENAME_PREFIX: str = "scores"


# ---------------------------------------------------------------------------
# 文件写入模式（统一配置，pairs 与 scores 共用）
# ---------------------------------------------------------------------------
# "new": 每次生成带时间戳的新文件，不覆盖
# "overwrite": 使用指定文件名覆盖已存在的同名文件
EVAL_UPDATE_MODE_NEW: str = "new"
EVAL_UPDATE_MODE_OVERWRITE: str = "overwrite"

# 当前使用的模式，仅此一项，pairs 与 scores 均按此模式写入
EVAL_UPDATE_MODE: str = "overwrite"
