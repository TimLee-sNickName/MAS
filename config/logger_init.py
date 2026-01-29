# config/logger_init.py
from pathlib import Path
from loguru import logger
from .root_path_init import PROJECT_ROOT

# --- 1. 配置日志路径 ---
# 定义日志文件夹路径：MAS/logs
LOG_DIR = PROJECT_ROOT / "log"

# 自动创建 logs 文件夹（如果不存在的话）
# 这一步不是必须的（loguru会自动创建），但显示创建是个好习惯
if not LOG_DIR.exists():
    LOG_DIR.mkdir(parents=True)

# 定义日志文件的绝对路径
LOG_FILE_PATH = LOG_DIR / "runtime.log"


# --- 2. 日志格式（项目内路径：从 MAS/ 开始）---
def _format_log(record):
    """将 file.path 转为相对项目根的路径，形如 MAS/test/test_log.py"""
    path = Path(record["file"].path)
    try:
        rel = path.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = path
    record["extra"]["project_path"] = f"MAS/{rel}"
    return (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        "{extra[project_path]}:{function}:{line} - {message}\n"
    )


# --- 3. 配置 Logger ---
logger.add(
    LOG_FILE_PATH,
    format=_format_log,
    rotation="100 MB",
    retention="10 days",
    encoding="utf-8",
    compression="zip",
    level="INFO"  # 只记录 INFO 及以上级别
)

# --- 3. 可以在这里做个导出（其实直接 import logger 也可以）---
# 为了方便外部调用，其实什么都不用 return，因为 loguru 是单例的
# 只要这个文件被 import 过一次，配置就会生效
print(f"✅ 日志系统已初始化，路径: {LOG_FILE_PATH}")