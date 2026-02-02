# config/logger_init.py
from pathlib import Path
from loguru import logger
from .root_path import PROJECT_ROOT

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


# --- 3. 配置 Logger（不记录 execution 标记的执行日志，由 execution_logger 单独写）---
def _not_execution(record):
    """
    核心过滤器：只允许没有 execution 标记的日志进入主 runtime 日志。
    工作原理：
    - 每条日志都可以携带 extra 上下文字典，这里专门查找 "execution" 这个 key。
    - 如果 extra["execution"] is True，说明此日志是“执行过程日志”，应该交由 execution_logger 写入 execution_log，不写入 runtime 日志。
    - 否则（没有 execution 标记，或其值不是 True），允许进入 runtime.log。
    - 这样可以实现日志文件隔离：普通运行日志/runtime 错误日志归一处，智能体执行流程（如 graph 步骤）日志由另一配置专门记录。
    """
    return record["extra"].get("execution") is not True

# logger.add(...) 的作用是为 loguru 日志系统增加一个新的“日志接收器（Sink）”
# 可以把 Sink 理解为“日志去向/出口”，即决定日志被输出到哪里，以及采用什么格式、筛选哪些日志。
# 多次 add 可以同时把不同内容分别输出到不同文件或控制台。
# 每一个 logger.add(...) 都可以：
# - 指定输出目标（如文件路径/控制台/自定义函数等）
# - 指定输出格式（format）
# - 指定过滤规则（filter），根据内容“选进来”哪些日志
# - 指定日志轮转/分片方式（rotation），比如超过多少 MB 自动新建新文件
# - 指定日志旧文件保留期限（retention），例如只保留最近 10 天
# - 指定编码（encoding）、压缩（compression）
# - 指定日志级别（level），如只输出 INFO 及以上
# 日志写入时会逐条经过所有已 add 的 Sink，只有 filter 返回 True 的才会进入相应文件。
# 这样可以灵活地把执行日志和运行日志分流到不同文件。
logger.add(
    LOG_FILE_PATH,              # 输出的目标日志文件路径
    format=_format_log,         # 日志格式化函数，显示项目内相对路径等
    filter=_not_execution,      # 核心过滤器函数：只允许没有 execution 标记的日志进 runtime.log
    rotation="100 MB",          # 日志文件体积超 100MB 自动轮转
    retention="10 days",        # 日志只保留10天，自动清理旧文件
    encoding="utf-8",           # 避免中文乱码
    compression="zip",          # 日志归档时压缩为 zip
    level="INFO"                # 只写入 INFO 及以上级别
)

# --- 3. 可以在这里做个导出（其实直接 import logger 也可以）---
# 为了方便外部调用，其实什么都不用 return，因为 loguru 是单例的
# 只要这个文件被 import 过一次，配置就会生效
print(f"✅ 日志系统已初始化，路径: {LOG_FILE_PATH}")