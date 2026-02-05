"""
执行结果日志配置：专门记录多智能体图的每次运行及每步消息。
与 logger.py 的 runtime 日志分离，便于按「每次图运行」为单位查看执行过程。
"""
from pathlib import Path
from loguru import logger
from .root_path import PROJECT_ROOT

# --- 1. 路径配置 ---
# 定义日志文件的存储目录，与普通 runtime 日志共用同一个文件夹
LOG_DIR = PROJECT_ROOT / "log"
# 防御性编程：如果目录不存在，自动创建（parents=True 表示连同父级目录一起创建）
if not LOG_DIR.exists():
    LOG_DIR.mkdir(parents=True)

# 定义该特定日志文件的完整路径
EXECUTION_LOG_PATH = LOG_DIR / "graph_execution.log"

# --- 2. 核心过滤器 (The Gatekeeper) ---
# 这是一个回调函数，Loguru 在决定是否把一条日志写入文件前，会先调用它。
# 参数 record: 包含了日志的所有信息（时间、内容、级别、以及 extra 额外上下文）。
def _execution_only(record):
    # 原理：检查这条日志的上下文字典 (extra) 中，
    # 是否包含 key 为 "execution" 且值为 True 的标记。
    # 只有返回 True，日志才会被写入 graph_execution.log；否则被拦截丢弃。
    return record["extra"].get("execution") is True

# --- 3. 添加日志接收器 (The Sink) ---
# 
# 关于 Loguru 的“Sink”：
# - Sink（下游出口/存储目标）代表日志的输出目的地，可以是文件、终端、网络、函数等。每个 sink 决定日志如何、何时和向哪里输出。
# - logger.add(...) 用于注册 sink，并指定过滤（filter）、格式（format）、轮转、保留等策略。所有日志（无论通过哪个 logger/bind 发出）都会流经 main logger 管理的所有 sink，每条日志被遍历过滤、各自决定是否收录。
#
# 关于 logger 和 logger.bind 的关系：
# - loguru.logger 是全局 Logger 对象，是 sink 注册和日志分发的“中心”，所有 sink 都要通过 logger.add(...) 注册到它上面。这确保日志输出的全局统一管理。
# - logger.bind(...) 不会注册新的 sink，它只是生成一个新的“带上下文标签”的 logger 副本。这种副本每次输出日志时自动附带给定的 extra（如 execution=True），但 sink 依然挂载在原 logger 上。
# - 所有 logger/bind 派生出来的对象，日志最终都由主 logger 的 sink 系统统一接管和分发。sink 仅属于 logger “主干”，所有消息会先流向 logger 再分流到各个 sink。
# 
# 综上：
# - 创建 execution_logger = logger.bind(execution=True) 后，你用 execution_logger.info("...") 发出的日志，都会自动多携带 {"execution": True}。
# - 上面通过 logger.add(...) 注册的带过滤器的 sink 能识别这个标签，只收下 execution=True 的日志，其他 sink 配合相反的过滤条件可以忽略这些日志。
# - 即：sink 控制“输出目的地”和选择/格式化（所有 logger 都要经过这些 sink），而 logger.bind 只是“打一个额外标签”。
# 
# 一句话总结：所有 sink 必须通过主 logger.add(...) 增加、统一管理，而 logger.bind 仅用于动态为日志加额外的上下文标签，实现日志分流与隔离。
logger.add(
    EXECUTION_LOG_PATH,             # 1. 写入目标文件路径
    filter=_execution_only,         # 2. 挂载过滤器：只有通过 _execution_only 检查的日志才能进来
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}\n", # 3. 格式：只保留时间和消息，去掉文件名/行号等干扰信息，保持整洁
    rotation="50 MB",               # 4. 轮转：文件超过 50MB 时自动创建新文件（避免单文件过大）
    retention="7 days",             # 5. 保留：只保留最近 7 天的日志，旧的自动删除
    encoding="utf-8",               # 6. 编码：防止中文乱码
    level="INFO",                   # 7. 级别：只记录 INFO 及以上级别
)

# logger 本身是一个 Loguru logger 对象（不是函数，而是 loguru.logger，具备方法 info/debug/warning 等）。
# logger.bind(...) 会返回一个“新的 logger 对象”（是 logger 的“副本”、不是 in-place 修改），这个新对象会自动携带额外的上下文（extra 参数）。
# 原 logger 仍然可用于普通日志，新 logger（execution_logger）适合专门用于打带 execution=True 的流程日志，二者互不干扰。
execution_logger = logger.bind(execution=True)