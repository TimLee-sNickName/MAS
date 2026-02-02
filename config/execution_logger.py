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
# logger.add 相当于给 Loguru 增加一个“出水口”（Sink）。
# 这里我们专门配置了一个只接收“图执行日志”的出水口。
logger.add(
    EXECUTION_LOG_PATH,             # 1. 写入目标文件路径
    filter=_execution_only,         # 2. 挂载过滤器：只有通过 _execution_only 检查的日志才能进来
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}\n", # 3. 格式：只保留时间和消息，去掉文件名/行号等干扰信息，保持整洁
    rotation="50 MB",               # 4. 轮转：文件超过 50MB 时自动创建新文件（避免单文件过大）
    retention="7 days",             # 5. 保留：只保留最近 7 天的日志，旧的自动删除
    encoding="utf-8",               # 6. 编码：防止中文乱码
    level="INFO",                   # 7. 级别：只记录 INFO 及以上级别
)

# --- 4. 生成专用 Logger 对象 (The Key) ---
# 核心原理：Contextual Logging (上下文日志)
# logger.bind() 会创建一个新的 logger 实例（execution_logger）。
# 这个新实例发出的每一条日志，都会自动携带 {"execution": True} 这个隐形标签 (extra context)。
#
# 工作流总结：
# 1. 你调用 execution_logger.info("开始思考")
# 2. Loguru 自动给这条消息贴上 extra={"execution": True}
# 3. 消息流经所有 Sink
# 4. 到达上面配置的 Sink 时，_execution_only 发现标签为 True -> ✅ 写入 graph_execution.log
# 5. 到达其他普通 Sink (如 runtime.log 的配置) 时，如果那边有反向过滤 -> ❌ 忽略
execution_logger = logger.bind(execution=True)