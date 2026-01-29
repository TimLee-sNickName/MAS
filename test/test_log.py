# 日志模块测试：验证 config 包中的 logger 是否正常工作


import init_path
from config import logger

# 输出一条 INFO 日志（控制台带颜色、时间、位置；同时写入 log/runtime.log）
logger.info(f"测试日志初始化成功")