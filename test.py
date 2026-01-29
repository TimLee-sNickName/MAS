# 导入detenv库的load_detenv函数，用于加载环境变量(.env)中的配置
import dotenv
from langchain_openai import ChatOpenAI
import os

dotenv.load_dotenv("./config/API_KEY.env") # 加载当前目录下的.env文件
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")
os.environ['OPENAI_BASE_URL'] = os.getenv("OPENAI_BASE_URL")

# 创建大模型实例
llm = ChatOpenAI(model = "deepseek-chat") # 默认使用gpt-3.5-terbo

# 直接提供问题，并调用llm
response = llm.invoke("什么是大模型？")
print(response)