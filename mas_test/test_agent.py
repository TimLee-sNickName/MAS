import init_path
import dotenv
import os
from config import PROJECT_ROOT, MODEL

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

# 注意：create_agent 会自己做工具调用循环，不需要 AgentExecutor
agent = create_agent(
    model = ChatOpenAI(model = MODEL),  # 可以传模型实例 <!--citation:2-->
    system_prompt="你是一个严谨的法律助手。",
)

inputs = {"messages": [{"role": "user", "content": "民法典中关于合同的基本原则有哪些？"}]}
state = agent.invoke(inputs)

# 最后一条一般就是最终回答
print(state["messages"][-1].content)