import init_path
from config import PROJECT_ROOT, MODEL, OPENAI_BASE_URL, OPENAI_API_KEY

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from data import dataset

# 注意：create_agent 会自己做工具调用循环，不需要 AgentExecutor
agent = create_agent(
    model = ChatOpenAI(model = MODEL),  # 可以传模型实例 <!--citation:2-->
    system_prompt="你是一个严谨的法律助手。",
)


example = dataset[0]
question = example['question']
context = example['context']
answer = example['answer']
inputs = {"messages": [
        {
            "role": "system",
            "content": "你是一个善于多跳推理的助手。请根据提供的上下文回答问题。如果上下文中没有答案，请说明。"
        },
        {
            "role": "user",
            "content": f"上下文：\n{context}\n\n问题：{question}"
        }
    ]}
state = agent.invoke(inputs)

# 最后一条一般就是最终回答
angent_answer = state["messages"][-1].content
print(angent_answer)

inputs = {"messages": [
        {
            "role": "user",
            "content": f"正确答案是{answer}, 系统给出的回答是{angent_answer}, 这个回答对还是不对，你只需要回答'✅ 回答正确'或者'❌ 回答错误'"
        }
    ]}
state = agent.invoke(inputs)
print(state["messages"][-1].content)