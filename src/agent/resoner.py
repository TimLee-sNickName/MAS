"""
推理 Agent (Reasoner)：根据结构化证据图谱进行链式推理，给出基于证据的答案，与 Router、Compressor 配合使用。
本 Agent 无工具调用，仅通过单轮 LLM 调用完成「问题 + 证据 → 推理过程 + 最终答案」的产出；禁止使用模型自带知识，要求 CoT 推理。

整个 Agent 的运行过程：
--------------------------------------------------------------------------------
1. 图的 finish_path 节点调用 reason(question, knowledge_graph)，传入当前问题与 state 中的 knowledge_graph（由 Compressor 多轮合并后的结构化证据）。
2. build_reasoner_prompt 用 question 和 knowledge_graph（dict 转 JSON 字符串）填充 REASONER_PROMPT，得到完整 prompt。
3. 构造 messages，reasoner_llm.invoke 得到 response；从 response 取 content 转为字符串。
4. result = _parse_reasoning_and_answer(content)，将模型输出拆成 reasoning 与 answer。
5. 返回 {"reasoning": result["reasoning"], "answer": result["answer"]}；图将该结果写入 state.answer、state.reasoning，作为本轮问答的最终答案与推理过程展示给用户。

本文件中的方法（及作用）：
--------------------------------------------------------------------------------
- build_reasoner_prompt(question, knowledge_graph_json) -> str
  用当前问题（question）与结构化证据图谱（knowledge_graph_json；dict 会转成 JSON 字符串，空时渲染为「（无）」）填充 REASONER_PROMPT，
  得到送给 Reasoner LLM 的完整 prompt 字符串；供 reason 内部调用。

- reason(question, knowledge_graph_json) -> dict
  主入口：用 build_reasoner_prompt 拼 prompt，构造 [SystemMessage(...), HumanMessage(prompt)]，调用 reasoner_llm.invoke；
  从 response 取 content，用 _parse_reasoning_and_answer 解析，返回 {"reasoning": str, "answer": str}。
  图的 finish_path 节点在 Executor 未直接给答案时调用本方法，将返回的 answer、reasoning 写入 state，作为最终输出。

- _parse_reasoning_and_answer(text) -> dict
  从 reasoner_llm 的 response.content（即 reason 调用 reasoner_llm.invoke 后得到的整段原始输出）中，
  尽量分离「推理过程」与「最终答案」：优先按分隔符（如「答案：」「Answer:」等）切分；若无则取最后一行非空文本为 answer、其余为 reasoning；
  无法分割则 reasoning 与 answer 均为整段。返回 {"reasoning": str, "answer": str}，供 reason 返回给图的 finish_path 节点。
"""
import json
import re
# 引入路径初始化模块，确保能导入项目根目录下的 config 等模块
import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# System Prompt 模板
# ---------------------------------------------------------------------------
# 这是一个核心提示词，限制了大模型的行为：
# 1. 必须依赖“结构化证据图谱”（由前面的步骤检索并整理好的数据）。
# 2. 禁止使用模型自带的训练知识（避免幻觉或答非所问）。
# 3. 要求进行 CoT (Chain-of-Thought) 推理，即先写步骤再给答案，提高准确率。
REASONER_PROMPT = """
请根据以下的结构化证据回答问题。
注意：你只能依据提供的证据回答，不要使用你自己的外部知识，不要编造。

问题: "{question}"
结构化证据图谱:
{knowledge_graph_json}

请进行一步步推理 (Chain-of-Thought)，然后给出简短的确切答案。
"""

# ---------------------------------------------------------------------------
# Reasoner Agent（无工具，单轮 LLM 调用）
# ---------------------------------------------------------------------------
# 初始化推理专用的大模型。
# temperature=0 非常重要，因为推理需要严谨和确定性，不需要发散和创意。
reasoner_llm = ChatOpenAI(model=MODEL, temperature=0)

# 构建推理 prompt，只需要填充用户问题和结构化证据图谱。
def build_reasoner_prompt(question: str, knowledge_graph_json: str | dict) -> str:
    """填充推理 prompt。knowledge_graph_json 可为 dict（如 Compressor 产出合并后的图谱）或 JSON 字符串。"""
    # 如果传入的是字典对象（Python Dict），先序列化为 JSON 字符串
    # ensure_ascii=False 保证中文能正常显示，indent=2 让格式更清晰，方便模型阅读
    if isinstance(knowledge_graph_json, dict):
        knowledge_graph_json = json.dumps(knowledge_graph_json, ensure_ascii=False, indent=2)

    # 将问题和证据填入 System Prompt 模板中
    return REASONER_PROMPT.format(
        question=question,
        # 如果证据为空，填入提示符，防止格式化报错
        knowledge_graph_json=knowledge_graph_json or "（无）",
    )

# 核心方法, 用于将模型的回复，尽量分离为「推理过程」与「最终答案」。
def _parse_reasoning_and_answer(text: str) -> dict:
    """
    从模型输出中尽量分离「推理过程」与「最终答案」。
    常见格式：先多行推理，最后一行或「答案：」后为答案。若无法分离则整段作为 reasoning，answer 取最后一句或全文。
    """
    # 边界情况处理：如果模型没吐字或格式不对，返回空
    if not text or not isinstance(text, str):
        return {"reasoning": "", "answer": ""}

    text = text.strip()

    # 策略 1：基于关键词分割
    # 尝试寻找常见的答案分隔符，如果找到，分隔符前的就是推理过程，后面的就是最终答案
    for sep in ("答案：", "答案:", "答案：", "Answer:", "answer:", "最终答案：", "确切答案："):
        if sep in text:
            i = text.find(sep)
            reasoning = text[:i].strip()
            answer = text[i + len(sep) :].strip()
            return {"reasoning": reasoning, "answer": answer}

    # 策略 2：基于行分割（兜底策略）
    # 如果没找到分隔符，通常模型会在推理一大段后，在最后一行给出结论。
    # 所以我们取最后一行非空文本作为答案。
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 2:
        return {"reasoning": text, "answer": lines[-1]}

    # 策略 3：无法分割
    # 如果只有一行，或者极其简短，那么既是推理也是答案
    return {"reasoning": text, "answer": text}


def reason(question: str, knowledge_graph_json: str | dict) -> dict:
    """
    根据结构化证据进行推理并给出答案。

    参数:
        question: 待回答的问题。
        knowledge_graph_json: 结构化证据图谱，可为 dict（如 new_entities + new_relations 合并）
            或已序列化的 JSON 字符串。这是 Reasoner 的“粮草”。

    返回:
        dict: {"reasoning": str, "answer": str}，即推理过程与最终答案；
              若希望仅取答案，使用返回值的 ["answer"] 字段。
    """

    # 1. 准备 Prompt
    prompt = build_reasoner_prompt(question, knowledge_graph_json)

    # 2. 构建消息列表
    # SystemMessage: 再次强调“不要编造”和“格式要求”，起到系统指令的作用
    # HumanMessage: 传入具体的上下文（问题+证据）
    messages = [
        SystemMessage(content="你只能依据给定证据推理，不要编造。先写推理步骤，最后一行给出简短确切答案。"),
        HumanMessage(content=prompt),
    ]

    # 3. 调用模型
    # 这里使用的是 invoke 而不是 bind_tools，因为 Reasoner 不需要调用外部工具，它只负责纯文本推理
    response = reasoner_llm.invoke(messages)

    # 4. 获取内容
    # 兼容性处理：确保 content 是字符串
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)

    # 5. 解析结果
    # 将模型输出的一大段话拆解为“推理过程”和“最终答案”
    return _parse_reasoning_and_answer(content)


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 模拟一个测试问题
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"

    # 模拟前面步骤（Router/Compressor）整理好的结构化证据
    # 注意：这里的数据结构是 Entity-Relation Graph (实体-关系图)
    evidence = {
        "entities": [
            {"name": "克里斯托弗·诺兰", "type": "导演", "attributes": {"代表作": "《盗梦空间》"}},
            {"name": "《星际穿越》", "type": "电影", "attributes": {"导演": "诺兰", "上映年份": "2014"}},
        ],
        "relations": [
            {"source": "克里斯托弗·诺兰", "target": "《盗梦空间》", "relation": "执导"},
            {"source": "克里斯托弗·诺兰", "target": "《星际穿越》", "relation": "执导"},
        ],
    }

    # 打印构建好的 Prompt，检查格式是否正确
    print("--- build_reasoner_prompt (excerpt) ---")
    print(build_reasoner_prompt(q, evidence)[:400], "...")

    # 执行推理
    print("\n--- reason ---")
    result = reason(q, evidence)

    # 打印结果，展示推理过程和最终答案
    print("reasoning:", result["reasoning"][:300] + "..." if len(result["reasoning"]) > 300 else result["reasoning"])
    print("answer:", result["answer"])
