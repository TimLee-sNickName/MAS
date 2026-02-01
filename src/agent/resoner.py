"""
推理 Agent (Reasoner)：根据结构化证据图谱进行链式推理，给出基于证据的答案，与 Router、Compressor 配合使用。
"""
import json
import re
import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# System Prompt 模板
# ---------------------------------------------------------------------------
REASONER_PROMPT = """
请根据以下的结构化证据回答问题。
注意：你只能依据提供的证据回答，不要使用你自己的外部知识，不要编造。

问题: "{question}"
结构化证据图谱:
{evidence_graph_json}

请进行一步步推理 (Chain-of-Thought)，然后给出简短的确切答案。
"""

# ---------------------------------------------------------------------------
# Reasoner Agent（无工具，单轮 LLM 调用）
# ---------------------------------------------------------------------------
reasoner_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_reasoner_prompt(question: str, evidence_graph_json: str | dict) -> str:
    """填充推理 prompt。evidence_graph_json 可为 dict（如 Compressor 产出合并后的图谱）或 JSON 字符串。"""
    if isinstance(evidence_graph_json, dict):
        evidence_graph_json = json.dumps(evidence_graph_json, ensure_ascii=False, indent=2)
    return REASONER_PROMPT.format(
        question=question,
        evidence_graph_json=evidence_graph_json or "（无）",
    )


def _parse_reasoning_and_answer(text: str) -> dict:
    """
    从模型输出中尽量分离「推理过程」与「最终答案」。
    常见格式：先多行推理，最后一行或「答案：」后为答案。若无法分离则整段作为 reasoning，answer 取最后一句或全文。
    """
    if not text or not isinstance(text, str):
        return {"reasoning": "", "answer": ""}
    text = text.strip()
    # 尝试匹配 "答案：" 或 "Answer:" 后的内容
    for sep in ("答案：", "答案:", "答案：", "Answer:", "answer:", "最终答案：", "确切答案："):
        if sep in text:
            i = text.find(sep)
            reasoning = text[:i].strip()
            answer = text[i + len(sep) :].strip()
            return {"reasoning": reasoning, "answer": answer}
    # 否则整段为推理，取最后一行或最后一句作为 answer 的候选
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 2:
        return {"reasoning": text, "answer": lines[-1]}
    return {"reasoning": text, "answer": text}


def reason(question: str, evidence_graph_json: str | dict) -> dict:
    """
    根据结构化证据进行推理并给出答案。

    参数:
        question: 待回答的问题。
        evidence_graph_json: 结构化证据图谱，可为 dict（如 new_entities + new_relations 合并）
            或已序列化的 JSON 字符串。

    返回:
        dict: {"reasoning": str, "answer": str}，即推理过程与最终答案；
              若希望仅取答案，使用返回值的 ["answer"] 字段。
    """
    prompt = build_reasoner_prompt(question, evidence_graph_json)
    messages = [
        SystemMessage(content="你只能依据给定证据推理，不要编造。先写推理步骤，最后一行给出简短确切答案。"),
        HumanMessage(content=prompt),
    ]
    response = reasoner_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
    return _parse_reasoning_and_answer(content)


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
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
    print("--- build_reasoner_prompt (excerpt) ---")
    print(build_reasoner_prompt(q, evidence)[:400], "...")
    print("\n--- reason ---")
    result = reason(q, evidence)
    print("reasoning:", result["reasoning"][:300] + "..." if len(result["reasoning"]) > 300 else result["reasoning"])
    print("answer:", result["answer"])
