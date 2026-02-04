"""
记忆管理 Agent：负责多智能体协同中的记忆写入与召回，与 Router、Compressor 配合使用。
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

# 写入模式：将本轮推理总结为一条可复用的知识
MEMORY_WRITE_PROMPT = """
你是一个知识库管理员。用户刚刚完成了一个问题的推理。
问题: "{question}"
最终答案: "{answer}"
使用过的关键证据: {key_evidence_trace}

请将这些信息总结为一条独立的、可复用的事实知识 (Fact)，用于辅助未来的相关提问。
格式例如: "实体A的出生地是B; 实体B位于国家C。"
只输出这一条事实，不要解释或多余内容。
"""

# 读取/召回模式：从已有记忆中筛选与当前问题相关的项
MEMORY_READ_PROMPT = """
你是一个记忆检索助手。当前用户问题: "{question}"

已有记忆条目（每条为一行）:
{stored_facts}

请判断哪些记忆与回答当前问题相关。只输出 JSON，格式如下（不要其他说明）:
{{
    "relevant_facts": ["与问题相关的记忆1", "与问题相关的记忆2"]
}}
若没有相关记忆，输出: {{"relevant_facts": []}}
"""

# ---------------------------------------------------------------------------
# Member Agent（无工具，单轮 LLM 调用）
# ---------------------------------------------------------------------------
member_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_memory_write_prompt(
    question: str,
    answer: str,
    key_evidence_trace: str | list,
) -> str:
    """填充写入记忆的 prompt。"""
    if isinstance(key_evidence_trace, list):
        key_evidence_trace = "\n".join(str(x) for x in key_evidence_trace)
    return MEMORY_WRITE_PROMPT.format(
        question=question,
        answer=answer,
        key_evidence_trace=key_evidence_trace or "（无）",
    )


def build_memory_read_prompt(question: str, stored_facts: str | list) -> str:
    """填充召回记忆的 prompt。"""
    if isinstance(stored_facts, list):
        stored_facts = "\n".join(str(f).strip() for f in stored_facts if f)
    return MEMORY_READ_PROMPT.format(
        question=question,
        stored_facts=stored_facts or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON，兼容 ```json ... ``` 或裸 JSON。"""
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        match = re.search(pattern, text)
        if match:
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def write_memory(
    question: str,
    answer: str,
    key_evidence_trace: str | list,
) -> dict:
    """
    写入记忆：将本轮推理（问题、答案、关键证据）总结为一条可复用事实，供后续 RAG/召回使用。

    参数:
        question: 用户问题。
        answer: 最终答案。
        key_evidence_trace: 使用过的关键证据，可为字符串或字符串列表。

    返回:
        dict: {"fact": str}，即总结出的一条事实；解析失败时 {"fact": ""}。
    """
    prompt = build_memory_write_prompt(question, answer, key_evidence_trace)
    messages = [
        SystemMessage(content="你只输出一条事实句子，不要编号、不要 markdown、不要解释。"),
        HumanMessage(content=prompt),
    ]
    response = member_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
    fact = content.strip()
    # 去掉可能的引号包裹
    if (fact.startswith('"') and fact.endswith('"')) or (fact.startswith("'") and fact.endswith("'")):
        fact = fact[1:-1]
    return {"fact": fact}


def recall_memories(
    question: str,
    stored_facts: str | list[str],
) -> list[str]:
    """
    召回记忆：从已有记忆列表中筛选与当前问题相关的条目。

    参数:
        question: 当前用户问题。
        stored_facts: 已存储的记忆列表，或拼接成多行的字符串。

    返回:
        list[str]: 与问题相关的记忆子集；解析失败时返回 []。
    """
    if not stored_facts:
        return []
    prompt = build_memory_read_prompt(question, stored_facts)
    messages = [
        SystemMessage(content="你只输出合法 JSON，不要包含其他说明。"),
        HumanMessage(content=prompt),
    ]
    response = member_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
    out = _extract_json(content)
    if not out or not isinstance(out, dict):
        return []
    return list(out.get("relevant_facts", []))


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 写入测试
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    answer = "《星际穿越》"
    evidence = ["诺兰执导《盗梦空间》", "诺兰 2014 年执导《星际穿越》"]
    print("--- build_memory_write_prompt (excerpt) ---")
    print(build_memory_write_prompt(q, answer, evidence)[:350], "...")
    print("\n--- write_memory ---")
    written = write_memory(q, answer, evidence)
    print(json.dumps(written, ensure_ascii=False, indent=2))

    # 召回测试（使用刚写入的一条 + 若干示例）
    stored = [
        written.get("fact", ""),
        "克里斯托弗·诺兰是英国导演。",
        "《星际穿越》涉及虫洞与相对论。",
    ]
    stored = [f for f in stored if f]
    print("\n--- recall_memories ---")
    recalled = recall_memories(q, stored)
    print(json.dumps(recalled, ensure_ascii=False, indent=2))
