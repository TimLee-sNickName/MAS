"""
记忆管理 Agent：负责多智能体协同中的记忆写入与召回，与 Router、Compressor 配合使用。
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

# 写入模式：将本轮推理总结为一条可复用的知识
# 这个 Prompt 的目标是将一次具体的问答过程（Question + Answer + Evidence）
# 蒸馏成一条通用的“事实 (Fact)”，以便存入长期记忆库，供未来复用。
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
# 这个 Prompt 的作用是“相关性过滤”。
# 给定当前的新问题和一堆历史记忆，让模型判断哪些记忆对解决当前问题有帮助。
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
# 初始化记忆管理专用的大模型。
# temperature=0 确保输出的稳定性，特别是对于 JSON 格式的输出至关重要。
member_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_memory_write_prompt(
    question: str,
    answer: str,
    key_evidence_trace: str | list,
) -> str:
    """填充写入记忆的 prompt。"""
    # 如果关键证据是列表，将其转换为多行字符串，方便模型阅读
    if isinstance(key_evidence_trace, list):
        key_evidence_trace = "\n".join(str(x) for x in key_evidence_trace)
    
    # 格式化 System Prompt
    return MEMORY_WRITE_PROMPT.format(
        question=question,
        answer=answer,
        # 如果没有证据，提供默认值防止报错
        key_evidence_trace=key_evidence_trace or "（无）",
    )


def build_memory_read_prompt(question: str, stored_facts: str | list) -> str:
    """填充召回记忆的 prompt。"""
    # 如果存储的事实是列表，拼接成多行字符串，并去除空行
    if isinstance(stored_facts, list):
        stored_facts = "\n".join(str(f).strip() for f in stored_facts if f)
    
    # 格式化 System Prompt
    return MEMORY_READ_PROMPT.format(
        question=question,
        stored_facts=stored_facts or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON，兼容 ```json ... ``` 或裸 JSON。"""
    # 边界检查：确保输入有效
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    
    # 使用正则表达式尝试提取 JSON 代码块
    # pattern 1: 匹配被 ```json ... ``` 包裹的内容
    # pattern 2: 匹配最外层的花括号 { ... }
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        match = re.search(pattern, text)
        if match:
            # 如果匹配到 ```，取 group(1) 即代码块内容；否则取 group(0) 即整个匹配内容
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue # 如果解析失败，尝试下一个正则模式
    
    # 兜底方案：尝试直接解析整个文本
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
    # 1. 构建 Prompt
    prompt = build_memory_write_prompt(question, answer, key_evidence_trace)
    
    # 2. 构建消息列表
    # SystemMessage 强制要求输出格式简洁
    messages = [
        SystemMessage(content="你只输出一条事实句子，不要编号、不要 markdown、不要解释。"),
        HumanMessage(content=prompt),
    ]
    
    # 3. 调用模型
    response = member_llm.invoke(messages)
    
    # 4. 获取内容
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
        
    # 5. 后处理：清洗输出
    fact = content.strip()
    # 去掉可能的引号包裹，因为模型有时会很听话地输出 "事实内容"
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
        stored_facts: 已存储的记忆列表，或拼接成多行的字符串。这通常来自 Redis 或向量数据库的粗排结果。

    返回:
        list[str]: 与问题相关的记忆子集；解析失败时返回 []。
    """
    # 如果没有存储的记忆，直接返回空列表，省去调用 LLM 的开销
    if not stored_facts:
        return []
        
    # 1. 构建 Prompt
    prompt = build_memory_read_prompt(question, stored_facts)
    
    # 2. 构建消息列表
    # SystemMessage 强制要求 JSON 格式
    messages = [
        SystemMessage(content="你只输出合法 JSON，不要包含其他说明。"),
        HumanMessage(content=prompt),
    ]
    
    # 3. 调用模型
    response = member_llm.invoke(messages)
    
    # 4. 获取内容
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
        
    # 5. 解析 JSON
    out = _extract_json(content)
    
    # 6. 校验与返回
    if not out or not isinstance(out, dict):
        return []
    # 安全地获取 relevant_facts 字段，确保返回列表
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
        written.get("fact", ""), # 刚才生成的记忆
        "克里斯托弗·诺兰是英国导演。", # 干扰项 1
        "《星际穿越》涉及虫洞与相对论。", # 干扰项 2
    ]
    # 过滤掉空字符串
    stored = [f for f in stored if f]
    
    print("\n--- recall_memories ---")
    recalled = recall_memories(q, stored)
    
    # 打印结果：理应召回与诺兰和 2014 电影相关的条目
    print(json.dumps(recalled, ensure_ascii=False, indent=2))