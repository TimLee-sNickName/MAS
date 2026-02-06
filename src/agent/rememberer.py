"""
记忆管理 Agent：负责多智能体协同中的记忆写入与召回，与 Router、Compressor 配合使用。
本 Agent 无工具调用，仅通过单轮 LLM 调用完成「写入」与「召回」两条分支。

整个 Agent 的运行过程：
--------------------------------------------------------------------------------
Rememberer 有两条独立分支，由图的不同节点调用：

【写入分支】流程结束后由图的 write_memory 节点调用：
1. 图调用 write_memory(question, answer, key_evidence_trace)，传入本轮问题、最终答案、关键证据摘要。
2. build_memory_write_prompt 填充 MEMORY_WRITE_PROMPT，得到 prompt。
3. 构造 messages，rememberer_llm.invoke 得到 response；从 response 取 content，strip 并去引号得到 fact。
4. 返回 {"fact": fact}；图或外部将 fact 持久化到记忆库（如 Redis、向量库）。

【召回分支】流程开始时由图的 recall 节点调用：
1. 图调用 recall_memories(question, stored_facts)，传入当前问题与已存储记忆列表（或从记忆库取出的粗排结果）。
2. 若 stored_facts 为空，直接返回 []，流程结束。
3. build_memory_read_prompt 填充 MEMORY_READ_PROMPT，得到 prompt。
4. 构造 messages，rememberer_llm.invoke 得到 response；从 response 取 content。
5. out = _extract_json(content)；若解析失败或非 dict，返回 []。
6. 返回 list(out.get("relevant_facts", []))；图将该列表拼成 context_str，供后续 Router、Executor 等使用。

本文件中的方法（及作用）：
--------------------------------------------------------------------------------
- build_memory_write_prompt(question, answer, key_evidence_trace) -> str
  用用户问题、最终答案、使用过的关键证据（key_evidence_trace 为 list 时会转成多行字符串）填充 MEMORY_WRITE_PROMPT，
  得到送给「写入」分支 LLM 的完整 prompt 字符串；供 write_memory 内部调用。

- build_memory_read_prompt(question, stored_facts) -> str
  用当前问题、已存储的记忆列表或字符串（stored_facts 为 list 时会转成多行字符串）填充 MEMORY_READ_PROMPT，
  得到送给「召回」分支 LLM 的完整 prompt 字符串；供 recall_memories 内部调用。

- write_memory(question, answer, key_evidence_trace) -> dict
  「写入」分支主入口：用 build_memory_write_prompt 拼 prompt，构造 [SystemMessage(...), HumanMessage(prompt)]，调用 rememberer_llm.invoke；
  从 response 取 content，strip 并去掉首尾引号（若模型用引号包裹整句），返回 {"fact": str}。本函数不负责持久化，图/外部将 fact 写入长期记忆库。

- recall_memories(question, stored_facts) -> list[str]
  「召回」分支主入口：若 stored_facts 为空则直接返回 []；否则用 build_memory_read_prompt 拼 prompt，调用 rememberer_llm.invoke，
  从 response 取 content，用 _extract_json 解析，返回 out.get("relevant_facts", [])。图在流程开始时调用，将返回值作为 context_str 供 Router/Executor 使用。

- _extract_json(text) -> dict | None
  从什么内容里做 JSON 匹配：参数 text 是 rememberer_llm 的 response.content，在 recall_memories 流程中即「召回」这一步 LLM 返回的整段原始输出。
  匹配的内容是什么：抽出来并解析成 dict 的，是召回结果 JSON，形如 {"relevant_facts": ["与问题相关的记忆1", "与问题相关的记忆2"]}；
  供 recall_memories 取 out.get("relevant_facts", []) 作为相关记忆列表返回。解析失败返回 None。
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
# Rememberer Agent（无工具，单轮 LLM 调用）
# ---------------------------------------------------------------------------
# 初始化记忆管理专用的大模型。
# temperature=0 确保输出的稳定性，特别是对于 JSON 格式的输出至关重要。
rememberer_llm = ChatOpenAI(model=MODEL, temperature=0)

# 构建写入记忆的提示词，只需要填充用户问题、最终答案和使用过的关键证据。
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

# 构建召回记忆的提示词，只需要填充用户问题和已存储的事实。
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

# 主要用于recall_memories方法中，从模型生成的回复中抽取 JSON 块，这个json块的内容就是需要召回的记忆。
# 召回时，模型的回复包含以下内容：
# {
#     "relevant_facts": ["与问题相关的记忆1", "与问题相关的记忆2"]
# }
# 其中，relevant_facts是与问题相关的记忆列表。
def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON，兼容 ```json ... ``` 或裸 JSON。"""
    # 边界检查：确保输入有效
    if not text or not isinstance(text, str):
        return None
    text = text.strip()

    # 使用正则表达式尝试提取 JSON 代码块
    # 使用两个正则模式依次尝试提取 JSON 段落：
    # 两个正则表达式分别匹配 markdown 代码块包裹和裸 JSON；
    # 第一个为提取 ```json ... ``` 中内容(其实就是markdown语法中的代码快)（group(1)）
    # 第二个直接全匹配大括号包围结构（group(0)），用于定位 JSON 片段
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        # 这里用的是 Python 的正则表达式（re）语法：
        # re.search 是 Python 的正则表达式库 re 中的一个函数，用于在字符串中搜索第一个匹配的子字符串。
        # 它的参数包括两个：
        # - pattern: 正则表达式模式字符串
        # - text: 要搜索的字符串
        # 返回值是一个 Match 对象，如果匹配成功，则返回一个 Match 对象，否则返回 None。
        # Match 对象包含以下方法：
        # - group(0): 返回整个匹配的字符串
        # - group(1): 返回第一个捕获组的内容，所谓的捕获组，就是正则表达式中的括号()，用于捕获匹配的子字符串。
        # - group(2): 返回第二个捕获组的内容，所谓的捕获组，就是正则表达式中的括号()，用于捕获匹配的子字符串。
        # ... 以此类推
        match = re.search(pattern, text)
        if match:
            # 如果匹配到 markdown 代码块，取代码块内容（group(1)）；否则取整个匹配内容（group(0)）
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue  # 如果解析失败，尝试下一个正则模式

    # 兜底方案：尝试直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

# write_memory：Rememberer Agent 的「写入」分支，将本轮推理总结为一条可复用事实，供后续 RAG/召回使用。
# 工作步骤（与下方代码一一对应）：
# 1. 构建 Prompt：用 question、answer、key_evidence_trace 填充 MEMORY_WRITE_PROMPT，让模型把本轮问答蒸馏成一条事实。
# 2. 构建消息列表：SystemMessage 约束「只输出一条事实句子」，HumanMessage 携带上述 prompt。
# 3. 调用 Rememberer 模型：rememberer_llm.invoke(messages)，得到 response并从response中取出content，这个content就是模型生成的事实陈述。
# 5. 针对content进行后处理：
#   1. strip 去空白，去掉字符串两端的空白字符；
#   2. 若模型用引号包裹整句（如 "事实内容"），去掉首尾引号。
#   3. 返回：{"fact": str}，供图/外部写入长期记忆库；本函数不负责持久化，只负责生成 fact 文本。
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
    response = rememberer_llm.invoke(messages)

    # 4. 获取内容
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)

    # 5. 后处理：清洗输出
    # 期望的 fact 格式应为：
    # 示例：
    # 不被引号包裹：fact = "实体A的出生地是B; 实体B位于国家C。"
    # 被引号包裹：fact = "'实体A的出生地是B; 实体B位于国家C。'"
    # 即一句可独立理解、便于检索的事实性陈述（不宜带编号、解释、markdown）。
    fact = content.strip()
    # 如果fact被一对引号（单引号或双引号）包裹，则去掉两端的引号
    if (fact.startswith('"') and fact.endswith('"')) or (fact.startswith("'") and fact.endswith("'")):
        fact = fact[1:-1]

    # 6. 返回结果
    return {"fact": fact}

# recall_memories：Rememberer Agent 的「召回」分支，从已有记忆中筛选与当前问题相关的条目。
# 工作步骤（与下方代码一一对应）：
# 1. 构建 Prompt：用 question 和 stored_facts 填充 MEMORY_READ_PROMPT，让模型判断哪些记忆与回答当前问题相关。
# 2. 构建消息列表：SystemMessage 约束「只输出合法 JSON」，HumanMessage 携带上述 prompt。
# 3. 调用 Rememberer 模型：rememberer_llm.invoke(messages)，得到 response并从response中取出content，这个content就是模型生成的JSON。
# 4. 针对content进行后处理：
#   1. 抽取 JSON 块：_extract_json(content)，得到 JSON 结构。
#   2. 校验与返回：确保返回的是 dict 且包含 "relevant_facts" 字段，否则返回空列表。
#   3. 返回：list[str]，即与问题相关的记忆子集；解析失败时返回 []。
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
    response = rememberer_llm.invoke(messages)

    # 4. 获取内容
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)

    # 5. 从模型生成的回复中抽取 JSON 块，这个json块的内容就是需要召回的记忆。
    # 召回时，模型的回复包含以下内容：
    # {
    #     "relevant_facts": ["与问题相关的记忆1", "与问题相关的记忆2"]
    # }
    # 其中，relevant_facts是与问题相关的记忆列表。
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
