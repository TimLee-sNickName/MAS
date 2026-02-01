"""
共享消息压缩 Agent：将原始检索/对话内容压缩为结构化的证据图谱更新，供 Router 等后续环节使用。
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
COMPRESSOR_PROMPT = """
你是一个信息提取专家。你的任务是将非结构化的文档转化为结构化的证据图谱，并去除噪音。

当前问题: "{question}"
当前检索到的原始文本:
{raw_search_results}

任务:
1. 阅读原始文本，寻找能帮助回答问题的新实体(Entity)或属性(Attribute)。
2. 忽略与问题无关的段落。
3. 如果发现矛盾信息，保留置信度更高的来源。

请输出如下 JSON 格式的图谱更新 (不要包含原始长文本):
{{
    "new_entities": [
        {{"name": "...", "type": "...", "attributes": {{"...": "..."}}}}
    ],
    "new_relations": [
        {{"source": "...", "target": "...", "relation": "..."}}
    ]
}}
"""

# ---------------------------------------------------------------------------
# Compressor Agent（无工具，单轮 LLM 调用输出 JSON）
# ---------------------------------------------------------------------------
compressor_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_compressor_prompt(question: str, raw_search_results: str) -> str:
    """根据当前问题与原始检索内容填充 COMPRESSOR_PROMPT。"""
    return COMPRESSOR_PROMPT.format(
        question=question,
        raw_search_results=raw_search_results or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON 块，兼容 ```json ... ``` 或裸 JSON。"""
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    # 尝试匹配 ```json ... ``` 或 ``` ... ```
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


def compress_messages(question: str, raw_search_results: str) -> dict:
    """
    调用 Compressor Agent，将原始共享消息/检索结果压缩为图谱更新。

    参数:
        question: 当前要回答的问题。
        raw_search_results: 原始检索到的文本或共享消息内容（多段可拼接成一条字符串）。

    返回:
        dict: 至少包含 "new_entities" 与 "new_relations" 的图谱更新；
              若解析失败则返回空结构 {"new_entities": [], "new_relations": []}。
    """
    prompt = build_compressor_prompt(question, raw_search_results)
    messages = [
        SystemMessage(content="你只输出合法的 JSON，不要包含其他说明或 markdown 标题。"),
        HumanMessage(content=prompt),
    ]
    response = compressor_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
    out = _extract_json(content)
    if not out or not isinstance(out, dict):
        return {"new_entities": [], "new_relations": []}
    return {
        "new_entities": out.get("new_entities", []),
        "new_relations": out.get("new_relations", []),
    }


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    raw = """
    《盗梦空间》由克里斯托弗·诺兰执导，2010 年上映。诺兰在 2014 年执导了《星际穿越》，
    该片由马修·麦康纳主演，讲述人类通过虫洞寻找新家园的故事。
    """
    print("--- build_compressor_prompt (excerpt) ---")
    print(build_compressor_prompt(q, raw)[:400], "...")
    print("\n--- compress_messages ---")
    result = compress_messages(q, raw)
    print(json.dumps(result, ensure_ascii=False, indent=2))
