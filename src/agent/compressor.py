"""
共享消息压缩 Agent：将原始检索/对话内容压缩为结构化的证据图谱更新，供 Router 等后续环节使用。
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
# 这是该 Agent 的核心指令。
# 它的作用是定义一个“ETL（抽取、转换、加载）”任务：
# 输入：用户问题 + 搜索引擎搜到的一堆乱七八糟的网页文本。
# 输出：清洗干净的、结构化的实体（Entity）和关系（Relation）数据。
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
# 初始化压缩专用的大模型。
# temperature=0 极度重要，因为我们需要提取事实数据，绝对不能让模型“自由发挥”或“产生幻觉”。
compressor_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_compressor_prompt(question: str, raw_search_results: str) -> str:
    """根据当前问题与原始检索内容填充 COMPRESSOR_PROMPT。"""
    # 简单的字符串格式化，填充模板变量
    # or "（无）" 是为了防止传入 None 或空字符串导致格式化异常
    return COMPRESSOR_PROMPT.format(
        question=question,
        raw_search_results=raw_search_results or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON 块，兼容 ```json ... ``` 或裸 JSON。"""
    # 边界检查
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    
    # 使用正则表达式尝试提取 JSON 代码块
    # 许多 LLM 即使被要求只输出 JSON，也会习惯性地加上 Markdown 代码块标记
    # 这里的正则兼容 ```json {...} ``` 和 ``` {...} ``` 两种格式
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        match = re.search(pattern, text)
        if match:
            # 提取被包裹的核心内容
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue # 如果这一种正则匹配到的内容无法解析，尝试下一种
    
    # 兜底逻辑：如果模型非常听话，直接输出了裸 JSON 字符串，直接解析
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
    # 1. 构建完整的提示词
    prompt = build_compressor_prompt(question, raw_search_results)
    
    # 2. 构建消息列表
    # SystemMessage 用于“越狱防御”和格式强校验，再次强调只能输出 JSON
    messages = [
        SystemMessage(content="你只输出合法的 JSON，不要包含其他说明或 markdown 标题。"),
        HumanMessage(content=prompt),
    ]
    
    # 3. 调用模型
    response = compressor_llm.invoke(messages)
    
    # 4. 获取内容并转换为字符串
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
        
    # 5. 解析 JSON
    out = _extract_json(content)
    
    # 6. 校验与格式化返回
    # 如果解析失败，返回一个安全的空字典，防止下游代码（如 Reasoner）因为 KeyError 而崩溃
    if not out or not isinstance(out, dict):
        return {"new_entities": [], "new_relations": []}
        
    # 确保返回的字典一定包含这两个 key，方便下游直接使用 .extend() 等方法
    return {
        "new_entities": out.get("new_entities", []),
        "new_relations": out.get("new_relations", []),
    }


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 模拟输入数据
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    raw = """
    《盗梦空间》由克里斯托弗·诺兰执导，2010 年上映。诺兰在 2014 年执导了《星际穿越》，
    该片由马修·麦康纳主演，讲述人类通过虫洞寻找新家园的故事。
    """
    
    # 打印 Prompt 预览
    print("--- build_compressor_prompt (excerpt) ---")
    print(build_compressor_prompt(q, raw)[:400], "...")
    
    # 执行压缩
    print("\n--- compress_messages ---")
    result = compress_messages(q, raw)
    
    # 打印结果：应该能看到从 raw 文本中提取出的 structured entities 和 relations
    print(json.dumps(result, ensure_ascii=False, indent=2))