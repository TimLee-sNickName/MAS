"""
工具实现：keyword_search / get_entity_info / get_neighbors 的具体实现。
Executor 只负责根据 action 查找并调用工具，工具逻辑集中在此模块。

- 默认工具（占位）：DEFAULT_TOOLS、stub 实现。
- 真实检索：keyword_search_in_context，基于 HotpotQA 单条数据的 context。
- 工具工厂：make_tools_for_context(context)，返回绑定 context 的工具集供注入。
- 工具 Schema 与成本：TOOL_SCHEMAS、TOOL_COSTS，供 Router 与图使用，保证与 DEFAULT_TOOLS 一致。
"""
# ---------------------------------------------------------------------------
# 工具 Schema（供 Router Prompt 与校验）与成本（供图预算扣减）
# ---------------------------------------------------------------------------
# 与 DEFAULT_TOOLS 的 key 保持一致；Router 仅在此基础上增加 FINISH_AND_ANSWER。

TOOL_SCHEMAS = [
    {
        "name": "keyword_search",
        "description": "使用关键词检索。成本 1.0。适合查找专有名词、标题等。",
        "params": [{"name": "query", "type": "str", "required": True}],
    },
    {
        "name": "get_entity_info",
        "description": "获取实体详细页面信息。成本 3.0。信息最全但较贵，预算紧张时慎用。",
        "params": [{"name": "entity_name", "type": "str", "required": True}],
    },
    {
        "name": "get_neighbors",
        "description": "获取该实体连接的其他实体列表。成本 0.5。适合多跳推理、桥接两个实体。",
        "params": [{"name": "entity_name", "type": "str", "required": True}],
    },
]

# 这里cost的作用仅仅是用来计算预算的，而不是用来交给模型理解的
TOOL_COSTS = {
    "keyword_search": 1.0,
    "get_entity_info": 3.0,
    "get_neighbors": 0.5,
}


# ---------------------------------------------------------------------------
# 真实检索：基于数据集中 context 字段的关键词检索
# ---------------------------------------------------------------------------
# HotpotQA context 结构：{"title": [文档标题列表], "sentences": [按文档对应的句子列表]}
# 每个文档的 sentences 为 list of list of str（段落 -> 句子），或 list of str（句子）
def keyword_search_in_context(query: str, context: dict) -> str:
    """
    在 HotpotQA 单条数据的 context 中进行关键词检索。
    context 格式：{"title": list[str], "sentences": list}，sentences[i] 对应 title[i] 的文档句子。
    对 query 按空格分词，返回至少包含任一词项的句子及其所属标题，用于后续信息提炼。
    """
    if not context or not query or not query.strip():
        return "[keyword_search] 无有效 context 或 query，未返回结果。"

    titles = context.get("title") or []
    sentences_raw = context.get("sentences") or []
    if not isinstance(titles, list):
        titles = []
    if not isinstance(sentences_raw, list):
        sentences_raw = []

    query_terms = [t.strip().lower() for t in query.strip().split() if t.strip()]
    if not query_terms:
        return "[keyword_search] query 为空，未返回结果。"

    lines: list[str] = []
    lines.append(f"[keyword_search] query={query}")
    lines.append("")

    for title, sents_item in zip(titles, sentences_raw):
        title_str = title if isinstance(title, str) else str(title)
        sents = _flatten_sentences_for_doc(sents_item)
        for sent in sents:
            if not isinstance(sent, str):
                continue
            sent_lower = sent.lower()
            if any(term in sent_lower for term in query_terms):
                lines.append(f"[{title_str}]")
                lines.append(sent)
                lines.append("")

    if len(lines) <= 2:
        lines.append("（未在 context 中命中与 query 相关的句子）")
    return "\n".join(lines).strip()

# 辅助函数，将单文档的 sentences（可能为段落->句子嵌套或平铺句子）展平为句子列表。
def _flatten_sentences_for_doc(sentences_item) -> list[str]:
    """将单文档的 sentences（可能为段落->句子嵌套或平铺句子）展平为句子列表。"""
    out: list[str] = []
    if isinstance(sentences_item, str):
        out.append(sentences_item)
        return out
    if not isinstance(sentences_item, list):
        return out
    for part in sentences_item:
        if isinstance(part, str):
            out.append(part)
        else:
            out.extend(_flatten_sentences_for_doc(part))
    return out


# ---------------------------------------------------------------------------
# 默认工具实现（占位）
# ---------------------------------------------------------------------------

def stub_keyword_search(query: str) -> str:
    """
    占位：关键词检索（未绑定 context 时使用）。绑定 context 后应使用 make_tools_for_context 提供的工具。
    """
    return f"[keyword_search 占位] query={query}\n此处应接入真实检索接口或通过 make_tools_for_context(context) 传入数据集 context。"


def stub_get_entity_info(entity_name: str) -> str:
    """占位：实体详情。可替换为真实 API。"""
    return f"[get_entity_info 占位] entity={entity_name}\n此处应接入真实实体页面接口，返回原始文本。"


def stub_get_neighbors(entity_name: str) -> str:
    """占位：实体邻居。可替换为真实 API。"""
    return f"[get_neighbors 占位] entity={entity_name}\n此处应接入真实邻居列表接口，返回原始文本。"


# 默认工具映射表：工具名 -> 可调用函数。Executor 在 tools=None 时使用此默认集。
DEFAULT_TOOLS = {
    "keyword_search": stub_keyword_search,
    "get_entity_info": stub_get_entity_info,
    "get_neighbors": stub_get_neighbors,
}


def make_tools_for_context(context: dict) -> dict:
    """
    根据数据集中某条数据的 context 字段，构造包含真实关键词检索的工具集。
    用于在图/测试中注入「从该条数据的 context 中检索」的实现；其余工具仍为占位。
    """
    def _keyword_search(query: str) -> str:
        return keyword_search_in_context(query, context)

    return {
        "keyword_search": _keyword_search,
        "get_entity_info": stub_get_entity_info,
        "get_neighbors": stub_get_neighbors,
    }
