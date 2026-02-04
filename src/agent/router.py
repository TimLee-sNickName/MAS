"""
HotpotQA 路由 Agent：根据当前证据状态与预算，决策下一步检索动作。

工具调用采用自研实现：不依赖模型原生 Function Calling，通过 Prompt 约定 JSON 输出格式，
从模型返回的纯文本中解析出 action 与参数，再映射为统一的动作字典。
"""
import json
import re
# 引入路径初始化模块，通常用于将项目根目录添加到 sys.path，确保能导入 config 等模块
import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# 自研 Function Call：工具 Schema（用于 Prompt 与校验）
# ---------------------------------------------------------------------------
ROUTER_TOOL_SCHEMAS = [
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
    {
        "name": "FINISH_AND_ANSWER",
        "description": "当已有足够信息可回答问题时的收尾动作。成本 0。调用时请传入你的最终答案（若可推断）。",
        "params": [{"name": "answer", "type": "str", "required": False}],
    },
]

ALLOWED_ACTIONS = {s["name"] for s in ROUTER_TOOL_SCHEMAS}


def _format_tools_for_prompt() -> str:
    """
    将工具 Schema 格式化为 Prompt 中的说明文本。
    输出：
        - keyword_search(query): 使用关键词检索。成本 1.0。适合查找专有名词、标题等。
        - get_entity_info(entity_name): 获取实体详细页面信息。成本 3.0。信息最全但较贵，预算紧张时慎用。
        - get_neighbors(entity_name): 获取该实体连接的其他实体列表。成本 0.5。适合多跳推理、桥接两个实体。
        - FINISH_AND_ANSWER(answer): 当已有足够信息可回答问题时的收尾动作。成本 0。调用时请传入你的最终答案（若可推断）。
    """
    lines = []
    # 1. 遍历每一个工具定义
    for s in ROUTER_TOOL_SCHEMAS:
        # 2. 提取参数名：把 [{"name": "query",...}] 变成 "query"
        # 如果有多个参数，会变成 "param1, param2"
        param_str = ", ".join(p["name"] for p in s["params"])
        # 3. 拼凑格式： "- 工具名(参数名): 描述"
        lines.append(f"- {s['name']}({param_str}): {s['description']}")
    # 4. 用换行符把所有行连起来
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System Prompt 模板（占位符由调用方填入）
# ---------------------------------------------------------------------------
# 这是核心的“指令说明书”，告诉大模型它扮演的角色、任务目标以及决策的依据。
# {question}, {entities}, {remaining_budget}, {visited_pages} 是动态填充的上下文。
ROUTER_PROMPT = """
你是多智能体协同任务的专家决策者。
你的目标是利用有限的预算，规划下一步检索动作，以回答问题："{question}"。

当前状态 (Evidence State):
- 已知实体: {entities} (JSON结构)
- 剩余预算: {remaining_budget} / 10.0
- 已探索路径: {visited_pages}

可用工具及成本:
{tools_description}

决策逻辑:
- 如果预算紧张(<3.0)，优先使用 keyword_search 或 get_neighbors。
- 如果缺少连接两个实体的关键桥梁，使用 get_neighbors。
- 不要重复搜索已在 "已探索路径" 中的内容。
- 如果能在当前实体属性中推断出答案，立即调用 FINISH_AND_ANSWER。

输出格式（必须严格遵守）：
请只输出一个 JSON 对象，不要其他说明或 markdown。根据你选择的工具，格式如下之一：
- keyword_search: {{"action": "keyword_search", "query": "你的查询词"}}
- get_entity_info: {{"action": "get_entity_info", "entity_name": "实体名"}}
- get_neighbors: {{"action": "get_neighbors", "entity_name": "实体名"}}
- FINISH_AND_ANSWER: {{"action": "FINISH_AND_ANSWER", "answer": "你的最终答案（可为空）"}}
"""


# ---------------------------------------------------------------------------
# 自研 Function Call：从模型文本中解析 JSON 并校验 action
# ---------------------------------------------------------------------------
def _extract_json_from_response(text: str) -> dict | None:
    """从模型输出中抽取一个 JSON 对象（支持被 markdown 代码块包裹）。"""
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


def _parse_action_from_parsed(parsed: dict) -> dict:
    """将解析出的 JSON 转为统一的动作字典，并校验 action。"""
    action = parsed.get("action") or ""
    if action not in ALLOWED_ACTIONS:
        return {"action": "FINISH_AND_ANSWER", "answer": str(parsed.get("answer", ""))}
    out = {"action": action}
    for s in ROUTER_TOOL_SCHEMAS:
        if s["name"] == action:
            for p in s["params"]:
                key = p["name"]
                if key in parsed:
                    out[key] = parsed[key]
                elif p["required"]:
                    out[key] = ""
            break
    return out


# ---------------------------------------------------------------------------
# 模型调用（不再使用 bind_tools，纯文本调用 + 自研解析）
# ---------------------------------------------------------------------------
llm = ChatOpenAI(model=MODEL, temperature=0)


def build_router_prompt(
    question: str,
    entities: str | dict,
    remaining_budget: float,
    visited_pages: str | list,
) -> str:
    """根据当前状态填充 ROUTER_PROMPT。"""
    if isinstance(entities, dict):
        entities = json.dumps(entities, ensure_ascii=False)
    if isinstance(visited_pages, list):
        visited_pages = ", ".join(visited_pages) if visited_pages else "（无）"
    return ROUTER_PROMPT.format(
        question=question,
        entities=entities,
        remaining_budget=remaining_budget,
        visited_pages=visited_pages,
        tools_description=_format_tools_for_prompt(),
    )


def get_next_action(
    question: str,
    entities: str | dict,
    remaining_budget: float,
    visited_pages: str | list,
) -> dict:
    """
    调用 Router Agent，返回下一步动作的 JSON。
    返回形如: {"action": "keyword_search"|"get_entity_info"|"get_neighbors"|"FINISH_AND_ANSWER", ...}

    工具调用由本模块自研实现：不依赖模型 Function Calling，通过 Prompt 约定 JSON 输出并解析。
    """
    prompt = build_router_prompt(question, entities, remaining_budget, visited_pages)
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="请根据上述状态输出下一步动作（仅输出一个 JSON 对象，不要其他文字）。"),
    ]
    # 纯文本调用，不传 tools
    response = llm.invoke(messages)
    # 从模型响应对象中获取内容（content 字段）；若不存在则设为空字符串
    content = getattr(response, "content", None) or ""
    if isinstance(content, list):
        content = "".join(getattr(block, "text", str(block)) for block in content)
    text = content if isinstance(content, str) else str(content)
    parsed = _extract_json_from_response(text)
    if parsed is not None:
        return _parse_action_from_parsed(parsed)
    # 解析失败时当作最终答案
    # 解析失败时，兜底输出一个 dict，格式为 {"action": "FINISH_AND_ANSWER", "answer": "..."}，其中
    # action 指定为 FINISH_AND_ANSWER，answer 字段填充原始文本（可为空字符串），表示直接返回最终答案。
    return {"action": "FINISH_AND_ANSWER", "answer": text.strip() or ""}


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    entities = {"导演": "克里斯托弗·诺兰", "电影": "盗梦空间"}
    budget = 8.0
    visited = ["盗梦空间", "克里斯托弗·诺兰"]
    prompt = build_router_prompt(q, entities, budget, visited)
    print("--- Formatted prompt (excerpt) ---")
    print(prompt[:500], "...")
    print("\n--- get_next_action ---")
    out = get_next_action(q, entities, budget, visited)
    print(json.dumps(out, ensure_ascii=False, indent=2))
