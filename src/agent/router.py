"""
HotpotQA 路由 Agent：根据当前证据状态与预算，决策下一步检索动作。
"""
import json
import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# System Prompt 模板（占位符由调用方填入）
# ---------------------------------------------------------------------------
ROUTER_PROMPT = """
你是多智能体协同任务的专家决策者。
你的目标是利用有限的预算，规划下一步检索动作，以回答问题："{question}"。

当前状态 (Evidence State):
- 已知实体: {entities} (JSON结构)
- 剩余预算: {remaining_budget} / 10.0
- 已探索路径: {visited_pages}

可用工具及成本:
1. keyword_search(query): 成本 1.0 (适合查找特定专有名词)
2. get_entity_info(entity_name): 成本 3.0 (阅读实体详细页面，昂贵但信息全)
3. get_neighbors(entity_name): 成本 0.5 (查看该实体连接了哪些其他实体，适合多跳桥接)
4. FINISH_AND_ANSWER: 成本 0 (信息足够时调用)

决策逻辑:
- 如果预算紧张(<3.0)，优先使用 keyword_search 或 get_neighbors。
- 如果缺少连接两个实体的关键桥梁，使用 get_neighbors。
- 不要重复搜索已在 "已探索路径" 中的内容。
- 如果能在当前实体属性中推断出答案，立即调用 FINISH_AND_ANSWER。

请根据当前状态选择并调用一个工具作为下一步动作。
"""


# ---------------------------------------------------------------------------
# 四个动作工具（Router 的决策即「选择并调用其中一个」）
# ---------------------------------------------------------------------------

@tool
def keyword_search(query: str) -> str:
    """使用关键词检索。成本 1.0。适合查找专有名词、标题等。"""
    return json.dumps({"action": "keyword_search", "query": query}, ensure_ascii=False)


@tool
def get_entity_info(entity_name: str) -> str:
    """获取实体详细页面信息。成本 3.0。信息最全但较贵，预算紧张时慎用。"""
    return json.dumps({"action": "get_entity_info", "entity_name": entity_name}, ensure_ascii=False)


@tool
def get_neighbors(entity_name: str) -> str:
    """获取该实体连接的其他实体列表。成本 0.5。适合多跳推理、桥接两个实体。"""
    return json.dumps({"action": "get_neighbors", "entity_name": entity_name}, ensure_ascii=False)


@tool
def FINISH_AND_ANSWER(answer: str = "") -> str:
    """当已有足够信息可回答问题时的收尾动作。成本 0。调用时请传入你的最终答案（若可推断）。"""
    return json.dumps({"action": "FINISH_AND_ANSWER", "answer": answer}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 工具列表与 Agent 创建
# ---------------------------------------------------------------------------
ROUTER_TOOLS = [keyword_search, get_entity_info, get_neighbors, FINISH_AND_ANSWER]

# 使用 bind_tools 直接调用模型，避免 create_agent 的 invoke 传入 dict 导致 Chat Model 报错
llm = ChatOpenAI(model=MODEL, temperature=0)
router_agent = llm.bind_tools(ROUTER_TOOLS)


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

    参数说明：
        question (str): 当前需要回答的问题，通常来自用户 query。
        entities (str | dict): 目前已知的实体信息，可以是实体名字符串或 dict（如 {"导演": "xxx"}），
                              通常由前序信息抽取或多跳过程获得，输入时建议传 dict。
        remaining_budget (float): 当前还剩下的动作预算，来自检索流程的预算控制模块。
        visited_pages (str | list): 已经访问过的实体或页面，用于避免重复检索，由流程中累积追踪获得。
    返回值：
        dict: 代表下一步动作的字典，action 字段指明调用工具，其他字段为该动作参数。
    """
    prompt = build_router_prompt(question, entities, remaining_budget, visited_pages)
    # bind_tools 的 model.invoke 接收 list of BaseMessage，不能传 dict
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="请根据上述状态输出下一步动作（选择并调用一个工具）。"),
    ]
    response = router_agent.invoke(messages)
    # response 为 AIMessage，含 tool_calls 或 content
    if getattr(response, "tool_calls", None):
        tc = response.tool_calls[0]
        name = tc.get("name", "")
        args = tc.get("args") or {}
        return {"action": name, **args}
    content = getattr(response, "content", None) or ""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
    return {"action": "FINISH_AND_ANSWER", "answer": content if isinstance(content, str) else ""}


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
