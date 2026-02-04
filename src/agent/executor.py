"""
工具执行 Agent：解析 Router 的指令，可选地优化参数后调用真实工具，将原始结果回传供 Compressor 使用。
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
EXECUTOR_PROMPT_TEMPLATE = """
你是本系统的【工具执行专家 (Tool Executor)】。
你持有一组用于访问外部知识库（Wikipedia）的真实工具。

你的任务是：
1. **解析指令**：理解 Router 想要调用的工具及其参数。
2. **参数校验与优化**：
   - 检查参数是否符合工具的输入要求。
   - 如果接收到的查询词（query）过于模糊，你可以利用上下文对其进行微调，以保证检索命中率（例如将 "他" 替换为具体人名）。
3. **精准执行**：从你的工具箱中选择正确的工具并调用它。
4. **结果回传**：将工具返回的原始内容（Raw Data）原封不动地返回。

你拥有的工具箱：
- keyword_search(query: str): 用于搜索关键词。
- get_entity_info(entity_name: str): 获取特定实体的详细内容。
- get_neighbors(entity_name: str): 获取实体的关联邻居。
- FINISH_AND_ANSWER(answer: str): 提交最终答案。

当前接收到的指令 (Instruction):
{instruction}

当前上下文（用于参数优化，如问题、已知实体）:
{context}

请只输出一个 JSON 对象，包含优化后的工具调用参数，不要其他说明：
- 若指令为 keyword_search，输出: {{"action": "keyword_search", "query": "优化后的查询词"}}
- 若指令为 get_entity_info，输出: {{"action": "get_entity_info", "entity_name": "优化后的实体名"}}
- 若指令为 get_neighbors，输出: {{"action": "get_neighbors", "entity_name": "优化后的实体名"}}
- 若指令为 FINISH_AND_ANSWER，原样输出: {{"action": "FINISH_AND_ANSWER", "answer": "..."}}
"""

# ---------------------------------------------------------------------------
# Executor Agent（参数优化用 LLM；实际执行用可注入的工具实现）
# ---------------------------------------------------------------------------
executor_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_executor_prompt(instruction: str | dict, context: str = "") -> str:
    """填充执行器 prompt。instruction 可为 Router 返回的 action 字典或 JSON 字符串。"""
    if isinstance(instruction, dict):
        instruction = json.dumps(instruction, ensure_ascii=False, indent=2)
    return EXECUTOR_PROMPT_TEMPLATE.format(
        instruction=instruction,
        context=context or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON。"""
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


# ---------------------------------------------------------------------------
# 默认工具实现（占位，可被真实 Wikipedia/API 替换）
# ---------------------------------------------------------------------------
def _stub_keyword_search(query: str) -> str:
    """占位：关键词检索。可替换为真实 API。"""
    return f"[keyword_search 占位] query={query}\n此处应接入真实检索接口，返回原始文本。"


def _stub_get_entity_info(entity_name: str) -> str:
    """占位：实体详情。可替换为真实 API。"""
    return f"[get_entity_info 占位] entity={entity_name}\n此处应接入真实实体页面接口，返回原始文本。"


def _stub_get_neighbors(entity_name: str) -> str:
    """占位：实体邻居。可替换为真实 API。"""
    return f"[get_neighbors 占位] entity={entity_name}\n此处应接入真实邻居列表接口，返回原始文本。"


# 默认工具映射，上层可通过 execute_action(..., tools=...) 注入真实实现
DEFAULT_TOOLS = {
    "keyword_search": _stub_keyword_search,
    "get_entity_info": _stub_get_entity_info,
    "get_neighbors": _stub_get_neighbors,
}


def refine_action(action: dict, context: str = "") -> dict:
    """
    使用 LLM 对 Router 的指令做参数优化（如将模糊指代改为具体实体名），返回优化后的 action。
    若 context 为空或不需要优化，则原样返回 action。
    """
    if not action or action.get("action") == "FINISH_AND_ANSWER":
        return action
    if not context or not context.strip():
        return action
    prompt = build_executor_prompt(action, context)
    messages = [
        SystemMessage(content="你只输出一个 JSON 对象，不要 markdown 或解释。"),
        HumanMessage(content=prompt),
    ]
    response = executor_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)
    refined = _extract_json(content)
    if refined and isinstance(refined, dict) and refined.get("action") == action.get("action"):
        return refined
    return action


def execute_action(
    action: dict,
    context: str = "",
    *,
    refine: bool = True,
    tools: dict | None = None,
) -> dict:
    """
    执行 Router 给出的动作：可选参数优化后调用对应工具，返回原始结果。

    参数:
        action: Router 返回的下一步动作，如 {"action": "keyword_search", "query": "..."}。
        context: 用于参数优化的上下文（如当前问题、已知实体），refine=True 时有效。
        refine: 是否先用 LLM 优化参数再执行。
        tools: 工具名 -> 可调用对象 的映射；为 None 时使用默认占位实现。

    返回:
        dict:
            - 若 action 为 FINISH_AND_ANSWER: {"done": True, "answer": str, "raw": None}
            - 否则: {"done": False, "raw": str, "action_used": dict}
    """
    if not action or not isinstance(action, dict):
        return {"done": False, "raw": "", "action_used": {}}
    name = action.get("action", "")
    tool_map = tools if tools is not None else DEFAULT_TOOLS

    if name == "FINISH_AND_ANSWER":
        return {
            "done": True,
            "answer": action.get("answer", ""),
            "raw": None,
            "action_used": action,
        }

    # 可选：参数优化
    to_run = refine_action(action, context) if refine else action
    name = to_run.get("action", name)

    # 执行对应工具
    fn = tool_map.get(name)
    if not callable(fn):
        return {
            "done": False,
            "raw": f"[Executor] 未知工具: {name}",
            "action_used": to_run,
        }
    if name == "keyword_search":
        raw = fn(to_run.get("query", ""))
    elif name in ("get_entity_info", "get_neighbors"):
        raw = fn(to_run.get("entity_name", ""))
    else:
        raw = "[Executor] 未实现的工具: " + name

    return {
        "done": False,
        "raw": raw,
        "action_used": to_run,
    }


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 模拟 Router 输出
    action1 = {"action": "keyword_search", "query": "诺兰 2014"}
    action2 = {"action": "FINISH_AND_ANSWER", "answer": "《星际穿越》"}
    ctx = "问题：《盗梦空间》的导演还导演了哪部 2014 年上映的电影？已知实体：导演=克里斯托弗·诺兰。"

    print("--- build_executor_prompt (excerpt) ---")
    print(build_executor_prompt(action1, ctx)[:450], "...")
    print("\n--- execute_action (keyword_search, 占位) ---")
    out1 = execute_action(action1, context=ctx, refine=False)
    print(json.dumps(out1, ensure_ascii=False, indent=2))
    print("\n--- execute_action (FINISH_AND_ANSWER) ---")
    out2 = execute_action(action2)
    print(json.dumps(out2, ensure_ascii=False, indent=2))
