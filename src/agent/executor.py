"""
工具执行 Agent：解析 Router 的指令，可选地优化参数后调用真实工具，将原始结果回传供 Compressor 使用。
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
# 这个 Prompt 不是用来做“闲聊”的，而是用来做“参数清洗/优化”的。
# 场景举例：Router 可能会发出 {"action": "keyword_search", "query": "他的第一部电影"}
# Executor 需要结合上下文（context），将其优化为 {"action": "keyword_search", "query": "克里斯托弗·诺兰 第一部电影"}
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
# 初始化参数优化专用的大模型。
# temperature=0 确保输出格式稳定（JSON），不产生随机内容。
executor_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_executor_prompt(instruction: str | dict, context: str = "") -> str:
    """填充执行器 prompt。instruction 可为 Router 返回的 action 字典或 JSON 字符串。"""
    # 确保指令是 JSON 字符串格式，方便模型理解
    if isinstance(instruction, dict):
        instruction = json.dumps(instruction, ensure_ascii=False, indent=2)
    return EXECUTOR_PROMPT_TEMPLATE.format(
        instruction=instruction,
        context=context or "（无）",
    )


def _extract_json(text: str) -> dict | None:
    """从模型输出中抽取 JSON。"""
    # 边界检查
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    # 尝试提取被 markdown 代码块包裹的 JSON 或裸 JSON
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        match = re.search(pattern, text)
        if match:
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    # 兜底：直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# 默认工具实现（占位，可被真实 Wikipedia/API 替换）
# ---------------------------------------------------------------------------
# 这些以 _stub_ 开头的函数是“桩代码”（Stub）。
# 在实际生产环境中，这里会替换为 `requests.get("https://en.wikipedia.org/...")` 等真实逻辑。
# 目前它们只返回模拟的文本，用于测试流程是否跑通。

def _stub_keyword_search(query: str) -> str:
    """占位：关键词检索。可替换为真实 API。"""
    return f"[keyword_search 占位] query={query}\n此处应接入真实检索接口，返回原始文本。"


def _stub_get_entity_info(entity_name: str) -> str:
    """占位：实体详情。可替换为真实 API。"""
    return f"[get_entity_info 占位] entity={entity_name}\n此处应接入真实实体页面接口，返回原始文本。"


def _stub_get_neighbors(entity_name: str) -> str:
    """占位：实体邻居。可替换为真实 API。"""
    return f"[get_neighbors 占位] entity={entity_name}\n此处应接入真实邻居列表接口，返回原始文本。"


# 默认工具映射表
# 这种设计允许我们在测试时使用 Stub，而在运行时通过参数注入真实工具（Dependency Injection）。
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
    # 步骤 1: 快速短路检查 (Fast Fail)
    # [输入] action: {"action": "FINISH_AND_ANSWER", ...} 或 context: "" (空字符串)
    # [逻辑] 检查是否为“结束指令”或“无上下文”。这些情况不需要优化。
    # [输出] 直接返回原 action，不消耗 LLM Token。
    # ==============================================================================
    if not action or action.get("action") == "FINISH_AND_ANSWER":
        return action
    if not context or not context.strip():
        return action
    
    # 步骤 2: 构建 Prompt (Prompt Engineering)
    # [输入] 
    #   - action: {"action": "keyword_search", "query": "他 2014 电影"}
    #   - context: "问题：《盗梦空间》导演是谁？已知实体：诺兰..."
    # [逻辑] 将结构化数据填入 EXECUTOR_PROMPT_TEMPLATE 模板。
    # [输出] prompt (str): 
    #   "你是工具执行专家...当前指令: {...}...当前上下文: 问题:..."
    # ==============================================================================
    prompt = build_executor_prompt(action, context)

    # 步骤 3: 调用 LLM (LLM Invocation)
    # [输入] messages: [SystemMessage(...), HumanMessage(content=prompt)]
    # [逻辑] 发送给 ChatOpenAI 模型，等待生成。
    # [输出] response (AIMessage对象): 
    #   content='```json\n{"action": "keyword_search", "query": "诺兰 2014 电影"}\n```'
    messages = [
        SystemMessage(content="你只输出一个 JSON 对象，不要 markdown 或解释。"),
        HumanMessage(content=prompt),
    ]
    response = executor_llm.invoke(messages)
    
    # 步骤 4: 提取文本内容 (Raw Content Extraction)
    # [输入] response: AIMessage 对象 (可能包含 metadata, response_metadata 等复杂结构)
    # [逻辑] 安全地获取 .content 属性，防止 None 报错，并强制转为字符串。
    # [输出] content (str): 
    #   '```json\n{"action": "keyword_search", "query": "诺兰 2014 电影"}\n```'
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)

    # 步骤 5: JSON 清洗与解析 (Parsing)
    # [输入] content (str): 包含 Markdown 标记或废话的字符串
    # [逻辑] 使用正则去除 ```json 包裹，提取纯 JSON 字符串并 loads。
    # [输出] refined (dict): 
    #   {"action": "keyword_search", "query": "诺兰 2014 电影"}
    refined = _extract_json(content)
    
    # 步骤 6: 校验与最终返回 (Validation & Return)
    # [输入] refined (dict), 原始 action (dict)
    # [逻辑] 
    #   1. 检查 refined 是否成功解析。
    #   2. 关键检查：refined["action"] 必须等于 action["action"]。
    #      (防止 LLM 擅自把 "搜索" 改成了 "直接回答"，Executor 无权修改意图，只能修改参数)
    # [输出] 
    #   - 成功: 返回 refined (优化后的字典)
    #   - 失败: 返回 action (原始字典，保底策略)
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
        refine: 是否先用 LLM 优化参数再执行。默认为 True。
        tools: 工具名 -> 可调用对象 的映射；为 None 时使用默认占位实现。支持依赖注入。

    返回:
        dict:
            - 若 action 为 FINISH_AND_ANSWER: {"done": True, "answer": str, "raw": None}
            - 否则: {"done": False, "raw": str, "action_used": dict}
    """
    # 边界检查
    if not action or not isinstance(action, dict):
        return {"done": False, "raw": "", "action_used": {}}
    
    name = action.get("action", "")
    # 如果没传 tools 参数，就用默认的占位工具
    tool_map = tools if tools is not None else DEFAULT_TOOLS

    # 如果是“结束”指令，直接返回 done=True，不调用任何工具
    if name == "FINISH_AND_ANSWER":
        return {
            "done": True, # 标志着整个 Multi-Agent 循环应该结束
            "answer": action.get("answer", ""),
            "raw": None,
            "action_used": action,
        }

    # 可选步骤：参数优化 (Refine)
    # 如果 Router 给了个模糊的指令，这里会尝试修复它
    to_run = refine_action(action, context) if refine else action
    name = to_run.get("action", name) # 更新可能被修改过的 action 名（通常不应该变）

    # 核心步骤：查找并执行工具
    fn = tool_map.get(name)
    if not callable(fn):
        return {
            "done": False,
            "raw": f"[Executor] 未知工具: {name}",
            "action_used": to_run,
        }
    
    # 根据不同的工具类型，提取对应的参数并调用函数
    # 这里是真正发生网络请求（如访问 Wikipedia）的地方
    if name == "keyword_search":
        raw = fn(to_run.get("query", ""))
    elif name in ("get_entity_info", "get_neighbors"):
        raw = fn(to_run.get("entity_name", ""))
    else:
        raw = "[Executor] 未实现的工具: " + name

    # 返回执行结果
    # done=False 表示任务还没完，拿着 raw 数据去给 Compressor 压缩吧
    return {
        "done": False,
        "raw": raw, # 工具返回的原始文本（通常很长）
        "action_used": to_run, # 记录实际执行的动作（包含优化后的参数）
    }


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 模拟 Router 输出的两个动作
    action1 = {"action": "keyword_search", "query": "诺兰 2014"} # 这个 query 有点模糊
    action2 = {"action": "FINISH_AND_ANSWER", "answer": "《星际穿越》"}
    
    # 模拟上下文，帮助 Executor 理解 "2014" 指的是什么
    ctx = "问题：《盗梦空间》的导演还导演了哪部 2014 年上映的电影？已知实体：导演=克里斯托弗·诺兰。"

    print("--- build_executor_prompt (excerpt) ---")
    print(build_executor_prompt(action1, ctx)[:450], "...")
    
    # 测试 1：执行搜索（Refine 应该会生效，把 query 变得更精确）
    print("\n--- execute_action (keyword_search, 占位) ---")
    out1 = execute_action(action1, context=ctx, refine=False) # 这里为了演示没开 refine，实际建议开启
    print(json.dumps(out1, ensure_ascii=False, indent=2))
    
    # 测试 2：执行结束
    print("\n--- execute_action (FINISH_AND_ANSWER) ---")
    out2 = execute_action(action2)
    print(json.dumps(out2, ensure_ascii=False, indent=2))