"""
工具执行 Agent：解析 Router 的指令，可选地优化参数后调用真实工具，将原始结果回传供 Compressor 使用。

整个 Agent 的运行过程：
--------------------------------------------------------------------------------
1. 图（或测试）调用 execute_action(action, context, refine=..., tools=...)，传入 Router 输出的 action 与当前 context。
2. 若 action["action"] == "FINISH_AND_ANSWER"：直接返回 done=True 与 answer，流程结束。
3. 若 refine=True：调用 refine_action(action, context)；refine_action 内部用 build_executor_prompt 拼 prompt、
   executor_llm.invoke、_extract_json 解析，得到优化后的 action（或原 action），作为 action_to_execute。
4. 根据 action_to_execute["action"] 在 tool_map 中查找工具函数；若无或不可调用，返回「未知工具」的 raw，done=False。
5. 根据工具名从 action_to_execute 中取 query（keyword_search）或 entity_name（get_entity_info / get_neighbors），调用工具，
   得到原始文本 raw。
6. 返回 {"done": False, "raw": raw, "action_used": action_to_execute}；图的 Compressor 节点使用 raw 做信息提炼，再写回证据图谱。

本文件中的方法（及作用）：
--------------------------------------------------------------------------------
- build_executor_prompt(instruction, context) -> str
  用 Router 的 action（instruction）和当前上下文（context）填充 EXECUTOR_PROMPT_TEMPLATE，
  得到「refine_action 的 LLM」的完整 prompt 字符串；供 refine_action 内部调用。

- refine_action(action, context) -> dict
  对 Router 下发的 action 做参数优化：若为 FINISH_AND_ANSWER 或 context 为空则直接返回原 action；
  否则用 build_executor_prompt 拼 prompt，调用 executor_llm，用 _extract_json 解析响应，得到优化后的 action；
  若解析成功则返回 refined，否则返回原 action。

- _extract_json(text) -> dict | None
  参数 text 是 executor_llm 的 response.content，即「参数优化」这一步 LLM 返回的整段原始文本（可能含说明、markdown 包裹等）。
  从参数优化的结果中，解析 JSON 对象，包含 action 及对应参数（如 query、entity_name、answer），供 refine_action 作为优化后的 action 使用；解析失败返回 None。

- execute_action(action, context, *, refine=True, tools=None) -> dict
  主入口：接收 Router 的 action 与可选 context。若 action 为 FINISH_AND_ANSWER，直接返回
  {"done": True, "answer": action["answer"], "raw": None, "action_used": action}，不调用任何工具；
  否则在 refine=True 时先调用 refine_action 得到 action_to_execute，再根据 action_to_execute["action"] 从 tool_map（默认 DEFAULT_TOOLS）
  查找可调用函数，找不到或不可调用则返回 {"done": False, "raw": "[Executor] 未知工具: ...", "action_used": action_to_execute}；
  找到则按工具类型传入 query 或 entity_name 执行，返回 {"done": False, "raw": 工具返回的原始文本, "action_used": action_to_execute}。
  图节点与下游 Compressor 依赖 raw 和 action_used。

- _stub_keyword_search(query), _stub_get_entity_info(entity_name), _stub_get_neighbors(entity_name)
  三个占位工具：分别对应 keyword_search / get_entity_info / get_neighbors，当前仅返回固定占位字符串，
  实际部署时可替换为真实检索/实体页/邻居列表 API。通过 DEFAULT_TOOLS 注入给 execute_action。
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
# 针对executor的提示词模板，用于构建Executor的提示词，先进行参数优化，再执行工具。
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

# 构建Executor的提示词
def build_executor_prompt(instruction: str | dict, context: str = "") -> str:
    """
    参数:
        instruction (str | dict): Router 节点输出的 action 字典或其 JSON 字符串。
        context (str): 当前可用上下文信息（如原始问题、已知实体等）；默认为空字符串。

    返回值:
        str: 填充好的 prompt 字符串，可直接送入 LLM 调用。

    输入示例:
    ----------
    示例1:
        instruction = {"action": "keyword_search", "query": "他的第一部电影"}
        context = "用户问题：克里斯托弗·诺兰导演了哪些电影？已知实体：克里斯托弗·诺兰"
        返回值为经过格式化的多行 prompt

    示例2:
        instruction = '{"action": "get_entity_info", "entity_name": "星际穿越"}'
        context = ""
        则 context 渲染为 "（无）"
    """
    # 确保指令是 JSON 字符串格式，方便模型理解
    if isinstance(instruction, dict):
        instruction = json.dumps(instruction, ensure_ascii=False, indent=2)
    return EXECUTOR_PROMPT_TEMPLATE.format(
        instruction=instruction,
        # python中万物皆有bool值，空字符串为False，非空字符串为True
        # 如果传入的 context 为空字符串，则使用"（无）"作为默认上下文，保证 prompt 填充始终有内容
        context=context or "（无）",
    )

# 用于参数优化的过程中(refine_action方法中)，从 LLM 的输出文本中提取 JSON 结构。（也称“JSON 提取器”）
# 通过正则表达式提取 JSON 结构，兼容 markdown 代码块和直接裸 JSON。
def _extract_json(text: str) -> dict | None:
    """
    从 LLM（如 OpenAI/ChatGPT）的输出文本中提取 JSON 结构。
    
    主要用途：
    --------------------------------------------------------
    - 这个函数主要在参数优化后被调用，从模型的输出文本中提取 JSON 结构。
    - 这里指的是：Executor 调用 LLM（如 ChatGPT）进行参数补全/优化后，LLM 返回的文本内容。通常 LLM 会输出一段包含工具调用参数的 JSON（或 markdown 格式包裹的 JSON），这个返回的内容需要用本函数提取出有效 JSON 结果，作为后续真实工具调用的输入参数。
    - 兼容不同的 LLM 输出风格：可处理 markdown 代码块（```json ...``` 或 ```...```）和直接裸 JSON，以及部分不规范回复（如多余描述语）。
    """

    # 边界检查，确保输入的文本有效，防止报错
    if not text or not isinstance(text, str):
        return None
    text = text.strip()
    # 主要原理说明：
    # 1. 优先提取 LLM 输出中带有 markdown 代码块（```json ... ```或``` ... ```）格式包裹的 JSON。
    #    例如：模型会输出类似
    #       ```json
    #       {
    #         "action": "get_entity_info",
    #         "entity_name": "星际穿越"
    #       }
    #       ```
    #    或者
    #       ```
    #       {...}
    #       ```
    #    这里优先用正则提取代码块内的内容再尝试 json 解析，确保兼容 markdown 包裹情形。
    # 2. 若上述未能匹配/解析，再直接用 { ... } 形式正则，处理裸 json 文本。
    # 3. 最后兜底尝试直接整体 json.loads(text)，兼容极端场景。
    for pattern in (r"```(?:json)?\s*([\s\S]*?)\s*```", r"\{[\s\S]*\}"):
        match = re.search(pattern, text)
        if match:
            raw = match.group(1) if "```" in pattern else match.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    # 兜底：直接整体解码，避免遗漏未被正则捕获的情况
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# 默认工具实现
# ---------------------------------------------------------------------------
# 这些以 _stub_ 开头的函数是“桩代码”（Stub）。
# 在实际生产环境中，这里会替换为 `requests.get("https://en.wikipedia.org/...")` 等真实逻辑。
# 目前它们只返回模拟的文本，用于测试流程是否跑通。

def _stub_keyword_search(query: str) -> str:
    """
    占位：关键词检索。可替换为真实 API。
    输出格式说明:
        - 返回结果为原始检索得到的文本内容，用于后续信息提炼。
        - 当前为占位符，实际部署时应返回诸如百科接口或Doc检索API的返回文本结果。
        - 示例输出格式:
            [keyword_search 占位] query=<输入的检索词>
            <真实检索结果文本>
    """
    return f"[keyword_search 占位] query={query}\n此处应接入真实检索接口，返回原始文本。"


def _stub_get_entity_info(entity_name: str) -> str:
    """占位：实体详情。可替换为真实 API。"""
    return f"[get_entity_info 占位] entity={entity_name}\n此处应接入真实实体页面接口，返回原始文本。"


def _stub_get_neighbors(entity_name: str) -> str:
    """占位：实体邻居。可替换为真实 API。"""
    return f"[get_neighbors 占位] entity={entity_name}\n此处应接入真实邻居列表接口，返回原始文本。"


# 默认工具映射表：将工具名称映射到各自的占位（Stub）实现函数。
# 工具名：工具的实现函数
DEFAULT_TOOLS = {
    "keyword_search": _stub_keyword_search,     # 关键词检索，占位实现
    "get_entity_info": _stub_get_entity_info,   # 查询实体详情，占位实现
    "get_neighbors": _stub_get_neighbors,       # 查询实体邻居，占位实现
}

"""
使用之前构建好的参数优化prompt，调用 LLM 对 Router 的指令做参数优化（如将模糊指代改为具体实体名），返回优化后的 action。
若 context 为空或不需要优化，则原样返回 action。
"""
def refine_action(action: dict, context: str = "") -> dict:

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
    # Python 3.10+ 的“类型标注联合类型”写法：
    # 表示 tools 这个参数可以是 dict 类型，也可以是 None（即允许缺省）；
    # 等价于 Python 3.9 及之前写法：tools: Optional[dict] = None
    tools: dict | None = None,
) -> dict:
    """
    # execute_action 根据 参数优化后的结果，执行对应的工具，并将工具执行的原始结果返回给后续处理节点。是连接决策与实际信息检索/操作的关键执行接口，支持可扩展的工具注入。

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

    # 边界检查：确保 action 存在且为字典类型，以防 Router 输出出错或数据传递异常
    if not action or not isinstance(action, dict):
        return {"done": False, "raw": "", "action_used": {}}
    name = action.get("action", "")
    # 如果没传 tools 参数，就用默认的占位工具。如果传了，就用传入的工具。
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
    action_to_execute = refine_action(action, context) if refine else action
    name = action_to_execute.get("action", name) # 更新可能被修改过的 action 名（通常不应该变）

    # 核心步骤：查找并执行工具
    # 根据动作名称 name，从工具映射表 tool_map 中查找对应的可调用工具函数
    # 根据tool_map的定义，tool_map是一个字典，key是工具名称，value是工具的实现函数
    # DEFAULT_TOOLS = {
    #     "keyword_search": _stub_keyword_search,     # 关键词检索，占位实现
    #     "get_entity_info": _stub_get_entity_info,   # 查询实体详情，占位实现
    #     "get_neighbors": _stub_get_neighbors,       # 查询实体邻居，占位实现
    # }
    tool = tool_map.get(name)
    # 如果找不到该工具，或者 tool 不是可调用对象（即工具没实现/拼写出错），则直接返回错误提示，不进行后续执行逻辑
    # 当 name 不在 tool_map 里 时，get(name) 会返回 None
    if not callable(tool):
        return {
            "done": False,
            "raw": f"[Executor] 未知工具: {name}",  # 返回“未知工具”作为原始输出
            "action_used": action_to_execute,  # 记录尝试执行但未找到工具的 action 信息
        }

    # 根据不同的工具类型，提取对应的参数并调用函数
    # 这里是真正发生网络请求（如访问 Wikipedia）的地方
    if name == "keyword_search":
        # tool是一个可调用对象，调用它并传入参数，返回工具执行的原始结果
        raw = tool(action_to_execute.get("query", ""))
    elif name in ("get_entity_info", "get_neighbors"):
        raw = tool(action_to_execute.get("entity_name", ""))
    else:
        raw = "[Executor] 未实现的工具: " + name

    # 返回执行结果
    # done=False 表示任务还没完，拿着 raw 数据去给 Compressor 压缩吧
    return {
        "done": False,
        "raw": raw, # 工具返回的原始文本（通常很长）
        "action_used": action_to_execute, # 记录实际执行的动作（包含优化后的参数）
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
