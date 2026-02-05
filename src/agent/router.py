"""
HotpotQA 路由 Agent：根据当前证据状态与预算，决策下一步检索动作；工具调用采用自研实现，
不依赖模型原生 Function Calling，通过 Prompt 约定 JSON 输出并从模型纯文本中解析出 action 与参数。

工具调用采用自研实现：不依赖模型原生 Function Calling，通过 Prompt 约定 JSON 输出格式，
从模型返回的纯文本中解析出 action 与参数，再映射为统一的动作字典。
整个 Agent 的运行过程：
--------------------------------------------------------------------------------
1. 图（或测试）调用 get_next_action(question, entities, remaining_budget, visited_pages)，传入当前问题、证据图谱中的实体摘要、剩余预算、已访问路径。
2. build_router_prompt 用上述参数和 _format_tools_for_prompt() 填充 ROUTER_PROMPT，得到完整 prompt。
3. 构造 messages，llm.invoke(messages) 得到 response；从 response 取 content 转为字符串 text。
4. parsed = _extract_json_from_response(text)。若 parsed 为 None，返回 {"action": "FINISH_AND_ANSWER", "answer": text.strip() or ""}，流程结束。
5. 否则 return _parse_action_from_parsed(parsed)：校验 action 合法性，按 schema 组装统一 action 字典并返回。
6. 图根据返回的 action["action"] 决定下一节点（如 keyword_search -> executor，FINISH_AND_ANSWER -> finish_path）；Executor 接收该 action 执行工具。

本文件中的方法（及作用）：
--------------------------------------------------------------------------------
- _format_tools_for_prompt() -> str
  将 ROUTER_TOOL_SCHEMAS 格式化为 Prompt 中的工具说明文本（如 "- keyword_search(query): 使用关键词检索。成本 1.0。..."），
  供 build_router_prompt 填入 ROUTER_PROMPT 的 {tools_description} 占位符。

- build_router_prompt(question, entities, remaining_budget, visited_pages) -> str
  用当前问题、已知实体（entities，dict 会转成 JSON 字符串）、剩余预算、已访问路径（visited_pages，list 会转成逗号分隔字符串）
  以及 _format_tools_for_prompt() 得到的工具说明，填充 ROUTER_PROMPT，得到送给 Router LLM 的完整 prompt 字符串；供 get_next_action 内部调用。

- _extract_json_from_response(text) -> dict | None
  从什么内容里做 JSON 匹配：参数 text 是 Router LLM 的 response.content，即 get_next_action 调用 llm.invoke 后得到的整段原始输出。
  匹配的内容是什么：抽出来并解析成 dict 的，是「下一步动作」的 JSON，即包含 action 及对应参数（query、entity_name、answer 等）；
  供 get_next_action 交给 _parse_action_from_parsed 做校验与归一化。解析失败返回 None。

- _parse_action_from_parsed(parsed) -> dict
  接收 _extract_json_from_response 解析出的 parsed（dict）。若 action 不在 ALLOWED_ACTIONS 中，返回
  {"action": "FINISH_AND_ANSWER", "answer": parsed.get("answer", "")}，避免图走无效分支；若 action 合法，
  按 ROUTER_TOOL_SCHEMAS 组装统一结构：只保留 action 及该动作在 schema 中的参数，缺失必填参数补空字符串，多出的键丢弃；
  返回的 dict 作为「下一步动作」交给图/Executor 使用。

- get_next_action(question, entities, remaining_budget, visited_pages) -> dict
  主入口：用 build_router_prompt 拼 prompt，构造 [SystemMessage(prompt), HumanMessage(...)]，调用 llm.invoke 得到 response；
  从 response.content 取文本，用 _extract_json_from_response 抽出一个 JSON。若解析成功则 _parse_action_from_parsed(parsed) 并返回；
  若解析失败则兜底返回 {"action": "FINISH_AND_ANSWER", "answer": text.strip() or ""}。图节点根据返回值决定下一跳（Executor 或 finish_path）。
"""
import json
import re
# 引入路径初始化模块，通常用于将项目根目录添加到 sys.path，确保能导入 config 等模块
import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from src.tools import TOOL_SCHEMAS

# ---------------------------------------------------------------------------
# 自研 Function Call：工具来自 src.tools，Router 仅增加收尾动作 FINISH_AND_ANSWER
# ---------------------------------------------------------------------------
# 收尾动作：非工具，仅用于结束流程并提交答案
FINISH_AND_ANSWER_SCHEMA = {
    "name": "FINISH_AND_ANSWER",
    "description": "当已有足够信息可回答问题时的收尾动作。成本 0。调用时请传入你的最终答案（若可推断）。",
    "params": [{"name": "answer", "type": "str", "required": False}],
}

# Router 使用的完整 Schema = 工具（来自 tools） + 收尾动作
ROUTER_TOOL_SCHEMAS = list(TOOL_SCHEMAS) + [FINISH_AND_ANSWER_SCHEMA]

# 允许 Router 可选择的所有动作名称集合（用于校验 action 合法性）
# 使用集合（set）而不是列表，因为集合中的元素不重复，且查找速度更快
ALLOWED_ACTIONS = {s["name"] for s in ROUTER_TOOL_SCHEMAS}

# 输出格式中参数名的占位文案（用于生成 Prompt 中的示例）
_PARAM_PLACEHOLDERS = {
    "query": "你的查询词",
    "entity_name": "实体名",
    "answer": "你的最终答案（可为空）",
}

# 构造 Router 提示词中的{tools_description}（均来自 ROUTER_TOOL_SCHEMAS）
# 返回值：
# - 多行字符串，每行描述一个工具，具体为：
#   - keyword_search(query): 使用关键词检索。成本 1.0。适合查找专有名词、标题等。
#   - get_entity_info(entity_name): 获取实体详细页面信息。成本 3.0。信息最全但较贵，预算紧张时慎用。
#   - get_neighbors(entity_name): 获取该实体连接的其他实体列表。成本 0.5。适合多跳推理、桥接两个实体。
#   - FINISH_AND_ANSWER(answer): 当已有足够信息可回答问题时的收尾动作。成本 0。调用时请传入你的最终答案（若可推断）。
def _format_tools_description_for_prompt() -> str:
    """将 ROUTER_TOOL_SCHEMAS 格式化为 Prompt 中的工具说明文本。"""
    lines = []  # 用于逐行存放每个工具说明的字符串
    for s in ROUTER_TOOL_SCHEMAS:
        # 取出当前工具 schema 中所有参数的名称，并拼接成用逗号分隔的参数字符串
        param_str = ", ".join(p["name"] for p in s["params"])
        # 格式化为 "- 工具名(参数1, 参数2): 描述" 这样的说明行
        lines.append(f"- {s['name']}({param_str}): {s['description']}")
    # 用换行将所有工具说明拼接成完整的多行字符串，返回用于路由Agent提示词
    return "\n".join(lines)

# 构造 Router 提示词中的{tools_output_format}（均来自 ROUTER_TOOL_SCHEMAS）
# 返回值：
# - 多行字符串，每行描述一个动作的输出格式，形如：
#   - keyword_search: { "action": "...", "query": "..." }
#   - get_entity_info: { "action": "...", "entity_name": "..." }
#   - FINISH_AND_ANSWER: { "action": "...", "answer": "..." }
#   ...
def _format_tools_output_format_section() -> str:
    """
    根据 ROUTER_TOOL_SCHEMAS 生成「输出格式」示例行，与工具定义一致。
    这个函数会遍历 Router 支持的所有动作（包括工具和 FINISH_AND_ANSWER），
    对每个动作拼出标准的 JSON 字段格式示例，用于拼入 prompt，方便引导大模型输出结构化响应。
    """
    lines = []  # 存放每个工具/动作的输出格式字符串
    for s in ROUTER_TOOL_SCHEMAS:
        # 初始化本动作/工具的字段列表，第一个永远是 action
        parts = [f'"action": "{s["name"]}"']
        # 遍历当前工具/动作的参数
        for p in s["params"]:
            # 取参数名的示例占位文案，如"你的查询词"，若无则用 "..." 兜底
            ph = _PARAM_PLACEHOLDERS.get(p["name"], "...")
            # 按 JSON 格式拼参数名及示例
            parts.append(f'"{p["name"]}": "{ph}"')
        # 合成带参数说明的字符串，形如 - keyword_search: { "action": "...", "query": "..." }
        lines.append(f"- {s['name']}: {{ {', '.join(parts)} }}")
    # 多行拼接，作为 prompt 的输出格式部分返回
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
{tools_output_format}
"""


# ---------------------------------------------------------------------------
# 自研 Function Call：从模型文本中解析 JSON 并校验 action
# ---------------------------------------------------------------------------
"""
    这个方法主要在get_next_action方法中被调用，用于从router返回的结果中，抽取JSON结构。
    目标json结构如下：
        {
            "action": "keyword_search"|"get_entity_info"|"get_neighbors"|"FINISH_AND_ANSWER",
            "query": "你的查询词" | "entity_name": "实体名" | "answer": "你的最终答案（可为空）"
        }
    成功时返回一个 dict（可能包含 action、query、entity_name、answer 等），失败或没有合法 JSON 时返回 None；
    返回 None 时，get_next_action 会走兜底逻辑，把整段文本当作最终答案并返回 FINISH_AND_ANSWER。
"""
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
    """
    _extract_json_from_response方法的返回结果是json结构，它只能保证从模型返回的文本中，抽取出一个JSON结构。
    但是它不能保证这个JSON结构是合法的，所以需要这个方法来校验这个JSON结构是否合法，并转换为统一的动作字典。

    - 上游：get_next_action 调用 LLM 得到文本后，由 _extract_json_from_response 抽出一个 JSON 并解析为 parsed（dict）。
    - 本方法：接收 parsed，根据 ROUTER_TOOL_SCHEMAS 做两件事：
      1) 校验 action 是否在允许列表中；若不在（如模型乱写或拼写错误），则视为「无法继续检索」，
         直接转为 FINISH_AND_ANSWER，并把 parsed 里已有的 answer（若有）带出去，避免图继续走无效分支。
      2) 若 action 合法，则按 schema 组装出统一结构：只保留 action 及工具调用所需的参数（如 query、entity_name、answer），
         缺失的必填参数补空字符串，多出的键丢弃。这样下游 Executor 和图的条件边始终拿到结构一致、可预测的 action。
    - 下游：get_next_action 将本方法返回的 dict 作为「下一步动作」交给图/Executor 使用。
    """
    action = parsed.get("action") or ""
    if action not in ALLOWED_ACTIONS:
        return {"action": "FINISH_AND_ANSWER", "answer": str(parsed.get("answer", ""))}
    out = {"action": action}
    for tool in ROUTER_TOOL_SCHEMAS:
        # 查找与当前action名称匹配的工具schema
        if tool["name"] == action:
            # 遍历该tool所需的参数列表
            for param in tool["params"]:
                key = param["name"]
                # 如果输入的parsed字典中有该参数，则添加到输出（out）字典中
                if key in parsed:
                    out[key] = parsed[key]
                # 如果该参数是必需的但在parsed中不存在，则补充为空字符串，保证下游结构完整
                elif param["required"]:
                    out[key] = ""
            # 已找到匹配schema并处理参数后跳出循环
            break
    return out


# ---------------------------------------------------------------------------
# 模型调用（不再使用 bind_tools，纯文本调用 + 自研解析）
# ---------------------------------------------------------------------------
llm = ChatOpenAI(model=MODEL, temperature=0)

# 构建Router提示词
def build_router_prompt(
    question: str,
    entities: str | dict,
    remaining_budget: float,
    visited_pages: str | list,
) -> str:
    """根据当前状态填充 ROUTER_PROMPT；工具说明与输出格式均来自 ROUTER_TOOL_SCHEMAS。"""
    if isinstance(entities, dict):
        entities = json.dumps(entities, ensure_ascii=False)
    if isinstance(visited_pages, list):
        visited_pages = ", ".join(visited_pages) if visited_pages else "（无）"
    return ROUTER_PROMPT.format(
        question=question,
        entities=entities,
        remaining_budget=remaining_budget,
        visited_pages=visited_pages,
        tools_description=_format_tools_description_for_prompt(),
        tools_output_format=_format_tools_output_format_section(),
    )

# 调用Router Agent，返回下一步动作的 JSON。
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
    # text：这是模型大语言输出的原始响应内容，可能是JSON、也可能是非结构化字符串
    # text.strip()：去除模型输出字符串前后的空白字符，获得“干净”的最终答案内容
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
