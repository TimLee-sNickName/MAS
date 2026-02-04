"""
多智能体编排图：使用 LangGraph 将 Router、Executor、Compressor、Reasoner、Member 串联为 HotpotQA 式检索-推理流程。

图的结构设计（节点与边的流转）：
--------------------------------------------------------------------------------
节点（6 个）：
  recall         - 召回记忆：从长期记忆库中取出与当前问题相关的事实，写入 state.context_str。
  router         - 路由决策：根据问题、证据图谱、预算、已访问路径等，决策下一步动作（keyword_search / get_entity_info / get_neighbors / FINISH_AND_ANSWER），写入 state.action。
  executor       - 工具执行：根据 action 调用工具，得到原始文本 raw_result；若为 FINISH_AND_ANSWER 则直接写 answer 并设 executor_done=True。
  compressor     - 信息提炼：将 raw_result 提炼为 new_entities、new_relations，合并到 state.evidence_graph。
  finish_path    - 收尾推理：若 Executor 已给答案则直接使用，否则调用 Reasoner 基于 evidence_graph 推理出 answer 与 reasoning。
  write_memory   - 写入记忆：将本轮问题、答案、关键证据总结为一条事实 fact，写入 state.written_fact（持久化由调用方负责）。

边的流转：
  - 固定边：START → recall → router。
  - 条件边（router 之后）：若 action 为 FINISH_AND_ANSWER → finish_path；否则 → executor。
  - 条件边（executor 之后）：若 executor_done → finish_path；否则 → compressor。
  - 条件边（compressor 之后）：若 budget <= 0 → finish_path；否则 → router（形成「router → executor → compressor → router」循环）。
  - 固定边：finish_path → write_memory → END。

即：入口为 recall → router，中间可能多轮「router → executor → compressor → router」，出口为 router/executor/compressor 任一指向 finish_path → write_memory → END。

这个脚本的核心思想是模拟人类解决复杂问题的过程：
1.  **回忆 (Recall)**: 首先，回想一下是否有相关的背景知识。
2.  **规划 (Route)**: 然后，根据当前的知识和问题，决定下一步做什么（例如：搜索、查询实体信息）。
3.  **执行 (Execute)**: 执行计划好的动作，获取原始信息。
4.  **提炼 (Compress)**: 将获取的原始、非结构化信息提炼成结构化的知识（实体和关系），并更新到全局知识图谱中。
5.  **循环**: 重复“规划 -> 执行 -> 提炼”的过程，直到信息足够或预算耗尽。
6.  **推理 (Reason)**: 在信息收集完毕后，进行最终的逻辑推理，得出答案。
7.  **记忆 (Write Memory)**: 将本次解决问题的过程和结果存起来，供未来使用。

LangGraph 在这里的作用是定义和编排这个流程，管理状态（如知识图谱、预算、历史记录），并根据状态动态决定下一步的走向。
"""
import init_path
from config import OPENAI_BASE_URL, OPENAI_API_KEY, MODEL, execution_logger
import json
from typing import Literal, TypedDict

import init_path  # noqa: F401
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

# 导入各个智能体组件的核心函数
from src.agent.compressor import compress_messages  # 负责信息提炼
from src.agent.executor import DEFAULT_TOOLS, execute_action  # 负责工具执行
from src.agent.member import recall_memories, write_memory  # 负责记忆的召回与写入
from src.agent.resoner import reason  # 负责最终推理
from src.agent.router import get_next_action  # 负责决策下一步动作

# ---------------------------------------------------------------------------
# 预算与状态定义
# ---------------------------------------------------------------------------

# 定义每个动作的成本，用于预算控制。这可以防止无限循环和资源滥用。
# 比如，一次关键词搜索成本为1.0，查询实体信息成本更高，为3.0。
COSTS = {
    "keyword_search": 1.0,
    "get_entity_info": 3.0,
    "get_neighbors": 0.5,
    "FINISH_AND_ANSWER": 0.0,  # 结束动作不消耗预算
}

# 默认的最大预算，如果用户不指定，则使用此值。
DEFAULT_MAX_BUDGET = 10.0


# 定义整个流程的共享状态（State）。
# TypedDict 用于为状态（state）字典提供详细的类型提示与结构约束：它允许为每个键指定类型，提高代码的静态可读性和 IDE 自动补全能力。
# 这里使用 total=False，意味着所有定义的键都是可选的（非必填）；各个流程节点可以只更新部分字段，无需提供完整 state 结构，有效支持 LangGraph 的增量状态合并机制。
# 在 LangGraph 中，每个节点函数接收这个 state 字典，并返回一个字典来更新它。 LangGraph 会自动将返回的字典合并到主 state 中。
# 这里定义了一个继承了 TypedDict 的类 AgentState，并指定 total=False，表示所有字段都是可选的
class AgentState(TypedDict, total=False):
    """LangGraph 图状态：所有键可选，节点返回部分更新合并进 state。"""
    question: str  # 用户的原始问题
    stored_facts: list[str] | None  # 长期记忆库
    tools: dict | None  # Executor 可用的工具集
    max_budget: float  # 预算上限
    use_memory: bool  # 是否启用记忆功能
    executor_refine: bool  # 是否让 Executor 优化工具参数
    context_str: str  # 当前的上下文信息，通常由 Recall 节点生成
    evidence_graph: dict  # 核心数据结构：知识图谱，存储实体和关系
    visited_pages: list[str]  # 记录已访问的页面/实体，避免重复工作
    budget: float  # 当前剩余预算
    action: dict  # Router 节点决策出的当前动作
    raw_result: str  # Executor 节点执行后得到的原始文本结果
    executor_done: bool  # Executor 是否已完成任务并直接给出答案
    answer: str  # 最终生成的答案
    reasoning: str | None  # 最终答案的推理过程
    # trace: 执行轨迹列表。每一项对应一轮「Router → Executor → Compressor」循环。
    # 每项为一个 dict，由三节点依次补全：Router 写入 action、budget_after；
    # Executor 在同一项上追加 result（done、raw_len、action_used）；Compressor 再追加 new_entities、new_relations。
    # 用于调试、审计以及 _format_step_message 等人读的步骤摘要。

    # 这里没有用框架的自动合并功能，而是手动实现了合并逻辑
    # 如果要用框架的自添加功能，可以这样写： trace: Annotated[list, operator.add]
    # 使用 Annotated[list, operator.add] 告诉 LangGraph：
    # 当收到新值时，不要覆盖，而是执行 list1 + list2
    trace: list
    written_fact: str | None  # 本次任务结束后写入记忆的事实


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _entities_for_router(evidence_graph: dict) -> dict:
    """
    从完整的证据图谱中提取一个简化的实体摘要，供 Router 智能体使用。
    Router 不需要知道图谱的全部细节，只需要知道已经发现了哪些实体及其基本属性，以便做出决策。
    """
    entities = evidence_graph.get("entities") or []
    out = {}
    for e in entities:
        # 处理实体可能是字典或字符串的情况
        if isinstance(e, dict):
            name = e.get("name") or e.get("entity") or ""
            if name:
                # 提取实体的属性，如果没有属性，则至少保留其类型
                attrs = e.get("attributes") or {}
                out[name] = attrs if attrs else {"type": e.get("type", "")}
        else:
            out[str(e)] = {}
    return out


def _merge_evidence(evidence_graph: dict, new_entities: list, new_relations: list) -> dict:
    """
    将 Compressor 节点从原始文本中提炼出的新实体和新关系，合并到主证据图谱中。
    这个函数确保了知识的累积，避免重复添加已知实体。
    """
    # 深拷贝以避免修改原始 state 中的列表
    entities = list(evidence_graph.get("entities") or [])
    relations = list(evidence_graph.get("relations") or [])
    
    # 创建一个集合来快速查找已存在的实体名称，提高效率
    seen_names = {e.get("name") for e in entities if isinstance(e, dict) and e.get("name")}
    
    # 添加新实体，并确保不重复
    for e in new_entities or []:
        if not isinstance(e, dict):
            continue
        name = e.get("name") or e.get("entity")
        if name and name not in seen_names:
            entities.append(e)
            seen_names.add(name)
            
    # 添加新关系
    for r in new_relations or []:
        if isinstance(r, dict) and (r.get("source") or r.get("target")):
            relations.append(r)
            
    return {"entities": entities, "relations": relations}


# ---------------------------------------------------------------------------
# 节点实现（每个节点是流程中的一个智能体或步骤）
# ---------------------------------------------------------------------------

def node_recall(state: AgentState) -> dict:
    """
    【记忆召回节点】
    作用：流程的起点之一。根据问题，从长期记忆库 `stored_facts` 中检索相关信息，
    并将其添加到 `context_str` 中，为后续的 Router 和 Executor 提供背景知识。
    """
    question = state.get("question") or ""
    stored_facts = state.get("stored_facts")
    use_memory = state.get("use_memory", True)
    
    # 构建上下文的初始部分
    parts = [f"问题：{question}"]
    
    # 如果启用了记忆且有记忆库，则进行召回
    if use_memory and stored_facts:
        recalled = recall_memories(question, stored_facts)
        if recalled:
            # 将最相关的5条记忆加入上下文
            parts.append("相关记忆：" + "；".join(recalled[:5]))
            
    # 更新 state 中的 context_str
    return {"context_str": "\n".join(parts)}


def node_router(state: AgentState) -> dict:
    """
    【路由器节点】
    作用：流程的决策核心。它分析当前的问题、已有的知识图谱和剩余预算，
    决定下一步应该执行什么动作（如搜索、查询实体等）。
    """
    question = state.get("question") or ""
    evidence_graph = state.get("evidence_graph") or {"entities": [], "relations": []}
    visited_pages = state.get("visited_pages") or []
    budget = state.get("budget") or state.get("max_budget") or DEFAULT_MAX_BUDGET
    trace = list(state.get("trace") or [])

    # 为 Router 准备它需要的信息：当前已知的实体
    entities = _entities_for_router(evidence_graph)
    
    # 调用 Router 智能体的核心逻辑，获取下一步动作
    action = get_next_action(
        question=question,
        entities=entities,
        remaining_budget=budget,
        visited_pages=visited_pages,
    )
    
    act_name = action.get("action") or ""
    cost = COSTS.get(act_name, 0.0)  # 查找该动作的成本
    budget = budget - cost  # 扣减预算
    if budget < 0:
        budget = 0  # 预算不能为负
        
    # 记录本次决策和预算变化到 trace 中
    # 这里将一轮循环定义为trace中的一条记录，而Compressor、Executor节点只负责更新和替换当前trace的最后一项的部分字段
    trace.append({"action": action, "budget_after": budget})

    # 返回更新后的 state 部分：动作、新预算、更新后的 trace
    return {
        "action": action,
        "budget": budget,
        "trace": trace,
    }


def node_executor(state: AgentState) -> dict:
    """
    【执行器节点】
    作用：负责执行 Router 决策的动作。它调用外部工具（如搜索引擎、API）来获取信息。
    """
    action = state.get("action") or {}
    context_str = state.get("context_str") or ""
    tools = state.get("tools")
    executor_refine = state.get("executor_refine", True)
    trace = list(state.get("trace") or [])

    # 调用 Executor 智能体的核心逻辑来执行动作
    result = execute_action(
        action,
        context=context_str,
        refine=executor_refine,
        tools=tools if tools is not None else DEFAULT_TOOLS,
    )
    
    # 这段代码的作用是更新 trace（执行轨迹），将本轮 Executor 执行阶段的关键信息补充到 trace 的当前 step（即 trace 最后一项）中。
    # 解释如下：
    # - trace 是一个字典列表，每一项都是字典，代表一次 Route → Execute → Compress 的完整决策-执行过程的一轮（step）。
    # 形如：
    # [
    #         {
    #             "action": {
    #                 "action": "keyword_search",
    #                 "query": "Inception"
    #             },
    #             "budget_after": 9,
    #             "result": {
    #                 "done": false,
    #                 "raw_len": 55,
    #                 "action_used": {
    #                     "action": "keyword_search",
    #                     "query": "Inception"
    #                 }
    #             },
    #             "new_entities": 3,
    #             "new_relations": 2
    #         },
    #         ...
    #     ]
    # - 在 Router 节点，每一轮都会往 trace 追加一个字典，内容有 action（决策）和 budget_after（预算变动）。
    # - 此节点（Executor）刚刚执行完动作，需要把动作的执行结果摘要（result）合并补充到 trace 最后一项。
    # - trace[:-1] 表示保留前面所有的步骤（不变）。
    # - dict(trace[-1], result={...}) 表示在 trace 的最后一项基础上扩充新的 key（result），其值为若干关键信息：
    #   - "done": 本轮动作是否已经拿到最终答案/可以结束流程（布尔型）。
    #   - "raw_len": 执行工具获得的原始信息长度（字符串长度，用于度量）。
    #   - "action_used": 实际被执行的 action 内容（可能因为 refine/修正发生变化），方便追踪、审计。
    # - 最终 trace 被更新为“除了最后一项外都原样保留，最后一项为新合并的数据”。
    trace = trace[:-1] + [dict(trace[-1], result={
        "done": result.get("done"),
        "raw_len": len(result.get("raw") or ""),
        "action_used": result.get("action_used"),
    })]

    # 如果 Executor 认为任务已完成并直接给出了答案
    if result.get("done"):
        return {
            "raw_result": "",  # 不需要原始结果了
            "executor_done": True,
            "answer": (result.get("answer") or "").strip(),
            "trace": trace,
        }
    
    # 如果任务未完成，处理原始结果
    raw = result.get("raw") or ""
    action_used = result.get("action_used") or action
    act_name = action_used.get("action") or ""
    visited_pages = list(state.get("visited_pages") or [])
    
    # 记录本次访问的页面或实体，用于避免重复访问
    if act_name == "keyword_search":
        visited_pages.append(action_used.get("query") or "")
    else:
        visited_pages.append(action_used.get("entity_name") or "")

    # 返回更新后的 state 部分：原始结果、未完成标记、更新的访问列表和 trace
    return {
        "raw_result": raw,
        "executor_done": False,
        "visited_pages": visited_pages,
        "trace": trace,
    }


def node_compressor(state: AgentState) -> dict:
    """
    【压缩器/提炼器节点】
    作用：将 Executor 获取的冗长、非结构化的原始结果（raw_result），
    通过 LLM 提炼成结构化的知识（新实体和新关系），并更新到全局证据图谱中。
    """
    question = state.get("question") or ""
    raw = state.get("raw_result") or ""
    evidence_graph = state.get("evidence_graph") or {"entities": [], "relations": []}
    trace = list(state.get("trace") or [])

    # 调用 Compressor 智能体的核心逻辑进行信息提炼
    compressed = compress_messages(question, raw)
    new_entities = compressed.get("new_entities") or []
    new_relations = compressed.get("new_relations") or []
    
    # 将提炼出的新知识合并到主证据图谱中
    evidence_graph = _merge_evidence(evidence_graph, new_entities, new_relations)
    
    # 更新 trace，记录本次提炼出的实体和关系数量
    trace = trace[:-1] + [dict(trace[-1], new_entities=len(new_entities), new_relations=len(new_relations))]

    # 返回更新后的 state 部分：更新后的证据图谱和 trace
    return {
        "evidence_graph": evidence_graph,
        "trace": trace,
    }


def node_finish_path(state: AgentState) -> dict:
    """
    【收尾/推理节点】
    作用：当流程即将结束时（由 Router 决定或预算耗尽），此节点负责生成最终答案。
    如果 Executor 没有直接给出答案，它会调用 Reasoner 智能体，基于完整的证据图谱进行推理。
    """
    question = state.get("question") or ""
    action = state.get("action") or {}
    evidence_graph = state.get("evidence_graph") or {"entities": [], "relations": []}
    answer = (state.get("answer") or "").strip()

    # 场景1: 如果 Executor 已经给出了答案，直接使用
    if not answer:
        # 场景2: 如果 Router 的动作是 "FINISH_AND_ANSWER"，则使用动作中携带的答案
        if action.get("action") == "FINISH_AND_ANSWER":
            answer = (action.get("answer") or "").strip()
        # 场景3: 如果有证据图谱，调用 Reasoner 进行最终推理
        if not answer and (evidence_graph.get("entities") or evidence_graph.get("relations")):
            res = reason(question, evidence_graph)
            answer = (res.get("answer") or "").strip()
            reasoning = res.get("reasoning") or ""
        else:
            # 如果没有证据，则没有推理过程
            reasoning = None
    else:
        # 如果答案已存在（来自Executor），则保留已有的推理过程（如果有的话）
        reasoning = state.get("reasoning")

    # 如果经过所有尝试仍然没有答案，提供一个默认的失败信息
    if not answer:
        answer = "（根据当前证据无法得到确切答案）"
        
    return {"answer": answer, "reasoning": reasoning or ""}


def node_write_memory(state: AgentState) -> dict:
    """
    【记忆写入节点】
    作用：流程的最后一步。将本次问答的精华（问题、答案、关键证据）格式化后存入长期记忆库，以备将来使用。
    """
    question = state.get("question") or ""
    answer = state.get("answer") or ""
    evidence_graph = state.get("evidence_graph") or {}
    use_memory = state.get("use_memory", True)

    written_fact = None
    # 如果启用了记忆功能并且成功得到了答案
    if use_memory and answer:
        # 调用 Member 智能体的写入功能
        written = write_memory(
            question=question,
            answer=answer,
            # 将证据图谱序列化为字符串，并截断以节省空间
            key_evidence_trace=json.dumps(evidence_graph, ensure_ascii=False)[:2000],
        )
        written_fact = written.get("fact") or ""
        
    return {"written_fact": written_fact or ""}


# ---------------------------------------------------------------------------
# 条件边：定义节点之间的流转逻辑
# ---------------------------------------------------------------------------
# 条件边函数接收当前 state，并返回下一个要执行的节点的名称（字符串）。

def route_after_router(state: AgentState) -> Literal["finish_path", "executor"]:
    """
    定义 Router 节点之后的流程走向。
    - 如果 Router 决策的动作是 "FINISH_AND_ANSWER"，则流程走向 "finish_path" 节点。
    - 否则，流程走向 "executor" 节点去执行该动作。
    """
    action = state.get("action") or {}
    if (action.get("action") or "") == "FINISH_AND_ANSWER":
        return "finish_path"
    return "executor"


def route_after_executor(state: AgentState) -> Literal["finish_path", "compressor"]:
    """
    定义 Executor 节点之后的流程走向。
    - 如果 Executor 标记任务已完成 (`executor_done=True`)，则直接走向 "finish_path"。
    - 否则，说明获取了原始信息，需要走向 "compressor" 节点进行提炼。
    """
    if state.get("executor_done"):
        return "finish_path"
    return "compressor"


def route_after_compressor(state: AgentState) -> Literal["finish_path", "router"]:
    """
    定义 Compressor 节点之后的流程走向。这是形成循环的关键。
    - 如果预算已耗尽 (`budget <= 0`)，则强制走向 "finish_path" 结束流程。
    - 否则，回到 "router" 节点，开始新一轮的“规划-执行-提炼”循环。
    """
    if (state.get("budget") or 0) <= 0:
        return "finish_path"
    return "router"


# ---------------------------------------------------------------------------
# 构建图并编译
# ---------------------------------------------------------------------------

def build_graph() -> CompiledStateGraph[AgentState, AgentState, dict, dict]:
    """
    构建并编译 LangGraph。
    1. 初始化一个 StateGraph，并指定状态类型 AgentState。
    2. 添加所有节点（node）。
    3. 添加边（edge），包括普通边和条件边。
    4. 编译图，使其可以被调用。
    """
    graph = StateGraph(AgentState)

    # 1. 注册所有节点
    graph.add_node("recall", node_recall)
    graph.add_node("router", node_router)
    graph.add_node("executor", node_executor)
    graph.add_node("compressor", node_compressor)
    graph.add_node("finish_path", node_finish_path)
    graph.add_node("write_memory", node_write_memory)

    # 2. 定义流程的边（拓扑结构）
    # 固定边：流程的开始和固定路径
    graph.add_edge(START, "recall")  # 从 START 节点开始，首先进入 recall
    graph.add_edge("recall", "router")  # recall 之后，进入 router

    # 条件边：根据 state 动态决定下一步
    # 从 router 出发，根据动作决定去 finish_path 还是 executor
    graph.add_conditional_edges("router", route_after_router, {"finish_path": "finish_path", "executor": "executor"})

    # 从 executor 出发，根据是否完成决定去 finish_path 还是 compressor
    graph.add_conditional_edges("executor", route_after_executor, {"finish_path": "finish_path", "compressor": "compressor"})

    # 从 compressor 出发，根据预算决定去 finish_path 还是回到 router（形成循环）
    graph.add_conditional_edges("compressor", route_after_compressor, {"finish_path": "finish_path", "router": "router"})

    # 流程的收尾部分
    graph.add_edge("finish_path", "write_memory")  # finish_path 之后，进入 write_memory
    graph.add_edge("write_memory", END)  # write_memory 之后，流程结束

    # 3. 编译图，返回一个可执行的对象
    return graph.compile()


# 使用单例模式缓存编译后的图，避免重复构建，提高性能
_compiled_graph: CompiledStateGraph[AgentState, AgentState, dict, dict] | None = None

def get_graph() -> CompiledStateGraph[AgentState, AgentState, dict, dict]:
    """获取已编译的图实例（懒加载）。"""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run(
    question: str,
    stored_facts: list[str] | None = None,
    tools: dict | None = None,
    max_budget: float = DEFAULT_MAX_BUDGET,
    use_memory: bool = True,
    executor_refine: bool = True,
) -> dict:
    """
    多智能体主流程的入口函数。
    它负责初始化状态，获取编译好的图，并执行它。
    通过 stream(stream_mode="updates") 收集每一步的节点名与状态更新，便于查看流转与消息。
    """
    # 构建初始状态字典
    initial: AgentState = {
        "question": question,
        "stored_facts": stored_facts,
        "tools": tools,
        "max_budget": max_budget,
        "use_memory": use_memory,
        "executor_refine": executor_refine,
        "context_str": "",
        "evidence_graph": {"entities": [], "relations": []},
        "visited_pages": [],
        "budget": max_budget,
        "trace": [],
    }

    graph = get_graph()
    # 用 stream(updates) 收集每一步：节点名 + 该步的状态更新
    steps: list[dict] = []
    flow: list[str] = []
    state_so_far: dict = dict(initial)

    for chunk in graph.stream(initial, stream_mode="updates"):
        for node_name, updates in chunk.items():
            flow.append(node_name)
            # 可序列化的更新（避免不可 JSON 序列化的对象）
            updates_serializable = _state_snapshot(updates)
            steps.append({
                "node": node_name,
                "updates": updates_serializable,
                "state_after": _state_snapshot({**state_so_far, **updates}),
            })
            state_so_far = {**state_so_far, **updates}

    final = state_so_far

    # 以每次图为单位写入执行结果日志（每步具体消息）
    _log_run_to_execution_log(
        question=initial.get("question") or "",
        flow=flow,
        steps=steps,
        final=final,
    )

    return {
        "answer": final.get("answer") or "（根据当前证据无法得到确切答案）",
        "reasoning": final.get("reasoning"),
        "evidence_graph": final.get("evidence_graph") or {},
        "trace": final.get("trace") or [],
        "written_fact": final.get("written_fact"),
        "flow": flow,
        "steps": steps,
    }


def _state_snapshot(state: dict) -> dict:
    """
    生成可序列化、便于阅读的状态快照。
    大字段（如 raw_result、长文本）截断，避免 steps 过大。
    """
    out = {}
    truncate_keys = ("raw_result", "context_str", "reasoning")
    max_len = 500
    for k, v in state.items():
        if v is None:
            out[k] = None
        elif isinstance(v, str) and k in truncate_keys and len(v) > max_len:
            out[k] = v[:max_len] + "..."
        elif isinstance(v, (list, dict)):
            try:
                out[k] = v
            except Exception:
                out[k] = str(v)[:max_len] + "..."
        else:
            out[k] = v
    return out


def _log_run_to_execution_log(
    question: str,
    flow: list[str],
    steps: list[dict],
    final: dict,
) -> None:
    """
    以每次图为单位，将本次运行的 question、flow、每步具体消息及最终 answer 写入执行结果日志。
    日志文件由 config.execution_logger 配置（默认 MAS/log/graph_execution.log）。
    """
    execution_logger.info("======== 图执行开始 ========")
    execution_logger.info(f"question: {question}")
    execution_logger.info("flow: " + (" -> ".join(flow) if flow else "（无）"))
    for i, s in enumerate(steps, 1):
        execution_logger.info(f"--- 第 {i} 步 ---\n" + _format_step_message(s))
    execution_logger.info("======== 图执行结束 ========")
    execution_logger.info(f"answer: {final.get('answer') or ''}")
    execution_logger.info(f"最终状态：{json.dumps(final, ensure_ascii=False, indent=2, default=str)}")



def _format_step_message(step: dict, max_preview: int = 200) -> str:
    """
    将单步的 updates 格式化为可读的消息摘要，便于在终端或日志中查看具体内容。
    """
    node = step.get("node") or "?"
    updates = step.get("updates") or {}
    lines = [f"节点: {node}"]
    if node == "recall":
        ctx = updates.get("context_str") or ""
        lines.append(f"  context_str: {ctx[:max_preview]}{'...' if len(ctx) > max_preview else ''}")
    elif node == "router":
        action = updates.get("action") or {}
        budget = updates.get("budget")
        lines.append(f"  action: {action}")
        lines.append(f"  budget_after: {budget}")
    elif node == "executor":
        raw = updates.get("raw_result") or ""
        done = updates.get("executor_done")
        trace = updates.get("trace") or []
        last_trace = trace[-1] if trace else {}
        action_used = last_trace.get("result", {}).get("action_used") or {}
        lines.append(f"  executor_done: {done}")
        lines.append(f"  action_used: {action_used}")
        lines.append(f"  raw_result 预览: {raw[:max_preview]}{'...' if len(raw) > max_preview else ''}")
    elif node == "compressor":
        eg = updates.get("evidence_graph") or {}
        entities = eg.get("entities") or []
        relations = eg.get("relations") or []
        trace = updates.get("trace") or []
        new_e = trace[-1].get("new_entities", 0) if trace else 0
        new_r = trace[-1].get("new_relations", 0) if trace else 0
        lines.append(f"  new_entities: {new_e}, new_relations: {new_r}")
        lines.append(f"  evidence_graph: entities={len(entities)}, relations={len(relations)}")
    elif node == "finish_path":
        answer = updates.get("answer") or ""
        reasoning = updates.get("reasoning") or ""
        lines.append(f"  answer: {answer[:max_preview]}{'...' if len(answer) > max_preview else ''}")
        lines.append(f"  reasoning 预览: {reasoning[:max_preview]}{'...' if len(reasoning) > max_preview else ''}")
    elif node == "write_memory":
        fact = updates.get("written_fact") or ""
        lines.append(f"  written_fact: {fact[:max_preview]}{'...' if len(fact) > max_preview else ''}")
    else:
        for k, v in updates.items():
            if isinstance(v, str) and len(v) > max_preview:
                lines.append(f"  {k}: {v[:max_preview]}...")
            else:
                lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 定义一个测试问题
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    print("--- LangGraph 多智能体流程（占位工具）---")
    
    # 调用 run 函数执行流程
    # 这里 tools=None 意味着 Executor 将使用其内部的默认/占位实现
    out = run(
        question=q,
        stored_facts=None,  # 不使用长期记忆
        tools=None,          # 不提供自定义工具
        max_budget=10.0,     # 设置预算
        use_memory=False,    # 不写入记忆
        executor_refine=False, # 不进行参数优化
    )
    
    # # 打印结果
    # print("answer:", out["answer"])
    # print("trace steps:", len(out["trace"]))
    # print("evidence_graph entities:", len(out["evidence_graph"].get("entities") or []))
    # if out.get("written_fact"):
    #     print("written_fact:", out["written_fact"][:200])
    # # 每一步的流转与具体消息内容
    # if out.get("flow"):
    #     print("\n--- 节点流转 flow ---")
    #     print(" -> ".join(out["flow"]))
    # if out.get("steps"):
    #     print("\n--- 每步详情（具体消息）---")
    #     for i, s in enumerate(out["steps"], 1):
    #         print(f"\n--- 第 {i} 步 ---")
    #         print(_format_step_message(s))