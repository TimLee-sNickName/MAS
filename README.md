# MAS

MAS 是一个基于 Python 的多智能体系统（Multi‑Agent System）示例工程，使用 **LangGraph** 将多个 Agent（Router / Executor / Compressor / Reasoner / Member）编排成面向 **HotpotQA 风格多跳问答** 的检索‑推理流水线，并提供可配置的日志与评测工具。

## 功能概览

- **多智能体流水线**：路由（规划）→ 执行（调用工具）→ 信息提炼（结构化）→ 推理（给答案）→ 记忆读写。
- **可控预算**：为不同动作设置成本（如 keyword_search / get_entity_info / get_neighbors），按步扣减 `budget`，防止无限循环。
- **知识图谱（knowledge_graph）**：将原始检索结果压缩为实体 / 关系，为 Reasoner 与 Memory 提供结构化证据。
- **日志分流**：运行日志与「图执行日志」分离，支持逐步追踪每个节点的状态更新。
- **工具解耦**：真实工具 / 占位工具集中在 `src/tools/tools.py`，Executor 只负责「根据 action 调用工具」，便于替换。
- **评测组件**：内置 EM / F1 评测脚本与可配置的结果输出（JSON / CSV）。

## 架构说明

核心编排在 `src/graph/graph.py`，基于 LangGraph 的 StateGraph，将多智能体串成一条「检索‑推理」流水线：

1. **Recall**：从长期记忆中召回与问题相关的事实（`member.recall_memories`）。
2. **Router**：根据已知实体与预算决定下一步动作（`router.get_next_action`）。
3. **Executor**：执行动作（检索/查实体/邻居），返回原始文本（`executor.execute_action`）。
4. **Compressor**：将原始文本提炼为实体和关系（`compressor.compress_messages`）。
5. **Finish/Reasoner**：基于证据图谱给出最终答案（`resoner.reason`）。
6. **Write Memory**：把本轮问答写入长期记忆（`member.write_memory`）。

`run()` 内部每次 yield 一个节点的更新，并将每步的信息写入日志。

## 目录结构
- `src/agent/` 多智能体组件（Router/Executor/Compressor/Reasoner/Member）
- `src/graph/` LangGraph 编排与运行入口
- `src/tools/` 工具/路径初始化
- `config/` 项目配置、日志与环境变量加载
- `data/` 数据集加载脚本（HotpotQA）
- `mas_test/` 简单测试脚本（模型、Agent、日志）
- `log/` 运行日志与图执行日志输出目录

## 运行环境与依赖

本项目推荐使用 Conda 环境，仓库已提供完整的 `environment.yml`：

- 环境名称：`AgentEnv`
- Python 版本：`3.12`
- 主要依赖（从 `environment.yml` 精简）：
  - LangChain / LangGraph：
    - `langchain`, `langchain-core`, `langchain-community`
    - `langchain-openai`, `langchain-huggingface`, `langgraph`, `langgraph-sdk`
  - 大模型与嵌入：
    - `openai`, `tiktoken`, `sentence-transformers`, `transformers`
  - 数据与评测：
    - `datasets`, `pandas`, `scikit-learn`, `faiss`, `numpy`, `scipy`
  - 工程与日志：
    - `python-dotenv`, `loguru`, `requests`, `httpx`
  - 其它依赖：详见 `environment.yml`

### 使用 Conda 创建环境

```bash
conda env create -f environment.yml
conda activate AgentEnv
```

如果你不使用 Conda，也可以用 `pip` 安装核心依赖（功能会略有差异）：

```bash
pip install \
  langgraph \
  langchain \
  langchain-openai \
  openai \
  loguru \
  python-dotenv \
  datasets \
  sentence-transformers \
  transformers
```

## 配置

### 1. API Key 与模型

项目会从 `config/API_KEY.env` 读取以下环境变量：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `MODEL`

你可以复制模板并填写：

```bash
cp config/API_KEY_template.env config/API_KEY.env
```

然后编辑 `config/API_KEY.env`，填入你自己的 KEY / BASE_URL / MODEL。

- `config/env.py` 会加载该文件，并写入 `os.environ`。
- `config/__init__.py` 暴露了 `MODEL`、`OPENAI_BASE_URL`、`OPENAI_API_KEY` 等变量，供其他模块直接导入使用。

> 注：项目中还设置了 `NO_PROXY` 以适配内网直连，如有需要可在 `config/env.py` 中调整。

### 2. 评测输出配置

评测脚本的输出路径与命名策略集中在 `config/evaluate.py` 中：

你可以通过修改 `config/evaluate.py` 来调整评测结果的输出位置与命名规则。

## 快速开始

### 1. 准备环境

```bash
# 在项目根目录
conda env create -f environment.yml
conda activate AgentEnv
```

或在你已有的 Python 3.12 环境中，用 pip 安装上文列出的核心依赖。

### 2. 配置 API Key

```bash
cp config/API_KEY_template.env config/API_KEY.env
# 然后编辑 config/API_KEY.env，填入你的 OPENAI_API_KEY / OPENAI_BASE_URL / MODEL
```

确保你的网络环境能访问对应 Base URL（如果是公司内网网关，需要确保路由与 NO_PROXY 设置正确）。

### 3. 运行多智能体图

直接运行内置示例：

```bash
python src/graph/graph.py
```

也可以在代码中调用：
```python
from data import dataset
from src.tools import make_tools_for_context
from src.graph.graph import run

example = dataset[0]
q = example["question"]
tools = make_tools_for_context(example["context"])

out = run(
    question=q,
    stored_facts=None,
    tools=tools,
    max_budget=10.0,
    use_memory=False,
    executor_refine=False,
)
print("answer:", out["answer"])
print("reasoning:", out["reasoning"])
```

### 4. 运行评测脚本（可选）

评估一组预测与标准答案的 EM / F1：

```bash
python evaluate/src/eval.py
```

脚本会：

- 使用内置 toy 示例计算 `Exact Match (EM)` 与 `F1 Score`；
- 在 `EVAL_RESULT_DIR` / `EVAL_SCORE_DIR` 写入：
  - pairs 对照表（JSON / CSV）
  - scores（summary + per‑pair scores，JSON / CSV）

输出路径与文件命名由 `config/evaluate.py` 控制。

### 5. 运行测试脚本（调试用）

```bash
python mas_test/test_model.py   # 测试大模型连通性
python mas_test/test_agent.py   # 测试 Agent 行为
python mas_test/test_log.py     # 测试日志配置
```

## 日志

- 运行日志：`log/runtime.log`（由 `config/logger.py` 管理）
- 图执行日志：`log/graph_execution.log`（由 `config/execution_logger.py` 管理）

## 数据集

`data/dataset.py` 使用 HuggingFace `hotpot_qa` 的 `distractor` 训练集：
```python
from data.dataset import dataset
example = dataset[0]
```
首次运行会自动下载并缓存到本地。

## 说明与限制
- `Executor` 的工具调用当前为占位实现（`_stub_*`），需要接入真实检索/知识库时替换。
- `Reasoner` 严格依赖结构化证据图谱进行推理，减少幻觉输出。
