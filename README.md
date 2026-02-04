# MAS

MAS 是一个基于 Python 的多智能体系统（Multi‑Agent System）示例工程，使用 LangGraph 编排 **Router → Executor → Compressor → Reasoner → Member** 的检索‑推理流程，围绕 HotpotQA 风格的多跳任务进行组织与日志记录。

## 功能概览
- **多智能体流水线**：规划、执行、信息提炼、推理、记忆读写。
- **可控预算**：为不同动作设置成本，避免无限循环。
- **证据图谱**：将原始检索结果提炼为结构化实体/关系。
- **日志分流**：运行日志与图执行日志分离保存。
- **可替换工具**：Executor 支持依赖注入，默认提供占位工具。

## 架构说明
核心编排在 `src/graph/graph.py`：
1. **Recall**：从长期记忆中召回与问题相关的事实（`member.recall_memories`）。
2. **Router**：根据已知实体与预算决定下一步动作（`router.get_next_action`）。
3. **Executor**：执行动作（检索/查实体/邻居），返回原始文本（`executor.execute_action`）。
4. **Compressor**：将原始文本提炼为实体和关系（`compressor.compress_messages`）。
5. **Finish/Reasoner**：基于证据图谱给出最终答案（`resoner.reason`）。
6. **Write Memory**：把本轮问答写入长期记忆（`member.write_memory`）。

## 目录结构
- `src/agent/` 多智能体组件（Router/Executor/Compressor/Reasoner/Member）
- `src/graph/` LangGraph 编排与运行入口
- `src/tools/` 工具/路径初始化
- `config/` 项目配置、日志与环境变量加载
- `data/` 数据集加载脚本（HotpotQA）
- `mas_test/` 简单测试脚本（模型、Agent、日志）
- `log/` 运行日志与图执行日志输出目录

## 运行环境与依赖
本仓库未提供 `requirements.txt`，以下依赖来自代码导入：
- `langgraph`
- `langchain-openai`
- `openai`
- `loguru`
- `python-dotenv`
- `datasets`（HotpotQA 数据集）

示例安装命令：
```bash
pip install langgraph langchain-openai openai loguru python-dotenv datasets
```

## 配置
项目会从 `config/API_KEY.env` 读取环境变量：
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `MODEL`

你可以复制模板并填写：
```bash
cp config/API_KEY_template.env config/API_KEY.env
```

`config/env.py` 会加载该文件，并写入 `os.environ`。注意项目中也设置了 `NO_PROXY=10.25.226.1`（内网直连用途）。

## 快速开始
### 运行多智能体图
`src/graph/graph.py` 自带示例：
```bash
python src/graph/graph.py
```

也可以在代码中调用：
```python
from src.graph.graph import run

out = run(
    question="《盗梦空间》的导演还导演了哪部 2014 年上映的电影？",
    stored_facts=None,
    tools=None,
    max_budget=10.0,
    use_memory=False,
    executor_refine=False,
)
print(out["answer"])
```

### 运行测试脚本
```bash
python mas_test/test_model.py   # 测试 OpenAI 连接
python mas_test/test_agent.py   # 测试 LangChain Agent
python mas_test/test_log.py     # 测试日志输出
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

如果你希望补充更完整的部署步骤、真实检索接口接入方式或示例数据，请告诉我你的目标场景。
