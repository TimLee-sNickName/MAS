"""
答案判别 Agent：判断模型答案是否正确，支持规则快速判定 + LLM 兜底。
"""
import json
import re
from typing import Iterable

import init_path  # noqa: F401
from config import MODEL
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# System Prompt 模板
# ---------------------------------------------------------------------------
JUDGER_PROMPT = """
你是一个严格的答案评测器。
给定问题、标准答案和模型答案，请判断模型答案是否正确。
评测标准：
- 语义等价即可视为正确，不要求逐字一致。
- 若问题要求精确实体或名称，答案应指向同一实体。
- 若答案明显错误或无关，判为错误。

问题: "{question}"
标准答案: "{gold_answer}"
模型答案: "{pred_answer}"
可选上下文（如有）:
{context}

请只输出 JSON，不要其它说明，格式如下：
{{
  "is_correct": true/false,
  "label": "✅ 回答正确" 或 "❌ 回答错误",
  "reason": "一句话理由"
}}
"""


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    """
    Args:
        text: 参数说明。
    Returns:
        str: 输出说明。
    Example:
        >>> _normalize_text(text=...)
        str 输出示例。
    """
    if not text:
        return ""
    # 统一大小写、去空白
    s = text.strip().lower()
    # 去除常见标点（中英文）
    s = re.sub(r"[\s\t\n\r]+", " ", s)
    s = re.sub(r"[\.,;:!\?\-—_\(\)\[\]\{\}<>\"'`~@#$%^&*+=|/\\，。；：！？、（）【】《》“”‘’]", "", s)
    return s

# 主要用于judger_llm.invoke方法中，从模型生成的回复中抽取 JSON 块，这个json块的内容就是模型判定的结果
def _extract_json(text: str) -> dict | None:
    """
    Args:
        text: 参数说明。
    Returns:
        dict | None: 输出说明。
    Example:
        >>> _extract_json(text=...)
        dict | None 输出示例。
    """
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
# Judger Agent
# ---------------------------------------------------------------------------
judger_llm = ChatOpenAI(model=MODEL, temperature=0)


def build_judger_prompt(question: str, gold_answer: str, pred_answer: str, context: str | None = None) -> str:
    """
    Args:
        question: 参数说明。
        gold_answer: 参数说明。
        pred_answer: 参数说明。
        context: 参数说明。
    Returns:
        str: 输出说明。
    Example:
        >>> build_judger_prompt(question=..., gold_answer=..., pred_answer=..., context=...)
        str 输出示例。
    """
    return JUDGER_PROMPT.format(
        question=question or "",
        gold_answer=gold_answer or "",
        pred_answer=pred_answer or "",
        context=context or "（无）",
    )


def judge_answer(
    question: str,
    pred_answer: str,
    gold_answer: str | Iterable[str],
    *,
    context: str | None = None,
) -> dict:
    """
    Args:
        question: 参数说明。
        pred_answer: 参数说明。
        gold_answer: 参数说明。
        context: 参数说明。
    Returns:
        dict: 输出说明。
    Example:
        >>> judge_answer(question=..., pred_answer=..., gold_answer=..., context=...)
        dict 输出示例。
    """
    # 1) 规则快速判定（避免无谓调用模型）
    # 这段代码实现了“规则优先判定”，目的是先用简单的字符串归一化判断，尽量在不调用 LLM 情况下判断答案是否正确。

    # 1. 先对模型生成的答案 pred_answer 做归一化处理，例如转小写、去除标点等，得到 preds；
    preds = _normalize_text(pred_answer)

    # 2. gold_answer（标准答案）既可能是一个字符串，也可能是字符串列表（如多个标准答案均可接受）。
    # 如果是可迭代的（list、tuple、set），全部转为字符串，变成 gold_list；否则直接组装为单元素列表。
    if isinstance(gold_answer, (list, tuple, set)):
        gold_list = [str(x) for x in gold_answer]
    else:
        gold_list = [str(gold_answer)]

    # 3. 遍历所有 gold_list 里的标准答案，把每个也做归一化为 gold_norm。
    for g in gold_list:
        gold_norm = _normalize_text(g)
        # 4. 规则判别成立条件：gold_norm 与 preds 完全相同，或其中之一为对方的子串（即包含关系），同时 gold_norm 不为空。
        if gold_norm and (preds == gold_norm or gold_norm in preds or preds in gold_norm):
            # 如果命中规则，立即返回“正确”，标签为✅，判定理由写明是规则匹配。
            return {
                "is_correct": True,
                "label": "✅ 回答正确",
                "reason": "规则匹配：答案与标准答案语义一致或包含关系成立。",
            }

    # 2) LLM 兜底判定
    prompt = build_judger_prompt(question, gold_list[0] if gold_list else "", pred_answer, context)
    messages = [
        SystemMessage(content="你只输出合法 JSON，不要包含其它内容。"),
        HumanMessage(content=prompt),
    ]
    response = judger_llm.invoke(messages)
    content = getattr(response, "content", None) or ""
    if not isinstance(content, str):
        content = str(content)

    # 解析 LLM 返回的内容，期望为合法 JSON，解析后变量 parsed 表示“已解析的判定结果”
    parsed = _extract_json(content)
    if parsed and isinstance(parsed, dict):
        # is_correct的值是LLM判定的结果，如果为True，则认为答案正确，否则认为答案错误
        is_correct = bool(parsed.get("is_correct"))
        # 如果模型输出包含label字段，则直接填充，否则，label的值根据is_correct的值来决定
        label = parsed.get("label") or ("✅ 回答正确" if is_correct else "❌ 回答错误")
        # 如果模型输出包含reason字段，则直接填充，否则，reason的值为“模型判定结果。”
        reason = parsed.get("reason") or "模型判定结果。"
        return {"is_correct": is_correct, "label": label, "reason": reason}

    # 3) 解析失败兜底
    return {
        "is_correct": False,
        "label": "❌ 回答错误",
        "reason": "判定输出无法解析，默认视为错误。",
    }


# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q = "《盗梦空间》的导演还导演了哪部 2014 年上映的电影？"
    gold = "《星际穿越》"
    pred = "星际穿越"
    print(json.dumps(judge_answer(q, pred, gold), ensure_ascii=False, indent=2))
