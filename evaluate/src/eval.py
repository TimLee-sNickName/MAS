import init_path

from typing import List
from collections import Counter
from pathlib import Path
from datetime import datetime
import json
import csv
import re

from config import (
    EVAL_RESULT_DIR,
    EVAL_SCORE_DIR,
    EVAL_UPDATE_MODE,
    EVAL_UPDATE_MODE_NEW,
    EVAL_UPDATE_MODE_OVERWRITE,
    EVAL_FILENAME_TIMESTAMP_FORMAT,
    EVAL_PAIRS_FILENAME_PREFIX,
    EVAL_SCORES_FILENAME_PREFIX,
)

def normalize_answer(s: str) -> str:
    """官方 HotpotQA / NQ / TriviaQA 用的标准化函数，100% 对齐官方评测脚本"""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text, flags=re.IGNORECASE)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        return ''.join(ch if ch not in '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~' else ' ' for ch in text)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def token_level_f1(prediction: str, ground_truth: str) -> dict:
    """
    返回 EM 和 F1（词级）
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    # EM
    em = 1 if prediction_tokens == ground_truth_tokens else 0

    # F1
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return {"em": em, "f1": 0.0}

    precision = num_same / len(prediction_tokens)   # 你说的有多少是对的
    recall    = num_same / len(ground_truth_tokens) # 标准答案你找回了多少
    f1 = 2 * precision * recall / (precision + recall)

    return {"em": em, "f1": round(f1 * 100, 2)}

def _timestamp() -> str:
    """时间戳字符串，格式由 config.evaluate.EVAL_FILENAME_TIMESTAMP_FORMAT 决定，用于输出文件名（如 pairs_20260206_024239）。"""
    return datetime.now().strftime(EVAL_FILENAME_TIMESTAMP_FORMAT)


# 解析输出路径，根据UPDATE_MODE和filename生成输出路径
# 如果 UPDATE_MODE 为 EVAL_UPDATE_MODE_NEW，则文件名加时间戳，避免覆盖
# 如果 UPDATE_MODE 为 EVAL_UPDATE_MODE_OVERWRITE，则使用指定文件名
# 如果 filename 为空字符串，则使用默认文件名，默认文件名为 pairs.json 或 pairs.csv
def _resolve_out_path(
    *,
    output_dir: Path | None,
    mode: str,
    filename: str,
) -> Path:
    # 如果没有指定输出目录，则使用当前文件上一级的 "result" 目录
    out_dir = output_dir or (Path(__file__).resolve().parents[1] / "result")
    # 创建输出目录（如果不存在则递归创建）
    out_dir.mkdir(parents=True, exist_ok=True)

    # 检查 mode 是否为允许的两种（来自 config.evaluate）
    if mode not in (EVAL_UPDATE_MODE_NEW, EVAL_UPDATE_MODE_OVERWRITE):
        raise ValueError(f"mode must be {EVAL_UPDATE_MODE_NEW!r} or {EVAL_UPDATE_MODE_OVERWRITE!r}")

    # 拼接输出路径（目录 + 文件名）
    out_path = out_dir / filename
    if mode == EVAL_UPDATE_MODE_NEW:
        # “new” 模式下：文件名后面加上时间戳，避免覆盖
        stem = out_path.stem                      # 文件名主干（无扩展名）
        suffix = out_path.suffix or ".json"       # 扩展名，默认.json
        out_path = out_dir / f"{stem}_{_timestamp()}{suffix}"   # 带时间戳的新文件名
    # 返回最终的输出文件路径
    return out_path

# 批量计算（比如整个 dev/test set）
def compute_average_f1(predictions: List[str], gold_answers: List[str]) -> dict:
    assert len(predictions) == len(gold_answers)
    total_em = total_f1 = 0
    for p, g in zip(predictions, gold_answers):
        scores = token_level_f1(p, g)
        total_em += scores["em"]
        total_f1 += scores["f1"]
    
    n = len(predictions)
    # 这里的返回 dict 包含三个字段：
    # - "Exact Match (EM)" 表示完全匹配率（百分制，保留两位小数），即预测和标准答案完全一致的比例。
    # - "F1 Score" 是词级别 F1 分数的平均值（百分制，保留两位小数），衡量模型输出与标准答案的部分重叠情况。
    # - "Samples" 统计评测样本总数。
    return {
        "Exact Match (EM)": round(total_em / n * 100, 2),  # round 表示四舍五入到小数点后 2 位，比如 83.333... 变成 83.33
        "F1 Score":         round(total_f1 / n,     2),
        "Samples":          n
    }

# 构建对照记录，形如 {"id": 0, "prediction": "The answer is Anushka Sharma.", "gold_answer": "Anushka Sharma"}
def build_pair_records(predictions: List[str], gold_answers: List[str]) -> list[dict]:
    assert len(predictions) == len(gold_answers)
    return [
        {"id": i, "prediction": p, "gold_answer": g}
        for i, (p, g) in enumerate(zip(predictions, gold_answers))
    ]

# 构建分数记录，形如 {"id": 0, "prediction": "The answer is Anushka Sharma.", "gold_answer": "Anushka Sharma", "em": 1, "f1": 100.0}
def build_score_records(predictions: List[str], gold_answers: List[str]) -> list[dict]:
    assert len(predictions) == len(gold_answers)
    records = []
    for i, (p, g) in enumerate(zip(predictions, gold_answers)):
        scores = token_level_f1(p, g)
        records.append({
            "id": i,
            "prediction": p,
            "gold_answer": g,
            "em": scores["em"],
            "f1": scores["f1"],
        })
    return records


def write_json(
    data: dict | list,
    *,
    output_dir: Path | None = None,
    mode: str = EVAL_UPDATE_MODE_NEW,
    filename: str = "result.json",
) -> Path:
    """
    将 JSON 数据写入指定目录。
    mode 来自 config.evaluate：EVAL_UPDATE_MODE_NEW（带时间戳新文件）或 EVAL_UPDATE_MODE_OVERWRITE（覆盖）。
    """
    out_path = _resolve_out_path(output_dir=output_dir, mode=mode, filename=filename)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out_path


def write_csv(
    rows: list[dict],
    *,
    output_dir: Path | None = None,
    mode: str = EVAL_UPDATE_MODE_NEW,
    filename: str = "result.csv",
) -> Path:
    """
    将表格数据写入指定目录。
    mode 来自 config.evaluate：EVAL_UPDATE_MODE_NEW（带时间戳新文件）或 EVAL_UPDATE_MODE_OVERWRITE（覆盖）。
    """
    out_path = _resolve_out_path(output_dir=output_dir, mode=mode, filename=filename)
    fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return out_path

# ---------------------------------------------------------------------------
# 便于直接运行测试
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 单个样例
    pred = "The answer is Anushka Sharma."
    gold = "Anushka Sharma"
    print(token_level_f1(pred, gold))
    # 输出: {'em': 1, 'f1': 100.0}


    # 例子：跑 HotpotQA dev set
    predictions = [
        "The answer is Anushka Sharma.",
        "it's france",
        "1592",
        "People's Republic of China",
        "Gary Lineker"
    ]

    gold_answers = [
        "Anushka Sharma",
        "France",
        "1592",
        "China",
        "Gary Lineker"
    ]

    print(compute_average_f1(predictions, gold_answers))
    # 输出大概是: {'Exact Match (EM)': 80.0, 'F1 Score': 95.0, 'Samples': 5}

    # 结果写入：路径、mode、文件名均从 config.evaluate 读取
    # overwrite 时传固定文件名（如 pairs.json），_resolve_out_path 原样使用；new 时传固定文件名，_resolve_out_path 会在 stem 后加时间戳
    summary = compute_average_f1(predictions, gold_answers)
    pairs = build_pair_records(predictions, gold_answers)

    pairs_json_filename = f"{EVAL_PAIRS_FILENAME_PREFIX}.json"
    pairs_csv_filename = f"{EVAL_PAIRS_FILENAME_PREFIX}.csv"
    scores_json_filename = f"{EVAL_SCORES_FILENAME_PREFIX}.json"
    scores_csv_filename = f"{EVAL_SCORES_FILENAME_PREFIX}.csv"

    pairs_path = write_json(
        pairs,
        output_dir=EVAL_RESULT_DIR,
        mode=EVAL_UPDATE_MODE,
        filename=pairs_json_filename,
    )
    _ = write_csv(
        pairs,
        output_dir=EVAL_RESULT_DIR,
        mode=EVAL_UPDATE_MODE,
        filename=pairs_csv_filename,
    )

    scores_payload = {
        "summary": summary,
        "per_pair_scores": build_score_records(predictions, gold_answers),
    }

    scores_path = write_json(
        {
            "summary": summary,
            "per_pair_scores": scores_payload["per_pair_scores"],
        },
        output_dir=EVAL_SCORE_DIR,
        mode=EVAL_UPDATE_MODE,
        filename=scores_json_filename,
    )
    _ = write_csv(
        scores_payload["per_pair_scores"],
        output_dir=EVAL_SCORE_DIR,
        mode=EVAL_UPDATE_MODE,
        filename=scores_csv_filename,
    )
    print(f"写入评测对照(JSON/CSV): {pairs_path}")
    print(f"写入评测分数(JSON/CSV): {scores_path}")
