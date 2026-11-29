"""生成可人工复核的实体差异，辅助定位模型和标注问题。"""

import json
from pathlib import Path
from typing import Iterable

from ..schema import validate_result
from .metrics import _entity_key, _group_predictions


def _entity_differences(gold: list[dict], predicted: list[dict]) -> list[dict]:
    gold_remaining = {_entity_key(span): span for span in gold}
    pred_remaining = {_entity_key(span): span for span in predicted}
    for key in gold_remaining.keys() & pred_remaining.keys():
        del gold_remaining[key]
        del pred_remaining[key]

    # 优先配对边界相同但类型不同的实体，再配对同类型且有交集的实体。
    # 配对仅用于辅助人工分析，不参与严格指标计算。
    candidates = []
    for gold_key, reference in gold_remaining.items():
        for pred_key, prediction in pred_remaining.items():
            if gold_key[1:] == pred_key[1:] and gold_key[0] != pred_key[0]:
                candidates.append((0, gold_key, pred_key, "type_error"))
            elif (gold_key[0] == pred_key[0]
                  and max(gold_key[1], pred_key[1]) < min(gold_key[2], pred_key[2])):
                overlap = min(gold_key[2], pred_key[2]) - max(gold_key[1], pred_key[1])
                candidates.append((1, gold_key, pred_key, "boundary_error", -overlap))

    differences = []
    for candidate in sorted(candidates, key=lambda item: (item[0], item[4] if len(item) > 4 else 0, item[1], item[2])):
        _, gold_key, pred_key, kind, *_ = candidate
        if gold_key in gold_remaining and pred_key in pred_remaining:
            differences.append({"kind": kind, "gold": gold_remaining.pop(gold_key),
                                "prediction": pred_remaining.pop(pred_key), "review_required": True})
    for key in sorted(gold_remaining):
        differences.append({"kind": "missed", "gold": gold_remaining[key],
                            "prediction": None, "review_required": True})
    for key in sorted(pred_remaining):
        differences.append({"kind": "unmatched_prediction", "gold": None,
                            "prediction": pred_remaining[key], "review_required": True})
    return differences


def analyze_predictions(documents: list[dict], rows: Iterable[dict]) -> list[dict]:
    """按文档生成实体差异，未匹配预测应由人工确认是否为误报。

    Args:
        documents: 包含原文及实体和条件标注的文档。
        rows: 与评测使用相同格式的预测结果。

    Returns:
        按路线和文档排序的记录，每条记录包含执行状态和差异列表。

    Raises:
        ValueError: 预测重复、引用未知文档或包含无效状态和证据时。
    """
    grouped = _group_predictions(documents, rows)
    result = []
    for (engine, variant), predictions in sorted(grouped.items()):
        for document in documents:
            row = predictions.get(document["id"], {"status": "missing"})
            status = row.get("status")
            if status not in ("ok", "failed", "blocked", "missing"):
                raise ValueError(f"Unknown prediction status {status!r}")
            predicted = validate_result(document["text"], row)["entities"] if status == "ok" else []
            result.append({"id": document["id"], "engine": engine, "variant": variant, "status": status,
                           "errors": _entity_differences(document["entities"], predicted)})
    return result


def write_error_analysis(records: Iterable[dict], path: str | Path) -> None:
    """将错误分析逐条保存为 UTF-8 JSONL。

    Args:
        records: `analyze_predictions` 返回的记录。
        path: 输出文件路径；不存在的父目录会被创建。

    Raises:
        OSError: 目标路径无法写入时。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
