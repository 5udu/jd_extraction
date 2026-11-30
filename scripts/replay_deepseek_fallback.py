"""离线回放历史 DeepSeek 输出失败后的规则兜底，不调用模型。"""

import argparse
import json
from pathlib import Path

from jd_extract.documents import read_documents, read_jsonl, write_predictions
from jd_extract.evaluation import score_predictions
from jd_extract.rules import extract_business


OUTPUT_ERRORS = {
    "invalid_output",  # 历史版本将多种输出错误合并为此类别。
    "empty_output", "truncated_output", "invalid_json", "invalid_fields", "invalid_evidence",
}


def replay_fallback(documents: list[dict], predictions: list[dict]) -> list[dict]:
    """为输出错误的历史预测计算规则兜底，保留来源与原始错误。"""
    by_id = {document["id"]: document for document in documents}
    result = []
    for prediction in predictions:
        row = dict(prediction)
        error = row.get("error") or {}
        if row.get("status") == "failed" and error.get("kind") in OUTPUT_ERRORS:
            document = by_id[row["id"]]
            row.update(extract_business(document["text"]))
            row.update(status="ok", result_source="rules_fallback", fallback_error=error)
            row.pop("error", None)
        result.append(row)
    return result


def main() -> None:
    """读取历史数据，输出回放结果及原始、回放后指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", choices=("zero", "few"), default="few")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    documents = read_documents(args.gold, labelled=True)
    rows = [row for row in read_jsonl(args.predictions)
            if row.get("engine") == "deepseek" and row.get("variant") == args.variant]
    if not rows:
        raise ValueError(f"No predictions found for deepseek/{args.variant}")
    replayed = replay_fallback(documents, rows)
    key = ("deepseek", args.variant)
    before = score_predictions(documents, rows)[key]
    after = score_predictions(documents, replayed)[key]
    write_predictions(replayed, output)
    print(json.dumps({"before": {"entities": before["micro"], "requirements": before["requirements"]},
                      "after": {"entities": after["micro"], "requirements": after["requirements"]},
                      "fallback_count": sum(row.get("result_source") == "rules_fallback" for row in replayed)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
