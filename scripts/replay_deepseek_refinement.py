"""在同一批已保存的 DeepSeek 预测上比较规则复核前后的指标。"""

import argparse
import json
from pathlib import Path

from jd_extract.documents import read_documents, read_jsonl, write_predictions
from jd_extract.evaluation import score_predictions
from jd_extract.extraction.refinement import refine_deepseek_result


def main() -> None:
    """对成功预测运行复核，保存新路线的预测并输出对照指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--examples", help="可选的少样本文件，按 ID 或原文排除重复的评测样本")
    parser.add_argument("--predictions", required=True, nargs="+")
    parser.add_argument("--variants", nargs="+", help="未指定时回放所有 DeepSeek 配置")
    parser.add_argument("--output", required=True, help="新的 JSONL 文件路径")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    documents = read_documents(args.gold, labelled=True)
    examples = read_documents(args.examples, labelled=True) if args.examples else []
    example_ids = {row["id"] for row in examples}
    example_texts = {row["text"] for row in examples}
    excluded_ids = {row["id"] for row in documents
                    if row["id"] in example_ids or row["text"] in example_texts}
    documents = [row for row in documents if row["id"] not in excluded_ids]
    if not documents:
        raise ValueError("No evaluation documents remain after excluding examples")
    by_id = {row["id"]: row["text"] for row in documents}
    selected = set(args.variants or [])
    predictions = [row for path in args.predictions for row in read_jsonl(path)
                   if row.get("engine") == "deepseek" and row.get("id") not in excluded_ids
                   and (not selected or row.get("variant") in selected)]
    if not predictions:
        raise ValueError("No matching DeepSeek predictions")
    if any("refinements" in row for row in predictions):
        raise ValueError("Replay requires predictions before rule refinement")
    baseline = score_predictions(documents, predictions)
    missing = selected - {variant for _, variant in baseline}
    if missing:
        raise ValueError(f"No predictions for variants: {', '.join(sorted(missing))}")

    replayed = []
    for row in predictions:
        result = row
        if row["status"] == "ok" and row.get("result_source") != "rules_fallback":
            result = refine_deepseek_result(by_id[row["id"]], row)
        replayed.append({**result, "variant": f"{row['variant']}-refined"})
    refined = score_predictions(documents, replayed)
    write_predictions(replayed, output)

    metrics = ("counts", "micro", "requirements", "requirement_evidence")
    comparison = {}
    for (engine, variant), original in baseline.items():
        final = refined[engine, f"{variant}-refined"]
        comparison[variant] = {
            "before": {key: original[key] for key in metrics},
            "after": {key: final[key] for key in metrics},
        }
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
