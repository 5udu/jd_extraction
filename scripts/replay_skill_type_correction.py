"""对已保存的 DeepSeek 预测离线回放业务词表类型校正。"""

import argparse
import json
from pathlib import Path

from jd_extract.documents import read_documents, read_jsonl, write_predictions
from jd_extract.evaluation import score_predictions
from jd_extract.rules import correct_known_skill_types


def main() -> None:
    """排除示例后比较校正前后的实体与条件指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--examples", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    examples = read_documents(args.examples, labelled=True)
    example_ids, example_texts = {x["id"] for x in examples}, {x["text"] for x in examples}
    documents = [x for x in read_documents(args.gold, labelled=True)
                 if x["id"] not in example_ids and x["text"] not in example_texts]
    by_id = {x["id"]: x for x in documents}
    predictions = [x for x in read_jsonl(args.predictions)
                   if x.get("engine") == "deepseek" and x.get("variant") == args.variant]
    if not predictions:
        raise ValueError("No matching DeepSeek predictions")
    replayed = []
    for prediction in predictions:
        row = dict(prediction)
        if row["status"] == "ok" and row.get("result_source") != "rules_fallback":
            corrected, changes = correct_known_skill_types(by_id[row["id"]]["text"], row)
            row.update(corrected, type_corrections=changes)
        replayed.append(row)
    key = ("deepseek", args.variant)
    before = score_predictions(documents, predictions)[key]
    after = score_predictions(documents, replayed)[key]
    write_predictions(replayed, output)
    print(json.dumps({"before": {"entities": before["micro"], "requirements": before["requirements"]},
                      "after": {"entities": after["micro"], "requirements": after["requirements"]},
                      "type_corrections": sum(len(x.get("type_corrections", [])) for x in replayed)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
