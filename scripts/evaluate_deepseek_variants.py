"""在排除少样本示例后的业务开发集上比较 DeepSeek 配置。"""

import argparse
import getpass
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from jd_extract.cli import _prediction
from jd_extract.deepseek import DeepSeekExtractor
from jd_extract.documents import read_documents
from jd_extract.evaluation import score_predictions


CONFIGURATIONS = {
    "v1-none": ("jd-extraction-v1", "few", "none"),
    "v1-low": ("jd-extraction-v1", "few", "low"),
    "v2-none": ("jd-extraction-v2", "few", "none"),
    "v2-low": ("jd-extraction-v2", "few", "low"),
    "v3-none": ("jd-extraction-v3", "few", "none"),
    "v3-prompt-only": ("jd-extraction-v3", "zero", "none"),
}


def main() -> None:
    """顺序评测指定配置，并持续保存每条结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dev.jsonl")
    parser.add_argument("--examples", default="data/few_shot.jsonl")
    parser.add_argument("--output", required=True, help="新的空目录")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--configs", nargs="+", choices=CONFIGURATIONS,
                        default=("v1-none", "v1-low", "v2-low"))
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("workers must be between 1 and 4")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    documents = read_documents(args.data, labelled=True)
    examples = read_documents(args.examples, labelled=True)
    excluded_ids = {row["id"] for row in examples}
    excluded_texts = {row["text"] for row in examples}
    documents = [row for row in documents if row["id"] not in excluded_ids and row["text"] not in excluded_texts]
    if not documents:
        raise ValueError("No evaluation documents remain after excluding examples")
    if len(set(args.configs)) != len(args.configs):
        parser.error("configs must not contain duplicates")
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        os.environ["DEEPSEEK_API_KEY"] = getpass.getpass("DeepSeek API key (hidden): ").strip()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": args.data, "dataset_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "examples": args.examples, "examples_sha256": hashlib.sha256(Path(args.examples).read_bytes()).hexdigest(),
        "evaluated_ids": [row["id"] for row in documents], "configs": args.configs,
        "workers": args.workers, "timeout": args.timeout, "max_tokens": args.max_tokens,
    }
    (output / "run.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def record(row):
        all_rows.append(row)
        with (output / "predictions.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rows = []
    for name in args.configs:
        prompt_version, prompt_mode, effort = CONFIGURATIONS[name]
        extractor = DeepSeekExtractor(prompt_mode=prompt_mode, examples=examples, timeout=args.timeout,
                                      max_tokens=args.max_tokens, prompt_version=prompt_version,
                                      reasoning_effort=effort)

        def process(document):
            return _prediction(document, "deepseek", name, "DeepSeek API", extractor.extract)[0]

        first = process(documents[0])
        record(first)
        error = first.get("error") or {}
        if first["status"] != "ok" and (error.get("kind") in {"missing_key", "invalid_key", "network", "timeout"}
                                        or error.get("http_status") in (400, 401, 402, 403, 404, 422)):
            print(f"{name}: preflight failed: {error}", flush=True)
            raise SystemExit(1)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process, row) for row in documents[1:]]
            for index, future in enumerate(as_completed(futures), 2):
                record(future.result())
                if index % 5 == 0 or index == len(documents):
                    print(f"{name}: {index}/{len(documents)}", flush=True)
    scores = score_predictions(documents, all_rows)
    summary = {f"{engine}/{variant}": score for (engine, variant), score in scores.items()}
    (output / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Evaluation completed; scores.json contains metrics and usage.", flush=True)


if __name__ == "__main__":
    main()
