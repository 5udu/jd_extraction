"""数据准备、训练、抽取与评测的命令行入口。"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from time import perf_counter

from .deepseek import DeepSeekError, DeepSeekExtractor
from .documents import read_documents, read_jsonl, write_output, write_predictions
from .evaluation import analyze_predictions, render_report, score_predictions, write_error_analysis
from .extraction.prompts import PROMPT_VERSION, PROMPTS
from .extraction.refinement import refine_deepseek_result
from .rules import correct_known_skill_types, extract_business


class ModelLoadError(RuntimeError):
    """模型无法加载，批量结果仍需逐条记录失败。"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _prepare(args):
    from .skillspan import prepare_dataset

    write_output(_json(prepare_dataset(args.source, args.output)), None)


def _train(args):
    from .ner import train_experiment

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    overrides = {
        name: value for name in ("backbone", "epochs", "batch_size", "freeze_layers", "seed", "learning_rate", "head")
        if (value := getattr(args, name)) is not None
    }
    metrics = train_experiment(args.data, args.output, device=args.device, smoke=args.smoke,
                               diagnose_test=args.diagnose_test, **overrides)
    write_output(_json(metrics), None)


def _blocked(error):
    return error.kind in {"missing_key", "invalid_key"} or error.status_code in (401, 402, 403)


def _extract_with_rules_fallback(text, extractor):
    """模型输出无效时使用规则兜底，并保留原始调用状态。"""
    try:
        return {**extractor.extract(text), "result_source": "deepseek"}
    except DeepSeekError as error:
        if error.kind not in {"empty_output", "truncated_output", "invalid_json", "invalid_fields", "invalid_evidence"}:
            raise
        return {
            **extract_business(text),
            "result_source": "rules_fallback",
            "fallback_error": {"kind": error.kind, "http_status": error.status_code},
            "usage": error.usage,
            "model": error.model,
            "prompt_version": error.usage["prompt_version"],
            "attempts": error.attempts,
        }


def _extract_llm(text, extractor, *, fallback_rules, correct_skill_types, refine_with_rules=False):
    result = (_extract_with_rules_fallback(text, extractor) if fallback_rules else extractor.extract(text))
    if result.get("result_source") == "rules_fallback":
        return result
    if refine_with_rules:
        return refine_deepseek_result(text, result)
    if correct_skill_types:
        corrected, changes = correct_known_skill_types(text, result)
        result = {**result, **corrected, "type_corrections": changes}
    return result


def _prediction(document, engine, variant, device, processor, previous_error=None):
    row = {
        "id": document["id"], "engine": engine, "variant": variant, "device": device,
        "status": "ok", "entities": [], "requirements": [], "latency_ms": None,
    }
    text = document["text"]
    if not text.strip():
        row["latency_ms"] = 0.0
        return row, previous_error
    if previous_error is not None:
        row.update(status="blocked", error={"kind": previous_error.kind, "http_status": previous_error.status_code})
        return row, previous_error

    started = perf_counter()
    try:
        row.update(processor(text))
    except DeepSeekError as exc:
        row.update(status="blocked" if _blocked(exc) and exc.attempts == 0 else "failed", usage=exc.usage)
        row["error"] = {"kind": exc.kind, "http_status": exc.status_code}
        previous_error = exc if _blocked(exc) else None
    except (RuntimeError, ValueError) as exc:
        kind = "model_load_error" if isinstance(exc, ModelLoadError) else type(exc).__name__
        error = {"kind": kind}
        if isinstance(exc, ModelLoadError):
            error["reason"] = str(exc)
        row.update(status="failed", error=error)
    if row["status"] != "blocked":
        row["latency_ms"] = (perf_counter() - started) * 1000
    return row, previous_error


def _extract(args):
    documents = read_documents(args.input)
    routes = []
    if args.engine == "rules":
        routes.append(("rules", "lexicon", "cpu", extract_business))
    if args.engine in ("nlp", "both"):
        try:
            from .ner import NerExtractor

            nlp = NerExtractor(args.model, device=args.device)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            def failed_model(_text, reason=type(exc).__name__):
                raise ModelLoadError(reason)

            routes.append(("nlp", "unavailable", args.device, failed_model))
        else:
            routes.append(("nlp", nlp.variant, str(nlp.device), lambda text: extract_business(text, nlp.extract(text))))
    if args.engine in ("deepseek", "both"):
        modes = ("zero", "few") if args.prompt == "both" else (args.prompt,)
        examples = read_documents(args.examples, labelled=True) if "few" in modes else []
        for mode in modes:
            llm = DeepSeekExtractor(prompt_mode=mode, examples=examples, timeout=args.timeout,
                                    model=args.llm_model, temperature=args.temperature,
                                    max_tokens=args.max_tokens, prompt_version=args.prompt_version,
                                    reasoning_effort=args.reasoning_effort)
            processor = (lambda text, extractor=llm: _extract_llm(
                text, extractor, fallback_rules=args.fallback_rules,
                correct_skill_types=args.correct_skill_types, refine_with_rules=args.refine_with_rules))
            variant = f"{mode}-refined" if args.refine_with_rules else mode
            routes.append(("deepseek", variant, "DeepSeek API", processor))

    rows = []
    provider_error = None
    for engine, variant, device, process in routes:
        error = provider_error if engine == "deepseek" else None
        for document in documents:
            row, error = _prediction(document, engine, variant, device, process, error)
            rows.append(row)
        if engine == "deepseek":
            provider_error = error
    write_predictions(rows, args.output)
    for engine, variant, _, _ in routes:
        failures = sum(row["engine"] == engine and row["variant"] == variant and row["status"] != "ok" for row in rows)
        if failures:
            print(f"{engine}/{variant}: {failures} of {len(documents)} documents failed or were blocked. See JSONL status.", file=sys.stderr)
    return 1 if any(row["status"] != "ok" for row in rows) else 0


def _evaluate(args):
    gold = read_documents(args.gold, labelled=True)
    rows = [row for path in args.predictions for row in read_jsonl(path)]
    scores = score_predictions(gold, rows)
    write_output(render_report(scores, dataset_name=Path(args.gold).name, prices=args.prices), args.output)
    if args.json_output:
        write_output(_json({f"{engine}/{variant}": item for (engine, variant), item in scores.items()}), args.json_output)
    if args.errors_output:
        write_error_analysis(analyze_predictions(gold, rows), args.errors_output)


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _price(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative finite USD rate")
    return number


def _parser():
    parser = argparse.ArgumentParser(description="Extract and evaluate information from Chinese algorithm job descriptions.")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Verify and convert Chinese-SkillSpan v0.1.3")
    prepare.add_argument("--source", required=True, help="Official release ZIP or directory of released files")
    prepare.add_argument("--output", default="data/local/skillspan")
    prepare.set_defaults(run=_prepare)

    train = commands.add_parser("train", help="Fine-tune selected heads and select by validation exact F1")
    train.add_argument("--data", default="data/local/skillspan")
    train.add_argument("--output", default="artifacts/ner")
    train.add_argument("--backbone", help="Hugging Face model ID or a local checkpoint directory")
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--epochs", type=_positive_int)
    train.add_argument("--batch-size", type=_positive_int)
    train.add_argument("--freeze-layers", type=_nonnegative_int,
                       help="Freeze embeddings and this many bottom encoder layers if positive")
    train.add_argument("--seed", type=_nonnegative_int, help="Random seed (default: 42)")
    train.add_argument("--learning-rate", type=_positive_float, help="AdamW learning rate (default: 2e-5)")
    train.add_argument("--head", choices=("both", "linear", "crf"), default="both",
                       help="Train both heads or only the selected head (default: both)")
    train.add_argument("--diagnose-test", action="store_true", help="Evaluate Gold150 as a diagnostic, not for selection")
    train.add_argument("--smoke", action="store_true", help="Use a small split to validate the pipeline")
    train.set_defaults(run=_train)

    extract = commands.add_parser("extract", help="Extract from a UTF-8 text file or JSONL")
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", help="Prediction JSONL path. Default: standard output.")
    extract.add_argument("--engine", choices=("nlp", "deepseek", "both", "rules"), default="both")
    extract.add_argument("--model", default="artifacts/ner", help="Training run directory or a specific checkpoint")
    extract.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    extract.add_argument("--prompt", choices=("zero", "few", "both"), default="zero")
    extract.add_argument("--examples", default="data/few_shot.jsonl")
    extract.add_argument("--timeout", type=float, default=45)
    extract.add_argument("--llm-model", default="deepseek-flash", help="DeepSeek API model ID")
    extract.add_argument("--temperature", type=float, default=0, help="DeepSeek sampling temperature")
    extract.add_argument("--max-tokens", type=_positive_int, default=4096, help="DeepSeek maximum output tokens")
    extract.add_argument("--prompt-version", choices=PROMPTS, default=PROMPT_VERSION,
                         help="Versioned DeepSeek extraction prompt")
    extract.add_argument("--reasoning-effort", choices=("none", "low", "high", "max"), default="none",
                         help="DeepSeek thinking effort (default: none)")
    extract.add_argument("--fallback-rules", action="store_true",
                         help="Use rules after invalid model output, retaining the failure metadata")
    extract.add_argument("--correct-skill-types", action="store_true",
                         help="Correct S to K when it exactly matches a knowledge lexicon entry")
    extract.add_argument("--refine-with-rules", action="store_true",
                         help="Refine valid DeepSeek entities, qualifications and evidence using business rules")
    extract.set_defaults(run=_extract)

    evaluate = commands.add_parser("evaluate", help="Score saved predictions and generate a report")
    evaluate.add_argument("--gold", default="data/test.jsonl")
    evaluate.add_argument("--predictions", required=True, nargs="+")
    evaluate.add_argument("--output", help="Markdown report path. Default: standard output.")
    evaluate.add_argument("--json-output", help="Optional machine-readable scores")
    evaluate.add_argument("--errors-output", help="Optional per-document review records in JSONL")
    evaluate.add_argument("--prices", nargs=3, type=_price, metavar=("CACHE_HIT", "CACHE_MISS", "OUTPUT"),
                          help="USD per million tokens for the actual billing tier")
    evaluate.set_defaults(run=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析命令并返回适合进程使用的退出状态。

    Args:
        argv: 命令行参数，None 表示使用进程参数。

    Returns:
        成功为 0，参数运行错误或任何样本失败为非零。
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = args.run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return result if isinstance(result, int) else 0
