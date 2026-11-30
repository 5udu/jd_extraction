"""同一批岗位描述上的实体与条件评测。"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from ..schema import ENTITY_TYPES, validate_result


def _entity_key(span):
    return span["type"], span["start"], span["end"]


def _requirement_key(span):
    normalized = tuple(sorted(
        (name, tuple(sorted(item.casefold() for item in value)) if isinstance(value, list) else value)
        for name, value in span["normalized"].items()
    ))
    return span["type"], span["modality"], span["logic"], normalized


def _evidence_key(span):
    # 条件证据单独衡量区间与类型，不把语义字段混入证据匹配。
    return span["type"], span["start"], span["end"]


def _prf(gold, predicted, matched):
    return {
        "gold": gold, "predicted": predicted, "matched": matched,
        "precision": matched / predicted if predicted else 0.0,
        "recall": matched / gold if gold else 0.0,
        "f1": 2 * matched / (gold + predicted) if gold + predicted else 0.0,
    }


def _percentile(values, fraction):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def _score_route(documents, predictions):
    gold_entities = Counter()
    predicted_entities = Counter()
    matched_entities = Counter()
    gold_requirements = predicted_requirements = matched_requirements = exact_documents = 0
    gold_evidence = predicted_evidence = matched_evidence = 0
    statuses, errors, usage, models, devices, latency = Counter(), Counter(), Counter(), set(), set(), []
    fallback_errors = Counter()
    type_correction_count = 0

    for document in documents:
        row = predictions.get(document["id"], {"status": "missing"})
        status = row["status"]
        if status not in ("ok", "failed", "blocked", "missing"):
            raise ValueError(f"Unknown prediction status {status!r}")
        statuses[status] += 1
        if status == "ok" and row.get("result_source") == "rules_fallback":
            fallback_errors[(row.get("fallback_error") or {}).get("kind", "unknown")] += 1
        if status == "ok" and isinstance(row.get("type_corrections"), list):
            type_correction_count += len(row["type_corrections"])
        if status != "ok":
            reason = (row.get("error") or {}).get("kind", status)
            errors[reason] += 1
        predicted = validate_result(document["text"], row) if status == "ok" else {"entities": [], "requirements": []}
        gold = {_entity_key(span) for span in document["entities"]}
        guesses = {_entity_key(span) for span in predicted["entities"]}
        gold_entities.update(kind for kind, _, _ in gold)
        predicted_entities.update(kind for kind, _, _ in guesses)
        matched_entities.update(kind for kind, _, _ in gold & guesses)

        gold_conditions = Counter(map(_requirement_key, document["requirements"]))
        conditions = Counter(map(_requirement_key, predicted["requirements"]))
        gold_requirements += sum(gold_conditions.values())
        predicted_requirements += sum(conditions.values())
        matched_requirements += sum((gold_conditions & conditions).values())
        exact_documents += status == "ok" and gold_conditions == conditions

        gold_spans = Counter(map(_evidence_key, document["requirements"]))
        spans = Counter(map(_evidence_key, predicted["requirements"]))
        gold_evidence += sum(gold_spans.values())
        predicted_evidence += sum(spans.values())
        matched_evidence += sum((gold_spans & spans).values())

        if status in ("ok", "failed") and row.get("latency_ms") is not None:
            latency.append(row["latency_ms"])
        if row.get("device"):
            devices.add(row["device"])
        tokens = row.get("usage") or {}
        models.update(tokens.get("response_models") or ())
        for field in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens",
                      "prompt_cache_miss_tokens", "responses_with_usage", "attempts"):
            if type(tokens.get(field)) is int:
                usage[field] += tokens[field]

    count = len(documents)
    attempted = statuses["ok"] + statuses["failed"]
    return {
        "counts": dict(statuses), "errors": dict(errors), "documents": count, "attempted": attempted,
        "fallback_count": sum(fallback_errors.values()), "fallback_errors": dict(fallback_errors),
        "type_correction_count": type_correction_count,
        "failure_rate": 1.0 - statuses["ok"] / count,
        "micro": _prf(gold_entities.total(), predicted_entities.total(), matched_entities.total()),
        "per_type": {
            kind: _prf(gold_entities[kind], predicted_entities[kind], matched_entities[kind])
            for kind in ENTITY_TYPES
        },
        "requirements": _prf(gold_requirements, predicted_requirements, matched_requirements),
        "requirement_evidence": _prf(gold_evidence, predicted_evidence, matched_evidence),
        "requirements_exact_documents": exact_documents / count,
        "p50_ms": _percentile(latency, 0.50), "p95_ms": _percentile(latency, 0.95),
        "devices": sorted(devices), "models": sorted(models), "usage": dict(usage),
    }


def _group_predictions(documents, rows):
    identifiers = {document["id"] for document in documents}
    grouped = defaultdict(dict)
    for row in rows:
        identifier, engine, variant = row.get("id"), row.get("engine"), row.get("variant")
        if identifier not in identifiers:
            raise ValueError(f"Prediction references unknown document {identifier!r}")
        if not isinstance(engine, str) or not isinstance(variant, str):
            raise ValueError("Prediction requires string engine and variant")
        group = grouped[(engine, variant)]
        if identifier in group:
            raise ValueError(f"Duplicate prediction for {engine}/{variant}/{identifier}")
        group[identifier] = row
    if not grouped:
        raise ValueError("No predictions to evaluate")
    return grouped


def score_predictions(documents: list[dict], rows: Iterable[dict]) -> dict:
    """按路线计算实体、条件语义和条件证据指标。

    Args:
        documents: 带实体与条件标注的文档列表。
        rows: 每条文档的预测结果迭代器。

    Returns:
        以 (engine, variant) 为键的评测结果。

    Raises:
        ValueError: 预测引用未知文档、重复或包含无效结果时。
    """
    grouped = _group_predictions(documents, rows)
    return {route: _score_route(documents, grouped[route]) for route in sorted(grouped)}


