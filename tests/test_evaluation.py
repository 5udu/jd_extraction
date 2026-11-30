import json
import tempfile
import unittest
from pathlib import Path

from jd_extract.evaluation import analyze_predictions, render_report, score_predictions, write_error_analysis
from jd_extract.schema import make_span


def _skill_document(identifier):
    text = "Python 或 Java"
    return {
        "id": identifier,
        "text": text,
        "entities": [make_span(text, "K", 0, 6), make_span(text, "K", 9, 13)],
        "requirements": [{
            **make_span(text, "SKILL", 0, len(text)),
            "modality": "required",
            "logic": "any",
            "normalized": {"skills": ["Python", "Java"], "min_count": None, "open_set": False},
        }],
    }


def _prediction(document, status="ok", **metadata):
    return {
        "id": document["id"],
        "engine": "deepseek",
        "variant": "zero",
        "status": status,
        "entities": document["entities"],
        "requirements": document["requirements"],
        **metadata,
    }


class EvaluationTests(unittest.TestCase):
    def test_fallback_success_is_reported_separately_from_model_success(self):
        gold = [_skill_document("one")]
        row = _prediction(gold[0], result_source="rules_fallback", fallback_error={"kind": "invalid_json"})
        scores = score_predictions(gold, [row])
        score = scores["deepseek", "zero"]
        self.assertEqual(score["counts"], {"ok": 1})
        self.assertEqual(score["fallback_count"], 1)
        self.assertEqual(score["fallback_errors"], {"invalid_json": 1})
        self.assertIn("1 份使用规则兜底", render_report(scores, dataset_name="dev"))

    def test_type_corrections_are_reported(self):
        gold = [_skill_document("one")]
        row = _prediction(gold[0], type_corrections=[{"start": 0, "end": 6, "from": "S", "to": "K"}])
        scores = score_predictions(gold, [row])
        self.assertEqual(scores["deepseek", "zero"]["type_correction_count"], 1)
        self.assertIn("1 处规则类型校正", render_report(scores, dataset_name="dev"))

    def test_failed_blocked_and_missing_rows_count_in_full_dataset_denominator(self):
        gold = [_skill_document(identifier) for identifier in ("ok", "failed", "blocked", "missing")]
        rows = [
            _prediction(gold[0], latency_ms=10),
            _prediction(gold[1], "failed", latency_ms=50, error={"kind": "timeout"}),
            _prediction(gold[2], "blocked", latency_ms=100, error={"kind": "missing_key"}),
        ]

        score = score_predictions(gold, rows)["deepseek", "zero"]

        self.assertEqual(score["counts"], {"ok": 1, "failed": 1, "blocked": 1, "missing": 1})
        self.assertEqual(score["errors"], {"timeout": 1, "missing_key": 1, "missing": 1})
        self.assertEqual(score["failure_rate"], 0.75)
        self.assertEqual(score["micro"]["gold"], 8)
        self.assertEqual(score["micro"]["matched"], 2)
        self.assertEqual(score["micro"]["recall"], 0.25)
        self.assertEqual(score["requirements"]["f1"], 0.4)
        self.assertEqual(score["requirements_exact_documents"], 0.25)
        self.assertEqual((score["p50_ms"], score["p95_ms"]), (10, 50))

    def test_blocked_only_route_scores_empty_and_marks_no_execution(self):
        gold = [_skill_document("blocked"), _skill_document("missing")]
        rows = [_prediction(gold[0], "blocked", error={"kind": "missing_key"})]

        scores = score_predictions(gold, rows)
        score = scores["deepseek", "zero"]

        self.assertEqual(score["counts"], {"blocked": 1, "missing": 1})
        self.assertEqual(score["failure_rate"], 1.0)
        self.assertEqual(score["micro"]["gold"], 4)
        self.assertEqual(score["micro"]["f1"], 0.0)
        self.assertEqual(score["requirements"]["gold"], 2)
        self.assertIsNone(score["p50_ms"])
        self.assertIsNone(score["p95_ms"])
        self.assertIn("没有可用实测记录", render_report(scores, dataset_name="test.jsonl"))

    def test_requirements_ignore_alternative_order_but_require_matching_modality(self):
        document = _skill_document("order")
        gold = document["requirements"][0]
        normalized = {**gold["normalized"], "skills": ["Java", "Python"]}
        for modality, expected in (("required", 1), ("preferred", 0)):
            with self.subTest(modality=modality):
                predicted = {**gold, "normalized": normalized, "modality": modality}
                row = _prediction(document, requirements=[predicted])
                score = score_predictions([document], [row])["deepseek", "zero"]
                self.assertEqual(score["requirements"]["matched"], expected)
                self.assertEqual(score["requirements_exact_documents"], expected)

    def test_condition_metric_compares_normalized_values_without_evidence_offsets(self):
        text = "具备Python 或 Java，Python 或 Java均可"
        first = text.index("Python")
        second = text.rindex("Python")
        condition = {
            **make_span(text, "SKILL", first, first + len("Python 或 Java")),
            "modality": "required",
            "logic": "any",
            "normalized": {"skills": ["Python", "Java"], "min_count": None, "open_set": False},
        }
        document = {"id": "evidence", "text": text, "entities": [], "requirements": [condition]}
        different_offset = {**condition, **make_span(text, "SKILL", second, second + len("Python 或 Java"))}

        row = _prediction(document, requirements=[different_offset])
        score = score_predictions([document], [row])["deepseek", "zero"]

        self.assertEqual(score["requirements"]["matched"], 1)
        self.assertEqual(score["requirements_exact_documents"], 1.0)
        self.assertEqual(score["requirement_evidence"]["matched"], 0)
        self.assertEqual(score["requirement_evidence"]["f1"], 0)

    def test_evidence_is_separate_from_condition_semantics(self):
        document = _skill_document("evidence-only")
        condition = {**document["requirements"][0], "modality": "preferred"}
        score = score_predictions([document], [_prediction(document, requirements=[condition])])["deepseek", "zero"]
        self.assertEqual(score["requirements"]["matched"], 0)
        self.assertEqual(score["requirement_evidence"]["matched"], 1)
        self.assertIn("证据 F1", render_report({("deepseek", "zero"): score}, dataset_name="test.jsonl"))

    def test_error_analysis_categorizes_and_saves_review_candidates(self):
        text = "Python Java PyTorch Go"
        document = {
            "id": "errors", "text": text, "requirements": [],
            "entities": [make_span(text, "K", 0, 6), make_span(text, "K", 7, 11),
                         make_span(text, "K", 12, 19)],
        }
        row = _prediction(document, entities=[make_span(text, "K", 0, 5),
                                               make_span(text, "S", 7, 11),
                                               make_span(text, "K", 20, 22)])
        records = analyze_predictions([document], [row])
        self.assertEqual({error["kind"] for error in records[0]["errors"]},
                         {"boundary_error", "type_error", "missed", "unmatched_prediction"})
        self.assertTrue(all(error["review_required"] for error in records[0]["errors"]))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "nested" / "errors.jsonl"
            write_error_analysis(records, target)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), records[0])

    def test_error_analysis_preserves_failed_document_as_missed(self):
        document = _skill_document("failed")
        rows = [_prediction(document, "failed")]
        records = analyze_predictions([document], rows)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual([item["kind"] for item in records[0]["errors"]], ["missed", "missed"])

    def test_duplicate_prediction_rejected_for_same_route(self):
        document = _skill_document("duplicate")
        row = _prediction(document)
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            score_predictions([document], [row, row])

    def test_report_uses_reported_usage_and_explicit_prices(self):
        gold = [_skill_document("ok"), _skill_document("failed")]
        first_usage = {
            "attempts": 1, "responses_with_usage": 1, "response_models": ["deepseek-flash"],
            "prompt_tokens": 800, "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 700,
            "completion_tokens": 350, "total_tokens": 1150,
        }
        failed_usage = {
            "attempts": 2, "responses_with_usage": 1, "response_models": ["deepseek-flash"],
            "prompt_tokens": 200, "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 100,
            "completion_tokens": 150, "total_tokens": 350,
        }
        rows = [_prediction(gold[0], usage=first_usage), _prediction(gold[1], "failed", usage=failed_usage)]

        scores = score_predictions(gold, rows)
        score = scores["deepseek", "zero"]
        report = render_report(scores, dataset_name="test.jsonl", prices=(0.1, 1.0, 2.0))

        self.assertEqual(score["models"], ["deepseek-flash"])
        self.assertEqual(score["usage"]["attempts"], 3)
        self.assertEqual(score["usage"]["total_tokens"], 1500)
        self.assertIn("| 3 | 2 | 1000 | 200 | 500 | $0.001820 |", report)
        self.assertNotIn("$0.001820", render_report(scores, dataset_name="test.jsonl"))


if __name__ == "__main__":
    unittest.main()
