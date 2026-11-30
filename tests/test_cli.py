import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from jd_extract.cli import _extract_with_rules_fallback, main
from jd_extract.deepseek import DeepSeekError
from jd_extract.extraction.prompts import PROMPTS
from jd_extract.schema import make_span


class _FakeNerExtractor:
    def __init__(self, model, *, device):
        self.variant = "fake-model"
        self.device = device

    def extract(self, text):
        start = text.index("Python")
        return [make_span(text, "K", start, start + len("Python"))]


class CliTests(unittest.TestCase):
    def test_output_failure_falls_back_with_source_and_usage(self):
        usage = {"requested_model": "model", "attempts": 2, "prompt_version": "jd-extraction-v1"}

        class FailedExtractor:
            def extract(self, text):
                raise DeepSeekError("invalid_evidence", "invalid", usage)

        result = _extract_with_rules_fallback("熟悉 Python", FailedExtractor())
        self.assertEqual(result["result_source"], "rules_fallback")
        self.assertEqual(result["fallback_error"]["kind"], "invalid_evidence")
        self.assertEqual(result["usage"], usage)
        self.assertEqual(result["entities"][0]["text"], "Python")

    def test_credentials_and_network_errors_do_not_trigger_fallback(self):
        usage = {"requested_model": "model", "attempts": 0, "prompt_version": "jd-extraction-v1"}
        for kind in ("missing_key", "invalid_key", "timeout", "network", "http_error"):
            class FailedExtractor:
                def extract(self, text):
                    raise DeepSeekError(kind, "failed", usage)

            with self.subTest(kind=kind), self.assertRaises(DeepSeekError):
                _extract_with_rules_fallback("熟悉 Python", FailedExtractor())

    def test_cli_retries_invalid_output_then_records_rules_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "jd.txt"
            output = folder / "output.jsonl"
            source.write_text("熟悉 Python", encoding="utf-8")
            reply = {"choices": [{"finish_reason": "stop", "message": {"content": "{"}}]}
            with (patch("jd_extract.deepseek.os.getenv", return_value="test-key"),
                  patch("jd_extract.deepseek._post", return_value=(200, json.dumps(reply).encode()))):
                code = main(["extract", "--engine", "deepseek", "--input", str(source),
                             "--output", str(output), "--fallback-rules"])
            row = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["result_source"], "rules_fallback")
        self.assertEqual(row["fallback_error"]["kind"], "invalid_json")
        self.assertEqual(row["attempts"], 2)
        self.assertEqual(row["entities"][0]["text"], "Python")

    def test_cli_skill_type_correction_preserves_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "jd.txt"
            output = folder / "output.jsonl"
            source.write_text("熟悉目标检测", encoding="utf-8")
            payload = {"entities": [{"type": "S", "quote": "目标检测", "occurrence": 1}], "requirements": []}
            reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}
            with (patch("jd_extract.deepseek.os.getenv", return_value="test-key"),
                  patch("jd_extract.deepseek._post", return_value=(200, json.dumps(reply).encode()))):
                code = main(["extract", "--engine", "deepseek", "--input", str(source),
                             "--output", str(output), "--correct-skill-types"])
            row = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(row["entities"][0]["type"], "K")
        self.assertEqual(row["type_corrections"][0]["from"], "S")

    def test_cli_rule_refinement_is_opt_in_and_uses_one_model_request(self):
        payload = {
            "entities": [{"type": "S", "quote": "目标检测", "occurrence": 1}],
            "requirements": [{
                "type": "SKILL", "quote": "熟悉目标检测", "occurrence": 1,
                "modality": "required", "logic": "single",
                "normalized": {"skills": ["目标检测"], "min_count": None, "open_set": False},
            }],
        }
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "jd.txt"
            output = Path(directory) / "output.jsonl"
            source.write_text("熟悉目标检测", encoding="utf-8")
            args = ["extract", "--engine", "deepseek", "--input", str(source), "--output", str(output)]
            with (patch("jd_extract.deepseek.os.getenv", return_value="test-key"),
                  patch("jd_extract.deepseek._post", return_value=(200, json.dumps(reply).encode())) as post):
                self.assertEqual(main(args), 0)
                original = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(main([*args, "--refine-with-rules", "--correct-skill-types"]), 0)
                refined = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(post.call_count, 2)

        self.assertEqual(original["variant"], "zero")
        self.assertEqual(original["entities"][0]["type"], "S")
        self.assertEqual(original["requirements"][0]["modality"], "required")
        self.assertEqual(refined["variant"], "zero-refined")
        self.assertEqual(refined["entities"][0]["type"], "K")
        self.assertEqual(refined["requirements"], [])
        self.assertEqual(len(refined["type_corrections"]), 1)
        self.assertEqual(refined["refinements"][0]["action"], "remove_unmarked_skill")
        self.assertEqual(refined["usage"], original["usage"])

    def test_cli_v3_prompt_example_passes_json_and_evidence_validation_after_empty_output(self):
        version = "jd-extraction-v3"
        prompt = PROMPTS[version]
        example = prompt.split("\n输入 JSON\n", maxsplit=1)[1]
        input_json, output_json = example.split("\n输出 JSON\n", maxsplit=1)
        text = json.loads(input_json)["jd"]
        replies = [
            (200, json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode())
            for content in ("   ", output_json)
        ]

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "jd.txt"
            output = Path(directory) / "output.jsonl"
            source.write_text(text, encoding="utf-8")
            with (patch("jd_extract.deepseek.os.getenv", return_value="test-key"),
                  patch("jd_extract.deepseek._post", side_effect=replies) as post):
                code = main(["extract", "--engine", "deepseek", "--prompt-version", version,
                             "--input", str(source), "--output", str(output)])
            row = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(code, 0)
        payload = post.call_args_list[0].args[0]
        self.assertEqual(payload["messages"][0]["content"], prompt)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(row["prompt_version"], version)
        self.assertEqual(row["usage"]["retry_reasons"], ["empty_output"])
        self.assertEqual([span["start"] for span in row["entities"] if span["text"] == "Docker"],
                         [text.index("Docker"), text.rindex("Docker")])
        self.assertEqual([(item["text"], item["modality"], item["logic"]) for item in row["requirements"]], [
            ("希望具备本科学历", "unspecified", "single"),
            ("会用Rust或Go", "unspecified", "any"),
            ("必须掌握SQL", "required", "single"),
            ("Docker实践加分", "preferred", "single"),
        ])

    def test_train_passes_single_head_to_training(self):
        fake_ner_module = ModuleType("jd_extract.ner")
        calls = []

        def train_experiment(data, output, **kwargs):
            calls.append((data, output, kwargs))
            return {"selected": kwargs["head"]}

        fake_ner_module.train_experiment = train_experiment
        with patch.dict(sys.modules, {"jd_extract.ner": fake_ner_module}), redirect_stdout(io.StringIO()):
            code = main(["train", "--head", "crf", "--output", "unused"])

        self.assertEqual(code, 0)
        self.assertEqual(calls[0][2]["head"], "crf")

    def test_help_lists_workflow_commands(self):
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as failure:
            main(["--help"])
        self.assertEqual(failure.exception.code, 0)
        for command in ("prepare", "train", "extract", "evaluate"):
            self.assertIn(command, output.getvalue())

    def test_both_routes_read_utf8_bom_and_keep_original_offsets(self):
        source = "🐼\r\nPython"
        expected_start = source.index("Python")
        wire_result = {"entities": [{"type": "K", "quote": "Python", "occurrence": 1}], "requirements": []}
        answer = {
            "model": "deepseek-flash",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(wire_result)}}],
        }
        fake_ner_module = ModuleType("jd_extract.ner")
        fake_ner_module.NerExtractor = _FakeNerExtractor

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            document = folder / "中文 JD.txt"
            document.write_bytes(source.encode("utf-8-sig"))
            examples = folder / "examples.jsonl"
            example = {
                "id": "example", "text": "英语",
                "entities": [make_span("英语", "L", 0, 2)], "requirements": [],
            }
            examples.write_text(json.dumps(example, ensure_ascii=False) + "\n", encoding="utf-8")
            output = folder / "output.jsonl"

            with (
                patch.dict(sys.modules, {"jd_extract.ner": fake_ner_module}),
                patch("jd_extract.deepseek.os.getenv", return_value="test-key"),
                patch("jd_extract.deepseek.http.client.HTTPSConnection") as connect,
            ):
                response = connect.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(answer).encode("utf-8")
                code = main([
                    "extract", "--engine", "both", "--prompt", "both", "--device", "cpu",
                    "--input", str(document), "--examples", str(examples), "--output", str(output),
                ])
                calls = connect.return_value.request.call_args_list

            self.assertEqual(code, 0)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([(row["engine"], row["variant"]) for row in rows],
                         [("nlp", "fake-model"), ("deepseek", "zero"), ("deepseek", "few")])
        for row in rows:
            self.assertEqual(row["id"], "中文 JD")
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["entities"], [make_span(source, "K", expected_start, len(source))])
        payloads = [json.loads(call.kwargs["body"]) for call in calls]
        self.assertEqual([len(item["messages"]) for item in payloads], [2, 4])
        for payload in payloads:
            self.assertEqual(json.loads(payload["messages"][-1]["content"]), {"jd": source})

    def test_blank_document_returns_empty_result_locally(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "blank.txt"
            document.write_bytes(b" \r\n\t")
            output = io.StringIO()
            with (
                redirect_stdout(output),
                patch("jd_extract.deepseek.os.getenv") as getenv,
                patch("jd_extract.deepseek.http.client.HTTPSConnection") as connect,
            ):
                code = main(["extract", "--engine", "deepseek", "--input", str(document)])

        self.assertEqual(code, 0)
        row = json.loads(output.getvalue())
        self.assertEqual(row["status"], "ok")
        self.assertEqual((row["entities"], row["requirements"]), ([], []))
        getenv.assert_not_called()
        connect.assert_not_called()

    def test_invalid_jsonl_returns_reportable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "bad.jsonl"
            document.write_text('\n{"id":"valid","text":"Python"}\n[]\n', encoding="utf-8")
            error = io.StringIO()
            with redirect_stderr(error):
                code = main(["extract", "--engine", "rules", "--input", str(document)])

        self.assertEqual(code, 1)
        self.assertIn("bad.jsonl, line 3", error.getvalue())
        self.assertIn("Expected a JSON object", error.getvalue())

    def test_partial_failure_saves_all_rows_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, output = folder / "input.jsonl", folder / "output.jsonl"
            records = [{"id": "failed", "text": "Python"}, {"id": "blank", "text": " "}]
            source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            with patch("jd_extract.deepseek.os.getenv", return_value=""), redirect_stderr(io.StringIO()):
                code = main(["extract", "--engine", "deepseek", "--input", str(source), "--output", str(output)])
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(code, 1)
        self.assertEqual([row["status"] for row in rows], ["blocked", "ok"])
        self.assertEqual(rows[1]["entities"], [])

    def test_missing_model_writes_failures_for_nonblank_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, output = folder / "input.jsonl", folder / "output.jsonl"
            source.write_text('{"id":"one","text":"Python"}\n{"id":"empty","text":" "}\n', encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                code = main(["extract", "--engine", "nlp", "--model", str(folder / "missing"),
                             "--input", str(source), "--output", str(output)])
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(code, 1)
        self.assertEqual(rows[0]["error"]["kind"], "model_load_error")
        self.assertEqual(rows[1]["status"], "ok")

    def test_rules_demo_generates_report_and_review_records(self):
        source = Path(__file__).resolve().parents[1] / "data" / "demo.jsonl"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            predictions, report, errors = (folder / name for name in ("results.jsonl", "report.md", "errors.jsonl"))
            self.assertEqual(main(["extract", "--engine", "rules", "--input", str(source),
                                   "--output", str(predictions)]), 0)
            self.assertEqual(main(["evaluate", "--gold", str(source), "--predictions", str(predictions),
                                   "--output", str(report), "--errors-output", str(errors)]), 0)
            self.assertIn("证据 F1", report.read_text(encoding="utf-8"))
            self.assertEqual(len(errors.read_text(encoding="utf-8").splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
