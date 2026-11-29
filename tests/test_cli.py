import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from jd_extract.cli import main
from jd_extract.schema import make_span


class _FakeNerExtractor:
    def __init__(self, model, *, device):
        self.variant = "fake-model"
        self.device = device

    def extract(self, text):
        start = text.index("Python")
        return [make_span(text, "K", start, start + len("Python"))]


class CliTests(unittest.TestCase):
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
