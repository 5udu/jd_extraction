"""验证离线回放和开发集对照的关键边界。"""

import json
import sys

import pytest

from jd_extract.documents import read_jsonl, write_predictions
from jd_extract.extraction import deepseek
from jd_extract.schema import make_span
from scripts import evaluate_deepseek_variants, replay_deepseek_refinement
from scripts.replay_deepseek_fallback import replay_fallback


def test_fallback_replay_does_not_hide_network_failure():
    document = {"id": "jd", "text": "熟悉 Python"}
    base = {"id": "jd", "status": "failed", "entities": [], "requirements": []}
    rows = [{**base, "error": {"kind": "network"}}, {**base, "error": {"kind": "invalid_output"}}]
    result = replay_fallback([document], rows)
    assert result[0]["status"] == "failed"
    assert result[1]["status"] == "ok"
    assert result[1]["result_source"] == "rules_fallback"
    assert result[1]["fallback_error"]["kind"] == "invalid_output"
    assert result[1]["entities"][0]["text"] == "Python"


def test_experiment_excludes_examples_and_stops_on_preflight_failure(tmp_path, monkeypatch):
    example = {"id": "one", "text": "Python", "entities": [], "requirements": []}
    target = {"id": "two", "text": "Java", "entities": [], "requirements": []}
    data = tmp_path / "dev.jsonl"
    examples = tmp_path / "examples.jsonl"
    output = tmp_path / "experiment"
    data.write_text("\n".join(json.dumps(x) for x in (example, target)) + "\n", encoding="utf-8")
    examples.write_text(json.dumps(example) + "\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    class FakeExtractor:
        def extract(self, text):
            return {}

    monkeypatch.setattr(evaluate_deepseek_variants, "DeepSeekExtractor", lambda **kwargs: FakeExtractor())

    def fail_preflight(document, engine, variant, device, processor):
        assert document["id"] == "two"
        return {"id": document["id"], "engine": engine, "variant": variant, "status": "failed",
                "error": {"kind": "network"}}, None

    monkeypatch.setattr(evaluate_deepseek_variants, "_prediction", fail_preflight)
    monkeypatch.setattr(sys, "argv", ["experiment", "--data", str(data), "--examples", str(examples),
                                     "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        evaluate_deepseek_variants.main()
    assert error.value.code == 1
    assert json.loads((output / "run.json").read_text(encoding="utf-8"))["evaluated_ids"] == ["two"]
    assert len((output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert "test-key" not in (output / "run.json").read_text(encoding="utf-8")


def test_v3_configs_evaluate_same_documents_with_and_without_external_examples(tmp_path, monkeypatch):
    example = {"id": "example", "text": "Python", "entities": [], "requirements": []}
    target = {"id": "target", "text": "Java", "entities": [], "requirements": []}
    data = tmp_path / "dev.jsonl"
    examples = tmp_path / "examples.jsonl"
    output = tmp_path / "experiment"
    data.write_text("\n".join(json.dumps(row) for row in (example, target)) + "\n", encoding="utf-8")
    examples.write_text(json.dumps(example) + "\n", encoding="utf-8")
    requests = []

    def mock_post(payload, key, timeout):
        requests.append(payload)
        content = json.dumps({"entities": [], "requirements": []})
        response = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        return 200, json.dumps(response).encode()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(deepseek, "_post", mock_post)
    monkeypatch.setattr(sys, "argv", ["experiment", "--data", str(data), "--examples", str(examples),
                                     "--output", str(output), "--configs", "v3-none", "v3-prompt-only"])
    evaluate_deepseek_variants.main()

    few_shot, prompt_only = requests
    assert [message["role"] for message in few_shot["messages"]] == ["system", "user", "assistant", "user"]
    assert prompt_only["messages"] == [few_shot["messages"][0], few_shot["messages"][-1]]
    assert json.loads(prompt_only["messages"][-1]["content"]) == {"jd": target["text"]}
    scores = json.loads((output / "scores.json").read_text(encoding="utf-8"))
    assert set(scores) == {"deepseek/v3-none", "deepseek/v3-prompt-only"}
    assert all(score["counts"] == {"ok": 1} for score in scores.values())


def test_refinement_replay_excludes_examples_and_preserves_prediction_status(tmp_path, monkeypatch, capsys):
    text = "熟悉目标检测。"
    expected = make_span(text, "K", 2, 6)
    gold = tmp_path / "gold.jsonl"
    examples = tmp_path / "examples.jsonl"
    predictions = tmp_path / "pred.jsonl"
    output = tmp_path / "replayed.jsonl"
    example = {"id": "example", "text": "熟悉 Python。", "entities": [], "requirements": []}
    write_predictions([example], examples)
    write_predictions([
        {**example, "id": "same-text"},
        {"id": "ok", "text": text, "entities": [expected], "requirements": []},
        {"id": "blocked", "text": "熟悉 SQL。", "entities": [], "requirements": []},
        {"id": "fallback", "text": "熟悉 Go。", "entities": [], "requirements": []},
    ], gold)
    empty = {"engine": "deepseek", "variant": "few", "status": "ok", "entities": [], "requirements": []}
    blocked = {**empty, "id": "blocked", "status": "blocked", "error": {"kind": "missing_key"}}
    fallback = {**empty, "id": "fallback", "result_source": "rules_fallback",
                "fallback_error": {"kind": "invalid_json"}}
    write_predictions([
        {**empty, "id": "same-text"},
        {**empty, "id": "ok", "entities": [{**expected, "type": "S"}]},
        blocked,
        fallback,
    ], predictions)
    monkeypatch.setattr(sys, "argv", ["replay", "--gold", str(gold), "--examples", str(examples),
                                     "--predictions", str(predictions), "--output", str(output)])
    replay_deepseek_refinement.main()

    ok, blocked_after, fallback_after = read_jsonl(output)
    assert ok["entities"] == [expected]
    assert ok["variant"] == "few-refined"
    assert blocked_after == {**blocked, "variant": "few-refined"}
    assert fallback_after == {**fallback, "variant": "few-refined"}
    comparison = json.loads(capsys.readouterr().out)["few"]
    assert comparison["before"]["micro"]["f1"] == 0
    assert comparison["after"]["micro"]["f1"] == 1
