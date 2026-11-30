from pathlib import Path

import pytest

from jd_extract.documents import read_documents
from jd_extract.evaluation import score_predictions
from jd_extract.rules import correct_known_skill_types, extract_business
from jd_extract.schema import make_span, validate_result


def test_skill_type_correction_requires_exact_span_and_keeps_requirements():
    text = "必须熟悉目标检测并完成模型评估"
    target = text.index("目标检测")
    assess = text.index("模型评估")
    original = {"entities": [make_span(text, "S", target, target + len("目标检测")),
                             make_span(text, "S", assess, assess + len("模型评估"))],
                "requirements": extract_business(text)["requirements"]}
    corrected, changes = correct_known_skill_types(text, original)
    assert [item["type"] for item in corrected["entities"]] == ["K", "S"]
    assert changes == [{"start": target, "end": target + len("目标检测"), "from": "S", "to": "K"}]
    assert original["entities"][0]["type"] == "S"
    assert corrected["requirements"] == original["requirements"]
    partial = {"entities": [make_span(text, "S", target, target + 2)], "requirements": []}
    assert correct_known_skill_types(text, partial)[1] == []


def test_three_demo_cases_keep_evidence_and_requirement_meaning():
    path = Path(__file__).resolve().parents[1] / "data" / "demo.jsonl"
    gold = read_documents(path, labelled=True)
    predictions = [
        {"id": row["id"], "engine": "rules", "variant": "lexicon", "status": "ok", **extract_business(row["text"])}
        for row in gold
    ]
    score = score_predictions(gold, predictions)["rules", "lexicon"]
    assert score["micro"]["f1"] == 1
    assert score["requirements_exact_documents"] == 1
    condition = next(item for item in predictions[0]["requirements"] if item["type"] == "SKILL")
    assert condition["normalized"] == {"skills": ["PyTorch", "TensorFlow"], "open_set": True, "min_count": 1}
    python = [entity for entity in predictions[1]["entities"] if entity["text"] == "Python"]
    assert len(python) == 2 and python[0]["start"] < python[1]["start"]


@pytest.mark.parametrize(("text", "minimum", "maximum", "evidence"), [
    ("超过2年开发经验", 25, None, ["超过2年"]),
    ("不足2年开发经验", None, 23, ["不足2年"]),
    ("1年6个月开发经验", 18, None, ["1年6个月"]),
    ("工作经验2年以上且5年以下", 24, 60, ["2年以上", "5年以下"]),
])
def test_duration_comparators_and_compound_units(text, minimum, maximum, evidence):
    output = extract_business(text)
    assert [item["text"] for item in output["entities"]] == evidence
    assert [item["normalized"] for item in output["requirements"]] == [
        {"min_months": minimum, "max_months": maximum}
    ]


def test_contract_duration_does_not_become_experience():
    assert extract_business("具有开发经验且需签订2年合同") == {"entities": [], "requirements": []}


def test_whitespace_only_model_span_does_not_break_business_extraction():
    text = "熟悉 PyTorch"
    result = extract_business(text, [make_span(text, "K", 2, 3)])
    assert [span["text"] for span in result["entities"]] == ["PyTorch"]


def test_model_span_after_threshold_is_not_an_additional_framework_candidate():
    text = "任职要求：熟悉 PyTorch、TensorFlow 等至少一种主流深度学习框架。"
    after = text.index("主流")
    result = extract_business(text, [make_span(text, "K", after, len(text) - 1)])
    assert result["requirements"][0]["normalized"] == {
        "skills": ["PyTorch", "TensorFlow"], "min_count": 1, "open_set": True,
    }


def test_validation_rejects_bad_offsets_and_unsupported_skill_evidence():
    text = "熟悉 PyTorch"
    with pytest.raises(ValueError, match="source text"):
        validate_result(text, {
            "entities": [{"type": "K", "start": 3, "end": 9, "text": "PyTorch"}], "requirements": [],
        })
    with pytest.raises(ValueError, match="normalized SKILL"):
        validate_result(text, {"entities": [], "requirements": [{
            **make_span(text, "SKILL", 0, len(text)), "modality": "required", "logic": "single",
            "normalized": {"skills": ["TensorFlow"], "min_count": None, "open_set": False},
        }]})
