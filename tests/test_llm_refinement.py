"""验证模型结果复核的改动范围与原文证据。"""

import pytest

from jd_extract.extraction.refinement import refine_deepseek_result
from jd_extract.schema import make_span, validate_result


def _span(text, kind, quote):
    start = text.index(quote)
    return make_span(text, kind, start, start + len(quote))


def _degree(text, quote):
    return {**_span(text, "DEGREE", quote), "modality": "required", "logic": "single",
            "normalized": {"levels": ["bachelor"], "minimum": False, "full_time": None}}


def _skill(text, quote, name):
    return {**_span(text, "SKILL", quote), "modality": "required", "logic": "single",
            "normalized": {"skills": [name], "min_count": None, "open_set": False}}


def test_refinement_corrects_entities_and_qualification_evidence():
    text = "希望具备本科学历。掌握目标检测。要求具备跨团队沟通能力。跨站迁移经验可加分。参与输入检查。"
    result = {
        "entities": [_span(text, kind, quote) for kind, quote in (
            ("DEGREE", "本科"), ("S", "目标检测"), ("T", "跨团队沟通能力"),
            ("EXPERIENCE", "跨站迁移经验"), ("S", "输入检查"),
        )],
        "requirements": [
            _degree(text, "本科学历"), _skill(text, "掌握目标检测", "目标检测"),
            _skill(text, "要求具备跨团队沟通能力", "跨团队沟通能力"),
        ],
        "usage": {"attempts": 1},
    }
    refined = refine_deepseek_result(text, result)

    assert [(s["type"], s["text"]) for s in refined["entities"]] == [
        ("DEGREE", "本科"), ("K", "目标检测"), ("T", "跨团队沟通"), ("S", "输入检查"),
    ]
    degree, skill = refined["requirements"]
    assert (degree["modality"], degree["text"]) == ("unspecified", "希望具备本科学历")
    assert (skill["modality"], skill["normalized"]["skills"]) == ("required", ["跨团队沟通"])
    assert len(refined["type_corrections"]) == 1
    assert {action["action"] for action in refined["refinements"]} == {
        "trim_entity", "remove_unquantified_experience", "relax_requirement_modality",
        "expand_requirement_evidence", "remove_unmarked_skill", "align_skill_names",
    }
    assert refined["usage"] == result["usage"]
    assert result["requirements"][0]["text"] == "本科学历"
    assert result["entities"][1]["type"] == "S"
    assert validate_result(text, refined)["requirements"] == refined["requirements"]
    assert refine_deepseek_result(text, refined) == refined


@pytest.mark.parametrize("text,quote", [
    ("「岗位门槛」熟悉Python。掌握SQL。", "掌握SQL"),
    ("## 必备技能\n了解Python。", "了解Python"),
    ("除了本科学历，还须掌握SQL。", "掌握SQL"),
    ("熟悉Python是必要条件。", "熟悉Python"),
    ("了解Python是硬条件。", "了解Python"),
    ("掌握Python更佳。", "掌握Python"),
    ("熟悉Python和自研工具。", "熟悉Python"),
])
def test_refinement_preserves_possible_skill_constraints(text, quote):
    name = "SQL" if "SQL" in quote else "Python"
    result = {"entities": [_span(text, "K", name)], "requirements": [_skill(text, quote, name)]}
    refined = refine_deepseek_result(text, result)

    assert refined["requirements"][0]["modality"] == "required"
    assert refined["requirements"][0]["normalized"] == result["requirements"][0]["normalized"]


def test_refinement_keeps_shared_required_cue_and_uses_local_evidence_for_repeated_quote():
    text = "除了本科学历，还须掌握SQL。希望具备本科学历。"
    first = _degree(text, "本科学历")
    start = text.rindex("本科学历")
    second = {**first, "start": start, "end": start + len("本科学历")}
    result = {"entities": [], "requirements": [first, second]}
    refined = refine_deepseek_result(text, result)

    assert [(s["text"], s["modality"]) for s in refined["requirements"]] == [
        ("本科学历", "required"), ("希望具备本科学历", "unspecified"),
    ]
    assert refined["requirements"][1]["end"] == second["end"]
