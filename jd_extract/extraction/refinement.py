"""用原文与业务规则复核 DeepSeek 结果中的实体和任职条件。"""

import re

from ..schema import validate_result
from . import rules


_STRICT_HEADING = re.compile(
    r"^(?:岗位门槛|任职门槛|硬性(?:要求|条件)|硬条件|必要条件|必备(?:技能|能力|条件)|最低要求)"
    r"(?=$|[\s】\]」』）)：:])"
)
_HARD_CUE = re.compile(
    rf"{rules.REQUIRED.pattern}|须|(?:应|需)(?:有|满足|达到|提供)|仅限|限于|门槛|前提|(?:必要|硬)条件"
)
_PREFERENCE_CUE = re.compile(rf"{rules.PREFERRED.pattern}|为佳|者佳|尤佳|更优")
_EVIDENCE_CUE = re.compile(r"希望|预期|欢迎|须|需|要求|必备|必需|必须|优先|加分|更佳")
_PLAIN_SKILL = re.compile(r"^(?:熟悉|熟练(?:掌握|使用)|了解|掌握|会(?:使用|用)|能(?:够)?(?:使用|用|以)|懂|擅长)")
_CLAUSE = re.compile(r"[^，,]+")
_EXPERIENCE_WORDS = re.compile(r"[\u3400-\u9fff]+(?:经验|经历|资历)")
_TIME_UNIT = re.compile(r"[年月日周天季载]")


def _contains(outer: dict, inner: dict) -> bool:
    return outer["start"] <= inner["start"] and inner["end"] <= outer["end"]


def _record(actions: list[dict], action: str, span: dict, **details: object) -> None:
    actions.append({
        "action": action, "type": span["type"], "start": span["start"], "end": span["end"], **details,
    })


def _refine_entities(
    entities: list[dict], references: list[dict], actions: list[dict]
) -> tuple[list[dict], list[tuple[dict, dict]]]:
    transversal = {span["start"]: span for span in references if span["type"] == "T"}
    refined, shortened = [], []
    for span in entities:
        quote = span["text"]
        known = transversal.get(span["start"])
        if span["type"] == "T" and known and quote == known["text"] + "能力":
            shortened.append((span, known))
            refined.append(known)
            _record(actions, "trim_entity", span, new_end=known["end"])
        elif (span["type"] == "EXPERIENCE" and _EXPERIENCE_WORDS.fullmatch(quote)
              and not _TIME_UNIT.search(quote)):
            # 年限实体必须有时长。保留含时间单位的证据，交给模型处理规则未覆盖的数量表达。
            _record(actions, "remove_unquantified_experience", span)
        else:
            refined.append(span)
    return refined, shortened


def _sentence_contexts(text: str) -> list[tuple[re.Match[str], str]]:
    contexts = []
    section = ""
    for sentence in rules.SENTENCE_PATTERN.finditer(text):
        heading = sentence[0].lstrip(" \t#*>【[「『（(")
        if _STRICT_HEADING.match(heading):
            section = "strict"
        elif rules.PREFERENCE_HEADING.match(heading):
            section = "preferred"
        elif rules.QUALIFICATION_HEADING.match(heading):
            section = "qualification"
        elif rules.DUTIES_HEADING.match(heading):
            section = ""
        elif heading.rstrip().endswith(("：", ":")) and _HARD_CUE.search(heading):
            section = "strict"
        contexts.append((sentence, section))
    return contexts


def _align_skill_names(
    condition: dict, references: list[dict], shortened: list[tuple[dict, dict]]
) -> dict:
    names = {
        original["text"]: known["text"]
        for original, known in shortened if _contains(condition, original)
    }
    normalized = condition["normalized"]
    revised = {**normalized, "skills": [names.get(name, name) for name in normalized["skills"]]}
    if revised != normalized and any(
        rule["normalized"] == revised and rule["logic"] == condition["logic"]
        for rule in references
    ):
        return {**condition, "normalized": revised}
    return condition


def _has_plain_skill_clause(condition: dict, sentence: re.Match[str]) -> bool:
    for clause in _CLAUSE.finditer(sentence[0]):
        start, end = sentence.start() + clause.start(), sentence.start() + clause.end()
        if start <= condition["start"] and condition["end"] <= end:
            text = clause[0].strip()
            group_markers = (rules.ALTERNATIVE, rules.CONJUNCTION, rules.THRESHOLD)
            return (
                bool(_PLAIN_SKILL.match(text)) and "至少" not in text and "、" not in text
                and not any(pattern.search(text) for pattern in group_markers)
            )
    return False


def _refine_condition(
    text: str,
    condition: dict,
    references: list[dict],
    contexts: list[tuple[re.Match[str], str]],
    shortened: list[tuple[dict, dict]],
    actions: list[dict],
) -> dict | None:
    context = next((
        (sentence, section) for sentence, section in contexts
        if sentence.start() <= condition["start"] and condition["end"] <= sentence.end()
    ), None)
    if context is None:
        return condition
    sentence, section = context
    overlaps = [
        rule for rule in references if rule["type"] == condition["type"]
        and rule["start"] < condition["end"] and condition["start"] < rule["end"]
    ]
    compatible = [
        rule for rule in overlaps if _contains(rule, condition) or _contains(condition, rule)
    ]
    hard = _HARD_CUE.search(sentence[0])
    if condition["type"] == "SKILL":
        if (
            condition["logic"] == "single" and condition["modality"] != "preferred" and not overlaps
            and section not in ("strict", "preferred") and not hard
            and not _PREFERENCE_CUE.search(sentence[0]) and _has_plain_skill_clause(condition, sentence)
        ):
            _record(actions, "remove_unmarked_skill", condition)
            return None
        aligned = _align_skill_names(condition, compatible, shortened)
        if aligned is not condition:
            _record(actions, "align_skill_names", condition)
            condition = aligned

    matches = [
        rule for rule in compatible
        if rule["logic"] == condition["logic"] and rule["normalized"] == condition["normalized"]
    ]
    # 同一语句如果出现硬性措辞，可能有多个条件共享限定语。
    if (
        condition["modality"] == "required" and section not in ("strict", "qualification", "preferred")
        and not hard and matches and all(rule["modality"] == "unspecified" for rule in matches)
    ):
        _record(actions, "relax_requirement_modality", condition,
                previous="required", revised="unspecified")
        condition = {**condition, "modality": "unspecified"}

    if len(matches) == 1:
        rule = matches[0]
        if rule["modality"] == condition["modality"] and _contains(rule, condition):
            prefix = text[rule["start"]:condition["start"]]
            suffix = text[condition["end"]:rule["end"]]
            if not any(mark in prefix for mark in ":：") and _EVIDENCE_CUE.search(f"{prefix} {suffix}"):
                _record(actions, "expand_requirement_evidence", condition,
                        new_start=rule["start"], new_end=rule["end"])
                condition = rule
    return condition


def refine_deepseek_result(text: str, result: dict) -> dict:
    """复核已通过证据校验的模型结果，并记录发生的改动。

    Args:
        text: 原始岗位描述。
        result: 模型结果，可包含调用用量及其他预测元数据。

    Returns:
        保留调用元数据，包含校验后的实体、条件与校正记录的结果。

    Raises:
        ValueError: 模型结果或校正结果不符合抽取契约。
    """
    corrected, type_changes = rules.correct_known_skill_types(text, result)
    references = rules.extract_business(text, corrected["entities"])
    actions = []
    entities, shortened = _refine_entities(corrected["entities"], references["entities"], actions)
    contexts = _sentence_contexts(text)
    requirements = []
    for condition in corrected["requirements"]:
        refined = _refine_condition(
            text, condition, references["requirements"], contexts, shortened, actions
        )
        if refined is not None:
            requirements.append(refined)
    validated = validate_result(text, {"entities": entities, "requirements": requirements})
    return {
        **result,
        **validated,
        "type_corrections": [*(result.get("type_corrections") or []), *type_changes],
        "refinements": [*(result.get("refinements") or []), *actions],
    }
