"""抽取结果契约，字符下标指向原始 Python 字符串。"""

ENTITY_TYPES = ("L", "K", "S", "T", "DEGREE", "MAJOR", "EXPERIENCE")
REQUIREMENT_TYPES = ("DEGREE", "MAJOR", "EXPERIENCE", "SKILL")
MODALITIES = ("required", "preferred", "unspecified")
LOGICS = ("single", "all", "any", "at_least")
DEGREE_LEVELS = ("high_school", "associate", "bachelor", "master", "doctorate")


def make_span(text: str, kind: str, start: int, end: int) -> dict:
    """生成带原文证据的区间。

    Args:
        text: 原始文本。
        kind: 实体或条件类型。
        start: 起始字符下标。
        end: 结束字符下标，不包含该位置。

    Returns:
        类型、下标与对应原文片段。
    """
    return {"type": kind, "start": start, "end": end, "text": text[start:end]}


def _validated_span(text, value, kinds):
    if not isinstance(value, dict) or value.get("type") not in kinds:
        raise ValueError("Unknown or missing span type")
    start, end = value.get("start"), value.get("end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError("Invalid character interval")
    span = make_span(text, value["type"], start, end)
    if value.get("text") != span["text"] or not span["text"].strip():
        raise ValueError("Span does not match source text")
    return span


def _names(values, allowed=None):
    return (
        isinstance(values, list) and bool(values)
        and all(isinstance(value, str) and value == value.strip() and value for value in values)
        and len({value.casefold() for value in values}) == len(values)
        and (allowed is None or all(value in allowed for value in values))
    )


def _nonnegative(value):
    return value is None or (type(value) is int and value >= 0)


def _validate_normalized(kind, logic, value, evidence):
    if not isinstance(value, dict):
        raise ValueError("Missing normalized requirement")
    if kind == "DEGREE":
        valid = (
            set(value) == {"levels", "minimum", "full_time"}
            and _names(value["levels"], DEGREE_LEVELS) and type(value["minimum"]) is bool
            and (value["full_time"] is None or type(value["full_time"]) is bool)
        )
    elif kind == "MAJOR":
        valid = set(value) == {"majors"} and _names(value["majors"])
        valid = valid and all(name in evidence for name in value["majors"])
    elif kind == "EXPERIENCE":
        if set(value) != {"min_months", "max_months"}:
            raise ValueError("Experience must specify both month bounds")
        minimum, maximum = value["min_months"], value["max_months"]
        valid = (
            _nonnegative(minimum) and _nonnegative(maximum)
            and (minimum is not None or maximum is not None)
            and (minimum is None or maximum is None or minimum <= maximum)
        )
    else:
        valid = (
            set(value) == {"skills", "min_count", "open_set"}
            and _names(value["skills"]) and type(value["open_set"]) is bool
            and all(name in evidence for name in value["skills"])
            and (
                (logic != "at_least" and value["min_count"] is None)
                or (
                    logic == "at_least" and type(value["min_count"]) is int
                    and value["min_count"] > 0
                    and (value["open_set"] or value["min_count"] <= len(value["skills"]))
                )
            )
        )
    if not valid:
        raise ValueError(f"Invalid normalized {kind} requirement")


def validate_result(text: str, result: dict) -> dict:
    """校验并规范化实体和条件列表。

    Args:
        text: 原始岗位文本。
        result: 包含 entities 和 requirements 的抽取结果。

    Returns:
        按字符偏移排序的结果。

    Raises:
        ValueError: 字段、证据、实体重叠或归一化条件不合法。
    """
    if not isinstance(text, str) or not isinstance(result, dict):
        raise ValueError("Expected source text and an extraction object")
    if not all(isinstance(result.get(key), list) for key in ("entities", "requirements")):
        raise ValueError("Expected entities and requirements arrays")

    entities = [_validated_span(text, value, ENTITY_TYPES) for value in result["entities"]]
    entities.sort(key=lambda span: (span["start"], span["end"], span["type"]))
    if any(first["end"] > second["start"] for first, second in zip(entities, entities[1:])):
        raise ValueError("Entity spans must be flat and unique")

    requirements = []
    for value in result["requirements"]:
        requirement = _validated_span(text, value, REQUIREMENT_TYPES)
        modality, logic = value.get("modality"), value.get("logic")
        if modality not in MODALITIES or logic not in LOGICS:
            raise ValueError("Invalid requirement modality or logic")
        normalized = value.get("normalized")
        _validate_normalized(requirement["type"], logic, normalized, requirement["text"])
        requirement.update(modality=modality, logic=logic, normalized=normalized)
        requirements.append(requirement)
    requirements.sort(key=lambda span: (span["start"], span["end"], span["type"]))
    return {"entities": entities, "requirements": requirements}
