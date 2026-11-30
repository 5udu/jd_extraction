"""抽取明确的任职条件，并与模型实体合并。"""

import re
from decimal import Decimal

from ..schema import make_span, validate_result

DEGREES = {
    "高中": "high_school", "中专": "high_school", "大专": "associate", "专科": "associate",
    "本科": "bachelor", "学士": "bachelor", "硕士": "master", "研究生": "master", "博士": "doctorate",
}
MAJORS = (
    "计算机科学与技术", "计算机科学", "计算机", "软件工程", "人工智能", "数据科学与大数据技术",
    "数据科学", "应用数学", "数学", "统计学", "统计", "电子信息工程", "电子信息", "通信工程",
    "自动化", "控制科学与工程", "信号与信息处理", "信息工程", "运筹学", "生物信息学", "生物信息",
    "机械工程", "工业工程", "电气工程", "农业工程", "海洋科学", "金融工程", "物理学", "语言学",
    "测绘工程", "信息安全", "交通工程",
)
TOOLS = (
    "Python", "PyTorch", "TensorFlow", "JAX", "PaddlePaddle", "Paddle", "MindSpore", "Keras",
    "C++", "CUDA", "Java", "Scala", "SQL", "Rust", "Go", "MATLAB", "scikit-learn", "sklearn",
    "LightGBM", "XGBoost", "CatBoost", "OpenCV", "ONNX", "TensorRT", "OpenVINO", "TFLite",
    "Docker", "Kubernetes", "Spark", "Flink", "Hive", "Kafka", "ElasticSearch", "FAISS", "Milvus",
    "Redis", "Git", "BERT", "RoBERTa", "Transformer", "YOLO", "ViT", "Diffusion", "LoRA", "RAG",
    "LangChain", "Linux", "ROS2", "ROS", "pandas", "NumPy", "MLflow", "Triton", "Prometheus",
    "Ray", "DeepSpeed", "vLLM", "Hugging Face", "Pillow", "Kalman", "Kaldi", "ONNX Runtime",
    "FFmpeg", "Julia", "R", "OR-Tools", "Blender", "Gurobi", "CPLEX", "OCR",
    "学习排序", "语音活动检测", "时间序列分析", "视频理解", "整数规划", "机器学习", "异常检测",
    "回归分析", "图论", "线性代数", "概率统计", "组合优化", "自然语言处理", "运筹优化", "图像检索", "贝叶斯推断",
    "目标检测",
)
LANGUAGES = ("英语", "英文", "汉语", "普通话", "中文", "西班牙语", "德语", "法语", "日语", "韩语")
TRANSVERSAL = ("跨团队沟通", "沟通协作", "快速学习", "团队合作", "问题解决")


def _alternatives(values):
    return "|".join(re.escape(word) for word in sorted(values, key=len, reverse=True))


DEGREE_PATTERN = re.compile(_alternatives(DEGREES))
MAJOR_PATTERN = re.compile(_alternatives(MAJORS))
TOOL_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(?:" + _alternatives(TOOLS) + r")(?![A-Za-z0-9_])", re.I)
LANGUAGE_PATTERN = re.compile(_alternatives(LANGUAGES))
TRANSVERSAL_PATTERN = re.compile(_alternatives(TRANSVERSAL))
NUMBER = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十]+|半)"
UNIT = r"(?:年|个月|月)"
DURATION = re.compile(
    rf"(?P<prefix>不少于|不低于|不超过|超过|大于|不足|不满|少于|小于|至少|至多|满|累计)?\s*(?P<low>{NUMBER})\s*"
    rf"(?P<first_unit>{UNIT})?(?:\s*(?P<separator>[-—–~～至到])\s*(?P<high>{NUMBER})\s*)?"
    rf"(?P<last_unit>{UNIT})?(?:\s*(?:(?P<additional_months>{NUMBER})\s*个月|(?P<half>半)))?"
    rf"\s*(?P<suffix>及以上|及以下|以上|以下|起)?"
)
THRESHOLD = re.compile(
    rf"(?:至少\s*(?:熟练)?(?:掌握|熟悉|会用|具备)?\s*(?P<number>{NUMBER})\s*(?:种|项|门|个)"
    r"|至少(?:熟练)?(?:掌握|熟悉|会用)?(?:其一|任一)|任选其一|任意一种|其一即可|任一即可)"
)
REQUIRED = re.compile(r"必须|必备|必需|为必选|硬性|要求|需要|(?:需|须)(?:掌握|具备|熟悉|能)|最低|不可缺少|方可")
PREFERRED = re.compile(r"优先|加分|更佳")
ALTERNATIVE = re.compile(r"或者|或是|或|二选一|任选|任一")
CONJUNCTION = re.compile(r"以及|并且|同时|和|与|及")
QUALIFICATION_HEADING = re.compile(
    r"^\s*(?:任职要求|任职条件|岗位要求|职责要求|基本条件|基本要求|候选条件|报名条件|资格条件|"
    r"应聘条件|招聘条件|人选条件|门槛|候选人须|资格[：:])"
)
DUTIES_HEADING = re.compile(r"^\s*(?:岗位职责|工作职责|工作内容|职责|主要工作|你将负责|岗位介绍)")
PREFERENCE_HEADING = re.compile(r"^\s*(?:加分项|优先条件|优先考虑)")
SENTENCE_PATTERN = re.compile(r"[^。！？；;\r\n]+")


def _number(value):
    if value == "半":
        return Decimal("0.5")
    if value[0].isdigit():
        return Decimal(value)
    digits = {**dict(zip("零一二三四五六七八九", range(10))), "〇": 0, "两": 2}
    if "十" in value:
        tens, _, units = value.partition("十")
        return Decimal(10 * (digits.get(tens, 1)) + digits.get(units, 0))
    return Decimal("".join(str(digits[char]) for char in value))


def _modality(clause, section):
    if PREFERRED.search(clause) or section == "preferred":
        return "preferred"
    if REQUIRED.search(clause) or section == "required":
        return "required"
    return "unspecified"


def _logic(clause, count):
    if count == 1:
        return "single"
    return "any" if ALTERNATIVE.search(clause) else "all"


def _requirement(text, kind, start, end, modality, logic, normalized):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return {
        **make_span(text, kind, start, end), "modality": modality,
        "logic": logic, "normalized": normalized,
    }


def _unique_names(spans):
    return list({span["text"].casefold(): span["text"] for span in spans}.values())


def _experience(text, start, end, section):
    clause = text[start:end]
    if not re.search(r"经验|经历|资历|从业|工作年限|实习年限", clause):
        return [], []
    if re.search(r"无经验也可|不限经验|经验不限|无需经验", clause):
        return [], []
    bounds, entities = [], []
    for match in DURATION.finditer(clause):
        first_unit = match["first_unit"] or match["last_unit"]
        second_unit = match["last_unit"] or first_unit
        if not first_unit or (match["high"] and not second_unit):
            continue
        if re.match(r"\s*(?:劳动)?(?:合同|租期|保修|保密期|任期|项目周期)", clause[match.end():]):
            continue
        low = _number(match["low"]) * (12 if first_unit == "年" else 1)
        high = _number(match["high"]) * (12 if second_unit == "年" else 1) if match["high"] else None
        if not match["high"] and first_unit == "年":
            if match["additional_months"]:
                low += _number(match["additional_months"])
            elif match["half"]:
                low += 6
        if (high is not None and (high < low or high != int(high))) or low != int(low):
            continue
        minimum = int(low)
        maximum = int(high) if high is not None else None
        if not match["high"]:
            if match["prefix"] in ("不足", "不满", "少于", "小于"):
                minimum, maximum = None, int(low) - 1
            elif match["prefix"] in ("不超过", "至多") or match["suffix"] in ("及以下", "以下"):
                minimum, maximum = None, int(low)
            elif match["prefix"] in ("超过", "大于"):
                minimum = int(low) + 1
        if maximum is not None and maximum < 0:
            continue
        left, right = start + match.start(), start + match.end()
        while text[left].isspace():
            left += 1
        while text[right - 1].isspace():
            right -= 1
        entities.append(make_span(text, "EXPERIENCE", left, right))
        bounds.append((minimum, maximum))

    if len(bounds) == 2 and re.fullmatch(r"\s*(?:且|并且|同时|并)\s*", text[entities[0]["end"]:entities[1]["start"]]):
        lower = [minimum for minimum, _ in bounds if minimum is not None]
        upper = [maximum for _, maximum in bounds if maximum is not None]
        if lower and upper and max(lower) <= min(upper):
            bounds = [(max(lower), min(upper))]
    requirements = [
        _requirement(text, "EXPERIENCE", start, end, _modality(clause, section), "single",
                     {"min_months": minimum, "max_months": maximum})
        for minimum, maximum in bounds
    ]
    return entities, requirements


def _education(text, start, end, section):
    clause = text[start:end]
    entities, requirements = [], []
    degrees = list(DEGREE_PATTERN.finditer(clause))
    if degrees:
        entities.extend(make_span(text, "DEGREE", start + match.start(), start + match.end()) for match in degrees)
        levels = list(dict.fromkeys(DEGREES[match[0]] for match in degrees))
        full_time = None
        if "非全日制" in clause:
            full_time = False
        elif "全日制" in clause or "统招" in clause:
            full_time = True
        requirements.append(_requirement(
            text, "DEGREE", start, end, _modality(clause, section), _logic(clause, len(levels)),
            {"levels": levels, "minimum": bool(re.search(r"以上|[本专]科起|硕士起|博士起|不低于|最低|至少", clause)), "full_time": full_time},
        ))

    if re.search(r"专业|主修|毕业|学位|学科|科班", clause) and not re.search(r"专业不限|不限专业", clause):
        majors = [make_span(text, "MAJOR", start + match.start(), start + match.end()) for match in MAJOR_PATTERN.finditer(clause)]
        if majors:
            entities.extend(majors)
            names = _unique_names(majors)
            logic = "any" if len(names) > 1 and re.search(r"等(?:相关)?专业", clause) else _logic(clause, len(names))
            requirements.append(_requirement(text, "MAJOR", start, end, _modality(clause, section), logic, {"majors": names}))
    return entities, requirements


def _skill_requirement(text, start, end, section, skills):
    clause = text[start:end]
    if not skills or section == "duties":
        return None
    threshold = THRESHOLD.search(clause)
    minimum = None
    if threshold:
        before_threshold = [span for span in skills if span["end"] <= start + threshold.start()]
        if before_threshold:
            skills = before_threshold

    names = _unique_names(skills)
    if threshold:
        if threshold["number"]:
            amount = _number(threshold["number"])
            if amount != int(amount):
                return None
            minimum, logic = int(amount), "at_least"
        elif threshold[0].startswith("至少"):
            minimum, logic = 1, "at_least"
        else:
            logic = "any"
    elif len(names) > 1 and ALTERNATIVE.search(clause):
        logic = "any"
    elif len(names) > 1 and CONJUNCTION.search(clause):
        logic = "all"
    elif REQUIRED.search(clause) or PREFERRED.search(clause) or section == "preferred":
        logic = "all" if len(names) > 1 else "single"
    else:
        return None
    last = max(span["end"] for span in skills)
    open_set = bool(re.match(r"\s*(?:等|之类)", text[last:end]))
    if minimum is not None and (minimum < 1 or minimum > len(names) and not open_set):
        return None
    return _requirement(
        text, "SKILL", start, end, _modality(clause, section), logic,
        {"skills": names, "min_count": minimum, "open_set": open_set},
    )


def _merge_entities(*layers):
    selected = []
    for layer in layers:
        for span in sorted(layer, key=lambda span: (-(span["end"] - span["start"]), span["start"])):
            if not any(span["start"] < other["end"] and other["start"] < span["end"] for other in selected):
                selected.append(span)
    return sorted(selected, key=lambda span: span["start"])


def extract_business(text: str, model_entities: list[dict] | tuple = ()) -> dict:
    """识别业务实体和条件，并合并模型提供的实体。

    Args:
        text: 原始岗位文本。
        model_entities: 可选的模型实体，使用原文字符区间。

    Returns:
        包含 entities 和 requirements 的抽取结果。

    Raises:
        ValueError: 合并后的结果不符合抽取契约。
    """
    business, requirements, clauses = [], [], []
    section = "unspecified"
    for sentence in SENTENCE_PATTERN.finditer(text):
        sentence_text = sentence[0]
        if QUALIFICATION_HEADING.match(sentence_text):
            section = "required"
        elif DUTIES_HEADING.match(sentence_text):
            section = "duties"
        elif PREFERENCE_HEADING.match(sentence_text):
            section = "preferred"
        for phrase in re.finditer(r"[^，,]+(?:[，,]\s*(?:二者|两者|两项|三者|其中)[^，,]+)?", sentence_text):
            left, right = sentence.start() + phrase.start(), sentence.start() + phrase.end()
            clauses.append((left, right, section))
            if section == "duties":
                continue
            for extractor in (_education, _experience):
                new_entities, new_requirements = extractor(text, left, right, section)
                business.extend(new_entities)
                requirements.extend(new_requirements)

    model = [span for span in model_entities if span["text"].strip()]
    known = [make_span(text, "K", match.start(), match.end()) for match in TOOL_PATTERN.finditer(text)]
    known.extend(make_span(text, "L", match.start(), match.end()) for match in LANGUAGE_PATTERN.finditer(text))
    known.extend(make_span(text, "T", match.start(), match.end()) for match in TRANSVERSAL_PATTERN.finditer(text))
    entities = _merge_entities(business, known, model)
    for left, right, section in clauses:
        contained = [
            span for span in entities if span["type"] in ("L", "K", "S", "T")
            and left <= span["start"] and span["end"] <= right
        ]
        condition = _skill_requirement(text, left, right, section, contained)
        if condition is not None:
            requirements.append(condition)
    return validate_result(text, {"entities": entities, "requirements": requirements})


def correct_known_skill_types(text: str, result: dict) -> tuple[dict, list[dict]]:
    """将与业务词表区间完全一致的 S 实体改为 K，并记录类型变化。

    Args:
        text: 原始岗位文本。
        result: 已抽取的实体和条件。

    Returns:
        校正并验证后的结果，以及带区间和原类型的校正记录。
    """
    original = validate_result(text, result)
    knowledge = {(span["start"], span["end"]) for span in extract_business(text)["entities"]
                 if span["type"] == "K"}
    entities, changes = [], []
    for span in original["entities"]:
        if span["type"] == "S" and (span["start"], span["end"]) in knowledge:
            changes.append({"start": span["start"], "end": span["end"], "from": "S", "to": "K"})
            entities.append({**span, "type": "K"})
        else:
            entities.append(span)
    return validate_result(text, {"entities": entities, "requirements": original["requirements"]}), changes
