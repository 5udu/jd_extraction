"""DeepSeek 结构化抽取、证据回溯和有限重试。"""

import hashlib
import http.client
import json
import math
import os
import time

from ..schema import validate_result
from .prompts import PROMPT_VERSION, PROMPTS


MODEL = "deepseek-flash"
HOST = "api.deepseek.com"
ENDPOINT = "/chat/completions"
_TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)
_ENTITY_FIELDS = {"type", "quote", "occurrence"}
_REQUIREMENT_FIELDS = _ENTITY_FIELDS | {"modality", "logic", "normalized"}
_RETRY_GUIDANCE = {
    "empty_output": "请生成非空 JSON 对象；没有可提取内容时返回两个空数组。",
    "truncated_output": "请使用紧凑 JSON 并确保输出完整结束。",
    "invalid_json": "请返回格式完整且不含重复字段的 JSON 对象。",
    "invalid_fields": "请检查 JSON 字段、取值类型与归一化规则。",
    "invalid_evidence": "请逐字复制原文中的连续片段，并检查出现次数。",
}
class DeepSeekError(RuntimeError):
    """抽取失败时保留类型、HTTP 状态和调用用量。"""

    def __init__(self, kind, message, usage, *, status_code=None):
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.usage = usage
        self.model = usage["requested_model"]
        self.attempts = usage["attempts"]


class _AttemptError(Exception):
    def __init__(self, kind, message, *, retryable=True, status_code=None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code


class _EvidenceError(ValueError):
    """模型引用的证据不存在于输入原文。"""


class _OutputJSONError(ValueError):
    """模型输出不是可解析的严格 JSON。"""


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError("nonstandard JSON constant")


def _load_json(value):
    return json.loads(value, object_pairs_hook=_json_object, parse_constant=_reject_json_constant)


def _dump_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _span_from_quote(text, item, fields):
    if not isinstance(item, dict) or item.keys() != fields:
        raise ValueError("unexpected span fields")
    quote = item["quote"]
    occurrence = item["occurrence"]
    if not isinstance(quote, str) or not quote.strip() or type(occurrence) is not int or occurrence < 1:
        raise ValueError("invalid quote or occurrence")

    start = -1
    for _ in range(occurrence):
        start = text.find(quote, start + 1)
        if start == -1:
            raise _EvidenceError("quote occurrence is absent from the source")

    span = {key: value for key, value in item.items() if key not in {"quote", "occurrence"}}
    return {**span, "start": start, "end": start + len(quote), "text": quote}


def _wire_to_result(text, content):
    try:
        result = _load_json(content)
    except (ValueError, RecursionError):
        raise _OutputJSONError("invalid JSON") from None
    if not isinstance(result, dict) or result.keys() != {"entities", "requirements"}:
        raise ValueError("expected only entities and requirements")
    if any(not isinstance(result[key], list) for key in result):
        raise ValueError("entities and requirements must be arrays")

    entities = [_span_from_quote(text, item, _ENTITY_FIELDS) for item in result["entities"]]
    requirements = [_span_from_quote(text, item, _REQUIREMENT_FIELDS) for item in result["requirements"]]
    return validate_result(text, {"entities": entities, "requirements": requirements})


def _span_to_quote(text, span):
    quote = span["text"]
    occurrence = 1
    start = text.find(quote)
    while start < span["start"]:
        start = text.find(quote, start + 1)
        occurrence += 1
    item = {key: value for key, value in span.items() if key not in {"start", "end", "text"}}
    return {**item, "quote": quote, "occurrence": occurrence}


def _example_messages(examples):
    messages = []
    for example in examples:
        text = example["text"]
        result = validate_result(text, {key: example[key] for key in ("entities", "requirements")})
        wire_result = {
            key: [_span_to_quote(text, span) for span in result[key]]
            for key in ("entities", "requirements")
        }
        messages.extend(
            [
                {"role": "user", "content": _dump_json({"jd": text})},
                {"role": "assistant", "content": _dump_json(wire_result)},
            ]
        )
    return messages


def _post(payload, key, timeout):
    connection = http.client.HTTPSConnection(HOST, timeout=timeout)
    try:
        connection.request(
            "POST",
            ENDPOINT,
            body=_dump_json(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _new_usage(model=MODEL, *, temperature=0, max_tokens=4096, examples_hash=None,
               prompt_version=PROMPT_VERSION, reasoning_effort="none"):
    return {
        "model": model,
        "requested_model": model,
        "prompt_version": prompt_version,
        "temperature": temperature,
        "temperature_applied": reasoning_effort == "none",
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "few_shot_examples_sha256": examples_hash,
        "attempt_max_tokens": [],
        "retry_reasons": [],
        "response_models": [],
        "attempts": 0,
        "responses_with_usage": 0,
        **dict.fromkeys(_TOKEN_FIELDS, 0),
    }


def _collect_usage(usage, response):
    model = response.get("model")
    if isinstance(model, str) and model and model not in usage["response_models"]:
        usage["response_models"].append(model)

    reported = response.get("usage")
    if not isinstance(reported, dict):
        return
    counts = {
        field: reported[field]
        for field in _TOKEN_FIELDS
        if type(reported.get(field)) is int and reported[field] >= 0
    }
    if counts:
        usage["responses_with_usage"] += 1
        for field, count in counts.items():
            usage[field] += count


def _decode_response(text, response):
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _AttemptError("invalid_response", "DeepSeek returned an unexpected response shape.")

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise _AttemptError("truncated_output", "DeepSeek truncated the extraction.")
    if finish_reason == "content_filter":
        raise _AttemptError("content_filter", "DeepSeek filtered the response.", retryable=False)
    if finish_reason in ("insufficient_system_resource", "aborted"):
        raise _AttemptError("interrupted", "DeepSeek interrupted generation.")
    if finish_reason != "stop" or not isinstance(choice.get("message"), dict):
        raise _AttemptError("invalid_response", "DeepSeek returned an unexpected completion.")

    content = choice["message"].get("content")
    if content is None or (isinstance(content, str) and not content.strip()):
        raise _AttemptError("empty_output", "DeepSeek returned empty content.")
    if not isinstance(content, str):
        raise _AttemptError("invalid_response", "DeepSeek returned unexpected content.")

    try:
        return _wire_to_result(text, content)
    except _OutputJSONError:
        raise _AttemptError("invalid_json", "DeepSeek output is not valid JSON.") from None
    except _EvidenceError:
        raise _AttemptError("invalid_evidence", "DeepSeek output contains ungrounded evidence.") from None
    except (ValueError, RecursionError):
        raise _AttemptError("invalid_fields", "DeepSeek output failed field validation.") from None


class DeepSeekExtractor:
    """基于零样本或少样本提示词抽取岗位信息。

    Args:
        prompt_mode: 使用 ``zero`` 或 ``few`` 提示词。
        examples: 少样本模式所需的已标注示例。
        timeout: 单次 HTTP 请求超时时间，单位为秒。
        model: DeepSeek API 模型标识。
        temperature: 生成温度。
        max_tokens: 首次生成的最大 token 数，截断重试时加倍。
        prompt_version: 已注册的提示词版本。
        reasoning_effort: 思考强度，none 表示关闭思考。

    Raises:
        ValueError: 配置不合法或缺少少样本示例。
    """

    def __init__(self, prompt_mode: str = "zero", examples: list[dict] | None = None,
                 timeout: float = 45, *, model: str = MODEL, temperature: float = 0,
                 max_tokens: int = 4096, prompt_version: str = PROMPT_VERSION,
                 reasoning_effort: str = "none"):
        if prompt_mode not in ("zero", "few"):
            raise ValueError("prompt_mode must be zero or few")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        if (not isinstance(model, str) or not model or not model.isprintable()
                or model != model.strip() or any(c.isspace() for c in model)):
            raise ValueError("model must be a non-empty model ID without whitespace")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be finite and between 0 and 2")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if prompt_mode == "few" and not examples:
            raise ValueError("few-shot mode requires labeled examples")
        if not isinstance(prompt_version, str) or prompt_version not in PROMPTS:
            raise ValueError("unknown prompt_version")
        if reasoning_effort not in ("none", "low", "high", "max"):
            raise ValueError("invalid reasoning_effort")

        self.prompt_mode = prompt_mode
        self.timeout = timeout
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_version = prompt_version
        self.reasoning_effort = reasoning_effort
        self._examples = _example_messages(examples) if prompt_mode == "few" else []
        # 对实际发送的示例消息计算哈希，以便比较实验而无需记录原文。
        serialized_examples = json.dumps(self._examples, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self._examples_hash = hashlib.sha256(serialized_examples.encode("utf-8")).hexdigest() if self._examples else None

    def _attempt(self, text, key, usage, previous_kind):
        system_prompt = PROMPTS[self.prompt_version]
        if previous_kind in _RETRY_GUIDANCE:
            system_prompt += "\n" + _RETRY_GUIDANCE[previous_kind]
        payload = {
            "model": self.model,
            "thinking": {"type": "disabled" if self.reasoning_effort == "none" else "enabled"},
            "stream": False,
            "response_format": {"type": "json_object"},
            "max_tokens": self.max_tokens * 2 if previous_kind == "truncated_output" else self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                *self._examples,
                {"role": "user", "content": _dump_json({"jd": text})},
            ],
        }
        if self.reasoning_effort == "none":
            payload["temperature"] = self.temperature
        else:
            payload["reasoning_effort"] = self.reasoning_effort

        usage["attempts"] += 1
        usage["attempt_max_tokens"].append(payload["max_tokens"])
        try:
            status, body = _post(payload, key, self.timeout)
        except TimeoutError:
            raise _AttemptError("timeout", "DeepSeek request timed out.") from None
        except (OSError, http.client.HTTPException):
            raise _AttemptError("network", "DeepSeek connection failed.") from None

        try:
            response = _load_json(body)
        except (ValueError, RecursionError):
            response = None
        if isinstance(response, dict):
            _collect_usage(usage, response)

        if status != 200:
            raise _AttemptError(
                "http_error",
                f"DeepSeek returned HTTP {status}.",
                retryable=status in (408, 429) or 500 <= status <= 599,
                status_code=status,
            )
        if not isinstance(response, dict):
            raise _AttemptError("invalid_response", "DeepSeek returned an invalid JSON response.")

        return _decode_response(text, response)

    def extract(self, text: str) -> dict:
        """抽取实体和任职条件，并返回调用元数据。

        Args:
            text: 原始岗位描述，空白文本返回空结果。

        Returns:
            实体、条件、模型、提示词版本和调用用量。

        Raises:
            ValueError: 输入不是字符串。
            DeepSeekError: 凭证、服务或输出校验失败。
        """
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        usage = _new_usage(self.model, temperature=self.temperature, max_tokens=self.max_tokens,
                           examples_hash=self._examples_hash, prompt_version=self.prompt_version,
                           reasoning_effort=self.reasoning_effort)
        if not text.strip():
            return {"entities": [], "requirements": [], "usage": usage,
                    "model": self.model, "prompt_version": self.prompt_version, "attempts": 0}
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise DeepSeekError("missing_key", "DEEPSEEK_API_KEY is not set.", usage)
        if any(ord(character) < 33 or ord(character) > 126 for character in key):
            raise DeepSeekError("invalid_key", "DEEPSEEK_API_KEY contains invalid characters.", usage)

        previous_kind = None
        for attempt in range(2):
            try:
                result = self._attempt(text, key, usage, previous_kind)
                return {**result, "usage": usage, "model": self.model,
                        "prompt_version": self.prompt_version, "attempts": usage["attempts"]}
            except _AttemptError as error:
                if attempt or not error.retryable:
                    raise DeepSeekError(error.kind, str(error), usage, status_code=error.status_code) from None
                previous_kind = error.kind
                usage["retry_reasons"].append(previous_kind)
                if previous_kind in {"http_error", "network", "timeout", "interrupted"}:
                    time.sleep(0.5)
