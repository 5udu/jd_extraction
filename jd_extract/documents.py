"""命令行和评测使用的 UTF-8 文件读写。"""

import json
from collections.abc import Iterator
from pathlib import Path

from .schema import validate_result


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """逐行读取 JSON 对象。

    Args:
        path: UTF-8 JSONL 文件路径。

    Yields:
        每个非空行中的 JSON 对象。

    Raises:
        OSError: 文件不可读。
        ValueError: 行内容不是合法 JSON 对象。
    """
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected a JSON object")
                yield record
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc


def read_documents(path: str | Path, *, labelled: bool = False) -> list[dict]:
    """读取纯文本或 JSONL 文档，必要时校验金标。

    Args:
        path: 输入文件路径。
        labelled: 是否要求并校验实体和条件标注。

    Returns:
        文档对象列表。

    Raises:
        OSError: 文件不可读。
        ValueError: 输入为空、标识重复或字段非法。
    """
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        records = read_jsonl(path)
    elif labelled:
        raise ValueError("Reference data must be JSONL")
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = [{"id": path.stem, "text": stream.read()}]

    documents, seen = [], set()
    for record in records:
        identifier, text = record.get("id"), record.get("text")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError(f"{path}: document IDs must be unique nonempty strings")
        if not isinstance(text, str):
            raise ValueError(f"{path}: document {identifier!r} is missing string text")
        seen.add(identifier)
        if labelled:
            record = {**record, **validate_result(text, record)}
        documents.append(record)
    if not documents:
        raise ValueError(f"No documents in {path}")
    return documents


def write_output(content: str, path: str | Path | None) -> None:
    """写入 UTF-8 文件；未指定路径时写到标准输出。

    Args:
        content: 待写入内容。
        path: 目标文件路径，None 表示标准输出。

    Raises:
        OSError: 文件无法写入。
    """
    if path is None:
        print(content, end="")
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def write_predictions(rows: list[dict], path: str | Path | None = None) -> None:
    """将预测结果写成 JSONL。

    Args:
        rows: 各文档和路线的预测结果。
        path: 目标文件路径，None 表示标准输出。

    Raises:
        OSError: 文件无法写入。
    """
    write_output("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), path)
