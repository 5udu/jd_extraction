"""导入并校验 Chinese-SkillSpan Silver B2 与 Gold150 数据。"""

import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile


TYPES = ("L", "K", "S", "T")
GOLD_TYPES = {
    "Language_Skills&Knowledge": "L",
    "knowledge": "K",
    "skills": "S",
    "Tranversial SKills": "T",
}
VERSION = "Chinese-SkillSpan v0.1.3 / Silver B2 and Gold150"
DOI = "https://doi.org/10.5281/zenodo.22698504"
SOURCE_FILES = {
    "train": ("train_b2.jsonl", 2150, "8921e5fc4b89a0fa83bd942f919c3325546b9938e099b6a13e378736b6717d2e"),
    "dev": ("dev_b2.jsonl", 169, "e67a3eb5229b94c6c1b552d5f40ece9ad362197236c20cd66b7f2600c9636fef"),
    "test": ("gold150_test.jsonl", 150, "ca8db0bc386c24543fec845d42ea8e24883eb67b8ce75129ac1768c5c0310fd0"),
}


def _read_release(source: Path) -> dict[str, bytes]:
    """Find the verified files even if the archive has nested release directories."""
    if source.is_dir():
        candidates = {
            split: [path.read_bytes() for path in source.rglob(name) if path.is_file()]
            for split, (name, _, _) in SOURCE_FILES.items()
        }
    else:
        with ZipFile(source) as archive:
            candidates = {
                split: [archive.read(path) for path in archive.infolist()
                        if not path.is_dir() and PurePosixPath(path.filename).name == name]
                for split, (name, _, _) in SOURCE_FILES.items()
            }
    verified = {}
    for split, (name, _, expected) in SOURCE_FILES.items():
        for data in candidates[split]:
            if hashlib.sha256(data).hexdigest() == expected:
                verified[split] = data
                break
        else:
            raise ValueError(f"{source} lacks {name} with SHA-256 {expected}. Obtain {VERSION} at {DOI}.")
    return verified


def _read_rows(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def _entities(text: str, spans: list, *, doccano: bool = False) -> list[dict]:
    entities = []
    previous_end = 0
    for start, end, kind in sorted(spans):
        if doccano:
            kind = GOLD_TYPES.get(kind)
        if kind not in TYPES or type(start) is not int or type(end) is not int:
            raise ValueError(f"Invalid typed span ({start}, {end}, {kind})")
        if not previous_end <= start < end <= len(text):
            raise ValueError(f"Invalid or overlapping offsets [{start}, {end}) for {len(text)} characters")
        entities.append({"type": kind, "start": start, "end": end, "text": text[start:end]})
        previous_end = end
    return entities


def bio_labels(text: str, entities: list[dict]) -> list[str]:
    """将字符区间实体转换为 BIO 标签。

    Args:
        text: 原始文本。
        entities: 已校验且不重叠的实体列表。

    Returns:
        与原文字符位置一一对应的标签列表。
    """
    labels = ["O"] * len(text)
    for entity in entities:
        start, end, kind = entity["start"], entity["end"], entity["type"]
        labels[start] = f"B-{kind}"
        labels[start + 1:end] = [f"I-{kind}"] * (end - start - 1)
    return labels


def _convert(rec: dict, split: str) -> dict:
    if split == "test":
        text = rec["text"]
        return {"id": str(rec["source_id"]).strip(), "text": text,
                "entities": _entities(text, rec["label"], doccano=True)}
    text = rec["sentence"]
    entities = _entities(text, rec["spans"])
    if rec["tokens"] != list(text) or rec["list_of_selection_bio4"] != bio_labels(text, entities):
        raise ValueError(f"Silver BIO labels or token offsets disagree for {rec['id']}")
    return {"id": str(rec["id"]).strip(), "text": text, "entities": entities}


def _check_splits(splits: dict[str, list[dict]]) -> None:
    ids = {}
    texts = {}
    for split, rows in splits.items():
        ids[split] = set()
        texts[split] = set()
        for row in rows:
            if not isinstance(row["id"], str) or not row["id"] or row["id"] in ids[split]:
                raise ValueError(f"Empty, invalid, or duplicate {split} ID {row['id']!r}")
            ids[split].add(row["id"])
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Empty or invalid text for {row['id']!r}")
            texts[split].add(row["text"])
            entities = row["entities"]
            expected = _entities(row["text"], [(span["start"], span["end"], span["type"]) for span in entities])
            if entities != expected:
                raise ValueError(f"Entities disagree with offsets or are out of order for {row['id']!r}")
    if ids["test"] & (ids["train"] | ids["dev"]) or texts["test"] & (texts["train"] | texts["dev"]):
        raise ValueError("Gold150 contains a sentence ID or exact text used for training or selection")
    if ids["train"] & ids["dev"] or texts["train"] & texts["dev"]:
        raise ValueError("Training and development IDs or exact texts overlap")


def prepare_dataset(source: str | Path, output_dir: str | Path) -> dict:
    """校验并转换本地公开数据为训练、验证与诊断 JSONL。

    Args:
        source: 上游发行版 ZIP 或解压目录。
        output_dir: 转换后的文件目录。

    Returns:
        数据来源、文件哈希和各划分规模。

    Raises:
        OSError: 数据文件无法读取或写入。
        ValueError: 哈希、数量、标注或数据隔离校验失败。
    """
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Dataset source does not exist: {source}. Obtain {VERSION} at {DOI}.")
    files = _read_release(source)
    splits = {split: [_convert(row, split) for row in _read_rows(data)] for split, data in files.items()}
    _check_splits(splits)
    manifest = {"dataset": VERSION, "doi": DOI, "splits": {}}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp)
        for split, rows in splits.items():
            source_name, count, digest = SOURCE_FILES[split]
            spans = sum(len(row["entities"]) for row in rows)
            if len(rows) != count or (split == "test" and spans != 663):
                raise ValueError(f"Unexpected {split} split size: {len(rows)} rows, {spans} spans")
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            filename = f"{split}.jsonl"
            (staging / filename).write_bytes(data)
            manifest["splits"][split] = {"rows": count, "spans": spans, "file": filename,
                                         "sha256": hashlib.sha256(data).hexdigest(),
                                         "source_file": source_name, "source_sha256": digest}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in (*[f"{split}.jsonl" for split in splits], "manifest.json"):
            (staging / filename).replace(output_dir / filename)
    return manifest


def load_dataset(dataset_dir: str | Path) -> dict[str, list[dict]]:
    """加载并校验已转换的数据集。

    Args:
        dataset_dir: 包含 train、dev 和 test JSONL 的目录。

    Returns:
        按划分名称索引的样本列表。

    Raises:
        OSError: 数据文件无法读取。
        ValueError: 数据为空、哈希不一致或划分不合法。
    """
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    splits = {}
    for split in SOURCE_FILES:
        path = dataset_dir / f"{split}.jsonl"
        data = path.read_bytes()
        if manifest and hashlib.sha256(data).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Export checksum mismatch for {path}")
        splits[split] = _read_rows(data)
        if not splits[split]:
            raise ValueError(f"Empty split: {path}")
    _check_splits(splits)
    return splits
