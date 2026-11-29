from pathlib import Path

import pytest

from jd_extract.data.skillspan import _check_splits
from jd_extract.documents import read_documents


DATA = Path(__file__).resolve().parents[1] / "data"


def test_development_and_frozen_test_are_disjoint_and_valid():
    development = read_documents(DATA / "dev.jsonl", labelled=True)
    test = read_documents(DATA / "test.jsonl", labelled=True)
    assert len(development) == 20 and len(test) == 40
    for field in ("id", "group", "text"):
        assert {row[field] for row in development}.isdisjoint(row[field] for row in test)
    assert {item["type"] for row in test for item in row["entities"]} == {"L", "K", "S", "T", "DEGREE", "MAJOR", "EXPERIENCE"}
    assert {item["logic"] for row in test for item in row["requirements"]} == {"single", "all", "any", "at_least"}


def test_fixed_prompt_examples_come_from_development():
    development = {row["id"]: row for row in read_documents(DATA / "dev.jsonl", labelled=True)}
    examples = read_documents(DATA / "few_shot.jsonl", labelled=True)
    assert [example["id"] for example in examples] == ["dev-01", "dev-10"]
    assert all(example == development[example["id"]] for example in examples)


def test_training_development_text_leakage_rejected_even_for_distinct_ids():
    splits = {
        "train": [{"id": "train-1", "text": "熟悉Python", "entities": []}],
        "dev": [{"id": "dev-1", "text": "熟悉Python", "entities": []}],
        "test": [{"id": "test-1", "text": "熟悉Java", "entities": []}],
    }
    with pytest.raises(ValueError, match="exact texts overlap"):
        _check_splits(splits)
