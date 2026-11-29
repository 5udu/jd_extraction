"""字符窗口、分词对齐和批次掩码。"""

from dataclasses import dataclass

import torch

from ..models.constants import LABEL_IDS, LABELS

@dataclass
class _Window:
    row: int
    start: int
    end: int
    input_ids: list[int]
    first_subwords: list[int]
    labels: list[int]

def _window_offsets(length: int, max_chars: int, overlap: int):
    if max_chars <= 0 or not 0 <= overlap < max_chars:
        raise ValueError("Window overlap must be nonnegative and smaller than max_chars")
    for start in range(0, length, max_chars - overlap):
        end = min(start + max_chars, length)
        yield start, end
        if end == length:
            break

def _encode(tokenizer, texts, *, max_chars: int, overlap: int, labels=None):
    """按字符对齐分词结果；每个字符只使用首个子词的编码特征。"""
    windows = [(row, start, end) for row, text in enumerate(texts)
               for start, end in _window_offsets(len(text), max_chars, overlap)]
    if not windows:
        return []
    encoded = tokenizer([list(texts[row][start:end]) for row, start, end in windows],
                        is_split_into_words=True, add_special_tokens=False, verbose=False)
    result = []
    for i, (row, start, end) in enumerate(windows):
        tokens = [[] for _ in range(end - start)]
        for word, token_id in zip(encoded.word_ids(i), encoded["input_ids"][i]):
            tokens[word].append(token_id)
        input_ids = [tokenizer.cls_token_id]
        first_subwords = []
        for pieces in tokens:
            first_subwords.append(len(input_ids))
            input_ids.extend(pieces or [tokenizer.unk_token_id])
        input_ids.append(tokenizer.sep_token_id)
        if len(input_ids) > tokenizer.model_max_length:
            raise ValueError("A character window exceeds the encoder context. Reduce max_chars.")
        tags = labels[row][start:end] if labels is not None else ["O"] * (end - start)
        # 窗口切开实体时，首字符必须作为窗口内的合法 BIO 起点。
        if tags[0].startswith("I-"):
            tags[0] = f"B-{tags[0][2:]}"
        result.append(_Window(row, start, end, input_ids, first_subwords, [LABEL_IDS[tag] for tag in tags]))
    return result

def _collate(windows: list[_Window], pad_id: int):
    """分别构造 token 注意力掩码和有效字符的损失掩码。"""
    token_length = max(len(window.input_ids) for window in windows)
    char_length = max(len(window.labels) for window in windows)

    def stack(name, length, pad):
        rows = [getattr(window, name) for window in windows]
        return torch.tensor([row + [pad] * (length - len(row)) for row in rows], dtype=torch.long)

    tokens = stack("input_ids", token_length, pad_id)
    first = stack("first_subwords", char_length, 0)
    labels = stack("labels", char_length, 0)
    attention_mask = torch.arange(token_length) < torch.tensor([[len(window.input_ids)] for window in windows])
    loss_mask = first.ne(0)
    return tokens, attention_mask, first, labels, loss_mask

def _entities_from_tags(text: str, tag_ids: list[int], origin: int = 0) -> list[dict]:
    """按官方评测口径还原实体，只有 B 标签可以开始一个实体。"""
    entities = []
    start = None
    kind = None
    for pos, tag in enumerate([LABELS[idx] for idx in tag_ids] + ["O"]):
        if start is not None and tag == f"I-{kind}":
            continue
        if start is not None:
            entities.append({"type": kind, "start": origin + start, "end": origin + pos, "text": text[start:pos]})
        start = pos if tag.startswith("B-") else None
        kind = tag[2:] if start is not None else None
    return entities

