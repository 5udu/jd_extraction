"""按字符窗口执行模型预测及原文实体还原。"""

import os
import random
import re
from pathlib import Path
import json

import torch
from torch import nn

from ..data.windows import _collate, _encode, _entities_from_tags
from ..models.constants import LABELS
from ..training.checkpoint import _load_checkpoint

def _device(value: str):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch installation")
    return device

def _limit_cpu_threads(device):
    if device.type == "cpu" and torch.get_num_threads() > 8:
        torch.set_num_threads(8)

def _seed(seed: int, device):
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

@torch.inference_mode()
def _predict(model, texts, windows, *, pad_id, batch_size, device):
    model.eval()
    logits = [torch.empty((len(text), len(LABELS))) for text in texts]
    priorities = [torch.full((len(text),), -1) for text in texts]
    ordered = sorted(windows, key=lambda window: len(window.input_ids))
    for left in range(0, len(ordered), batch_size):
        batch = ordered[left:left + batch_size]
        tokens, attention, first, _, _ = _collate(batch, pad_id)
        emissions = model.emissions(tokens.to(device), attention.to(device), first.to(device)).cpu()
        for index, window in enumerate(batch):
            length = window.end - window.start
            relative = torch.arange(length)
            center_distance = torch.minimum(relative, length - 1 - relative)
            segment = slice(window.start, window.end)
            previous = priorities[window.row][segment]
            replace = center_distance > previous
            logits[window.row][segment][replace] = emissions[index, :length][replace]
            previous[replace] = center_distance[replace]
    decoded = [[] for _ in texts]
    nonempty = [row for row, text in enumerate(texts) if text]
    for left in range(0, len(nonempty), batch_size):
        rows = nonempty[left:left + batch_size]
        lengths = torch.tensor([len(texts[row]) for row in rows])
        padded = nn.utils.rnn.pad_sequence([logits[row] for row in rows], batch_first=True)
        mask = torch.arange(padded.size(1)) < lengths[:, None]
        for row, tags in zip(rows, model.decode(padded.to(device), mask.to(device))):
            decoded[row] = tags
    return decoded

class NerExtractor:
    """从训练目录或单个检查点加载技能实体模型。"""

    def __init__(self, model_dir: str | Path, device: str = "auto") -> None:
        path = Path(model_dir)
        if not (path / "ner.json").is_file():
            selection = path / "selected_model.json"
            if not selection.is_file():
                raise FileNotFoundError(f"Missing NER checkpoint at {path}. Run train first.")
            path = path / json.loads(selection.read_text(encoding="utf-8"))["model_dir"]
        self.device = _device(device)
        _limit_cpu_threads(self.device)
        self._model, self._tokenizer, self.metadata = _load_checkpoint(path, self.device)
        self.variant = self.metadata["head"]

    def extract(self, text: str) -> list[dict]:
        """抽取实体及其在原文中的字符区间。

        Args:
            text: 待处理的岗位文本。

        Returns:
            非重叠的实体列表。
        """
        paragraphs = [match for match in re.finditer(r"[^\r\n]+", text) if match.group().strip()]
        texts = [match.group() for match in paragraphs]
        windows = _encode(self._tokenizer, texts, max_chars=self.metadata["max_chars"], overlap=self.metadata["overlap"])
        tags = _predict(self._model, texts, windows, pad_id=self._tokenizer.pad_token_id,
                        batch_size=16, device=self.device)
        return [entity for match, labels in zip(paragraphs, tags)
                for entity in _entities_from_tags(match.group(), labels, match.start())]

