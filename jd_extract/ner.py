"""兼容旧版本 NER 导入；新代码按数据、模型和训练模块划分。"""

import re

from .data.windows import _Window, _collate, _encode, _entities_from_tags, _window_offsets
from .models.constants import BACKBONE, BACKBONE_REVISION, LABELS, LABEL_IDS, MAX_CHARS, OVERLAP, SEED
from .models.inference import NerExtractor as _NerExtractor, _device, _limit_cpu_threads, _predict, _seed
from .models.tagger import _CRF, _Tagger
from .training.checkpoint import _load_checkpoint, _save_checkpoint, _write_json
from .training.experiment import _evaluate, _smoke_encoder, _typed_scores, train_experiment


class NerExtractor(_NerExtractor):
    """兼容旧入口，支持加载选出的模型或单个检查点。"""

    def extract(self, text: str) -> list[dict]:
        """提取原文中的技能实体。

        Args:
            text: 原始岗位描述。

        Returns:
            带原文字符偏移的实体列表。
        """
        paragraphs = [match for match in re.finditer(r"[^\r\n]+", text) if match.group().strip()]
        texts = [match.group() for match in paragraphs]
        windows = _encode(self._tokenizer, texts, max_chars=self.metadata["max_chars"], overlap=self.metadata["overlap"])
        tags = _predict(self._model, texts, windows, pad_id=self._tokenizer.pad_token_id,
                        batch_size=16, device=self.device)
        return [entity for match, labels in zip(paragraphs, tags)
                for entity in _entities_from_tags(match.group(), labels, match.start())]
