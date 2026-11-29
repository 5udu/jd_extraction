"""模型标签和训练默认参数。"""

from ..data.skillspan import TYPES

BACKBONE = "hfl/chinese-roberta-wwm-ext"
BACKBONE_REVISION = "5c58d0b8ec1d9014354d691c538661bf00bfdb44"
LABELS = ["O"] + [f"{prefix}-{kind}" for prefix in ("B", "I") for kind in TYPES]
LABEL_IDS = {label: i for i, label in enumerate(LABELS)}
MAX_CHARS = 128
OVERLAP = 32
SEED = 42
