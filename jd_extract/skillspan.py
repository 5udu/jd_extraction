"""兼容原公开数据集导入路径。"""

from .data.skillspan import (
    DOI, GOLD_TYPES, SOURCE_FILES, TYPES, VERSION, _check_splits, _convert,
    _entities, _read_release, _read_rows, bio_labels, load_dataset, prepare_dataset,
)
