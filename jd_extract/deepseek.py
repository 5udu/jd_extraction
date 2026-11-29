"""兼容原有 DeepSeek 模块导入路径。"""

import sys

from .extraction import deepseek as _implementation

sys.modules[__name__] = _implementation
