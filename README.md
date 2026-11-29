# 中文算法岗位 JD 信息抽取

从中文招聘描述中抽取技能、学历、专业和工作年限，并将任职要求转换为带原文证据的结构化数据。项目用于学习和展示数据标注、模型训练、结构化抽取及评测。

例如，「熟悉 PyTorch、TensorFlow 等至少一种主流深度学习框架」包含两个技术实体；对应条件为 `at_least`、`min_count: 1`、`open_set: true`。每条证据保存原文字符区间 `[start, end)`。

## 实现与数据流

```text
JD 文本 / JSONL
    ├─ 规则词表 ──────────────────────────┐
    ├─ 中文 RoBERTa + Linear 或 CRF ─ 规则合并 ├─ 统一结果与原文证据校验 ─ 评测
    └─ DeepSeek 零样本 / 少样本 ────────────┘
```

传统模型训练和诊断关注 L/K/S/T 四类技能实体；在业务 JD 上，学历、专业、年限及任职条件结合规则处理。DeepSeek 直接返回实体、条件和证据引用，再由程序校验。规则单独运行，作为低成本基线。**规则增强后的整体指标不能当作纯模型指标。**

| 模块 | 主要职责 |
| --- | --- |
| `jd_extract/data/`、`skillspan.py` | 公开数据转换、BIO 标签、字符与 token 对齐、窗口及掩码 |
| `jd_extract/models/`、`training/` | 编码器、Linear、CRF、训练、模型选择与检查点 |
| `jd_extract/extraction/` | 规则抽取、DeepSeek 请求、版本化提示词与证据校验 |
| `jd_extract/evaluation/` | 严格实体、条件语义、条件证据、错误案例与报告 |
| `data/` | 自编业务数据、演示及离线冒烟数据 |

## 快速开始：不依赖模型和密钥

使用 Python 3.12，规则和 API 路线仅依赖标准库。以下命令在项目根目录运行：

```powershell
python -m jd_extract extract --engine rules --input data/demo.jsonl --output artifacts/demo-rules.jsonl
python -m jd_extract evaluate --gold data/demo.jsonl --predictions artifacts/demo-rules.jsonl --output artifacts/demo-rules-report.md --errors-output artifacts/demo-errors.jsonl
```

输入支持 UTF-8 文本或 JSONL。JSONL 每行需要唯一 `id` 与 `text`；输出包含 `id`、`engine`、`variant`、`status`、`entities` 和 `requirements`。空白文本返回空数组。批处理中只要有失败，程序写出全部结果后以非零状态退出，需检查每条结果的 `status` 和 `error`。

## 离线冒烟训练

```powershell
python -m pip install -r requirements-model.txt
python -m jd_extract train --smoke --device cpu --output artifacts/ner-smoke
python -m jd_extract extract --engine nlp --model artifacts/ner-smoke --device cpu --input data/demo.jsonl --output artifacts/demo-smoke.jsonl
```

冒烟模式使用仓库中的少量虚构数据和随机初始化的小模型，无需下载公开数据或预训练权重。它只验证训练、保存、加载和推理，**其输出和分数不代表模型效果**。每次训练请使用新的空输出目录，以保留历史检查点并避免混入旧结果。

## 正式训练和业务评测

从 [Chinese-SkillSpan v0.1.3](https://github.com/AlfredJamesLi/chinese-skillspan-benchmark/releases/tag/v0.1.3) 获取原始文件；保存到 `data/local/official`，或将对应发行版 ZIP 传给 `--source`。准备阶段验证文件哈希、条数、标注和划分。预训练编码器使用 [hfl/chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext)，可传本地权重目录。

```powershell
python -m jd_extract prepare --source data/local/official
python -m jd_extract train --device cpu --epochs 1 --batch-size 8 --freeze-layers 0 --output artifacts/ner
python -m jd_extract extract --engine nlp --model artifacts/ner/linear --device cpu --input data/test.jsonl --output artifacts/test-linear.jsonl
python -m jd_extract extract --engine nlp --model artifacts/ner/crf --device cpu --input data/test.jsonl --output artifacts/test-crf.jsonl
python -m jd_extract extract --engine rules --input data/test.jsonl --output artifacts/test-rules.jsonl
python -m jd_extract evaluate --gold data/test.jsonl --predictions artifacts/test-linear.jsonl artifacts/test-crf.jsonl artifacts/test-rules.jsonl --output artifacts/report.md --json-output artifacts/report.json --errors-output artifacts/errors.jsonl
```

两个模型头使用同一数据及预算，按 Silver 验证集严格实体 F1 选择。默认不评估 Gold150；如需用于历史诊断，可在训练命令中显式加入 `--diagnose-test`。Gold150 参与过上游指南制定和本项目多轮诊断，并非未触碰的最终测试集。

## LLM 抽取

在已配置 `DEEPSEEK_API_KEY` 的进程环境中运行，真实调用会产生费用；不需要将密钥写入仓库或命令历史。

```powershell
python -m jd_extract extract --engine deepseek --prompt both --input data/demo.jsonl --output artifacts/demo-deepseek.jsonl
```

可用 `--llm-model`、`--timeout`、`--temperature` 和 `--max-tokens` 调整调用；默认使用 `deepseek-flash`。少样本示例来自业务开发集。API 输出必须通过结构及原文证据校验；校验通过不等于语义一定正确。测试通过模拟 HTTP 运行，不依赖真实 API。

预测记录包含提示词版本、温度、输出上限与少样本消息哈希；`invalid_json`、`invalid_fields` 和 `invalid_evidence` 分别表示 JSON、字段及证据错误。历史报告中的 `invalid_output` 是重构前较粗的分类，不能与新类别直接比较。

## 评测口径与局限

实体要求类型和字符边界完全匹配；条件语义比较类型、归一化值、逻辑和状态，条件证据按类型及字符区间另行评分。失败或缺失样本按空预测计分；错误分析中未匹配预测需要人工判断是否为金标漏标。

自编业务开发集 20 份、历史对照集 40 份，均尚未人工复核；历史对照集已参与过实验，不能当作全新独立测试集。[本次 CPU 实验](docs/refactor-experiment.md)和[重构前历史记录](docs/evaluation.md)均不能代表真实招聘文本效果。来源与发布约束见 [第三方说明](docs/third-party.md)。

## 测试和学习材料

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

- [从一条 JD 理解项目](docs/learning.md)
- [标注与数据规范](docs/annotation.md)
- [历史实验与评测局限](docs/evaluation.md)
- [本次 CPU 实验](docs/refactor-experiment.md)
- [演示案例](docs/demo.md)
- [发布前检查](docs/publishing.md)

项目代码采用 [MIT License](LICENSE)，第三方数据和模型遵循各自许可。
