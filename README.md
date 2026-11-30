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

如只需试验单个模型头，可在训练命令中加入 `--head crf` 或 `--head linear`；不指定时仍训练两个头。训练按验证集 F1 保存各头最佳轮次，并在已训练的头中选择模型。五轮 CRF 的公开验证和业务开发集结果见[后续实验](docs/refactor-experiment.md#全量微调五轮的后续实验)。

## LLM 抽取

在已配置 `DEEPSEEK_API_KEY` 的进程环境中运行，真实调用会产生费用；不需要将密钥写入仓库或命令历史。

```powershell
python -m jd_extract extract --engine deepseek --prompt both --input data/demo.jsonl --output artifacts/demo-deepseek.jsonl
```

可用 `--llm-model`、`--timeout`、`--temperature` 和 `--max-tokens` 调整调用。默认使用 `deepseek-flash`。调用使用 `response_format={"type":"json_object"}` 开启 DeepSeek JSON 模式，程序继续校验业务字段和原文证据。自动化测试使用模拟 HTTP 响应。

预测记录包含提示词版本、温度、输出上限、少样本消息哈希与重试原因。`invalid_json`、`invalid_fields` 和 `invalid_evidence` 分别表示 JSON、字段及证据错误。历史报告中的 `invalid_output` 合并了多种输出错误。

使用 `--prompt-version jd-extraction-v3` 试用新版提示词，重点验证条件强度和技能分组。`--prompt zero` 使用内置示例，`--prompt few` 额外发送来自开发集的少样本示例。

`--reasoning-effort low` 开启 Low 思考，此时温度不生效。`--correct-skill-types` 对词表区间完全匹配的 S 类实体做可追踪的类型校正。`--fallback-rules` 在模型输出校验失败后使用规则兜底并记录来源。对照命令与历史结果见 [DeepSeek 优化实验](docs/llm-optimization.md)。

使用 `--refine-with-rules` 在模型输出通过校验后复核实体、条件强度和原文证据。该选项包含词表类型校正，记录每处改动，并将路线标记为 `few-refined` 或 `zero-refined`。在同一批历史少样本预测上离线回放，严格实体 F1 从 86.38% 提升至 87.32%，条件语义 F1 从 65.69% 提升至 85.39%。[复现命令与结果](docs/llm-optimization.md#llm-结果的规则复核)

```powershell
python -m jd_extract extract --engine deepseek --prompt few --refine-with-rules --input data/demo.jsonl --output artifacts/demo-deepseek-refined.jsonl
```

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
