# DeepSeek 抽取优化实验

## LLM 结果的规则复核

`--refine-with-rules` 在 DeepSeek 输出通过校验后执行本地复核。实体层校正与知识词表区间完全一致的 S 类实体，收紧部分通用能力的边界，并移除无时长的经验实体。条件层对照类型、逻辑、归一化值和证据区间，校正普通资格的强度，过滤缺少资格标记的独立技能条件，并补齐部分原文限定语。段落门槛、共享的硬性措辞及加分标记参与判断。预测通过 `type_corrections` 和 `refinements` 记录改动。

同一批已保存预测在复核前后使用相同评分口径。开发集排除两条固定少样本示例，历史对照集按原有 40 条计分。

| 样本和配置 | 严格实体 F1 | 条件语义 F1 | 条件证据 F1 |
| --- | ---: | ---: | ---: |
| 开发集 18 条，v1 无思考 | 87.21% → 93.57% | 50.49% → 92.63% | 71.84% → 88.42% |
| 开发集 18 条，v2 无思考 | 87.36% → 91.95% | 51.43% → 91.67% | 68.57% → 83.33% |
| 历史对照集 40 条，少样本 | 86.38% → 87.32% | 65.69% → 85.39% | 79.56% → 85.39% |
| 历史对照集 40 条，零样本 | 75.86% → 77.24% | 63.31% → 81.48% | 73.38% → 79.26% |

历史少样本的实体命中数从 184/204 提升到 186/204，条件语义命中数从 90/134 提升到 114/134。职业技能 S 类实体 F1 为 13.95%，仍有明显提升空间。规则复核后，历史少样本仍有 1 条失败，零样本仍有 2 条失败，均按空预测计分。

规则及复核策略使用了开发集。历史回放也用于排查“必要条件”“硬条件”和带引号的门槛标题，因此这批成绩适用于项目自编数据上的诊断。两份业务标注均待人工复核。本次复核沿用原有模型响应和用量记录，没有重新请求 API。

以下命令使用实际抽取入口。规则复核不增加模型请求，新的预测路线带有 `-refined` 后缀，便于和原始路线一起评估。

```powershell
python -m jd_extract extract --engine deepseek --prompt few --refine-with-rules --input data/demo.jsonl --output artifacts/demo-deepseek-refined.jsonl
```

以下命令使用本地已有的预测文件离线复现。把 `--output` 指向新的 JSONL 路径，脚本会输出复核前后的三个 F1 指标和成功、失败计数。

```powershell
python -m scripts.replay_deepseek_refinement --gold data/dev.jsonl --examples data/few_shot.jsonl --predictions artifacts/llm-ab-dev-20261130-network/predictions.jsonl artifacts/llm-ab-v2-none-20261130/predictions.jsonl --output artifacts/llm-refinement-replay-dev.jsonl
python -m scripts.replay_deepseek_refinement --gold data/test.jsonl --predictions artifacts/test-deepseek-live.jsonl --output artifacts/llm-refinement-replay-historical.jsonl
```

## v3 提示词

Chat Completions 请求已通过 `response_format={"type":"json_object"}` 启用 JSON 模式。DeepSeek 在生成内容无法识别为 JSON 时可能返回纯空格，截断时会报告 `finish_reason=length`。抽取器会重试一次，在 `usage.retry_reasons` 记录原因，并校验业务字段、枚举和原文引用。DeepSeek 的 Responses API 还支持用 `text.format` 配置 JSON Schema，可单独验证服务端字段约束。 [JSON Output 文档](https://api-docs.deepseek.com/zh-cn/guides/json_mode/) · [Responses API 文档](https://api-docs.deepseek.com/api/create-response/)

回看下文 18 条开发集的 v1 无思考预测，标注中的 18 条 `unspecified` 条件都被预测为 `required`，其余语义字段匹配。旧的两条少样本示例都带明确门槛。v3 明确区分普通资格、硬门槛和加分项，标注同名实体的不同位置，并用完整的 JSON 示例说明独立的“熟悉 X”只生成实体。新版通过 `--prompt-version jd-extraction-v3` 启用。

`v3-none` 在内置示例之外还发送原来的两条少样本示例，`v3-prompt-only` 仅使用内置示例。两组都关闭思考，并与 v1、v2 在同一份评估数据上比较。模拟测试覆盖了两个评估配置、空输出重试和示例的字段与证据校验。线上准确率、延迟和 token 用量待实测。

## 2026-11-30 开发集对照

使用项目自编的 20 条业务开发 JD，排除与固定 Few-shot 示例相同的 `dev-01`、`dev-10`，剩余 **18 条**参与评测。每组使用相同的两条示例、`deepseek-flash`、最多 4 路并发、`max_tokens=8192`；每组运行一次。四组均成功处理 18 条；v2 两组各有一次重试，原因未记录。无思考组设置温度 0，思考模式下温度不生效。严格实体 F1 要求类型和字符边界均匹配。

| 配置 | 实体 P | 实体 R | 实体 F1 | 条件语义 F1 | P50 延迟 | 输入 / 输出 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1，无思考 | 84.27% | 90.36% | 87.21% | 50.49% | 1.12 秒 | 28,515 / 4,131 |
| v1，Low 思考 | 60.61% | 96.39% | 74.42% | 53.21% | 13.69 秒 | 28,965 / 43,257 |
| v2，无思考 | 83.52% | 91.57% | 87.36% | 51.43% | 1.22 秒 | 32,933 / 4,568 |
| v2，Low 思考 | 66.12% | 96.39% | 78.43% | 51.38% | 16.78 秒 | 33,408 / 55,922 |

延迟为并发情况下逐条请求的端到端耗时，包含重试；token 统计包含重试和思考输出。v2 在无思考模式下的提升很小，Low 在这组数据上的实体 F1 较低且调用成本更高，不能据此断言其他数据或多次运行的结果。DeepSeek 的思考模式参数及温度行为见[官方文档](https://api-docs.deepseek.com/guides/thinking_mode/)。

按开发集的类型错误，试验对与现有业务知识词表 **原文区间完全一致** 的 S 实体改标为 K，保持其他实体与条件不变。对已保存的 v1 无思考预测离线回放，四处类型被修改，实体命中由 75/83 提至 79/83，实体 P/R/F1 为 **88.76% / 95.18% / 91.86%**；条件语义 F1 仍为 50.49%。这是 LLM + 规则结果，词表曾使用业务开发集开发，校正策略也根据这批数据选择，不能视为独立测试成绩。词表不一定能区分同形词在不同上下文中的技能与知识语义，需人工复核。

本次评测预测及指标保存在本地 `artifacts/llm-ab-dev-20261130-network/` 和 `artifacts/llm-ab-v2-none-20261130/`，不随仓库分发。代码中的 `--correct-skill-types` 为可选方案，记录每次校正的区间和原类型；默认关闭。

## 条件抽取的规则回放

使用已保存的 v1 无思考预测和历史 Few-shot 预测。用 `extract_business(text, row["entities"])` 生成规则条件，保留原有实体与失败状态。对照完整替换条件与仅校正强度两种方式。强度校正要求类型、逻辑和归一化值一致、证据区间相互包含，且匹配的规则条件都为 `unspecified`，才把模型的 `required` 降为 `unspecified`。

| 策略 | 开发集语义 F1（18 条） | 历史对照语义 F1（40 条） |
| --- | ---: | ---: |
| 原始预测 | 50.49% | 65.69% |
| 规则替换全部条件 | 95.74% | 72.22% |
| 规则仅校正强度 | 81.55% | 81.02% |

强度校正在历史对照集修正 28 条条件，也把 7 条标为硬门槛的条件降级。条件证据 F1 为 79.56%。完整替换的证据 F1 为 75.40%。两种策略均在现有已标注数据上离线回放，规则曾用开发集设计，历史对照标注待人工复核。

## 历史结果回放

使用 2026-11-26 的 40 条历史 Few-shot 预测，保留当时的模型输出，不再请求 API。回放输出校验失败时使用规则兜底，实体 F1 从 **86.38% 到 86.92%**，条件语义 F1 从 **65.69% 到 65.45%**；有一条历史 `invalid_output` 被兜底。继续应用上述类型校正后，实体 F1 为 **87.38%**，条件语义 F1 仍为 65.45%。

这只是对已存在预测的事后回放，不是新模型调用。历史 `invalid_output` 合并了多种输出错误，不能确定它对应新版错误分类中的哪一项；这份自编数据也早已参与项目实验，不能作为全新独立测试集。`--fallback-rules` 默认关闭，只对模型输出错误启用规则兜底，不掩盖认证、网络和其他服务错误；预测记录保留 `result_source`、`fallback_error` 和模型调用用量，评测报告单独统计兜底数。

## 复现

以下对照会调用 DeepSeek API 并产生费用。密钥通过进程环境变量 `DEEPSEEK_API_KEY` 传入，也可在脚本提示时隐藏输入；不要写入仓库。目录需为空。可通过 `--configs` 选择配置。

```powershell
python -m scripts.evaluate_deepseek_variants --output artifacts/llm-ab-v3 --configs v1-none v2-none v3-none v3-prompt-only
```

补充对照 Low 思考，以及对 v1 预测回放词表校正。

```powershell
python -m scripts.evaluate_deepseek_variants --output artifacts/llm-ab-new --configs v1-none v1-low v2-none v2-low
python -m scripts.replay_skill_type_correction --gold data/dev.jsonl --examples data/few_shot.jsonl --predictions artifacts/llm-ab-new/predictions.jsonl --variant v1-none --output artifacts/llm-ab-new/corrected.jsonl
```

对新 JD 启用 v3 提示词与可选的词表校正、规则兜底。

```powershell
python -m jd_extract extract --engine deepseek --prompt-version jd-extraction-v3 --prompt zero --correct-skill-types --fallback-rules --input data/demo.jsonl --output artifacts/demo-deepseek-optimized.jsonl
```

历史回放可用 `python -m scripts.replay_deepseek_fallback --gold data/test.jsonl --predictions artifacts/test-deepseek-live.jsonl --variant few --output artifacts/fallback-replay-new.jsonl`；输出路径必须不存在。下一步应人工复核 S 类实体并准备未参与开发的业务数据，再重新评估，以判断优化能否泛化。
