# 面试演示

先在项目目录运行离线规则演示，输出到 `artifacts/demo-rules.jsonl`：

```powershell
python -m jd_extract extract --engine rules --input data/demo.jsonl --output artifacts/demo-rules.jsonl
```

如果已训练模型且已在环境中配置 DeepSeek 密钥，也可运行以下命令比较 PyTorch、零样本和少样本；真实 API 调用产生费用。

```powershell
python -m jd_extract extract --engine both --prompt both --input data/demo.jsonl --output artifacts/demo.jsonl
```

三个示例的原文和预期证据已经写进 `data/demo.jsonl`。命令展示模型实际输出，下面的预期用于现场逐项核对。

| 案例 | 现场核对内容 |
|---|---|
| `demo-01` 算法工程师 | 定位 `PyTorch`、`TensorFlow` 的各自字符区间。把「等至少一种」表示为 `at_least`、`min_count: 1` 及 `open_set: true`，并保留「3年以上」的原文证据和 36 个月最低值。 |
| `demo-02` 道路巡检图像算法 | 检查重复出现的 `Python` 是否分别定位，核对 24 至 48 个月经验范围，以及 `ONNX Runtime` 的优先条件。 |
| `demo-03` 水族馆语音解说算法 | 核对普通话和英语的共同要求、跨团队沟通的优先条件，以及明确不限的学历、专业和年限字段。 |

历史实验中，`demo-01` 的 CRF 和 DeepSeek 少样本均保留了 `PyTorch` 和 `TensorFlow` 两段证据以及 `min_count: 1`、`open_set: true`。DeepSeek 零样本额外把「深度学习框架」列成候选项。`demo-02` 中 CRF 将「编写评估工具」一并放进任选候选项。预测是当时的运行结果，重构后需要重新运行核对。

演示可先用 `--engine rules` 独立展示业务规则，再比较微调路线识别的 L/K/S/T 语言、知识和能力实体。切换 `--prompt few` 可以展示引入固定示例后的真实变化。对照结果以测试报告的统计为准。
