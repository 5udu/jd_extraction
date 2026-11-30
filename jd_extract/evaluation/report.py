"""将评测结果渲染为可阅读的 Markdown 报告。"""

def _percent(value):
    return "—" if value is None else f"{value:.1%}"


def _ms(value):
    return "—" if value is None else f"{value:.1f}"


def _cost(usage, prices):
    if not usage.get("responses_with_usage") or prices is None:
        return "—"
    cache, input_price, output = prices
    hits = usage.get("prompt_cache_hit_tokens", 0)
    misses = max(0, usage.get("prompt_tokens", 0) - hits)
    if usage.get("prompt_cache_miss_tokens", 0) > misses:
        misses = usage["prompt_cache_miss_tokens"]
    cost = (cache * hits + input_price * misses + output * usage.get("completion_tokens", 0)) / 1_000_000
    return f"${cost:.6f}"


def render_report(scores: dict, *, dataset_name: str, prices: tuple[float, float, float] | None = None) -> str:
    """渲染各路线的对照报告。

    Args:
        scores: 按抽取路线分组的评测结果。
        dataset_name: 报告中显示的数据集名称。
        prices: 可选的每百万 token 美元费率，依次为缓存命中、未命中及输出。

    Returns:
        Markdown 格式的报告。
    """
    count = next(iter(scores.values()))["documents"]
    lines = [
        "# 中文算法岗位 JD 抽取评测", "", f"数据集 `{dataset_name}`，共 **{count}** 份 JD。", "",
        "实体按类别及原文字符区间严格匹配。每条任职条件按归一化值、逻辑关系和状态完整匹配，"
        "同一条件中的候选项顺序无关。条件证据单独按类型、起点和终点匹配，不检查语义。"
        "失败或缺失的预测按空结果计分；未实际运行的路线的分数不能作为模型效果。", "",
        "| 路线 | 完成数 | 实体 P | 实体 R | 实体 F1 | 条件匹配数/金标数 | 条件 F1 | 证据 P | 证据 R | 证据 F1 | 条件全对的 JD | 失败率 | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (engine, variant), score in scores.items():
        micro = score["micro"] or {}
        conditions = score["requirements"]
        evidence = score.get("requirement_evidence") or {}
        matched = f'{conditions["matched"]}/{conditions["gold"]}' if conditions else "—"
        row = [
            f"`{engine}/{variant}`", f'{score["counts"].get("ok", 0)}/{count}', _percent(micro.get("precision")),
            _percent(micro.get("recall")), _percent(micro.get("f1")), matched,
            _percent(conditions["f1"] if conditions else None), _percent(evidence.get("precision")),
            _percent(evidence.get("recall")), _percent(evidence.get("f1")), _percent(score["requirements_exact_documents"]),
            _percent(score["failure_rate"]), _ms(score["p50_ms"]), _ms(score["p95_ms"]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    for (engine, variant), score in scores.items():
        lines.extend(["", f"## {engine}/{variant}", ""])
        if score["devices"]:
            lines.extend(["运行设备为 " + "、".join(score["devices"]) + "。", ""])
        if score["models"]:
            lines.extend(["API 返回的模型 ID 为 " + "、".join(score["models"]) + "。", ""])
        if score["errors"]:
            details = "、".join(f"`{kind}` {total} 份" for kind, total in sorted(score["errors"].items()))
            lines.extend([f"未成功的记录包括 {details}。", ""])
        if score.get("fallback_count"):
            details = "、".join(f"`{kind}` {total} 份" for kind, total in sorted(score["fallback_errors"].items()))
            lines.extend([f"其中 {score['fallback_count']} 份使用规则兜底，模型输出错误：{details}。", ""])
        if score.get("type_correction_count"):
            lines.extend([f"结果包含 {score['type_correction_count']} 处规则类型校正。", ""])
        if not score.get("attempted", 0):
            lines.extend(["本路线没有可用实测记录，分数仅反映空预测。", ""])
        if score["usage"].get("responses_with_usage"):
            usage = score["usage"]
            lines.extend([
                "| 请求次数 | 含用量的响应 | 输入 token | 缓存命中 token | 输出 token | 按费率折算 |",
                "|---:|---:|---:|---:|---:|---:|",
                f"| {usage.get('attempts', 0)} | {usage['responses_with_usage']} | {usage.get('prompt_tokens', 0)} | "
                f"{usage.get('prompt_cache_hit_tokens', 0)} | {usage.get('completion_tokens', 0)} | {_cost(usage, prices)} |", "",
            ])
        lines.extend(["| 实体类型 | 金标数 | 预测数 | 命中数 | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for kind, item in score["per_type"].items():
            lines.append(
                f"| {kind} | {item['gold']} | {item['predicted']} | {item['matched']} | "
                f"{_percent(item['precision'])} | {_percent(item['recall'])} | {_percent(item['f1'])} |"
            )
    if prices is not None:
        lines.extend(["", f"费用按本次传入的费率计算。每百万 token 缓存命中输入 ${prices[0]:g}、未命中输入 ${prices[1]:g}、输出 ${prices[2]:g}。"])
    return "\n".join(lines).rstrip() + "\n"
