"""训练和验证线性头、CRF 头或两者。"""

import hashlib
import json
import logging
import platform
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.windows import _collate, _encode, _entities_from_tags
from ..models.constants import BACKBONE, BACKBONE_REVISION, LABELS, MAX_CHARS, OVERLAP, SEED
from ..models.inference import _device, _limit_cpu_threads, _predict, _seed
from ..models.tagger import _Tagger
from ..data.skillspan import TYPES, bio_labels, load_dataset
from .checkpoint import _load_checkpoint, _save_checkpoint, _write_json

LOGGER = logging.getLogger(__name__)


def _backbone_hashes(backbone: str | Path) -> dict[str, str]:
    """记录本地权重及分片索引的 SHA-256；远程模型不读取本地文件。"""
    path = Path(backbone)
    if not path.is_dir():
        return {}
    patterns = ("model*.safetensors", "model.safetensors.index.json",
                "pytorch_model*.bin", "pytorch_model.bin.index.json")
    files = sorted({file for pattern in patterns for file in path.glob(pattern) if file.is_file()})
    hashes = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.name] = digest.hexdigest()
    return hashes


def _typed_scores(rows, predictions):
    counts = {kind: [0, 0, 0] for kind in TYPES}
    for row, predicted in zip(rows, predictions, strict=True):
        for kind, totals in counts.items():
            truth = {(entity["start"], entity["end"]) for entity in row["entities"] if entity["type"] == kind}
            found = {(entity["start"], entity["end"]) for entity in predicted if entity["type"] == kind}
            totals[0] += len(truth & found)
            totals[1] += len(found - truth)
            totals[2] += len(truth - found)

    def metrics(tp, fp, fn):
        return {"precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "tp": tp, "fp": fp, "fn": fn}

    return {**metrics(*(sum(count) for count in zip(*counts.values()))),
            "per_type": {kind: metrics(*count) for kind, count in counts.items()}}

def _evaluate(model, rows, windows, tokenizer, batch_size, device):
    texts = [row["text"] for row in rows]
    tags = _predict(model, texts, windows, pad_id=tokenizer.pad_token_id, batch_size=batch_size, device=device)
    entities = [_entities_from_tags(text, labels) for text, labels in zip(texts, tags)]
    return _typed_scores(rows, entities), entities

def _smoke_encoder(path: Path, rows):
    from transformers import BertConfig, BertModel

    path.mkdir(parents=True, exist_ok=True)
    extra = sorted({char for row in rows for char in row["text"] if not char.isspace()})
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *extra]
    (path / "vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    config = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=4, intermediate_size=64)
    BertModel(config, add_pooling_layer=False).save_pretrained(path)
    return path

def train_experiment(dataset_dir: str | Path, output_dir: str | Path, *, device: str = "auto",
                     smoke: bool = False, backbone: str | Path | None = None,
                     epochs: int | None = None, batch_size: int | None = None,
                     freeze_layers: int = 0, seed: int = SEED, learning_rate: float = 2e-5,
                     diagnose_test: bool = False, head: str = "both") -> dict:
    """训练指定分类头并按验证集实体 F1 选择检查点。

    Args:
        dataset_dir: 已准备的数据集目录；冒烟训练使用仓库内的小样本。
        output_dir: 检查点和实验记录的输出目录。
        device: 运行设备，支持 auto、cpu 和 cuda。
        smoke: 使用随机小模型和自带样本验证流程，不代表模型效果。
        backbone: 预训练模型名称或本地路径；冒烟模式默认随机初始化。
        epochs: 训练轮数；未指定时冒烟模式为 1，正式训练为 3。
        batch_size: 每批窗口数；未指定时冒烟模式为 4，正式训练为 8。
        freeze_layers: 冻结编码器的前几层；大于 0 时也冻结嵌入层。
        seed: 训练随机种子。
        learning_rate: AdamW 初始学习率。
        diagnose_test: 是否显式对历史诊断集运行评估。
        head: 训练的分类头，支持 both、linear 和 crf。

    Returns:
        包含配置、验证指标、模型选择和可选诊断结果的实验记录。

    Raises:
        ValueError: 配置不合法或数据格式不正确时。
    """
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    from transformers.trainer_pt_utils import LengthGroupedSampler

    selected_device = _device("cpu" if smoke and device == "auto" else device)
    _limit_cpu_threads(selected_device)
    _seed(seed, selected_device)
    epochs = (1 if smoke else 3) if epochs is None else epochs
    batch_size = (4 if smoke else 8) if batch_size is None else batch_size
    if epochs < 1 or batch_size < 1 or not 0 < learning_rate < float("inf"):
        raise ValueError("epochs, batch_size and learning_rate must be positive and finite")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if head not in ("both", "linear", "crf"):
        raise ValueError("head must be both, linear or crf")
    heads = ("linear", "crf") if head == "both" else (head,)
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new output directory.")
    data_path = Path(__file__).resolve().parents[2] / "data" / "smoke" if smoke else Path(dataset_dir)
    splits = load_dataset(data_path)

    output.mkdir(parents=True, exist_ok=True)
    initialization = "pretrained"
    if backbone is None:
        if smoke:
            backbone = _smoke_encoder(output / "smoke-encoder", splits["train"])
            initialization = "tiny_random_smoke_encoder"
        else:
            backbone = BACKBONE
    source_options = {"revision": BACKBONE_REVISION} if str(backbone) == BACKBONE else {}
    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True, **source_options)
    config = AutoConfig.from_pretrained(backbone, **source_options)
    if not 0 <= freeze_layers <= config.num_hidden_layers:
        raise ValueError(f"freeze_layers must be between 0 and {config.num_hidden_layers}")
    tokenizer.model_max_length = min(tokenizer.model_max_length, config.max_position_embeddings)
    max_chars, overlap = (64, 16) if smoke else (MAX_CHARS, OVERLAP)
    indices = {key: _encode(tokenizer, [row["text"] for row in rows], max_chars=max_chars, overlap=overlap,
                            labels=[bio_labels(row["text"], row["entities"]) for row in rows] if key == "train" else None)
               for key, rows in splits.items()}

    def collate(windows):
        return _collate(windows, tokenizer.pad_token_id)

    dataset_hashes = {split: hashlib.sha256((data_path / f"{split}.jsonl").read_bytes()).hexdigest()
                      for split in splits}
    result = {"smoke": smoke, "seed": seed, "device": str(selected_device),
              "python": platform.python_version(), "platform": platform.platform(),
              "processor": platform.processor(), "dataset_sha256": dataset_hashes,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "dataset_dir": str(data_path), "diagnose_test": diagnose_test,
              "backbone": str(backbone), "backbone_revision": source_options.get("revision"),
              "backbone_sha256": _backbone_hashes(backbone),
              "initialization": initialization, "epochs": epochs, "frozen_encoder_layers": freeze_layers,
              "batch_size": batch_size, "learning_rate": learning_rate, "max_chars": max_chars, "overlap": overlap,
              "records": {key: len(rows) for key, rows in splits.items()},
              "windows": {key: len(windows) for key, windows in indices.items()}, "models": {}}

    lengths = [len(window.input_ids) for window in indices["train"]]
    for head in heads:
        _seed(seed, selected_device)
        encoder = AutoModel.from_pretrained(backbone, config=config, add_pooling_layer=False, **source_options)
        model = _Tagger(encoder, head).to(selected_device)
        frozen = [encoder.embeddings, *encoder.encoder.layer[:freeze_layers]] if freeze_layers else []
        for layer in frozen:
            layer.requires_grad_(False)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=result["learning_rate"])
        generator = torch.Generator().manual_seed(seed)
        sampler = LengthGroupedSampler(batch_size, lengths=lengths, generator=generator)
        loader = DataLoader(indices["train"], batch_size=batch_size, sampler=sampler, collate_fn=collate)
        steps = epochs * len(loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        best = None
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            for layer in frozen:
                layer.eval()
            losses = []
            started = perf_counter()
            for step, batch in enumerate(loader, 1):
                tokens, attention, first, labels, mask = (tensor.to(selected_device) for tensor in batch)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(model.emissions(tokens, attention, first), labels, mask)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                losses.append(loss.detach())
                if step % 25 == 0 or step == len(loader):
                    LOGGER.info("%s epoch %d/%d, batch %d/%d, elapsed %.1fs",
                                head, epoch, epochs, step, len(loader), perf_counter() - started)
            dev, _ = _evaluate(model, splits["dev"], indices["dev"], tokenizer, batch_size, selected_device)
            progress = {"epoch": epoch, "train_loss": torch.stack(losses).mean().item(), "dev": dev}
            history.append(progress)
            if best is None or dev["f1"] > best["dev"]["f1"]:
                best = progress
                _save_checkpoint(output / head, model, tokenizer, {
                    "format_version": 1, "head": head, "labels": LABELS, "seed": seed,
                    "epoch": epoch, "smoke": smoke, "backbone": str(backbone),
                    "frozen_encoder_layers": freeze_layers,
                    "max_chars": max_chars, "overlap": overlap,
                })
            _write_json(output / f"history-{head}.json", history)

        result["models"][head] = {"selected_epoch": best["epoch"], "dev": best["dev"], "history": history}
        del optimizer, scheduler, model, encoder

    selected = max(heads, key=lambda head: result["models"][head]["dev"]["f1"])
    result["selected"] = selected
    result["model_dir"] = str((output / selected).resolve())
    _write_json(output / "selected_model.json", {"head": selected, "model_dir": selected})
    # 历史诊断集不能参与模型选择；仅在显式启用时运行。
    if diagnose_test:
        for head in heads:
            model, tokenizer, _ = _load_checkpoint(output / head, selected_device)
            test, predictions = _evaluate(model, splits["test"], indices["test"], tokenizer, batch_size, selected_device)
            result["models"][head]["test"] = test
            with (output / f"predictions-{head}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row, entities in zip(splits["test"], predictions):
                    stream.write(json.dumps({"id": row["id"], "entities": entities}, ensure_ascii=False) + "\n")
            del model

    _write_json(output / "metrics.json", result)
    return result

