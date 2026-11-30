"""验证离线训练所需的数据、掩码和检查点链路。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import torch
import pytest

from jd_extract.data.windows import _Window, _collate
from jd_extract.ner import NerExtractor, train_experiment
from jd_extract.training.experiment import _backbone_hashes


def test_attention_and_loss_masks_have_different_shapes():
    """多子词与填充位置必须区分注意力和参与损失的字符。"""
    windows = [
        _Window(0, 0, 2, [2, 10, 11, 12, 3], [1, 3], [1, 0]),
        _Window(1, 0, 1, [2, 13, 3], [1], [0]),
    ]
    _, attention, _, _, loss_mask = _collate(windows, 0)
    assert torch.equal(attention, torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool))
    assert torch.equal(loss_mask, torch.tensor([[1, 1], [1, 0]], dtype=torch.bool))


def test_training_refuses_existing_output_without_modifying_it(tmp_path):
    """禁止复用非空目录，避免覆盖历史检查点或混入旧诊断结果。"""
    output = tmp_path / "existing"
    output.mkdir()
    previous = output / "metrics.json"
    previous.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="Choose a new output directory"):
        train_experiment(tmp_path / "missing-input", output, device="cpu", smoke=True)
    assert previous.read_text(encoding="utf-8") == "previous"
    assert list(output.iterdir()) == [previous]


def test_local_backbone_sha256_includes_weight_files_and_shards(tmp_path):
    """按实际文件字节记录权重哈希，远程模型名称不伪造文件哈希。"""
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"first")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"second")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert _backbone_hashes(tmp_path) == {
        "model-00001-of-00002.safetensors": hashlib.sha256(b"first").hexdigest(),
        "model-00002-of-00002.safetensors": hashlib.sha256(b"second").hexdigest(),
    }
    assert _backbone_hashes("not-a-local-model") == {}


def test_smoke_trains_and_reloads_without_download(monkeypatch):
    """无上游数据时训练两个随机头、选择并载入模型；测试集不参与评估。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("USE_TF", "0")
    # Windows 的 pytest 临时目录可能超过模型依赖支持的路径长度。
    with TemporaryDirectory(prefix="smoke-", dir=Path.cwd()) as temp:
        root = Path(temp)
        result = train_experiment(root / "missing-input", root / "model", device="cpu", smoke=True)
        assert result["initialization"] == "tiny_random_smoke_encoder"
        weights = root / "model" / "smoke-encoder" / "model.safetensors"
        assert result["backbone_sha256"]["model.safetensors"] == hashlib.sha256(weights.read_bytes()).hexdigest()
        for split in ("train", "dev", "test"):
            fixture = Path(__file__).resolve().parents[1] / "data" / "smoke" / f"{split}.jsonl"
            assert result["dataset_sha256"][split] == hashlib.sha256(fixture.read_bytes()).hexdigest()
        assert result["records"] == {"train": 8, "dev": 4, "test": 4}
        assert set(result["models"]) == {"linear", "crf"}
        assert all("test" not in model for model in result["models"].values())
        assert not list((root / "model").glob("predictions-*.jsonl"))
        for head in ("linear", "crf"):
            assert isinstance(NerExtractor(root / "model" / head, device="cpu").extract("熟悉Python"), list)


def test_single_head_training_can_evaluate_and_reload(monkeypatch):
    """只训练 CRF 时，选择、诊断和加载均不依赖线性头。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("USE_TF", "0")
    with TemporaryDirectory(prefix="smoke-head-", dir=Path.cwd()) as temp:
        root = Path(temp)
        result = train_experiment(root / "unused", root / "model", device="cpu", smoke=True,
                                  head="crf", diagnose_test=True)
        assert set(result["models"]) == {"crf"}
        assert result["selected"] == "crf"
        assert "test" in result["models"]["crf"]
        assert not (root / "model" / "linear").exists()
        assert isinstance(NerExtractor(root / "model", device="cpu").extract("熟悉Python"), list)
