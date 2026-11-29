"""模型检查点的保存与重载。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..models.constants import LABELS
from ..models.tagger import _Tagger

def _write_json(path: Path, value):
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)

def _save_checkpoint(path: Path, model, tokenizer, metadata):
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as temp:
        staging = Path(temp)
        tokenizer.save_pretrained(staging)
        model.encoder.config.save_pretrained(staging)
        state = {name: param.detach().cpu().contiguous() for name, param in model.state_dict().items()}
        save_file(state, staging / "model.safetensors")
        for file in staging.iterdir():
            file.replace(path / file.name)
    _write_json(path / "ner.json", metadata)

def _load_checkpoint(path: Path, device):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    metadata = json.loads((path / "ner.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1 or metadata.get("labels") != LABELS or metadata.get("head") not in {"linear", "crf"}:
        raise ValueError(f"Unsupported NER checkpoint in {path}")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    encoder = AutoModel.from_config(config, add_pooling_layer=False)
    model = _Tagger(encoder, metadata["head"])
    model.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
    return model.to(device).eval(), tokenizer, metadata

