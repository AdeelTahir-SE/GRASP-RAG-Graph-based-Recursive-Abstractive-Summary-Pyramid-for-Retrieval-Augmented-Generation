"""Configuration dataclasses, loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class SegmentConfig:
    max_tokens: int = 200          # split paragraphs longer than this (whitespace words) by sentence
    min_words: int = 5             # paragraphs shorter than this are merged into the previous one


@dataclass
class EncoderConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64


@dataclass
class GraphConfig:
    k_neighbors: int = 5
    use_sim_edges: bool = True


@dataclass
class GNNConfig:
    in_dim: int = 384
    dim: int = 384
    layers: int = 3
    heads: int = 8
    dropout: float = 0.1


@dataclass
class BoundaryConfig:
    hidden: int = 256
    learned: bool = True           # False -> fixed-size grouping (ablation)
    fixed_size: int = 4
    min_children: int = 2
    max_children: int = 6
    max_group_tokens: int = 1000
    singleton_penalty: float = 50.0


@dataclass
class DecoderConfig:
    model_name: str = "facebook/bart-base"
    prefix_len: int = 8
    use_prefix: bool = True        # False -> no GNN prefix (ablation)
    max_input_tokens: int = 1024
    max_target_tokens: int = 256
    num_beams: int = 4
    max_new_tokens: int = 200
    min_new_tokens: int = 20
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.0
    batch_size: int = 8            # groups summarised per generate() call


@dataclass
class DataConfig:
    dataset: str = "ccdv/arxiv-summarization"
    dataset_config: str = "document"
    train_docs: int = 20000
    val_docs: int = 500
    test_docs: int = 200
    boundary_source: str = "synthetic"   # "synthetic" or "markdown"
    boundary_path: str = ""              # JSONL with a "text" field, for boundary_source == "markdown"
    boundary_examples: int = 40000
    max_paragraphs: int = 64             # cap per boundary example / summary example
    synthetic_same_doc_prob: float = 0.5
    min_run: int = 2
    max_run: int = 8
    min_segments: int = 2
    max_segments: int = 6


@dataclass
class TrainConfig:
    output_dir: str = "checkpoints"
    seed: int = 42
    lambda_boundary: float = 0.5
    lr_bart: float = 3e-5
    lr_heads: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    batch_size: int = 4
    boundary_batch_size: int = 16
    grad_accum: int = 4
    mixed_precision: bool = True
    gradient_checkpointing: bool = False
    stage_a_steps: int = 6000      # BART body -> abstract
    stage_b_steps: int = 3000      # GNN + boundary head
    stage_c1_steps: int = 2000     # prefix projection, BART frozen
    stage_c2_steps: int = 4000     # joint fine-tuning
    log_every: int = 50
    save_every: int = 1000


@dataclass
class EvalConfig:
    docs: int = 50
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    bertscore_model: str = "roberta-large"
    run_bertscore: bool = True
    run_nli: bool = True


@dataclass
class GraspConfig:
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    max_levels: int = 12
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


def _update(obj: Any, values: dict) -> None:
    names = {f.name: f for f in fields(obj)}
    for key, value in values.items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update(current, value)
        else:
            setattr(obj, key, value)


def parse_override(text: str) -> dict:
    """Turn 'train.batch_size=8' into {'train': {'batch_size': 8}}."""
    import yaml

    key, _, raw = text.partition("=")
    value = yaml.safe_load(raw)
    out: dict = {}
    node = out
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | dict | None = None) -> GraspConfig:
    cfg = GraspConfig()
    if path:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _update(cfg, data)
    if isinstance(overrides, dict):
        _update(cfg, overrides)
    elif overrides:
        for item in overrides:
            _update(cfg, parse_override(item))
    return cfg


def save_config(cfg: GraspConfig, path: str | Path) -> None:
    import yaml

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
