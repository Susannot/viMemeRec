"""Configuration loader with dotted CLI overrides and work_dir path interpolation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


@dataclass
class PathsConfig:
    context_a_path: str = "/content/drive/MyDrive/ViMemeData/context_A.zip"
    context_b_path: Optional[str] = "/content/drive/MyDrive/ViMemeData/context_B_reviewer_batch_055.zip"
    work_dir: str = "/content/drive/MyDrive/ViMemeRec_Work"
    processed_dir: str = "${work_dir}/processed"
    cache_dir: str = "${work_dir}/cache"
    checkpoints_dir: str = "${work_dir}/checkpoints"
    reports_dir: str = "${work_dir}/reports"
    submissions_dir: str = "${work_dir}/submissions"


@dataclass
class FeaturesConfig:
    vl_model: str = "Qwen/Qwen3-VL-Embedding-8B"
    vl_mrl_dim: int = 2048
    vl_max_image_size: int = 384
    vl_context_prompt: str = (
        "Represent this social media post or comment image for Vietnamese meme reply retrieval."
    )
    vl_meme_prompt: str = (
        "Represent this reaction meme image, including any text or expression, for conversation reply matching."
    )
    vl_batch_size: Optional[int] = None
    vl_checkpoint_every: int = 500
    siglip_model: str = "google/siglip2-so400m-patch14-384"
    siglip_batch_size: int = 64
    siglip_checkpoint_every: int = 1000
    text_model: str = "BAAI/bge-m3"
    text_batch_size: int = 128
    use_optional_ocr: bool = False
    optional_ocr_backend: str = "qwen25vl"


@dataclass
class ModelConfig:
    embed_dim: int = 512
    num_heads: int = 4
    dropout: float = 0.25
    reply_dropout: float = 0.30
    temperature_init: float = 0.07
    temperature_min: float = 0.03
    temperature_max: float = 0.20
    use_pragmatic_head: bool = True
    use_reply_centroid: bool = True


@dataclass
class TrainingConfig:
    epochs: int = 35
    batch_size: int = 256
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-2
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    early_stopping_patience: int = 8
    pragmatic_loss_weight: float = 0.40
    pragmatic_class_weight_power: float = 0.50
    ctx_req_loss_scale: float = 0.50
    logit_adjust_tau: float = 0.50
    dirichlet_alpha: float = 2.0
    num_workers: int = 2


@dataclass
class ScoringConfig:
    c2c_top_k: int = 3
    c2c_knn_neighbors: int = 100
    c2c_knn_temp: float = 0.07
    default_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "dual": 1.0,
            "prag": 0.25,
            "c2c": 1.0,
            "c2c_learned": 0.50,
            "zeroshot": 0.25,
            "pop": 0.40,
        }
    )
    calibrate_on_oof: bool = True
    top_k: int = 20


@dataclass
class SubmissionConfig:
    include_media_prefix: bool = False


@dataclass
class ViMemeConfig:
    seed: int = 42
    n_folds: int = 5
    paths: PathsConfig = field(default_factory=PathsConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    submission: SubmissionConfig = field(default_factory=SubmissionConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "n_folds": self.n_folds,
            "paths": vars(self.paths).copy(),
            "features": vars(self.features).copy(),
            "model": vars(self.model).copy(),
            "training": vars(self.training).copy(),
            "scoring": {
                "c2c_top_k": self.scoring.c2c_top_k,
                "c2c_knn_neighbors": self.scoring.c2c_knn_neighbors,
                "c2c_knn_temp": self.scoring.c2c_knn_temp,
                "default_weights": dict(self.scoring.default_weights),
                "calibrate_on_oof": self.scoring.calibrate_on_oof,
                "top_k": self.scoring.top_k,
            },
            "submission": vars(self.submission).copy(),
        }


def _parse_override_value(raw: str) -> Any:
    lower = raw.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _apply_dotted_override(data: Dict[str, Any], key_path: str, value: Any) -> None:
    parts = key_path.split(".")
    cur = data
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def _resolve_work_dir_paths(paths_dict: Dict[str, Any]) -> Dict[str, Any]:
    resolved = dict(paths_dict)
    work_dir = str(resolved.get("work_dir", "/content/drive/MyDrive/ViMemeRec_Work")).rstrip("/")
    resolved["work_dir"] = work_dir
    for k, v in resolved.items():
        if isinstance(v, str) and "${work_dir}" in v:
            resolved[k] = v.replace("${work_dir}", work_dir)
    return resolved


def load_config(
    config_path: Optional[str | Path] = None,
    overrides: Optional[Iterable[str]] = None,
) -> ViMemeConfig:
    """Load YAML config and apply dotted key=value CLI overrides."""
    raw: Dict[str, Any] = {}
    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
        with cfg_file.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping in {cfg_file}, got {type(loaded)}")
        raw = copy.deepcopy(loaded)

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Override must be key=value, got: {item!r}")
            k, v = item.split("=", 1)
            _apply_dotted_override(raw, k.strip(), _parse_override_value(v.strip()))

    paths_raw = _resolve_work_dir_paths(raw.get("paths", {}))
    features_raw = raw.get("features", {})
    model_raw = raw.get("model", {})
    training_raw = raw.get("training", {})
    scoring_raw = dict(raw.get("scoring", {}))
    submission_raw = raw.get("submission", {})

    if "default_weights" in scoring_raw and isinstance(scoring_raw["default_weights"], dict):
        scoring_raw["default_weights"] = {
            k: float(v) for k, v in scoring_raw["default_weights"].items()
        }

    return ViMemeConfig(
        seed=int(raw.get("seed", 42)),
        n_folds=int(raw.get("n_folds", 5)),
        paths=PathsConfig(**paths_raw),
        features=FeaturesConfig(**features_raw),
        model=ModelConfig(**model_raw),
        training=TrainingConfig(**training_raw),
        scoring=ScoringConfig(**scoring_raw),
        submission=SubmissionConfig(**submission_raw),
    )


def model_slug(model_name: str) -> str:
    """Create a filesystem-safe slug for a HuggingFace model identifier."""
    return (
        model_name.strip()
        .replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
    )
