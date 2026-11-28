"""Configuration dataclasses, YAML I/O, device selection and global seeding.

Every script and notebook goes through :func:`get_device` so the code runs unchanged on the
RTX 3080 (``cuda:0``) and on CPU-only laptops (automatic fallback).
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from decam_snia import seed_everything  # re-export

__all__ = [
    "Paths", "RNNConfig", "TransformerConfig", "SSLConfig", "FinetuneConfig", "XGBConfig", "EvalConfig",
    "ExperimentConfig", "get_device", "seed_everything", "save_config", "load_config", "repo_root",
    "amp_dtype", "free_cuda",
]


def repo_root() -> Path:
    """Repository root (directory containing ``pyproject.toml``)."""
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


@dataclass
class Paths:
    root: Path = field(default_factory=repo_root)

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def catalog(self) -> Path:
        return self.processed / "catalog.parquet"

    @property
    def cache(self) -> Path:
        return self.processed / "sequences_cache.pt"

    @property
    def sim_catalog(self) -> Path:
        return self.processed / "sim_sample_catalog.parquet"

    @property
    def sim_lightcurves(self) -> Path:
        return self.processed / "sim_sample_lightcurves.parquet"

    def art(self, *parts: str) -> Path:
        p = self.artifacts.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@dataclass
class RNNConfig:
    variant: str = "baseline"          # baseline | mcdropout | bbb
    rnn_type: str = "gru"
    hidden_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.05              # inter-layer dropout (baseline)
    locked_dropout: float = 0.15       # MC-Dropout p
    normalization: str = "cosmo_quantile"
    regime: str = "phot_only"
    max_steps: int = 128
    num_classes: int = 2
    # BBB prior (Blundell+15 / SuperNNova defaults)
    pi: float = 0.75
    log_sigma1: float = -1.0
    log_sigma2: float = -7.0
    rho_init: float = -3.0
    kl_beta: float = 1.0
    kl_warmup_epochs: int = 5


@dataclass
class TransformerConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dim_ff: int = 512
    dropout: float = 0.1
    n_freq: int = 16
    p_min: float = 0.5
    p_max: float = 500.0
    d_latent: int = 64
    n_feat: int = 5
    n_gobs: int = 12
    max_len: int = 256
    num_classes: int = 2
    use_global_scale: bool = True
    band_pool: bool = False


@dataclass
class SSLConfig:
    mask_ratio: float = 0.30
    epochs: int = 60
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    min_lr: float = 1e-5
    loss_type: str = "huber"           # huber | gaussian_nll
    huber_delta: float = 0.5
    anchor_jitter_days: float = 5.0
    holdout_frac: float = 0.10         # deterministic SSL-val subset *inside Train*
    num_workers: int = 4


@dataclass
class FinetuneConfig:
    backbone_lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 2e-2
    dropout: float = 0.20
    epochs: int = 40
    patience: int = 10
    batch_size: int = 64
    n_folds: int = 5
    mc_samples: int = 20
    anchor_jitter_days: float = 5.0


@dataclass
class XGBConfig:
    n_estimators: int = 1000
    early_stopping_rounds: int = 50
    max_depth: int = 4
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.7
    min_child_weight: float = 5.0
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    tree_method: str = "hist"


@dataclass
class EvalConfig:
    n_bootstrap: int = 1000
    ci: float = 0.95
    n_bins_ece: int = 10
    mc_samples: int = 50
    early_anchor_days: tuple = (3.0, 7.0, 14.0, 30.0)
    early_peak_days: tuple = (0.0, 5.0, 15.0)
    seed: int = 42


@dataclass
class ExperimentConfig:
    seed: int = 42
    fast_mode: bool = False
    rnn: RNNConfig = field(default_factory=RNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_config(cfg: Any, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _to_jsonable(cfg)
    if path.suffix in (".yaml", ".yml"):
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    else:
        path.write_text(json.dumps(data, indent=2))


def load_config(path: str | os.PathLike, cls: type = ExperimentConfig) -> Any:
    """Load YAML/JSON into a (possibly nested) dataclass, ignoring unknown keys."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.suffix in (".yaml", ".yml") else json.loads(path.read_text())
    return _from_dict(cls, data or {})


def _from_dict(cls: type, data: dict) -> Any:
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        v = data[f.name]
        ftype = f.type if not isinstance(f.type, str) else globals().get(f.type)
        if isinstance(ftype, type) and dataclasses.is_dataclass(ftype) and isinstance(v, dict):
            v = _from_dict(ftype, v)
        elif isinstance(f.default, tuple) and isinstance(v, list):
            v = tuple(v)
        kwargs[f.name] = v
    return cls(**kwargs)


# --------------------------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------------------------
def get_device(prefer: str | None = None):
    """``cuda:0`` when available (or requested), else ``cpu``. ``DECAM_SNIA_DEVICE`` overrides."""
    import torch

    prefer = prefer or os.environ.get("DECAM_SNIA_DEVICE")
    if prefer:
        if prefer.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(prefer)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def amp_dtype(device) -> Any:
    """Autocast dtype: bf16 on Ampere+ CUDA, else None (autocast disabled on CPU)."""
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def free_cuda() -> None:
    """Release cached CUDA memory between sequential training runs (no-op on CPU)."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
