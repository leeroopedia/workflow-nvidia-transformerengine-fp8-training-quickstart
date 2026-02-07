"""
Configuration loading and management.

Loads YAML configuration files and provides typed access to model,
data, FP8, and benchmarking parameters.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
import torch


@dataclass
class ModelConfig:
    """Transformer model architecture parameters."""
    hidden_size: int = 4096
    ffn_hidden_size: int = 16384
    num_attention_heads: int = 32
    layernorm_eps: float = 1e-5
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1


@dataclass
class DataConfig:
    """Data and input tensor parameters."""
    sequence_length: int = 2048
    batch_size: int = 4
    dtype: str = "bfloat16"

    @property
    def torch_dtype(self) -> torch.dtype:
        """Convert string dtype to torch.dtype."""
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if self.dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype '{self.dtype}'. "
                f"Choose from: {list(dtype_map.keys())}"
            )
        return dtype_map[self.dtype]


@dataclass
class FP8Config:
    """FP8 precision configuration."""
    enabled: bool = True
    recipe: str = "delayed"
    fp8_format: str = "HYBRID"
    amax_history_len: int = 16
    amax_compute_algo: str = "max"


@dataclass
class BenchmarkConfig:
    """Benchmarking iteration parameters."""
    warmup_iters: int = 10
    timing_iters: int = 100


@dataclass
class Config:
    """Top-level configuration combining all sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    fp8: FP8Config = field(default_factory=FP8Config)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)


def load_config(path: Optional[str] = None) -> Config:
    """Load configuration from a YAML file.

    Args:
        path: Path to a YAML configuration file. If None, returns defaults.

    Returns:
        A Config dataclass with all parameters populated.
    """
    if path is None:
        return Config()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    model_cfg = ModelConfig(**raw.get("model", {}))
    data_cfg = DataConfig(**raw.get("data", {}))
    fp8_cfg = FP8Config(**raw.get("fp8", {}))
    bench_cfg = BenchmarkConfig(**raw.get("benchmark", {}))

    return Config(model=model_cfg, data=data_cfg, fp8=fp8_cfg, benchmark=bench_cfg)
