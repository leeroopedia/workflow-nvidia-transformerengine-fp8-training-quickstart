#!/usr/bin/env python3
"""
Run a single optimization step for focused benchmarking.

Allows running and benchmarking any individual step (1-6) from the
progressive optimization workflow.

Usage:
    python scripts/run_single_step.py --step 1
    python scripts/run_single_step.py --step 6 --config config/default.yaml
    python scripts/run_single_step.py --step 4 --no-fp8
    python scripts/run_single_step.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import transformer_engine.pytorch as te

from src.utils.config import load_config
from src.models.baseline import PyTorchTransformerLayer
from src.models.te_unfused import TEUnfusedTransformerLayer
from src.models.te_attention import TEUnfusedAttnTransformerLayer
from src.models.te_fused import TEFusedTransformerLayer
from src.training.benchmark import benchmark_layer
from src.training.recipes import create_fp8_recipe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STEP_DESCRIPTIONS = {
    1: "Baseline PyTorch Transformer Layer",
    2: "TE Unfused (te.Linear + te.LayerNorm)",
    3: "TE Unfused + te.DotProductAttention",
    4: "TE + TE Attention + FP8 (autocast)",
    5: "Fused TE (LayerNormLinear + LayerNormMLP) + FP8",
    6: "te.TransformerLayer + FP8",
}


def build_model(step: int, model_kwargs: dict, cfg) -> torch.nn.Module:
    """Instantiate the model for a given optimization step.

    Args:
        step: Optimization step number (1-6).
        model_kwargs: Keyword arguments for model constructors.
        cfg: Full configuration object.

    Returns:
        The constructed model module.
    """
    if step == 1:
        return PyTorchTransformerLayer(**model_kwargs)
    elif step == 2:
        return TEUnfusedTransformerLayer(**model_kwargs)
    elif step in (3, 4):
        return TEUnfusedAttnTransformerLayer(**model_kwargs)
    elif step == 5:
        return TEFusedTransformerLayer(**model_kwargs)
    elif step == 6:
        return te.TransformerLayer(
            hidden_size=cfg.model.hidden_size,
            ffn_hidden_size=cfg.model.ffn_hidden_size,
            num_attention_heads=cfg.model.num_attention_heads,
            self_attn_mask_type="causal",
            layernorm_epsilon=cfg.model.layernorm_eps,
            bias=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
    else:
        raise ValueError(f"Invalid step {step}. Choose 1-6.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--step", type=int, required=True, choices=range(1, 7),
        help="Optimization step to run (1-6).",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--no-fp8", action="store_true",
        help="Disable FP8 even for steps 4-6.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dtype = cfg.data.torch_dtype
    fp8_enabled = cfg.fp8.enabled and not args.no_fp8 and args.step >= 4

    logger.info("Running Step %d: %s", args.step, STEP_DESCRIPTIONS[args.step])

    x = torch.rand(
        cfg.data.sequence_length, cfg.data.batch_size, cfg.model.hidden_size,
    ).cuda().to(dtype=dtype)

    model_kwargs = dict(
        hidden_size=cfg.model.hidden_size,
        ffn_hidden_size=cfg.model.ffn_hidden_size,
        num_attention_heads=cfg.model.num_attention_heads,
        layernorm_eps=cfg.model.layernorm_eps,
        attention_dropout=cfg.model.attention_dropout,
        hidden_dropout=cfg.model.hidden_dropout,
    )

    model = build_model(args.step, model_kwargs, cfg).to(dtype=dtype).cuda()

    if fp8_enabled:
        recipe = create_fp8_recipe(
            recipe_type=cfg.fp8.recipe,
            fp8_format=cfg.fp8.fp8_format,
            amax_history_len=cfg.fp8.amax_history_len,
            amax_compute_algo=cfg.fp8.amax_compute_algo,
        )
        autocast_kwargs = {"enabled": True, "recipe": recipe}
    else:
        autocast_kwargs = {"enabled": False}

    avg_time = benchmark_layer(
        model, x,
        forward_kwargs={"attention_mask": None},
        autocast_kwargs=autocast_kwargs,
        warmup_iters=cfg.benchmark.warmup_iters,
        timing_iters=cfg.benchmark.timing_iters,
        label=f"step{args.step}",
    )

    print(f"\nStep {args.step}: {STEP_DESCRIPTIONS[args.step]}")
    print(f"  Average time: {avg_time:.3f} ms")
    if fp8_enabled:
        print(f"  FP8: enabled ({cfg.fp8.recipe} scaling)")
    else:
        print(f"  FP8: disabled")


if __name__ == "__main__":
    main()
