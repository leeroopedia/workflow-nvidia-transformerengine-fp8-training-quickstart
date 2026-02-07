#!/usr/bin/env python3
"""
Simple training loop demonstrating FP8 training with Transformer Engine.

Trains a single te.TransformerLayer (Step 6) on synthetic data to
demonstrate the FP8 training workflow end-to-end: model creation,
FP8 recipe configuration, autocast context, forward/backward pass,
and optimizer step.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --steps 200 --no-fp8
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import transformer_engine.pytorch as te

from src.utils.config import load_config
from src.training.recipes import create_fp8_recipe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--steps", type=int, default=50,
        help="Number of training steps (default: 50).",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--no-fp8", action="store_true",
        help="Disable FP8 and train in BF16/FP16 only.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dtype = cfg.data.torch_dtype
    fp8_enabled = cfg.fp8.enabled and not args.no_fp8

    logger.info("Building te.TransformerLayer (Step 6 — fully optimized)")
    model = te.TransformerLayer(
        hidden_size=cfg.model.hidden_size,
        ffn_hidden_size=cfg.model.ffn_hidden_size,
        num_attention_heads=cfg.model.num_attention_heads,
        self_attn_mask_type="causal",
        layernorm_epsilon=cfg.model.layernorm_eps,
        bias=True,
        hidden_dropout=cfg.model.hidden_dropout,
        attention_dropout=cfg.model.attention_dropout,
    ).to(dtype=dtype).cuda()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if fp8_enabled:
        recipe = create_fp8_recipe(
            recipe_type=cfg.fp8.recipe,
            fp8_format=cfg.fp8.fp8_format,
            amax_history_len=cfg.fp8.amax_history_len,
            amax_compute_algo=cfg.fp8.amax_compute_algo,
        )
        autocast_kwargs = {"enabled": True, "recipe": recipe}
        logger.info("FP8 enabled with %s scaling", cfg.fp8.recipe)
    else:
        autocast_kwargs = {"enabled": False}
        logger.info("FP8 disabled — training in %s", cfg.data.dtype)

    logger.info("Starting training for %d steps...", args.steps)
    for step in range(1, args.steps + 1):
        # Generate synthetic input each step
        x = torch.rand(
            cfg.data.sequence_length, cfg.data.batch_size,
            cfg.model.hidden_size,
        ).cuda().to(dtype=dtype)

        optimizer.zero_grad()

        with te.autocast(**autocast_kwargs):
            y = model(x, attention_mask=None)
            loss = y.sum()

        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == 1:
            logger.info("Step %d/%d | loss = %.4f", step, args.steps, loss.item())

    logger.info("Training completed successfully.")


if __name__ == "__main__":
    main()
