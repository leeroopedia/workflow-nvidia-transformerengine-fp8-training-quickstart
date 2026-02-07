#!/usr/bin/env python3
"""
Run all FP8 optimization steps and benchmark each stage.

Progressively builds Transformer decoder layers from pure PyTorch
to fully fused TE modules with FP8, benchmarking at every stage
to show the performance improvement.

Usage:
    python scripts/run_all_steps.py
    python scripts/run_all_steps.py --config config/default.yaml
    python scripts/run_all_steps.py --no-fp8
    python scripts/run_all_steps.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path so `src` is importable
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: built-in defaults).",
    )
    parser.add_argument(
        "--no-fp8", action="store_true",
        help="Disable FP8 for steps 4-6 (run everything in BF16/FP16).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dtype = cfg.data.torch_dtype
    fp8_enabled = cfg.fp8.enabled and not args.no_fp8

    logger.info("Configuration: hidden_size=%d, ffn_hidden_size=%d, heads=%d",
                cfg.model.hidden_size, cfg.model.ffn_hidden_size,
                cfg.model.num_attention_heads)
    logger.info("Data: seq_len=%d, batch=%d, dtype=%s",
                cfg.data.sequence_length, cfg.data.batch_size, cfg.data.dtype)
    logger.info("FP8 enabled: %s", fp8_enabled)

    # Create synthetic input data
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
    bench_kwargs = dict(
        warmup_iters=cfg.benchmark.warmup_iters,
        timing_iters=cfg.benchmark.timing_iters,
    )
    forward_kwargs = {"attention_mask": None}
    results = {}

    # ---- Step 1: Baseline PyTorch ----
    logger.info("=" * 60)
    logger.info("Step 1: Baseline PyTorch Transformer Layer")
    logger.info("=" * 60)
    baseline = PyTorchTransformerLayer(**model_kwargs).to(dtype=dtype).cuda()
    results["1_baseline"] = benchmark_layer(
        baseline, x, forward_kwargs=forward_kwargs,
        label="step1_baseline", **bench_kwargs,
    )

    # ---- Step 2: TE Unfused (te.Linear + te.LayerNorm) ----
    logger.info("=" * 60)
    logger.info("Step 2: TE Unfused (te.Linear + te.LayerNorm)")
    logger.info("=" * 60)
    te_unfused = TEUnfusedTransformerLayer(**model_kwargs).to(dtype=dtype).cuda()
    results["2_te_unfused"] = benchmark_layer(
        te_unfused, x, forward_kwargs=forward_kwargs,
        label="step2_te_unfused", **bench_kwargs,
    )

    # ---- Step 3: TE Unfused + TE Attention ----
    logger.info("=" * 60)
    logger.info("Step 3: TE Unfused + te.DotProductAttention")
    logger.info("=" * 60)
    te_attn = TEUnfusedAttnTransformerLayer(**model_kwargs).to(dtype=dtype).cuda()
    results["3_te_attention"] = benchmark_layer(
        te_attn, x, forward_kwargs=forward_kwargs,
        label="step3_te_attention", **bench_kwargs,
    )

    # Create FP8 recipe for steps 4-6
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

    # ---- Step 4: TE Unfused + TE Attention + FP8 ----
    logger.info("=" * 60)
    logger.info("Step 4: TE + TE Attention + FP8 (autocast)")
    logger.info("=" * 60)
    te_attn_fp8 = TEUnfusedAttnTransformerLayer(**model_kwargs).to(dtype=dtype).cuda()
    results["4_te_attn_fp8"] = benchmark_layer(
        te_attn_fp8, x, forward_kwargs=forward_kwargs,
        autocast_kwargs=autocast_kwargs,
        label="step4_te_attn_fp8", **bench_kwargs,
    )

    # ---- Step 5: Fused TE Modules + FP8 ----
    logger.info("=" * 60)
    logger.info("Step 5: Fused TE (LayerNormLinear + LayerNormMLP) + FP8")
    logger.info("=" * 60)
    te_fused = TEFusedTransformerLayer(**model_kwargs).to(dtype=dtype).cuda()
    results["5_te_fused_fp8"] = benchmark_layer(
        te_fused, x, forward_kwargs=forward_kwargs,
        autocast_kwargs=autocast_kwargs,
        label="step5_te_fused_fp8", **bench_kwargs,
    )

    # ---- Step 6: te.TransformerLayer + FP8 ----
    logger.info("=" * 60)
    logger.info("Step 6: te.TransformerLayer + FP8")
    logger.info("=" * 60)
    te_layer = te.TransformerLayer(
        hidden_size=cfg.model.hidden_size,
        ffn_hidden_size=cfg.model.ffn_hidden_size,
        num_attention_heads=cfg.model.num_attention_heads,
        self_attn_mask_type="causal",
        layernorm_epsilon=cfg.model.layernorm_eps,
        bias=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    ).to(dtype=dtype).cuda()
    results["6_te_transformer"] = benchmark_layer(
        te_layer, x, forward_kwargs=forward_kwargs,
        autocast_kwargs=autocast_kwargs,
        label="step6_te_transformer", **bench_kwargs,
    )

    # ---- Summary ----
    logger.info("=" * 60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("=" * 60)
    baseline_time = results["1_baseline"]
    print(f"\n{'Step':<35} {'Time (ms)':>10} {'Speedup':>10}")
    print("-" * 57)
    for name, time_ms in results.items():
        speedup = baseline_time / time_ms if time_ms > 0 else float("inf")
        print(f"  {name:<33} {time_ms:>9.2f}  {speedup:>8.2f}x")
    print()


if __name__ == "__main__":
    main()
