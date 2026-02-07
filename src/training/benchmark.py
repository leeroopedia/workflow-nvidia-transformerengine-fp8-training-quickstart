"""
Benchmarking utilities for measuring Transformer layer performance.

Provides timing functions that measure forward + backward pass
throughput with optional FP8 autocast, using CUDA events for
accurate GPU timing.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import transformer_engine.pytorch as te

logger = logging.getLogger(__name__)


def benchmark_layer(
    module: nn.Module,
    x: torch.Tensor,
    forward_kwargs: Optional[dict] = None,
    autocast_kwargs: Optional[dict] = None,
    warmup_iters: int = 10,
    timing_iters: int = 100,
    label: str = "benchmark",
) -> float:
    """Measure average forward + backward pass time for a module.

    Runs warmup iterations to stabilize GPU state, then times
    a configurable number of iterations using CUDA events.

    Args:
        module: PyTorch module to benchmark.
        x: Input tensor.
        forward_kwargs: Additional kwargs passed to module.forward().
        autocast_kwargs: Kwargs for te.autocast context manager.
            Set {"enabled": True, "recipe": recipe} to enable FP8.
        warmup_iters: Number of warmup iterations (not timed).
        timing_iters: Number of timed iterations.
        label: Label for log output.

    Returns:
        Average time per iteration in milliseconds.
    """
    if forward_kwargs is None:
        forward_kwargs = {}
    if autocast_kwargs is None:
        autocast_kwargs = {"enabled": False}

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Warmup
    torch.cuda.synchronize()
    for _ in range(warmup_iters):
        with te.autocast(**autocast_kwargs):
            y = module(x, **forward_kwargs)
            loss = y.sum()
        loss.backward()
    torch.cuda.synchronize()

    # Timed iterations
    start.record()
    for _ in range(timing_iters):
        with te.autocast(**autocast_kwargs):
            y = module(x, **forward_kwargs)
            loss = y.sum()
        loss.backward()
    end.record()
    torch.cuda.synchronize()

    avg_time = start.elapsed_time(end) / timing_iters
    logger.info("[%s] Mean time: %.3f ms", label, avg_time)
    return avg_time
